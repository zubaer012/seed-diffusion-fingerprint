"""Attribution classifier (ResNet-18, CIFAR stem): which source made this image? One condition, one
classifier seed.

python scripts/classify.py --cond ddpm_shared_eta0_ema_80k --seed 0 [--sources 0,1]
--cond is a sample prefix (samples/{cond}_s{k}.npy) or 'real_split' (negative control: CIFAR-10
training images split at random into four fake 'sources').
Split by noise index, the same for every source: train 0..7199, val 7200..7999 (learning curves only;
nothing is selected on it), test 8000..9999. All hyperparameters are fixed in advance and identical
for every condition. Also reports the pairwise 2-way accuracies (logits restricted to the pair) and
test accuracy under JPEG-75 and Gaussian blur (classifier trained on clean images).
"""
import argparse
import io
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from common import (N_PER_MODEL, N_TRAIN, N_VAL_END, RESULTS, SAMPLES, SMOKE, Progress, cifar_resnet18,
                    real_split_sources, run_meta, save_json, seed_everything)

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sources", default="0,1,2,3")
ap.add_argument("--epochs", type=int, default=2 if SMOKE else 30)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.1)
args = ap.parse_args()
dev = "cuda"
src_ids = list(map(int, args.sources.split(",")))
K = len(src_ids)
tag = "" if K == 4 else "_" + "".join(map(str, src_ids)) + "way"
out_path = os.path.join(RESULTS, f"clf_{args.cond}{tag}_seed{args.seed}.json")
if os.path.exists(out_path):
    print("exists", out_path); raise SystemExit

if args.cond == "real_split":
    allsrc = real_split_sources()
    srcs = [allsrc[k] for k in src_ids]
else:
    srcs = [np.load(os.path.join(SAMPLES, f"{args.cond}_s{k}.npy")) for k in src_ids]
assert all(s.shape == (N_PER_MODEL, 32, 32, 3) for s in srcs), [s.shape for s in srcs]


def split(lo, hi):
    return np.concatenate([s[lo:hi] for s in srcs]), np.repeat(np.arange(K), hi - lo)


Xtr, ytr = split(0, N_TRAIN)
Xva, yva = split(N_TRAIN, N_VAL_END)
Xte, yte = split(N_VAL_END, N_PER_MODEL)


def to_t(a):
    return torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float().div(127.5).sub(1).contiguous(memory_format=torch.channels_last)


seed_everything(args.seed)
xtr, ytr_t = to_t(Xtr), torch.from_numpy(ytr).to(dev)
xva = to_t(Xva)
model = cifar_resnet18(K).to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
steps_per_ep = len(xtr) // args.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.15,
                                            anneal_strategy="cos")  # short warm-up + cosine decay


@torch.no_grad()
def logits_of(xs):
    model.eval()
    out = []
    for i in range(0, len(xs), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(xs[i:i + 1000]).float())
    return torch.cat(out).cpu()


prog = Progress(f"Classifier {args.cond}{tag} seed {args.seed}", args.epochs, unit="epoch")
history, t0 = [], time.perf_counter()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(xtr), device=dev)
    tl, tc = 0.0, 0
    for i in range(steps_per_ep):
        idx = perm[i * args.bs:(i + 1) * args.bs]
        xb = xtr[idx]
        flip = torch.rand(len(idx), device=dev) < 0.5  # flips only: keeps pixel-level artifacts aligned
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
            loss = F.cross_entropy(out, ytr_t[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * len(idx); tc += (out.argmax(1) == ytr_t[idx]).sum().item()
    n = steps_per_ep * args.bs
    va = float((logits_of(xva).argmax(1).numpy() == yva).mean())
    history.append({"epoch": ep + 1, "train_loss": tl / n, "train_acc": tc / n, "val_acc": va})
    prog.update(ep + 1, train_loss=round(tl / n, 4), train_acc=round(tc / n, 4), val_acc=round(va, 4))
    if not np.isfinite(tl):
        raise RuntimeError("classifier loss is not finite")


def jpeg(a, q=75):
    res = []
    for im in a:
        buf = io.BytesIO(); Image.fromarray(im).save(buf, format="JPEG", quality=q)
        res.append(np.array(Image.open(buf)))
    return np.stack(res)


def summarize(lg):
    pred = lg.argmax(1).numpy()
    conf = np.zeros((K, K), int)
    np.add.at(conf, (yte, pred), 1)
    pairs = {}
    for a in range(K):
        for b in range(a + 1, K):
            m = (yte == a) | (yte == b)
            p2 = np.where(lg[m][:, a] > lg[m][:, b], a, b)
            pairs[f"{src_ids[a]}v{src_ids[b]}"] = float((p2 == yte[m]).mean())
    return {"acc": float((pred == yte).mean()), "confusion": conf.tolist(), "pairwise": pairs}


xte = to_t(Xte)
res = {"cond": args.cond, "sources": src_ids, "seed": args.seed, "chance": 1 / K,
       "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
       "train_sec": time.perf_counter() - t0, "history": history, "meta": run_meta(args)}
res["clean"] = summarize(logits_of(xte))
res["jpeg75"] = {"acc": summarize(logits_of(to_t(jpeg(Xte))))["acc"]}
for sig in (0.5, 1.0):
    res[f"blur{sig}"] = {"acc": summarize(logits_of(TF.gaussian_blur(xte, [5, 5], [sig, sig])))["acc"]}
save_json(res, out_path)
print(f"{args.cond}{tag} seed {args.seed}: test acc {res['clean']['acc']:.4f} (chance {1 / K:.2f}) "
      f"jpeg {res['jpeg75']['acc']:.4f} blur1 {res['blur1.0']['acc']:.4f} "
      f"final train acc {history[-1]['train_acc']:.3f} ({res['train_sec']:.0f}s)", flush=True)
