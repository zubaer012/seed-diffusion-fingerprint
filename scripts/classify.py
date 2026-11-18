"""4-way attribution classifier (ResNet-18, CIFAR stem) for one condition and one classifier seed.

python scripts/classify.py --cond ddpm_shared_eta0_ema_80k --seed 0
--cond is a sample prefix (samples/{cond}_s{0..3}.npy) or 'real_split' (negative control:
CIFAR-10 training images split at random into four fake 'sources').
Train on noise indices 0..7999 of each source, test on 8000..9999 (no noise vector in both).
Also reports the six pairwise 2-way accuracies (logits restricted to the pair) and accuracy
under test-time JPEG-75 and Gaussian blur.
"""
import argparse
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from common import N_TRAIN, RESULTS, SAMPLES, cifar_resnet18, load_cifar_uint8, seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--bs", type=int, default=256)
args = ap.parse_args()
dev = "cuda"
out_path = os.path.join(RESULTS, f"clf_{args.cond}_seed{args.seed}.json")
if os.path.exists(out_path):
    print("exists", out_path); raise SystemExit

if args.cond == "real_split":
    x = load_cifar_uint8()[np.random.default_rng(777).permutation(50000)[:40000]]
    srcs = [x[i * 10000:(i + 1) * 10000] for i in range(4)]
else:
    srcs = [np.load(os.path.join(SAMPLES, f"{args.cond}_s{s}.npy")) for s in range(4)]
Xtr = np.concatenate([s[:N_TRAIN] for s in srcs]); ytr = np.repeat(np.arange(4), N_TRAIN)
Xte = np.concatenate([s[N_TRAIN:] for s in srcs]); yte = np.repeat(np.arange(4), len(srcs[0]) - N_TRAIN)


def to_t(a):
    return torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float().div(127.5).sub(1).contiguous(memory_format=torch.channels_last)


seed_everything(args.seed)
xtr, ytr_t = to_t(Xtr), torch.from_numpy(ytr).to(dev)
model = cifar_resnet18(4).to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
steps_per_ep = len(xtr) // args.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=args.epochs * steps_per_ep, pct_start=0.15,
                                            anneal_strategy="cos")  # short warmup + cosine
t0 = time.perf_counter()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(xtr), device=dev)
    for i in range(steps_per_ep):
        idx = perm[i * args.bs:(i + 1) * args.bs]
        xb = xtr[idx]
        flip = torch.rand(len(idx), device=dev) < 0.5  # flips only: keeps pixel-level artifacts aligned
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(xb), ytr_t[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()


@torch.no_grad()
def logits_of(xs):
    model.eval()
    out = []
    for i in range(0, len(xs), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(xs[i:i + 1000]).float())
    return torch.cat(out).cpu()


def jpeg(a, q=75):
    res = []
    for im in a:
        buf = io.BytesIO(); Image.fromarray(im).save(buf, format="JPEG", quality=q)
        res.append(np.array(Image.open(buf)))
    return np.stack(res)


def summarize(lg):
    pred = lg.argmax(1).numpy()
    conf = np.zeros((4, 4), int)
    np.add.at(conf, (yte, pred), 1)
    pairs = {}
    for a in range(4):
        for b in range(a + 1, 4):
            m = (yte == a) | (yte == b)
            p2 = np.where(lg[m][:, a] > lg[m][:, b], a, b)
            pairs[f"{a}v{b}"] = float((p2 == yte[m]).mean())
    return {"acc": float((pred == yte).mean()), "confusion": conf.tolist(), "pairwise": pairs}


xte = to_t(Xte)
res = {"cond": args.cond, "seed": args.seed, "n_train": len(Xtr), "n_test": len(Xte),
       "train_sec": time.perf_counter() - t0, "final_train_loss": loss.item()}
res["clean"] = summarize(logits_of(xte))
res["jpeg75"] = {"acc": summarize(logits_of(to_t(jpeg(Xte))))["acc"]}
for sig in (0.5, 1.0):
    res[f"blur{sig}"] = {"acc": summarize(logits_of(TF.gaussian_blur(xte, [5, 5], [sig, sig])))["acc"]}
json.dump(res, open(out_path, "w"), indent=1)
print(f"{args.cond} seed {args.seed}: acc {res['clean']['acc']:.4f} jpeg {res['jpeg75']['acc']:.4f} "
      f"blur1 {res['blur1.0']['acc']:.4f} ({res['train_sec']:.0f}s)", flush=True)
