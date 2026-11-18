"""Generator checks: FID (clean-fid, 10k samples vs CIFAR-10 train) per model, and Zhang et al.'s
reproducibility score between models: fraction of same-noise pairs with SSCD cosine > 0.6, plus pixel MAE.

python scripts/gen_checks.py --cond ddpm_shared_eta0_ema_80k [--fid]
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, RESULTS, SAMPLES

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--fid", action="store_true")
args = ap.parse_args()
dev = "cuda"
srcs = [np.load(os.path.join(SAMPLES, f"{args.cond}_s{s}.npy")) for s in range(4)]
res = {"cond": args.cond}

if args.fid:
    from cleanfid import fid
    res["fid"] = {}
    for s, a in enumerate(srcs):
        it = iter(range(0, len(a), 500))
        def gen(z, a=a, it=it):
            i = next(it)
            return torch.from_numpy(a[i:i + 500]).permute(0, 3, 1, 2)
        res["fid"][s] = float(fid.compute_fid(gen=gen, dataset_name="cifar10", dataset_res=32, dataset_split="train",
                                              mode="clean", num_gen=len(a), batch_size=500, z_dim=1, verbose=False))
        print("fid", s, res["fid"][s], flush=True)

sscd = torch.jit.load(os.path.join(DATA, "sscd", "sscd_disc_mixup.torchscript.pt")).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]


@torch.no_grad()
def emb(a):
    out = []
    for i in range(0, len(a), 250):
        x = torch.from_numpy(a[i:i + 250]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        out.append(F.normalize(sscd((x - mean) / std), dim=1))
    return torch.cat(out)


E = [emb(a) for a in srcs]
res["pairs"] = {}
for a, b in itertools.combinations(range(4), 2):
    sim = (E[a] * E[b]).sum(1)
    res["pairs"][f"{a}v{b}"] = {"sscd_mean": float(sim.mean()), "repro_score": float((sim > 0.6).float().mean()),
                                "pixel_mae": float(np.abs(srcs[a].astype(np.float32) - srcs[b]).mean() / 255)}
res["sscd_mean"] = float(np.mean([v["sscd_mean"] for v in res["pairs"].values()]))
res["repro_score"] = float(np.mean([v["repro_score"] for v in res["pairs"].values()]))
res["pixel_mae"] = float(np.mean([v["pixel_mae"] for v in res["pairs"].values()]))
json.dump(res, open(os.path.join(RESULTS, f"gen_{args.cond}.json"), "w"), indent=1)
print(f"{args.cond}: SSCD {res['sscd_mean']:.3f} repro {res['repro_score']:.3f} MAE {res['pixel_mae']:.4f}")
