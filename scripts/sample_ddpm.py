"""Sample 10k images from each DDPM under one condition.

python scripts/sample_ddpm.py --cond shared_eta0_ema_80k
Condition name = {sep|shared}_eta{0|1}_{ema|raw}_{20k|40k|80k}
  sep    : model s draws its own initial noise (and per-step noise) from a bank seeded by s
  shared : all four models start from the same 10k noise tensors (and share per-step noise when eta=1)
Writes samples/ddpm_{cond}_s{seed}.npy (uint8, 10000x32x32x3); index i = noise index i.
"""
import argparse
import os
import time

import numpy as np
import torch

from common import CKPT, N_PER_MODEL, SAMPLES, ddim_sample, ddpm_unet, to_uint8

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--seeds", default="0,1,2,3")
ap.add_argument("--bs", type=int, default=2500)
ap.add_argument("--n", type=int, default=N_PER_MODEL)
args = ap.parse_args()
proto, eta, wts, ck = args.cond.split("_")
eta = float(eta[3:])
step = int(ck[:-1]) * 1000
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

for s in map(int, args.seeds.split(",")):
    path = os.path.join(SAMPLES, f"ddpm_{args.cond}_s{s}.npy")
    if os.path.exists(path):
        print("exists", path); continue
    ckpt = torch.load(os.path.join(CKPT, f"ddpm_s{s}", f"step{step}.pt"), map_location=dev)
    model = ddpm_unet(64).to(dev).eval()
    model.load_state_dict(ckpt["ema" if wts == "ema" else "model"])
    fmodel = torch.compile(model)
    bank = 1_000_000 if proto == "shared" else 2_000_000 + 1000 * s  # noise bank seed
    x_T = torch.randn(args.n, 3, 32, 32, generator=torch.Generator().manual_seed(bank))
    out, t0 = [], time.perf_counter()
    for b in range(0, args.n, args.bs):
        def step_noise(k, b=b):
            # per-step noise for every noise index, sliced to this batch -> index-aligned across models
            g = torch.Generator(device=dev).manual_seed(bank + 10 * k + 1)
            return torch.randn(args.n, 3, 32, 32, device=dev, generator=g)[b:b + args.bs]
        x = ddim_sample(fmodel, x_T[b:b + args.bs].to(dev), eta, step_noise)
        out.append(to_uint8(x))
    np.save(path, np.concatenate(out))
    print(f"{args.cond} seed {s}: {time.perf_counter() - t0:.0f}s", flush=True)
