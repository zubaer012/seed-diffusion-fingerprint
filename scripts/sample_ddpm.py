"""Sample N images from each DDPM under one condition.

python scripts/sample_ddpm.py --cond shared_eta0_ema_80k [--seeds 0,1,2,3]
Condition name = {sep|shared|bank}_eta{0|1}_{ema|raw}_{20k|40k|80k|160k}
  sep    : model s draws its own initial noise (and per-step noise) from a bank seeded by s
  shared : all four models start from the same noise tensors (and share per-step noise when eta=1)
  bank   : control - the seed-0 model is sampled four times with four different noise banks; the four
           "sources" then differ only in their noise bank, so attribution must be at chance (25%)
Writes samples/ddpm_{cond}_s{source}.npy (uint8, N x 32 x 32 x 3); row i = noise index i.
"""
import argparse
import os
import time

import numpy as np
import torch

from common import CKPT, N_PER_MODEL, SAMPLES, SMOKE, Progress, ckpt_step, ddim_sample, ddpm_unet, to_uint8

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--seeds", default="0,1,2,3")
ap.add_argument("--bs", type=int, default=2000)
ap.add_argument("--n", type=int, default=N_PER_MODEL)
ap.add_argument("--ddim_steps", type=int, default=10 if SMOKE else 100)
args = ap.parse_args()
proto, eta, wts, ck = args.cond.split("_")
assert proto in ("sep", "shared", "bank") and wts in ("ema", "raw"), args.cond
eta = float(eta[3:])
step = ckpt_step(ck)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

sources = list(map(int, args.seeds.split(",")))
todo = [s for s in sources if not os.path.exists(os.path.join(SAMPLES, f"ddpm_{args.cond}_s{s}.npy"))]
prog = Progress(f"Sample {args.cond} ({len(todo)} models x {args.n} images, {args.ddim_steps} DDIM steps)",
                max(1, len(todo) * args.n * args.ddim_steps), unit="image-steps")
done = 0
for s in todo:
    path = os.path.join(SAMPLES, f"ddpm_{args.cond}_s{s}.npy")
    model_seed = 0 if proto == "bank" else s
    ckpt = torch.load(os.path.join(CKPT, f"ddpm_s{model_seed}", f"step{step}.pt"), map_location=dev, weights_only=False)
    assert ckpt["step"] == step and ckpt["seed"] == model_seed
    model = ddpm_unet(64).to(dev).eval()
    model.load_state_dict(ckpt["ema" if wts == "ema" else "model"])
    fmodel = model if SMOKE else torch.compile(model)
    # noise bank seed: shared -> one bank for all models; sep -> one bank per model; bank -> one per source
    bank = {"shared": 1_000_000, "sep": 2_000_000 + 1000 * s, "bank": 3_000_000 + 1000 * s}[proto]
    x_T = torch.randn(args.n, 3, 32, 32, generator=torch.Generator().manual_seed(bank))
    out, t0 = [], time.perf_counter()
    for b in range(0, args.n, args.bs):
        nb = min(args.bs, args.n - b)

        def step_noise(k, b=b, nb=nb):
            # per-step noise for every noise index, sliced to this batch -> index-aligned across models
            g = torch.Generator(device=dev).manual_seed(bank + 10 * k + 1)
            return torch.randn(args.n, 3, 32, 32, device=dev, generator=g)[b:b + nb]

        def on_step(k, base=done):
            prog.update(base + k * nb, model=f"source {s}", batch=f"{b // args.bs + 1}/{-(-args.n // args.bs)}")

        x = ddim_sample(fmodel, x_T[b:b + nb].to(dev), eta, step_noise, n_steps=args.ddim_steps, on_step=on_step)
        done += nb * args.ddim_steps
        out.append(to_uint8(x))
    arr = np.concatenate(out)
    assert arr.shape == (args.n, 32, 32, 3) and arr.std() > 1, "samples look degenerate"
    np.save(path + ".tmp.npy", arr); os.replace(path + ".tmp.npy", path)
    print(f"{args.cond} source {s} (model seed {model_seed}, bank {bank}): {time.perf_counter() - t0:.0f}s", flush=True)
prog.update(prog.total, force=True)
