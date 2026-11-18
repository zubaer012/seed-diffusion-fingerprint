"""Train one unconditional DDPM on CIFAR-10. The seed is the ONLY thing that differs between runs:
it sets weight init, data order, flips, timesteps and diffusion noise.

python scripts/train_ddpm.py --seed 0 [--steps 80000]
Saves raw + EMA weights at 20k, 40k and the final step; resumable from checkpoints/ddpm_s{seed}/last.pt.
"""
import argparse
import copy
import csv
import os
import time

import torch
import torch.nn.functional as F

from common import CKPT, LOGS, T, alphas_cumprod, ddpm_unet, load_cifar_uint8, seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=80_000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--save_at", type=str, default="20000,40000")
ap.add_argument("--tag", type=str, default="")
args = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
out = os.path.join(CKPT, f"ddpm_s{args.seed}{args.tag}")
os.makedirs(out, exist_ok=True)
save_at = {int(s) for s in args.save_at.split(",") if s} | {args.steps}

seed_everything(args.seed)
model = ddpm_unet(64).to(dev)
ema = copy.deepcopy(model).requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
gen = torch.Generator(device=dev).manual_seed(args.seed)  # data order, flips, t, noise
step = 0

last = os.path.join(out, "last.pt")
if os.path.exists(last):
    ck = torch.load(last, map_location=dev)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    gen.set_state(ck["gen"].to("cpu") if ck["gen"].device.type != "cpu" else ck["gen"])
    step = ck["step"]
    print(f"resumed at step {step}")

data = torch.from_numpy(load_cifar_uint8()).to(dev).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
N = data.shape[0]
sqrt_ac = alphas_cumprod(dev).float().sqrt()
sqrt_1mac = (1 - alphas_cumprod(dev).float()).sqrt()

logf = open(os.path.join(LOGS, f"ddpm_s{args.seed}{args.tag}.csv"), "a", newline="")
logw = csv.writer(logf)
if step == 0:
    logw.writerow(["step", "loss", "lr", "sec_per_step"])

perm, pos = None, N
ema_params, params = list(ema.parameters()), list(model.parameters())
model.train()
fmodel = torch.compile(model)  # ~1.6x faster on the 5080 (triton-windows)
t0, running = time.perf_counter(), 0.0


def save(path, extra=False):
    ck = {"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "seed": args.seed}
    if extra:
        ck["opt"] = opt.state_dict(); ck["gen"] = gen.get_state()
    torch.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)


while step < args.steps:
    if pos + args.bs > N:  # new epoch: seeded permutation
        perm, pos = torch.randperm(N, device=dev, generator=gen), 0
    idx = perm[pos:pos + args.bs]; pos += args.bs
    x0 = data[idx].float() / 127.5 - 1
    flip = torch.rand(args.bs, device=dev, generator=gen) < 0.5
    x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
    t = torch.randint(0, T, (args.bs,), device=dev, generator=gen)
    noise = torch.randn(x0.shape, device=dev, generator=gen)
    xt = sqrt_ac[t][:, None, None, None] * x0 + sqrt_1mac[t][:, None, None, None] * noise

    lr = args.lr * min(1.0, (step + 1) / args.warmup)
    for g in opt.param_groups:
        g["lr"] = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = fmodel(xt, t).sample
    loss = F.mse_loss(pred.float(), noise)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    step += 1
    decay = min(0.9999, (1 + step) / (10 + step))  # diffusers EMAModel warmup formula
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, params, 1 - decay)
    running += loss.detach()

    if step % 100 == 0:
        torch.cuda.synchronize()
        sps = (time.perf_counter() - t0) / 100
        logw.writerow([step, f"{(running / 100).item():.5f}", f"{lr:.2e}", f"{sps:.4f}"]); logf.flush()
        if step % 2000 == 0:
            print(f"seed {args.seed} step {step} loss {(running / 100).item():.4f} {sps:.4f}s/step", flush=True)
        running, t0 = 0.0, time.perf_counter()
    if step % 5000 == 0 or step == args.steps:
        save(last, extra=True)
    if step in save_at:
        save(os.path.join(out, f"step{step}.pt"))
print("done", out)
