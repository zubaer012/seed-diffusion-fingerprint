"""Train one unconditional DDPM on CIFAR-10. The seed is the ONLY thing that differs between runs:
it sets weight init, data order, flips, timesteps and diffusion noise.

python scripts/train_ddpm.py --seed 0 --steps 80000
python scripts/train_ddpm.py --seed 0 --steps 160000   # continues the same run from its 80k state

Saves raw + EMA weights at 20k, 40k, 80k, 120k and the final step. Resume is exact: last.pt holds the
model, EMA, optimizer, the random-generator state AND the position inside the current epoch's data
permutation, so a resumed run takes the same steps as one that was never stopped. The learning rate is
constant after warm-up, so training to 80k and then continuing to 160k equals one 160k run.
"""
import argparse
import copy
import csv
import os
import time

import torch
import torch.nn.functional as F

from common import CKPT, LOGS, SMOKE, T, Progress, alphas_cumprod, ddpm_unet, load_cifar_uint8, run_meta, seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=80_000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--ema", type=float, default=0.9999)
ap.add_argument("--save_at", type=str, default="20000,40000,80000,120000")
ap.add_argument("--ckpt_every", type=int, default=5000)
ap.add_argument("--no_compile", action="store_true")
args = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
out = os.path.join(CKPT, f"ddpm_s{args.seed}")
os.makedirs(out, exist_ok=True)
save_at = {int(s) for s in args.save_at.split(",") if s} | {args.steps}

seed_everything(args.seed)
model = ddpm_unet(64).to(dev)
ema = copy.deepcopy(model).requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
gen = torch.Generator(device=dev).manual_seed(args.seed)  # data order, flips, t, noise
step = 0
data = torch.from_numpy(load_cifar_uint8()).to(dev).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
N = data.shape[0]
perm, pos = None, N

last = os.path.join(out, "last.pt")
log_path = os.path.join(LOGS, f"ddpm_s{args.seed}.csv")
if os.path.exists(last):
    ck = torch.load(last, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    gen.set_state(ck["gen"].cpu())
    perm, pos, step = ck["perm"].to(dev), ck["pos"], ck["step"]
    print(f"resumed seed {args.seed} at step {step}", flush=True)
    # keep only log rows up to the resumed step so the curve has no duplicates
    if os.path.exists(log_path):
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= step])
if step >= args.steps:
    print(f"seed {args.seed} already at step {step} >= {args.steps}"); raise SystemExit(0)

sqrt_ac = alphas_cumprod(dev).sqrt()
sqrt_1mac = (1 - alphas_cumprod(dev)).sqrt()
new_log = not os.path.exists(log_path)
logf = open(log_path, "a", newline="")
logw = csv.writer(logf)
if new_log:
    logw.writerow(["step", "loss", "lr", "sec_per_step"])

ema_params, params = list(ema.parameters()), list(model.parameters())
model.train()
fmodel = model if args.no_compile else torch.compile(model)  # ~1.6x faster on the 5080 (triton-windows)
prog = Progress(f"Train DDPM seed {args.seed} to {args.steps // 1000}k steps", args.steps)
prog.update(step, force=True, status="compiling" if not args.no_compile else "starting")
t0, running = time.perf_counter(), 0.0
LOG_EVERY = 10 if SMOKE else 100


def save(path, full=False):
    ck = {"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "seed": args.seed, "meta": run_meta(args)}
    if full:
        ck.update(opt=opt.state_dict(), gen=gen.get_state(), perm=perm.cpu(), pos=pos)
    torch.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)


while step < args.steps:
    if pos + args.bs > N:  # new epoch: seeded permutation (the last partial batch is dropped)
        perm, pos = torch.randperm(N, device=dev, generator=gen), 0
    idx = perm[pos:pos + args.bs]; pos += args.bs
    x0 = data[idx].float() / 127.5 - 1
    flip = torch.rand(args.bs, device=dev, generator=gen) < 0.5
    x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
    t = torch.randint(0, T, (args.bs,), device=dev, generator=gen)
    noise = torch.randn(x0.shape, device=dev, generator=gen)
    xt = sqrt_ac[t][:, None, None, None] * x0 + sqrt_1mac[t][:, None, None, None] * noise  # q(x_t | x_0)

    lr = args.lr * min(1.0, (step + 1) / args.warmup)
    for g in opt.param_groups:
        g["lr"] = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = fmodel(xt, t).sample
    loss = F.mse_loss(pred.float(), noise)  # simplified epsilon-prediction loss (Ho et al. 2020)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    step += 1
    decay = min(args.ema, (1 + step) / (10 + step))  # diffusers EMAModel warm-up formula
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, params, 1 - decay)
    running += loss.detach()

    if step % LOG_EVERY == 0:
        torch.cuda.synchronize()
        sps = (time.perf_counter() - t0) / LOG_EVERY
        l = (running / LOG_EVERY).item()
        if not torch.isfinite(torch.tensor(l)):
            raise RuntimeError(f"loss is {l} at step {step}")
        logw.writerow([step, f"{l:.5f}", f"{lr:.2e}", f"{sps:.4f}"]); logf.flush()
        prog.update(step, loss=round(l, 5), sec_per_step=round(sps, 4))
        if step % 2000 == 0 or SMOKE:
            print(f"seed {args.seed} step {step} loss {l:.4f} {sps:.4f}s/step", flush=True)
        running, t0 = 0.0, time.perf_counter()
    if step % args.ckpt_every == 0 or step == args.steps:
        save(last, full=True)
    if step in save_at:
        save(os.path.join(out, f"step{step}.pt"))
prog.update(step, force=True)
print("done", out, "step", step, flush=True)
