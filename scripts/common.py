"""Shared pieces for the seed-fingerprint project: paths, splits, models, DDIM sampler, run metadata,
and the progress file that the live monitor reads."""
import datetime
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from diffusers import UNet2DModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")  # inputs are shared between the real run and the smoke test
# GENAI_OUT redirects every output (checkpoints, samples, results, logs) - the smoke test uses this.
OUT = os.environ.get("GENAI_OUT", ROOT)
CKPT = os.path.join(OUT, "checkpoints")
SAMPLES = os.path.join(OUT, "samples")
RESULTS = os.path.join(OUT, "results")
PLOTS = os.path.join(OUT, "plots")
LOGS = os.path.join(OUT, "logs")
for d in (CKPT, SAMPLES, RESULTS, PLOTS, LOGS):
    os.makedirs(d, exist_ok=True)

SMOKE = os.environ.get("GENAI_SMOKE") == "1"
T = 1000
N_PER_MODEL = 400 if SMOKE else 10_000  # images per model and condition; index i = noise index i
# Split by noise index, identical for every source: train | val (curves only, never used to pick
# anything) | test. No noise vector appears in two splits.
N_TRAIN = int(0.72 * N_PER_MODEL)   # 7,200
N_VAL_END = int(0.80 * N_PER_MODEL)  # 7,200..7,999 -> 800 val
# test = 8,000..9,999 -> 2,000


def ckpt_step(label):
    """'80k' -> 80000 training steps (the smoke test shrinks 'k' to 1 step so it finishes in minutes)."""
    return int(label.rstrip("k")) * (1 if SMOKE else 1000)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cifar_uint8(split="train"):
    """CIFAR-10 as uint8 (N, 32, 32, 3); train = 50,000, test = 10,000."""
    return np.load(os.path.join(DATA, f"cifar10_{split}.npz"))["x"]


def real_split_sources():
    """Negative control: CIFAR-10 training images split at random into four fake 'sources'."""
    x = load_cifar_uint8()[np.random.default_rng(777).permutation(50000)[:4 * N_PER_MODEL]]
    return [x[i * N_PER_MODEL:(i + 1) * N_PER_MODEL] for i in range(4)]


def ddpm_unet(width=64):
    # google/ddpm-cifar10-32 layout with base width as a knob (w64 = 8.95M params).
    return UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(width, 2 * width, 2 * width, 2 * width),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
    )


def alphas_cumprod(device):
    # linear beta schedule 1e-4 -> 0.02, T = 1000 (Ho et al. 2020); float32 like diffusers
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float32)
    return torch.cumprod(1.0 - betas, 0).to(device)


class Generator(nn.Module):
    # DCGAN generator for 32x32 images (pytorch/examples layout, 32x32 variant).
    def __init__(self, nz=100, ngf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
        )

    def forward(self, x):
        return self.net(x).view(-1)


def cifar_resnet18(num_classes=4):
    # CIFAR stem: 3x3 first conv, no max-pool.
    m = torchvision.models.resnet18(num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def to_uint8(x):
    """[-1, 1] float (N,3,H,W) -> uint8 numpy (N,H,W,3)."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def ddim_sample(model, x_T, eta, step_noise_fn, n_steps=100, on_step=None, autocast=True, start_index=0, num_run=None):
    """DDIM (Song et al. 2021), written out so every line can be explained. Matches diffusers'
    DDIMScheduler (leading spacing, x0 clipped to [-1, 1], final alpha = 1); see scripts/test_ddim.py.

    step_noise_fn(k) returns the noise z_k for sampler step k (only used when eta > 0),
    so the caller controls whether per-step noise is shared across models.
    """
    device = x_T.device
    ac = alphas_cumprod(device)
    stride = T // n_steps
    ts = (torch.arange(n_steps) * stride).flip(0).tolist()  # 990, 980, ..., 0
    x = x_T.float()
    for k, t in enumerate(ts):
        if k < start_index or (num_run is not None and k >= start_index + num_run):
            continue  # (only used by the unit test, to run a single step)
        a_t = ac[t]
        a_prev = ac[t - stride] if t - stride >= 0 else torch.tensor(1.0, device=device)
        tt = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            eps = model(x, tt).sample.float()
        x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)          # predicted clean image
        sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()  # eta=1 -> DDPM variance
        x = a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
        if eta > 0:
            x = x + sigma * step_noise_fn(k)
        if on_step is not None:
            on_step(k + 1)
    return x


def git_commit():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        # "-dirty" = uncommitted changes to the CODE (scripts/); log and result files changing during a run do not count
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "scripts"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def run_meta(args=None):
    """What produced a number: code version, config, seed, hardware, time."""
    import diffusers
    return {"git_commit": git_commit(), "argv": sys.argv, "config": vars(args) if args is not None else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "diffusers": diffusers.__version__,
            "smoke": SMOKE, "finished": datetime.datetime.now().isoformat(timespec="seconds")}


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Progress:
    """Writes logs/progress.json for the live monitor (scripts/monitor.py). Throttled to one write
    every 2 s; the time stamp doubles as a heartbeat, so a hung job shows up as STALLED."""

    def __init__(self, task, total, unit="step"):
        # GENAI_PROGRESS_FILE lets a side job run without overwriting the main pipeline's progress file
        self.path = os.environ.get("GENAI_PROGRESS_FILE", os.path.join(LOGS, "progress.json"))
        self.task, self.total, self.unit = task, total, unit
        self.t0, self.last = time.time(), 0.0
        self.update(0, force=True)

    def update(self, done, force=False, **metrics):
        now = time.time()
        if not force and now - self.last < 2.0 and done < self.total:
            return
        self.last = now
        state = {"task": self.task, "done": done, "total": self.total, "unit": self.unit,
                 "started": self.t0, "updated": now, "pid": os.getpid(),
                 "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in metrics.items()}}
        try:
            save_json(state, self.path)
        except OSError:
            pass  # the monitor may be reading the file; next update will succeed
