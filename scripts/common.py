"""Shared pieces for the seed-fingerprint project: models, data, DDIM sampler."""
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
from diffusers import UNet2DModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "checkpoints")
SAMPLES = os.path.join(ROOT, "samples")
RESULTS = os.path.join(ROOT, "results")
PLOTS = os.path.join(ROOT, "plots")
LOGS = os.path.join(ROOT, "logs")
for d in (CKPT, SAMPLES, RESULTS, PLOTS, LOGS):
    os.makedirs(d, exist_ok=True)

T = 1000
N_PER_MODEL = 10_000
N_TRAIN = 8_000  # noise indices 0..7999 train the classifier, 8000..9999 test it


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cifar_uint8():
    """CIFAR-10 training set as uint8 (50000, 32, 32, 3)."""
    return np.load(os.path.join(DATA, "cifar10_train.npz"))["x"]


def ddpm_unet(width=64):
    # google/ddpm-cifar10-32 layout with base width as a knob (w64 = about 9M params).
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
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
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
def ddim_sample(model, x_T, eta, step_noise_fn, n_steps=100):
    """DDIM (Song et al.) with 'leading' spacing, x0 clipping and final alpha = 1, as in diffusers.

    step_noise_fn(k) returns the noise z_k for sampler step k (only used when eta > 0),
    so the caller controls whether per-step noise is shared across models.
    """
    device = x_T.device
    ac = alphas_cumprod(device)
    ts = (torch.arange(n_steps) * (T // n_steps)).flip(0).tolist()  # 990, 980, ..., 0
    x = x_T.float()
    for k, t in enumerate(ts):
        a_t = ac[t].float()
        a_prev = ac[t - T // n_steps].float() if t - T // n_steps >= 0 else torch.tensor(1.0, device=device)
        tt = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eps = model(x, tt).sample.float()
        x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
        sigma = eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
        x = a_prev.sqrt() * x0 + (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
        if eta > 0:
            x = x + sigma * step_noise_fn(k)
    return x
