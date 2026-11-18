"""Measure seconds per step for the seed-attribution project's compute plan.

Times every model the project trains or samples from, on random 32x32 batches
(no dataset download needed): the small DDPM UNet (64 channels, the smallest
width in Zhang et al.), the standard DDPM CIFAR-10 UNet (128 channels) for
comparison, DDPM sampling, a DCGAN step, and the ResNet-18 attribution
classifier. Prints a table to paste back.

Setup (inside the lora-env venv):
        pip install torchvision --index-url https://download.pytorch.org/whl/cu130
        pip install diffusers
Usage:  python timing_diffusion.py            (about 3-5 minutes on an RTX 5080)
        python timing_diffusion.py --steps 5  (quicker, noisier)
"""
import argparse
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from diffusers import DDPMScheduler, UNet2DModel


def ddpm_unet(width):
    # Same layout as google/ddpm-cifar10-32, with the base width as a knob.
    return UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(width, 2 * width, 2 * width, 2 * width),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
    )


class Generator(nn.Module):
    # DCGAN generator for 32x32 images.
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
    # DCGAN discriminator for 32x32 images.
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


def cifar_resnet18(num_classes):
    # Standard CIFAR variant: 3x3 first conv, no max-pool.
    model = torchvision.models.resnet18(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = nn.Identity()
    return model


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def timed(step_fn, steps, warmup, device):
    for i in range(warmup + steps):
        if i == warmup:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        step_fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / steps


def peak_gb(device):
    return torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else float("nan")


def reset(device):
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def time_ddpm_train(width, bs, device, steps, warmup):
    reset(device)
    torch.manual_seed(0)
    model = ddpm_unet(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    sched = DDPMScheduler(num_train_timesteps=1000)
    x0 = torch.randn(bs, 3, 32, 32, device=device)

    def step():
        noise = torch.randn_like(x0)
        t = torch.randint(0, 1000, (bs,), device=device)
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.mse_loss(model(xt, t).sample.float(), noise)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    model.train()
    sec = timed(step, steps, warmup, device)
    return f"ddpm train w{width} bs{bs}", n_params(model), sec, peak_gb(device)


@torch.no_grad()
def time_ddpm_sample(width, bs, device, steps, warmup):
    # One denoising step for a batch; total sampling time = sec x sampler steps x batches.
    reset(device)
    model = ddpm_unet(width).to(device).eval()
    x = torch.randn(bs, 3, 32, 32, device=device)
    t = torch.full((bs,), 500, device=device)

    def step():
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            model(x, t)

    sec = timed(step, steps, warmup, device)
    return f"ddpm sample-step w{width} bs{bs}", n_params(model), sec, peak_gb(device)


def time_dcgan(bs, device, steps, warmup):
    reset(device)
    torch.manual_seed(0)
    g, d = Generator().to(device), Discriminator().to(device)
    opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    real = torch.randn(bs, 3, 32, 32, device=device).clamp(-1, 1)
    ones, zeros = torch.ones(bs, device=device), torch.zeros(bs, device=device)

    def step():
        fake = g(torch.randn(bs, 100, 1, 1, device=device))
        loss_d = F.binary_cross_entropy_with_logits(d(real), ones) + F.binary_cross_entropy_with_logits(d(fake.detach()), zeros)
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        loss_g = F.binary_cross_entropy_with_logits(d(fake), ones)
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()

    sec = timed(step, steps, warmup, device)
    return f"dcgan train bs{bs}", n_params(g) + n_params(d), sec, peak_gb(device)


def time_classifier(bs, device, steps, warmup):
    reset(device)
    torch.manual_seed(0)
    model = cifar_resnet18(num_classes=4).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    x = torch.randn(bs, 3, 32, 32, device=device).to(memory_format=torch.channels_last)
    y = torch.randint(0, 4, (bs,), device=device)

    def step():
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    model.train()
    sec = timed(step, steps, warmup, device)
    return f"resnet18 classifier bs{bs}", n_params(model), sec, peak_gb(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50, help="timed steps per config")
    ap.add_argument("--warmup", type=int, default=10, help="untimed warmup steps")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"python {platform.python_version()} | torch {torch.__version__} | cuda {torch.version.cuda}")
    if device == "cuda":
        print(f"gpu {torch.cuda.get_device_name(0)} | capability {torch.cuda.get_device_capability(0)}")
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: no CUDA GPU found, timing on CPU (numbers will not be useful)")

    s, w = args.steps, args.warmup
    rows = [
        time_ddpm_train(64, 128, device, s, w),
        time_ddpm_train(128, 128, device, s, w),
        time_ddpm_sample(64, 1000, device, s, w),
        time_ddpm_sample(128, 1000, device, s, w),
        time_dcgan(128, device, s, w),
        time_classifier(256, device, s, w),
    ]

    print("\n=== PASTE EVERYTHING BELOW THIS LINE ===")
    print(f"device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'} | torch {torch.__version__}")
    print(f"{'config':30s} {'params':>12s} {'sec/step':>9s} {'peak GB':>8s}")
    for name, params, sec, mem in rows:
        print(f"{name:30s} {params:12,d} {sec:9.4f} {mem:8.2f}")


if __name__ == "__main__":
    main()
