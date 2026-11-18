"""GAN positive control: four DCGANs that differ only in seed (Yu et al. 2019 setting), then
10k samples each with separate and with shared latent codes.

python scripts/train_dcgan.py --seed 0 [--steps 10000]
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import CKPT, LOGS, N_PER_MODEL, SAMPLES, Discriminator, Generator, load_cifar_uint8, seed_everything, to_uint8

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=10_000)
ap.add_argument("--bs", type=int, default=128)
args = ap.parse_args()
dev = "cuda"

seed_everything(args.seed)
G, D = Generator().to(dev), Discriminator().to(dev)
for m in list(G.modules()) + list(D.modules()):  # DCGAN init
    if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        torch.nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, torch.nn.BatchNorm2d):
        torch.nn.init.normal_(m.weight, 1.0, 0.02); torch.nn.init.zeros_(m.bias)
oG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
oD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
gen = torch.Generator(device=dev).manual_seed(args.seed)
data = torch.from_numpy(load_cifar_uint8()).to(dev).permute(0, 3, 1, 2).contiguous()
N = data.shape[0]
ones, zeros = torch.ones(args.bs, device=dev), torch.zeros(args.bs, device=dev)
log = open(os.path.join(LOGS, f"dcgan_s{args.seed}.csv"), "w")
log.write("step,loss_d,loss_g\n")
perm, pos = None, N
for step in range(1, args.steps + 1):
    if pos + args.bs > N:
        perm, pos = torch.randperm(N, device=dev, generator=gen), 0
    real = data[perm[pos:pos + args.bs]].float() / 127.5 - 1; pos += args.bs
    fake = G(torch.randn(args.bs, 100, 1, 1, device=dev, generator=gen))
    lD = F.binary_cross_entropy_with_logits(D(real), ones) + F.binary_cross_entropy_with_logits(D(fake.detach()), zeros)
    oD.zero_grad(set_to_none=True); lD.backward(); oD.step()
    lG = F.binary_cross_entropy_with_logits(D(fake), ones)
    oG.zero_grad(set_to_none=True); lG.backward(); oG.step()
    if step % 100 == 0:
        log.write(f"{step},{lD.item():.4f},{lG.item():.4f}\n")
log.close()
torch.save({"G": G.state_dict(), "D": D.state_dict(), "seed": args.seed}, os.path.join(CKPT, f"dcgan_s{args.seed}.pt"))

# Sampling: train-mode BatchNorm as in pytorch/examples dcgan; fixed batch of 500 so batch statistics
# are computed over the same latent groups for every model under shared codes.
G.train()
with torch.no_grad():
    for proto, zseed in (("sep", 5000 + args.seed), ("shared", 4242)):
        z = torch.randn(N_PER_MODEL, 100, 1, 1, generator=torch.Generator().manual_seed(zseed)).to(dev)
        imgs = np.concatenate([to_uint8(G(z[i:i + 500])) for i in range(0, N_PER_MODEL, 500)])
        np.save(os.path.join(SAMPLES, f"gan_{proto}_s{args.seed}.npy"), imgs)
print("done dcgan", args.seed)
