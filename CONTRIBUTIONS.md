# Contributions

| Component | Origin | What I changed |
|---|---|---|
| Reference implementation of Zhang et al. (ICML 2024) | huijieZH/Diffusion-Model-Generalizability @ fc186db | Not used as code; declared base repository |
| UNet (`UNet2DModel`) | huggingface/diffusers v0.41.0 (pinned) | Unmodified; DDPM CIFAR-10 layout at base width 64 |
| DDIM sampler | Mine, following Song et al. 2021 and diffusers `DDIMScheduler` v0.41.0 | Written out so per-step noise can be shared across models; `scripts/test_ddim.py` shows it matches `DDIMScheduler` to < 1e-6 per step |
| DDPM training loop | Mine, following diffusers `train_unconditional.py` @ 59e574a (AdamW settings, EMA warm-up formula) | One seed for init, data order, flips, timesteps and noise; raw + EMA checkpoints; exact resume |
| Shared / separate / per-source noise banks | Mine | New |
| DCGAN control | pytorch/examples `dcgan` @ acc295d | 32x32 layout, seed control, eval-mode sampling |
| Attribution classifier, baselines, controls | Mine (ResNet-18 from `torchvision`) | Train/val/test split by noise index, pairwise and JPEG/blur evaluation |
| Spectral baseline | Mine, after Frank et al. 2020 | DCT log-spectrum + logistic regression, C tuned on val |
| FID | clean-fid 0.1.35 (Inception weights, clean resize, CIFAR-10 train statistics) | Fréchet distance re-implemented (one line) because clean-fid's helper uses a SciPy argument removed in SciPy 1.18 |
| SSCD | facebookresearch/sscd @ 9590266, `sscd_disc_mixup` TorchScript | Unmodified |
| Pipeline runner and progress monitor | Mine | New |
