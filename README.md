# Same Recipe, Different Seed

CIS 6930 (Generative AI, Fall 2026) final project. Can a classifier tell which of four identically
configured CIFAR-10 DDPMs, differing only in their training seed, generated an image, and does sharing
the initial noise across the four models remove that signal?

## Layout

| Path | What it holds |
|---|---|
| `scripts/common.py` | paths, the noise-index split, UNet / DCGAN / ResNet-18 definitions, the DDIM sampler, run metadata, progress file |
| `scripts/train_ddpm.py` | trains one DDPM; the seed alone sets init, data order, flips, timesteps and noise; exact resume |
| `scripts/sample_ddpm.py` | DDIM sampling with separate, shared or per-source noise banks |
| `scripts/train_dcgan.py` | GAN positive control (four seed-only DCGANs) |
| `scripts/classify.py` | ResNet-18 attribution classifier (3 classifier seeds per condition) |
| `scripts/spectral.py` | hand-crafted DCT + logistic-regression baseline |
| `scripts/gen_checks.py` | FID (clean-fid) and SSCD reproducibility score |
| `scripts/summarize.py` | results table and plots |
| `scripts/pipeline.py` | runs everything in order, resumable, retries once, stops on failure |
| `scripts/monitor.py` | live progress window |
| `scripts/test_ddim.py`, `scripts/test_resume.py` | the sampler matches diffusers; a resumed run equals an uninterrupted one |

Outputs: `results/` (one JSON per run, each with git commit, config, seed and GPU), `plots/`, `logs/`.
Not in git: `data/`, `checkpoints/`, `samples/`.

## Running

- `START_RUN.bat` starts (or resumes) the full pipeline in the background and opens the progress window.
- `WATCH_PROGRESS.bat` reopens the progress window. Closing it does not stop the run.
- `STOP_RUN.bat` stops after the current step; `START_RUN.bat` continues from there.
- Smoke test (tiny end to end, a few minutes): `python scripts/pipeline.py --smoke` (outputs go to `smoke/`).

Hardware for every reported number: one NVIDIA RTX 5080 (16 GB), Windows 11, Python 3.14, PyTorch 2.15 (CUDA 13.2), diffusers 0.41.0.
Exact package versions: `requirements-lock.txt`.
