# Do Diffusion Models Remember Their Seed?

CIS 6930 (Generative AI, Fall 2026) final project. Can a classifier tell which of four identically
configured CIFAR-10 DDPMs, differing only in their training seed, generated an image, and does sharing
the initial noise across the four models remove that signal?

Headline result (4-way attribution accuracy, chance 25%, mean Â± std over 3 classifier seeds, 80k steps):
seed-only DCGANs 99.9 Â± 0.1%; seed-only DDPMs with EMA weights 25.7 Â± 0.4% (separate noise) and
29.5 Â± 0.1% (shared noise); the same DDPMs sampled from raw weights 81.0 Â± 1.7% / 83.5 Â± 0.7%.
Every condition is in `results/results_table.md`.

## Setup

Python 3.14 and an NVIDIA GPU with CUDA 13.2 drivers (all reported numbers: Windows 11, RTX 5080).

```
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements.txt   # exact versions; torch/torchvision come from the PyTorch cu132 index
python scripts/get_data.py        # CIFAR-10, Inception (FID) and SSCD weights into data/ (~360 MB)
```

`requirements.txt` pins every package (it is `requirements-lock.txt`, the frozen run environment, plus the
PyTorch index line). On Linux, replace `triton-windows` with `triton`.

## Smoke test

```
python scripts/pipeline.py --smoke
```

Runs every stage end to end at a tiny scale (a handful of training steps, 400 images per model, one
classifier seed) and writes everything into `smoke/`, leaving the real results untouched.

## Reproducing the results

```
python scripts/pipeline.py
```

Runs the full experiment in order: 4 DDPMs to 160k steps with checkpoints at 20k/40k/80k/120k/160k,
4 DCGANs, sampling for every condition, FID and SSCD checks, 3 classifier seeds per condition, the
spectral baseline, and `scripts/summarize.py`, which writes `results/results_table.{md,csv}` and the plots.
It took about 12.5 GPU-hours on one RTX 5080. The pipeline is resumable: it skips stages whose outputs
exist, retries a failed stage once and stops on a second failure. On Windows, `START_RUN.bat` starts it in
the background with a live progress window (`WATCH_PROGRESS.bat` reopens the window, `STOP_RUN.bat`
stops after the current stage). `python scripts/make_figures.py` redraws the slide figures from the results.

Seeds: each DDPM's seed (0â€“3) is the only difference between the four runs and sets weight
initialization, data order, flips, timesteps and diffusion noise (`--seed` in `train_ddpm.py`); classifier
seeds 0â€“2 are set with `--seed` in `classify.py`. Every result JSON records its git commit, command line,
config, seed, GPU and library versions.

## Layout

| Path | What it holds |
|---|---|
| `scripts/common.py` | paths, the noise-index split, UNet / DCGAN / ResNet-18 definitions, the DDIM sampler, run metadata, progress file |
| `scripts/get_data.py` | downloads CIFAR-10 and the FID / SSCD model weights into `data/` |
| `scripts/train_ddpm.py` | trains one DDPM; the seed alone sets init, data order, flips, timesteps and noise; exact resume |
| `scripts/sample_ddpm.py` | DDIM sampling with separate, shared or per-source noise banks |
| `scripts/train_dcgan.py` | GAN positive control (four seed-only DCGANs) |
| `scripts/classify.py` | ResNet-18 attribution classifier (3 classifier seeds per condition) |
| `scripts/spectral.py` | hand-crafted DCT + logistic-regression baseline |
| `scripts/gen_checks.py` | FID (clean-fid) and SSCD reproducibility score |
| `scripts/summarize.py` | results table and plots |
| `scripts/make_figures.py` | slide figures, drawn from the results JSON |
| `scripts/report_figs.py` | report figures (`plots/report/`), drawn from the results JSON and samples |
| `scripts/pipeline.py` | runs everything in order, resumable, retries once, stops on failure |
| `scripts/monitor.py` | live progress window |
| `scripts/test_ddim.py`, `scripts/test_resume.py` | the sampler matches diffusers; a resumed run equals an uninterrupted one |
| `scripts/timing_diffusion.py` | the timing run behind the proposal's compute estimate |
| `results/` | one JSON per run, plus `results_table.md` / `.csv` |
| `plots/` | confusion matrices, curves, sample grids, slide figures |
| `logs/` | training-loss logs, pipeline log, timing |

Not included (created by the commands above): `data/`, `checkpoints/`, `samples/`, `smoke/`.
`CONTRIBUTIONS.md` lists what comes from existing code and what is new.
