| Condition | acc (mean ± std over classifier seeds) | n | 95% CI | chance | pairwise min-max | JPEG-75 | blur σ=1 | spectral | SSCD sim | repro (>0.6) | FID |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GAN control, separate latents | 99.9 ± 0.1 | 3 | ±0.1 | 25.0% | 99.9%-100.0% | 94.5% | 86.1% | 86.2% | 0.236 | 0.0% | 60.8 |
| GAN control, shared latents | 99.9 ± 0.0 | 3 | ±0.1 | 25.0% | 99.9%-100.0% | 94.4% | 84.9% | 87.0% | 0.236 | 0.0% | - |
| Real CIFAR-10, random 4-way split (neg. control) | 24.9 ± 0.5 | 3 | ±0.9 | 25.0% | 49.1%-50.8% | 24.9% | 25.2% | 24.3% | - | - | - |
| DDPM 160k, separate noise, DDIM eta=0, EMA | 26.0 ± 0.6 | 3 | ±1.0 | 25.0% | 50.1%-51.9% | 25.8% | 25.9% | 24.9% | 0.180 | 0.0% | 15.0 |
| DDPM 160k, shared noise, DDIM eta=0, EMA | 29.3 ± 0.2 | 3 | ±1.0 | 25.0% | 53.2%-56.9% | 29.1% | 29.2% | 25.2% | 0.810 | 93.8% | 15.6 |
| DDPM 160k, separate noise, stochastic eta=1, EMA | 25.8 ± 0.5 | 3 | ±1.0 | 25.0% | 49.9%-51.9% | 25.7% | 25.9% | 25.3% | 0.179 | 0.0% | - |
| DDPM 160k, shared noise, stochastic eta=1, EMA | 28.1 ± 0.3 | 3 | ±1.0 | 25.0% | 51.9%-55.0% | 28.0% | 27.9% | 25.8% | 0.754 | 86.2% | - |
| DDPM 160k, separate noise, DDIM eta=0, RAW | 56.9 ± 1.4 | 3 | ±1.1 | 25.0% | 73.4%-81.9% | 41.3% | 32.7% | 44.6% | 0.182 | 0.0% | 23.1 |
| DDPM 160k, shared noise, DDIM eta=0, RAW | 64.7 ± 0.7 | 3 | ±1.0 | 25.0% | 80.0%-84.4% | 43.7% | 35.2% | 45.6% | 0.672 | 75.3% | - |
| DDPM 80k, separate noise, DDIM eta=0, EMA | 25.7 ± 0.4 | 3 | ±1.0 | 25.0% | 49.8%-51.8% | 25.6% | 25.8% | 25.7% | 0.186 | 0.0% | 19.1 |
| DDPM 80k, shared noise, DDIM eta=0, EMA | 29.5 ± 0.1 | 3 | ±1.0 | 25.0% | 52.4%-56.8% | 29.4% | 29.2% | 26.0% | 0.844 | 96.6% | 19.6 |
| DDPM 80k, separate noise, stochastic eta=1, EMA | 26.3 ± 0.4 | 3 | ±1.0 | 25.0% | 49.7%-52.1% | 26.0% | 25.8% | 26.2% | 0.185 | 0.0% | - |
| DDPM 80k, shared noise, stochastic eta=1, EMA | 29.0 ± 0.2 | 3 | ±1.0 | 25.0% | 51.4%-55.1% | 28.9% | 28.8% | 26.4% | 0.786 | 90.8% | - |
| DDPM 80k, separate noise, DDIM eta=0, RAW | 81.0 ± 1.7 | 3 | ±0.9 | 25.0% | 89.2%-95.7% | 44.5% | 37.8% | 50.3% | 0.193 | 0.0% | 28.5 |
| DDPM 80k, shared noise, DDIM eta=0, RAW | 83.5 ± 0.7 | 3 | ±0.8 | 25.0% | 91.0%-95.7% | 45.2% | 38.4% | 51.1% | 0.663 | 72.8% | - |
| DDPM 80k, ONE model, 4 noise banks (neg. control), DDIM eta=0, EMA | 24.7 ± 0.6 | 3 | ±0.9 | 25.0% | 49.3%-50.8% | 24.8% | 24.5% | 25.0% | - | - | - |
| DDPM 120k, separate noise, DDIM eta=0, EMA | 25.9 ± 0.1 | 3 | ±1.0 | 25.0% | 50.3%-52.3% | 26.0% | 26.2% | 26.5% | - | - | 16.5 |
| DDPM 120k, shared noise, DDIM eta=0, EMA | 29.5 ± 0.5 | 3 | ±1.0 | 25.0% | 52.4%-56.1% | 29.4% | 28.9% | 26.7% | 0.823 | 94.6% | - |
| DDPM 120k, separate noise, DDIM eta=0, RAW | 58.3 ± 0.4 | 3 | ±1.1 | 25.0% | 74.8%-80.4% | 46.8% | 36.3% | 37.0% | - | - | 26.5 |
| DDPM 120k, shared noise, DDIM eta=0, RAW | 68.3 ± 0.5 | 3 | ±1.0 | 25.0% | 82.1%-86.5% | 50.0% | 38.3% | 38.4% | 0.703 | 82.3% | - |
| DDPM 40k, separate noise, DDIM eta=0, EMA | 25.3 ± 1.0 | 3 | ±1.0 | 25.0% | 49.7%-51.2% | 25.3% | 25.5% | 24.6% | 0.194 | 0.0% | 25.1 |
| DDPM 40k, shared noise, DDIM eta=0, EMA | 28.3 ± 0.2 | 3 | ±1.0 | 25.0% | 52.4%-53.9% | 28.1% | 27.9% | 26.4% | 0.862 | 98.3% | - |
| DDPM 40k, separate noise, DDIM eta=0, RAW | 90.1 ± 0.1 | 3 | ±0.7 | 25.0% | 93.3%-97.4% | 38.6% | 32.8% | 59.3% | - | - | 41.3 |
| DDPM 40k, shared noise, DDIM eta=0, RAW | 90.2 ± 0.1 | 3 | ±0.7 | 25.0% | 94.3%-97.4% | 42.9% | 37.6% | 61.0% | 0.632 | 63.3% | - |
| DDPM 20k, separate noise, DDIM eta=0, EMA | 25.9 ± 0.5 | 3 | ±1.0 | 25.0% | 49.9%-52.0% | 25.8% | 25.9% | 25.8% | 0.210 | 0.0% | 33.8 |
| DDPM 20k, shared noise, DDIM eta=0, EMA | 27.8 ± 0.2 | 3 | ±1.0 | 25.0% | 52.3%-54.2% | 27.7% | 27.6% | 25.2% | 0.877 | 99.2% | - |
| DDPM 20k, separate noise, DDIM eta=0, RAW | 93.3 ± 0.8 | 3 | ±0.5 | 25.0% | 96.8%-98.1% | 48.2% | 34.0% | 53.6% | - | - | 45.7 |
| DDPM 20k, shared noise, DDIM eta=0, RAW | 93.6 ± 1.2 | 3 | ±0.5 | 25.0% | 96.9%-98.2% | 47.3% | 32.9% | 54.8% | 0.716 | 87.7% | - |
| DDPM 80k, separate noise, DDIM eta=0, EMA [01way] | 50.9 | 1 | ±1.5 | 50.0% | 50.9%-50.9% | 51.2% | 51.3% | - | 0.186 | 0.0% | 19.1 |
| DDPM 80k, shared noise, DDIM eta=0, EMA [01way] | 54.6 | 1 | ±1.5 | 50.0% | 54.5%-54.5% | 53.9% | 52.6% | - | 0.844 | 96.6% | 19.6 |

FID ddpm_sep_eta0_ema_120k: source 0 16.24, source 1 17.25, source 2 16.53, source 3 16.17
FID ddpm_sep_eta0_ema_160k: source 0 14.75, source 1 15.46, source 2 15.27, source 3 14.53
FID ddpm_sep_eta0_ema_20k: source 0 32.86, source 1 34.46, source 2 33.82, source 3 34.02
FID ddpm_sep_eta0_ema_40k: source 0 24.25, source 1 25.68, source 2 24.98, source 3 25.39
FID ddpm_sep_eta0_ema_80k: source 0 18.77, source 1 19.86, source 2 19.17, source 3 18.71
FID ddpm_sep_eta0_raw_120k: source 0 22.31, source 1 34.52, source 2 22.13, source 3 26.88
FID ddpm_sep_eta0_raw_160k: source 0 23.89, source 1 22.47, source 2 20.59, source 3 25.36
FID ddpm_sep_eta0_raw_20k: source 0 44.00, source 1 53.38, source 2 42.67, source 3 42.85
FID ddpm_sep_eta0_raw_40k: source 0 31.46, source 1 61.32, source 2 35.58, source 3 37.01
FID ddpm_sep_eta0_raw_80k: source 0 27.45, source 1 26.97, source 2 25.20, source 3 34.41
FID ddpm_shared_eta0_ema_160k: source 0 15.40, source 1 15.70, source 2 16.14, source 3 15.29
FID ddpm_shared_eta0_ema_80k: source 0 19.41, source 1 19.90, source 2 19.67, source 3 19.28
FID gan_sep: source 0 63.57, source 1 61.28, source 2 60.21, source 3 58.13
FID real_test: source 0 3.24
