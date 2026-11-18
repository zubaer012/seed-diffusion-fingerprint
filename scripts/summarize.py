"""Collect results/*.json into results/results_table.md + .csv and draw plots into plots/."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LOGS, PLOTS, RESULTS, SAMPLES

LABELS = {
    "ddpm_sep_eta0_ema_80k": "DDPM, separate noise (main)",
    "ddpm_shared_eta0_ema_80k": "DDPM, shared noise (main, A1)",
    "ddpm_sep_eta1_ema_80k": "DDPM, separate, stochastic eta=1 (A2)",
    "ddpm_shared_eta1_ema_80k": "DDPM, shared, stochastic eta=1 (A2)",
    "ddpm_sep_eta0_raw_80k": "DDPM, separate, raw weights (A3)",
    "ddpm_shared_eta0_raw_80k": "DDPM, shared, raw weights (A3)",
    "ddpm_shared_eta0_ema_20k": "DDPM, shared, 20k-step checkpoint",
    "ddpm_shared_eta0_ema_40k": "DDPM, shared, 40k-step checkpoint",
    "ddpm_sep_eta0_ema_20k": "DDPM, separate, 20k-step checkpoint",
    "ddpm_sep_eta0_ema_40k": "DDPM, separate, 40k-step checkpoint",
    "gan_sep": "GAN control, separate latents",
    "gan_shared": "GAN control, shared latents",
    "real_split": "Real CIFAR-10 random split (neg. control)",
}
ORDER = list(LABELS)


def binom_ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


rows = []
for cond in ORDER:
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RESULTS, f"clf_{cond}_seed*.json")))]
    if not runs:
        continue
    acc = np.array([r["clean"]["acc"] for r in runs])
    row = {"condition": LABELS[cond], "key": cond, "n_seeds": len(runs),
           "acc_mean": acc.mean(), "acc_std": acc.std(ddof=1) if len(acc) > 1 else 0.0,
           "ci95": binom_ci(acc.mean(), runs[0]["n_test"]),
           "pairwise_min": np.mean([min(r["clean"]["pairwise"].values()) for r in runs]),
           "pairwise_mean": np.mean([np.mean(list(r["clean"]["pairwise"].values())) for r in runs]),
           "jpeg75": np.mean([r["jpeg75"]["acc"] for r in runs]),
           "blur0.5": np.mean([r["blur0.5"]["acc"] for r in runs]),
           "blur1.0": np.mean([r["blur1.0"]["acc"] for r in runs])}
    sp = os.path.join(RESULTS, f"spectral_{cond}.json")
    row["spectral"] = json.load(open(sp))["acc"] if os.path.exists(sp) else np.nan
    g = os.path.join(RESULTS, f"gen_{cond}.json")
    if os.path.exists(g):
        gj = json.load(open(g))
        row["sscd_sim"], row["repro_score"], row["pixel_mae"] = gj["sscd_mean"], gj["repro_score"], gj["pixel_mae"]
        if "fid" in gj:
            row["fid_mean"] = np.mean(list(gj["fid"].values()))
    rows.append(row)
    # confusion matrix of seed-0 classifier
    c = np.array(runs[0]["clean"]["confusion"])
    fig, ax = plt.subplots(figsize=(3.2, 3))
    ax.imshow(c / c.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, c[i, j], ha="center", va="center", fontsize=8, color="white" if c[i, j] > c.sum(1)[i] / 2 else "black")
    ax.set_xlabel("predicted source"); ax.set_ylabel("true source"); ax.set_title(LABELS[cond], fontsize=7)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, f"confusion_{cond}.png"), dpi=150); plt.close(fig)

if rows:
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_table.csv"), index=False)
    with open(os.path.join(RESULTS, "results_table.md"), "w") as f:
        f.write("| Condition | 4-way acc (mean ± std, 3 seeds) | 95% CI | min pairwise | JPEG-75 | blur σ=1 | spectral baseline | SSCD sim | repro score |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            fmt = lambda k: f"{100 * r[k]:.1f}%" if k in r and not pd.isna(r[k]) else "–"
            sscd = f"{r['sscd_sim']:.3f}" if not pd.isna(r.get("sscd_sim", np.nan)) else "–"
            f.write(f"| {r['condition']} | {100 * r['acc_mean']:.1f} ± {100 * r['acc_std']:.1f}% | ±{100 * r['ci95']:.1f} | "
                    f"{fmt('pairwise_min')} | {fmt('jpeg75')} | {fmt('blur1.0')} | {fmt('spectral')} | "
                    f"{sscd} | {fmt('repro_score')} |\n")
        f.write("\nChance = 25%. FID (separate noise, EMA, 80k): "
                + (f"{df['fid_mean'].dropna().iloc[0]:.1f}" if "fid_mean" in df and df["fid_mean"].notna().any() else "pending") + "\n")
    # bar chart
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(df) + 1))
    y = np.arange(len(df))[::-1]
    ax.barh(y, 100 * df["acc_mean"], xerr=100 * df["acc_std"], color="#4C72B0", label="ResNet-18")
    ax.scatter(100 * df["spectral"], y, color="#DD8452", zorder=3, label="spectral baseline", marker="D")
    ax.axvline(25, color="k", ls="--", lw=1, label="chance (25%)")
    ax.set_yticks(y); ax.set_yticklabels(df["condition"], fontsize=8)
    ax.set_xlim(0, 100); ax.set_xlabel("4-way attribution accuracy (%)"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "attribution_accuracy.png"), dpi=150); plt.close(fig)

# training loss curves
fig, ax = plt.subplots(figsize=(5, 3))
for s in range(4):
    p = os.path.join(LOGS, f"ddpm_s{s}.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        ax.plot(d["step"], d["loss"].rolling(20, min_periods=1).mean(), label=f"seed {s}", lw=1)
ax.set_xlabel("step"); ax.set_ylabel("MSE loss"); ax.set_ylim(0.02, 0.05); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "ddpm_training_loss.png"), dpi=150); plt.close(fig)

# sample grids: same noise index, four models (rows = models)
for cond in ("ddpm_shared_eta0_ema_80k", "ddpm_sep_eta0_ema_80k", "gan_shared"):
    fs = [os.path.join(SAMPLES, f"{cond}_s{s}.npy") for s in range(4)]
    if all(map(os.path.exists, fs)):
        A = [np.load(f, mmap_mode="r")[:12] for f in fs]
        grid = np.concatenate([np.concatenate(list(a), 1) for a in A], 0)
        plt.imsave(os.path.join(PLOTS, f"samples_{cond}.png"), np.kron(grid, np.ones((3, 3, 1), np.uint8)))

# mean DCT spectrum difference of each model from the 4-model average (where the fingerprint lives)
fs = [os.path.join(SAMPLES, f"ddpm_shared_eta0_ema_80k_s{s}.npy") for s in range(4)]
if all(map(os.path.exists, fs)):
    from scipy.fft import dctn
    spec = [np.log(np.abs(dctn(np.load(f)[:4000].astype(np.float32).mean(3) / 255, axes=(1, 2), norm="ortho")) + 1e-6).mean(0) for f in fs]
    avg = np.mean(spec, 0)
    fig, axs = plt.subplots(1, 4, figsize=(9, 2.4))
    v = max(np.abs(s - avg).max() for s in spec)
    for s, ax in enumerate(axs):
        im = ax.imshow(spec[s] - avg, cmap="RdBu_r", vmin=-v, vmax=v); ax.set_title(f"seed {s}", fontsize=8); ax.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.8); fig.suptitle("Mean log-DCT spectrum minus 4-model mean (shared noise)", fontsize=8)
    fig.savefig(os.path.join(PLOTS, "spectrum_difference_shared.png"), dpi=150); plt.close(fig)
print("summary written")
