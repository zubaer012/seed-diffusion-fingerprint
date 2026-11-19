"""Slide figures, drawn from results/*.json (nothing typed in by hand). Output: plots/slides/*.png

python scripts/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import PLOTS, RESULTS, SAMPLES

OUT = os.path.join(PLOTS, "slides")
os.makedirs(OUT, exist_ok=True)
INK, SOFT, GRID, PAPER = "#1E1A16", "#5B544B", "#DDD6C8", "#F4F1EA"
SEP, SHARED, GAN, CTRL = "#1F6F78", "#B4492D", "#8C8478", "#B5AEA2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": PAPER, "figure.facecolor": PAPER, "axes.facecolor": PAPER})


def acc(cond):
    a = []
    for s in range(3):
        with open(os.path.join(RESULTS, f"clf_{cond}_seed{s}.json"), encoding="utf-8") as f:
            a.append(json.load(f)["clean"]["acc"])
    return 100 * np.mean(a), 100 * np.std(a, ddof=1)


def rob(cond, key):
    v = []
    for s in range(3):
        with open(os.path.join(RESULTS, f"clf_{cond}_seed{s}.json"), encoding="utf-8") as f:
            v.append(json.load(f)[key]["acc"])
    return 100 * np.mean(v)


def gen(cond, key):
    p = os.path.join(RESULTS, f"gen_{cond}.json")
    if not os.path.exists(p):
        return np.nan
    with open(p, encoding="utf-8") as f:
        return json.load(f).get(key, np.nan)


def bars(ax, groups, title=None):
    x = np.arange(len(groups))
    w = 0.38
    for i, (lab, col) in enumerate((("separate noise", SEP), ("shared noise", SHARED))):
        vals = [acc(g[1 + i]) for g in groups]
        m = [v[0] for v in vals]; e = [v[1] for v in vals]
        b = ax.bar(x + (i - 0.5) * w, m, w * 0.95, yerr=e, color=col, label=lab, capsize=3, error_kw={"ecolor": INK, "lw": 1})
        for xi, mi in zip(x + (i - 0.5) * w, m):
            ax.text(xi, mi + 2, f"{mi:.1f}", ha="center", va="bottom", fontsize=13, color=INK)
    ax.axhline(25, color=INK, ls="--", lw=1.2)
    ax.text(len(groups) - 0.5, 26.5, "chance 25%", ha="right", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 108); ax.set_ylabel("4-way attribution accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=13)


# 1. main result: GAN vs DDPM (EMA), separate vs shared, 80k
fig, ax = plt.subplots(figsize=(10, 6))
bars(ax, [("4 DCGANs", "gan_sep", "gan_shared"), ("4 DDPMs (EMA, 80k)", "ddpm_sep_eta0_ema_80k", "ddpm_shared_eta0_ema_80k")])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "main_result.png"), dpi=200); plt.close(fig)

# 2. EMA vs raw (and eta) at 80k
fig, ax = plt.subplots(figsize=(11, 6))
bars(ax, [("EMA, DDIM eta=0", "ddpm_sep_eta0_ema_80k", "ddpm_shared_eta0_ema_80k"),
          ("EMA, stochastic eta=1", "ddpm_sep_eta1_ema_80k", "ddpm_shared_eta1_ema_80k"),
          ("RAW weights, eta=0", "ddpm_sep_eta0_raw_80k", "ddpm_shared_eta0_raw_80k")])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "ablations.png"), dpi=200); plt.close(fig)

# 3. vs training steps: accuracy (left), FID and reproducibility (right)
ks = [20, 40, 80, 120, 160]
fig, axs = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.15, 1]})
for proto, col in (("sep", SEP), ("shared", SHARED)):
    for w, ls, mk in (("raw", ":", "s"), ("ema", "-", "o")):
        v = [acc(f"ddpm_{proto}_eta0_{w}_{k}k") for k in ks]
        axs[0].errorbar(ks, [a for a, _ in v], yerr=[s for _, s in v], color=col, ls=ls, marker=mk, lw=2.2, ms=8,
                        label=f"{w.upper()}, {'separate' if proto == 'sep' else 'shared'} noise")
axs[0].axhline(25, color=INK, ls="--", lw=1.2); axs[0].text(160, 22, "chance 25%", ha="right", va="top", fontsize=12, color=INK)
axs[0].set_ylim(15, 100); axs[0].set_xlabel("training steps (thousands)"); axs[0].set_ylabel("4-way attribution accuracy (%)")
axs[0].set_xticks(ks); axs[0].yaxis.grid(True, color=GRID); axs[0].legend(frameon=False, fontsize=12, loc="upper right")
fe = [gen(f"ddpm_sep_eta0_ema_{k}k", "fid_mean") for k in ks]
fr = [gen(f"ddpm_sep_eta0_raw_{k}k", "fid_mean") for k in ks]
rp = [100 * gen(f"ddpm_shared_eta0_ema_{k}k", "repro_score") for k in ks]
axs[1].plot(ks, fe, color=INK, marker="o", lw=2.2, ms=8, label="FID, EMA")
axs[1].plot(ks, fr, color=INK, marker="s", ls=":", lw=2.2, ms=8, label="FID, RAW")
axs[1].set_ylabel("FID vs CIFAR-10 train (lower is better)"); axs[1].set_xlabel("training steps (thousands)"); axs[1].set_xticks(ks)
axs[1].set_ylim(0, 50); axs[1].yaxis.grid(True, color=GRID)
ax2 = axs[1].twinx(); ax2.spines["right"].set_visible(True)
ax2.plot(ks, rp, color=SHARED, marker="D", lw=2.2, ms=8, label="reproducibility, EMA (shared noise)")
ax2.set_ylim(50, 100); ax2.set_ylabel("pairs with SSCD > 0.6 (%)", color=SHARED); ax2.tick_params(axis="y", colors=SHARED)
h1, l1 = axs[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
axs[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=12, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "vs_steps.png"), dpi=200); plt.close(fig)

# 4. robustness of the raw-weight fingerprint (80k, separate noise) vs GAN
fig, ax = plt.subplots(figsize=(10, 6))
conds = [("4 DCGANs", "gan_sep", GAN), ("4 DDPMs, RAW 80k", "ddpm_sep_eta0_raw_80k", SEP)]
tests = [("clean", None), ("JPEG-75", "jpeg75"), ("blur σ=0.5", "blur0.5"), ("blur σ=1", "blur1.0")]
x = np.arange(len(tests)); w = 0.38
for i, (lab, c, col) in enumerate(conds):
    m = [acc(c)[0] if k is None else rob(c, k) for _, k in tests]
    ax.bar(x + (i - 0.5) * w, m, w * 0.95, color=col, label=lab)
    for xi, mi in zip(x + (i - 0.5) * w, m):
        ax.text(xi, mi + 1.5, f"{mi:.0f}", ha="center", fontsize=13, color=INK)
ax.axhline(25, color=INK, ls="--", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels([t for t, _ in tests]); ax.set_ylim(0, 108)
ax.set_ylabel("accuracy (%), classifier trained on clean"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "robustness.png"), dpi=200); plt.close(fig)

# 5. sample grid: same 8 noise vectors through the four models (rows), EMA 80k shared noise; and GAN shared
for cond, name in (("ddpm_shared_eta0_ema_80k", "grid_ddpm_shared.png"), ("gan_shared", "grid_gan_shared.png"),
                   ("ddpm_shared_eta0_raw_80k", "grid_ddpm_raw_shared.png")):
    A = [np.load(os.path.join(SAMPLES, f"{cond}_s{s}.npy"), mmap_mode="r")[:8] for s in range(4)]
    pad = 4
    H = 4 * 32 + 5 * pad; W = 8 * 32 + 9 * pad
    canvas = np.full((H, W, 3), (244, 241, 234), np.uint8)  # PAPER
    for r in range(4):
        for c in range(8):
            y0, x0 = pad + r * (32 + pad), pad + c * (32 + pad)
            canvas[y0:y0 + 32, x0:x0 + 32] = A[r][c]
    plt.imsave(os.path.join(OUT, name), np.kron(canvas, np.ones((6, 6, 1), np.uint8)))
print("figures written to", OUT)
