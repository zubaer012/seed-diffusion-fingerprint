"""Report figures, drawn from results/*.json and samples/*.npy only (needs numpy and matplotlib, not torch).

python scripts/report_figs.py [--samples path/to/samples]    # writes plots/report/*.png
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--samples", default=os.path.join(ROOT, "samples")); args = ap.parse_args()
R, S = os.path.join(ROOT, "results"), args.samples
OUT = os.path.join(ROOT, "plots", "report")
os.makedirs(OUT, exist_ok=True)
SEP, SHARED, GAN, INK, GRID = "#1F6F78", "#B4492D", "#8C8478", "#1E1A16", "#DDDDDD"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "legend.frameon": False, "savefig.dpi": 300})
J = lambda n: json.load(open(os.path.join(R, n), encoding="utf-8"))
def acc(c, key="clean"):
    v = [J(f"clf_{c}_seed{s}.json")[key]["acc"] * 100 for s in range(3)]
    return np.mean(v), np.std(v, ddof=1)
def gen(c, k):
    p = os.path.join(R, f"gen_{c}.json")
    return json.load(open(p, encoding="utf-8")).get(k, np.nan) if os.path.exists(p) else np.nan

# Fig 1: sample grids
def grid(cond):
    A = [np.load(os.path.join(S, f"{cond}_s{s}.npy"), mmap_mode="r")[:8] for s in range(4)]
    pad = 2; H = 4 * 32 + 5 * pad; W = 8 * 32 + 9 * pad
    c = np.full((H, W, 3), 255, np.uint8)
    for r in range(4):
        for k in range(8):
            y0, x0 = pad + r * (32 + pad), pad + k * (32 + pad); c[y0:y0 + 32, x0:x0 + 32] = A[r][k]
    return c
fig, axs = plt.subplots(2, 1, figsize=(3.3, 3.25))
for ax, cond, t in zip(axs, ["ddpm_shared_eta0_ema_80k", "gan_shared"],
                       ["(a) 4 DDPMs (EMA, 80k), shared noise", "(b) 4 DCGANs, shared latents"]):
    ax.imshow(grid(cond), interpolation="nearest"); ax.set_axis_off(); ax.set_title(t, fontsize=9)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig1_grids.png")); plt.close(fig)

# Fig 2: attribution at 80k
groups = [("DCGAN", "gan_sep", "gan_shared"), ("EMA\n" + r"$\eta$=0", "ddpm_sep_eta0_ema_80k", "ddpm_shared_eta0_ema_80k"),
          ("EMA\n" + r"$\eta$=1", "ddpm_sep_eta1_ema_80k", "ddpm_shared_eta1_ema_80k"),
          ("RAW\n" + r"$\eta$=0", "ddpm_sep_eta0_raw_80k", "ddpm_shared_eta0_raw_80k")]
fig, ax = plt.subplots(figsize=(3.3, 2.2))
x = np.arange(len(groups)); w = 0.38
for i, (lab, col) in enumerate((("separate noise", SEP), ("shared noise", SHARED))):
    v = [acc(g[1 + i]) for g in groups]
    ax.bar(x + (i - 0.5) * w, [a for a, _ in v], w * 0.92, yerr=[s for _, s in v], color=col, label=lab,
           capsize=2, error_kw={"lw": 0.7, "ecolor": INK})
    for xi, (a, _) in zip(x + (i - 0.5) * w, v):
        ax.text(xi, a + 2, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
ax.axhline(25, color=INK, ls="--", lw=0.8); ax.text(3.55, 26.5, "chance", ha="right", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylim(0, 112)
ax.set_ylabel("4-way attribution accuracy (%)"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="center", ncol=1, fontsize=7.5, bbox_to_anchor=(0.5, 0.66))
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig2_attribution.png")); plt.close(fig)

# Fig 3: vs training steps
ks = [20, 40, 80, 120, 160]
fig, axs = plt.subplots(2, 1, figsize=(3.3, 4.3))
for proto, col in (("sep", SEP), ("shared", SHARED)):
    for wt, ls, mk in (("raw", ":", "s"), ("ema", "-", "o")):
        v = [acc(f"ddpm_{proto}_eta0_{wt}_{k}k") for k in ks]
        axs[0].errorbar(ks, [a for a, _ in v], yerr=[s for _, s in v], color=col, ls=ls, marker=mk, ms=3.5, lw=1.2,
                        capsize=1.5, label=f"{wt.upper()}, {'separate' if proto == 'sep' else 'shared'}")
axs[0].axhline(25, color=INK, ls="--", lw=0.8); axs[0].set_ylim(15, 100); axs[0].set_xticks(ks)
axs[0].set_xlabel("training steps (thousands)"); axs[0].set_ylabel("4-way accuracy (%)")
axs[0].yaxis.grid(True, color=GRID, lw=0.5); axs[0].legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.3), ncol=2, columnspacing=1.0); axs[0].set_title("(a) attribution", fontsize=9)
axs[1].plot(ks, [gen(f"ddpm_sep_eta0_ema_{k}k", "fid_mean") for k in ks], color=INK, marker="o", ms=3.5, lw=1.2, label="FID, EMA")
axs[1].plot(ks, [gen(f"ddpm_sep_eta0_raw_{k}k", "fid_mean") for k in ks], color=INK, marker="s", ms=3.5, lw=1.2, ls=":", label="FID, RAW")
axs[1].set_ylim(0, 50); axs[1].set_xticks(ks); axs[1].set_xlabel("training steps (thousands)"); axs[1].set_ylabel("FID (lower is better)")
axs[1].yaxis.grid(True, color=GRID, lw=0.5)
a2 = axs[1].twinx(); a2.spines["right"].set_visible(True)
a2.plot(ks, [100 * gen(f"ddpm_shared_eta0_ema_{k}k", "repro_score") for k in ks], color=SHARED, marker="D", ms=3.5, lw=1.2, label="copy rate, EMA shared")
a2.set_ylim(50, 100); a2.set_ylabel("pairs with SSCD > 0.6 (%)", color=SHARED); a2.tick_params(axis="y", colors=SHARED)
h1, l1 = axs[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
axs[1].legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left"); axs[1].set_title("(b) quality and reproducibility", fontsize=9)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig3_steps.png")); plt.close(fig)

# Fig 4: robustness
tests = [("clean", "clean"), ("JPEG-75", "jpeg75"), (r"blur $\sigma$=0.5", "blur0.5"), (r"blur $\sigma$=1", "blur1.0")]
conds = [("DCGAN", "gan_sep", GAN), ("RAW 80k, separate", "ddpm_sep_eta0_raw_80k", SEP), ("EMA 80k, shared", "ddpm_shared_eta0_ema_80k", SHARED)]
fig, ax = plt.subplots(figsize=(3.3, 2.1))
x = np.arange(len(tests)); w = 0.27
for i, (lab, c, col) in enumerate(conds):
    m = [acc(c, k)[0] for _, k in tests]
    ax.bar(x + (i - 1) * w, m, w * 0.92, color=col, label=lab)
    for xi, mi in zip(x + (i - 1) * w, m):
        ax.text(xi, mi + 1.5, f"{mi:.0f}", ha="center", fontsize=6.5)
ax.axhline(25, color=INK, ls="--", lw=0.8); ax.set_xticks(x); ax.set_xticklabels([t for t, _ in tests])
ax.set_ylim(0, 115); ax.set_ylabel("accuracy (%)"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), columnspacing=0.8, handlelength=1.2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig4_robustness.png")); plt.close(fig)
print("ok", os.listdir(OUT))
