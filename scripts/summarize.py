"""Collect results/*.json into results/results_table.md + .csv and draw the plots in plots/.
Safe to run at any time; it uses whatever results exist so far."""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LOGS, PLOTS, RESULTS, SAMPLES


def label(cond):
    fixed = {"gan_sep": "GAN control, separate latents", "gan_shared": "GAN control, shared latents",
             "real_split": "Real CIFAR-10, random 4-way split (neg. control)"}
    if cond in fixed:
        return fixed[cond]
    m = re.match(r"ddpm_(sep|shared|bank)_eta(\d)_(ema|raw)_(\d+k)(_\d+way)?$", cond)
    if not m:
        return cond
    proto, eta, w, ck, way = m.groups()
    p = {"sep": "separate noise", "shared": "shared noise", "bank": "ONE model, 4 noise banks (neg. control)"}[proto]
    s = f"DDPM {ck}, {p}, {'DDIM eta=0' if eta == '0' else 'stochastic eta=1'}, {w.upper()}"
    return s + (f" [{way[1:]}]" if way else "")


def ckpt_k(cond):
    m = re.search(r"_(\d+)k", cond)
    return int(m.group(1)) if m else 0


def sort_key(cond):
    if not cond.startswith("ddpm"):
        return (0, cond)
    return (1 if "way" not in cond else 3, -ckpt_k(cond) if ckpt_k(cond) in (80, 160) else 1000 - ckpt_k(cond),
            "bank" in cond, "raw" in cond, "eta1" in cond, "shared" in cond, cond)


def binom_ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


def load(pattern):
    out = {}
    for f in glob.glob(os.path.join(RESULTS, pattern)):
        with open(f, encoding="utf-8") as fh:
            out[f] = json.load(fh)
    return out


clf = load("clf_*_seed*.json")
by_cond = {}
for f, r in clf.items():
    cond = re.match(r"clf_(.*)_seed\d+\.json", os.path.basename(f)).group(1)
    by_cond.setdefault(cond, []).append(r)

rows = []
for cond in sorted(by_cond, key=sort_key):
    runs = sorted(by_cond[cond], key=lambda r: r["seed"])
    acc = np.array([r["clean"]["acc"] for r in runs])
    row = {"condition": label(cond), "key": cond, "chance": runs[0]["chance"], "n_seeds": len(runs),
           "acc_mean": acc.mean(), "acc_std": acc.std(ddof=1) if len(acc) > 1 else np.nan,
           "ci95": binom_ci(acc.mean(), runs[0]["n_test"]),
           "pairwise_min": np.mean([min(r["clean"]["pairwise"].values()) for r in runs]),
           "pairwise_max": np.mean([max(r["clean"]["pairwise"].values()) for r in runs]),
           "jpeg75": np.mean([r["jpeg75"]["acc"] for r in runs]),
           "blur0.5": np.mean([r["blur0.5"]["acc"] for r in runs]),
           "blur1.0": np.mean([r["blur1.0"]["acc"] for r in runs]),
           "train_acc_final": np.mean([r["history"][-1]["train_acc"] for r in runs]),
           "git_commit": runs[0]["meta"]["git_commit"]}
    base = cond.split("_01way")[0]
    sp = os.path.join(RESULTS, f"spectral_{base}.json")
    if os.path.exists(sp) and "way" not in cond:
        row["spectral"] = json.load(open(sp, encoding="utf-8"))["acc"]
    g = os.path.join(RESULTS, f"gen_{base}.json")
    if os.path.exists(g):
        gj = json.load(open(g, encoding="utf-8"))
        for k in ("sscd_mean", "repro_score", "pixel_mae", "fid_mean"):
            if k in gj:
                row[k] = gj[k]
    rows.append(row)

pct = lambda v: "-" if v is None or pd.isna(v) else f"{100 * v:.1f}%"
if rows:
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_table.csv"), index=False)
    with open(os.path.join(RESULTS, "results_table.md"), "w", encoding="utf-8") as f:
        f.write("| Condition | acc (mean ± std over classifier seeds) | n | 95% CI | chance | pairwise min-max | JPEG-75 | blur σ=1 | "
                "spectral | SSCD sim | repro (>0.6) | FID |\n|" + "---|" * 12 + "\n")
        for r in rows:
            std = "" if pd.isna(r["acc_std"]) else f" ± {100 * r['acc_std']:.1f}"
            fid = f"{r['fid_mean']:.1f}" if "fid_mean" in r and not pd.isna(r.get("fid_mean")) else "-"
            ss = f"{r['sscd_mean']:.3f}" if not pd.isna(r.get("sscd_mean", np.nan)) else "-"
            f.write(f"| {r['condition']} | {100 * r['acc_mean']:.1f}{std} | {r['n_seeds']} | ±{100 * r['ci95']:.1f} | "
                    f"{pct(r['chance'])} | {pct(r['pairwise_min'])}-{pct(r['pairwise_max'])} | {pct(r['jpeg75'])} | "
                    f"{pct(r['blur1.0'])} | {pct(r.get('spectral'))} | {ss} | {pct(r.get('repro_score'))} | {fid} |\n")
        for g in sorted(glob.glob(os.path.join(RESULTS, "gen_*.json"))):
            gj = json.load(open(g, encoding="utf-8"))
            if "fid" in gj:
                f.write(f"\nFID {gj['cond']}: " + ", ".join(f"source {k} {v:.2f}" for k, v in gj["fid"].items()))
        f.write("\n")

    # main bar chart (4-way conditions only)
    d4 = df[df["chance"] == 0.25].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(d4) + 1.2))
    y = np.arange(len(d4))[::-1]
    ax.barh(y, 100 * d4["acc_mean"], xerr=100 * d4["acc_std"].fillna(0), color="#4C72B0", label="ResNet-18 (mean ± std)")
    if "spectral" in d4:
        ax.scatter(100 * d4["spectral"], y, color="#DD8452", zorder=3, label="spectral baseline", marker="D", s=18)
    ax.axvline(25, color="k", ls="--", lw=1, label="chance (25%)")
    ax.set_yticks(y); ax.set_yticklabels(d4["condition"], fontsize=7)
    ax.set_xlim(0, 100); ax.set_xlabel("4-way attribution accuracy on held-out noise indices (%)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "attribution_accuracy.png"), dpi=150); plt.close(fig)

    # confusion matrices (classifier seed 0)
    for cond, runs in by_cond.items():
        r0 = min(runs, key=lambda r: r["seed"])
        c = np.array(r0["clean"]["confusion"]); K = len(c)
        fig, ax = plt.subplots(figsize=(3.2, 3))
        ax.imshow(c / c.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        for i in range(K):
            for j in range(K):
                ax.text(j, i, c[i, j], ha="center", va="center", fontsize=8,
                        color="white" if c[i, j] > c.sum(1)[i] / 2 else "black")
        ax.set_xlabel("predicted source"); ax.set_ylabel("true source"); ax.set_title(label(cond), fontsize=6)
        ax.set_xticks(range(K)); ax.set_yticks(range(K))
        fig.tight_layout(); fig.savefig(os.path.join(PLOTS, f"confusion_{cond}.png"), dpi=150); plt.close(fig)

    # classifier learning curves (train vs val accuracy) for the main conditions and controls
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cond in ("ddpm_sep_eta0_ema_80k", "ddpm_shared_eta0_ema_80k", "gan_shared", "real_split", "ddpm_bank_eta0_ema_80k"):
        for r in by_cond.get(cond, []):
            h = pd.DataFrame(r["history"])
            ln, = ax.plot(h["epoch"], 100 * h["val_acc"], lw=1, label=f"{label(cond)} (val)" if r["seed"] == 0 else None)
            ax.plot(h["epoch"], 100 * h["train_acc"], lw=0.7, ls=":", color=ln.get_color())
    ax.axhline(25, color="k", ls="--", lw=0.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)  [solid: val, dotted: train]"); ax.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "classifier_curves.png"), dpi=150); plt.close(fig)

    # does the fingerprint fade with training? accuracy, reproducibility and FID vs checkpoint
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for (proto, w), (col, ls) in {("sep", "ema"): ("#4C72B0", "-"), ("shared", "ema"): ("#C44E52", "-"),
                                  ("sep", "raw"): ("#4C72B0", ":"), ("shared", "raw"): ("#C44E52", ":")}.items():
        sub = df[df["key"].str.match(rf"ddpm_{proto}_eta0_{w}_\d+k$")].copy()
        if len(sub):
            sub["k"] = sub["key"].map(ckpt_k); sub = sub.sort_values("k")
            name = f"{proto} noise, {w.upper()}"
            axs[0].errorbar(sub["k"], 100 * sub["acc_mean"], yerr=100 * sub["acc_std"].fillna(0), marker="o", ls=ls, color=col, label=name)
            if "repro_score" in sub and proto == "shared":
                ok = sub["repro_score"].notna()
                axs[1].plot(sub["k"][ok], 100 * sub["repro_score"][ok], marker="o", ls=ls, color=col, label=f"repro score, {w.upper()}")
                axs[1].plot(sub["k"][ok], 100 * sub["sscd_mean"][ok], marker="s", ls=ls, color="gray", label=f"mean SSCD x100, {w.upper()}")
            if "fid_mean" in sub:
                ok = sub["fid_mean"].notna()
                axs[2].plot(sub["k"][ok], sub["fid_mean"][ok], marker="o", ls=ls, color=col, label=name)
    axs[0].axhline(25, color="k", ls="--", lw=0.8)
    axs[0].set_title("4-way attribution accuracy (%)", fontsize=8); axs[1].set_title("shared-noise reproducibility (%)", fontsize=8)
    axs[2].set_title("FID (mean of 4 models)", fontsize=8)
    for a in axs:
        a.set_xlabel("training steps (thousands)"); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "vs_training_steps.png"), dpi=150); plt.close(fig)

# training loss curves
fig, ax = plt.subplots(figsize=(5, 3))
for s in range(4):
    p = os.path.join(LOGS, f"ddpm_s{s}.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        ax.plot(d["step"], d["loss"].rolling(20, min_periods=1).mean(), label=f"seed {s}", lw=1)
ax.set_xlabel("step"); ax.set_ylabel("MSE loss (rolling mean)"); ax.set_ylim(0.02, 0.05); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "ddpm_training_loss.png"), dpi=150); plt.close(fig)

# sample grids: same noise index, four sources (rows = sources)
for f0 in glob.glob(os.path.join(SAMPLES, "*_s0.npy")):
    cond = os.path.basename(f0)[:-7]
    fs = [os.path.join(SAMPLES, f"{cond}_s{s}.npy") for s in range(4)]
    if all(map(os.path.exists, fs)):
        A = [np.load(f, mmap_mode="r")[:12] for f in fs]
        grid = np.concatenate([np.concatenate(list(a), 1) for a in A], 0)
        plt.imsave(os.path.join(PLOTS, f"samples_{cond}.png"), np.kron(grid, np.ones((3, 3, 1), np.uint8)))

# mean DCT spectrum of each model minus the 4-model mean (where a fingerprint could live)
for cond in ("ddpm_shared_eta0_ema_80k", "ddpm_sep_eta0_ema_80k", "gan_shared"):
    fs = [os.path.join(SAMPLES, f"{cond}_s{s}.npy") for s in range(4)]
    if all(map(os.path.exists, fs)):
        from scipy.fft import dctn
        spec = [np.log(np.abs(dctn(np.load(f)[:4000].astype(np.float32).mean(3) / 255, axes=(1, 2), norm="ortho")) + 1e-6).mean(0) for f in fs]
        avg = np.mean(spec, 0)
        fig, axs = plt.subplots(1, 4, figsize=(9, 2.4))
        v = max(np.abs(s - avg).max() for s in spec)
        for s, ax in enumerate(axs):
            im = ax.imshow(spec[s] - avg, cmap="RdBu_r", vmin=-v, vmax=v); ax.set_title(f"source {s}", fontsize=8); ax.axis("off")
        fig.colorbar(im, ax=axs, shrink=0.8)
        fig.suptitle(f"Mean log-DCT spectrum minus 4-source mean: {label(cond)}", fontsize=8)
        fig.savefig(os.path.join(PLOTS, f"spectrum_difference_{cond}.png"), dpi=150); plt.close(fig)
print(f"summary written: {len(rows)} conditions", flush=True)
