"""Hand-crafted frequency baseline (after Frank et al. 2020): per-channel 2-D DCT log-magnitude spectrum,
standardized, multinomial logistic regression. Same train / val / test split as classify.py; the L2
strength C is tuned on the val split, then the chosen model is scored once on test.

python scripts/spectral.py --cond ddpm_shared_eta0_ema_80k
"""
import argparse
import os

import numpy as np
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import N_PER_MODEL, N_TRAIN, N_VAL_END, RESULTS, SAMPLES, Progress, real_split_sources, run_meta, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--Cs", default="0.0001,0.001,0.01,0.1,1")
args = ap.parse_args()
out_path = os.path.join(RESULTS, f"spectral_{args.cond}.json")
if os.path.exists(out_path):
    print("exists", out_path); raise SystemExit

srcs = real_split_sources() if args.cond == "real_split" else \
    [np.load(os.path.join(SAMPLES, f"{args.cond}_s{s}.npy")) for s in range(4)]


def feats(a):
    d = dctn(a.astype(np.float32) / 255.0, axes=(1, 2), norm="ortho")  # 32x32 DCT per colour channel
    return np.log(np.abs(d) + 1e-6).reshape(len(a), -1)


def split(lo, hi):
    return np.concatenate([feats(s[lo:hi]) for s in srcs]), np.repeat(np.arange(4), hi - lo)


Xtr, ytr = split(0, N_TRAIN)
Xva, yva = split(N_TRAIN, N_VAL_END)
Xte, yte = split(N_VAL_END, N_PER_MODEL)
sc = StandardScaler().fit(Xtr)
Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
Cs = [float(c) for c in args.Cs.split(",")]
prog = Progress(f"Spectral baseline {args.cond}", len(Cs) + 1, unit="fit")
val, models = {}, {}
for i, C in enumerate(Cs):
    models[C] = LogisticRegression(max_iter=500, C=C).fit(Xtr, ytr)
    val[C] = float((models[C].predict(Xva) == yva).mean())
    prog.update(i + 1, force=True, C=C, val_acc=round(val[C], 4))
best = max(Cs, key=lambda c: val[c])
acc = float((models[best].predict(Xte) == yte).mean())
prog.update(len(Cs) + 1, force=True)
save_json({"cond": args.cond, "acc": acc, "best_C": best, "val_acc_by_C": val, "meta": run_meta(args)}, out_path)
print(f"spectral {args.cond}: test {acc:.4f} (C={best}, val {val[best]:.4f})", flush=True)
