"""Hand-crafted frequency baseline (Frank et al. 2020): per-channel 2-D DCT log-magnitude spectrum,
standardized, multinomial logistic regression. Same train/test split as classify.py.

python scripts/spectral.py --cond ddpm_shared_eta0_ema_80k
"""
import argparse
import json
import os

import numpy as np
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import N_TRAIN, RESULTS, SAMPLES, load_cifar_uint8

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
args = ap.parse_args()
out_path = os.path.join(RESULTS, f"spectral_{args.cond}.json")
if os.path.exists(out_path):
    raise SystemExit("exists")

if args.cond == "real_split":
    x = load_cifar_uint8()[np.random.default_rng(777).permutation(50000)[:40000]]
    srcs = [x[i * 10000:(i + 1) * 10000] for i in range(4)]
else:
    srcs = [np.load(os.path.join(SAMPLES, f"{args.cond}_s{s}.npy")) for s in range(4)]


def feats(a):
    d = dctn(a.astype(np.float32) / 255.0, axes=(1, 2), norm="ortho")
    return np.log(np.abs(d) + 1e-6).reshape(len(a), -1)


Xtr = np.concatenate([feats(s[:N_TRAIN]) for s in srcs]); ytr = np.repeat(np.arange(4), N_TRAIN)
Xte = np.concatenate([feats(s[N_TRAIN:]) for s in srcs]); yte = np.repeat(np.arange(4), len(srcs[0]) - N_TRAIN)
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=300, C=0.01).fit(sc.transform(Xtr), ytr)
acc = float((clf.predict(sc.transform(Xte)) == yte).mean())
json.dump({"cond": args.cond, "acc": acc}, open(out_path, "w"))
print(f"spectral {args.cond}: {acc:.4f}")
