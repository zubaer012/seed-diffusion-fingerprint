"""Generator checks.
  --fid : FID of each source's images against CIFAR-10 train, using clean-fid's Inception network,
          clean-mode resize and its published CIFAR-10 train statistics (Parmar et al. 2022).
  SSCD  : Zhang et al.'s reproducibility score between sources: the share of same-noise-index pairs whose
          SSCD copy-detection embeddings have cosine similarity > 0.6, plus the mean similarity and the
          pixel MAE. Under separate noise the pairs are unrelated images, which gives the no-match baseline.

python scripts/gen_checks.py --cond ddpm_shared_eta0_ema_80k [--fid] [--no_sscd]
python scripts/gen_checks.py --cond real_test --fid --no_sscd   # sanity check: CIFAR-10 test vs train, expect ~3
"""
import argparse
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA, RESULTS, SAMPLES, Progress, load_cifar_uint8, run_meta, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--cond", required=True)
ap.add_argument("--fid", action="store_true")
ap.add_argument("--no_sscd", action="store_true")
args = ap.parse_args()
dev = "cuda"
out_path = os.path.join(RESULTS, f"gen_{args.cond}.json")
if os.path.exists(out_path):
    print("exists", out_path); raise SystemExit
if args.cond == "real_test":
    srcs = [load_cifar_uint8("test")]
else:
    srcs = [np.load(os.path.join(SAMPLES, f"{args.cond}_s{s}.npy")) for s in range(4)]
res = {"cond": args.cond, "n_per_source": len(srcs[0])}
prog = Progress(f"Generator checks {args.cond} ({'FID + ' if args.fid else ''}{'SSCD' if not args.no_sscd else ''})",
                len(srcs) * (int(args.fid) + int(not args.no_sscd)), unit="source")
done = 0

if args.fid:
    from cleanfid.features import get_reference_statistics
    from cleanfid.inception_torchscript import InceptionV3W
    from cleanfid.resize import build_resizer

    inception = InceptionV3W(os.path.join(DATA, "fid"), download=False).to(dev).eval()
    resize = build_resizer("clean")  # PIL bicubic to 299x299 on float values, no re-quantization
    mu_ref, sigma_ref = get_reference_statistics("cifar10", 32, mode="clean", split="train")

    def frechet_distance(mu1, s1, mu2, s2):
        # ||mu1-mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^1/2); same formula as clean-fid (its own helper calls a
        # scipy argument that SciPy 1.18 removed)
        from scipy import linalg
        covmean = linalg.sqrtm(s1.dot(s2))
        if not np.isfinite(covmean).all():
            off = np.eye(s1.shape[0]) * 1e-6
            covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
        covmean = covmean.real
        d = mu1 - mu2
        return d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean)

    @torch.no_grad()
    def inception_feats(a):
        feats = []
        with ThreadPoolExecutor(8) as ex:
            for i in range(0, len(a), 250):
                batch = np.stack(list(ex.map(resize, a[i:i + 250])))  # (B,299,299,3) float in [0,255]
                x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(dev)
                feats.append(inception(x).cpu().numpy())
        return np.concatenate(feats).astype(np.float64)

    res["fid"] = {}
    for s, a in enumerate(srcs):
        f = inception_feats(a)
        res["fid"][str(s)] = float(frechet_distance(f.mean(0), np.cov(f, rowvar=False), mu_ref, sigma_ref))
        done += 1; prog.update(done, force=True, last_fid=round(res["fid"][str(s)], 2))
        print(f"{args.cond} source {s}: FID {res['fid'][str(s)]:.2f}", flush=True)
    res["fid_mean"] = float(np.mean(list(res["fid"].values())))

if not args.no_sscd:
    sscd = torch.jit.load(os.path.join(DATA, "sscd", "sscd_disc_mixup.torchscript.pt")).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]

    @torch.no_grad()
    def emb(a):
        out = []
        for i in range(0, len(a), 250):
            x = torch.from_numpy(a[i:i + 250]).to(dev).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            out.append(F.normalize(sscd((x - mean) / std), dim=1))
        return torch.cat(out)

    E = []
    for a in srcs:
        E.append(emb(a)); done += 1; prog.update(done, force=True)
    res["pairs"] = {}
    for a, b in itertools.combinations(range(4), 2):
        sim = (E[a] * E[b]).sum(1)
        res["pairs"][f"{a}v{b}"] = {"sscd_mean": float(sim.mean()), "repro_score": float((sim > 0.6).float().mean()),
                                    "pixel_mae": float(np.abs(srcs[a].astype(np.float32) - srcs[b]).mean() / 255)}
    for k in ("sscd_mean", "repro_score", "pixel_mae"):
        res[k] = float(np.mean([v[k] for v in res["pairs"].values()]))
    print(f"{args.cond}: SSCD {res['sscd_mean']:.3f} repro {res['repro_score']:.3f} MAE {res['pixel_mae']:.4f}", flush=True)
res["meta"] = run_meta(args)
save_json(res, out_path)
