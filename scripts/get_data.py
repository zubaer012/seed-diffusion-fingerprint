"""Download everything the code reads from data/ (about 360 MB). Run once after installing:

python scripts/get_data.py

- CIFAR-10 train and test (Hugging Face uoft-cs/cifar10, parquet) -> data/cifar10_{train,test}.npz with
  x = uint8 (N, 32, 32, 3) and y = labels, in the dataset's own order (training reads this order, so keep it)
- Inception weights used by clean-fid -> data/fid/inception-2015-12-05.pt
- SSCD copy-detection model (facebookresearch/sscd, sscd_disc_mixup) -> data/sscd/sscd_disc_mixup.torchscript.pt

The clean-fid CIFAR-10 reference statistics are fetched by clean-fid itself the first time FID is computed.
Files that already exist are left alone, so the script can be re-run safely.
"""
import argparse
import hashlib
import io
import os
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/"
MODELS = [
    ("fid/inception-2015-12-05.pt",
     "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt",
     "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"),
    ("sscd/sscd_disc_mixup.torchscript.pt",
     "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt",
     "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56"),
]


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cifar(split, data):
    import pyarrow.parquet as pq
    from PIL import Image
    out = os.path.join(data, f"cifar10_{split}.npz")
    if os.path.exists(out):
        print("exists", out); return
    pq_path = os.path.join(data, f"cifar10_{split}.parquet")
    if not os.path.exists(pq_path):
        fetch(HF + f"{split}-00000-of-00001.parquet", pq_path)
    d = pq.read_table(pq_path).to_pydict()
    k = [c for c in d if c.startswith("im")][0]  # the image column ("img")
    x = np.stack([np.array(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in d[k]])
    y = np.array(d["label"])
    expected = 50000 if split == "train" else 10000
    assert x.shape == (expected, 32, 32, 3) and x.dtype == np.uint8, x.shape
    np.savez(out, x=x, y=y)
    os.remove(pq_path)  # the .npz is what the code reads
    print(f"wrote {out}: {x.shape}, labels {np.bincount(y).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data"), help="target folder (default: data/)")
    args = ap.parse_args()
    for split in ("train", "test"):
        cifar(split, args.out)
    for rel, url, digest in MODELS:
        path = os.path.join(args.out, rel)
        if not os.path.exists(path):
            fetch(url, path)
        got = sha256(path)
        if got != digest:
            sys.exit(f"checksum mismatch for {path}: {got} (expected {digest})")
        print("ok", path)


if __name__ == "__main__":
    main()
