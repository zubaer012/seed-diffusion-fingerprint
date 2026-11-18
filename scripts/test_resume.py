"""Check that stopping and resuming DDPM training gives the same model as one uninterrupted run.
Trains seed 7 for 60 steps straight, and again as 30 + resume to 60 (each in its own temp folder),
then compares the weights. Uses no torch.compile so the comparison is not blurred by kernel choice.

python scripts/test_resume.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = tempfile.mkdtemp(prefix="resume_test_")


def run(out, steps):
    env = dict(os.environ, GENAI_OUT=out, GENAI_SMOKE="1", PYTHONWARNINGS="ignore")
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train_ddpm.py"), "--seed", "7", "--steps", str(steps),
           "--no_compile", "--ckpt_every", "10", "--save_at", "", "--warmup", "20"]
    subprocess.run(cmd, env=env, check=True, capture_output=True)


a, b = os.path.join(base, "straight"), os.path.join(base, "resumed")
run(a, 60)
run(b, 30); run(b, 60)
ma = torch.load(os.path.join(a, "checkpoints", "ddpm_s7", "step60.pt"), weights_only=False)
mb = torch.load(os.path.join(b, "checkpoints", "ddpm_s7", "step60.pt"), weights_only=False)
diff = max((ma["model"][k].float() - mb["model"][k].float()).abs().max().item() for k in ma["model"])
scale = max(ma["model"][k].float().abs().max().item() for k in ma["model"])
print(f"max weight difference straight vs resumed after 60 steps: {diff:.2e} (largest weight {scale:.2f})")
shutil.rmtree(base, ignore_errors=True)
assert diff < 1e-5, "resumed run diverged from the uninterrupted run"
print("resume test passed")
