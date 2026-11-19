"""Runs every experiment in order, one GPU job at a time, and writes logs/status.json for the live
monitor (scripts/monitor.py). Resumable: a stage whose outputs already exist is skipped, and DDPM
training resumes exactly from its last checkpoint. A failed stage is retried once; if it fails again the
pipeline stops and the monitor shows FAILED with the error. A stage whose progress heartbeat goes quiet
for 20 minutes is treated as hung, killed and retried.

python scripts/pipeline.py            # the real run
python scripts/pipeline.py --smoke    # tiny end-to-end run into smoke/ (a few minutes)
Create logs/STOP to stop after killing the current stage.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "smoke") if args.smoke else ROOT
LOGS = os.path.join(OUT, "logs")
os.makedirs(LOGS, exist_ok=True)
PY = sys.executable
ENV = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
           TRITON_DEFAULT_FP_FUSION="1", GENAI_OUT=OUT, GENAI_SMOKE="1" if args.smoke else "0")
K = 1 if args.smoke else 1000  # what one "k" of training steps means
STALL_LIMIT = 20 * 60


def p(*parts):
    return os.path.join(OUT, *parts)


stages = []


def stage(group, name, cmd, outputs, est, optional=False):
    stages.append({"group": group, "name": name, "cmd": [PY, os.path.join(ROOT, "scripts", cmd[0])] + cmd[1:],
                   "outputs": outputs, "est": est, "optional": optional, "state": "pending"})


def train(seed, k, group):
    extra = ["--no_compile", "--ckpt_every", "20"] if args.smoke else []
    stage(group, f"Train DDPM seed {seed} to {k}k steps",
          ["train_ddpm.py", "--seed", str(seed), "--steps", str(k * K),
           "--save_at", ",".join(str(x * K) for x in (20, 40, 80, 120))] + extra,
          [p("checkpoints", f"ddpm_s{seed}", f"step{k * K}.pt")], 3300 if k == 80 else 3300)


def condition(group, cond, seeds="0,1,2,3", fid=False, sscd=True, spectral=True, clf_seeds=(0, 1, 2)):
    n = len(seeds.split(","))
    if cond.startswith(("sep", "shared", "bank")):
        stage(group, f"Sample {cond}", ["sample_ddpm.py", "--cond", cond, "--seeds", seeds],
              [p("samples", f"ddpm_{cond}_s{s}.npy") for s in seeds.split(",")], 150 * n)
        cond = "ddpm_" + cond
    for c in clf_seeds:
        stage(group, f"Classifier {cond} seed {c}", ["classify.py", "--cond", cond, "--seed", str(c)],
              [p("results", f"clf_{cond}_seed{c}.json")], 90)
    if spectral:
        stage(group, f"Spectral baseline {cond}", ["spectral.py", "--cond", cond], [p("results", f"spectral_{cond}.json")], 150)
    if fid or sscd:
        stage(group, f"Generator checks {cond}", ["gen_checks.py", "--cond", cond] + (["--fid"] if fid else []) +
              ([] if sscd else ["--no_sscd"]), [p("results", f"gen_{cond}.json")], 60 + (150 if fid else 0))


def summarize(group):
    stage(group, "Update results table and plots", ["summarize.py"], [], 30, optional=True)


# ---------------------------------------------------------------- the plan, in priority order
G = "0. Checks"
stage(G, "Test: my DDIM loop matches diffusers DDIMScheduler", ["test_ddim.py"], [], 20)
stage(G, "Test: stop + resume training gives the identical model", ["test_resume.py"], [], 60)
stage(G, "Sanity check: FID of real CIFAR-10 test vs train (expect ~3)",
      ["gen_checks.py", "--cond", "real_test", "--fid", "--no_sscd"], [p("results", "gen_real_test.json")], 40)
G = "1. GAN positive control + real-image negative control"
for s in range(4):
    stage(G, f"Train DCGAN seed {s} (+ samples)", ["train_dcgan.py", "--seed", str(s)],
          [p("samples", f"gan_shared_s{s}.npy"), p("checkpoints", f"dcgan_s{s}.pt")], 70)
condition(G, "gan_sep", fid=True, sscd=True)
condition(G, "gan_shared", fid=False, sscd=True)
condition(G, "real_split", fid=False, sscd=False)
summarize(G)
G = "2. Train DDPM seeds 0-1 to 80k"
train(0, 80, G); train(1, 80, G)
G = "3. Early 2-model check (seeds 0 vs 1)"
for cond in ("shared_eta0_ema_80k", "sep_eta0_ema_80k"):
    stage(G, f"Sample {cond} (seeds 0,1)", ["sample_ddpm.py", "--cond", cond, "--seeds", "0,1"],
          [p("samples", f"ddpm_{cond}_s{s}.npy") for s in (0, 1)], 300)
    stage(G, f"Classifier ddpm_{cond} seeds 0 vs 1", ["classify.py", "--cond", f"ddpm_{cond}", "--seed", "0", "--sources", "0,1"],
          [p("results", f"clf_ddpm_{cond}_01way_seed0.json")], 60)
summarize(G)
G = "4. Train DDPM seeds 2-3 to 80k"
train(2, 80, G); train(3, 80, G)
G = "5. A1 main result: separate vs shared noise (80k)"
condition(G, "sep_eta0_ema_80k", fid=True); condition(G, "shared_eta0_ema_80k", fid=True); summarize(G)
G = "6. A2 sampler randomness: eta=1 (80k)"
condition(G, "sep_eta1_ema_80k"); condition(G, "shared_eta1_ema_80k"); summarize(G)
G = "7. A3 EMA vs raw weights (80k)"
condition(G, "sep_eta0_raw_80k", fid=True); condition(G, "shared_eta0_raw_80k"); summarize(G)
G = "8. Control: one model, four noise banks"
condition(G, "bank_eta0_ema_80k", fid=False, sscd=False); summarize(G)
G = "9. Checkpoints 20k / 40k"
for ck in ("20k", "40k"):
    condition(G, f"sep_eta0_ema_{ck}", fid=True); condition(G, f"shared_eta0_ema_{ck}")
summarize(G)
G = "10. Continue all four DDPMs to 160k"
for s in range(4):
    train(s, 160, G)
G = "11. Main result + ablations at 160k"
condition(G, "sep_eta0_ema_160k", fid=True); condition(G, "shared_eta0_ema_160k", fid=True); summarize(G)
condition(G, "sep_eta1_ema_160k"); condition(G, "shared_eta1_ema_160k"); summarize(G)
condition(G, "sep_eta0_raw_160k", fid=True); condition(G, "shared_eta0_raw_160k"); summarize(G)
G = "12. Final summary"
summarize(G)
# Added Nov 19 after the first full run: raw-weight accuracy fell from 81% (80k) to 57% (160k), with one
# checkpoint per point. More raw checkpoints show whether that is a trend; 120k EMA completes the EMA curve.
G = "13. Follow-up: raw weights at 20k / 40k / 120k (+ EMA 120k)"
for ck in ("20k", "40k", "120k"):
    condition(G, f"sep_eta0_raw_{ck}", fid=True, sscd=False); condition(G, f"shared_eta0_raw_{ck}")
    summarize(G)
condition(G, "sep_eta0_ema_120k", fid=True, sscd=False); condition(G, "shared_eta0_ema_120k"); summarize(G)

if args.smoke:  # keep the smoke run short: one classifier seed per condition
    stages = [s for s in stages if not (s["name"].startswith("Classifier") and s["name"].endswith(("seed 1", "seed 2")))]

# ---------------------------------------------------------------- runner
status_path, log_path = os.path.join(LOGS, "status.json"), os.path.join(LOGS, "pipeline.log")
lock_path, stop_path, prog_path = os.path.join(LOGS, "pipeline.lock"), os.path.join(LOGS, "STOP"), os.path.join(LOGS, "progress.json")
if os.path.exists(lock_path):
    try:
        other = int(open(lock_path).read().strip())
        if psutil.pid_exists(other) and "python" in psutil.Process(other).name().lower() and other != os.getpid():
            sys.exit(f"another pipeline is already running (pid {other})")
    except (ValueError, psutil.Error):
        pass
open(lock_path, "w").write(str(os.getpid()))
if os.path.exists(stop_path):
    os.remove(stop_path)
status = {"pid": os.getpid(), "smoke": args.smoke, "started": time.time(), "state": "running", "stages": stages,
          "current": None, "message": ""}


def write_status():
    status["updated"] = time.time()
    tmp = status_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=1)
    for _ in range(20):
        try:
            os.replace(tmp, status_path); return
        except PermissionError:  # monitor holds the file for a moment
            time.sleep(0.1)


def log(msg):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def tail(n=15):
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return f.readlines()[-n:]
    except OSError:
        return []


def run_stage(i, st):
    """Run one stage; returns 'done', 'failed', 'stalled' or 'stopped'."""
    if os.path.exists(prog_path):
        os.remove(prog_path)
    log(f"\n===== [{i + 1}/{len(stages)}] {st['name']}  ({datetime.datetime.now():%Y-%m-%d %H:%M:%S})")
    with open(log_path, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(st["cmd"], cwd=ROOT, env=ENV, stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        st["child_pid"] = proc.pid
        t_start = time.time()
        while proc.poll() is None:
            time.sleep(3)
            write_status()
            if os.path.exists(stop_path):
                psutil.Process(proc.pid).kill(); proc.wait(); return "stopped"
            try:
                hb = json.load(open(prog_path, encoding="utf-8"))["updated"]
            except (OSError, ValueError, KeyError):
                hb = t_start
            if time.time() - max(hb, t_start) > STALL_LIMIT:
                log(f"!! no progress for {STALL_LIMIT // 60} min - killing the stage")
                psutil.Process(proc.pid).kill(); proc.wait(); return "stalled"
    if proc.returncode != 0:
        return "failed"
    missing = [o for o in st["outputs"] if not os.path.exists(o)]
    if missing:
        log(f"!! stage exited 0 but these outputs are missing: {missing}")
        return "failed"
    return "done"


log(f"\n########## pipeline started {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (pid {os.getpid()}, "
    f"{'SMOKE TEST' if args.smoke else 'full run'}, {len(stages)} stages)")
write_status()
for i, st in enumerate(stages):
    status["current"] = i
    if st["outputs"] and all(os.path.exists(o) for o in st["outputs"]):
        st["state"] = "skipped"; write_status(); continue
    for attempt in (1, 2):
        st["state"], st["attempt"], st["started"] = "running", attempt, time.time()
        write_status()
        result = run_stage(i, st)
        st["ended"] = time.time()
        if result in ("done", "stopped"):
            break
        log(f"!! stage {result} (attempt {attempt})" + (" - retrying once" if attempt == 1 else ""))
    if result == "stopped":
        st["state"] = "stopped"; status["state"] = "stopped"; status["message"] = "stopped by user (logs/STOP)"
        log("pipeline stopped by user"); write_status(); break
    if result != "done":
        st["state"] = "failed"
        if st["optional"]:
            log(f"!! optional stage failed, continuing: {st['name']}"); write_status(); continue
        status["state"] = "failed"
        status["message"] = f"FAILED: {st['name']}"
        status["error_tail"] = tail(25)
        log(f"########## PIPELINE FAILED at: {st['name']}"); write_status()
        break
    st["state"] = "done"
    write_status()
else:
    status["state"] = "done"; status["current"] = None
    log(f"########## pipeline finished {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"); write_status()
try:
    os.remove(lock_path)
except OSError:
    pass
sys.exit(0 if status["state"] == "done" else 1)
