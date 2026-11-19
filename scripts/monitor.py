"""Live progress window for the experiment pipeline. Only reads files, so closing it never affects the run.

python scripts/monitor.py [--smoke]     (or double-click WATCH_PROGRESS.bat)
"""
import argparse
import datetime
import json
import os
import subprocess
import time

import psutil
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--once", action="store_true")
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "smoke" if args.smoke else "", "logs")
STALL_WARN = 10 * 60


def read_json(name):
    for _ in range(3):
        try:
            with open(os.path.join(LOGS, name), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(0.05)
    return None


def hms(sec):
    if sec is None or sec != sec or sec < 0:
        return "--"
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def clock(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%a %I:%M %p")


_gpu = {"t": 0, "text": ""}


def gpu():
    if time.time() - _gpu["t"] > 5:
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().split(", ")
            _gpu["text"] = f"GPU {q[0]}% busy | memory {int(q[1]) / 1024:.1f}/{int(q[2]) / 1024:.0f} GB | {q[3]} C | {float(q[4]):.0f} W"
        except Exception as e:
            _gpu["text"] = f"GPU: nvidia-smi unavailable ({e})"
        _gpu["t"] = time.time()
    return _gpu["text"]


def log_lines(n):
    try:
        with open(os.path.join(LOGS, "pipeline.log"), encoding="utf-8", errors="replace") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 200_000))
            return [l.rstrip("\n") for l in f.readlines()]
    except OSError:
        return []


def render():
    st, pr = read_json("status.json"), read_json("progress.json")
    now = time.time()
    if st is None:
        return Panel(Text("Waiting for the pipeline to start (no logs/status.json yet)...", style="yellow"),
                     title="Seed-fingerprint experiments")
    stages = st["stages"]
    n = len(stages)
    finished = [s for s in stages if s["state"] in ("done", "skipped")]
    alive = psutil.pid_exists(st["pid"])
    state = st["state"]
    cur = stages[st["current"]] if st.get("current") is not None else None
    hb_age = now - pr["updated"] if pr else None
    cur_age = now - cur["started"] if cur and cur.get("started") else None
    quiet = min(x for x in (hb_age, cur_age) if x is not None) if (hb_age or cur_age) else None

    # banner
    if state == "running" and not alive:
        banner = Text(" PIPELINE PROCESS IS NOT RUNNING (it died). Results so far are kept; tell Claude. ", style="bold white on red")
    elif state == "running" and quiet is not None and quiet > STALL_WARN:
        banner = Text(f" WARNING: no progress update for {hms(quiet)} - possibly STALLED (auto-retry after 20 min) ",
                      style="bold black on yellow")
    elif state == "running":
        banner = Text(" RUNNING - everything looks healthy ", style="bold white on green")
    elif state == "done":
        banner = Text(" ALL DONE ", style="bold white on blue")
    elif state == "failed":
        banner = Text(f" {st.get('message', 'FAILED')} - pipeline stopped ", style="bold white on red")
    else:
        banner = Text(f" {state.upper()}: {st.get('message', '')} ", style="bold black on yellow")

    # overall progress and ETA (stage estimates, rescaled by how fast finished stages actually ran)
    ran = [s for s in stages if s["state"] == "done" and s.get("ended") and s.get("started")]
    est_done = sum(s["est"] for s in ran)
    speed = (sum(s["ended"] - s["started"] for s in ran) / est_done) if est_done > 600 else 1.0
    speed = min(max(speed, 0.5), 2.0)
    # pending stages whose outputs already exist will be skipped, so they cost nothing
    remaining = sum(s["est"] for s in stages if s["state"] == "pending"
                    and not (s["outputs"] and all(os.path.exists(o) for o in s["outputs"]))) * speed
    cur_left = None
    if cur and state == "running" and pr and pr.get("total") and pr["done"] > 0 and pr.get("started"):
        el = now - pr["started"]
        cur_left = el / pr["done"] * (pr["total"] - pr["done"])
        remaining += cur_left
    elif cur and state == "running":
        remaining += cur["est"] * speed
    overall = Table.grid(padding=(0, 1))
    overall.add_row(Text("Overall", style="bold"), ProgressBar(total=n, completed=len(finished), width=50),
                    Text(f"{len(finished)}/{n} stages"))
    elapsed = now - st["started"]
    eta_txt = f"elapsed {hms(elapsed)} | remaining ~{hms(remaining)} | expected finish ~{clock(now + remaining)}" \
        if state == "running" else f"elapsed {hms((st.get('updated') or now) - st['started'])}"
    rows = [banner, Text(""), overall, Text(eta_txt, style="dim"), Text("")]

    # current stage
    if cur and state == "running":
        rows.append(Text(f"Now: [{st['current'] + 1}/{n}] {cur['name']}" + (f"  (attempt {cur.get('attempt')})" if cur.get("attempt", 1) > 1 else ""),
                         style="bold cyan"))
        if pr:
            g = Table.grid(padding=(0, 1))
            frac = pr["done"] / pr["total"] if pr["total"] else 0
            g.add_row(ProgressBar(total=pr["total"], completed=pr["done"], width=50),
                      Text(f"{100 * frac:5.1f}%  {pr['done']:,}/{pr['total']:,} {pr['unit']}"))
            rows.append(Text(pr["task"], style="cyan"))
            rows.append(g)
            m = "  ".join(f"{k}={v}" for k, v in pr.get("metrics", {}).items())
            rows.append(Text(f"this stage: elapsed {hms(now - pr['started'])}, left ~{hms(cur_left)} | {m}", style="dim"))
            rows.append(Text(f"last heartbeat {hms(hb_age)} ago", style="green" if hb_age < 120 else "yellow"))
        else:
            rows.append(Text("starting up (loading data / compiling)...", style="dim"))
    rows.append(Text(""))

    # stage groups
    grp = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    grp.add_column("Part"); grp.add_column("Stages"); grp.add_column("Status")
    order = []
    for s in stages:
        if s["group"] not in order:
            order.append(s["group"])
    for gname in order:
        ss = [s for s in stages if s["group"] == gname]
        d = sum(s["state"] in ("done", "skipped") for s in ss)
        if any(s["state"] == "failed" and not s["optional"] for s in ss):
            stt = Text("FAILED", style="bold red")
        elif any(s["state"] == "running" for s in ss):
            stt = Text("running", style="bold cyan")
        elif d == len(ss):
            stt = Text("done", style="green")
        elif any(s["state"] == "failed" for s in ss):
            stt = Text("done (an optional step failed)", style="yellow")
        else:
            stt = Text("waiting", style="dim")
        grp.add_row(gname, f"{d}/{len(ss)}", stt)
    rows.append(grp)

    lines = log_lines(400)
    keys = ("test acc", "FID", "SSCD", "spectral ", "DDIM test", "already")
    results = [l for l in lines if any(k in l for k in keys)][-8:]
    if results:
        rows += [Text(""), Text("Latest results", style="bold")] + [Text("  " + l[:150]) for l in results]
    if state == "failed" and st.get("error_tail"):
        rows += [Text(""), Text("Error (end of log):", style="bold red")] + [Text("  " + l.rstrip()[:150], style="red") for l in st["error_tail"][-14:]]
    else:
        rows += [Text(""), Text("Log (logs/pipeline.log)", style="bold")] + [Text("  " + l[:150], style="dim") for l in lines[-6:]]
    rows += [Text(""), Text(gpu(), style="magenta"),
             Text(f"updated {datetime.datetime.now():%I:%M:%S %p} | closing this window does NOT stop the run", style="dim")]
    title = "Seed-fingerprint experiments" + (" - SMOKE TEST" if st.get("smoke") else "")
    return Panel(Group(*rows), title=title, border_style="red" if state == "failed" else "green")


if args.once:  # print one frame and exit (for checking from a shell)
    from rich.console import Console
    Console(width=150).print(render())
    raise SystemExit
with Live(render(), refresh_per_second=1, screen=False, transient=False) as live:
    while True:
        time.sleep(2)
        try:
            live.update(render())
        except Exception as e:  # never let a display glitch kill the window
            live.update(Panel(Text(f"monitor error: {e}; retrying", style="yellow")))
