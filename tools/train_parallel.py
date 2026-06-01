#!/usr/bin/env python3
"""
Parallel Training Launcher for SPAR-Det on Kaggle (T4 x2).

Launches Baseline (CAHF) on GPU 0 and Optimized (CGCAF) on GPU 1
as separate background subprocess, then streams both logs concurrently.

Usage:
    # Train both models in parallel:
    python tools/train_parallel.py

    # Only monitor logs of a previous run:
    python tools/train_parallel.py --monitor-only

    # Wait for both processes to fully complete (blocking):
    python tools/train_parallel.py --wait

Options:
    --baseline-config   Path to baseline config  (default: configs/SPAR-Det/SPAR_Det_aitod.py)
    --cgcaf-config      Path to CGCAF config     (default: configs/SPAR-Det/SPAR_Det_aitod_cgcaf.py)
    --work-dir          Root dir for output dirs  (default: /kaggle/working/work_dirs)
    --log-dir           Dir to store .log files   (default: /kaggle/working)
    --tail              Number of log lines shown (default: 30)
    --monitor-only      Skip launching, just show current logs
    --wait              Block until both runs finish
"""
import argparse
import os
import subprocess
import sys
import time


# ── Defaults ────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DEFAULT_BASELINE_CFG = "configs/SPAR-Det/SPAR_Det_aitod.py"
DEFAULT_CGCAF_CFG    = "configs/SPAR-Det/SPAR_Det_aitod_cgcaf.py"
DEFAULT_WORK_DIR     = "/kaggle/working/work_dirs"
DEFAULT_LOG_DIR      = "/kaggle/working"


# ── Helpers ──────────────────────────────────────────────────────────────────
def tail_file(path: str, n: int) -> None:
    """Print the last `n` lines of a file."""
    if not os.path.exists(path):
        print(f"  [not found] {path}")
        return
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
    for line in lines[-n:]:
        print(line, end="")


def launch(
    config: str,
    work_dir: str,
    log_path: str,
    gpu_id: str,
    label: str,
) -> subprocess.Popen:
    """Start training as a background process and return the Popen handle."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id

    cmd = [
        sys.executable,
        "tools/train.py",
        config,
        "--work-dir", work_dir,
    ]

    print(f"[{label}] GPU {gpu_id} | Config: {config}")
    print(f"           Log  : {log_path}\n")

    log_fh = open(log_path, "w", buffering=1)
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=PROJECT_ROOT,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    return proc


def verify_config(config_rel: str) -> str:
    """Return absolute config path, raising FileNotFoundError if missing."""
    path = os.path.join(PROJECT_ROOT, config_rel)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config not found: {path}\n"
            f"Make sure you cloned the repo and the config exists."
        )
    return config_rel  # train.py resolves from cwd = PROJECT_ROOT


def print_status(proc, label: str) -> None:
    rc = proc.poll()
    state = "RUNNING" if rc is None else f"DONE (exit={rc})"
    print(f"  [{label}] PID={proc.pid} | {state}")


# ── Main ─────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch parallel SPAR-Det training on T4 x2.")
    p.add_argument("--baseline-config", default=DEFAULT_BASELINE_CFG)
    p.add_argument("--cgcaf-config",    default=DEFAULT_CGCAF_CFG)
    p.add_argument("--work-dir",        default=DEFAULT_WORK_DIR)
    p.add_argument("--log-dir",         default=DEFAULT_LOG_DIR)
    p.add_argument("--tail",            type=int, default=30)
    p.add_argument("--monitor-only",    action="store_true")
    p.add_argument("--wait",            action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    baseline_log = os.path.join(args.log_dir, "baseline_train.log")
    cgcaf_log    = os.path.join(args.log_dir, "cgcaf_train.log")

    if args.monitor_only:
        print("=" * 60)
        print("=== BASELINE LOGS (GPU 0) ===")
        print("=" * 60)
        tail_file(baseline_log, args.tail)

        print("\n" + "=" * 60)
        print("=== PROPOSED CGCAF LOGS (GPU 1) ===")
        print("=" * 60)
        tail_file(cgcaf_log, args.tail)
        return

    # ── Validate configs before launching ─────────────────────────────────
    verify_config(args.baseline_config)
    verify_config(args.cgcaf_config)

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    print(f"\n🚀 Launching parallel training — Python: {sys.executable}\n")

    p_baseline = launch(
        config   = args.baseline_config,
        work_dir = os.path.join(args.work_dir, "baseline"),
        log_path = baseline_log,
        gpu_id   = "0",
        label    = "BASELINE",
    )

    p_cgcaf = launch(
        config   = args.cgcaf_config,
        work_dir = os.path.join(args.work_dir, "cgcaf"),
        log_path = cgcaf_log,
        gpu_id   = "1",
        label    = "CGCAF  ",
    )

    # Give processes a moment to start before checking status
    time.sleep(10)
    print("Process status after 10 s:")
    print_status(p_baseline, "BASELINE")
    print_status(p_cgcaf,    "CGCAF   ")

    if args.wait:
        print("\nWaiting for both processes to complete (--wait mode)...")
        p_baseline.wait()
        p_cgcaf.wait()
        print(f"\nBaseline exit code : {p_baseline.returncode}")
        print(f"CGCAF    exit code : {p_cgcaf.returncode}")

    print(f"\nLogs are being written to:")
    print(f"  Baseline : {baseline_log}")
    print(f"  CGCAF    : {cgcaf_log}")
    print("\nRe-run with  --monitor-only  at any time to tail the logs.")


if __name__ == "__main__":
    main()
