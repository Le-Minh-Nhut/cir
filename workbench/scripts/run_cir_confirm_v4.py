#!/usr/bin/env python3
"""Unified fault-tolerant CLI for CIR One-Run Verification & Confirmation (v4).

Examples:
  workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_confirm_v4.py --preflight
  workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_confirm_v4.py --run
  workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_confirm_v4.py --resume
  workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_confirm_v4.py --status
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v4 import (  # noqa: E402
    CTL_PYTHON,
    MAX_TOTAL_CPU_THREADS,
    MIN_FREE_DISK_GB,
    RUN_ID,
    RUN_ROOT,
    V3_ROOT,
    read_json,
    sha256_file,
)
from workbench.probes_v4.queue_def import build_v4_queue  # noqa: E402
from workbench.probes_v4.supervisor import ProcessSupervisor  # noqa: E402


def _detect_human_label_hash(human_labels_path: Path) -> str:
    if human_labels_path.is_file():
        return sha256_file(human_labels_path)[0]
    return "none"


def _cmd_status(run_root: Path) -> int:
    qs_p = run_root / "queue_state.json"
    fs_p = run_root / "report/FINAL_STATUS.json"
    lock_p = run_root / "manifest/queue.lock.json"
    gpu_lk = run_root / "locks/gpu.lock"

    print(f"=== CIR v4 Queue Status ({run_root}) ===")
    if lock_p.is_file():
        ql = read_json(lock_p)
        print(f"Queue Lock: {len(ql.get('jobs', []))} DAG jobs | J12_support={ql.get('v06_support_retained_n')} | J13_domains={ql.get('j13_domains')}")
    else:
        print("Queue Lock: not yet created (run --preflight or --run)")

    if gpu_lk.is_file() and gpu_lk.stat().st_size > 0:
        try:
            print(f"GPU Lock Holder: {json.loads(gpu_lk.read_text())}")
        except Exception:
            pass

    if qs_p.is_file():
        qs = read_json(qs_p)
        print(f"Updated UTC: {qs.get('updated_utc')} | Supervisor PID: {qs.get('supervisor_pid')}")
        print(f"Counts: {qs.get('counts')}")
        active = qs.get("active_jobs", {})
        if active:
            print("Active Jobs:")
            for jid, info in active.items():
                hb_p = run_root / "heartbeats" / f"{jid}.json"
                hb_info = ""
                if hb_p.is_file():
                    try:
                        hb = read_json(hb_p)
                        hb_info = f" | stage={hb.get('stage')} {hb.get('completed')}/{hb.get('total')} @ {hb.get('timestamp_utc')}"
                    except Exception:
                        pass
                print(f"  - {jid}: pid={info.get('pid')} pgid={info.get('pgid')} gpu={info.get('gpu')}{hb_info}")
        print("Per-Job States:")
        for jid, st in qs.get("statuses", {}).items():
            rsn = (qs.get("reasons") or {}).get(jid, "")
            suffix = f" ({rsn})" if rsn and st != "completed" else ""
            print(f"  {jid:<24s}: {st}{suffix}")
    elif fs_p.is_file():
        fs = read_json(fs_p)
        print(f"Finalized Counts: {fs.get('counts')}")
    else:
        print("No active/completed queue_state.json yet.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CIR One-Run v4 Runner")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--preflight", action="store_true", help="Run J00 preflight & smoke benchmarks only.")
    ap.add_argument("--skip-smoke", action="store_true", help="Skip GPU smoke tests during --preflight.")
    ap.add_argument("--run", action="store_true", help="Run full finite queue DAG J00..J16.")
    ap.add_argument("--resume", action="store_true", help="Resume finite queue cleanly using strict digest verification.")
    ap.add_argument("--status", action="store_true", help="Inspect current queue/heartbeat/GPU status.")
    ap.add_argument("--jobs", type=str, default="", help="Comma-separated subset of job IDs to execute (with dependencies + J16).")
    ap.add_argument("--force-jobs", type=str, default="", help="Comma-separated job IDs to force re-run.")
    ap.add_argument("--max-hours", type=float, default=None, help="Optional maximum wall-clock hours.")
    ap.add_argument("--human-labels-path", type=Path, default=V3_ROOT / "labels/validated_labels_v3.json")
    ap.add_argument("--direct-labels-path", type=Path, default=V3_ROOT / "labels/direct_weak_data_labels_v4.json")
    args = ap.parse_args()

    run_root = Path(args.run_root)
    if args.status:
        return _cmd_status(run_root)

    if args.preflight:
        cmd = [CTL_PYTHON, "-m", "workbench.probes_v4.j00_preflight", "--run-root", str(run_root)]
        if args.skip_smoke:
            cmd.append("--skip-smoke")
        r = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        return int(r.returncode)

    if not (args.run or args.resume):
        ap.print_help()
        return 1

    # Always run J00 preflight first if queue.lock.json is not yet present on --run
    if not (run_root / "manifest/queue.lock.json").is_file() or not (run_root / "stamps/j00_preflight.json").is_file():
        print("[V4] Running preflight J00 before starting supervisor...", flush=True)

    jobs = build_v4_queue(run_root=run_root, human_labels_path=args.human_labels_path, direct_labels_path=args.direct_labels_path)
    label_hash = _detect_human_label_hash(args.human_labels_path)
    sel_ids = [x.strip() for x in args.jobs.split(",") if x.strip()] or None
    force_ids = [x.strip() for x in args.force_jobs.split(",") if x.strip()] or None

    sup = ProcessSupervisor(
        jobs=jobs,
        run_root=run_root,
        max_cpu_threads=MAX_TOTAL_CPU_THREADS,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        active_label_hash=label_hash,
        force_jobs=force_ids,
        max_hours=args.max_hours,
        cwd=REPO_ROOT,
    )
    statuses = sup.run(selected_ids=sel_ids)
    n_failed = sum(1 for st in statuses.values() if st == "failed")
    print(f"[V4] Queue finished. Finalizer={statuses.get('j16_finalize')}, failed_jobs={n_failed}", flush=True)
    return 1 if (n_failed > 0 or statuses.get("j16_finalize") != "completed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
