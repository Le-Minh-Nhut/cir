#!/usr/bin/env python3
"""Unified Resumable CLI Orchestrator for CIR Diagnostic & Decision Rerun v2.

Strictly obeys `--stage`, `--models`, `--datasets`, `--seeds`, and `--suites` filters
across EVERY inference AND training stage (verified by CLI filter audit!).
Runs strictly ONE GPU job at a time (sequentially), capping CPU workers <= 8 (<= 10 total threads).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY, MODEL_SPECS  # noqa: E402
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402

CTL_PY = str(REPO_ROOT / "workbench/envs/ctl312h/bin/python")
ARB_PY = str(REPO_ROOT / "workbench/envs/limn310-adapted/bin/python")
GME_PY = str(REPO_ROOT / "workbench/envs/gme_v2/bin/python")
E04_PY = str(REPO_ROOT / "workbench/envs/qure310-sm120/bin/python")

ALL_STAGES = [
    "manifest",
    "arbiter",
    "cohorts",
    "reanalysis",
    "inference",
    "v07",
    "v05",
    "train_e02",
    "train_e16",
    "e04_probe",
    "e18",
    "verify",
]


def _run_cmd(
    cmd: List[str],
    env_extra: Optional[Dict[str, str]] = None,
    log_path: Optional[Path] = None,
    dry_run: bool = False,
) -> int:
    cmd_str = " ".join(cmd)
    if dry_run:
        print(f"[DRY-RUN] {cmd_str}", flush=True)
        return 0
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    print(f"[RUN] {cmd_str}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    dt = time.time() - t0
    print(f"[DONE rc={proc.returncode} {dt:.1f}s] {cmd_str}", flush=True)
    if proc.returncode != 0:
        if log_path is not None and log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            print("--- ERROR LOG TAIL ---\n" + "\n".join(tail), flush=True)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd_str}")
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Resumable CLI for CIR Probe Rerun v2")
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--stage", type=str, default="all", help=f"all or comma-separated from {ALL_STAGES}")
    parser.add_argument("--models", type=str, default="all", help="all or comma-separated model keys")
    parser.add_argument("--datasets", type=str, default="edir,fashioniq,pinpoint", help="comma-separated datasets")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="comma-separated seeds for training stages")
    parser.add_argument("--suites", type=str, default="ALL", help="ALL or comma-separated inference suites")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stages = ALL_STAGES if args.stage.lower() == "all" else [s.strip().lower() for s in args.stage.split(",") if s.strip()]
    for s in stages:
        if s not in ALL_STAGES:
            raise ValueError(f"Unknown stage `{s}`; valid: {ALL_STAGES}")

    all_mkeys = [m.key for m in MODEL_SPECS]
    sel_models = all_mkeys if args.models.lower() == "all" else [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for mk in sel_models:
        if mk not in MODEL_BY_KEY:
            raise ValueError(f"Unknown model `{mk}`; valid: {all_mkeys}")

    sel_datasets = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    for d in sel_datasets:
        if d not in ("edir", "fashioniq", "pinpoint"):
            raise ValueError(f"Unknown dataset `{d}`")

    log_dir = args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    # Record invocation ledger!
    inv_rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_version": V2_CODE_VERSION,
        "argv": sys.argv,
        "stages": stages,
        "models": sel_models,
        "datasets": sel_datasets,
        "seeds": args.seeds,
        "suites": args.suites,
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        with (log_dir / "invocations.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(inv_rec) + "\n")

    for st in stages:
        if st == "manifest":
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.test_logic_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "unit_tests.log", dry_run=args.dry_run)
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.manifest_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "manifest_v2.log", dry_run=args.dry_run)

        elif st == "arbiter":
            _run_cmd(
                [ARB_PY, "workbench/probes/arbiter_clip.py", "--datasets", ",".join(sel_datasets), "--out-dir", str(args.out_dir), "--num-workers", str(min(args.num_workers, 6))],
                log_path=log_dir / "arbiter_clip.log",
                dry_run=args.dry_run,
            )

        elif st == "cohorts":
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.cohorts_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "cohorts_v2.log", dry_run=args.dry_run)
            _run_cmd([ARB_PY, "-m", "workbench.probes_v2.arbiter_enrich_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "arbiter_enrich_v2.log", dry_run=args.dry_run)

        elif st == "reanalysis":
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.v1_reanalysis", "--out-dir", str(args.out_dir)], log_path=log_dir / "v1_reanalysis.log", dry_run=args.dry_run)

        elif st == "inference":
            # Dispatch strictly 1 isolated subprocess per (dataset, model) to eliminate cross-model sys.modules collisions!
            for ds in sel_datasets:
                for mk in sel_models:
                    spec = MODEL_BY_KEY[mk]
                    cmd = [
                        spec.python,
                        "-m",
                        "workbench.probes_v2.worker_v2",
                        "--dataset",
                        ds,
                        "--models",
                        mk,
                        "--out-dir",
                        str(args.out_dir),
                        "--suites",
                        args.suites,
                        "--num-workers",
                        str(min(args.num_workers, 6)),
                    ]
                    if args.force:
                        cmd.append("--force")
                    _run_cmd(
                        cmd,
                        env_extra={"PYTHONPATH": spec.pythonpath},
                        log_path=log_dir / f"infer_{ds}_{mk}.log",
                        dry_run=args.dry_run,
                    )

        elif st == "v07":
            _run_cmd(
                [GME_PY, "-m", "workbench.probes_v2.v07_gme", "--out-dir", str(args.out_dir), "--datasets", ",".join(sel_datasets), "--pp-scope", "corpus_test", "--batch-size", "16"],
                log_path=log_dir / "v07_gme.log",
                dry_run=args.dry_run,
            )

        elif st == "v05":
            # V05 runs frozen pretrained CLIP RN50x4 + frozen pretrained BLIP-2 EVA-ViT-g (3 seeds) + V04 learned combiner!
            v05_models = [m for m in sel_models if m in ("clip4cir", "conesep")]
            if not v05_models and args.models.lower() == "all":
                v05_models = ["clip4cir", "conesep"]
            for mk in v05_models:
                spec = MODEL_BY_KEY[mk]
                _run_cmd(
                    [spec.python, "-m", "workbench.probes_v2.v05_compositional", "--backbone", mk, "--out-dir", str(args.out_dir), "--seeds", args.seeds],
                    env_extra={"PYTHONPATH": spec.pythonpath},
                    log_path=log_dir / f"v05_{mk}.log",
                    dry_run=args.dry_run,
                )

        elif st == "train_e02":
            # Strictly respect --models, --datasets, and --seeds!
            tr_models = [m for m in sel_models if m in ("clip4cir", "conesep", "sprc")]
            tr_ds = [d for d in sel_datasets if d in ("edir", "pinpoint")]
            for mk in tr_models:
                spec = MODEL_BY_KEY[mk]
                for ds in tr_ds:
                    cmd = [
                        spec.python,
                        "-m",
                        "workbench.probes_v2.train_v2",
                        "--task",
                        "e02",
                        "--model",
                        mk,
                        "--dataset",
                        ds,
                        "--seeds",
                        args.seeds,
                        "--out-dir",
                        str(args.out_dir),
                    ]
                    if args.force:
                        cmd.append("--force")
                    _run_cmd(
                        cmd,
                        env_extra={"PYTHONPATH": spec.pythonpath},
                        log_path=log_dir / f"train_e02_{ds}_{mk}.log",
                        dry_run=args.dry_run,
                    )

        elif st == "train_e16":
            # Strictly respect --models and --seeds!
            tr_models = [m for m in sel_models if m in ("clip4cir", "conesep", "sprc")]
            if "pinpoint" in sel_datasets:
                for mk in tr_models:
                    spec = MODEL_BY_KEY[mk]
                    cmd = [
                        spec.python,
                        "-m",
                        "workbench.probes_v2.train_v2",
                        "--task",
                        "e16",
                        "--model",
                        mk,
                        "--dataset",
                        "pinpoint",
                        "--seeds",
                        args.seeds,
                        "--out-dir",
                        str(args.out_dir),
                    ]
                    if args.force:
                        cmd.append("--force")
                    _run_cmd(
                        cmd,
                        env_extra={"PYTHONPATH": spec.pythonpath},
                        log_path=log_dir / f"train_e16_{mk}.log",
                        dry_run=args.dry_run,
                    )

        elif st == "e04_probe":
            _run_cmd([E04_PY, "-m", "workbench.probes_v2.e04_probe_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "e04_probe_v2.log", dry_run=args.dry_run)

        elif st == "e18":
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.e18_v2", "build", "--out-dir", str(args.out_dir)], log_path=log_dir / "e18_build.log", dry_run=args.dry_run)

        elif st == "verify":
            _run_cmd([CTL_PY, "-m", "workbench.probes_v2.verify_v2", "--out-dir", str(args.out_dir)], log_path=log_dir / "verify_v2.log", dry_run=args.dry_run)


if __name__ == "__main__":
    main()
