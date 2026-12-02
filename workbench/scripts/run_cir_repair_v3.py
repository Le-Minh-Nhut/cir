#!/usr/bin/env python3
"""Main Resumable & Idempotent CLI Orchestrator for CIR Validation & Repair v3.

Supports CPU/label/test/verify stages AND sequential 1-GPU-at-a-time dispatch for
Worker 3A GPU stages (`v07_gme_pinpoint_full`, `v03_mechanism_and_holdout`,
`e05_minimal_shortlist`, `locked_candidate_banks`).

Explicitly refuses deferred out-of-scope jobs (`e16_new`, `retrieve_rerank_pipeline`)
with exit code 0 and `execution_status = "deferred_out_of_scope"`.

Implements stage completion stamps (`stage_stamp.json`), idempotent resume, and
non-overwriting dependency invalidation into versioned revision paths when
`cohort_hash`, `label_hash`, or `protocol_version` changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY, MODEL_SPECS  # noqa: E402
from workbench.probes_v3.semantic_labels_v3 import (  # noqa: E402
    V2_PROBE_ROOT,
    V3_PROBE_ROOT,
    V3_PROTOCOL_VERSION,
    V3_RUN_ID,
    aggregate_all_models_from_banks,
    build_unified_blind_pack,
    import_and_validate_labels,
    load_locked_candidate_banks,
)
from workbench.probes_v3.verify_v3 import independent_reduce_e05_rows, verify_v3_all  # noqa: E402

CTL_PY = str(REPO_ROOT / "workbench/envs/ctl312h/bin/python")
GME_PY = str(REPO_ROOT / "workbench/envs/gme_v2/bin/python")
V3_REPORT_DIR = REPO_ROOT / "workbench/docs/reviews/20261201-cir-failure-validation-v3"

STAGE_CHOICES: Tuple[str, ...] = (
    "v07_gme_pinpoint_full",
    "v03_mechanism_and_holdout",
    "e05_minimal_shortlist",
    "locked_candidate_banks",
    "e04_fdr_recompute",
    "recompute_core_v3",
    "build_blind_pack",
    "import_labels",
    "recompute_only",
    "build_report",
    "run_tests",
    "verify",
    "all_cpu",
    "e16_new",
    "retrieve_rerank_pipeline",
)

DEFERRED_STAGES: Dict[str, str] = {
    "e16_new": "Mục 10.2 & REPAIR_PLAN_V3 §3: E16 new training/grad/corpus_full jobs are deferred_out_of_scope (read-only audit only).",
    "retrieve_rerank_pipeline": "Phạm vi đã chốt L28 & Mục 11.1 L372: standalone retrieve->rerank pipeline / K-sweep / latency / 48.4% test are deferred_out_of_scope.",
}

STAGE_DEPS: Dict[str, Set[str]] = {
    "v07_gme_pinpoint_full": {"cohort_hash", "protocol_version", "filters"},
    "v03_mechanism_and_holdout": {"cohort_hash", "protocol_version", "filters"},
    "e05_minimal_shortlist": {"cohort_hash", "protocol_version", "filters"},
    "locked_candidate_banks": {"cohort_hash", "protocol_version", "filters"},
    "e04_fdr_recompute": {"cohort_hash", "protocol_version", "filters"},
    "recompute_core_v3": {"cohort_hash", "protocol_version", "filters"},
    "build_blind_pack": {"cohort_hash", "protocol_version"},
    "import_labels": {"cohort_hash", "label_hash", "protocol_version"},
    "recompute_only": {"cohort_hash", "label_hash", "protocol_version", "filters"},
    "build_report": {"cohort_hash", "label_hash", "protocol_version", "filters"},
    "run_tests": {"protocol_version", "filters"},
    "verify": {"cohort_hash", "label_hash", "protocol_version", "filters"},
}

ALWAYS_LIVE_STAGES: Set[str] = {"run_tests", "verify", "build_report"}


def _sha256_file(p: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_paths(paths: Sequence[Path]) -> str:
    existing = [p for p in paths if p and p.is_file()]
    if not existing:
        return "none"
    h = hashlib.sha256()
    for p in sorted(existing, key=lambda x: str(x)):
        h.update(p.name.encode("utf-8"))
        h.update(_sha256_file(p).encode("utf-8"))
    return h.hexdigest()


def _git_head() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _file_digest_entry(p: Path) -> Dict[str, Any]:
    return {
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "sha256": _sha256_file(p),
    }


def _make_env(env_extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if env_extra:
        env.update(env_extra)
    return env


def _run_dry_checked(cmd: Sequence[str], *, env_extra: Optional[Dict[str, str]] = None) -> int:
    cmd_list = [str(c) for c in cmd]
    cmd_str = " ".join(cmd_list)
    print(f"[DRY-RUN] {cmd_str}", flush=True)
    proc = subprocess.run(cmd_list, cwd=str(REPO_ROOT), env=_make_env(env_extra), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Dry-run subprocess failed rc={proc.returncode}: {cmd_str}\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )
    return int(proc.returncode)


def _collect_existing_files(candidates: Sequence[Path]) -> List[Path]:
    seen: Set[Path] = set()
    out: List[Path] = []
    for p in candidates:
        if p.is_file() and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _run_subprocess(
    cmd: Sequence[str],
    *,
    env_extra: Optional[Dict[str, str]] = None,
    log_path: Optional[Path] = None,
    dry_run: bool = False,
) -> int:
    cmd_list = [str(c) for c in cmd]
    cmd_str = " ".join(cmd_list)
    if dry_run:
        print(f"[DRY-RUN] {cmd_str}", flush=True)
        return 0
    env = _make_env(env_extra)
    print(f"[RUN] {cmd_str}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd_list, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd_list, cwd=str(REPO_ROOT), env=env)
    if proc.returncode != 0:
        tail = ""
        if log_path is not None and log_path.is_file():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        raise RuntimeError(f"Subprocess failed rc={proc.returncode}: {cmd_str}\n{tail}")
    return int(proc.returncode)


def _parse_stages(raw_stage: str) -> List[str]:
    tokens = [s.strip().lower() for s in raw_stage.split(",") if s.strip()]
    if not tokens:
        raise ValueError("--stage cannot be empty")
    for tok in tokens:
        if tok not in STAGE_CHOICES:
            raise ValueError(f"Unknown stage {tok!r}; valid choices: {STAGE_CHOICES}")
    expanded: List[str] = []
    for tok in tokens:
        if tok == "all_cpu":
            for sub in ("e04_fdr_recompute", "recompute_core_v3", "build_blind_pack", "run_tests", "verify"):
                if sub not in expanded:
                    expanded.append(sub)
        else:
            if tok not in expanded:
                expanded.append(tok)
    return expanded


def _parse_models(raw_models: str, stage: str) -> List[str]:
    all_keys = [m.key for m in MODEL_SPECS]
    if raw_models.strip().lower() == "all":
        if stage == "v07_gme_pinpoint_full":
            return ["gme"]
        if stage == "v03_mechanism_and_holdout":
            return ["sprc", "conesep", "clip4cir"]
        if stage == "e05_minimal_shortlist":
            return ["clip4cir", "conesep", "sprc"]
        return all_keys
    sel = [m.strip().lower() for m in raw_models.split(",") if m.strip()]
    for mk in sel:
        if mk not in MODEL_BY_KEY and mk != "gme":
            raise ValueError(f"Unknown model {mk!r}; valid: {all_keys + ['gme']}")
    return sel


def _parse_datasets(raw_datasets: str) -> List[str]:
    sel = [d.strip().lower() for d in raw_datasets.split(",") if d.strip()]
    for d in sel:
        if d not in ("edir", "fashioniq", "pinpoint"):
            raise ValueError(f"Unknown dataset {d!r}; valid: edir, fashioniq, pinpoint")
    return sel


def _resolve_active_root(
    base_root: Path,
    protocol_version: str,
    cohort_hash: str,
    label_hash: str,
    stages_to_run: Sequence[str],
    dry_run: bool,
) -> Tuple[Path, List[str]]:
    """Determine active output root, creating a versioned revision directory if an input hash
    changed and would invalidate already-completed stages (never overwriting prior runs).
    """
    stamps_dir = base_root / "stamps"
    active_inp_p = stamps_dir / "active_inputs.json"
    if not active_inp_p.is_file():
        return base_root, []

    prev = json.loads(active_inp_p.read_text(encoding="utf-8"))
    changed: Set[str] = set()
    if prev.get("protocol_version") != protocol_version:
        changed.add("protocol_version")
    if prev.get("cohort_hash") != cohort_hash:
        changed.add("cohort_hash")
    if prev.get("label_hash") != label_hash:
        # Transition from 'none' -> first real labels only invalidates if import_labels/recompute_only already stamped!
        if prev.get("label_hash", "none") != "none":
            changed.add("label_hash")
        elif any((stamps_dir / f"{s}.json").is_file() for s in ("import_labels", "recompute_only")):
            changed.add("label_hash")

    if not changed:
        return base_root, []

    # Identify all stamped stages whose dependencies intersect `changed`
    invalidated: List[str] = []
    for st_name, deps in sorted(STAGE_DEPS.items()):
        if (deps & changed) and (stamps_dir / f"{st_name}.json").is_file():
            invalidated.append(st_name)

    if not invalidated and not any(s in invalidated for s in stages_to_run):
        return base_root, []

    rev_tag = f"{protocol_version}_c{cohort_hash[:8]}_l{label_hash[:8]}"
    rev_root = base_root / "revisions" / rev_tag
    if not dry_run:
        (rev_root / "stamps").mkdir(parents=True, exist_ok=True)
        # Preserve valid non-invalidated stage stamps & key references without overwriting base_root
        for sf in stamps_dir.glob("*.json"):
            if sf.name == "active_inputs.json":
                continue
            st_n = sf.stem
            if st_n not in invalidated:
                dst_sf = rev_root / "stamps" / sf.name
                if not dst_sf.is_file():
                    dst_sf.write_text(sf.read_text(encoding="utf-8"), encoding="utf-8")
    return rev_root, invalidated


def _is_stage_idempotent(
    active_root: Path,
    stage: str,
    run_id: str,
    protocol_version: str,
    cohort_hash: str,
    label_hash: str,
    filter_sig: str,
    force: bool,
) -> Optional[Dict[str, Any]]:
    if force or stage in ALWAYS_LIVE_STAGES:
        return None
    stamp_p = active_root / "stamps" / f"{stage}.json"
    if not stamp_p.is_file():
        return None
    st = json.loads(stamp_p.read_text(encoding="utf-8"))
    if (
        st.get("run_id") == run_id
        and st.get("protocol_version") == protocol_version
        and st.get("cohort_hash") == cohort_hash
        and st.get("label_hash") == label_hash
        and st.get("filter_sig") == filter_sig
    ):
        outs = st.get("outputs", [])
        if outs and all(Path(o["path"]).is_file() for o in outs):
            return st
    return None


def _write_stage_stamp(
    active_root: Path,
    stage: str,
    run_id: str,
    protocol_version: str,
    cohort_hash: str,
    label_hash: str,
    filter_sig: str,
    outputs: Sequence[Path],
    summary: Dict[str, Any],
) -> Path:
    stamps_dir = active_root / "stamps"
    stamps_dir.mkdir(parents=True, exist_ok=True)
    active_inp_p = stamps_dir / "active_inputs.json"
    if not active_inp_p.is_file():
        active_inp_p.write_text(
            json.dumps(
                {"protocol_version": protocol_version, "cohort_hash": cohort_hash, "label_hash": label_hash},
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        curr_ai = json.loads(active_inp_p.read_text(encoding="utf-8"))
        if curr_ai.get("label_hash") == "none" and label_hash != "none":
            curr_ai["label_hash"] = label_hash
            active_inp_p.write_text(json.dumps(curr_ai, indent=2), encoding="utf-8")

    stamp_payload = {
        "stage": stage,
        "run_id": run_id,
        "protocol_version": protocol_version,
        "cohort_hash": cohort_hash,
        "label_hash": label_hash,
        "filter_sig": filter_sig,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outputs": [_file_digest_entry(p) for p in outputs if p.is_file()],
        "summary": summary,
    }
    sp = stamps_dir / f"{stage}.json"
    sp.write_text(json.dumps(stamp_payload, indent=2), encoding="utf-8")
    return sp


def _append_execution_log(
    log_file: Path,
    *,
    stage: str,
    run_id: str,
    protocol_version: str,
    filters: Dict[str, Any],
    exit_code: int,
    duration_sec: float,
    status: str,
    active_root: Path,
    invalidated_stages: Sequence[str],
    output_files: Sequence[Path],
    mutable_live_outputs: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    rec: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cmd": sys.argv,
        "stage": stage,
        "run_id": run_id,
        "protocol_version": protocol_version,
        "filters": filters,
        "git_commit": _git_head(),
        "exit_code": exit_code,
        "duration_sec": round(duration_sec, 3),
        "status": status,
        "active_output_root": str(active_root),
        "invalidated_stages": list(invalidated_stages),
        "output_files_with_sha256": [_file_digest_entry(p) for p in output_files if p.is_file()],
    }
    if mutable_live_outputs:
        rec["mutable_live_outputs"] = list(mutable_live_outputs)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _run_recompute_only(
    *,
    active_root: Path,
    base_root: Path,
    v2_root: Path,
    sel_models: Sequence[str],
    sel_datasets: Sequence[str],
    sel_arm: str,
    sel_seed: str,
    dry_run: bool,
) -> Tuple[Dict[str, Any], List[Path]]:
    """Zero-GPU recompute from locked artifacts & validated labels (if imported)."""
    out_p = active_root / "recompute_only_v3.json"
    if dry_run:
        print(f"[DRY-RUN] recompute_only -> {out_p} (models={sel_models}, datasets={sel_datasets}, arm={sel_arm}, seed={sel_seed})", flush=True)
        return {"status": "dry_run"}, []

    # 1. Filtered E05 raw-record recompute across v2 per-query JSONLs (zero GPU!)
    e05_recompute: Dict[str, Any] = {}
    for ds in sel_datasets:
        for mk in sel_models:
            if mk == "gme":
                continue
            lp = v2_root / "models" / ds / mk / "e05_v2_per_query.jsonl"
            if lp.is_file():
                rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
                e05_recompute[f"{ds}/{mk}"] = independent_reduce_e05_rows(rows)

    # 2. Label-dependent zero-GPU aggregation if validated_labels_v3.json + locked_candidate_banks exist
    lbl_candidates = [
        active_root / "labels/validated_labels_v3.json",
        base_root / "labels/validated_labels_v3.json",
    ]
    lbl_p = next((p for p in lbl_candidates if p.is_file()), None)
    key_candidates = [
        active_root / "private_unblind_keys_v3/unblind_key_v3.json",
        base_root / "private_unblind_keys_v3/unblind_key_v3.json",
    ]
    key_p = next((p for p in key_candidates if p.is_file()), None)
    banks_candidates = [
        active_root / "locked_candidate_banks",
        base_root / "locked_candidate_banks",
    ]
    banks_d = next((p for p in banks_candidates if p.is_dir()), None)

    label_agg_out: Optional[Dict[str, Any]] = None
    if lbl_p is not None and key_p is not None:
        imp = json.loads(lbl_p.read_text(encoding="utf-8"))
        if banks_d is not None and any(banks_d.glob("*.jsonl")):
            label_agg_out = aggregate_all_models_from_banks(key_p, imp, banks_d)
        else:
            label_agg_out = {
                "status": "awaiting_locked_candidate_banks",
                "label_status": imp.get("label_status"),
                "n_items_labeled": imp.get("n_items_labeled"),
                "gpu_calls": 0,
            }
    else:
        label_agg_out = {"status": "awaiting_human", "gpu_calls": 0}

    payload = {
        "stage": "recompute_only",
        "protocol_version": V3_PROTOCOL_VERSION,
        "gpu_calls": 0,
        "filters": {
            "models": list(sel_models),
            "datasets": list(sel_datasets),
            "arm": sel_arm,
            "seed": sel_seed,
        },
        "e05_filtered_recompute_count": len(e05_recompute),
        "e05_filtered_recompute": e05_recompute,
        "label_dependent_aggregation": label_agg_out,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, [out_p]


def _dispatch_worker3a_module(
    *,
    stage: str,
    active_root: Path,
    v2_root: Path,
    sel_models: Sequence[str],
    sel_datasets: Sequence[str],
    sel_arm: str,
    sel_seed: str,
    force: bool,
    dry_run: bool,
) -> Tuple[Dict[str, Any], List[Path]]:
    """Dispatch Worker 3A GPU or CPU stages cleanly (1-GPU-at-a-time via v03_and_banks_v3 & OMP=1)."""
    probes_dir = REPO_ROOT / "workbench/probes_v3"
    log_dir = active_root / "logs"

    if stage == "v07_gme_pinpoint_full":
        mod_p = probes_dir / "v07_gme_full_v3.py"
        if not mod_p.is_file() and not dry_run:
            raise FileNotFoundError(f"Worker 3A module not yet present: {mod_p}")
        v07_out_dir = active_root / "v07_gme_pinpoint_full"
        cmd = [
            GME_PY,
            "-m",
            "workbench.probes_v3.v07_gme_full_v3",
            "--output-dir",
            str(v07_out_dir),
            "--force" if force else "--resume",
        ]
        if dry_run:
            _run_dry_checked([*cmd, "--dry-run"])
            outs: List[Path] = []
        else:
            _run_subprocess(cmd, log_path=log_dir / "v07_gme_pinpoint_full.log", dry_run=False)
            outs = _collect_existing_files(
                [
                    v07_out_dir / "v07_gme_pinpoint_full_summary.json",
                    v07_out_dir / "pinpoint_corpus_full_per_query.jsonl",
                    v07_out_dir / "pinpoint_corpus_test_parity.json",
                    v07_out_dir / "v07_gme_pinpoint_full_e05_per_query.jsonl",
                    v07_out_dir / "v07_gme_pinpoint_full_shortlist_k50.json",
                    v07_out_dir / "v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl",
                    v07_out_dir / "v07_gme_pinpoint_full_e13_per_query.jsonl",
                    v07_out_dir / "v07_gme_pinpoint_f26_bank_scores.jsonl",
                    active_root / "locked_candidate_banks/pinpoint__v07_gme_2b__e09_f26_scores.jsonl",
                ]
            )
        return {"stage": stage, "models": ["gme"], "datasets": ["pinpoint"], "output_dir": str(v07_out_dir)}, outs

    if stage in ("v03_mechanism_and_holdout", "e05_minimal_shortlist", "locked_candidate_banks"):
        mod_p = probes_dir / "v03_and_banks_v3.py"
        if not mod_p.is_file() and not dry_run:
            raise FileNotFoundError(f"Worker 3A module not yet present: {mod_p}")
        models_v3 = [mk for mk in sel_models if mk != "gme"]
        if models_v3:
            cmd = [
                CTL_PY,
                "-m",
                "workbench.probes_v3.v03_and_banks_v3",
                "--stage",
                stage,
                "--models",
                ",".join(models_v3),
                "--datasets",
                ",".join(sel_datasets),
                "--arm",
                sel_arm,
                "--seed",
                sel_seed,
                "--out-dir",
                str(active_root),
                "--v2-dir",
                str(v2_root),
                "--force" if force else "--resume",
            ]
            if dry_run:
                _run_dry_checked([*cmd, "--dry-run"])
            else:
                _run_subprocess(cmd, log_path=log_dir / f"{stage}.log", dry_run=False)
        outs = []
        if not dry_run:
            if stage == "v03_mechanism_and_holdout":
                v03_dir = active_root / "v03_mechanism"
                candidates = [
                    v03_dir / "v03_mechanism_and_holdout_summary.json",
                    v03_dir / "edir_v03_holdout_manifest.json",
                ]
                if v03_dir.is_dir():
                    candidates.extend(sorted(v03_dir.glob("*.json")))
                    candidates.extend(sorted(v03_dir.glob("*.jsonl")))
                outs = _collect_existing_files(candidates)
            elif stage == "e05_minimal_shortlist":
                sh_dir = active_root / "e05_shortlist_k50"
                candidates = [sh_dir / "e05_minimal_shortlist_k50_summary.json"]
                if sh_dir.is_dir():
                    candidates.extend(sorted(sh_dir.glob("*.json")))
                    candidates.extend(sorted(sh_dir.glob("*.jsonl")))
                outs = _collect_existing_files(candidates)
            else:
                lb_dir = active_root / "locked_banks"
                lcb_dir = active_root / "locked_candidate_banks"
                candidates = [
                    lb_dir / "locked_candidate_banks_summary.json",
                    lb_dir / "e08_fiq_4state_stratified_split.json",
                ]
                if lb_dir.is_dir():
                    candidates.extend(sorted(lb_dir.rglob("*.json")))
                    candidates.extend(sorted(lb_dir.rglob("*.jsonl")))
                if lcb_dir.is_dir():
                    candidates.extend(sorted(lcb_dir.glob("*.jsonl")))
                outs = _collect_existing_files(candidates)
        return {"stage": stage, "models": list(sel_models), "datasets": list(sel_datasets)}, outs

    if stage in ("e04_fdr_recompute", "recompute_core_v3"):
        mod_p = probes_dir / "recompute_v3.py"
        if not mod_p.is_file() and not dry_run:
            raise FileNotFoundError(f"Worker 3A module not yet present: {mod_p}")
        cmd = [
            CTL_PY,
            "-m",
            "workbench.probes_v3.recompute_v3",
            "--stage",
            stage,
            "--models",
            ",".join(sel_models),
            "--datasets",
            ",".join(sel_datasets),
            "--arm",
            sel_arm,
            "--seed",
            sel_seed,
            "--out-dir",
            str(active_root),
            "--v2-dir",
            str(v2_root),
        ]
        if force:
            cmd.append("--force")
        _run_subprocess(cmd, log_path=log_dir / f"{stage}.log", dry_run=dry_run)
        outs = []
        if not dry_run:
            if stage == "e04_fdr_recompute":
                all_panel = {s.key for s in MODEL_SPECS}
                req_panel = [m for m in sel_models if m != "gme" and m in all_panel]
                e04_dir = active_root / "e04_fdr"
                if set(req_panel) == all_panel:
                    candidates = [
                        e04_dir / "e04_fdr_v3.json",
                        active_root / "e04_fdr_recompute_v3.json",
                    ]
                else:
                    sub_h = hashlib.sha256(",".join(sorted(req_panel)).encode("utf-8")).hexdigest()[:10]
                    candidates = [
                        e04_dir / f"e04_fdr_v3_subset_{sub_h}.json",
                        active_root / f"e04_fdr_recompute_v3_subset_{sub_h}.json",
                    ]
                outs = _collect_existing_files(candidates)
            else:
                rec_dir = active_root / "recompute"
                candidates = [rec_dir / "recompute_core_v3_summary.json"]
                if rec_dir.is_dir():
                    candidates.extend(sorted(rec_dir.glob("*.json")))
                    candidates.extend(sorted(rec_dir.glob("*.jsonl")))
                outs = _collect_existing_files(candidates)
        return {"stage": stage, "models": list(sel_models), "datasets": list(sel_datasets)}, outs

    raise ValueError(f"Unhandled Worker 3A stage={stage!r}")


def run_cli(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="CIR Validation & Repair v3 Orchestrator")
    parser.add_argument("--stage", type=str, required=True, help=f"One or comma-separated from {STAGE_CHOICES}")
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--datasets", type=str, default="edir,fashioniq,pinpoint")
    parser.add_argument("--arm", type=str, default="all")
    parser.add_argument("--seed", type=str, default="42")
    parser.add_argument("--run-id", type=str, default=V3_RUN_ID)
    parser.add_argument("--protocol-version", type=str, default=V3_PROTOCOL_VERSION)
    parser.add_argument("--output-root", type=Path, default=V3_PROBE_ROOT)
    parser.add_argument("--docs-dir", type=Path, default=V3_REPORT_DIR)
    parser.add_argument("--v2-root", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--cohort-file", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--labels-file", type=Path, default=None)
    parser.add_argument("--rater-files", type=Path, nargs="+", default=None)
    parser.add_argument("--adjudication-file", type=Path, default=None)
    parser.add_argument("--allow-fixture-test", action="store_true")
    parser.add_argument("--real-slice-n", type=int, default=0)

    args = parser.parse_args(list(argv) if argv is not None else None)
    stages = _parse_stages(args.stage)
    sel_datasets = _parse_datasets(args.datasets)

    # Check deferred stages immediately!
    if all(s in DEFERRED_STAGES for s in stages):
        return {
            "run_id": args.run_id,
            "protocol_version": args.protocol_version,
            "execution_status": "deferred_out_of_scope",
            "executed": False,
            "stages": {s: {"execution_status": "deferred_out_of_scope", "reason": DEFERRED_STAGES[s]} for s in stages},
        }

    base_root = args.output_root if args.output_root.name == args.run_id else (args.output_root / args.run_id)
    cohort_file = args.cohort_file or (args.v2_root / "manifest/cohorts_v2.json")
    cohort_hash = _sha256_file(cohort_file) if cohort_file.is_file() else "missing"

    label_input_paths: List[Path] = []
    if args.labels_file:
        label_input_paths.append(args.labels_file)
    if args.rater_files:
        label_input_paths.extend(args.rater_files)
    if args.adjudication_file:
        label_input_paths.append(args.adjudication_file)
    if label_input_paths:
        label_hash = _sha256_paths(label_input_paths)
    elif (base_root / "labels/validated_labels_v3.json").is_file():
        label_hash = _sha256_file(base_root / "labels/validated_labels_v3.json")
    else:
        label_hash = "none"

    active_root, invalidated = _resolve_active_root(
        base_root=base_root,
        protocol_version=args.protocol_version,
        cohort_hash=cohort_hash,
        label_hash=label_hash,
        stages_to_run=stages,
        dry_run=args.dry_run,
    )

    results_by_stage: Dict[str, Any] = {}
    exec_log_p = base_root / "execution_log_v3.jsonl"

    for st in stages:
        if st in DEFERRED_STAGES:
            results_by_stage[st] = {
                "execution_status": "deferred_out_of_scope",
                "executed": False,
                "reason": DEFERRED_STAGES[st],
            }
            print(json.dumps({"stage": st, **results_by_stage[st]}), flush=True)
            continue

        sel_models = _parse_models(args.models, st)
        filters = {
            "models": sel_models,
            "datasets": sel_datasets,
            "arm": args.arm,
            "seed": args.seed,
        }
        filter_sig = hashlib.sha256(json.dumps(filters, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        prev_stamp = _is_stage_idempotent(
            active_root,
            st,
            run_id=args.run_id,
            protocol_version=args.protocol_version,
            cohort_hash=cohort_hash,
            label_hash=label_hash,
            filter_sig=filter_sig,
            force=args.force,
        )
        if prev_stamp is not None:
            res_skip = {"status": "skipped_idempotent", "stage": st, "active_root": str(active_root), "stamp": prev_stamp}
            results_by_stage[st] = res_skip
            print(f"[SKIP-IDEMPOTENT] stage={st} active_root={active_root}", flush=True)
            continue

        t_st = time.time()
        out_files: List[Path] = []
        stage_summary: Dict[str, Any] = {}

        if st == "build_blind_pack":
            if args.dry_run:
                print(f"[DRY-RUN] build_unified_blind_pack -> {active_root}", flush=True)
                stage_summary = {"status": "dry_run"}
            else:
                stage_summary = build_unified_blind_pack(
                    out_root=active_root,
                    v2_root=args.v2_root,
                    seed=int(args.seed.split(",")[0]),
                )
                out_files = [
                    Path(stage_summary["pack_dir"]) / "items_blind.jsonl",
                    Path(stage_summary["pack_dir"]) / "manifest_blind.json",
                    Path(stage_summary["unblind_key_path"]),
                ]

        elif st == "import_labels":
            key_cands = [
                active_root / "private_unblind_keys_v3/unblind_key_v3.json",
                base_root / "private_unblind_keys_v3/unblind_key_v3.json",
            ]
            key_p = next((p for p in key_cands if p.is_file()), None)
            if args.dry_run:
                print(f"[DRY-RUN] import_labels -> {active_root / 'labels/validated_labels_v3.json'}", flush=True)
                stage_summary = {"status": "dry_run"}
            else:
                if key_p is None:
                    raise FileNotFoundError("Missing unblind_key_v3.json; run --stage build_blind_pack first")
                if not args.labels_file and not args.rater_files:
                    raise ValueError("--labels-file or --rater-files is required for --stage import_labels")
                lbl_out = active_root / "labels/validated_labels_v3.json"
                imp = import_and_validate_labels(
                    key_p,
                    labels_file=args.labels_file,
                    rater_files=args.rater_files,
                    adjudication_file=args.adjudication_file,
                    production=not args.allow_fixture_test,
                    out_path=lbl_out,
                )
                stage_summary = {k: v for k, v in imp.items() if k != "items"}
                out_files = [lbl_out]

        elif st == "recompute_only":
            stage_summary, out_files = _run_recompute_only(
                active_root=active_root,
                base_root=base_root,
                v2_root=args.v2_root,
                sel_models=sel_models,
                sel_datasets=sel_datasets,
                sel_arm=args.arm,
                sel_seed=args.seed,
                dry_run=args.dry_run,
            )

        elif st == "build_report":
            if args.dry_run:
                print(f"[DRY-RUN] generate_all_v3_reports -> {args.docs_dir}", flush=True)
                stage_summary = {"status": "dry_run"}
            else:
                from workbench.probes_v3.report_v3 import generate_all_v3_reports

                stage_summary = generate_all_v3_reports(
                    v3_root=active_root,
                    v2_root=args.v2_root,
                    docs_dir=args.docs_dir,
                )
                # Docs can be cleanly regenerated later (e.g. after human labels arrive),
                # so track them in mutable_live_outputs rather than locking immutable artifact SHAs.
                doc_paths = _collect_existing_files(
                    [args.docs_dir / fn for fn in stage_summary.get("generated_files", [])]
                )
                stage_summary["mutable_doc_outputs"] = [
                    {"path": str(p), "bytes": int(p.stat().st_size), "mutable_regenerated_doc": True}
                    for p in doc_paths
                ]
                out_files = []

        elif st == "run_tests":
            test_out = active_root / "manifest/test_v3_results.json"
            _run_subprocess(
                [CTL_PY, str(REPO_ROOT / "workbench/probes_v3/test_v3.py"), "--out", str(test_out)],
                log_path=active_root / "logs/test_v3.log",
                dry_run=args.dry_run,
            )
            if not args.dry_run and test_out.is_file():
                stage_summary = {k: v for k, v in json.loads(test_out.read_text(encoding="utf-8")).items() if k != "tests"}
                out_files = [test_out]
            else:
                stage_summary = {"status": "dry_run"}

        elif st == "verify":
            ver_out = active_root / "verify_v3_report.json"
            if args.dry_run:
                print(f"[DRY-RUN] verify_v3_all -> {ver_out}", flush=True)
                stage_summary = {"status": "dry_run"}
            else:
                rep = verify_v3_all(
                    artifacts_dir=active_root,
                    docs_dir=args.docs_dir,
                    v2_root=args.v2_root,
                    out_path=ver_out,
                    run_live_tests=True,
                )
                if rep["total_errors"] > 0:
                    raise RuntimeError(f"verify_v3 failed with {rep['total_errors']} errors: {rep['errors']}")
                snap_dir = active_root / "verification"
                snap_dir.mkdir(parents=True, exist_ok=True)
                utc_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                snap_p = snap_dir / f"verify_v3_report_{utc_tag}.json"
                seq = 1
                while snap_p.exists():
                    seq += 1
                    snap_p = snap_dir / f"verify_v3_report_{utc_tag}_{seq:02d}.json"
                snap_p.write_text(ver_out.read_text(encoding="utf-8"), encoding="utf-8")
                stage_summary = {
                    **{k: v for k, v in rep.items() if k != "checks"},
                    "mutable_live_report": True,
                    "live_report": {
                        "path": str(ver_out),
                        "mutable_live_report": True,
                        "bytes": int(ver_out.stat().st_size),
                    },
                    "immutable_snapshot": _file_digest_entry(snap_p),
                }
                out_files = [snap_p]

        else:
            stage_summary, out_files = _dispatch_worker3a_module(
                stage=st,
                active_root=active_root,
                v2_root=args.v2_root,
                sel_models=sel_models,
                sel_datasets=sel_datasets,
                sel_arm=args.arm,
                sel_seed=args.seed,
                force=args.force,
                dry_run=args.dry_run,
            )

        dt = time.time() - t_st
        if not args.dry_run:
            stamp_p = _write_stage_stamp(
                active_root=active_root,
                stage=st,
                run_id=args.run_id,
                protocol_version=args.protocol_version,
                cohort_hash=cohort_hash,
                label_hash=label_hash,
                filter_sig=filter_sig,
                outputs=out_files,
                summary=stage_summary,
            )
            mutable_live: Optional[List[Dict[str, Any]]] = None
            log_outs: List[Path] = list(out_files)
            if st == "verify":
                mutable_live = [
                    {
                        "path": str(active_root / "verify_v3_report.json"),
                        "mutable_live_report": True,
                        "bytes": int((active_root / "verify_v3_report.json").stat().st_size),
                    },
                    {
                        "path": str(stamp_p),
                        "mutable_live_report": True,
                        "bytes": int(stamp_p.stat().st_size),
                    },
                ]
            elif st == "build_report":
                mutable_live = list(stage_summary.get("mutable_doc_outputs", [])) + [
                    {
                        "path": str(stamp_p),
                        "mutable_live_report": True,
                        "bytes": int(stamp_p.stat().st_size),
                    },
                ]
            else:
                log_outs.append(stamp_p)
            _append_execution_log(
                exec_log_p,
                stage=st,
                run_id=args.run_id,
                protocol_version=args.protocol_version,
                filters=filters,
                exit_code=0,
                duration_sec=dt,
                status="completed",
                active_root=active_root,
                invalidated_stages=invalidated,
                output_files=log_outs,
                mutable_live_outputs=mutable_live,
            )
        results_by_stage[st] = {
            "status": "dry_run" if args.dry_run else "completed",
            "active_root": str(active_root),
            "invalidated_stages": invalidated,
            "summary": stage_summary,
        }

    return {
        "run_id": args.run_id,
        "protocol_version": args.protocol_version,
        "active_root": str(active_root),
        "invalidated_stages": invalidated,
        "stages": results_by_stage,
    }


def main() -> None:
    res = run_cli()
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
