"""J14: Weak-data probes (F23 gaze, F09 count, F24 pose, F21 SKU, F13 pragmatic) — descriptive + blocker ledger."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v3.semantic_labels_v3 import ALLOWED_PRODUCTION_LABEL_SOURCES  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    CIRR_DIR,
    DEFAULT_BOOT_SEED,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V2_ROOT,
    V3_ROOT,
    atomic_write_json,
    cluster_bootstrap_ci,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_cohorts_v2, load_edir_bundle, load_pinpoint_bundle  # noqa: E402

DIRECT_FIDS = ("F23", "F09", "F24", "F21", "F13")
MIN_HUMAN_ITEMS_PER_FAILURE = 20
_FORBIDDEN_LABEL_TOKENS = ("proxy", "vlm", "llm", "regex", "synthetic")

DIRECT_PROBE_SPECS: Dict[str, Dict[str, Any]] = {
    "F23": {"requires_paired_control": False, "allowed_domain": (0.0, 1.0)},
    "F09": {"requires_paired_control": False, "allowed_domain": (0.0, 1.0)},
    "F24": {"requires_paired_control": True, "allowed_domain": (0.0, 1.0)},
    "F21": {"requires_paired_control": True, "allowed_domain": (0.0, 1.0)},
    "F13": {"requires_paired_control": True, "allowed_domain": (0.0, 1.0)},
}


def _parse_binary_hit(val: Any) -> Optional[float]:
    """Validate strictly finite binary score in {0, 1}, rejecting bool, str, NaN, Inf, and out-of-range values."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    f = float(val)
    if not math.isfinite(f) or f not in (0.0, 1.0):
        return None
    return f


def _validate_nonempty_str(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            val = str(val)
        else:
            return None
    s = val.strip()
    return s if s else None


def ingest_direct_human_labels(direct_labels_path: Path) -> Dict[str, Any]:
    """Validate schema, IDs, groups, value domain, paired controls, and per-model counts with strict proxy refusal."""
    if not direct_labels_path.is_file():
        return {"status": "missing_file", "human_verified": False, "path": str(direct_labels_path), "by_failure": {}, "rejected_failures": {}}

    doc = read_json(direct_labels_path)
    if not isinstance(doc, dict):
        return {"status": "invalid_schema", "human_verified": False, "path": str(direct_labels_path), "by_failure": {}, "rejected_failures": {}}

    src = str(doc.get("label_source", "")).strip()
    src_low = src.lower()
    if src not in ALLOWED_PRODUCTION_LABEL_SOURCES or any(tok in src_low for tok in _FORBIDDEN_LABEL_TOKENS):
        return {
            "status": "refused_non_human_label_source",
            "human_verified": False,
            "path": str(direct_labels_path),
            "label_source": src,
            "by_failure": {},
            "rejected_failures": {},
        }
    if not bool(doc.get("adjudication_complete", False)):
        return {
            "status": "awaiting_adjudication",
            "human_verified": False,
            "path": str(direct_labels_path),
            "label_source": src,
            "by_failure": {},
            "rejected_failures": {},
        }

    failures_blob = doc.get("failures")
    if not isinstance(failures_blob, dict):
        return {
            "status": "invalid_schema",
            "human_verified": False,
            "path": str(direct_labels_path),
            "label_source": src,
            "by_failure": {},
            "rejected_failures": {},
        }

    by_failure: Dict[str, Any] = {}
    rejected_failures: Dict[str, Any] = {}
    for fid in DIRECT_FIDS:
        if fid not in failures_blob:
            continue
        raw_items = failures_blob.get(fid)
        spec = DIRECT_PROBE_SPECS[fid]
        requires_ctrl = bool(spec["requires_paired_control"])
        if not isinstance(raw_items, list):
            rejected_failures[fid] = {
                "status": "invalid_schema",
                "n_raw_items": 0,
                "n_valid_items": 0,
                "per_model_valid_counts": {},
                "validation_errors": [f"{fid}: expected list of items"],
            }
            continue

        seen_ids: set = set()
        validation_errors: List[str] = []
        valid_item_ids: List[str] = []
        model_vals: Dict[str, List[float]] = defaultdict(list)
        model_ctrl: Dict[str, List[float]] = defaultdict(list)
        model_missing_ctrl: Dict[str, int] = defaultdict(int)
        model_gids: Dict[str, List[str]] = defaultdict(list)

        for idx, it in enumerate(raw_items):
            if not isinstance(it, dict):
                validation_errors.append(f"row_{idx}:not_a_dict")
                continue

            raw_iid = it.get("item_id") if it.get("item_id") is not None else it.get("query_id")
            iid = _validate_nonempty_str(raw_iid)
            if iid is None:
                validation_errors.append(f"row_{idx}:missing_item_id")
                continue
            if iid in seen_ids:
                validation_errors.append(f"row_{idx}:duplicate_item_id:{iid}")
                continue
            seen_ids.add(iid)

            raw_gid = it.get("group_id") if it.get("group_id") is not None else it.get("scene_id")
            gid = _validate_nonempty_str(raw_gid)
            if gid is None:
                validation_errors.append(f"row_{idx}:missing_group_id:{iid}")
                continue

            has_model_hits = "model_hits" in it and it.get("model_hits") is not None
            has_scalar_hit = "correct" in it and it.get("correct") is not None
            if not has_model_hits and not has_scalar_hit:
                validation_errors.append(f"row_{idx}:missing_hits_payload:{iid}")
                continue

            row_obs: List[Tuple[str, float, Optional[float]]] = []
            row_ok = True
            if has_model_hits:
                hits = it.get("model_hits")
                if not isinstance(hits, dict) or len(hits) == 0:
                    validation_errors.append(f"row_{idx}:empty_or_invalid_model_hits:{iid}")
                    row_ok = False
                else:
                    ctrl_raw = it.get("control_hits")
                    if ctrl_raw is not None and not isinstance(ctrl_raw, dict):
                        validation_errors.append(f"row_{idx}:invalid_control_hits_type:{iid}")
                        row_ok = False
                        ctrl_raw = {}
                    ctrl_dict: Dict[str, Any] = ctrl_raw if isinstance(ctrl_raw, dict) else {}
                    orphan_ctrl = set(ctrl_dict.keys()) - set(hits.keys())
                    if orphan_ctrl:
                        validation_errors.append(f"row_{idx}:orphan_control_keys:{sorted(orphan_ctrl)}")
                        row_ok = False
                    for mk_raw, hv_raw in hits.items():
                        mk = _validate_nonempty_str(mk_raw)
                        hv = _parse_binary_hit(hv_raw)
                        if mk is None or hv is None:
                            validation_errors.append(f"row_{idx}:invalid_hit_value:{mk_raw}={hv_raw!r}")
                            row_ok = False
                            continue
                        cv: Optional[float] = None
                        if mk in ctrl_dict:
                            cv = _parse_binary_hit(ctrl_dict[mk])
                            if cv is None:
                                validation_errors.append(f"row_{idx}:invalid_control_value:{mk}={ctrl_dict[mk]!r}")
                                row_ok = False
                                continue
                        elif requires_ctrl:
                            validation_errors.append(f"row_{idx}:missing_required_paired_control:{mk}:{iid}")
                            row_ok = False
                            continue
                        row_obs.append((mk, hv, cv))
            else:
                hv = _parse_binary_hit(it.get("correct"))
                if hv is None:
                    validation_errors.append(f"row_{idx}:invalid_correct_value:{it.get('correct')!r}")
                    row_ok = False
                cv = None
                if "control_correct" in it and it.get("control_correct") is not None:
                    cv = _parse_binary_hit(it.get("control_correct"))
                    if cv is None:
                        validation_errors.append(f"row_{idx}:invalid_control_correct:{it.get('control_correct')!r}")
                        row_ok = False
                elif requires_ctrl:
                    validation_errors.append(f"row_{idx}:missing_required_paired_control:overall:{iid}")
                    row_ok = False
                if row_ok and hv is not None:
                    row_obs.append(("overall", hv, cv))

            if not row_ok or not row_obs:
                continue
            valid_item_ids.append(iid)
            for mk, hv, cv in row_obs:
                model_vals[mk].append(hv)
                model_gids[mk].append(gid)
                if cv is not None:
                    model_ctrl[mk].append(cv)
                else:
                    model_missing_ctrl[mk] += 1

        per_model_counts = {mk: len(vals) for mk, vals in sorted(model_vals.items())}
        if not per_model_counts:
            validation_errors.append(f"{fid}:no_valid_model_observations")
        for mk, n_mk in per_model_counts.items():
            if n_mk < MIN_HUMAN_ITEMS_PER_FAILURE:
                validation_errors.append(f"{fid}:{mk}:insufficient_valid_items:{n_mk}<{MIN_HUMAN_ITEMS_PER_FAILURE}")
            if len(set(model_gids[mk])) < 2:
                validation_errors.append(f"{fid}:{mk}:insufficient_unique_groups:{len(set(model_gids[mk]))}<2")
            n_ctrl_mk = len(model_ctrl.get(mk, []))
            if requires_ctrl and n_ctrl_mk != n_mk:
                validation_errors.append(f"{fid}:{mk}:missing_required_paired_controls:{n_ctrl_mk}/{n_mk}")
            elif 0 < n_ctrl_mk < n_mk:
                validation_errors.append(f"{fid}:{mk}:inconsistent_partial_paired_controls:{n_ctrl_mk}/{n_mk}")

        if validation_errors:
            rejected_failures[fid] = {
                "F_id": fid,
                "status": "validation_rejected_blocked",
                "n_raw_items": len(raw_items),
                "n_valid_items": len(valid_item_ids),
                "per_model_valid_counts": per_model_counts,
                "validation_errors": validation_errors[:25],
                "n_validation_errors": len(validation_errors),
            }
            continue

        per_model: Dict[str, Any] = {}
        for mk, vals in sorted(model_vals.items()):
            gids = model_gids[mk]
            ci = cluster_bootstrap_ci(vals, gids, n_boot=2000, seed=DEFAULT_BOOT_SEED)
            entry: Dict[str, Any] = {"n": len(vals), "n_groups": len(set(gids)), **ci}
            if len(model_ctrl.get(mk, [])) == len(vals):
                entry["paired_vs_control"] = paired_cluster_bootstrap_ci(
                    vals, model_ctrl[mk], gids, n_boot=2000, seed=DEFAULT_BOOT_SEED
                )
            per_model[mk] = entry
        by_failure[fid] = {
            "F_id": fid,
            "status": "completed_human_verified",
            "n_items": len(valid_item_ids),
            "n_raw_items": len(raw_items),
            "per_model_valid_counts": per_model_counts,
            "requires_paired_control": requires_ctrl,
            "label_source": src,
            "models": per_model,
        }

    return {
        "status": "human_labels_loaded",
        "human_verified": True,
        "path": str(direct_labels_path),
        "label_source": src,
        "by_failure": by_failure,
        "rejected_failures": rejected_failures,
    }


def _descriptive_pinpoint_f13(pp: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute descriptive PinPoint category metrics across 16 specialists + GME on official qrels."""
    q_cat = {str(r["query_id"]): str(r.get("category", "UNKNOWN")) for r in pp["test"]}
    rows_csv: List[Dict[str, Any]] = []
    by_model: Dict[str, Any] = {}

    for spec in MODEL_SPECS:
        pq_p = V2_ROOT / "models/pinpoint" / spec.key / "e05_v2_per_query.jsonl"
        ep_p = V2_ROOT / "models/pinpoint" / spec.key / "e05_v2.json"
        if not pq_p.is_file():
            continue
        recs = read_jsonl(pq_p)
        by_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_c[q_cat.get(str(r["query_id"]), str(r.get("category", "UNKNOWN")))].append(r)
        cat_out = {}
        for cat, sub in sorted(by_c.items()):
            r1 = float(np.mean([1.0 if int(x["rank_fus"]) == 1 else 0.0 for x in sub]))
            r10 = float(np.mean([1.0 if int(x["rank_fus"]) <= 10 else 0.0 for x in sub]))
            cat_out[cat] = {"n": len(sub), "raw_r1": r1, "raw_r10": r10}
            rows_csv.append({
                "model": spec.key,
                "category": cat,
                "n_queries": len(sub),
                "raw_map10": "NA_r1_only_in_v2_pq",
                "noref_map10": "NA_r1_only_in_v2_pq",
                "raw_r1": round(r1, 6),
                "raw_r10": round(r10, 6),
            })
        by_model[spec.key] = cat_out

    # GME-2B full 109,598 has full raw_ap10 & noref_ap10
    gme_p = V3_ROOT / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl"
    if gme_p.is_file():
        grows = read_jsonl(gme_p)
        by_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in grows:
            by_c[str(r.get("category", q_cat.get(str(r["query_id"]), "UNKNOWN")))].append(r)
        cat_out = {}
        for cat, sub in sorted(by_c.items()):
            rmap = float(np.mean([float(x["raw_ap10"]) for x in sub]))
            nmap = float(np.mean([float(x["noref_ap10"]) for x in sub]))
            r1 = float(np.mean([float(x["raw_r1"]) for x in sub]))
            r10 = float(np.mean([float(x["raw_r10"]) for x in sub]))
            cat_out[cat] = {"n": len(sub), "raw_map10": rmap, "noref_map10": nmap, "raw_r1": r1, "raw_r10": r10}
            rows_csv.append({
                "model": "gme_2b",
                "category": cat,
                "n_queries": len(sub),
                "raw_map10": round(rmap, 6),
                "noref_map10": round(nmap, 6),
                "raw_r1": round(r1, 6),
                "raw_r10": round(r10, 6),
            })
        by_model["gme_2b"] = cat_out
    return rows_csv, by_model


def run_j14(run_root: Path, direct_labels_path: Path, skip_descriptive: bool = False) -> Dict[str, Any]:
    out_dir = run_root / "j14_weak_data"
    hb_dir = run_root / "heartbeats"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    write_heartbeat(hb, "j14_weak_data_probes", "descriptive_f13", 0, 3)
    if skip_descriptive:
        f13_csv, f13_by_model = [], {}
        n_edir_test_gaze = 5
        n_edir_card_strict = 35
        n_edir_pose_regex = 45
        n_fiq_f21_proxy = 75
        cirr_val_n = 0
    else:
        pp = load_pinpoint_bundle()
        _ = load_edir_bundle()
        cohorts = load_cohorts_v2()
        f13_csv, f13_by_model = _descriptive_pinpoint_f13(pp)
        with (out_dir / "j14_pinpoint_f13_descriptive.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "category", "n_queries", "raw_map10", "noref_map10", "raw_r1", "raw_r10"])
            w.writeheader()
            w.writerows(f13_csv)
        n_edir_test_gaze = sum(1 for r in cohorts.get("e11_items_v2", []) if "F23_genuine_gaze" in r.get("tags", []))
        n_edir_card_strict = sum(1 for r in cohorts.get("e11_items_v2", []) if "F09_cardinality" in r.get("tags", []))
        n_edir_pose_regex = len(cohorts.get("e10_f24_v2", []))
        n_fiq_f21_proxy = len(cohorts.get("e10_f21_v2", []))
        cirr_val_p = CIRR_DIR / "captions/cap.rc2.val.json"
        cirr_val_n = len(read_json(cirr_val_p)) if cirr_val_p.is_file() else 0

    write_heartbeat(hb, "j14_weak_data_probes", "ingest_direct_labels", 1, 3)
    direct_ingest = ingest_direct_human_labels(direct_labels_path)
    verified_fids = direct_ingest.get("by_failure", {})
    rejected_fids = direct_ingest.get("rejected_failures", {})

    base_blockers = {
        "F23": ("blocked_labels", n_edir_test_gaze, "Only n=5 filtered genuine gaze items in EDIR test; lacks direct human gaze annotations distinguishing subject gaze from camera angle."),
        "F09": ("blocked_labels", n_edir_card_strict, "Strict count 1..4 test cohort n=19 (e11=35); lacks non-occluded count-balanced distractor human verification."),
        "F24": ("blocked_labels", n_edir_pose_regex, "Existing e10_f24_v2 (n=45) is regex-derived (~11/45 false positives); requires human limb-pose verification + paired behavioral distractors."),
        "F21": ("blocked_data", n_fiq_f21_proxy, "FashionIQ lacks SKU/product ID metadata; e10_f21_v2 (n=75) is a CLIP>=0.76 studio-vs-natural proxy awaiting human same-SKU confirmation."),
        "F13": ("blocked_labels", 33 + 70 + 508, "PinPoint descriptive Explore(33)/Complement(70)/ContextFit(508) computed on official qrels, but direct pragmatic blindness requires human relevance on prompt controls."),
    }

    missing_rows: List[Dict[str, Any]] = []
    for fid in DIRECT_FIDS:
        if fid in verified_fids:
            missing_rows.append({
                "F_id": fid,
                "status": "completed_human_verified",
                "available_n": verified_fids[fid]["n_items"],
                "blocker_reason": "none",
            })
        else:
            st_default, n_avail, rsn_default = base_blockers[fid]
            if fid in rejected_fids:
                rej = rejected_fids[fid]
                rsn_default = f"REJECTED invalid human direct labels (valid={rej['n_valid_items']}/{rej['n_raw_items']}, errors={rej['validation_errors'][:3]}); {rsn_default}"
            elif direct_ingest["status"] == "refused_non_human_label_source":
                rsn_default = f"REFUSED non-human label_source={direct_ingest.get('label_source')}; {rsn_default}"
            missing_rows.append({
                "F_id": fid,
                "status": st_default,
                "available_n": n_avail,
                "blocker_reason": rsn_default,
            })

    with (out_dir / "j14_missing_direct_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["F_id", "status", "available_n", "blocker_reason"])
        w.writeheader()
        w.writerows(missing_rows)

    all_complete = all(r["status"] == "completed_human_verified" for r in missing_rows)
    if direct_ingest["status"] == "refused_non_human_label_source":
        overall_status = "blocked_labels"
        overall_reason = f"Refused non-human direct label_source={direct_ingest.get('label_source')} (strict human-label gate intact)."
    elif all_complete:
        overall_status = "completed"
        overall_reason = "All 5 weak-data failures (F23, F09, F24, F21, F13) evaluated on verified human direct labels."
    else:
        overall_status = "blocked_labels"
        pending_fids = [r["F_id"] for r in missing_rows if r["status"] != "completed_human_verified"]
        done_fids = [r["F_id"] for r in missing_rows if r["status"] == "completed_human_verified"]
        overall_reason = f"Completed human direct failures={done_fids}; remaining blocked failures={pending_fids} (regex-as-GT refused)."

    summary = {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "status": overall_status,
        "direct_labels_ingest": {k: v for k, v in direct_ingest.items() if k != "by_failure"},
        "direct_human_metrics": verified_fids,
        "f13_descriptive": f13_by_model,
        "f13_caveat": "Low category accuracy on official PinPoint qrels does NOT establish pragmatic intent blindness without human-verified matched prompt controls.",
        "failure_gates": missing_rows,
        "curation_counts": {
            "cirr_val_available_for_future_curation": cirr_val_n,
            "edir_test_gaze_strict": n_edir_test_gaze,
            "edir_test_pose_regex_unverified": n_edir_pose_regex,
            "fiq_f21_clip_proxy_unverified": n_fiq_f21_proxy,
            "regex_used_as_gt": False,
        },
    }
    atomic_write_json(out_dir / "j14_weak_data_summary.json", summary)
    term_p = hb_dir / "j14_weak_data_probes.terminal.json"
    if overall_status == "completed":
        if term_p.exists():
            term_p.unlink()
    else:
        atomic_write_json(term_p, {"status": overall_status, "reason": overall_reason})
    write_heartbeat(hb, "j14_weak_data_probes", "done", 3, 3)
    print(f"[J14] status={overall_status}: {overall_reason}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="J14 Weak-Data Probes")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--direct-labels-path", type=Path, default=V3_ROOT / "labels/direct_weak_data_labels_v4.json")
    ap.add_argument("--skip-descriptive", action="store_true", help="Skip PinPoint/EDIR descriptive recompute (used in isolated human-label unit tests).")
    args = ap.parse_args()
    run_j14(Path(args.run_root), Path(args.direct_labels_path), skip_descriptive=bool(args.skip_descriptive))


if __name__ == "__main__":
    main()
