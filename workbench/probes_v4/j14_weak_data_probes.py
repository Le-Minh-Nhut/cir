"""J14: Weak-data probes (F23 gaze, F09 count, F24 pose, F21 SKU, F13 pragmatic) — descriptive + blocker ledger."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    CIRR_DIR,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V2_ROOT,
    V3_ROOT,
    atomic_write_json,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_cohorts_v2, load_edir_bundle, load_pinpoint_bundle  # noqa: E402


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


def main() -> None:
    ap = argparse.ArgumentParser(description="J14 Weak-Data Probes")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = run_root / "j14_weak_data"
    hb_dir = run_root / "heartbeats"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    write_heartbeat(hb, "j14_weak_data_probes", "descriptive_f13", 0, 2)
    pp = load_pinpoint_bundle()
    edir = load_edir_bundle()
    cohorts = load_cohorts_v2()

    f13_csv, f13_by_model = _descriptive_pinpoint_f13(pp)
    with (out_dir / "j14_pinpoint_f13_descriptive.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "category", "n_queries", "raw_map10", "noref_map10", "raw_r1", "raw_r10"])
        w.writeheader()
        w.writerows(f13_csv)

    # Audit verified/curation availability WITHOUT using regex or CLIP-similarity proxy as GT!
    gaze_rx = re.compile(r"\b(look(?:ing)?\s+(?:at|toward|left|right|up|down|away)|gaze|eyes?\b)\b", re.I)
    n_edir_test_gaze = sum(1 for r in cohorts.get("e11_items_v2", []) if "F23_genuine_gaze" in r.get("tags", []))
    n_edir_card_strict = sum(1 for r in cohorts.get("e11_items_v2", []) if "F09_cardinality" in r.get("tags", []))
    n_edir_pose_regex = len(cohorts.get("e10_f24_v2", []))
    n_fiq_f21_proxy = len(cohorts.get("e10_f21_v2", []))

    cirr_val_p = CIRR_DIR / "captions/cap.rc2.val.json"
    cirr_val_n = len(read_json(cirr_val_p)) if cirr_val_p.is_file() else 0

    missing_rows = [
        {"F_id": "F23", "status": "blocked_labels", "available_n": n_edir_test_gaze, "blocker_reason": "Only n=5 filtered genuine gaze items in EDIR test; lacks direct human gaze annotations distinguishing subject gaze from camera angle."},
        {"F_id": "F09", "status": "blocked_labels", "available_n": n_edir_card_strict, "blocker_reason": "Strict count 1..4 test cohort n=19 (e11=35); lacks non-occluded count-balanced distractor human verification."},
        {"F_id": "F24", "status": "blocked_labels", "available_n": n_edir_pose_regex, "blocker_reason": "Existing e10_f24_v2 (n=45) is regex-derived (~11/45 false positives); requires human limb-pose verification + paired behavioral distractors."},
        {"F_id": "F21", "status": "blocked_data", "available_n": n_fiq_f21_proxy, "blocker_reason": "FashionIQ lacks SKU/product ID metadata; e10_f21_v2 (n=75) is a CLIP>=0.76 studio-vs-natural proxy awaiting human same-SKU confirmation."},
        {"F_id": "F13", "status": "blocked_labels", "available_n": 33 + 70 + 508, "blocker_reason": "PinPoint descriptive Explore(33)/Complement(70)/ContextFit(508) computed on official qrels, but direct pragmatic blindness requires human relevance on prompt controls."},
    ]
    with (out_dir / "j14_missing_direct_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["F_id", "status", "available_n", "blocker_reason"])
        w.writeheader()
        w.writerows(missing_rows)

    summary = {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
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
    atomic_write_json(hb_dir / "j14_weak_data_probes.terminal.json", {
        "status": "blocked_labels",
        "reason": "PinPoint F13 descriptive metrics computed cleanly; direct F23/F09/F24/F21/F13 tests blocked awaiting direct human labels (regex-as-GT refused).",
    })
    write_heartbeat(hb, "j14_weak_data_probes", "done", 2, 2)
    print("[J14] Wrote PinPoint F13 descriptive metrics and exact F23/F09/F24/F21/F13 blockers.", flush=True)


if __name__ == "__main__":
    main()
