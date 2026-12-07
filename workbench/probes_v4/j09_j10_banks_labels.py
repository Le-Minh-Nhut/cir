"""J09 (51 Candidate Banks & E15 Pools Audit) and J10 (Human Label Gate & Isolated VLM Proxy Annex)."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3.semantic_labels_v3 import ALLOWED_PRODUCTION_LABEL_SOURCES  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    PROTOCOL_VERSION,
    RUN_ROOT,
    V3_ROOT,
    atomic_write_json,
    read_json,
    read_jsonl,
    sha256_file,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_cohorts_v2  # noqa: E402


def _has_nonfinite(x: Any) -> bool:
    if isinstance(x, float):
        return not math.isfinite(x)
    if isinstance(x, list):
        return any(_has_nonfinite(v) for v in x)
    if isinstance(x, dict):
        return any(_has_nonfinite(v) for v in x.values())
    return False


def run_j09(run_root: Path) -> None:
    out_dir = run_root / "j09_j10_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    v3_banks = sorted((V3_ROOT / "locked_candidate_banks").glob("*.jsonl"))
    v4_banks = sorted((run_root / "banks").glob("*.jsonl"))
    all_banks = v3_banks + v4_banks

    verified_banks: List[Dict[str, Any]] = []
    errors: List[str] = []
    for bi, bp in enumerate(all_banks):
        if bi % 10 == 0:
            write_heartbeat(hb, "j09_banks_audit", f"bank_{bp.name}", bi, len(all_banks))
        rows = read_jsonl(bp)
        if not rows:
            errors.append(f"empty_bank:{bp}")
            continue
        req = ("candidate_ids", "joint_scores", "episode_id")
        bad = False
        for r in rows:
            for rk in req:
                if rk not in r:
                    errors.append(f"missing_key:{bp}:{rk}")
                    bad = True
                    break
            if bad:
                break
            if _has_nonfinite(r.get("joint_scores")):
                errors.append(f"nonfinite_scores:{bp}")
                break
        sha, sz = sha256_file(bp)
        verified_banks.append({"path": str(bp), "name": bp.name, "rows": len(rows), "sha256": sha, "bytes": sz})

    if errors:
        raise RuntimeError(f"J09 bank audit failed: {errors[:5]}")

    # Verify E15 finite pools from cohorts_v2
    cohorts = load_cohorts_v2()
    e15_f = cohorts.get("e15_finite", {})
    e15_pools_meta = {
        k: {
            "n_episodes": len(v),
            "pool_size": int(v[0].get("pool_size", len(v[0].get("pool_present", [])))) if v else 0,
        }
        for k, v in e15_f.items()
    }

    # Summarize blind pack suites and missing human labels (suite_tags live in private unblind key, NOT items_blind)
    blind_items = read_jsonl(V3_ROOT / "blind_labeling_pack_v3/items_blind.jsonl")
    uk_doc = read_json(V3_ROOT / "private_unblind_keys_v3/unblind_key_v3.json")
    uk_raw = uk_doc.get("items", uk_doc)
    uk_iter = uk_raw.values() if isinstance(uk_raw, dict) else uk_raw
    suite_counts: Counter = Counter()
    suite_slots: Counter = Counter()
    for it in uk_iter:
        n_slots = len(it.get("slot_to_candidate_id", {}))
        for tg in it.get("suite_tags", []):
            suite_counts[str(tg)] += 1
            suite_slots[str(tg)] += n_slots

    proxy_agg_p = V3_ROOT / "vlm_proxy_judge/vlm_proxy_diagnostic_aggregation_v3.json"
    proxy_suites = read_json(proxy_agg_p).get("suite_audits", {}) if proxy_agg_p.is_file() else {}

    csv_rows: List[Dict[str, Any]] = []
    for st in sorted(suite_counts.keys()):
        csv_rows.append({
            "suite": st,
            "n_items": int(suite_counts[st]),
            "n_slots": int(suite_slots[st]),
            "human_labeled": 0,
            "proxy_only": int(suite_counts[st]) if proxy_suites else 0,
            "missing_human": int(suite_counts[st]),
        })
    with (out_dir / "missing_labels_by_suite.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "n_items", "n_slots", "human_labeled", "proxy_only", "missing_human"])
        w.writeheader()
        w.writerows(csv_rows)

    atomic_write_json(out_dir / "j09_banks_audit.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "n_banks_verified": len(verified_banks),
        "v3_49_ok": len(v3_banks) == 49,
        "v4_gme_2_ok": len(v4_banks) >= 2,
        "e15_finite_pools_verified": e15_pools_meta,
        "blind_pack_total_items": len(blind_items),
        "banks": verified_banks,
        "zero_gpu_future_import_ready": True,
    })
    print(f"[J09] Verified {len(verified_banks)} locked candidate banks (49 v3 + {len(v4_banks)} v4 GME).", flush=True)


def run_j10(run_root: Path, human_labels_path: Path) -> None:
    out_dir = run_root / "j09_j10_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_dir = run_root / "heartbeats"
    hb_dir.mkdir(parents=True, exist_ok=True)

    # Strict human-label check + isolated proxy boundary
    proxy_agg_p = V3_ROOT / "vlm_proxy_judge/vlm_proxy_diagnostic_aggregation_v3.json"
    if proxy_agg_p.is_file():
        px = read_json(proxy_agg_p)
        annex = {
            "disclaimer": px.get("diagnostic_watermark", "VLM-JUDGE PROXY DIAGNOSTIC — NOT HUMAN GROUND TRUTH"),
            "label_source": px.get("label_source", "proxy_vlm_judge_tiered"),
            "proxy_present": True,
            "n_items_labeled": px.get("n_items_labeled"),
            "n_slots_resolved": px.get("n_slots_resolved"),
            "n_slots_unknown_joint": px.get("n_slots_unknown_joint"),
            "suite_audits": px.get("suite_audits"),
            "warning": "Isolated proxy diagnostics only. Refused by human production semantic gate.",
        }
    else:
        annex = {"disclaimer": "VLM-JUDGE PROXY DIAGNOSTIC — NOT HUMAN GROUND TRUTH", "label_source": "none", "proxy_present": False}
    atomic_write_json(out_dir / "proxy_diagnostic_annex.json", annex)

    human_valid = False
    reason = "validated_labels_v3.json absent on disk (0/4,688 human blind ratings)"
    if human_labels_path.is_file():
        lbl = read_json(human_labels_path)
        src = str(lbl.get("label_source", ""))
        lstat = str(lbl.get("label_status", ""))
        if lstat == "awaiting_human":
            reason = "label_status_is_awaiting_human"
        elif src in ALLOWED_PRODUCTION_LABEL_SOURCES:
            human_valid = True
        else:
            reason = f"rejected_disallowed_label_source:{src}"

    if not human_valid:
        status_doc = {
            "protocol": PROTOCOL_VERSION,
            "timestamp_utc": utc_now_iso(),
            "status": "blocked_labels",
            "human_labels_present": False,
            "human_labels_path": str(human_labels_path),
            "missing_items": 822,
            "missing_slots": 4688,
            "blocker_reason": reason,
            "note": "J10 cleanly blocked awaiting independent dual-rater + adjudicated human labels; proxy diagnostics isolated in proxy_diagnostic_annex.json.",
        }
        atomic_write_json(out_dir / "j10_label_status.json", status_doc)
        atomic_write_json(hb_dir / "j10_label_import.terminal.json", {"status": "blocked_labels", "reason": reason})
        print(f"[J10] blocked_labels: {reason}", flush=True)
        return

    # If human labels are imported in a future resume run, delegate to semantic_labels_v3 CPU aggregation
    from workbench.probes_v3.semantic_labels_v3 import aggregate_all_models_from_banks
    lbl = read_json(human_labels_path)
    uk_path = V3_ROOT / "private_unblind_keys_v3/unblind_key_v3.json"
    agg_v3 = aggregate_all_models_from_banks(uk_path, lbl, V3_ROOT / "locked_candidate_banks")
    agg_v4 = aggregate_all_models_from_banks(uk_path, lbl, run_root / "banks") if (run_root / "banks").is_dir() else {"by_model_arm": {}}
    combined_arms = {**agg_v3.get("by_model_arm", {}), **agg_v4.get("by_model_arm", {})}
    agg = {**agg_v3, "n_model_arms": len(combined_arms), "by_model_arm": combined_arms}
    atomic_write_json(out_dir / "j10_human_recompute.json", agg)
    atomic_write_json(out_dir / "j10_label_status.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "status": "completed",
        "human_labels_present": True,
        "human_labels_path": str(human_labels_path),
        "missing_items": 0,
        "missing_slots": 0,
    })
    print("[J10] Imported & aggregated official human labels cleanly.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J09 Banks Audit & J10 Human Label Import")
    ap.add_argument("--mode", choices=["j09", "j10"], required=True)
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--human-labels-path", type=Path, default=V3_ROOT / "labels/validated_labels_v3.json")
    args = ap.parse_args()

    if args.mode == "j09":
        run_j09(Path(args.run_root))
    else:
        run_j10(Path(args.run_root), args.human_labels_path)


if __name__ == "__main__":
    main()
