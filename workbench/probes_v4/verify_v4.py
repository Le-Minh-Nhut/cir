"""Standalone zero-GPU reviewer reducer and verifier for CIR One-Run v4.1.

Supports both full verification against `probe_runs/` and standalone `--export-only`
verification solely against `docs/.../evidence_export/` so an external reviewer can
independently recompute J12/J13 paired cluster CIs, training-seed variance, and check
every F01-F29 gate, job count, J01 native schema, J07 BH-FDR table, and SHA-256 digest.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    RUN_ROOT,
    atomic_write_json,
    read_json,
    sha256_file,
    utc_now_iso,
)
from workbench.probes_v4.j12_v06_train import recompute_j12_contrasts_from_per_query  # noqa: E402
from workbench.probes_v4.j13_e16_train import recompute_j13_contrasts_from_per_query  # noqa: E402

DEFAULT_DOCS_DIR = REPO_ROOT / "workbench/docs/reviews/20261206-cir-failure-confirmation-v4"
HUMAN_GATED_FIDS = frozenset({"F04", "F09", "F13", "F17", "F19", "F21", "F23", "F24", "F26"})


def verify_v4_deliverables(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    run_root: Optional[Path] = RUN_ROOT,
    export_only: bool = False,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Run all 6 independent verification & recomputation checks; return structured report."""
    errors: List[str] = []
    warnings: List[str] = []
    export_dir = docs_dir / "evidence_export"
    src_base = export_dir if (export_only or run_root is None) else run_root

    def _p(exp_name: str, run_rel: str) -> Path:
        if export_only or run_root is None:
            return export_dir / exp_name
        cand = run_root / run_rel
        return cand if cand.is_file() else (export_dir / exp_name)

    checks: Dict[str, Any] = {}

    # 1. Evidence index SHA-256 integrity
    idx_p = export_dir / "evidence_index.json"
    if not idx_p.is_file():
        errors.append(f"Missing {idx_p}")
    else:
        idx = read_json(idx_p)
        sha_bad = []
        for entry in idx.get("files", []):
            fp = export_dir / str(entry["name"])
            if not fp.is_file():
                sha_bad.append(f"missing:{entry['name']}")
                continue
            sha, sz = sha256_file(fp)
            if sha != entry["sha256"] or sz != int(entry["bytes"]):
                sha_bad.append(f"mismatch:{entry['name']}")
        if sha_bad:
            errors.append(f"evidence_index digest errors: {sha_bad}")
        checks["evidence_index"] = {"n_files": len(idx.get("files", [])), "errors": sha_bad}

    # 2. FINAL_STATUS.json counts & proxy boundary
    fs_p = _p("FINAL_STATUS.json", "report/FINAL_STATUS.json")
    fs = read_json(fs_p) if fs_p.is_file() else {}
    if not fs:
        errors.append(f"Missing FINAL_STATUS.json at {fs_p}")
    else:
        cnt = fs.get("counts", {})
        cnt_all = fs.get("counts_including_finalizer", {})
        if sum(cnt.values()) != int(fs.get("n_worker_jobs", 31)):
            errors.append(f"Worker counts sum {sum(cnt.values())} != n_worker_jobs {fs.get('n_worker_jobs')}")
        if sum(cnt_all.values()) != int(fs.get("n_total_dag_jobs", 32)):
            errors.append(f"Total DAG counts sum {sum(cnt_all.values())} != n_total_dag_jobs {fs.get('n_total_dag_jobs')}")
        prot = fs.get("protected_trees_untouched", {})
        if not prot.get("vlm_proxy_isolated", False):
            errors.append("protected_trees_untouched.vlm_proxy_isolated is not True")
        checks["final_status"] = {
            "n_worker_jobs": fs.get("n_worker_jobs"),
            "n_total_dag_jobs": fs.get("n_total_dag_jobs"),
            "counts": cnt,
            "counts_including_finalizer": cnt_all,
            "human_labels_present": fs.get("human_labels_present"),
        }

    # 3. Independent J12 paired cluster CI & seed variance recomputation
    j12_sum_p = _p("j12_v06_aggregate_summary.json", "j12_v06/j12_v06_aggregate_summary.json")
    j12_sum = read_json(j12_sum_p) if j12_sum_p.is_file() else {}
    j12_pq_paths: Dict[str, Path] = {}
    for mk in ("clip4cir", "conesep", "sprc"):
        gz_p = export_dir / f"j12_{mk}_per_query_eval.jsonl.gz"
        raw_p = (run_root / f"j12_v06/j12_{mk}_per_query.jsonl") if (run_root and not export_only) else gz_p
        j12_pq_paths[mk] = gz_p if export_only else (raw_p if raw_p.is_file() else gz_p)

    j12_recomp = recompute_j12_contrasts_from_per_query(j12_pq_paths, n_boot=DEFAULT_BOOT_N, boot_seed=DEFAULT_BOOT_SEED)
    j12_diffs: List[str] = []
    for mk in ("clip4cir", "conesep", "sprc"):
        if mk not in j12_recomp["paired_contrasts"] or mk not in j12_sum.get("paired_contrasts", {}):
            j12_diffs.append(f"missing_model:{mk}")
            continue
        r_new = j12_recomp["paired_contrasts"][mk]["fws_r1_stats"]
        r_old = j12_sum["paired_contrasts"][mk].get("fws_r1_stats", {})
        for sec, fld in [("seed_avg_query_cluster", "delta"), ("seed_avg_query_cluster", "ci_low"), ("seed_avg_query_cluster", "ci_high"), ("training_seed", "mean"), ("training_seed", "seed_t95_ci_low"), ("training_seed", "seed_t95_ci_high")]:
            v_new = float(r_new[sec][fld])
            v_old = float((r_old.get(sec) or {}).get(fld, float("nan")))
            if not (abs(v_new - v_old) <= tol):
                j12_diffs.append(f"{mk}.{sec}.{fld}: recomp={v_new} vs stored={v_old}")
    if bool(j12_recomp["f14_strict_gate_summary"]["passes"]) != bool((j12_sum.get("f14_strict_gate_summary") or {}).get("passes")):
        j12_diffs.append("f14_strict_gate_summary.passes mismatch")
    if j12_diffs:
        errors.append(f"J12 recomputation mismatch: {j12_diffs}")
    checks["j12_recomputation"] = {
        "strict_f14_passes": j12_recomp["f14_strict_gate_summary"]["passes"],
        "passing_models": j12_recomp["f14_strict_gate_summary"]["passing_models"],
        "mismatches": j12_diffs,
    }

    # 4. Independent J13 paired cluster CI & seed variance recomputation
    j13_sum_p = _p("j13_e16_aggregate_summary.json", "j13_e16/j13_e16_aggregate_summary.json")
    j13_sum = read_json(j13_sum_p) if j13_sum_p.is_file() else {}
    doms = j13_sum.get("domains", {})
    dom_a = str(doms.get("domain_a", "Women's Fashion"))
    dom_b = str(doms.get("domain_b", "Men's Fashion"))
    j13_pq_paths: Dict[str, Path] = {}
    for mk in ("clip4cir", "conesep", "sprc"):
        gz_p = export_dir / f"j13_{mk}_per_query.jsonl.gz"
        raw_p = (run_root / f"j13_e16/j13_{mk}_per_query.jsonl") if (run_root and not export_only) else gz_p
        j13_pq_paths[mk] = gz_p if export_only else (raw_p if raw_p.is_file() else gz_p)

    j13_recomp = recompute_j13_contrasts_from_per_query(j13_pq_paths, dom_a, dom_b, n_boot=DEFAULT_BOOT_N, boot_seed=DEFAULT_BOOT_SEED)
    j13_diffs: List[str] = []
    for mk in ("clip4cir", "conesep", "sprc"):
        if mk not in j13_recomp["contrasts"] or mk not in j13_sum.get("contrasts", {}):
            j13_diffs.append(f"missing_model:{mk}")
            continue
        for ckey in ("mixed_minus_singleA_on_A_stats", "mixed_minus_singleB_on_B_stats"):
            r_new = j13_recomp["contrasts"][mk][ckey]
            r_old = j13_sum["contrasts"][mk].get(ckey, {})
            for sec, fld in [("seed_avg_query_cluster", "delta"), ("seed_avg_query_cluster", "ci_low"), ("training_seed", "seed_t95_ci_low")]:
                v_new = float(r_new[sec][fld])
                v_old = float((r_old.get(sec) or {}).get(fld, float("nan")))
                if not (abs(v_new - v_old) <= tol):
                    j13_diffs.append(f"{mk}.{ckey}.{sec}.{fld}: recomp={v_new} vs stored={v_old}")
    if j13_diffs:
        errors.append(f"J13 recomputation mismatch: {j13_diffs}")
    checks["j13_recomputation"] = {
        "neg_transfer_passes": j13_recomp["strict_negative_transfer_gate"]["passes"],
        "mismatches": j13_diffs,
    }

    # 5. F01-F29 consistency & gate check
    f_p = _p("failure_status_F01_F29_v4.json", "report/failure_status_F01_F29_v4.json")
    f_doc = read_json(f_p) if f_p.is_file() else {}
    f_list = f_doc.get("failures", [])
    if len(f_list) != 29:
        errors.append(f"Expected 29 failure entries, got {len(f_list)}")
    by_fid = {r["F_id"]: r for r in f_list}
    if by_fid.get("F14", {}).get("evidence_status") != ("confirmed_in_scope" if j12_recomp["f14_strict_gate_summary"]["passes"] else "qualified"):
        errors.append(f"F14 status mismatch: {by_fid.get('F14', {}).get('evidence_status')}")
    if by_fid.get("F18", {}).get("evidence_status") != ("confirmed_on_locked_2domain_pair" if j13_recomp["strict_negative_transfer_gate"]["passes"] else "qualified_domain_pair_tested"):
        errors.append(f"F18 status mismatch: {by_fid.get('F18', {}).get('evidence_status')}")
    if not fs.get("human_labels_present", False):
        for hfid in HUMAN_GATED_FIDS:
            row = by_fid.get(hfid, {})
            if row.get("label_status") != "awaiting_human_labels":
                errors.append(f"Human-gated {hfid} label_status={row.get('label_status')} without human labels")
            if row.get("execution_status") == "completed":
                errors.append(f"Human-gated {hfid} claims execution_status=completed without human labels")
    if "Unmeasured trên GME-2B" in str(by_fid.get("F08", {}).get("denominator", "")):
        errors.append("F08 denominator still contains stale v3 Unmeasured string")
    if "n=322/3,500" in str(by_fid.get("F14", {}).get("denominator", "")):
        errors.append("F14 denominator still contains stale v3 n=322/3,500 string")
    checks["f01_f29"] = {"n_failures": len(f_list), "F14": by_fid.get("F14", {}).get("evidence_status"), "F18": by_fid.get("F18", {}).get("evidence_status")}

    # 6. J01 native-vs-adapter & J07 BH-FDR schema checks
    j01_csv = _p("table_a_native_adapter.csv", "j01_parity/table_a_native_adapter.csv")
    if not j01_csv.is_file():
        errors.append(f"Missing {j01_csv}")
    else:
        with j01_csv.open("r", encoding="utf-8") as f:
            rows_j01 = list(csv.DictReader(f))
        req_cols = {"model", "dataset", "native_reference_method", "max_abs_diff", "non_tie_swaps", "adapter_internal_non_tie_swaps"}
        if len(rows_j01) != 12 or not req_cols.issubset(set(rows_j01[0].keys())):
            errors.append(f"J01 table_a_native_adapter.csv invalid schema or row count ({len(rows_j01)})")
        checks["j01_native_parity"] = {"n_rows": len(rows_j01), "max_non_tie_swaps": max(int(r["non_tie_swaps"]) for r in rows_j01)}

    j07_p = _p("j07_probes_summary.json", "j07_probes/j07_probes_summary.json")
    if not j07_p.is_file():
        errors.append(f"Missing {j07_p}")
    else:
        j07 = read_json(j07_p)
        fdr = j07.get("contrasts_bh_fdr", {})
        if not {"l5_minus_l11", "l5_minus_post_fusion_out", "clip4cir_pre_txt_minus_post_fusion_comb"}.issubset(fdr.keys()):
            errors.append("J07 contrasts_bh_fdr missing required families")
        elif not fdr["l5_minus_post_fusion_out"].get("pooling_and_pca_confound_warning", False):
            errors.append("J07 l5_minus_post_fusion_out missing pooling_and_pca_confound_warning=True")
        if "LayerNorm" not in str(j07.get("causal_limitation_note", "")):
            errors.append("J07 missing causal_limitation_note")
        checks["j07_probes"] = {
            "l5_minus_l11_bh_rejected": fdr.get("l5_minus_l11", {}).get("n_bh_rejected_05"),
            "l5_minus_post_bh_rejected": fdr.get("l5_minus_post_fusion_out", {}).get("n_bh_rejected_05"),
        }

    report = {
        "protocol_version": "v4.1-remediated",
        "verified_utc": utc_now_iso(),
        "mode": "export_only" if export_only else "full",
        "total_errors": len(errors),
        "total_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone CIR v4.1 Independent Verifier & Reducer (Zero GPU)")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    ap.add_argument("--export-only", action="store_true", help="Recompute & verify solely from docs_dir/evidence_export without accessing probe_runs/.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rep = verify_v4_deliverables(docs_dir=Path(args.docs_dir), run_root=Path(args.run_root), export_only=bool(args.export_only))
    if args.out_json is not None:
        atomic_write_json(args.out_json, rep)
    print(f"VERIFY_V4 ({rep['mode']}): TOTAL ERRORS={rep['total_errors']}, WARNINGS={rep['total_warnings']}", flush=True)
    if rep["errors"]:
        for e in rep["errors"]:
            print(f"  ERROR: {e}", flush=True)
    else:
        print(f"  Checks OK: J12 F14={rep['checks']['j12_recomputation']['strict_f14_passes']} ({rep['checks']['j12_recomputation']['passing_models']}), J13 neg={rep['checks']['j13_recomputation']['neg_transfer_passes']}, J01 rows={rep['checks']['j01_native_parity']['n_rows']}, J07 L5-L11 BH_rej={rep['checks']['j07_probes']['l5_minus_l11_bh_rejected']}/12", flush=True)
    return 0 if rep["total_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
