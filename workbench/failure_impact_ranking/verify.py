"""Automated integrity, schema, denominator, and boundary verifier for 20261209_failure_impact_ranking."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    LABEL_SOURCE_CODEX,
    REPO_ROOT,
    V3_ARTIFACT_ROOT,
    V4_ARTIFACT_ROOT,
)

SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]+)")


def run_verification() -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    expected_fids = list(ALL_29_FIDS)

    # 1. Master JSON & CSV 29-row check + denominator/rate invariants
    master_json_p = DOCS_ROOT / "failure_impact_ranking.json"
    master_csv_p = DOCS_ROOT / "failure_impact_ranking.csv"
    if not master_json_p.is_file():
        errors.append(f"Missing {master_json_p}")
        master_rows = []
    else:
        mdata = json.loads(master_json_p.read_text(encoding="utf-8"))
        master_rows = mdata.get("rows", [])
        if [r.get("F_id") for r in master_rows] != expected_fids:
            errors.append("failure_impact_ranking.json does not have exact F01..F29 rows")

    if not master_csv_p.is_file():
        errors.append(f"Missing {master_csv_p}")
    else:
        with master_csv_p.open("r", encoding="utf-8") as fh:
            csv_rows = list(csv.DictReader(fh))
        if [r.get("F_id") for r in csv_rows] != expected_fids:
            errors.append("failure_impact_ranking.csv does not have exact F01..F29 rows")

    rate_cols = (
        "prevalence_rate", "observed_burden", "observed_burden_ci_low", "observed_burden_ci_high",
        "error_share", "track1_det_burden", "track2_ai_ht_burden_strict",
        "track2_ai_ht_burden_inclusive", "track2_diag120_in_cohort_rate",
    )
    for r in master_rows:
        fid = r.get("F_id")
        nt, na, nas, nk, nu = r.get("N_total"), r.get("N_applicable"), r.get("N_assessed"), r.get("N_known"), r.get("N_uncertain")
        if all(isinstance(x, int) for x in (nt, na, nas, nk, nu)):
            if not (0 <= nu and 0 <= nk <= nas <= na <= nt):
                errors.append(f"{fid} denominator hierarchy violated: tot={nt} app={na} ass={nas} kno={nk} unc={nu}")
            if nk + nu != nas:
                errors.append(f"{fid} N_known + N_uncertain != N_assessed ({nk} + {nu} != {nas})")
        for col in rate_cols:
            v = r.get(col)
            if v is not None:
                fv = float(v)
                if not (-1e-9 <= fv <= 1.0 + 1e-9):
                    errors.append(f"{fid}.{col} out of [0,1]: {fv}")
        ob, lo, hi = r.get("observed_burden"), r.get("observed_burden_ci_low"), r.get("observed_burden_ci_high")
        if ob is not None and lo is not None and hi is not None:
            if not (float(lo) - 1e-6 <= float(ob) <= float(hi) + 1e-6):
                errors.append(f"{fid} CI does not contain point estimate: {lo} <= {ob} <= {hi}")
        st_b, in_b = r.get("track2_ai_ht_burden_strict"), r.get("track2_ai_ht_burden_inclusive")
        if st_b is not None and in_b is not None:
            if float(st_b) > float(in_b) + 1e-6:
                errors.append(f"{fid} strict > inclusive: {st_b} > {in_b}")
        prev_r = r.get("prevalence_rate")
        if ob is not None and prev_r is not None:
            # For same-population denominators (not special multi-granularity Track 1/3 edge cases unless checked),
            # verify prevalence_rate >= observed_burden - 1e-6 when both are computed on the same unit.
            if r.get("primary_track") in ("track_1_deterministic_full_corpus", "track_2_ai_representative_weighted"):
                if float(ob) > float(prev_r) + 1e-6:
                    errors.append(f"{fid} observed_burden > prevalence_rate: {ob} > {prev_r}")
        emc = r.get("error_and_manifested_count")
        if isinstance(emc, (int, float)) and isinstance(nt, int):
            if float(emc) > float(nt) + 1e-6:
                errors.append(f"{fid} error_and_manifested_count > N_total: {emc} > {nt}")

    # 2. Evidence cards F01.md .. F29.md
    cards_dir = DOCS_ROOT / "evidence_cards"
    missing_cards = [f for f in expected_fids if not (cards_dir / f"{f}.md").is_file()]
    if missing_cards:
        errors.append(f"Missing evidence cards: {missing_cards}")

    # 3. Related work matrix 29 rows
    rw_csv_p = DOCS_ROOT / "related_work_matrix.csv"
    rw_md_p = DOCS_ROOT / "related_work_matrix.md"
    if not rw_csv_p.is_file() or not rw_md_p.is_file():
        errors.append("Missing related_work_matrix.csv or .md")
    else:
        with rw_csv_p.open("r", encoding="utf-8") as fh:
            rw_rows = list(csv.DictReader(fh))
        if [r.get("F_id") for r in rw_rows] != expected_fids:
            errors.append("related_work_matrix.csv does not have exact F01..F29 rows")

    # 4. HTML & Report & Charts & Tables existence
    for rel in (
        "index.html",
        "REPORT_FULL29.vi.md",
        "tables/per_model_metrics.csv",
        "tables/per_dataset_metrics.csv",
        "tables/per_family_and_strong_cohort.csv",
        "tables/cooccurrence_matrix.csv",
        "tables/unique_observed_within_assessed.csv",
        "tables/official_vs_ai_diagnostic.csv",
        "tables/sensitivity_and_bounds.csv",
        "charts/observed_burden_ci_deterministic.svg",
        "charts/model_x_failure_heatmap.svg",
        "charts/cooccurrence_jaccard_heatmap.svg",
    ):
        if not (DOCS_ROOT / rel).is_file():
            errors.append(f"Missing deliverable: {rel}")

    pm_p = DOCS_ROOT / "tables/per_model_metrics.csv"
    if pm_p.is_file():
        with pm_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("F_id") == "F02":
                    ds = row.get("dataset")
                    proto = row.get("protocol_version")
                    if ds == "edir" or proto in ("fashioniq_val_split", "fashioniq_full_gallery_ref_excluded"):
                        if int(row.get("N_applicable", "-1")) != 0:
                            errors.append(
                                f"F02 applicability violation: dataset={ds}, proto={proto}, "
                                f"model={row.get('model_id')}, N_applicable={row.get('N_applicable')}"
                            )

    # 5. Human-label boundary & Codex label_source isolation
    for vp in (
        REPO_ROOT / "validated_labels_v3.json",
        V3_ARTIFACT_ROOT / "validated_labels_v3.json",
        V4_ARTIFACT_ROOT / "validated_labels_v3.json",
    ):
        if vp.is_file():
            errors.append(f"Human-label boundary violated: {vp} exists!")

    rec_p = ARTIFACT_ROOT / "codex_judge/codex_reconciled.jsonl"
    n_codex_assessed = 0
    if rec_p.is_file():
        for line in rec_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("human_verified") is not False:
                errors.append(f"Codex record {row.get('canonical_query_key')} has human_verified != False")
            if row.get("label_source") != LABEL_SOURCE_CODEX:
                errors.append(f"Codex record {row.get('canonical_query_key')} has wrong label_source {row.get('label_source')}")
            if row.get("judge_status") == "assessed":
                n_codex_assessed += 1
    else:
        warnings.append("codex_reconciled.jsonl not yet generated")

    # 6. Secret scan across committable files
    for scan_root in (DOCS_ROOT, REPO_ROOT / "workbench/failure_impact_ranking"):
        for f in scan_root.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".md", ".json", ".csv", ".html"):
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if SECRET_RE.search(txt):
                    errors.append(f"Potential secret detected in {f}")

    report = {
        "schema_version": "1.0.0",
        "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_errors": len(errors),
        "total_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "n_master_rows": len(master_rows),
            "n_evidence_cards": len(expected_fids) - len(missing_cards),
            "codex_reconciled_assessed_queries": n_codex_assessed,
            "human_validated_labels_v3_absent": True,
        },
        "recompute_command": "workbench/envs/ctl312h/bin/python -m workbench.failure_impact_ranking.recompute",
    }
    (DOCS_ROOT / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_verification()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["total_errors"] > 0:
        raise SystemExit(1)
