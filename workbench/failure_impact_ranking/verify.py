"""Automated integrity, schema, denominator, and boundary verifier for 20261209_failure_impact_ranking."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def run_verification(
    artifact_root: Optional[Path] = None,
    docs_root: Optional[Path] = None,
    require_codex_complete: bool = True,
) -> Dict[str, Any]:
    art_root = artifact_root or ARTIFACT_ROOT
    doc_root = docs_root or DOCS_ROOT
    errors: List[str] = []
    warnings: List[str] = []

    expected_fids = list(ALL_29_FIDS)

    # 1. Master JSON & CSV 29-row check + denominator/rate invariants
    master_json_p = doc_root / "failure_impact_ranking.json"
    master_csv_p = doc_root / "failure_impact_ranking.csv"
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
        nt, na, nas, nk, nsp, nu = (
            r.get("N_total"), r.get("N_applicable"), r.get("N_assessed"),
            r.get("N_known"), r.get("N_not_flagged_sparse"), r.get("N_uncertain"),
        )
        if all(isinstance(x, int) for x in (nt, na, nas, nk, nsp, nu)):
            if not (0 <= nk and 0 <= nsp and 0 <= nu and nas <= na <= nt):
                errors.append(f"{fid} denominator hierarchy violated: tot={nt} app={na} ass={nas} kno={nk} sp={nsp} unc={nu}")
            if nk + nsp + nu != nas:
                errors.append(f"{fid} N_known + N_not_flagged_sparse + N_uncertain != N_assessed ({nk}+{nsp}+{nu}!={nas})")
            if (r.get("primary_track") in ("track_1_deterministic_full_corpus", "track_3_specialized_or_nonbinary") or fid == "F19") and nsp != 0:
                errors.append(f"{fid} expected N_not_flagged_sparse==0, got {nsp}")
        else:
            errors.append(f"{fid} missing integer denominator fields")

        if fid == "F19" and r.get("rank_band") != "NA_annotation_unit":
            errors.append(f"F19 must stay separated from model-level rank list (rank_band={r.get('rank_band')})")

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
            if float(ob) == 0.0 and isinstance(nas, int) and nas > 0 and float(hi) <= 0.0:
                errors.append(f"{fid} zero-event degenerate CI [0,0] on N_assessed={nas}")
        st_b, in_b = r.get("track2_ai_ht_burden_strict"), r.get("track2_ai_ht_burden_inclusive")
        if st_b is not None and in_b is not None:
            if float(st_b) > float(in_b) + 1e-6:
                errors.append(f"{fid} strict > inclusive: {st_b} > {in_b}")
        prev_r = r.get("prevalence_rate")
        if ob is not None and prev_r is not None:
            if r.get("primary_track") in ("track_1_deterministic_full_corpus", "track_2_ai_representative_weighted"):
                if float(ob) > float(prev_r) + 1e-6:
                    errors.append(f"{fid} observed_burden > prevalence_rate: {ob} > {prev_r}")
        err_sh = r.get("error_share")
        if ob is not None and err_sh is not None:
            if r.get("primary_track") in ("track_1_deterministic_full_corpus", "track_2_ai_representative_weighted"):
                if float(ob) > float(err_sh) + 1e-6:
                    errors.append(f"{fid} observed_burden > error_share (numerator not subset of denominator): {ob} > {err_sh}")
        emc = r.get("error_and_manifested_count")
        if isinstance(emc, (int, float)) and isinstance(nt, int):
            if float(emc) > float(nt) + 1e-6:
                errors.append(f"{fid} error_and_manifested_count > N_total: {emc} > {nt}")

    # 2. Evidence cards F01.md .. F29.md
    cards_dir = doc_root / "evidence_cards"
    missing_cards = [f for f in expected_fids if not (cards_dir / f"{f}.md").is_file()]
    if missing_cards:
        errors.append(f"Missing evidence cards: {missing_cards}")

    # 3. Related work matrix 29 rows
    rw_csv_p = doc_root / "related_work_matrix.csv"
    rw_md_p = doc_root / "related_work_matrix.md"
    if not rw_csv_p.is_file() or not rw_md_p.is_file():
        errors.append("Missing related_work_matrix.csv or .md")
    else:
        with rw_csv_p.open("r", encoding="utf-8") as fh:
            rw_rows = list(csv.DictReader(fh))
        if [r.get("F_id") for r in rw_rows] != expected_fids:
            errors.append("related_work_matrix.csv does not have exact F01..F29 rows")

    # 4. HTML & Report & Charts & Tables existence + grouped Track 1 SVG + AI subgroups check
    required_files = [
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
    ]
    if require_codex_complete:
        required_files.extend(["charts/observed_burden_ci_ai_weighted.svg", "codex_provenance.json"])
    for rel in required_files:
        if not (doc_root / rel).is_file():
            errors.append(f"Missing deliverable: {rel}")

    t1_svg_p = doc_root / "charts/observed_burden_ci_deterministic.svg"
    if t1_svg_p.is_file():
        t1_svg = t1_svg_p.read_text(encoding="utf-8")
        for hdr_tok in ("Scope A", "Scope B", "Scope C", "Scope D"):
            if hdr_tok not in t1_svg:
                errors.append(f"Track 1 SVG chart missing grouped scope header {hdr_tok}")

    pm_p = doc_root / "tables/per_model_metrics.csv"
    if pm_p.is_file():
        seen_srcs = set()
        with pm_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                seen_srcs.add(row.get("label_source"))
                if row.get("F_id") == "F02" and row.get("label_source") == "deterministic_benchmark_output":
                    ds = row.get("dataset")
                    proto = row.get("protocol_version")
                    if ds == "edir" or proto in ("fashioniq_val_split", "fashioniq_full_gallery_ref_excluded"):
                        if int(row.get("N_applicable", "-1")) != 0:
                            errors.append(
                                f"F02 applicability violation: dataset={ds}, proto={proto}, "
                                f"model={row.get('model_id')}, N_applicable={row.get('N_applicable')}"
                            )
        if require_codex_complete and LABEL_SOURCE_CODEX not in seen_srcs:
            errors.append("tables/per_model_metrics.csv missing AI model×dataset subgroup cells")

    # 5. Human-label boundary & Codex manifest/reconciled completeness isolation
    for vp in (
        REPO_ROOT / "validated_labels_v3.json",
        V3_ARTIFACT_ROOT / "validated_labels_v3.json",
        V4_ARTIFACT_ROOT / "validated_labels_v3.json",
    ):
        if vp.is_file():
            errors.append(f"Human-label boundary violated: {vp} exists!")

    pools_p = art_root / "blind_query_pools.jsonl"
    manifest_p = art_root / "sampling_manifest.json"
    pool_by_key: Dict[str, Dict[str, Any]] = {}
    if pools_p.is_file():
        for line in pools_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                pool_by_key[pr["canonical_query_key"]] = pr
                cov_map = pr.get("model_top1_covered") or {}
                if not all(cov_map.values()):
                    errors.append(f"Pool {pr.get('canonical_query_key')} truncated model top-1 predictions: {cov_map}")
    elif require_codex_complete:
        errors.append(f"Missing sampling pools: {pools_p}")

    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if pool_by_key and len(pool_by_key) != int(manifest.get("total_unique_queries", -1)):
            errors.append(f"sampling_manifest count {manifest.get('total_unique_queries')} != pools count {len(pool_by_key)}")
    elif require_codex_complete:
        errors.append(f"Missing sampling manifest: {manifest_p}")

    rec_p = art_root / "codex_judge/codex_reconciled.jsonl"
    n_codex_assessed = 0
    rec_keys = set()
    if rec_p.is_file():
        lines = [l for l in rec_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if require_codex_complete and not lines:
            errors.append("codex_reconciled.jsonl is empty")
        for line in lines:
            row = json.loads(line)
            ck = row.get("canonical_query_key")
            rec_keys.add(ck)
            if row.get("human_verified") is not False:
                errors.append(f"Codex record {ck} has human_verified != False")
            if row.get("label_source") != LABEL_SOURCE_CODEX:
                errors.append(f"Codex record {ck} has wrong label_source {row.get('label_source')}")
            if row.get("judge_status") == "assessed":
                n_codex_assessed += 1
            elif require_codex_complete:
                errors.append(f"Codex record {ck} judge_status != assessed ({row.get('judge_status')})")
            if ck in pool_by_key:
                exp_cands = {c["image_id"] for c in pool_by_key[ck].get("candidates", [])}
                got_cands = set((row.get("candidates") or {}).keys())
                if exp_cands != got_cands:
                    errors.append(f"Codex record {ck} candidate mismatch vs pool: missing={sorted(exp_cands - got_cands)} extra={sorted(got_cands - exp_cands)}")
        if require_codex_complete and pool_by_key:
            if rec_keys != set(pool_by_key.keys()):
                errors.append(
                    f"codex_reconciled.jsonl query mismatch vs blind_query_pools: "
                    f"missing={len(set(pool_by_key.keys()) - rec_keys)} extra={len(rec_keys - set(pool_by_key.keys()))}"
                )
            if n_codex_assessed != len(pool_by_key):
                errors.append(f"n_codex_assessed={n_codex_assessed} != len(pools)={len(pool_by_key)}")
    else:
        if require_codex_complete:
            errors.append(f"Missing codex_reconciled.jsonl when require_codex_complete=True: {rec_p}")
        else:
            warnings.append("codex_reconciled.jsonl not yet generated")

    prov_p = doc_root / "codex_provenance.json"
    if require_codex_complete and prov_p.is_file():
        prov = json.loads(prov_p.read_text(encoding="utf-8"))
        if prov.get("human_verified") is not False or prov.get("label_source") != LABEL_SOURCE_CODEX:
            errors.append("codex_provenance.json boundary invalid")
        if int(prov.get("summary", {}).get("n_queries_assessed", -1)) != n_codex_assessed:
            errors.append("codex_provenance.json n_queries_assessed mismatch vs codex_reconciled.jsonl")

    # 6. Secret scan across committable files (skip docs/code only when custom tmp_path docs_root passed)
    scan_roots = [doc_root]
    if docs_root is None:
        scan_roots.append(REPO_ROOT / "workbench/failure_impact_ranking")
    for scan_root in scan_roots:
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
    (doc_root / "verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_verification()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["total_errors"] > 0:
        raise SystemExit(1)
