"""Automated integrity, schema, denominator, and boundary verifier for 20261209_failure_impact_ranking."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    LABEL_SOURCE_CODEX,
    REPO_ROOT,
    V3_ARTIFACT_ROOT,
    V4_ARTIFACT_ROOT,
)
from workbench.failure_impact_ranking.codex_judge import (
    build_expected_pass_specs,
    find_ab_disagreed_batches,
    replay_and_compare_reconciled,
    verify_call_record_against_pool_detailed,
)
from workbench.failure_impact_ranking.dense_judge import (
    DENSE_19_FIDS,
    DENSE_DEFAULT_MAX_BATCH_SIZE,
    DENSE_DEFAULT_SEED,
    DENSE_OUTPUT_SCHEMA,
    build_dense_expected_pass_specs,
    find_dense_ab_disagreed_batches,
    replay_and_compare_dense,
    verify_dense_call_record_against_pool,
)

SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]+)")


def run_verification(
    artifact_root: Optional[Path] = None,
    docs_root: Optional[Path] = None,
    require_codex_complete: bool = True,
    annotation_source: str = "auto",
) -> Dict[str, Any]:
    art_root = artifact_root or ARTIFACT_ROOT
    doc_root = docs_root or DOCS_ROOT
    errors: List[str] = []
    warnings: List[str] = []

    dense_dir = art_root / "codex_judge_dense_v2"
    comb_rec_p = dense_dir / "combined_reconciled.jsonl"
    comb_prov_p = dense_dir / "combined_provenance.json"
    use_dense = (annotation_source == "dense_v2") or (
        annotation_source == "auto" and comb_rec_p.is_file() and comb_prov_p.is_file()
    )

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
        elif master_rows and len(csv_rows) == len(master_rows):
            # Cross-check CSV vs JSON value parity (catch post-export tampering in either file!)
            parity_cols = (
                "N_total", "N_applicable", "N_assessed", "N_known", "N_not_flagged_sparse", "N_uncertain",
                "prevalence_rate", "observed_burden", "error_share",
                "track2_ai_ht_burden_strict", "track2_ai_ht_burden_explicit_inclusive", "track2_ai_ht_burden_inclusive",
            )
            for jr, cr in zip(master_rows, csv_rows):
                fid_c = jr.get("F_id")
                for col in parity_cols:
                    if col not in cr or col not in jr:
                        continue
                    jv = jr.get(col)
                    cv = cr.get(col)
                    if jv is None:
                        if cv not in ("", None):
                            errors.append(f"CSV/JSON parity mismatch {fid_c}.{col}: json=None vs csv={cv!r}")
                    else:
                        if cv in ("", None):
                            errors.append(f"CSV/JSON parity mismatch {fid_c}.{col}: json={jv!r} vs csv=empty")
                        else:
                            try:
                                if abs(float(jv) - float(cv)) > 1e-6:
                                    errors.append(f"CSV/JSON parity mismatch {fid_c}.{col}: json={jv} vs csv={cv}")
                            except ValueError:
                                if str(jv) != str(cv):
                                    errors.append(f"CSV/JSON parity mismatch {fid_c}.{col}: json={jv!r} vs csv={cv!r}")

    # Verify Track 3 evidence source file SHA256 hashes & F16 schema extraction sanity
    if master_json_p.is_file():
        mdata_full = json.loads(master_json_p.read_text(encoding="utf-8"))
        t3_prov = mdata_full.get("track3_evidence_provenance") or {}
        for fid_p, prov_info in t3_prov.items():
            if not isinstance(prov_info, dict):
                continue
            shas = prov_info.get("source_sha256s") or {}
            files_list = prov_info.get("source_files") or []
            jpaths = prov_info.get("json_paths") or []
            if fid_p == "F16" and any("csls_k10" in str(jp) for jp in jpaths):
                errors.append("F16 provenance still references nonexistent csls_k10 key")
            for fp_s in files_list:
                fp = Path(str(fp_s))
                if not fp.is_file():
                    continue
                exp_sha = shas.get(fp.name)
                if exp_sha and len(str(exp_sha)) == 64:
                    got_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                    if got_sha != exp_sha:
                        errors.append(f"Track 3 evidence file modified after export ({fid_p}): {fp} sha256 mismatch")

        # Lightweight parity check: tables/track2_19_model_failures.csv vs failure_impact_ranking.json
        t2_json_rows = mdata_full.get("track2_19_model_failures") or []
        t2_csv_p = doc_root / "tables/track2_19_model_failures.csv"
        if t2_json_rows and t2_csv_p.is_file():
            with t2_csv_p.open("r", encoding="utf-8") as fh:
                t2_csv_rows = list(csv.DictReader(fh))
            if [r.get("F_id") for r in t2_csv_rows] != [r.get("F_id") for r in t2_json_rows]:
                errors.append("track2_19_model_failures.csv row order/F_id mismatch vs JSON")
            else:
                for jr, cr in zip(t2_json_rows, t2_csv_rows):
                    for col in ("ht_burden_strict", "ht_burden_exp_incl", "ht_burden_miss_upper", "ht_prevalence_on_applicable_known"):
                        jv, cv = jr.get(col), cr.get(col)
                        if jv is None:
                            if cv not in ("", None):
                                errors.append(f"track2_19 parity mismatch {jr['F_id']}.{col}: json=None vs csv={cv!r}")
                        elif cv in ("", None) or abs(float(jv) - float(cv)) > 1e-6:
                            errors.append(f"track2_19 parity mismatch {jr['F_id']}.{col}: json={jv} vs csv={cv!r}")

    rate_cols = (
        "prevalence_rate", "observed_burden", "observed_burden_ci_low", "observed_burden_ci_high",
        "error_share", "p_error_given_manifested", "track1_det_burden", "track2_ai_ht_burden_strict",
        "track2_ai_ht_burden_explicit_inclusive", "track2_ai_ht_burden_inclusive",
        "track2_diag120_in_cohort_rate", "track2_diag120_slot_burden",
    )
    for r in master_rows:
        fid = r.get("F_id")
        nt, na, nas, nk, nsp, nu = (
            r.get("N_total"), r.get("N_applicable"), r.get("N_assessed"),
            r.get("N_known"), r.get("N_not_flagged_sparse"), r.get("N_uncertain"),
        )
        nml = r.get("N_missing_label", 0)
        if not isinstance(nml, int):
            nml = 0
        if all(isinstance(x, int) for x in (nt, na, nas, nk, nsp, nu)):
            # Track 1/Track 3 pre-filter applicable cases before assessment (nas <= na <= nt);
            # Track 2 dense screens applicability post-assessment inside the sample (0 <= na <= nas <= nt).
            is_t2_model_screen = (
                r.get("primary_track") == "track_2_ai_representative_weighted" and fid != "F19"
            )
            hier_ok = (0 <= na <= nas <= nt) if is_t2_model_screen else (nas <= na <= nt)
            if not (0 <= nk and 0 <= nsp and 0 <= nu and 0 <= nml and hier_ok):
                errors.append(f"{fid} denominator hierarchy violated: tot={nt} app={na} ass={nas} kno={nk} sp={nsp} unc={nu} miss={nml}")
            if nk + nsp + nu + nml != nas:
                errors.append(f"{fid} N_known + N_not_flagged_sparse + N_uncertain + N_missing_label != N_assessed ({nk}+{nsp}+{nu}+{nml}!={nas})")
            if (r.get("primary_track") in ("track_1_deterministic_full_corpus", "track_3_specialized_or_nonbinary") or fid == "F19") and nsp != 0:
                errors.append(f"{fid} expected N_not_flagged_sparse==0, got {nsp}")
            if use_dense and require_codex_complete and fid in DENSE_19_FIDS and r.get("primary_track") == "track_2_ai_representative_weighted":
                if nsp != 0 or nml != 0:
                    errors.append(f"{fid} dense_v2 expects N_not_flagged_sparse==0 and N_missing_label==0, got sp={nsp}, miss={nml}")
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
        st_b = r.get("track2_ai_ht_burden_strict")
        exp_b = r.get("track2_ai_ht_burden_explicit_inclusive")
        in_b = r.get("track2_ai_ht_burden_inclusive")
        if st_b is not None and exp_b is not None and float(st_b) > float(exp_b) + 1e-6:
            errors.append(f"{fid} strict > explicit_inclusive: {st_b} > {exp_b}")
        if exp_b is not None and in_b is not None and float(exp_b) > float(in_b) + 1e-6:
            errors.append(f"{fid} explicit_inclusive > inclusive (missingness upper): {exp_b} > {in_b}")
        if st_b is not None and in_b is not None and float(st_b) > float(in_b) + 1e-6:
            errors.append(f"{fid} strict > inclusive: {st_b} > {in_b}")
        if (
            fid != "F19"
            and r.get("primary_track") == "track_2_ai_representative_weighted"
            and isinstance(nsp, int) and nsp > 0
            and st_b is not None and in_b is not None
            and float(st_b) < 1.0 - 1e-6
            and float(in_b) <= float(st_b) + 1e-9
        ):
            errors.append(
                f"{fid} has N_not_flagged_sparse={nsp} > 0 yet missingness-aware inclusive {in_b} <= strict {st_b}"
            )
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
        seen_ai_noref = False
        with pm_p.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            has_proto_col = "protocol_version" in (reader.fieldnames or [])
            for row in reader:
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
                if (
                    row.get("label_source") == LABEL_SOURCE_CODEX
                    and row.get("protocol_version") == "pinpoint_corpus_full_noref"
                ):
                    seen_ai_noref = True
                    mname = row.get("metric_name")
                    if mname and mname != "AI@Hit1_noref":
                        errors.append(
                            f"pinpoint_corpus_full_noref AI cell {row.get('model_id')}/{row.get('F_id')} "
                            f"used wrong protocol metric_name={mname}"
                        )
        if require_codex_complete and LABEL_SOURCE_CODEX not in seen_srcs:
            errors.append("tables/per_model_metrics.csv missing AI model×dataset subgroup cells")
        if require_codex_complete and has_proto_col and not seen_ai_noref:
            errors.append("tables/per_model_metrics.csv missing pinpoint_corpus_full_noref AI cells")

    dcov_p = doc_root / "tables/dense_coverage_and_counts.csv"
    if dcov_p.is_file() and require_codex_complete:
        with dcov_p.open("r", encoding="utf-8") as fh:
            for drow in csv.DictReader(fh):
                fid_d = drow.get("F_id")
                n_ass_d = int(drow["N_slots_assessed"])
                s_sum = (
                    int(drow["n_present"]) + int(drow["n_absent"]) + int(drow["n_uncertain_all_slots"])
                    + int(drow["n_not_applicable"]) + int(drow["n_not_flagged_sparse"]) + int(drow["n_missing_label"])
                )
                if s_sum != n_ass_d:
                    errors.append(f"dense_coverage_and_counts.csv {fid_d}: slot sum {s_sum} != N_slots_assessed {n_ass_d}")
                if use_dense:
                    if int(drow["n_not_flagged_sparse"]) != 0 or int(drow["n_missing_label"]) != 0:
                        errors.append(f"dense_coverage_and_counts.csv {fid_d}: expected 0 sparse/missing under dense_v2")
                    if abs(float(drow["explicit_label_coverage"]) - 1.0) > 1e-6:
                        errors.append(f"dense_coverage_and_counts.csv {fid_d}: explicit_label_coverage != 1.0")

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
    pool_line_count = 0
    if pools_p.is_file():
        for line_idx, line in enumerate(pools_p.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            pool_line_count += 1
            try:
                pr = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in blind_query_pools.jsonl line {line_idx}: {exc}")
                continue
            if not isinstance(pr, dict):
                errors.append(f"blind_query_pools.jsonl line {line_idx} is not an object")
                continue
            ck = pr.get("canonical_query_key")
            if not isinstance(ck, str) or not ck.strip():
                errors.append(f"blind_query_pools.jsonl line {line_idx} missing canonical_query_key")
                continue
            if ck in pool_by_key:
                errors.append(f"Duplicate canonical_query_key in blind_query_pools.jsonl: {ck}")
                continue
            pool_by_key[ck] = pr
            if require_codex_complete:
                if not isinstance(pr.get("instruction_text"), str) or not pr.get("instruction_text"):
                    errors.append(f"Pool {ck} missing non-empty instruction_text")
                if not isinstance(pr.get("ref_image_path"), str) or not pr.get("ref_image_path"):
                    errors.append(f"Pool {ck} missing non-empty ref_image_path")
                cands = pr.get("candidates")
                if not isinstance(cands, list) or not cands:
                    errors.append(f"Pool {ck} missing non-empty candidates list")
                else:
                    seen_cids: Set[str] = set()
                    for c_item in cands:
                        if not isinstance(c_item, dict) or not c_item.get("image_id") or not c_item.get("image_path"):
                            errors.append(f"Pool {ck} candidate missing image_id/image_path schema")
                            break
                        cid_str = str(c_item["image_id"])
                        if cid_str in seen_cids:
                            errors.append(f"Pool {ck} has duplicate candidate image_id={cid_str}")
                            break
                        seen_cids.add(cid_str)
            cov_map = pr.get("model_top1_covered")
            if not isinstance(cov_map, dict) or not cov_map or not all(cov_map.values()):
                errors.append(f"Pool {ck} truncated/missing model_top1_covered: {cov_map}")
            cov_noref = pr.get("model_top1_noref_covered")
            if require_codex_complete:
                if not isinstance(cov_noref, dict) or not all(cov_noref.values()):
                    errors.append(f"Pool {ck} truncated/invalid model_top1_noref_covered: {cov_noref}")
                elif pr.get("dataset") == "pinpoint" and not cov_noref:
                    errors.append(f"PinPoint pool {ck} missing non-empty model_top1_noref_covered")
        if require_codex_complete and pool_line_count == 0:
            errors.append("blind_query_pools.jsonl is empty when require_codex_complete=True")
    elif require_codex_complete:
        errors.append(f"Missing sampling pools: {pools_p}")

    manifest_total: Optional[int] = None
    if manifest_p.is_file():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in sampling_manifest.json: {exc}")
            manifest = {}
        raw_tot = manifest.get("total_unique_queries")
        if not isinstance(raw_tot, int) or raw_tot <= 0:
            errors.append(f"sampling_manifest.json invalid total_unique_queries={raw_tot}")
        else:
            manifest_total = raw_tot
            if (require_codex_complete or pools_p.is_file()) and len(pool_by_key) != manifest_total:
                errors.append(f"sampling_manifest count {manifest_total} != pools count {len(pool_by_key)}")
    elif require_codex_complete:
        errors.append(f"Missing sampling manifest: {manifest_p}")

    rec_p = comb_rec_p if use_dense else (art_root / "codex_judge/codex_reconciled.jsonl")
    n_codex_assessed = 0
    rec_keys: Set[str] = set()
    rec_by_key: Dict[str, Dict[str, Any]] = {}
    if rec_p.is_file():
        lines = [l for l in rec_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if require_codex_complete and not lines:
            errors.append(f"{rec_p.name} is empty")
        for line_idx, line in enumerate(lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in {rec_p.name} line {line_idx}: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{rec_p.name} line {line_idx} is not an object")
                continue
            ck = row.get("canonical_query_key")
            if not isinstance(ck, str) or not ck.strip():
                errors.append(f"{rec_p.name} line {line_idx} missing canonical_query_key")
                continue
            if ck in rec_keys:
                errors.append(f"Duplicate canonical_query_key in {rec_p.name}: {ck}")
                continue
            rec_keys.add(ck)
            rec_by_key[ck] = row
            if row.get("human_verified") is not False:
                errors.append(f"Codex record {ck} has human_verified != False")
            if row.get("label_source") != LABEL_SOURCE_CODEX:
                errors.append(f"Codex record {ck} has wrong label_source {row.get('label_source')}")
            if row.get("judge_status") == "assessed":
                n_codex_assessed += 1
            elif require_codex_complete:
                errors.append(f"Codex record {ck} judge_status != assessed ({row.get('judge_status')})")
            cand_dict = row.get("candidates")
            if not isinstance(cand_dict, dict) or (require_codex_complete and not cand_dict):
                errors.append(f"Codex record {ck} has empty/non-dict candidates")
                cand_dict = {}
            elif require_codex_complete:
                for cid_k, c_val in cand_dict.items():
                    if not isinstance(c_val, dict) or "relevance" not in c_val:
                        errors.append(f"Codex record {ck} candidate {cid_k} missing dict/relevance schema")
                        break
            if ck in pool_by_key:
                exp_cands = {str(c["image_id"]) for c in pool_by_key[ck].get("candidates", []) if isinstance(c, dict) and "image_id" in c}
                got_cands = {str(k) for k in cand_dict.keys()}
                if exp_cands != got_cands:
                    errors.append(
                        f"Codex record {ck} candidate mismatch vs pool: "
                        f"missing={sorted(exp_cands - got_cands)} extra={sorted(got_cands - exp_cands)}"
                    )
        if require_codex_complete:
            if rec_keys != set(pool_by_key.keys()):
                errors.append(
                    f"codex_reconciled.jsonl query mismatch vs blind_query_pools: "
                    f"missing={len(set(pool_by_key.keys()) - rec_keys)} extra={len(rec_keys - set(pool_by_key.keys()))}"
                )
            if n_codex_assessed != len(pool_by_key):
                errors.append(f"n_codex_assessed={n_codex_assessed} != len(pools)={len(pool_by_key)}")
            if manifest_total is not None and n_codex_assessed != manifest_total:
                errors.append(f"n_codex_assessed={n_codex_assessed} != manifest.total_unique_queries={manifest_total}")
    else:
        if require_codex_complete:
            errors.append(f"Missing codex_reconciled.jsonl when require_codex_complete=True: {rec_p}")
        else:
            warnings.append("codex_reconciled.jsonl not yet generated")

    # Input fingerprint, exact pass/order/output coverage, required Pass C, and raw replay check
    calls_p = art_root / "codex_judge/codex_calls.jsonl"
    if require_codex_complete:
        ai_svg_p = doc_root / "charts/observed_burden_ci_ai_weighted.svg"
        if ai_svg_p.is_file():
            ai_svg_txt = ai_svg_p.read_text(encoding="utf-8")
            if "F19 (queries=397)" in ai_svg_txt:
                errors.append("Track 2 SVG falsely displays F19 slot count (397) as queries")

        if use_dense:
            dense_calls_p = dense_dir / "dense_calls.jsonl"
            dense_rec_p = dense_dir / "dense_reconciled.jsonl"
            dense_schema_p = dense_dir / "dense_output_schema.json"
            if not dense_calls_p.is_file() or not dense_rec_p.is_file():
                errors.append(f"Missing dense calls or reconciled files under {dense_dir}")
            elif pool_by_key:
                rep_pool_map = {k: v for k, v in pool_by_key.items() if v.get("sample_design") == "representative_prob"}
                d_prov = json.loads(comb_prov_p.read_text(encoding="utf-8")) if comb_prov_p.is_file() else {}
                d_max_b = int(d_prov.get("max_batch_size", DENSE_DEFAULT_MAX_BATCH_SIZE))
                d_seed = int(d_prov.get("seed", DENSE_DEFAULT_SEED))
                d_schema_sha = (
                    hashlib.sha256(dense_schema_p.read_bytes()).hexdigest()
                    if dense_schema_p.is_file()
                    else hashlib.sha256(json.dumps(DENSE_OUTPUT_SCHEMA, indent=2).encode("utf-8")).hexdigest()
                )
                d_valid_by_qpb: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
                d_raw_by_qpb: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
                d_fail_reason: Dict[tuple, str] = {}
                src_hc_d: Dict[str, str] = {}
                stg_hc_d: Dict[str, str] = {}
                with tempfile.TemporaryDirectory(prefix="verify_dense_fp_") as fp_d_tmp:
                    fp_d_p = Path(fp_d_tmp)
                    for line in dense_calls_p.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        try:
                            crec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not crec.get("ok"):
                            continue
                        qkey = crec.get("canonical_query_key")
                        p_id = crec.get("pass_id")
                        b_idx = int(crec.get("batch_idx", -1))
                        if not isinstance(qkey, str) or qkey not in rep_pool_map or p_id not in ("A", "B", "C"):
                            continue
                        d_raw_by_qpb.setdefault(qkey, {}).setdefault(p_id, {})[b_idx] = crec
                        ok_v, reason_v, _ = verify_dense_call_record_against_pool(
                            crec,
                            rep_pool_map[qkey],
                            src_hc_d,
                            stg_hc_d,
                            fp_d_p,
                            expected_schema_sha256=d_schema_sha,
                            seed=d_seed,
                            max_batch_size=d_max_b,
                            require_fingerprints=True,
                        )
                        if ok_v:
                            d_valid_by_qpb.setdefault(qkey, {}).setdefault(p_id, {})[b_idx] = crec
                            d_fail_reason.pop((qkey, p_id, b_idx), None)
                        else:
                            d_valid_by_qpb.get(qkey, {}).get(p_id, {}).pop(b_idx, None)
                            d_fail_reason[(qkey, p_id, b_idx)] = reason_v
                for qkey, p_row in sorted(rep_pool_map.items()):
                    exp_specs = build_dense_expected_pass_specs(p_row, seed=d_seed, passes=("A", "B", "C"), max_batch_size=d_max_b)
                    exp_b_ids = sorted({b for (pp, b) in exp_specs if pp == "A"})
                    for req_pass in ("A", "B"):
                        vb = d_valid_by_qpb.get(qkey, {}).get(req_pass, {})
                        if sorted(vb.keys()) != exp_b_ids:
                            reasons = [d_fail_reason.get((qkey, req_pass, b), "missing") for b in exp_b_ids if b not in vb]
                            errors.append(f"Dense {qkey} pass {req_pass} failed verification: {reasons[:3]}")
                    raw_c = d_raw_by_qpb.get(qkey, {}).get("C", {})
                    val_c = d_valid_by_qpb.get(qkey, {}).get("C", {})
                    if set(raw_c.keys()) - set(val_c.keys()):
                        errors.append(f"Dense {qkey} has stale/invalid Pass C batches: {sorted(set(raw_c) - set(val_c))}")

                miss_c_d = find_dense_ab_disagreed_batches(rep_pool_map, d_valid_by_qpb, include_already_adjudicated=False)
                if miss_c_d:
                    errors.append(f"Dense missing required Pass C for {len(miss_c_d)} batches: {[f'{q}:{b}' for q, b in miss_c_d[:5]]}")
                else:
                    rep_d = replay_and_compare_dense(
                        pools_p, dense_calls_p, dense_rec_p, require_fingerprints=True, max_batch_size=d_max_b, seed=d_seed
                    )
                    if not rep_d["ok"]:
                        for mm in rep_d["mismatches"][:5]:
                            errors.append(f"Dense raw replay mismatch: {mm}")
                        if rep_d["summary"].get("total_missing_cells", 0) > 0:
                            errors.append(f"Dense replay has {rep_d['summary']['total_missing_cells']} missing cells")

                # Verify combined_reconciled.jsonl matches dense_reconciled (rep180) + sparse codex_reconciled (diag120)
                dense_rows_by_k = {
                    r["canonical_query_key"]: r
                    for r in (json.loads(l) for l in dense_rec_p.read_text(encoding="utf-8").splitlines() if l.strip())
                }
                sparse_rec_p = art_root / "codex_judge/codex_reconciled.jsonl"
                sparse_rows_by_k = (
                    {
                        r["canonical_query_key"]: r
                        for r in (json.loads(l) for l in sparse_rec_p.read_text(encoding="utf-8").splitlines() if l.strip())
                    }
                    if sparse_rec_p.is_file()
                    else {}
                )
                for qkey, p_row in sorted(pool_by_key.items()):
                    c_row = rec_by_key.get(qkey)
                    if not c_row:
                        continue
                    if p_row.get("sample_design") == "representative_prob":
                        if c_row.get("annotation_mode") != "dense_v2":
                            errors.append(f"Combined row {qkey} (rep) must have annotation_mode=dense_v2")
                        if qkey in dense_rows_by_k and c_row != {**dense_rows_by_k[qkey], "annotation_mode": "dense_v2"}:
                            errors.append(f"Combined row {qkey} diverges from dense_reconciled.jsonl")
                        # Confirm every candidate has all 19 codes in valid 4-state enum
                        for cid_k, c_val in (c_row.get("candidates") or {}).items():
                            obs_k = c_val.get("observations") or {}
                            if set(obs_k.keys()) != set(DENSE_19_FIDS):
                                errors.append(f"Dense combined {qkey}/{cid_k} missing 19-code coverage")
                                break
                            if any(obs_k[f].get("status") not in ("present", "absent", "uncertain", "not_applicable") for f in DENSE_19_FIDS):
                                errors.append(f"Dense combined {qkey}/{cid_k} has non-4-state/missing status")
                                break
                    else:
                        if c_row.get("annotation_mode") != "sparse_v1":
                            errors.append(f"Combined row {qkey} (diag) must have annotation_mode=sparse_v1")
                        if qkey in sparse_rows_by_k and c_row != {**sparse_rows_by_k[qkey], "annotation_mode": "sparse_v1"}:
                            errors.append(f"Combined row {qkey} diverges from sparse codex_reconciled.jsonl")

        if not calls_p.is_file():
            errors.append(f"Missing codex_calls.jsonl for input fingerprint verification: {calls_p}")
        elif pool_by_key:
            sparse_target_pools = (
                {k: v for k, v in pool_by_key.items() if v.get("sample_design") != "representative_prob"}
                if use_dense
                else pool_by_key
            )
            sparse_rec_for_replay = art_root / "codex_judge/codex_reconciled.jsonl"
            latest_valid_by_qpb: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
            latest_raw_by_qpb: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
            latest_fail_reason: Dict[tuple, str] = {}
            src_hc: Dict[str, str] = {}
            stg_hc: Dict[str, str] = {}
            with tempfile.TemporaryDirectory(prefix="verify_codex_fp_") as fp_tmp:
                fp_tmp_p = Path(fp_tmp)
                for line in calls_p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        crec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not crec.get("ok"):
                        continue
                    qkey = crec.get("canonical_query_key")
                    p_id = crec.get("pass_id")
                    b_idx = int(crec.get("batch_idx", 0))
                    if not isinstance(qkey, str) or qkey not in sparse_target_pools or p_id not in ("A", "B", "C"):
                        continue
                    latest_raw_by_qpb.setdefault(qkey, {}).setdefault(p_id, {})[b_idx] = crec
                    ok_v, reason_v, _ = verify_call_record_against_pool_detailed(
                        crec,
                        sparse_target_pools[qkey],
                        src_hc,
                        stg_hc,
                        fp_tmp_p,
                        require_fingerprints=True,
                        enforce_expected_batch_order=True,
                    )
                    if ok_v:
                        latest_valid_by_qpb.setdefault(qkey, {}).setdefault(p_id, {})[b_idx] = crec
                        latest_fail_reason.pop((qkey, p_id, b_idx), None)
                    else:
                        latest_valid_by_qpb.get(qkey, {}).get(p_id, {}).pop(b_idx, None)
                        latest_fail_reason[(qkey, p_id, b_idx)] = reason_v
            for qkey, p_row in sorted(sparse_target_pools.items()):
                exp_specs = build_expected_pass_specs(p_row, passes=("A", "B", "C"))
                exp_cands = {str(c["image_id"]) for c in p_row.get("candidates", []) if isinstance(c, dict) and "image_id" in c}
                exp_batch_indices = sorted({b for (pp, b) in exp_specs.keys() if pp == "A"})
                for req_pass in ("A", "B"):
                    valid_batches = latest_valid_by_qpb.get(qkey, {}).get(req_pass, {})
                    raw_batches = latest_raw_by_qpb.get(qkey, {}).get(req_pass, {})
                    if sorted(valid_batches.keys()) != exp_batch_indices:
                        reasons = [latest_fail_reason.get((qkey, req_pass, b), "missing") for b in exp_batch_indices if b not in valid_batches]
                        errors.append(
                            f"Codex {qkey} pass {req_pass} failed batch/order/fingerprint verification: {reasons[:3]}"
                        )
                        continue
                    # Compute coverage strictly from output["candidates"] mapped via blind_to_real (NEVER b2r alone!)
                    covered_cids: Set[str] = set()
                    dup_out = False
                    for crec in valid_batches.values():
                        b2r = crec.get("blind_to_real") or {}
                        out_cands = (crec.get("output") or {}).get("candidates") or []
                        for c_out in out_cands:
                            real_id = str(b2r.get(c_out.get("candidate_id_blind"), ""))
                            if real_id in covered_cids:
                                dup_out = True
                            covered_cids.add(real_id)
                    if dup_out or covered_cids != exp_cands:
                        errors.append(
                            f"Codex {qkey} pass {req_pass} output candidate coverage mismatch: "
                            f"dup={dup_out} missing={sorted(exp_cands - covered_cids)} extra={sorted(covered_cids - exp_cands)}"
                        )
                # Verify active Pass C (if present) is valid for exact batch/order/fingerprint
                raw_c = latest_raw_by_qpb.get(qkey, {}).get("C", {})
                valid_c = latest_valid_by_qpb.get(qkey, {}).get("C", {})
                stale_c = set(raw_c.keys()) - set(valid_c.keys())
                if stale_c:
                    reasons_c = [latest_fail_reason.get((qkey, "C", b), "invalid") for b in sorted(stale_c)]
                    errors.append(f"Codex {qkey} pass C batches {sorted(stale_c)} failed verification: {reasons_c[:3]}")

            # Check every A/B disagreement has a valid matching Pass C adjudication
            missing_c = find_ab_disagreed_batches(sparse_target_pools, latest_valid_by_qpb, include_already_adjudicated=False)
            if missing_c:
                errors.append(
                    f"Missing required Pass C adjudication for {len(missing_c)} disagreed A/B batches: "
                    f"{[f'{q}:{b}' for q, b in missing_c[:5]]}"
                )

            # Independently replay raw valid sparse calls and verify exact parity against codex_reconciled.jsonl
            if not use_dense and sparse_rec_for_replay.is_file() and pools_p.is_file() and not missing_c:
                replay_res = replay_and_compare_reconciled(pools_p, calls_p, sparse_rec_for_replay, require_fingerprints=True)
                if not replay_res["ok"]:
                    for mm in replay_res["mismatches"][:5]:
                        errors.append(f"Raw replay mismatch vs codex_reconciled.jsonl: {mm}")

    prov_p = doc_root / "codex_provenance.json"
    if require_codex_complete:
        if not prov_p.is_file():
            errors.append(f"Missing codex_provenance.json: {prov_p}")
        else:
            prov = json.loads(prov_p.read_text(encoding="utf-8"))
            if prov.get("human_verified") is not False or prov.get("label_source") != LABEL_SOURCE_CODEX:
                errors.append("codex_provenance.json boundary invalid")
            if prov.get("judge_requested") != "codex 6.1-sol-high" or prov.get("reasoning_effort_requested") != "high":
                errors.append(
                    f"codex_provenance.json judge/reasoning mismatch: "
                    f"{prov.get('judge_requested')} / {prov.get('reasoning_effort_requested')}"
                )
            prov_n = prov.get("summary", {}).get("n_queries_assessed")
            if use_dense:
                cap = prov.get("combined_annotation_policy") or {}
                n_rep_d = cap.get("n_representative_dense")
                n_diag_s = cap.get("n_diagnostic_sparse")
                exp_rep = sum(1 for v in pool_by_key.values() if v.get("sample_design") == "representative_prob")
                exp_diag = len(pool_by_key) - exp_rep
                if prov_n != exp_rep or n_rep_d != exp_rep or n_diag_s != exp_diag:
                    errors.append(
                        f"Dense codex_provenance.json counts mismatch: prov_n={prov_n}, rep={n_rep_d}/{exp_rep}, diag={n_diag_s}/{exp_diag}"
                    )
            else:
                if prov_n != n_codex_assessed or (manifest_total is not None and prov_n != manifest_total):
                    errors.append(
                        f"codex_provenance.json n_queries_assessed={prov_n} mismatch vs "
                        f"reconciled={n_codex_assessed} / manifest={manifest_total}"
                    )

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
