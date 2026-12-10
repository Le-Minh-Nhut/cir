"""Unit and integration tests for 20261209_failure_impact_ranking pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    LABEL_SOURCE_CODEX,
)
from workbench.failure_impact_ranking.canonical_table import (
    MODEL_FAMILIES,
    STRONG_COHORT_MODELS,
    read_jsonl_gz,
)
from workbench.failure_impact_ranking.codex_judge import (
    is_quota_error_message,
    reconcile_codex_judgments,
    validate_judge_output,
)
from workbench.failure_impact_ranking.metrics_and_ranking import (
    cluster_bootstrap_mean_ci,
    compute_rank_uncertainty_bands,
    stratified_cluster_ht_ci,
)
from workbench.failure_impact_ranking.taxonomy import build_definition_cards


def test_taxonomy_exact_29_fids_and_separation():
    cards = build_definition_cards()
    assert [c["F_id"] for c in cards] == list(ALL_29_FIDS)
    assert sum(1 for c in cards if c["judge_observable_from_single_query"]) == 20
    assert sum(1 for c in cards if not c["judge_observable_from_single_query"]) == 9
    for c in cards:
        assert c["observable_description"]
        assert c["mechanism_hypothesis_unverified"]
        assert c["applicability_rule"]


def test_canonical_table_no_duplicates_and_protocol_hygiene():
    cq_path = ARTIFACT_ROOT / "canonical_queries.jsonl.gz"
    qm_path = ARTIFACT_ROOT / "canonical_query_model.jsonl.gz"
    if not cq_path.is_file() or not qm_path.is_file():
        pytest.skip("canonical tables not generated yet")

    cqs = read_jsonl_gz(cq_path)
    q_keys = [q["canonical_query_key"] for q in cqs]
    assert len(q_keys) == len(set(q_keys)) == 8356

    # Ensure query_ids are scoped by dataset|protocol|split, never bare query_id
    by_ds = {ds: sum(1 for q in cqs if q["dataset"] == ds) for ds in ("edir", "pinpoint", "fashioniq")}
    assert by_ds == {"edir": 1003, "pinpoint": 1337, "fashioniq": 6016}

    qms = read_jsonl_gz(qm_path)
    qm_keys = [r["canonical_key"] for r in qms]
    assert len(qm_keys) == len(set(qm_keys))

    # PinPoint keeps raw and noref strictly separate
    pp_rows = [r for r in qms if r["dataset"] == "pinpoint"]
    assert any(r["hit_at_1_raw"] != r["hit_at_1_noref"] for r in pp_rows)

    # Strong cohort locked across 4+ architectural families
    strong_fams = {MODEL_FAMILIES[m] for m in STRONG_COHORT_MODELS}
    assert len(strong_fams) >= 4


def test_sampling_disjoint_and_exact_population_weights():
    sm_p = ARTIFACT_ROOT / "sampling_manifest.json"
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    if not sm_p.is_file() or not pools_p.is_file():
        pytest.skip("sampling manifest not generated yet")

    sm = json.loads(sm_p.read_text(encoding="utf-8"))
    assert sm["overlap_rep_and_diag"] == 0
    assert sm["representative_prob_count"] == 180
    assert sm["diagnostic_purposive_count"] == 120

    pools = [json.loads(l) for l in pools_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rep = [p for p in pools if p["sample_design"] == "representative_prob"]
    diag = [p for p in pools if p["sample_design"] == "diagnostic_purposive"]
    assert len(rep) == 180
    assert len(diag) == 120
    assert not ({p["canonical_query_key"] for p in rep} & {p["canonical_query_key"] for p in diag})

    # Horvitz-Thompson weight sum per dataset must equal exact population N!
    for ds, expected_N in (("edir", 1003.0), ("pinpoint", 1337.0), ("fashioniq", 6016.0)):
        w_sum = sum(p["weight"] for p in rep if p["dataset"] == ds)
        assert abs(w_sum - expected_N) < 1e-6


def test_ht_survey_weighting_and_cluster_bootstrap():
    # Two strata with unequal weights and clustered group_ids
    vals = [1.0, 1.0, 0.0, 0.0]
    wts = [10.0, 10.0, 30.0, 30.0]
    strata = ["s1", "s1", "s2", "s2"]
    gids = ["g1", "g1", "g2", "g3"]
    res = stratified_cluster_ht_ci(vals, wts, strata, gids, n_boot=200, seed=42)
    # Expected HT ratio = (10 + 10) / (10 + 10 + 30 + 30) = 20 / 80 = 0.25
    assert abs(res["mean"] - 0.25) < 1e-9
    assert 0.0 <= res["ci_low"] <= res["mean"] <= res["ci_high"] <= 1.0

    # Cluster bootstrap handles identical-cluster groups without error
    cb = cluster_bootstrap_mean_ci([1.0, 1.0, 0.0], ["c1", "c1", "c2"], n_boot=200, seed=42)
    assert abs(cb["mean"] - 2.0 / 3.0) < 1e-9


def test_rank_uncertainty_bands():
    items = [
        {"F_id": "F02", "score": 0.30, "ci_low": 0.25, "ci_high": 0.35},
        {"F_id": "F03", "score": 0.28, "ci_low": 0.22, "ci_high": 0.34},
        {"F_id": "F14", "score": 0.10, "ci_low": 0.07, "ci_high": 0.13},
    ]
    bands = compute_rank_uncertainty_bands(items)
    assert bands["F02"]["rank_band"] == "1-2"
    assert bands["F03"]["rank_band"] == "1-2"
    assert bands["F14"]["rank_band"] == "3"


def test_codex_schema_parser_rejects_invalid_and_controller_only_fids():
    valid = {
        "query_id_blind": "q_0001",
        "pass_id": "A",
        "instruction_status": "clear",
        "instruction_evidence": "Clear color edit.",
        "candidates": [
            {
                "candidate_id_blind": "c_1",
                "relevance": "irrelevant",
                "satisfied_constraints": [],
                "violated_constraints": ["wrong color"],
                "uncertain_constraints": [],
                "observations": [
                    {"failure_id": "F03", "status": "present", "evidence": "Keeps old color"}
                ],
            }
        ],
        "pool_notes": {
            "possible_multiple_valid_candidates": False,
            "possible_annotation_ambiguity": False,
            "summary": "Only c_1 tested.",
        },
        "limitations": [],
    }
    ok, errs = validate_judge_output(valid, "q_0001", "A", ["c_1"])
    assert ok and errs == []

    # Reject controller-only F_id (F29)
    bad_fid = json.loads(json.dumps(valid))
    bad_fid["candidates"][0]["observations"][0]["failure_id"] = "F29"
    ok2, _ = validate_judge_output(bad_fid, "q_0001", "A", ["c_1"])
    assert not ok2

    # Reject mismatched candidate ID
    ok3, _ = validate_judge_output(valid, "q_0001", "A", ["c_1", "c_2"])
    assert not ok3

    # Reject wrong pass_id
    ok4, _ = validate_judge_output(valid, "q_0001", "B", ["c_1"])
    assert not ok4


def test_reconcile_unblinding_roundtrip_and_strict_inclusive_bounds(tmp_path: Path):
    pools_p = tmp_path / "pools.jsonl"
    calls_p = tmp_path / "calls.jsonl"
    rec_p = tmp_path / "reconciled.jsonl"

    pool_row = {
        "query_id_blind": "q_0001",
        "canonical_query_key": "edir|edir_test_28645_raw|test|14",
        "dataset": "edir",
        "query_id": "14",
        "ref_id": "ref0",
        "ref_image_path": "/tmp/ref0.jpg",
        "instruction_text": "Change color",
        "candidates": [
            {"image_id": "img_pos", "image_path": "/tmp/pos.jpg"},
            {"image_id": "img_neg", "image_path": "/tmp/neg.jpg"},
        ],
    }
    pools_p.write_text(json.dumps(pool_row) + "\n", encoding="utf-8")

    # Pass A: c_1=img_pos, c_2=img_neg; Pass B reversed: c_1=img_neg, c_2=img_pos
    call_a = {
        "ok": True,
        "canonical_query_key": pool_row["canonical_query_key"],
        "pass_id": "A",
        "batch_idx": 0,
        "blind_to_real": {"c_1": "img_pos", "c_2": "img_neg"},
        "output": {
            "query_id_blind": "q_0001",
            "pass_id": "A",
            "instruction_status": "clear",
            "instruction_evidence": "ok",
            "candidates": [
                {"candidate_id_blind": "c_1", "relevance": "relevant", "satisfied_constraints": ["color"], "violated_constraints": [], "uncertain_constraints": [], "observations": []},
                {"candidate_id_blind": "c_2", "relevance": "irrelevant", "satisfied_constraints": [], "violated_constraints": ["color"], "uncertain_constraints": [], "observations": [{"failure_id": "F02", "status": "present", "evidence": "copy"}]},
            ],
            "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
            "limitations": [],
        },
    }
    call_b = {
        "ok": True,
        "canonical_query_key": pool_row["canonical_query_key"],
        "pass_id": "B",
        "batch_idx": 0,
        "blind_to_real": {"c_1": "img_neg", "c_2": "img_pos"},
        "output": {
            "query_id_blind": "q_0001",
            "pass_id": "B",
            "instruction_status": "clear",
            "instruction_evidence": "ok",
            "candidates": [
                {"candidate_id_blind": "c_1", "relevance": "irrelevant", "satisfied_constraints": [], "violated_constraints": ["color"], "uncertain_constraints": [], "observations": [{"failure_id": "F02", "status": "uncertain", "evidence": "maybe"}]},
                {"candidate_id_blind": "c_2", "relevance": "relevant", "satisfied_constraints": ["color"], "violated_constraints": [], "uncertain_constraints": [], "observations": []},
            ],
            "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
            "limitations": [],
        },
    }
    calls_p.write_text(json.dumps(call_a) + "\n" + json.dumps(call_b) + "\n", encoding="utf-8")

    summary = reconcile_codex_judgments(pools_p, calls_p, rec_p)
    assert summary["pass_ab_relevance_agreement_rate"] == 1.0
    rec = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert rec["label_source"] == LABEL_SOURCE_CODEX
    assert rec["human_verified"] is False
    assert rec["candidates"]["img_pos"]["relevance"] == "relevant"
    assert rec["candidates"]["img_neg"]["relevance"] == "irrelevant"
    # F02 had present + uncertain -> strict=uncertain, inclusive=present
    assert rec["query_failure_status"]["F02"]["strict_status"] == "uncertain"
    assert rec["query_failure_status"]["F02"]["inclusive_status"] == "present"


def test_recompute_idempotency_and_deliverables_when_present():
    mjson = DOCS_ROOT / "failure_impact_ranking.json"
    if not mjson.is_file():
        pytest.skip("Final deliverables not yet rendered")
    data = json.loads(mjson.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 29
    assert [r["F_id"] for r in data["rows"]] == list(ALL_29_FIDS)
    for fid in ALL_29_FIDS:
        assert (DOCS_ROOT / "evidence_cards" / f"{fid}.md").is_file()
    for r in data["rows"]:
        st, inc = r.get("track2_ai_ht_burden_strict"), r.get("track2_ai_ht_burden_inclusive")
        if st is not None and inc is not None:
            assert st <= inc + 1e-9
        ob, pr = r.get("observed_burden"), r.get("prevalence_rate")
        if ob is not None and pr is not None and r.get("primary_track") in (
            "track_1_deterministic_full_corpus",
            "track_2_ai_representative_weighted",
        ):
            assert ob <= pr + 1e-6


def test_reconcile_pass_c_requires_two_of_three_for_strict_present(tmp_path: Path):
    pools_p = tmp_path / "pools.jsonl"
    calls_p = tmp_path / "calls.jsonl"
    rec_p = tmp_path / "reconciled.jsonl"

    pool_row = {
        "query_id_blind": "q_0001",
        "canonical_query_key": "edir|edir_test_28645_raw|test|99",
        "dataset": "edir",
        "query_id": "99",
        "ref_id": "ref0",
        "ref_image_path": "/tmp/ref0.jpg",
        "instruction_text": "Change background",
        "candidates": [
            {"image_id": "img_1", "image_path": "/tmp/img1.jpg"},
        ],
    }
    pools_p.write_text(json.dumps(pool_row) + "\n", encoding="utf-8")

    # Pass A: F03 present, F04 absent; Pass B: F03 absent, F04 present -> conflict triggers Pass C
    call_a = {
        "ok": True,
        "canonical_query_key": pool_row["canonical_query_key"],
        "pass_id": "A",
        "batch_idx": 0,
        "blind_to_real": {"c_1": "img_1"},
        "output": {
            "query_id_blind": "q_0001",
            "pass_id": "A",
            "instruction_status": "clear",
            "instruction_evidence": "ok",
            "candidates": [
                {
                    "candidate_id_blind": "c_1",
                    "relevance": "irrelevant",
                    "satisfied_constraints": [],
                    "violated_constraints": ["color"],
                    "uncertain_constraints": [],
                    "observations": [{"failure_id": "F03", "status": "present", "evidence": "bad color"}],
                }
            ],
            "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
            "limitations": [],
        },
    }
    call_b = {
        "ok": True,
        "canonical_query_key": pool_row["canonical_query_key"],
        "pass_id": "B",
        "batch_idx": 0,
        "blind_to_real": {"c_1": "img_1"},
        "output": {
            "query_id_blind": "q_0001",
            "pass_id": "B",
            "instruction_status": "clear",
            "instruction_evidence": "ok",
            "candidates": [
                {
                    "candidate_id_blind": "c_1",
                    "relevance": "irrelevant",
                    "satisfied_constraints": [],
                    "violated_constraints": ["count"],
                    "uncertain_constraints": [],
                    "observations": [{"failure_id": "F04", "status": "present", "evidence": "wrong count"}],
                }
            ],
            "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
            "limitations": [],
        },
    }
    # Pass C resolves: agrees on F03 (2 of 3 present -> strict=present), disagrees on F04 (1 of 3 present -> strict=uncertain, inc=present)
    call_c = {
        "ok": True,
        "canonical_query_key": pool_row["canonical_query_key"],
        "pass_id": "C",
        "batch_idx": 0,
        "blind_to_real": {"c_1": "img_1"},
        "output": {
            "query_id_blind": "q_0001",
            "pass_id": "C",
            "instruction_status": "clear",
            "instruction_evidence": "ok",
            "candidates": [
                {
                    "candidate_id_blind": "c_1",
                    "relevance": "irrelevant",
                    "satisfied_constraints": [],
                    "violated_constraints": ["color"],
                    "uncertain_constraints": [],
                    "observations": [{"failure_id": "F03", "status": "present", "evidence": "confirms F03"}],
                }
            ],
            "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
            "limitations": [],
        },
    }
    calls_p.write_text(
        json.dumps(call_a) + "\n" + json.dumps(call_b) + "\n" + json.dumps(call_c) + "\n",
        encoding="utf-8",
    )

    reconcile_codex_judgments(pools_p, calls_p, rec_p)
    rec = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert rec["query_failure_status"]["F03"]["strict_status"] == "present"
    assert rec["query_failure_status"]["F03"]["inclusive_status"] == "present"
    # 1-of-3 present must NOT pass strict filter!
    assert rec["query_failure_status"]["F04"]["strict_status"] == "uncertain"
    assert rec["query_failure_status"]["F04"]["inclusive_status"] == "present"


def test_equal_dataset_macro_vs_pop_weighting():
    # Dataset 1 has N_pop=1000, rate=1.0; Dataset 2 has N_pop=6000, rate=0.0
    vals = [1.0, 0.0]
    w_pop = [1000.0, 6000.0]
    w_macro = [1000.0 / 1000.0, 6000.0 / 6000.0]
    res_pop = stratified_cluster_ht_ci(vals, w_pop, ["s1", "s2"], ["g1", "g2"], n_boot=100, seed=7)
    res_mac = stratified_cluster_ht_ci(vals, w_macro, ["s1", "s2"], ["g1", "g2"], n_boot=100, seed=7)
    assert abs(res_pop["mean"] - 1.0 / 7.0) < 1e-9
    assert abs(res_mac["mean"] - 0.5) < 1e-9


def test_f02_zero_applicability_on_edir_and_det_prevalence_bound():
    pm_p = DOCS_ROOT / "tables/per_model_metrics.csv"
    mjson = DOCS_ROOT / "failure_impact_ranking.json"
    if not pm_p.is_file() or not mjson.is_file():
        pytest.skip("metrics tables not yet rendered")
    import csv

    with pm_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["F_id"] == "F02" and (
                row["dataset"] == "edir"
                or row["protocol_version"] in ("fashioniq_val_split", "fashioniq_full_gallery_ref_excluded")
            ):
                assert int(row["N_applicable"]) == 0
                assert row["observed_burden"] == ""

    rows = json.loads(mjson.read_text(encoding="utf-8"))["rows"]
    t1_rows = {r["F_id"]: r for r in rows if r["primary_track"] == "track_1_deterministic_full_corpus"}
    for fid, r in t1_rows.items():
        assert r["observed_burden"] <= r["prevalence_rate"] + 1e-6, fid
        if r["error_and_manifested_count"] is not None and r["N_total"] is not None:
            assert r["error_and_manifested_count"] <= r["N_total"], fid


def test_recompute_zero_ai_zero_gpu_deterministic_hash():
    mjson = DOCS_ROOT / "failure_impact_ranking.json"
    mcsv = DOCS_ROOT / "failure_impact_ranking.csv"
    if not mjson.is_file() or not mcsv.is_file():
        pytest.skip("deliverables not yet generated")
    from workbench.failure_impact_ranking.recompute import run_recompute

    h_before = hashlib.sha256(mjson.read_bytes()).hexdigest()
    ver = run_recompute(verify_only=False)
    assert ver["total_errors"] == 0
    h_after = hashlib.sha256(mjson.read_bytes()).hexdigest()
    assert h_before == h_after


def test_quota_error_message_detector():
    assert is_quota_error_message(
        "exit_1: stream=['ERROR: You’ve hit your usage limit. Upgrade to Pro, or try again at 3:54 AM.']"
    )
    assert is_quota_error_message("HTTP 429 Too Many Requests")
    assert not is_quota_error_message("schema_validation_failed: missing key")
