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
            if row["F_id"] == "F02" and row.get("label_source") == "deterministic_benchmark_output" and (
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


def test_zero_event_ci_has_nonzero_clopper_pearson_upper_bound():
    # Finding 4b: zero observed events must produce [0.0, hi > 0] using Kish effective sample size
    res_ht = stratified_cluster_ht_ci(
        values=[0.0, 0.0, 0.0, 0.0],
        weights=[10.0, 10.0, 20.0, 20.0],
        strata=["s1", "s1", "s2", "s2"],
        group_ids=["g1", "g2", "g3", "g4"],
    )
    assert res_ht["mean"] == 0.0
    assert res_ht["ci_low"] == 0.0
    assert res_ht["ci_high"] > 0.05
    assert res_ht["ci_method"] == "clopper_pearson_kish_neff_zero_event"

    res_cb = cluster_bootstrap_mean_ci([0.0, 0.0, 0.0], ["g1", "g2", "g3"])
    assert res_cb["mean"] == 0.0
    assert res_cb["ci_low"] == 0.0
    assert res_cb["ci_high"] > 0.1


def test_codex_cache_key_invalidates_on_instruction_or_image_byte_change(tmp_path: Path):
    # Finding 6: changing instruction text OR image bytes while keeping all IDs identical MUST invalidate cache!
    from PIL import Image
    from unittest.mock import patch
    from workbench.failure_impact_ranking.codex_judge import run_batch_judging

    ref_img = tmp_path / "ref.jpg"
    c1_img = tmp_path / "c1.jpg"
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(ref_img)
    Image.new("RGB", (16, 16), color=(200, 10, 10)).save(c1_img)

    pools_p = tmp_path / "pools.jsonl"
    calls_p = tmp_path / "calls.jsonl"

    def _write_pool(inst_txt: str) -> None:
        pool_row = {
            "query_id_blind": "q_0001",
            "canonical_query_key": "edir|edir_test_28645_raw|test|7",
            "dataset": "edir",
            "query_id": "7",
            "ref_id": "ref_same_id",
            "ref_image_path": str(ref_img),
            "instruction_text": inst_txt,
            "candidates": [{"image_id": "cand_same_id", "image_path": str(c1_img)}],
        }
        pools_p.write_text(json.dumps(pool_row) + "\n", encoding="utf-8")

    call_count = 0

    def _fake_invoke(**kwargs):
        nonlocal call_count
        call_count += 1
        return {
            "ok": True,
            "attempts": 1,
            "elapsed_sec": 0.01,
            "judge_requested": "codex 6.1-sol-high",
            "model_slug_requested": "gpt-6.1-sol",
            "reasoning_effort_requested": "high",
            "actual_model_id_observed": None,
            "label_source": LABEL_SOURCE_CODEX,
            "human_verified": False,
            "prompt_version": "codex_judge_v1.0",
            "prompt_sha256": "p",
            "schema_sha256": "s",
            "ref_sha256": "r",
            "candidate_sha256s": {"c_1": "c"},
            "events_meta": {},
            "output": {
                "query_id_blind": kwargs["query_id_blind"],
                "pass_id": kwargs["pass_id"],
                "instruction_status": "clear",
                "instruction_evidence": "ok",
                "candidates": [
                    {
                        "candidate_id_blind": "c_1",
                        "relevance": "irrelevant",
                        "satisfied_constraints": [],
                        "violated_constraints": ["color"],
                        "uncertain_constraints": [],
                        "observations": [],
                    }
                ],
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
            "timestamp_utc": "2026-12-10T00:00:00Z",
        }

    _write_pool("Turn shirt blue")
    with patch("workbench.failure_impact_ranking.codex_judge.invoke_codex_call", side_effect=_fake_invoke):
        r1 = run_batch_judging(pools_p, calls_p, max_workers=1, passes=("A",))
        assert r1["new_tasks_executed"] == 1
        assert call_count == 1
        # Exact same inputs -> cache hit
        r2 = run_batch_judging(pools_p, calls_p, max_workers=1, passes=("A",))
        assert r2["new_tasks_executed"] == 0
        assert r2["cached_reused"] == 1
        # Change ONLY instruction text (same query_id/ref_id/cand_id) -> cache miss!
        _write_pool("Turn shirt green")
        r3 = run_batch_judging(pools_p, calls_p, max_workers=1, passes=("A",))
        assert r3["new_tasks_executed"] == 1
        assert call_count == 2
        # Change ONLY image bytes (same path, same candidate ID, same instruction) -> cache miss!
        Image.new("RGB", (16, 16), color=(0, 255, 0)).save(c1_img)
        r4 = run_batch_judging(pools_p, calls_p, max_workers=1, passes=("A",))
        assert r4["new_tasks_executed"] == 1
        assert call_count == 3


def test_verify_fails_on_empty_missing_query_or_missing_candidate_reconciled(tmp_path: Path):
    # Finding 7: verifier MUST fail when codex_reconciled.jsonl is empty, missing queries, or missing candidates
    from workbench.failure_impact_ranking.verify import run_verification

    art = tmp_path / "art"
    doc = tmp_path / "doc"
    (art / "codex_judge").mkdir(parents=True)
    for sub in ("tables", "charts", "evidence_cards"):
        (doc / sub).mkdir(parents=True)

    # Minimal valid files except reconciled defects
    rows = []
    for fid in ALL_29_FIDS:
        (doc / "evidence_cards" / f"{fid}.md").write_text("# card\n", encoding="utf-8")
        rows.append({
            "F_id": fid, "N_total": 100, "N_applicable": 100, "N_assessed": 100,
            "N_known": 100, "N_not_flagged_sparse": 0, "N_uncertain": 0,
            "primary_track": "track_2_ai_representative_weighted",
            "rank_band": "NA_annotation_unit" if fid == "F19" else "1",
        })
    (doc / "failure_impact_ranking.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    import csv as _csv
    with (doc / "failure_impact_ranking.csv").open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (doc / "related_work_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=["F_id"])
        w.writeheader()
        for fid in ALL_29_FIDS:
            w.writerow({"F_id": fid})
    (doc / "related_work_matrix.md").write_text("# rw\n", encoding="utf-8")
    (doc / "index.html").write_text("<html></html>", encoding="utf-8")
    (doc / "REPORT_FULL29.vi.md").write_text("# rep\n", encoding="utf-8")
    for rel in (
        "tables/per_dataset_metrics.csv", "tables/per_family_and_strong_cohort.csv",
        "tables/cooccurrence_matrix.csv", "tables/unique_observed_within_assessed.csv",
        "tables/official_vs_ai_diagnostic.csv", "tables/sensitivity_and_bounds.csv",
        "charts/observed_burden_ci_ai_weighted.svg", "charts/model_x_failure_heatmap.svg",
        "charts/cooccurrence_jaccard_heatmap.svg",
    ):
        (doc / rel).write_text("x\n", encoding="utf-8")
    (doc / "charts/observed_burden_ci_deterministic.svg").write_text("Scope A Scope B Scope C Scope D", encoding="utf-8")
    (doc / "tables/per_model_metrics.csv").write_text(
        f"F_id,label_source,protocol_version,metric_name\n"
        f"F01,{LABEL_SOURCE_CODEX},pinpoint_corpus_full_noref,AI@Hit1_noref\n",
        encoding="utf-8",
    )
    (doc / "codex_provenance.json").write_text(json.dumps({
        "human_verified": False,
        "label_source": LABEL_SOURCE_CODEX,
        "judge_requested": "codex 6.1-sol-high",
        "model_slug_requested": "gpt-6.1-sol",
        "reasoning_effort_requested": "high",
        "summary": {"n_queries_assessed": 1},
    }), encoding="utf-8")

    from PIL import Image
    from workbench.failure_impact_ranking import CODEX_MODEL_SLUG, CODEX_REASONING_EFFORT
    from workbench.failure_impact_ranking.codex_judge import PROMPT_VERSION, build_judge_prompt, sha256_bytes, sha256_file

    ref_p = tmp_path / "ref.jpg"
    a_p = tmp_path / "img_a.jpg"
    b_p = tmp_path / "img_b.jpg"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(ref_p)
    Image.new("RGB", (8, 8), color=(40, 50, 60)).save(a_p)
    Image.new("RGB", (8, 8), color=(70, 80, 90)).save(b_p)

    pool_q1 = {
        "canonical_query_key": "q1",
        "query_id_blind": "q_0001",
        "dataset": "edir",
        "query_id": "1",
        "instruction_text": "Change color",
        "ref_image_path": str(ref_p),
        "candidates": [
            {"image_id": "img_a", "image_path": str(a_p)},
            {"image_id": "img_b", "image_path": str(b_p)},
        ],
        "model_top1_covered": {"sprc": True},
        "model_top1_noref_covered": {"sprc": True},
    }
    from workbench.failure_impact_ranking.codex_judge import build_expected_pass_specs

    exp_specs = build_expected_pass_specs(pool_q1, passes=("A", "B", "C"))
    path_by_id = {"img_a": a_p, "img_b": b_p}
    rel_by_id = {"img_a": "relevant", "img_b": "irrelevant"}

    def _build_valid_call(p_id: str, rel_override: dict | None = None, obs_override: dict | None = None):
        sp = exp_specs[(p_id, 0)]
        b2r = sp["blind_to_real"]
        ordered_rids = sp["ordered_candidate_ids"]
        out_cands = []
        for cb in sp["candidate_ids_blind"]:
            rid = b2r[cb]
            rel_v = (rel_override or {}).get(rid, rel_by_id[rid])
            obs_v = (obs_override or {}).get(rid, [])
            out_cands.append({
                "candidate_id_blind": cb,
                "relevance": rel_v,
                "satisfied_constraints": [],
                "violated_constraints": [],
                "uncertain_constraints": [],
                "observations": obs_v,
            })
        return {
            "ok": True,
            "canonical_query_key": "q1",
            "pass_id": p_id,
            "batch_idx": 0,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "prompt_version": PROMPT_VERSION,
            "instruction_sha256": sp["expected_instruction_sha256"],
            "ref_src_sha256": sha256_file(ref_p),
            "candidate_src_sha256s": [sha256_file(path_by_id[rid]) for rid in ordered_rids],
            "prompt_sha256": sp["expected_prompt_sha256"],
            "blind_to_real": b2r,
            "output": {
                "query_id_blind": "q_0001",
                "pass_id": p_id,
                "instruction_status": "clear",
                "instruction_evidence": "ok",
                "candidates": out_cands,
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
        }

    valid_calls = [_build_valid_call("A"), _build_valid_call("B")]
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in valid_calls) + "\n", encoding="utf-8")

    # Reconcile once on valid pool to get exact valid reconciled text
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n", encoding="utf-8")
    reconcile_codex_judgments(
        art / "blind_query_pools.jsonl",
        art / "codex_judge/codex_calls.jsonl",
        art / "codex_judge/codex_reconciled.jsonl",
        require_fingerprints=True,
    )
    valid_rec_text = (art / "codex_judge/codex_reconciled.jsonl").read_text(encoding="utf-8")

    # 0) Finding 4: manifest=300, EMPTY pools, reconciled=1, provenance=1 -> MUST FAIL!
    (art / "sampling_manifest.json").write_text(json.dumps({"total_unique_queries": 300}), encoding="utf-8")
    (art / "blind_query_pools.jsonl").write_text("", encoding="utf-8")
    (art / "codex_judge/codex_reconciled.jsonl").write_text(valid_rec_text, encoding="utf-8")
    rep_empty_pool = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_empty_pool["total_errors"] > 0

    # Restore manifest=1 and 1-row valid pool for remaining checks
    (art / "sampling_manifest.json").write_text(json.dumps({"total_unique_queries": 1}), encoding="utf-8")
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n", encoding="utf-8")

    # 1) Empty reconciled -> MUST fail!
    (art / "codex_judge/codex_reconciled.jsonl").write_text("", encoding="utf-8")
    rep_empty = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_empty["total_errors"] > 0

    # 2) Missing candidate img_b in reconciled -> MUST fail!
    bad_rec = json.loads(valid_rec_text.splitlines()[0])
    bad_rec["candidates"].pop("img_b", None)
    (art / "codex_judge/codex_reconciled.jsonl").write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    rep_cand = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_cand["total_errors"] > 0

    # 3) Duplicate canonical_query_key in pools -> MUST fail!
    (art / "codex_judge/codex_reconciled.jsonl").write_text(valid_rec_text, encoding="utf-8")
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n" + json.dumps(pool_q1) + "\n", encoding="utf-8")
    rep_dup = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_dup["total_errors"] > 0
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n", encoding="utf-8")

    # 4) Tampered input fingerprint in codex_calls.jsonl -> MUST fail!
    bad_calls = [json.loads(json.dumps(c)) for c in valid_calls]
    bad_calls[0]["instruction_sha256"] = "0" * 64
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in bad_calls) + "\n", encoding="utf-8")
    rep_fp = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_fp["total_errors"] > 0

    # 5) Exact complete match -> MUST pass!
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in valid_calls) + "\n", encoding="utf-8")
    (art / "codex_judge/codex_reconciled.jsonl").write_text(valid_rec_text, encoding="utf-8")
    rep_ok = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_ok["total_errors"] == 0, rep_ok["errors"]


def test_deliverables_audit_invariants_when_present():
    # Findings 1-5 & 8 invariants on actual rendered deliverables (after recompute completes)
    mjson = DOCS_ROOT / "failure_impact_ranking.json"
    if not mjson.is_file():
        pytest.skip("deliverables not generated")
    rows = json.loads(mjson.read_text(encoding="utf-8"))["rows"]
    by_fid = {r["F_id"]: r for r in rows}
    if "N_not_flagged_sparse" not in by_fid["F01"]:
        pytest.skip("deliverables predate sparse audit update")

    # Finding 2: F19 separated from T2-Model rankings
    assert by_fid["F19"]["rank_band"] == "NA_annotation_unit"
    assert not any(r["rank_status"].startswith("T2-Model#") and r["F_id"] == "F19" for r in rows)

    # Finding 4 & 5: non-degenerate zero CIs, exact N breakdown, observed_burden <= error_share
    for fid, r in by_fid.items():
        if isinstance(r["N_assessed"], int):
            assert r["N_known"] + r["N_not_flagged_sparse"] + r["N_uncertain"] == r["N_assessed"], fid
        if r["observed_burden"] == 0.0 and isinstance(r["N_assessed"], int) and r["N_assessed"] > 0:
            assert r["observed_burden_ci_high"] > 0.0, fid
        if r["primary_track"] in ("track_1_deterministic_full_corpus", "track_2_ai_representative_weighted"):
            if r["observed_burden"] is not None and r["error_share"] is not None:
                assert r["observed_burden"] <= r["error_share"] + 1e-6, fid

    # Finding 8: Track 1 SVG has separated scope panels; per_model_metrics.csv contains AI cells
    svg = (DOCS_ROOT / "charts/observed_burden_ci_deterministic.svg").read_text(encoding="utf-8")
    for tok in ("Scope A", "Scope B", "Scope C", "Scope D"):
        assert tok in svg
    import csv as _csv
    with (DOCS_ROOT / "tables/per_model_metrics.csv").open("r", encoding="utf-8") as fh:
        srcs = {row["label_source"] for row in _csv.DictReader(fh)}
    assert "deterministic_benchmark_output" in srcs
    assert LABEL_SOURCE_CODEX in srcs

    # Finding 3: 0 truncated model top-1 predictions across all 300 blind pools
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    unblind_p = ARTIFACT_ROOT / "unblinding_key.json"
    rec_p = ARTIFACT_ROOT / "codex_judge/codex_reconciled.jsonl"
    if pools_p.is_file() and unblind_p.is_file() and rec_p.is_file():
        pools = [json.loads(l) for l in pools_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert all(all((p.get("model_top1_covered") or {}).values()) for p in pools)

        # Finding 1 (round 1): multi-official-positive relevant queries (e.g. q_0006, q_0092) have
        # possible_multiple_valid_candidates=True yet NO qrel conflict and MUST NOT count as F19 strict.
        unblind = json.loads(unblind_p.read_text(encoding="utf-8"))
        rec_by_k = {r["canonical_query_key"]: r for r in (json.loads(l) for l in rec_p.read_text(encoding="utf-8").splitlines() if l.strip())}
        for q_b in ("q_0006", "q_0092"):
            ub = unblind[q_b]
            crec = rec_by_k[ub["canonical_query_key"]]
            assert crec.get("possible_multiple_valid_candidates") is True, q_b
            tgt_set = set(ub["official_target_ids"])
            tgt_irrel = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
            nontgt_rel = any(ci.get("relevance") == "relevant" for cid, ci in crec["candidates"].items() if cid not in tgt_set)
            assert not tgt_irrel and not nontgt_rel, q_b

        # Exact F19 prevalence invariant: N_not_flagged_sparse == 0 and unblinded conflict matches strict F19 count
        assert by_fid["F19"]["N_not_flagged_sparse"] == 0

        # Audit round-2 invariants (Findings 1 & 3) when regenerated deliverables are present
        if "track2_ai_ht_burden_explicit_inclusive" in by_fid["F01"]:
            for fid, r in by_fid.items():
                st = r.get("track2_ai_ht_burden_strict")
                expi = r.get("track2_ai_ht_burden_explicit_inclusive")
                inc = r.get("track2_ai_ht_burden_inclusive")
                if st is not None and expi is not None and inc is not None:
                    assert st <= expi + 1e-9 <= inc + 1e-9, fid
                    if fid != "F19" and r.get("N_not_flagged_sparse", 0) > 0 and st < 1.0 - 1e-6:
                        assert inc > st, fid
            assert all(all((p.get("model_top1_noref_covered") or {}).values()) for p in pools)
            assert all(bool(p.get("model_top1_noref_covered")) for p in pools if p["dataset"] == "pinpoint")
            with (DOCS_ROOT / "tables/per_model_metrics.csv").open("r", encoding="utf-8") as fh:
                nr_rows = [
                    row for row in _csv.DictReader(fh)
                    if row["label_source"] == LABEL_SOURCE_CODEX and row["protocol_version"] == "pinpoint_corpus_full_noref"
                ]
            assert nr_rows
            assert all(row["metric_name"] == "AI@Hit1_noref" for row in nr_rows)


def _write_synthetic_metrics_fixture(tmp_path: Path):
    """Build a minimal valid 3-dataset, 17-model canonical + pool + codex fixture."""
    import gzip

    all_models = list(MODEL_FAMILIES.keys())

    cqs = [
        {
            "canonical_query_key": "ed|q1",
            "dataset": "edir",
            "query_id": "ed1",
            "group_id": "g_ed1",
            "query_category": "",
            "instruction_text": "ed inst",
            "ref_id": "ed_ref",
            "ref_image_path": "/tmp/ed_ref.jpg",
        },
        {
            "canonical_query_key": "pp|q1",
            "dataset": "pinpoint",
            "query_id": "pp1",
            "group_id": "g_pp1",
            "query_category": "",
            "instruction_text": "pp inst",
            "ref_id": "pp_ref",
            "ref_image_path": "/tmp/pp_ref.jpg",
        },
        {
            "canonical_query_key": "fiq|q1",
            "dataset": "fashioniq",
            "query_id": "fiq1",
            "group_id": "g_fiq1",
            "query_category": "",
            "instruction_text": "fiq inst",
            "ref_id": "fiq_ref",
            "ref_image_path": "/tmp/fiq_ref.jpg",
        },
    ]
    qms = []
    ds_cfg = [
        ("edir", "ed|q1", "edir_test_28645_raw", "g_ed1"),
        ("pinpoint", "pp|q1", "pinpoint_corpus_full_raw", "g_pp1"),
        ("fashioniq", "fiq|q1", "fashioniq_original_split", "g_fiq1"),
    ]
    for ds, ck, proto, gid in ds_cfg:
        for mk in all_models:
            top1 = f"{ds}_cand_{mk}" if ds == "edir" else f"{ds}_cand_0"
            qms.append({
                "canonical_key": f"{ck}|{mk}",
                "canonical_query_key": ck,
                "dataset": ds,
                "protocol_version": proto,
                "model_id": mk,
                "hit_at_1_raw": 0,
                "hit_at_1_noref": 0,
                "hit_at_10_raw": 0,
                "hit_at_10_noref": 0,
                "ap_at_10_raw": 0.0,
                "ap_at_10_noref": 0.0,
                "top1_id": top1,
                "top1_id_noref": top1 if ds in ("pinpoint", "fashioniq") else None,
                "group_id": gid,
                "ref_copy_at_1": 0,
                "scene_at_1": 0,
                "fws_hit_at_1": True,
                "m_fus": 0.1,
                "m_img": 0.1,
                "m_txt": 0.1,
                "rank_adddev": 1,
                "f29_fus_worse_than_adddev": False,
                "f29_cond_i_pos_t_pos_f_neg": False,
            })

    with gzip.open(tmp_path / "canonical_queries.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in cqs:
            fh.write(json.dumps(row) + "\n")
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in qms:
            fh.write(json.dumps(row) + "\n")
    (tmp_path / "definition_cards_F01_F29.json").write_text(
        json.dumps({"cards": build_definition_cards()}), encoding="utf-8"
    )
    (tmp_path / "sampling_manifest.json").write_text(
        json.dumps({"total_unique_queries": 3, "representative_prob_count": 3, "diagnostic_purposive_count": 0}),
        encoding="utf-8",
    )
    return qms


def test_finding1_slot_granularity_missingness_and_no_cross_model_masking(tmp_path: Path, monkeypatch):
    # Finding 1: slot-level (query, model, failure) accounting never lets 1 present model mark sibling sparse slots known,
    # and reflects sparse slots via missingness-aware Manski upper bound (inclusive > 0 when N_not_flagged_sparse > 0).
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    # Collapse EDIR cohort non-sprc models onto shared cand "edir_cand_other" for simplicity
    for r in qms:
        if r["dataset"] == "edir" and r["model_id"] != "sprc":
            r["top1_id"] = "edir_cand_other"
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in qms:
            fh.write(json.dumps(r) + "\n")

    pools = [
        {
            "canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0",
            "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 1003.0,
            "candidates": [{"image_id": "edir_cand_sprc"}, {"image_id": "edir_cand_other"}, {"image_id": "ed_tgt"}],
        },
        {
            "canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0",
            "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0,
            "candidates": [{"image_id": "pinpoint_cand_0"}, {"image_id": "pp_tgt"}],
        },
        {
            "canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0",
            "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "representative_prob", "weight": 6016.0,
            "candidates": [{"image_id": "fashioniq_cand_0"}, {"image_id": "fiq_tgt"}],
        },
    ]
    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["ed_tgt"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["pp_tgt"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fiq_tgt"]},
    }), encoding="utf-8")

    # EDIR: sprc's candidate has F01=present; sibling wrong models' cand has F01 NOT FLAGGED (sparse!).
    # None of the 3 queries flag F24 (all 13 cohort slots sparse!).
    reconciled = [
        {
            "canonical_query_key": "ed|q1", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {
                "edir_cand_sprc": {"relevance": "irrelevant", "observations": {"F01": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}},
                "edir_cand_other": {"relevance": "irrelevant", "observations": {}},
                "ed_tgt": {"relevance": "relevant", "observations": {}},
            },
        },
        {
            "canonical_query_key": "pp|q1", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {
                "pinpoint_cand_0": {"relevance": "irrelevant", "observations": {"F01": {"status": "absent", "inclusive_status": "absent", "reconciliation": "stable_agree"}}},
                "pp_tgt": {"relevance": "relevant", "observations": {}},
            },
        },
        {
            "canonical_query_key": "fiq|q1", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {
                "fashioniq_cand_0": {"relevance": "irrelevant", "observations": {"F01": {"status": "absent", "inclusive_status": "absent", "reconciliation": "stable_agree"}}},
                "fiq_tgt": {"relevance": "relevant", "observations": {}},
            },
        },
    ]
    rec_p = tmp_path / "codex_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "codex_provenance.json"
    prov_p.write_text(json.dumps({"summary": {"n_queries_assessed": 3}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)
    by_fid = {r["F_id"]: r for r in bundle["master_rows"]}

    # F01: 13 total slots (5 EDIR + 5 PP + 3 FIQ); sprc(1) + PP(5) + FIQ(3) = 9 known, 4 EDIR siblings MUST remain sparse!
    assert by_fid["F01"]["N_assessed"] == 13
    assert by_fid["F01"]["N_known"] == 9
    assert by_fid["F01"]["N_not_flagged_sparse"] == 4
    # EDIR weight = 1/3; sprc is 1/5 of EDIR -> strict burden = (1/3)*(1/5) = 0.0667
    # Missingness upper assumes 4 EDIR sparse slots + 1 present = 5/5 on EDIR -> (1/3)*1.0 = 0.3333
    assert abs(by_fid["F01"]["track2_ai_ht_burden_strict"] - 1.0 / 15.0) < 1e-3
    assert abs(by_fid["F01"]["track2_ai_ht_burden_inclusive"] - 1.0 / 3.0) < 1e-3

    # F24: 13/13 sparse -> strict == 0, explicit_inclusive == 0, Manski upper inclusive == 1.0!
    assert by_fid["F24"]["N_assessed"] == 13
    assert by_fid["F24"]["N_known"] == 0
    assert by_fid["F24"]["N_not_flagged_sparse"] == 13
    assert by_fid["F24"]["track2_ai_ht_burden_strict"] == 0.0
    assert by_fid["F24"]["track2_ai_ht_burden_explicit_inclusive"] == 0.0
    assert by_fid["F24"]["track2_ai_ht_burden_inclusive"] == 1.0
    assert bundle["track2_bands_ident"]["F24"]["max_rank"] > 1
    assert bundle["track2_bands_ident"]["F24"]["min_rank"] == 1


def test_finding2_reconcile_rejects_stale_pass_c_on_instruction_or_image_change(tmp_path: Path):
    # Finding 2: changing instruction ("Turn red" -> "Turn blue") or image bytes MUST reject stale Pass C
    # and invoke Pass C on new Pass A/B disagreement rather than letting old Pass C decide majority.
    from PIL import Image
    from workbench.failure_impact_ranking import CODEX_MODEL_SLUG, CODEX_REASONING_EFFORT
    from workbench.failure_impact_ranking.codex_judge import (
        PROMPT_VERSION,
        sha256_bytes,
        sha256_file,
    )

    ref_p = tmp_path / "ref.jpg"
    c1_p = tmp_path / "c1.jpg"
    Image.new("RGB", (12, 12), color=(20, 20, 20)).save(ref_p)
    Image.new("RGB", (12, 12), color=(255, 0, 0)).save(c1_p)

    qkey = "edir|edir_test_28645_raw|test|77"
    pools_p = tmp_path / "pools.jsonl"
    calls_p = tmp_path / "calls.jsonl"
    rec_p = tmp_path / "reconciled.jsonl"

    def _write_pool(inst: str):
        pools_p.write_text(json.dumps({
            "query_id_blind": "q_0077",
            "canonical_query_key": qkey,
            "dataset": "edir",
            "query_id": "77",
            "ref_id": "ref0",
            "ref_image_path": str(ref_p),
            "instruction_text": inst,
            "candidates": [{"image_id": "c1_img", "image_path": str(c1_p)}],
        }) + "\n", encoding="utf-8")

    def _make_call(p_id: str, inst: str, f03_status: Optional[str]):
        obs_list = (
            []
            if f03_status is None
            else [{"failure_id": "F03", "status": f03_status, "evidence": f"{inst}:{p_id}"}]
        )
        return {
            "ok": True,
            "canonical_query_key": qkey,
            "pass_id": p_id,
            "batch_idx": 0,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "prompt_version": PROMPT_VERSION,
            "instruction_sha256": sha256_bytes(inst.encode("utf-8")),
            "ref_src_sha256": sha256_file(ref_p),
            "candidate_src_sha256s": [sha256_file(c1_p)],
            "blind_to_real": {"c_1": "c1_img"},
            "output": {
                "query_id_blind": "q_0077",
                "pass_id": p_id,
                "instruction_status": "clear",
                "instruction_evidence": "ok",
                "candidates": [{
                    "candidate_id_blind": "c_1",
                    "relevance": "irrelevant",
                    "satisfied_constraints": [],
                    "violated_constraints": ["color"],
                    "uncertain_constraints": [],
                    "observations": obs_list,
                }],
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
        }

    # Phase 1: "Turn red" -> A(present), B(absent), C(present) -> adjudicated_2of3 present
    _write_pool("Turn red")
    calls = [
        _make_call("A", "Turn red", "present"),
        _make_call("B", "Turn red", "absent"),
        _make_call("C", "Turn red", "present"),
    ]
    calls_p.write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")
    reconcile_codex_judgments(pools_p, calls_p, rec_p, require_fingerprints=True)
    r1 = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert r1["candidates"]["c1_img"]["observations"]["F03"]["status"] == "present"
    assert r1["candidates"]["c1_img"]["observations"]["F03"]["reconciliation"] == "adjudicated_2of3"

    # Phase 2: change instruction to "Turn blue" (keep stale red A/B/C in calls_p), run new A(absent) & B(not flagged)
    _write_pool("Turn blue")
    calls.extend([
        _make_call("A", "Turn blue", "absent"),
        _make_call("B", "Turn blue", None),
    ])
    calls_p.write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")

    invoked_c = []

    def _fake_run_c(pairs):
        invoked_c.extend(pairs)
        calls.append(_make_call("C", "Turn blue", "absent"))
        calls_p.write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")

    # Without callback: stale red C(present) MUST be rejected -> only A(absent) & B(empty) -> unresolved_or_single_pass, NOT present!
    sum_no_cb = reconcile_codex_judgments(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert sum_no_cb["rejected_stale_or_mismatch_calls"] == 3
    r_no_cb = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert r_no_cb["candidates"]["c1_img"]["observations"]["F03"]["reconciliation"] == "unresolved_or_single_pass"

    # With callback: Pass C MUST be invoked for ("Turn blue") and adjudicate F03=absent (adjudicated_2of3)!
    sum_cb = reconcile_codex_judgments(pools_p, calls_p, rec_p, run_pass_c_fn=_fake_run_c, require_fingerprints=True)
    assert invoked_c == [(qkey, 0)]
    assert sum_cb["rejected_stale_or_mismatch_calls"] == 3
    r2 = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert r2["candidates"]["c1_img"]["observations"]["F03"]["status"] == "absent"
    assert r2["candidates"]["c1_img"]["observations"]["F03"]["reconciliation"] == "adjudicated_2of3"

    # Phase 3: change image bytes of c1.jpg without changing instruction -> all "Turn blue" A/B/C rejected!
    Image.new("RGB", (12, 12), color=(0, 0, 255)).save(c1_p)
    sum_img_chg = reconcile_codex_judgments(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert sum_img_chg["rejected_stale_or_mismatch_calls"] == 6
    r3 = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert r3["judge_status"] == "missing_judge_output"


def test_finding3_pinpoint_noref_uses_top1_id_noref_never_raw_fallback(tmp_path: Path, monkeypatch):
    # Finding 3: PinPoint noref subgroups & sensitivity MUST use top1_id_noref strictly (never raw top1_id),
    # and missing noref candidates must increment N_missing_candidate instead of borrowing raw observations.
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    for r in qms:
        if r["dataset"] == "pinpoint":
            if r["model_id"] == "sprc":
                # sprc hits under raw (top1 = ref img_ref -> absent), misses under noref (top1_noref = img_nr_bad -> present!)
                r["hit_at_1_raw"] = 1
                r["top1_id"] = "img_ref"
                r["hit_at_1_noref"] = 0
                r["top1_id_noref"] = "img_nr_bad"
            elif r["model_id"] == "conesep":
                # conesep misses under raw (img_raw_bad -> F03=present) AND misses under noref with unjudged candidate!
                r["hit_at_1_raw"] = 0
                r["top1_id"] = "img_raw_bad"
                r["hit_at_1_noref"] = 0
                r["top1_id_noref"] = "img_nr_missing"
            else:
                r["hit_at_1_raw"] = 1
                r["top1_id"] = "img_ref"
                r["hit_at_1_noref"] = 1
                r["top1_id_noref"] = "img_ref"
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in qms:
            fh.write(json.dumps(r) + "\n")

    pools = [
        {
            "canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0",
            "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 1003.0,
            "candidates": [{"image_id": "edir_cand_0"}],
        },
        {
            "canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0",
            "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0,
            "candidates": [{"image_id": "img_ref"}, {"image_id": "img_raw_bad"}, {"image_id": "img_nr_bad"}],
        },
        {
            "canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0",
            "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "representative_prob", "weight": 6016.0,
            "candidates": [{"image_id": "fashioniq_cand_0"}],
        },
    ]
    # Note: for EDIR above qms use f"edir_cand_{mk}" unless unified; unify EDIR cands to edir_cand_0
    for r in qms:
        if r["dataset"] == "edir":
            r["top1_id"] = "edir_cand_0"
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in qms:
            fh.write(json.dumps(r) + "\n")

    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["edir_cand_0"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["img_ref"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fashioniq_cand_0"]},
    }), encoding="utf-8")

    reconciled = [
        {"canonical_query_key": "ed|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"edir_cand_0": {"relevance": "irrelevant", "observations": {}}}},
        {
            "canonical_query_key": "pp|q1", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {
                "img_ref": {"relevance": "relevant", "observations": {"F03": {"status": "absent", "inclusive_status": "absent", "reconciliation": "stable_agree"}}},
                "img_raw_bad": {"relevance": "irrelevant", "observations": {"F03": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}},
                "img_nr_bad": {"relevance": "irrelevant", "observations": {"F03": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}},
            },
        },
        {"canonical_query_key": "fiq|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"fashioniq_cand_0": {"relevance": "irrelevant", "observations": {}}}},
    ]
    rec_p = tmp_path / "codex_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "codex_provenance.json"
    prov_p.write_text(json.dumps({"summary": {"n_queries_assessed": 3}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)
    cells = {
        (c["protocol_version"], c["model_id"], c["F_id"]): c
        for c in bundle["ai_per_model_cells"]
    }

    sprc_raw = cells[("pinpoint_corpus_full_raw", "sprc", "F03")]
    sprc_nr = cells[("pinpoint_corpus_full_noref", "sprc", "F03")]
    assert sprc_raw["metric_name"] == "AI@Hit1_raw"
    assert sprc_raw["error_and_manifested_count"] == 0
    assert sprc_nr["metric_name"] == "AI@Hit1_noref"
    assert sprc_nr["error_and_manifested_count"] == 1
    assert sprc_nr["N_missing_candidate"] == 0

    cone_raw = cells[("pinpoint_corpus_full_raw", "conesep", "F03")]
    cone_nr = cells[("pinpoint_corpus_full_noref", "conesep", "F03")]
    assert cone_raw["error_and_manifested_count"] == 1
    # Unjudged top1_id_noref MUST NOT borrow img_raw_bad's F03=present!
    assert cone_nr["metric_name"] == "AI@Hit1_noref"
    assert cone_nr["N_missing_candidate"] == 1
    assert cone_nr["error_and_manifested_count"] == 0


def test_a1_manifestation_separated_from_error_hit_present_and_resolved_negatives(tmp_path: Path, monkeypatch):
    # A1: hit with AI present => prevalence=1, burden=0, metric_inside_manifested=1.0;
    # unknown/not_flagged NEVER enters negative control metric_outside_manifested; denom=0 returns None.
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    # Add a 2nd EDIR query with unequal weight so we test both hit+present and miss+absent/not_flagged
    cqs_existing = read_jsonl_gz(tmp_path / "canonical_queries.jsonl.gz")
    cqs_existing.append({
        "canonical_query_key": "ed|q2", "dataset": "edir", "query_id": "ed2", "group_id": "g_ed2",
        "query_category": "", "instruction_text": "ed2 inst", "ref_id": "ed_ref2", "ref_image_path": "/tmp/ed_ref2.jpg",
    })
    with gzip.open(tmp_path / "canonical_queries.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in cqs_existing:
            fh.write(json.dumps(row) + "\n")

    for r in qms:
        if r["dataset"] == "edir":
            r["top1_id"] = "ed_hit_present"
            r["hit_at_1_raw"] = 1  # HIT, yet AI marks F04=present!
            r["hit_at_10_raw"] = 1
    for mk in MODEL_FAMILIES:
        qms.append({
            "canonical_key": f"ed|q2|{mk}", "canonical_query_key": "ed|q2", "dataset": "edir",
            "protocol_version": "edir_test_28645_raw", "model_id": mk,
            "hit_at_1_raw": 0, "hit_at_1_noref": 0, "hit_at_10_raw": 0, "hit_at_10_noref": 0,
            "ap_at_10_raw": 0.0, "ap_at_10_noref": 0.0,
            "top1_id": "ed_miss_sparse" if mk == "sprc" else "ed_miss_absent",
            "top1_id_noref": None, "group_id": "g_ed2", "ref_copy_at_1": 0, "scene_at_1": 0,
            "fws_hit_at_1": True, "m_fus": 0.1, "m_img": 0.1, "m_txt": 0.1, "rank_adddev": 1,
            "f29_fus_worse_than_adddev": False, "f29_cond_i_pos_t_pos_f_neg": False,
        })
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in qms:
            fh.write(json.dumps(row) + "\n")

    pools = [
        {
            "canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0",
            "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 250.0,
            "candidates": [{"image_id": "ed_hit_present"}],
        },
        {
            "canonical_query_key": "ed|q2", "query_id_blind": "q_0004", "dataset": "edir", "stratum_id": "s1",
            "query_id": "ed2", "group_id": "g_ed2", "sample_design": "representative_prob", "weight": 753.0,
            "candidates": [{"image_id": "ed_miss_sparse"}, {"image_id": "ed_miss_absent"}],
        },
        {
            "canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0",
            "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0,
            "candidates": [{"image_id": "pinpoint_cand_0"}],
        },
        {
            "canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0",
            "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "representative_prob", "weight": 6016.0,
            "candidates": [{"image_id": "fashioniq_cand_0"}],
        },
    ]
    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["ed_hit_present"]},
        "q_0004": {"canonical_query_key": "ed|q2", "official_target_ids": ["ed_tgt2"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["pp_tgt"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fiq_tgt"]},
    }), encoding="utf-8")
    reconciled = [
        {
            "canonical_query_key": "ed|q1", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {"ed_hit_present": {"relevance": "irrelevant", "observations": {"F04": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}}},
        },
        {
            "canonical_query_key": "ed|q2", "judge_status": "assessed", "query_failure_status": {},
            "candidates": {
                "ed_miss_sparse": {"relevance": "irrelevant", "observations": {}},  # not_flagged!
                "ed_miss_absent": {"relevance": "irrelevant", "observations": {"F04": {"status": "absent", "inclusive_status": "absent", "reconciliation": "stable_agree"}}},
            },
        },
        {"canonical_query_key": "pp|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"pinpoint_cand_0": {"relevance": "irrelevant", "observations": {}}}},
        {"canonical_query_key": "fiq|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"fashioniq_cand_0": {"relevance": "irrelevant", "observations": {}}}},
    ]
    rec_p = tmp_path / "codex_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "codex_provenance.json"
    prov_p.write_text(json.dumps({"summary": {"n_queries_assessed": 4}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)
    cells = {(c["dataset"], c["model_id"], c["F_id"]): c for c in bundle["ai_per_model_cells"]}

    # sprc on EDIR F04: q1 is HIT + F04=present (weight=250/1003), q2 is MISS + not_flagged!
    # Therefore: manifested_count==1, error_and_manifested_count==0, prevalence > 0, burden == 0,
    # metric_inside_manifested == 1.0 (NOT 0.0!), and metric_outside_manifested is None (not_flagged NOT used as negative control!)
    c_sprc = cells[("edir", "sprc", "F04")]
    assert c_sprc["manifested_count"] == 1
    assert c_sprc["error_and_manifested_count"] == 0
    assert abs(c_sprc["prevalence_on_total"] - 250.0 / 1003.0) < 1e-4
    assert abs(c_sprc["prevalence_on_applicable_known"] - 1.0) < 1e-6
    assert abs(c_sprc["prevalence_on_applicable"] - 1.0) < 1e-6
    assert c_sprc["observed_burden"] == 0.0
    assert c_sprc["metric_inside_manifested"] == 1.0
    assert c_sprc["metric_outside_manifested"] is None
    assert c_sprc["p_error_given_manifested"] == 0.0

    # conesep on EDIR F04: q1 (w=250) present, q2 (w=753) explicit absent ->
    # metric_outside_manifested == 0.0 AND HT-weighted prevalence_on_applicable_known == 250/1003 (NOT raw 0.5!)
    c_cone = cells[("edir", "conesep", "F04")]
    assert c_cone["manifested_count"] == 1
    assert c_cone["metric_inside_manifested"] == 1.0
    assert c_cone["metric_outside_manifested"] == 0.0
    assert c_cone["n_applicable_known"] == 2
    assert abs(c_cone["prevalence_on_applicable_known"] - (250.0 / 1003.0)) < 1e-6
    assert abs(c_cone["prevalence_on_applicable"] - (250.0 / 1003.0)) < 1e-6

    # R2: Cohort-wide ht_prevalence_on_applicable_known uses HT slot weights:
    # q1 (w=250, 5/5 present) vs q2 (w=753, 4/5 absent, 1/5 unresolved) -> 250 / (250 + 753 * 4/5) = 29.3290% (NOT raw 5/9 = 55.56%!)
    expected_ht_app = 250.0 / (250.0 + 753.0 * (4.0 / 5.0))
    assert abs(bundle["ai_rep_summary"]["F04"]["ht_prevalence_on_applicable_known"] - expected_ht_app) < 1e-6

    # F24 has 0 manifested slots -> raw_p_error_given_manifested & ht_p_error_given_manifested MUST be None (never 0/1!)
    assert bundle["ai_rep_summary"]["F24"]["raw_p_error_given_manifested"] is None
    assert bundle["ai_rep_summary"]["F24"]["ht_p_error_given_manifested"] is None


def test_a2_cooccurrence_slot_level_unresolved_na_and_f29_both_branches(tmp_path: Path, monkeypatch):
    # A2: not_flagged is NEVER treated as False; F29 checks both adddev & F-|I+&T+ branches and None when rank_adddev is None;
    # unique_confirmed_all_others_resolved == 0 when sibling failures are unresolved.
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    for r in qms:
        if r["dataset"] == "edir":
            r["top1_id"] = "edir_cand_0"
            # F29 ONLY via second branch f29_cond_i_pos_t_pos_f_neg=True (f29_fus_worse_than_adddev=False)!
            r["f29_fus_worse_than_adddev"] = False
            r["f29_cond_i_pos_t_pos_f_neg"] = True
        elif r["dataset"] == "fashioniq":
            # Missing decomposition on FIQ -> rank_adddev=None MUST become unresolved None (not False!)
            r["rank_adddev"] = None
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in qms:
            fh.write(json.dumps(row) + "\n")

    pools = [
        {"canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0", "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 1003.0, "candidates": [{"image_id": "edir_cand_0"}]},
        {"canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0", "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0, "candidates": [{"image_id": "pinpoint_cand_0"}]},
        {"canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0", "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "representative_prob", "weight": 6016.0, "candidates": [{"image_id": "fashioniq_cand_0"}]},
    ]
    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["ed_tgt"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["pp_tgt"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fiq_tgt"]},
    }), encoding="utf-8")
    reconciled = [
        {"canonical_query_key": "ed|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"edir_cand_0": {"relevance": "irrelevant", "observations": {"F03": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}}}},
        {"canonical_query_key": "pp|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"pinpoint_cand_0": {"relevance": "irrelevant", "observations": {}}}},
        {"canonical_query_key": "fiq|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"fashioniq_cand_0": {"relevance": "irrelevant", "observations": {}}}},
    ]
    rec_p = tmp_path / "codex_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "codex_provenance.json"
    prov_p.write_text(json.dumps({"summary": {"n_queries_assessed": 3}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)
    co = bundle["cooccur_matrix"]

    # F24 is not_flagged everywhere -> MUST have n_both_assessed==0 and jaccard is None (NEVER inferring negative!)
    assert co["F24"]["F24"]["n_both_assessed"] == 0
    assert co["F24"]["F24"]["jaccard"] is None

    # F29: 5 EDIR + 5 PP assessed (3 FIQ rank_adddev=None excluded!), and 5 EDIR slots positive via 2nd branch -> co-occurs with F03 on all 5 EDIR slots!
    assert co["F29"]["F29"]["n_both_assessed"] == 10
    assert co["F29"]["F29"]["n_cooccur"] == 5
    assert co["F03"]["F29"]["n_cooccur"] == 5
    assert co["F03"]["F29"]["jaccard"] == 1.0

    # F19 is query-level -> excluded from slot-level matrix (n_both_assessed == 0)
    assert co["F19"]["F19"]["n_both_assessed"] == 0

    # Unique confirmed must be 0 when other failures are unresolved
    assert bundle["unique_within_assessed"]["F03"]["unique_confirmed_all_others_resolved"] == 0


def test_a3_strict_pass_abc_cache_order_batch_missing_file_and_replay_mutations(tmp_path: Path):
    # A3: 10 distinct corruptions MUST each be detected by run_verification / verify_call_record_against_pool_detailed.
    import csv as _csv
    from PIL import Image
    from workbench.failure_impact_ranking import CODEX_MODEL_SLUG, CODEX_REASONING_EFFORT
    from workbench.failure_impact_ranking.codex_judge import (
        PROMPT_VERSION,
        build_expected_pass_specs,
        sha256_file,
        verify_call_record_against_pool_detailed,
    )
    from workbench.failure_impact_ranking.verify import run_verification

    art = tmp_path / "art"
    doc = tmp_path / "doc"
    (art / "codex_judge").mkdir(parents=True)
    for sub in ("tables", "charts", "evidence_cards"):
        (doc / sub).mkdir(parents=True)

    rows = []
    for fid in ALL_29_FIDS:
        (doc / "evidence_cards" / f"{fid}.md").write_text("# card\n", encoding="utf-8")
        rows.append({
            "F_id": fid, "N_total": 100, "N_applicable": 100, "N_assessed": 100,
            "N_known": 100, "N_not_flagged_sparse": 0, "N_uncertain": 0,
            "primary_track": "track_2_ai_representative_weighted",
            "rank_band": "NA_annotation_unit" if fid == "F19" else "1",
        })
    (doc / "failure_impact_ranking.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    with (doc / "failure_impact_ranking.csv").open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (doc / "related_work_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=["F_id"])
        w.writeheader()
        for fid in ALL_29_FIDS:
            w.writerow({"F_id": fid})
    (doc / "related_work_matrix.md").write_text("# rw\n", encoding="utf-8")
    (doc / "index.html").write_text("<html></html>", encoding="utf-8")
    (doc / "REPORT_FULL29.vi.md").write_text("# rep\n", encoding="utf-8")
    for rel in (
        "tables/per_dataset_metrics.csv", "tables/per_family_and_strong_cohort.csv",
        "tables/cooccurrence_matrix.csv", "tables/unique_observed_within_assessed.csv",
        "tables/official_vs_ai_diagnostic.csv", "tables/sensitivity_and_bounds.csv",
        "charts/observed_burden_ci_ai_weighted.svg", "charts/model_x_failure_heatmap.svg",
        "charts/cooccurrence_jaccard_heatmap.svg",
    ):
        (doc / rel).write_text("x\n", encoding="utf-8")
    (doc / "charts/observed_burden_ci_deterministic.svg").write_text("Scope A Scope B Scope C Scope D", encoding="utf-8")
    (doc / "tables/per_model_metrics.csv").write_text(
        f"F_id,label_source,protocol_version,metric_name\nF01,{LABEL_SOURCE_CODEX},pinpoint_corpus_full_noref,AI@Hit1_noref\n",
        encoding="utf-8",
    )
    (doc / "codex_provenance.json").write_text(json.dumps({
        "human_verified": False, "label_source": LABEL_SOURCE_CODEX,
        "judge_requested": "codex 6.1-sol-high", "model_slug_requested": "gpt-6.1-sol",
        "reasoning_effort_requested": "high", "summary": {"n_queries_assessed": 1},
    }), encoding="utf-8")
    (art / "sampling_manifest.json").write_text(json.dumps({"total_unique_queries": 1}), encoding="utf-8")

    ref_p, a_p, b_p = tmp_path / "ref.jpg", tmp_path / "img_a.jpg", tmp_path / "img_b.jpg"
    Image.new("RGB", (8, 8), color=(11, 22, 33)).save(ref_p)
    Image.new("RGB", (8, 8), color=(44, 55, 66)).save(a_p)
    Image.new("RGB", (8, 8), color=(77, 88, 99)).save(b_p)
    path_by_id = {"img_a": a_p, "img_b": b_p}

    base_pool = {
        "canonical_query_key": "q1", "query_id_blind": "q_0001", "dataset": "edir", "query_id": "1",
        "instruction_text": "Make blue", "ref_image_path": str(ref_p),
        "candidates": [{"image_id": "img_a", "image_path": str(a_p)}, {"image_id": "img_b", "image_path": str(b_p)}],
        "model_top1_covered": {"sprc": True}, "model_top1_noref_covered": {"sprc": True},
    }
    specs = build_expected_pass_specs(base_pool, passes=("A", "B", "C"))

    def _mk_call(p_id: str, rel_a: str = "relevant", rel_b: str = "irrelevant"):
        sp = specs[(p_id, 0)]
        b2r = sp["blind_to_real"]
        rmap = {"img_a": rel_a, "img_b": rel_b}
        return {
            "ok": True, "canonical_query_key": "q1", "pass_id": p_id, "batch_idx": 0,
            "model_slug_requested": CODEX_MODEL_SLUG, "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "prompt_version": PROMPT_VERSION, "instruction_sha256": sp["expected_instruction_sha256"],
            "ref_src_sha256": sha256_file(ref_p),
            "candidate_src_sha256s": [sha256_file(path_by_id[rid]) for rid in sp["ordered_candidate_ids"]],
            "prompt_sha256": sp["expected_prompt_sha256"], "blind_to_real": dict(b2r),
            "output": {
                "query_id_blind": "q_0001", "pass_id": p_id, "instruction_status": "clear", "instruction_evidence": "ok",
                "candidates": [
                    {"candidate_id_blind": cb, "relevance": rmap[b2r[cb]], "satisfied_constraints": [], "violated_constraints": [], "uncertain_constraints": [], "observations": []}
                    for cb in sp["candidate_ids_blind"]
                ],
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
        }

    def _write_state(pool_obj, calls_list, rec_override=None):
        (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_obj) + "\n" if pool_obj else "", encoding="utf-8")
        (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls_list) + "\n", encoding="utf-8")
        if rec_override is None and pool_obj:
            reconcile_codex_judgments(art / "blind_query_pools.jsonl", art / "codex_judge/codex_calls.jsonl", art / "codex_judge/codex_reconciled.jsonl", require_fingerprints=True)
        elif rec_override is not None:
            (art / "codex_judge/codex_reconciled.jsonl").write_text(rec_override, encoding="utf-8")

    # Baseline valid fixture MUST pass with 0 errors
    good_calls = [_mk_call("A"), _mk_call("B")]
    _write_state(base_pool, good_calls)
    valid_rec_txt = (art / "codex_judge/codex_reconciled.jsonl").read_text(encoding="utf-8")
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] == 0

    # Mutation 1: delete 1 candidate from Pass B output while keeping blind_to_real
    m1 = json.loads(json.dumps(good_calls))
    m1[1]["output"]["candidates"] = m1[1]["output"]["candidates"][:1]
    _write_state(base_pool, m1, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0

    # Mutation 2: delete ALL Pass B output candidates while keeping blind_to_real
    m2 = json.loads(json.dumps(good_calls))
    m2[1]["output"]["candidates"] = []
    _write_state(base_pool, m2, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0

    # Mutation 3: tamper prompt_sha256 on v2 record
    m3 = json.loads(json.dumps(good_calls))
    m3[0]["prompt_sha256"] = "f" * 64
    _write_state(base_pool, m3, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0

    # Mutation 4: tamper ref_src_sha256 AND delete img_b.jpg simultaneously -> MUST STILL catch ref mismatch & missing file!
    m4 = json.loads(json.dumps(good_calls))
    m4[0]["ref_src_sha256"] = "e" * 64
    b_backup = b_p.read_bytes()
    b_p.unlink()
    ok4, reason4, _ = verify_call_record_against_pool_detailed(m4[0], base_pool, {}, {}, tmp_path, require_fingerprints=True)
    assert not ok4 and reason4 == "ref_src_sha256_mismatch"
    ok4_miss, reason4_miss, _ = verify_call_record_against_pool_detailed(good_calls[0], base_pool, {}, {}, tmp_path, require_fingerprints=True)
    assert not ok4_miss and "missing_source_image_files" in reason4_miss
    b_p.write_bytes(b_backup)

    # Mutation 5: swap image order in blind_to_real (contradicting deterministic pass order)
    m5 = json.loads(json.dumps(good_calls))
    b2r_swapped = {"c_1": m5[0]["blind_to_real"]["c_2"], "c_2": m5[0]["blind_to_real"]["c_1"]}
    m5[0]["blind_to_real"] = b2r_swapped
    _write_state(base_pool, m5, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0

    # Mutation 6: split candidate_batches into 2 batches while keeping old single-batch Pass C -> old C invalidated!
    disagree_calls = [_mk_call("A", rel_a="relevant"), _mk_call("B", rel_a="irrelevant"), _mk_call("C", rel_a="relevant")]
    split_pool = dict(base_pool, candidate_batches=[["img_a"], ["img_b"]])
    ok6, reason6, _ = verify_call_record_against_pool_detailed(disagree_calls[2], split_pool, {}, {}, tmp_path, require_fingerprints=True)
    assert not ok6 and "batch_partition_or_order_mismatch" in reason6

    # Mutation 7: missing required Pass C when Pass A and Pass B disagree
    _write_state(base_pool, [_mk_call("A", rel_a="relevant"), _mk_call("B", rel_a="irrelevant")])
    rep7 = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep7["total_errors"] > 0 and any("Missing required Pass C" in e for e in rep7["errors"])

    # Mutation 8: duplicate candidate_id_blind in output["candidates"]
    m8 = json.loads(json.dumps(good_calls))
    m8[0]["output"]["candidates"][1]["candidate_id_blind"] = m8[0]["output"]["candidates"][0]["candidate_id_blind"]
    _write_state(base_pool, m8, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0

    # Mutation 9: post-reconcile manual edit to merged relevance in codex_reconciled.jsonl -> replay catches it!
    tampered_rec = json.loads(valid_rec_txt.splitlines()[0])
    tampered_rec["candidates"]["img_a"]["relevance"] = "irrelevant"
    _write_state(base_pool, good_calls, json.dumps(tampered_rec) + "\n")
    rep9 = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep9["total_errors"] > 0 and any("Raw replay mismatch" in e for e in rep9["errors"])

    # Mutation 10: empty pool + CSV/JSON parity tamper
    _write_state(None, good_calls, valid_rec_txt)
    assert run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)["total_errors"] > 0
    _write_state(base_pool, good_calls, valid_rec_txt)
    rows_tampered = json.loads(json.dumps(rows))
    rows_tampered[0]["N_known"] = 50
    (doc / "failure_impact_ranking.json").write_text(json.dumps({"rows": rows_tampered}), encoding="utf-8")
    rep10 = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep10["total_errors"] > 0 and any("CSV/JSON parity mismatch" in e for e in rep10["errors"])


def test_a4_track3_evidence_driven_empty_and_value_mutation():
    # A4: Track 3 must compute dynamically from evidence JSONs (empty -> NA/missing_evidence; mutated value -> changed output).
    from workbench.failure_impact_ranking.metrics_and_ranking import (
        _load_v4_evidence_exports,
        _summarize_track3_v4_evidence,
    )

    t3_empty = _summarize_track3_v4_evidence({})
    assert len(t3_empty) == 9
    for fid, entry in t3_empty.items():
        assert entry["evidence_status"] == "missing_evidence", fid
        assert entry["effect_value"] is None, fid
        assert entry["evaluated_models"] is None, fid
        assert "NA" in entry["summary_str"], fid

    v4_real = _load_v4_evidence_exports()
    t3_real = _summarize_track3_v4_evidence(v4_real)
    assert t3_real != t3_empty
    # Verify real E03 includes clvcnet (~1.95%) and F17 matches PP raw (58.91%) vs PP noref (62.09%)
    assert "clvcnet" in t3_real["F15"]["summary_str"] and "1.95%" in t3_real["F15"]["summary_str"]
    assert "PP raw AUROC=0.6598 / FAR@TPR80=58.91%" in t3_real["F17"]["summary_str"]
    assert "PP noref AUROC=0.6367 / FAR@TPR80=62.09%" in t3_real["F17"]["summary_str"]

    # Mutate one value in E03 and delete F17 in a copy -> output MUST change dynamically!
    v4_mut = json.loads(json.dumps({k: v for k, v in v4_real.items() if k != "_source_meta"}))
    v4_mut["e03_rarity_nesting.json"]["strata"]["clvcnet"]["known_pos_gt5"]["mean"] = 0.005
    v4_mut.pop("f17_dev_calibrated_detector.json", None)
    t3_mut = _summarize_track3_v4_evidence(v4_mut)
    assert "0.50%" in t3_mut["F15"]["summary_str"]
    assert t3_mut["F17"]["evidence_status"] == "missing_evidence"


def test_a5_f19_query_count_and_diag120_slot_vs_query_bounds(tmp_path: Path, monkeypatch):
    # A5: diag-120 burden must stay in [0, 1] (slot/slot and query/query, NEVER slot/query > 1.0!);
    # F19 raw_flagged_queries counts queries (<= N_assessed), never slots.
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    for r in qms:
        if r["dataset"] == "edir":
            r["top1_id"] = "edir_cand_0"
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in qms:
            fh.write(json.dumps(row) + "\n")

    # Make fiq|q1 diagnostic_purposive where all 3 FIQ models miss AND manifest F03=present
    pools = [
        {"canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0", "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 1003.0, "candidates": [{"image_id": "edir_cand_0"}, {"image_id": "ed_tgt"}]},
        {"canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0", "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0, "candidates": [{"image_id": "pinpoint_cand_0"}, {"image_id": "pp_tgt"}]},
        {"canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0", "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "diagnostic_purposive", "weight": 1.0, "candidates": [{"image_id": "fashioniq_cand_0"}]},
    ]
    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["ed_tgt"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["pp_tgt"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fiq_tgt"]},
    }), encoding="utf-8")
    reconciled = [
        {"canonical_query_key": "ed|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"edir_cand_0": {"relevance": "relevant", "observations": {}}, "ed_tgt": {"relevance": "relevant", "observations": {}}}},
        {"canonical_query_key": "pp|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"pinpoint_cand_0": {"relevance": "irrelevant", "observations": {}}, "pp_tgt": {"relevance": "relevant", "observations": {}}}},
        {"canonical_query_key": "fiq|q1", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"fashioniq_cand_0": {"relevance": "irrelevant", "observations": {"F03": {"status": "present", "inclusive_status": "present", "reconciliation": "stable_agree"}}}}},
    ]
    rec_p = tmp_path / "codex_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "codex_provenance.json"
    prov_p.write_text(json.dumps({"summary": {"n_queries_assessed": 3}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)

    # All 3 FIQ models wrong + F03=present on 1 diag query -> slot burden = 3/3 = 1.0, query rate = 1/1 = 1.0 (NEVER 3.0!)
    d_f03 = bundle["ai_diag_summary"]["F03"]
    assert d_f03["in_cohort_slot_burden_strict"] == 1.0
    assert d_f03["in_cohort_burden_strict"] == 1.0
    assert d_f03["in_cohort_query_rate_strict"] == 1.0
    assert 0.0 <= d_f03["in_cohort_burden_strict"] <= 1.0

    # F19 on rep: 1 flagged query (ed|q1 has non-target edir_cand_0 rated relevant), 5 miss slots -> raw_flagged_queries == 1!
    assert bundle["ai_rep_summary"]["F19"]["raw_flagged_queries"] == 1
    assert bundle["ai_rep_summary"]["F19"]["N_assessed"] == 2
    by_fid = {r["F_id"]: r for r in bundle["master_rows"]}
    assert by_fid["F19"]["error_and_manifested_count"] == 1


def test_a6_a7_tie_ranking_track2_19_and_separated_breadth():
    # A6: standard competition ranking on ties (never breaking ties by F_id)
    tied_items = [
        {"F_id": "F04", "score": 0.20, "ci_low": 0.15, "ci_high": 0.25},
        {"F_id": "F02", "score": 0.20, "ci_low": 0.15, "ci_high": 0.25},
        {"F_id": "F07", "score": 0.10, "ci_low": 0.05, "ci_high": 0.12},
    ]
    bands = compute_rank_uncertainty_bands(tied_items)
    assert bands["F02"]["point_rank"] == 1 and bands["F02"]["is_tied"] is True
    assert bands["F04"]["point_rank"] == 1 and bands["F04"]["is_tied"] is True
    assert bands["F07"]["point_rank"] == 3 and bands["F07"]["is_tied"] is False


def test_dense_judge_schema_reconcile_cache_and_replay(tmp_path: Path):
    # Phase B dense judge: balanced batching, 19-code schema validation, Pass A/B/C reconciliation
    # (never coercing missing Pass C into a valid label), batch policy invalidation, and replay tamper check.
    from PIL import Image
    from workbench.failure_impact_ranking import CODEX_MODEL_SLUG, CODEX_REASONING_EFFORT
    from workbench.failure_impact_ranking.codex_judge import sha256_file
    from workbench.failure_impact_ranking.dense_judge import (
        DENSE_19_FIDS,
        DENSE_ANNOTATION_MODE,
        DENSE_OUTPUT_SCHEMA,
        DENSE_PROMPT_VERSION,
        batch_policy_name,
        build_dense_batches,
        build_dense_expected_pass_specs,
        reconcile_dense_judgments,
        replay_and_compare_dense,
        validate_dense_output,
        verify_dense_call_record_against_pool,
    )

    # Balanced batching: n=3..9 with max_batch_size=5 -> ZERO single-candidate batches!
    for n in range(3, 10):
        batches = build_dense_batches([{"image_id": f"c{i}"} for i in range(n)], max_batch_size=5)
        assert sum(len(b) for b in batches) == n
        assert all(2 <= len(b) <= 5 for b in batches), f"n={n}: {[len(b) for b in batches]}"

    # Create 3 real tiny images
    ref_p, a_p, b_p, c_p = (
        tmp_path / "ref.jpg",
        tmp_path / "img_a.jpg",
        tmp_path / "img_b.jpg",
        tmp_path / "img_c.jpg",
    )
    for idx, p in enumerate((ref_p, a_p, b_p, c_p)):
        Image.new("RGB", (8, 8), color=(20 * idx, 40 * idx, 60 * idx)).save(p)
    path_by_id = {"img_a": a_p, "img_b": b_p, "img_c": c_p}

    pool = {
        "canonical_query_key": "edir|q1",
        "query_id_blind": "q_0001",
        "dataset": "edir",
        "query_id": "q1",
        "sample_design": "representative_prob",
        "instruction_text": "Make it blue without stripes",
        "ref_id": "ref1",
        "ref_image_path": str(ref_p),
        "candidates": [
            {"image_id": "img_a", "image_path": str(a_p)},
            {"image_id": "img_b", "image_path": str(b_p)},
            {"image_id": "img_c", "image_path": str(c_p)},
        ],
    }
    specs = build_dense_expected_pass_specs(pool, passes=("A", "B", "C"), max_batch_size=5)
    # Pass B MUST be exact reverse of Pass A, Pass C MUST differ from both A and B on len>=3
    assert specs[("B", 0)]["ordered_candidate_ids"] == list(reversed(specs[("A", 0)]["ordered_candidate_ids"]))
    assert specs[("C", 0)]["ordered_candidate_ids"] != specs[("A", 0)]["ordered_candidate_ids"]
    assert specs[("C", 0)]["ordered_candidate_ids"] != specs[("B", 0)]["ordered_candidate_ids"]

    schema_p = tmp_path / "dense_output_schema.json"
    schema_p.write_text(json.dumps(DENSE_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
    schema_sha = sha256_file(schema_p)

    def _base_statuses(overrides: dict | None = None) -> dict:
        st = {fid: "not_applicable" for fid in DENSE_19_FIDS}
        st["F01"] = "absent"
        st["F02"] = "absent"
        if overrides:
            st.update(overrides)
        return st

    def _mk_dense_call(p_id: str, cand_overrides: dict[str, dict]):
        sp = specs[(p_id, 0)]
        b2r = sp["blind_to_real"]
        c_outs = []
        for cb in sp["candidate_ids_blind"]:
            rid = b2r[cb]
            ov = cand_overrides.get(rid, {})
            sts = _base_statuses(ov.get("statuses"))
            evs = [
                {"failure_id": fid, "evidence": f"{fid} observed on {rid}"}
                for fid in DENSE_19_FIDS
                if sts[fid] in ("present", "uncertain")
            ]
            c_outs.append({
                "candidate_id_blind": cb,
                "relevance": ov.get("relevance", "irrelevant"),
                "satisfied_constraints": [],
                "violated_constraints": [],
                "uncertain_constraints": [],
                "statuses": sts,
                "evidences": evs,
            })
        return {
            "ok": True,
            "annotation_mode": DENSE_ANNOTATION_MODE,
            "batch_policy": batch_policy_name(5),
            "max_batch_size": 5,
            "canonical_query_key": "edir|q1",
            "pass_id": p_id,
            "batch_idx": 0,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "prompt_version": DENSE_PROMPT_VERSION,
            "schema_sha256": schema_sha,
            "instruction_sha256": sp["expected_instruction_sha256"],
            "prompt_sha256": sp["expected_prompt_sha256"],
            "ref_src_sha256": sha256_file(ref_p),
            "candidate_src_sha256s": [sha256_file(path_by_id[rid]) for rid in sp["ordered_candidate_ids"]],
            "blind_to_real": dict(b2r),
            "output": {
                "query_id_blind": "q_0001",
                "pass_id": p_id,
                "instruction_status": "clear",
                "instruction_evidence": "Clear negation and color edit",
                "instruction_applicability_basis": "Negation (F01) and edit change (F02) apply.",
                "candidates": c_outs,
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
        }

    # Schema validator rejects missing 19th code or missing evidence for present
    bad_payload = json.loads(json.dumps(_mk_dense_call("A", {"img_a": {"statuses": {"F01": "present"}}})["output"]))
    bad_payload["candidates"][0]["evidences"] = []
    ok_b, errs_b = validate_dense_output(bad_payload, "q_0001", "A", ["c_1", "c_2", "c_3"])
    assert not ok_b and any("missing required evidence" in e for e in errs_b)

    # Disagreement on img_a: F01 (A=present, B=absent -> needs C), F02 (A=present, B=absent, C=uncertain -> 3-way tie -> uncertain)
    rec_a = _mk_dense_call("A", {"img_a": {"statuses": {"F01": "present", "F02": "present"}}})
    rec_b = _mk_dense_call("B", {"img_a": {"statuses": {"F01": "absent", "F02": "absent"}}})
    rec_c = _mk_dense_call("C", {"img_a": {"statuses": {"F01": "present", "F02": "uncertain"}}})

    pools_p = tmp_path / "pools.jsonl"
    pools_p.write_text(json.dumps(pool) + "\n", encoding="utf-8")
    calls_p = tmp_path / "dense_calls.jsonl"
    rec_p = tmp_path / "dense_reconciled.jsonl"

    # Without Pass C -> missing_required_pass_c_count == 1 AND disagreed fields MUST be "missing" (NEVER coerced!)
    calls_p.write_text("\n".join(json.dumps(x) for x in (rec_a, rec_b)) + "\n", encoding="utf-8")
    sum_no_c = reconcile_dense_judgments(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert sum_no_c["missing_required_pass_c_count"] == 1
    assert sum_no_c["n_queries_incomplete"] == 1
    row_no_c = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert row_no_c["candidates"]["img_a"]["observations"]["F01"]["status"] == "missing"
    assert row_no_c["candidates"]["img_a"]["observations"]["F01"]["inclusive_status"] == "missing"

    # With Pass C -> F01=present (2of3), F02=uncertain (3-way tie), F03=not_applicable (stable_agree), 0 missing!
    calls_p.write_text("\n".join(json.dumps(x) for x in (rec_a, rec_b, rec_c)) + "\n", encoding="utf-8")
    sum_with_c = reconcile_dense_judgments(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert sum_with_c["missing_required_pass_c_count"] == 0
    assert sum_with_c["n_queries_incomplete"] == 0
    assert sum_with_c["total_missing_cells"] == 0
    row_ok = json.loads(rec_p.read_text(encoding="utf-8").splitlines()[0])
    assert row_ok["candidates"]["img_a"]["observations"]["F01"]["status"] == "present"
    assert row_ok["candidates"]["img_a"]["observations"]["F01"]["reconciliation"] == "adjudicated_2of3"
    assert row_ok["candidates"]["img_a"]["observations"]["F02"]["status"] == "uncertain"
    assert row_ok["candidates"]["img_a"]["observations"]["F02"]["reconciliation"] == "unresolved_3way_tie"
    assert row_ok["candidates"]["img_a"]["observations"]["F03"]["status"] == "not_applicable"

    # Replay passes cleanly, and catches tampered dense_reconciled.jsonl
    rep_ok = replay_and_compare_dense(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert rep_ok["ok"] is True and not rep_ok["mismatches"]
    row_ok["candidates"]["img_a"]["observations"]["F01"]["status"] = "absent"
    rec_p.write_text(json.dumps(row_ok) + "\n", encoding="utf-8")
    rep_bad = replay_and_compare_dense(pools_p, calls_p, rec_p, require_fingerprints=True)
    assert rep_bad["ok"] is False and rep_bad["mismatches"]

    # Changing batch_policy (max_batch_size=2) invalidates Pass C!
    ok_pol, reason_pol, _ = verify_dense_call_record_against_pool(
        rec_c, pool, {}, {}, tmp_path, expected_schema_sha256=schema_sha, max_batch_size=2, require_fingerprints=True
    )
    assert not ok_pol and "batch_policy_mismatch" in reason_pol


def test_independent_recomputation_from_raw_slots():
    """Independently recompute all 19 model-retrieval failures + F19 directly from raw slot table & reconciled JSONL
    WITHOUT calling metrics_and_ranking.py, verifying exact parity against published CSV/JSON deliverables."""
    import csv as _csv
    import gzip as _gzip
    from collections import Counter as _Counter
    from workbench.failure_impact_ranking import ARTIFACT_ROOT, DOCS_ROOT, JUDGE_OBSERVABLE_FIDS

    master_json_p = DOCS_ROOT / "failure_impact_ranking.json"
    t2_csv_p = DOCS_ROOT / "tables" / "track2_19_model_failures.csv"
    qm_p = ARTIFACT_ROOT / "canonical_query_model.jsonl.gz"
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    ub_p = ARTIFACT_ROOT / "unblinding_key.json"
    if not (master_json_p.is_file() and t2_csv_p.is_file() and qm_p.is_file() and pools_p.is_file() and ub_p.is_file()):
        pytest.skip("Live deliverables or raw artifacts not present")

    dense_comb_p = ARTIFACT_ROOT / "codex_judge_dense_v2" / "combined_reconciled.jsonl"
    sparse_rec_p = ARTIFACT_ROOT / "codex_judge" / "codex_reconciled.jsonl"
    prov_p = DOCS_ROOT / "codex_provenance.json"
    prov_mode = json.loads(prov_p.read_text(encoding="utf-8")).get("annotation_mode", "sparse_v1") if prov_p.is_file() else "sparse_v1"
    rec_p = dense_comb_p if (prov_mode == "dense_v2" and dense_comb_p.is_file()) else sparse_rec_p
    if not rec_p.is_file():
        pytest.skip("Active reconciled JSONL not present")

    # Load raw inputs directly (zero calls into metrics_and_ranking!)
    pools = [json.loads(l) for l in pools_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rep_pools = [p for p in pools if p.get("sample_design") == "representative_prob"]
    assert len(rep_pools) == 180
    rep_ckeys = {p["canonical_query_key"] for p in rep_pools}
    ub = json.loads(ub_p.read_text(encoding="utf-8"))
    rec_by_ck = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in rec_p.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    cohort_by_ds = {
        "edir": ["sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"],
        "pinpoint": ["sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"],
        "fashioniq": ["sprc", "qure", "clip4cir"],
    }
    ds_pop_n = {"edir": 1003.0, "pinpoint": 1337.0, "fashioniq": 6016.0}

    qm_map = {}
    with _gzip.open(qm_p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["canonical_query_key"] in rep_ckeys and r["model_id"] in cohort_by_ds.get(r["dataset"], []):
                qm_map[(r["canonical_query_key"], r["model_id"])] = r

    # Verify exact 780 rep slots and 569 misses directly from raw table
    total_slots = 0
    total_misses = 0
    for p in rep_pools:
        for mk in cohort_by_ds[p["dataset"]]:
            qm = qm_map[(p["canonical_query_key"], mk)]
            total_slots += 1
            if not bool(qm["hit_at_1_raw"]):
                total_misses += 1
    assert total_slots == 780
    assert total_misses == 569

    master_by_fid = {r["F_id"]: r for r in json.loads(master_json_p.read_text(encoding="utf-8"))["rows"]}
    t2_by_fid = {r["F_id"]: r for r in _csv.DictReader(t2_csv_p.open("r", encoding="utf-8"))}
    assert len(t2_by_fid) == 19

    for fid in JUDGE_OBSERVABLE_FIDS:
        if fid == "F19":
            w_tot = 0.0
            w_prev = 0.0
            w_bur = 0.0
            w_err = 0.0
            raw_flagged = 0
            for p in rep_pools:
                ck = p["canonical_query_key"]
                crec = rec_by_ck[ck]
                tgt_set = set(ub[p["query_id_blind"]]["official_target_ids"])
                ti = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
                nr = any(ci.get("relevance") == "relevant" for cid, ci in crec["candidates"].items() if cid not in tgt_set)
                flagged = 1.0 if (ti or nr) else 0.0
                if flagged > 0:
                    raw_flagged += 1
                ds = p["dataset"]
                w_mac = float(p["weight"]) / ds_pop_n[ds]
                wrg_rate = sum(0.0 if qm_map[(ck, mk)]["hit_at_1_raw"] else 1.0 for mk in cohort_by_ds[ds]) / len(cohort_by_ds[ds])
                w_tot += w_mac
                w_prev += w_mac * flagged
                w_bur += w_mac * (wrg_rate * flagged)
                w_err += w_mac * wrg_rate
            mr_f19 = master_by_fid["F19"]
            assert mr_f19["error_and_manifested_count"] == raw_flagged
            assert abs(float(mr_f19["prevalence_rate"]) - (w_prev / w_tot)) < 2e-4
            assert abs(float(mr_f19["observed_burden"]) - (w_bur / w_tot)) < 2e-4
            assert abs(float(mr_f19["error_share"]) - (w_bur / w_err)) < 2e-4
            continue

        # Independent recomputation of each of the 19 model-retrieval failures
        w_tot = 0.0
        w_prev_s = 0.0
        w_prev_ei = 0.0
        w_prev_up = 0.0
        w_app_kno = 0.0
        w_bur_s = 0.0
        w_bur_ei = 0.0
        w_bur_up = 0.0
        w_err = 0.0
        w_pp_raw = 0.0
        w_pp_nr = 0.0
        w_pp_tot = 0.0
        raw_man = 0
        raw_hit_man = 0
        raw_wrg_man = 0
        lbl_cnt = _Counter()

        for p in rep_pools:
            ck = p["canonical_query_key"]
            ds = p["dataset"]
            cohort = cohort_by_ds[ds]
            crec = rec_by_ck[ck]
            w_mac = float(p["weight"]) / ds_pop_n[ds]
            q_ps, q_pei, q_pup, q_ak, q_bs, q_bei, q_bup, q_wrg = [], [], [], [], [], [], [], []
            q_bnr = []
            for mk in cohort:
                qm = qm_map[(ck, mk)]
                wrg = not bool(qm["hit_at_1_raw"])
                c_obs = crec["candidates"][qm["top1_id"]]["observations"].get(fid)
                st = c_obs["status"] if c_obs else "not_flagged"
                inc_st = c_obs.get("inclusive_status", st) if c_obs else "not_flagged"

                if st == "present":
                    lbl_cnt["present"] += 1
                elif st == "absent":
                    lbl_cnt["absent"] += 1
                elif st == "not_applicable":
                    lbl_cnt["not_applicable"] += 1
                elif st == "uncertain" or inc_st == "present":
                    lbl_cnt["uncertain"] += 1
                elif st == "not_flagged":
                    lbl_cnt["not_flagged_sparse"] += 1
                else:
                    lbl_cnt["missing_label"] += 1

                ps = 1.0 if st == "present" else 0.0
                pei = 1.0 if (st in ("present", "uncertain") or inc_st == "present") else 0.0
                pup = 0.0 if st in ("absent", "not_applicable") else 1.0
                ak = 1.0 if st in ("present", "absent") else 0.0
                bs = ps if wrg else 0.0
                bei = pei if wrg else 0.0
                bup = pup if wrg else 0.0
                if ps > 0:
                    raw_man += 1
                    if wrg:
                        raw_wrg_man += 1
                    else:
                        raw_hit_man += 1
                q_ps.append(ps)
                q_pei.append(pei)
                q_pup.append(pup)
                q_ak.append(ak)
                q_bs.append(bs)
                q_bei.append(bei)
                q_bup.append(bup)
                q_wrg.append(1.0 if wrg else 0.0)

                if ds == "pinpoint":
                    wrg_nr = not bool(qm["hit_at_1_noref"])
                    c_obs_nr = crec["candidates"][qm["top1_id_noref"]]["observations"].get(fid)
                    st_nr = c_obs_nr["status"] if c_obs_nr else "not_flagged"
                    q_bnr.append(1.0 if (wrg_nr and st_nr == "present") else 0.0)

            n_m = len(cohort)
            w_tot += w_mac
            w_prev_s += w_mac * (sum(q_ps) / n_m)
            w_prev_ei += w_mac * (sum(q_pei) / n_m)
            w_prev_up += w_mac * (sum(q_pup) / n_m)
            w_app_kno += w_mac * (sum(q_ak) / n_m)
            w_bur_s += w_mac * (sum(q_bs) / n_m)
            w_bur_ei += w_mac * (sum(q_bei) / n_m)
            w_bur_up += w_mac * (sum(q_bup) / n_m)
            w_err += w_mac * (sum(q_wrg) / n_m)
            if ds == "pinpoint":
                wp = float(p["weight"])
                w_pp_tot += wp
                w_pp_raw += wp * (sum(q_bs) / n_m)
                w_pp_nr += wp * (sum(q_bnr) / n_m)

        t2 = t2_by_fid[fid]
        assert int(t2["raw_manifested_slots"]) == raw_man, fid
        assert int(t2["raw_hit_manifested_slots"]) == raw_hit_man, fid
        assert int(t2["raw_error_and_manifested_slots"]) == raw_wrg_man, fid
        assert int(t2["n_present"]) == lbl_cnt["present"], fid
        assert int(t2["n_absent"]) == lbl_cnt["absent"], fid
        assert int(t2["n_not_applicable"]) == lbl_cnt["not_applicable"], fid

        prev_s = w_prev_s / w_tot
        prev_ei = w_prev_ei / w_tot
        prev_up = w_prev_up / w_tot
        bur_s = w_bur_s / w_tot
        bur_ei = w_bur_ei / w_tot
        bur_up = w_bur_up / w_tot
        err_sh = w_bur_s / w_err

        assert prev_s <= prev_ei + 1e-9 <= prev_up + 1e-9
        assert bur_s <= bur_ei + 1e-9 <= bur_up + 1e-9
        assert bur_s <= prev_s + 1e-9
        assert bur_s <= err_sh + 1e-9

        assert abs(float(t2["ht_prevalence_strict"]) - prev_s) < 2e-4, fid
        assert abs(float(t2["ht_prevalence_exp_incl"]) - prev_ei) < 2e-4, fid
        assert abs(float(t2["ht_prevalence_upper"]) - prev_up) < 2e-4, fid
        if w_app_kno > 1e-12:
            assert abs(float(t2["ht_prevalence_on_applicable_known"]) - (w_prev_s / w_app_kno)) < 2e-4, fid
        else:
            assert t2["ht_prevalence_on_applicable_known"] in ("", None), fid
        assert abs(float(t2["ht_burden_strict"]) - bur_s) < 2e-4, fid
        assert abs(float(t2["ht_burden_exp_incl"]) - bur_ei) < 2e-4, fid
        assert abs(float(t2["ht_burden_miss_upper"]) - bur_up) < 2e-4, fid
        assert abs(float(t2["ht_error_share"]) - err_sh) < 2e-4, fid
        assert abs(float(t2["ht_burden_pp_raw_only"]) - (w_pp_raw / w_pp_tot)) < 2e-4, fid
        assert abs(float(t2["ht_burden_pp_noref_only"]) - (w_pp_nr / w_pp_tot)) < 2e-4, fid


def test_dashboard_dom_real_chromium():
    """Real Playwright Chromium headless DOM verification of index.html: filters, sorting, tabs, modal, exports, and value parity."""
    import csv as _csv
    from playwright.sync_api import sync_playwright
    from workbench.failure_impact_ranking import DOCS_ROOT

    html_p = DOCS_ROOT / "index.html"
    master_json_p = DOCS_ROOT / "failure_impact_ranking.json"
    t2_csv_p = DOCS_ROOT / "tables" / "track2_19_model_failures.csv"
    if not (html_p.is_file() and master_json_p.is_file() and t2_csv_p.is_file()):
        pytest.skip("Dashboard deliverables not present")

    master_rows = json.loads(master_json_p.read_text(encoding="utf-8"))["rows"]
    t2_rows = list(_csv.DictReader(t2_csv_p.open("r", encoding="utf-8")))

    page_errors = []
    console_errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-sandbox"])
        page = browser.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

        page.goto(html_p.as_uri(), wait_until="load")
        assert page.locator("#tbl-overview tbody tr").count() == 29

        # Value parity: rendered F_ids in overview match F01..F29
        rendered_fids = [
            page.locator("#tbl-overview tbody tr").nth(i).locator("td").first.inner_text().strip()
            for i in range(29)
        ]
        assert rendered_fids == [r["F_id"] for r in master_rows]

        # Search filter
        page.fill("#q-search", "F04")
        assert page.locator("#tbl-overview tbody tr").count() == 1
        assert page.locator("#tbl-overview tbody tr td").first.inner_text().strip() == "F04"
        page.fill("#q-search", "")
        assert page.locator("#tbl-overview tbody tr").count() == 29

        # Track, V4, Feasibility, Source filters
        page.select_option("#f-track", "track_1_deterministic_full_corpus")
        n_t1 = sum(1 for r in master_rows if r["primary_track"] == "track_1_deterministic_full_corpus")
        assert page.locator("#tbl-overview tbody tr").count() == n_t1
        page.select_option("#f-track", "")

        page.select_option("#f-feas", "high")
        n_fh = sum(1 for r in master_rows if r["feasibility_tier"] == "high")
        assert page.locator("#tbl-overview tbody tr").count() == n_fh
        page.select_option("#f-feas", "")

        # Column sort ascending / descending on F_id
        page.locator("#tbl-overview thead th").first.click()
        first_after_1 = page.locator("#tbl-overview tbody tr").first.locator("td").first.inner_text().strip()
        page.locator("#tbl-overview thead th").first.click()
        first_after_2 = page.locator("#tbl-overview tbody tr").first.locator("td").first.inner_text().strip()
        assert {first_after_1, first_after_2} == {"F01", "F29"}

        # Evidence Card modal open & close
        page.locator("#tbl-overview tbody tr").first.locator("button").click()
        assert page.locator(".modal-bg.open").count() == 1
        assert len(page.locator(".modal pre").inner_text().strip()) > 100
        page.locator(".modal button").first.click()
        assert page.locator(".modal-bg.open").count() == 0

        # Switch all 7 tabs and check 1b. Track 2 (19 mã Model) exact 19 rows + parity
        tab_btns = page.locator(".tab-btn")
        assert tab_btns.count() == 7
        tab_btns.nth(1).click()  # 1b. Track 2 (19 mã Model)
        assert page.locator("#tab-t2_19.active").count() == 1
        assert page.locator("#tbl-t2-19 tbody tr").count() == 19
        t2_dom_fids = [
            page.locator("#tbl-t2-19 tbody tr").nth(i).locator("td").first.inner_text().strip()
            for i in range(19)
        ]
        assert t2_dom_fids == [r["F_id"] for r in t2_rows]
        assert "F02" in t2_dom_fids and "F03" in t2_dom_fids and "F19" not in t2_dom_fids

        for idx in range(2, 7):
            tab_btns.nth(idx).click()
            assert page.locator(".panel.active").count() == 1

        # Verify export buttons exist and DATA payload has exact 29 master + 19 track2_19 rows
        counts = page.evaluate("() => ({master: DATA.master.length, t2: DATA.track2_19.length, cards: Object.keys(DATA.cards_md).length})")
        assert counts == {"master": 29, "t2": 19, "cards": 29}
        browser.close()

    assert not page_errors, f"JS page errors: {page_errors}"
    assert not console_errors, f"JS console errors: {console_errors}"


def test_r1_not_applicable_negative_control_denominator_and_common_applicable_cooccur(tmp_path: Path, monkeypatch):
    """R1: not_applicable MUST be 0 for population burden, EXCLUDED from metric_outside_manifested & N_applicable,
    and yield n_both_applicable=0 / jaccard_common_applicable=None in co-occurrence."""
    import gzip
    import workbench.failure_impact_ranking.metrics_and_ranking as mr

    qms = _write_synthetic_metrics_fixture(tmp_path)
    for r in qms:
        if r["dataset"] == "edir":
            r["top1_id"] = "edir_cand_0"
            r["hit_at_1_raw"] = 0
    with gzip.open(tmp_path / "canonical_query_model.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in qms:
            fh.write(json.dumps(row) + "\n")

    pools = [
        {"canonical_query_key": "ed|q1", "query_id_blind": "q_0001", "dataset": "edir", "stratum_id": "s0", "query_id": "ed1", "group_id": "g_ed1", "sample_design": "representative_prob", "weight": 1003.0, "candidates": [{"image_id": "edir_cand_0"}]},
        {"canonical_query_key": "pp|q1", "query_id_blind": "q_0002", "dataset": "pinpoint", "stratum_id": "s0", "query_id": "pp1", "group_id": "g_pp1", "sample_design": "representative_prob", "weight": 1337.0, "candidates": [{"image_id": "pinpoint_cand_0"}]},
        {"canonical_query_key": "fiq|q1", "query_id_blind": "q_0003", "dataset": "fashioniq", "stratum_id": "s0", "query_id": "fiq1", "group_id": "g_fiq1", "sample_design": "representative_prob", "weight": 6016.0, "candidates": [{"image_id": "fashioniq_cand_0"}]},
    ]
    (tmp_path / "blind_query_pools.jsonl").write_text("\n".join(json.dumps(p) for p in pools) + "\n", encoding="utf-8")
    (tmp_path / "unblinding_key.json").write_text(json.dumps({
        "q_0001": {"canonical_query_key": "ed|q1", "official_target_ids": ["ed_tgt"]},
        "q_0002": {"canonical_query_key": "pp|q1", "official_target_ids": ["pp_tgt"]},
        "q_0003": {"canonical_query_key": "fiq|q1", "official_target_ids": ["fiq_tgt"]},
    }), encoding="utf-8")

    # F23 is not_applicable on every slot; F03 is present on EDIR and absent on PP/FIQ
    def _obs_f(f03_st: str):
        return {
            "F03": {"status": f03_st, "inclusive_status": f03_st, "reconciliation": "stable_agree"},
            "F23": {"status": "not_applicable", "inclusive_status": "not_applicable", "reconciliation": "stable_agree"},
        }

    reconciled = [
        {"canonical_query_key": "ed|q1", "annotation_mode": "dense_v2", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"edir_cand_0": {"relevance": "irrelevant", "observations": _obs_f("present")}}},
        {"canonical_query_key": "pp|q1", "annotation_mode": "dense_v2", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"pinpoint_cand_0": {"relevance": "irrelevant", "observations": _obs_f("absent")}}},
        {"canonical_query_key": "fiq|q1", "annotation_mode": "dense_v2", "judge_status": "assessed", "query_failure_status": {}, "candidates": {"fashioniq_cand_0": {"relevance": "irrelevant", "observations": _obs_f("absent")}}},
    ]
    rec_p = tmp_path / "dense_reconciled.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in reconciled) + "\n", encoding="utf-8")
    prov_p = tmp_path / "dense_prov.json"
    prov_p.write_text(json.dumps({"annotation_mode": "dense_v2", "summary": {"n_queries_assessed": 3}}), encoding="utf-8")

    monkeypatch.setattr(mr, "ARTIFACT_ROOT", tmp_path)
    bundle = mr.compute_all_metrics_and_ranking(codex_reconciled_path=rec_p, codex_provenance_path=prov_p)
    master = {r["F_id"]: r for r in bundle["master_rows"]}
    cells = {(c["dataset"], c["model_id"], c["F_id"]): c for c in bundle["ai_per_model_cells"]}

    # F23: population burden = 0.0 (valid!), but N_applicable = 0 (NOT 13!), metric_outside_manifested = None, prevalence_on_applicable = None
    assert master["F23"]["observed_burden"] == 0.0
    assert master["F23"]["N_applicable"] == 0
    assert master["F23"]["N_assessed"] == 13
    c_f23 = cells[("edir", "sprc", "F23")]
    assert c_f23["N_applicable"] == 0
    assert c_f23["metric_outside_manifested"] is None
    assert c_f23["prevalence_on_applicable"] is None
    assert c_f23["prevalence_on_total"] == 0.0

    # Co-occurrence F03-F23: population wrong-slot jaccard = 0.0, common-applicable support = 0 -> NA
    co_03_23 = bundle["cooccur_matrix"]["F03"]["F23"]
    assert co_03_23["n_both_assessed"] == 13
    assert co_03_23["jaccard"] == 0.0
    assert co_03_23["n_both_applicable"] == 0
    assert co_03_23["jaccard_common_applicable"] is None


def test_r3_f16_csls_nontransductive_and_r4_f15_invariant_effect_and_conditional_gme():
    """R3 & R4: F16 parses csls_nontransductive (including per-category FIQ) and splits by protocol without bogus 0/17;
    F15 keeps effect_value invariant (never overwritten by GME absolute mAP@10) and checks GME scaling condition."""
    from workbench.failure_impact_ranking.metrics_and_ranking import (
        _load_v4_evidence_exports,
        _summarize_track3_v4_evidence,
    )
    from workbench.failure_impact_ranking.related_work import _RW_SPECS

    v4_real = _load_v4_evidence_exports()
    t3 = _summarize_track3_v4_evidence(v4_real)

    # R3 (F16): real specialist results parsed for EDIR, PinPoint, and all 16 FashionIQ (including 2 per-cat ckpts)
    f16 = t3["F16"]
    assert f16["evaluated_models"] == 17
    assert f16["affected_models"] is None  # Protocol-split; no single pooled X/17 count
    assert "csls_k10" not in " ".join(f16["evidence_provenance"]["json_paths"])
    assert "csls_nontransductive" in " ".join(f16["evidence_provenance"]["json_paths"])
    assert "spec FIQ" in f16["summary_str"] and "n=16" in f16["summary_str"] and "14/16" in f16["summary_str"]
    assert "spec PP raw" in f16["summary_str"] and "12/16" in f16["summary_str"] and "13/16" in f16["summary_str"]
    assert "spec EDIR" in f16["summary_str"] and "8/16" in f16["summary_str"]
    assert "-0.97pp" in f16["summary_str"]
    assert "-0.15pp" not in _RW_SPECS["F16"]["supported_gaps"]
    assert "-0.97pp" in _RW_SPECS["F16"]["supported_gaps"]

    # R4 (F15): effect_value is negative specialist scaling ΔR@1 (NEVER overwritten by GME absolute +0.2249!)
    f15 = t3["F15"]
    assert f15["effect_value"] < -0.30
    assert abs(f15["effect_value"] - 0.2249) > 0.5
    assert f15["evaluated_models"] == 17 and f15["affected_models"] == 17

    # Adding/removing v3_gme_pinpoint_full_summary MUST NOT flip F15 effect_value!
    v4_no_gme = {k: v for k, v in v4_real.items() if k != "v3_gme_pinpoint_full_summary.json"}
    t3_no_gme = _summarize_track3_v4_evidence(v4_no_gme)
    assert t3_no_gme["F15"]["effect_value"] == f15["effect_value"]

    # Mutate GME 109.6k >= 8.6k (no scaling drop) -> GME MUST NOT be counted as affected!
    v4_gme_nodrop = json.loads(json.dumps({k: v for k, v in v4_real.items() if k != "_source_meta"}))
    v4_gme_nodrop["v3_gme_pinpoint_full_summary.json"]["gallery_metrics_corpus_full"]["multimodal"]["noref_mAP@10"]["mean"] = 0.50
    v4_gme_nodrop["v3_gme_pinpoint_full_summary.json"]["gallery_metrics_corpus_full"]["multimodal"]["noref_R@1"]["mean"] = 0.60
    t3_nodrop = _summarize_track3_v4_evidence(v4_gme_nodrop)
    assert t3_nodrop["F15"]["evaluated_models"] == 17
    assert t3_nodrop["F15"]["affected_models"] == 16  # Only 16 specialists dropped, NOT GME!


def test_r6_three_state_unit_consistency_and_overlap_table():
    """R6 & Section 3: verify three_state_comparison.csv uses uniform <=569 miss-slot unit (F02=396, F03=479)
    and track2_19_overlap_analysis.csv satisfies exact slot-level containment & residual sums."""
    import csv as _csv
    from workbench.failure_impact_ranking import DOCS_ROOT

    t3s_p = DOCS_ROOT / "tables" / "three_state_comparison.csv"
    ov_p = DOCS_ROOT / "tables" / "track2_19_overlap_analysis.csv"
    if not (t3s_p.is_file() and ov_p.is_file()):
        pytest.skip("Rendered tables not present")

    t3s = {r["F_id"]: r for r in _csv.DictReader(t3s_p.open("r", encoding="utf-8"))}
    assert int(t3s["F02"]["s1_not_flagged_sparse"]) == 396
    assert int(t3s["F02"]["s2_not_flagged_sparse"]) == 396
    assert int(t3s["F03"]["s1_not_flagged_sparse"]) == 479
    assert int(t3s["F03"]["s2_not_flagged_sparse"]) == 479
    for fid, row in t3s.items():
        if row["s1_not_flagged_sparse"] not in ("", None):
            assert int(row["s1_not_flagged_sparse"]) <= 569, fid
        if row["s2_not_flagged_sparse"] not in ("", None):
            assert int(row["s2_not_flagged_sparse"]) <= 569, fid

    ov = {r["F_id"]: r for r in _csv.DictReader(ov_p.open("r", encoding="utf-8"))}
    assert len(ov) == 19
    # F02 subset of F03 (161/161), F06 subset of F04 (75/75), F21 -> F03 (114/127), F03 excl F02 = 8.26%
    assert ov["F02"]["top_cooccurring_failure"] == "F03" and int(ov["F02"]["top_cooccur_wrong_slots"]) == 161
    assert float(ov["F02"]["residual_observed_burden_excl_top"]) == 0.0
    assert ov["F06"]["top_cooccurring_failure"] == "F04" and int(ov["F06"]["top_cooccur_wrong_slots"]) == 75
    assert float(ov["F06"]["residual_observed_burden_excl_top"]) == 0.0
    assert ov["F21"]["top_cooccurring_failure"] == "F03" and int(ov["F21"]["top_cooccur_wrong_slots"]) == 114
    assert ov["F03"]["top_cooccurring_failure"] == "F02" and int(ov["F03"]["top_cooccur_wrong_slots"]) == 161
    assert abs(float(ov["F03"]["residual_observed_burden_excl_top"]) - 0.0826) < 2e-4
    # Marginal == Shared + Residual (within rounding tolerance) for all 19 rows
    for fid, r in ov.items():
        m_b = float(r["marginal_observed_burden"])
        sh_b = float(r["shared_observed_burden"])
        rs_b = float(r["residual_observed_burden_excl_top"])
        assert abs(m_b - (sh_b + rs_b)) <= 2e-4, fid
