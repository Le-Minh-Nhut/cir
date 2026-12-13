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
        "instruction_text": "Change color",
        "ref_image_path": str(ref_p),
        "candidates": [
            {"image_id": "img_a", "image_path": str(a_p)},
            {"image_id": "img_b", "image_path": str(b_p)},
        ],
        "model_top1_covered": {"sprc": True},
        "model_top1_noref_covered": {"sprc": True},
    }
    valid_calls = []
    for p_id in ("A", "B"):
        prompt_str = build_judge_prompt(
            "q_0001", p_id, "Change color", ["c_1", "c_2"],
            "- Image 1 (ref.jpg): REFERENCE\n- Image 2 (c_1.jpg): c_1\n- Image 3 (c_2.jpg): c_2",
        )
        valid_calls.append({
            "ok": True,
            "canonical_query_key": "q1",
            "pass_id": p_id,
            "batch_idx": 0,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "prompt_version": PROMPT_VERSION,
            "instruction_sha256": sha256_bytes("Change color".encode("utf-8")),
            "ref_src_sha256": sha256_file(ref_p),
            "candidate_src_sha256s": [sha256_file(a_p), sha256_file(b_p)],
            "prompt_sha256": sha256_bytes(prompt_str.encode("utf-8")),
            "blind_to_real": {"c_1": "img_a", "c_2": "img_b"},
            "output": {
                "query_id_blind": "q_0001",
                "pass_id": p_id,
                "instruction_status": "clear",
                "instruction_evidence": "ok",
                "candidates": [
                    {"candidate_id_blind": "c_1", "relevance": "relevant", "satisfied_constraints": [], "violated_constraints": [], "uncertain_constraints": [], "observations": []},
                    {"candidate_id_blind": "c_2", "relevance": "irrelevant", "satisfied_constraints": [], "violated_constraints": [], "uncertain_constraints": [], "observations": []},
                ],
                "pool_notes": {"possible_multiple_valid_candidates": False, "possible_annotation_ambiguity": False, "summary": "ok"},
                "limitations": [],
            },
        })
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in valid_calls) + "\n", encoding="utf-8")

    # 0) Finding 4: manifest=300, EMPTY pools, reconciled=1, provenance=1 -> MUST FAIL!
    (art / "sampling_manifest.json").write_text(json.dumps({"total_unique_queries": 300}), encoding="utf-8")
    (art / "blind_query_pools.jsonl").write_text("", encoding="utf-8")
    (art / "codex_judge/codex_reconciled.jsonl").write_text(json.dumps({
        "canonical_query_key": "q1",
        "label_source": LABEL_SOURCE_CODEX,
        "human_verified": False,
        "judge_status": "assessed",
        "candidates": {"img_a": {"relevance": "relevant"}, "img_b": {"relevance": "irrelevant"}},
    }) + "\n", encoding="utf-8")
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
    (art / "codex_judge/codex_reconciled.jsonl").write_text(json.dumps({
        "canonical_query_key": "q1",
        "label_source": LABEL_SOURCE_CODEX,
        "human_verified": False,
        "judge_status": "assessed",
        "candidates": {"img_a": {"relevance": "relevant"}},
    }) + "\n", encoding="utf-8")
    rep_cand = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_cand["total_errors"] > 0

    # 3) Duplicate canonical_query_key in pools -> MUST fail!
    (art / "codex_judge/codex_reconciled.jsonl").write_text(json.dumps({
        "canonical_query_key": "q1",
        "label_source": LABEL_SOURCE_CODEX,
        "human_verified": False,
        "judge_status": "assessed",
        "candidates": {"img_a": {"relevance": "relevant"}, "img_b": {"relevance": "irrelevant"}},
    }) + "\n", encoding="utf-8")
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n" + json.dumps(pool_q1) + "\n", encoding="utf-8")
    rep_dup = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_dup["total_errors"] > 0
    (art / "blind_query_pools.jsonl").write_text(json.dumps(pool_q1) + "\n", encoding="utf-8")

    # 4) Tampered input fingerprint in codex_calls.jsonl -> MUST fail!
    bad_calls = [dict(c) for c in valid_calls]
    bad_calls[0]["instruction_sha256"] = "0" * 64
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in bad_calls) + "\n", encoding="utf-8")
    rep_fp = run_verification(artifact_root=art, docs_root=doc, require_codex_complete=True)
    assert rep_fp["total_errors"] > 0

    # 5) Exact complete match -> MUST pass!
    (art / "codex_judge/codex_calls.jsonl").write_text("\n".join(json.dumps(c) for c in valid_calls) + "\n", encoding="utf-8")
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
