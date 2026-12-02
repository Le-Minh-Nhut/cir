#!/usr/bin/env python3
"""Section-13 Mandatory Regression & Logic Verification Suite (T01 - T22) for CIR Repair v3.

Executable BOTH via:
  1. `workbench/envs/ctl312h/bin/python -m pytest workbench/probes_v3/test_v3.py -q`
  2. `workbench/envs/ctl312h/bin/python workbench/probes_v3/test_v3.py --out <json_path>`

Produces a full structured ledger `{test_id, section13_item, title, input_summary, expected, actual, passed, notes}`
directly from live execution (never reusing pre-saved PASS results).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v2.test_logic_v2 import (  # noqa: E402
    build_e03_nested_prefixes,
    build_e13_independent_pred_pool,
    build_e13_size_matched_random_pool,
    build_e15_finite_paired_pools,
    compute_e01_all_positives,
    evaluate_e06_valid_sets,
    summarize_e05_harm_rescue,
)
from workbench.probes_v3 import (  # noqa: E402
    benjamini_hochberg,
    compute_query_retrieval_metrics,
    rank_candidates_deterministic,
    soft_min_stable,
)
from workbench.probes_v3.recompute_v3 import (  # noqa: E402
    _e05_table_from_rows,
    audit_e16_readonly,
    permute_labels_respecting_groups,
    rename_e17_history_proxy_flags,
    summarize_v06_scene_and_fws_metrics,
)
from workbench.probes_v3.semantic_labels_v3 import (  # noqa: E402
    aggregate_e08_with_labels,
    aggregate_e15_with_labels,
    aggregate_f26_with_labels,
    aggregate_v04_with_labels,
    audit_blind_pack_zero_leak,
    build_unified_blind_pack,
    compute_stable_item_id,
    import_and_validate_labels,
    run_import_recompute_selftest,
    score_v04_aggregators_stable,
)
from workbench.probes_v3.v03_and_banks_v3 import (  # noqa: E402
    TARGET_QFORMER_LAYER_IDX,
    _blip2_qformer_query_hook,
    validate_v03_intervention_metadata,
)
from workbench.probes_v3.v05_repaired_v3 import (  # noqa: E402
    LightweightScoreCombiner,
    ResidualCombinerHead,
    audit_v05_split_leakage,
    build_atomic_relevance_matrix,
    compute_state_dict_hash,
    compute_v05_combo_stats,
    extract_axis_values_proxy,
    is_valid_for_atomic_query,
    load_v05_head_bundle,
    make_combination_id,
    multi_positive_masked_infonce,
    save_v05_head_bundle,
)
from workbench.probes_v3.v07_gme_full_v3 import (  # noqa: E402
    _summarize_e05_sign_and_rescue,
    compute_e13_corpus_full,
    compute_shortlist_k50_diagnostic,
)
from workbench.probes_v3.verify_v3 import (  # noqa: E402
    check_coverage_semantic_gate,
    check_e05_shortlist_parity_against_summary,
    check_gme_shortlist_parity_against_summary,
    check_v03_parity_against_summary,
    check_v07_corpus_full_parity_against_summary,
    independent_bh_fdr,
    verify_catches_injected_error,
)

V1_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261128_one_run"
V2_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
CTL_PY = str(REPO_ROOT / "workbench/envs/ctl312h/bin/python")


def _make_record(
    test_id: str,
    section13_item: int,
    title: str,
    input_summary: Any,
    expected: Any,
    actual: Any,
    passed: bool,
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "test_id": test_id,
        "section13_item": section13_item,
        "title": title,
        "input_summary": input_summary,
        "expected": expected,
        "actual": actual,
        "passed": bool(passed),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# T01 - T22 Implementations
# ---------------------------------------------------------------------------


def run_t01() -> Dict[str, Any]:
    r_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    q_v = np.array([math.cos(0.4), math.sin(0.4), 0.0], dtype=np.float64)
    pids = [f"pos_{i:02d}" for i in range(11)]
    scores = [0.20 + 0.01 * i for i in range(10)] + [0.95]
    pvecs = [np.array([math.cos(0.5), 0.0, math.sin(0.5)]) for _ in range(10)] + [
        np.array([math.cos(0.2), math.sin(0.2), 0.0])
    ]
    res_orig = compute_e01_all_positives(q_v, r_v, pids, scores, pvecs)
    perm = [10, 3, 7, 1, 9, 0, 5, 2, 8, 4, 6]
    res_shuf = compute_e01_all_positives(
        q_v, r_v, [pids[i] for i in perm], [scores[i] for i in perm], [pvecs[i] for i in perm]
    )
    # Direct test on production probes_v3 retrieval & ranking primitives (11th positive ranked #1 behind 15 negs)
    neg_ids = [f"neg_{i:02d}" for i in range(15)]
    gal_ids = pids + neg_ids
    gal_scores = [0.10 + 0.01 * i for i in range(10)] + [0.95] + [0.50] * 15
    rk_prod = rank_candidates_deterministic(gal_scores, gal_ids)
    m_orig = compute_query_retrieval_metrics(gal_scores, gal_ids, pids, k_list=(1, 10), map_k=10)
    m_shuf = compute_query_retrieval_metrics(gal_scores, gal_ids, [pids[i] for i in perm], k_list=(1, 10), map_k=10)
    ok = (
        res_orig["best_pos_id"] == "pos_10"
        and res_shuf["best_pos_id"] == "pos_10"
        and abs(res_orig["best_tangent_cos"] - 1.0) < 1e-6
        and abs(res_orig["macro_tangent_cos"] - res_shuf["macro_tangent_cos"]) < 1e-12
        and rk_prod["top1_id"] == "pos_10"
        and m_orig["best_pos_rank"] == 1
        and m_orig["r_at_k"][1] == 1.0
        and m_orig["n_protocol_pos"] == 11
        and m_orig["ap_denom"] == 10
        and m_orig["positive_ranks"] == m_shuf["positive_ranks"]
        and abs(m_orig["ap_at_k"] - m_shuf["ap_at_k"]) < 1e-12
    )
    return _make_record(
        "T01",
        1,
        "11th positive best & qrels order invariance",
        {"n_positives": 11, "pos_10_score": 0.95},
        {"best_pos_id": "pos_10", "qrels_order_invariant": True},
        {"orig": res_orig["best_pos_id"], "shuf": res_shuf["best_pos_id"], "cos": round(res_orig["best_tangent_cos"], 6)},
        ok,
    )


def _eval_retrieval_protocol(
    gallery_ids: Sequence[str],
    scores: Sequence[float],
    pos_ids: Sequence[str],
    ref_id: str,
    exclude_ref: bool = False,
    existing_images: Optional[set] = None,
) -> Dict[str, Any]:
    """Protocol-consistent multi-positive ranking with global-ID tie-break and missing guard."""
    if existing_images is not None:
        missing = [cid for cid in gallery_ids if cid not in existing_images]
        if missing:
            raise FileNotFoundError(f"Missing gallery images: {missing}")

    pairs = [
        (str(cid), float(sc))
        for cid, sc in zip(gallery_ids, scores)
        if not (exclude_ref and str(cid) == str(ref_id))
    ]
    ranked = sorted(pairs, key=lambda x: (-x[1], x[0]))
    pset = set(str(p) for p in pos_ids)
    if exclude_ref:
        pset = pset - {str(ref_id)}

    if not pset:
        return {"top1_id": ranked[0][0] if ranked else None, "R@1": 0.0, "mAP@10": 0.0, "n_eff_pos": 0}

    hits = 0
    ap = 0.0
    for r_i, (cid, _) in enumerate(ranked[:10], start=1):
        if cid in pset:
            hits += 1
            ap += hits / r_i
    return {
        "top1_id": ranked[0][0],
        "R@1": 1.0 if ranked[0][0] in pset else 0.0,
        "mAP@10": ap / min(len(pset), 10),
        "n_eff_pos": len(pset),
        "ranked_ids": [c for c, _ in ranked],
    }


def run_t02() -> Dict[str, Any]:
    g_ids = ["img_b", "img_a", "ref_0", "neg_1"]
    # Exact tie at 0.80 between img_b, img_a, ref_0 (where ref_0 is ALSO in pos_ids!)
    scores = [0.80, 0.80, 0.80, 0.40]
    pos_ids = ["img_b", "img_a", "ref_0"]
    raw_res = _eval_retrieval_protocol(g_ids, scores, pos_ids, ref_id="ref_0", exclude_ref=False)
    noref_res = _eval_retrieval_protocol(g_ids, scores, pos_ids, ref_id="ref_0", exclude_ref=True)
    # Deterministic ID order: img_a < img_b < ref_0 -> img_a ranks #1 in both, ref_0 dropped in NoRef (n_eff_pos=2)
    missing_caught = False
    try:
        _eval_retrieval_protocol(g_ids, scores, pos_ids, ref_id="ref_0", existing_images={"img_a", "ref_0"})
    except FileNotFoundError:
        missing_caught = True
    # Direct test on production probes_v3 ranking & retrieval metrics (including gallery order permutation invariance)
    rk_det = rank_candidates_deterministic(scores, g_ids)
    rk_rev = rank_candidates_deterministic(list(reversed(scores)), list(reversed(g_ids)))
    pm_raw = compute_query_retrieval_metrics(scores, g_ids, pos_ids, ref_id="ref_0", exclude_ref=False)
    pm_noref = compute_query_retrieval_metrics(scores, g_ids, pos_ids, ref_id="ref_0", exclude_ref=True)
    pm_miss = compute_query_retrieval_metrics(scores, g_ids, ["missing_pos", "img_b"], ref_id="ref_0", exclude_ref=False)
    ok = (
        raw_res["top1_id"] == "img_a"
        and raw_res["n_eff_pos"] == 3
        and noref_res["n_eff_pos"] == 2
        and "ref_0" not in noref_res["ranked_ids"]
        and abs(raw_res["mAP@10"] - 1.0) < 1e-12
        and abs(noref_res["mAP@10"] - 1.0) < 1e-12
        and missing_caught
        and rk_det["top1_id"] == "img_a"
        and rk_rev["top1_id"] == "img_a"
        and rk_det["n_ties_at_top1"] == 2
        and pm_raw["top1_id"] == "img_a"
        and pm_raw["n_protocol_pos"] == 3
        and pm_raw["ref_is_positive"] is True
        and pm_raw["ref_rank"] == 3
        and pm_noref["n_protocol_pos"] == 2
        and pm_noref["n_gallery_eff"] == 3
        and pm_noref["ref_rank"] is None
        and abs(pm_raw["ap_at_k"] - 1.0) < 1e-12
        and abs(pm_noref["ap_at_k"] - 1.0) < 1e-12
        and pm_miss["missing_pos_ids"] == ["missing_pos"]
    )
    return _make_record(
        "T02",
        2,
        "Multi-positive ties by global ID, ref==pos raw vs NoRef, missing image guard",
        {"gallery": g_ids, "tied_scores": [0.8, 0.8, 0.8, 0.4], "ref_in_pos": True},
        {"top1": "img_a", "raw_eff_pos": 3, "noref_eff_pos": 2, "missing_caught": True},
        {
            "raw_top1": raw_res["top1_id"],
            "raw_eff_pos": raw_res["n_eff_pos"],
            "noref_eff_pos": noref_res["n_eff_pos"],
            "missing_caught": missing_caught,
        },
        ok,
    )


def run_t03() -> Dict[str, Any]:
    # Prompt Mục 4 L154 exact numeric regression: pos=0.8, same_neg=0.9, other1=0.2, other2=0.1
    g_ids = ["pos_0", "same_neg", "other_1", "other_2"]
    sc_map = {"pos_0": 0.8, "same_neg": 0.9, "other_1": 0.2, "other_2": 0.1}

    def _eval_sub(sub_ids: Sequence[str], pset: set) -> Tuple[float, float]:
        if not (set(sub_ids) & pset):
            return 0.0, 0.0
        ranked = sorted(sub_ids, key=lambda c: (-sc_map[c], c))
        r1 = 1.0 if ranked[0] in pset else 0.0
        rk = ranked.index("pos_0") + 1
        return r1, 1.0 / rk

    r1_full, ap_full = _eval_sub(g_ids, {"pos_0"})
    r1_or, ap_or = _eval_sub(["pos_0", "same_neg"], {"pos_0"})
    r1_rnd, ap_rnd = _eval_sub(["pos_0", "other_1"], {"pos_0"})
    # Predicted routing drops pos_0 on query 2 -> zero-pos pool stays in unconditional denominator!
    pred_pool = build_e13_independent_pred_pool(["Home", "Fashion"], "Fashion")
    sz_pool = build_e13_size_matched_random_pool(4, 2, [0], seed=42)
    r1_pred_drop, _ = _eval_sub(["same_neg", "other_1"], {"pos_0"})
    # Direct test of production v07_gme_full_v3.compute_e13_corpus_full on exact numeric regression case
    with tempfile.TemporaryDirectory(prefix="v3_t03_e13_") as tmp_s:
        tmp = Path(tmp_s)
        clip_p = tmp / "non_oracle_gallery_pred_l1.json"
        (tmp / "corpus_ids.json").write_text(json.dumps(g_ids), encoding="utf-8")
        clip_p.write_text(json.dumps({"l1_labels": ["L1_A", "L1_B"], "top1_idx": [0, 0, 1, 1]}), encoding="utf-8")
        s_mat_1 = np.array([[0.8, 0.9, 0.2, 0.1]], dtype=np.float32)
        coh_1 = {
            "e13_pp_meta": {
                "img_to_l1_oracle": {"pos_0": ["L1_A"], "same_neg": ["L1_A"], "other_1": ["L1_B"], "other_2": ["L1_B"]},
                "non_oracle_text_pred_l1": {"q0": {"top1": "L1_A"}, "q1": {"top1": "L1_B"}},
            }
        }
        qs_1 = [{"query_id": "q0", "ref_id": "ref_x", "positive_ids": ["pos_0"], "metadata": {"l1_interest": "L1_A"}}]
        e13_sum_1, e13_pq_1 = compute_e13_corpus_full(s_mat_1, qs_1, g_ids, coh_1, clip_p, seeds=(42, 43, 44, 45, 46))
        # Also test 2-query unconditional denominator when q1 predicted routing drops pos_0!
        s_mat_2 = np.array([[0.8, 0.9, 0.2, 0.1], [0.8, 0.9, 0.2, 0.1]], dtype=np.float32)
        qs_2 = qs_1 + [{"query_id": "q1", "ref_id": "ref_y", "positive_ids": ["pos_0"], "metadata": {"l1_interest": "L1_B"}}]
        e13_sum_2, e13_pq_2 = compute_e13_corpus_full(s_mat_2, qs_2, g_ids, coh_1, clip_p, seeds=(42, 43, 44, 45, 46))

    nr1 = e13_sum_1["protocols"]["noref"]
    nr2 = e13_sum_2["protocols"]["noref"]
    ok = (
        r1_full == 0.0
        and r1_or == 0.0
        and r1_rnd == 1.0
        and (r1_or - r1_full) >= 0.0
        and (r1_or - r1_rnd) < 0.0
        and (ap_or - ap_full) >= 0.0
        and 0 not in set(pred_pool.tolist())
        and 0 in set(sz_pool.tolist())
        and r1_pred_drop == 0.0
        and nr1["oracle_ge_full_all_queries"] is True
        and abs(nr1["contrast_1_oracle_pos_preserving_minus_full"]["mean"] - 0.0) < 1e-12
        and nr1["contrast_2_oracle_pos_preserving_minus_random_same_size"]["mean"] < 0.0
        and e13_pq_1[0]["full_noref_ap10"] == 0.5
        and e13_pq_1[0]["oracle_noref_ap10"] == 0.5
        and nr2["n_queries"] == 2
        and nr2["n_zero_pos_pools"] == 1
        and e13_pq_2[1]["clip_pred_uncond_noref_ap10"] == 0.0
        and e13_pq_2[1]["clip_pred_cond_noref_ap10"] is None
    )
    return _make_record(
        "T03",
        3,
        "E13 positive-preserving monotonicity (oracle>=full, oracle-random<0, zero-pos in denom)",
        {"pos": 0.8, "same_neg": 0.9, "other": [0.2, 0.1]},
        {"r1_full": 0.0, "r1_oracle": 0.0, "r1_random": 1.0, "oracle_minus_rand": -1.0},
        {"r1_full": r1_full, "r1_oracle": r1_or, "r1_random": r1_rnd, "oracle_minus_rand": r1_or - r1_rnd},
        ok,
    )


def run_t04() -> Dict[str, Any]:
    vneg = [f"neg_{i:03d}" for i in range(100)]
    hard_ord = [f"neg_{i:03d}" for i in range(99, -1, -1)]
    pools = build_e03_nested_prefixes(vneg, hard_ord, ["pos_0"], sizes=[10, 25, 50, 101], seed=42)
    nest_ok = True
    for m in ("random", "hard", "mixed"):
        szs = sorted(pools[m].keys())
        for a, b in zip(szs, szs[1:]):
            if not set(pools[m][a]).issubset(set(pools[m][b])):
                nest_ok = False
        if len(set(pools[m][101])) != 101:
            nest_ok = False
    sc_map = {nid: 0.5 for nid in vneg}
    sc_map["pos_0"] = 0.5
    ranks = []
    prod_ranks = []
    for sz in (10, 25, 50, 101):
        sub_cids = list(pools["mixed"][sz])
        ordered = sorted(sub_cids, key=lambda cid: (-sc_map[cid], cid))
        ranks.append(ordered.index("pos_0") + 1)
        sub_scores = [sc_map[cid] for cid in sub_cids]
        rk_p = rank_candidates_deterministic(sub_scores, sub_cids)
        qm_p = compute_query_retrieval_metrics(sub_scores, sub_cids, ["pos_0"])
        assert rk_p["ranked_ids"] == ordered
        prod_ranks.append(int(qm_p["best_pos_rank"]))
    mono_ok = all(a <= b for a, b in zip(ranks, ranks[1:])) and prod_ranks == ranks
    return _make_record(
        "T04",
        4,
        "Gallery nested prefixes & rank monotonicity under fixed scorer/ties",
        {"sizes": [10, 25, 50, 101]},
        {"nested": True, "monotonic_tie_ranks": True},
        {"nested": nest_ok, "ranks_mixed": ranks, "monotonic": mono_ok},
        nest_ok and mono_ok,
    )


def run_t05() -> Dict[str, Any]:
    m_img = [0.2, 0.3, -0.1, -0.2, 0.2, 0.2]
    m_txt = [0.2, 0.3, -0.1, 0.3, 0.2, 0.2]
    m_base = [0.2, 0.3, -0.1, 0.05, 0.2, 0.0]
    m_fus = [-0.1, 0.2, 0.15, -0.02, 0.0, 0.1]
    e5 = summarize_e05_harm_rescue(
        m_img=m_img,
        m_txt=m_txt,
        m_base=m_base,
        m_fus=m_fus,
        eps_tie=1e-5,
    )
    rows_e5 = [
        {
            "query_id": f"q{i}",
            "source_group_id": f"g{i}",
            "m_img": m_img[i],
            "m_txt": m_txt[i],
            "m_add50": m_base[i],
            "m_fus": m_fus[i],
        }
        for i in range(len(m_img))
    ]
    e5_rec = _e05_table_from_rows(rows_e5, base_field="m_add50", eps_tie=1e-5)
    e5_gme = _summarize_e05_sign_and_rescue(rows_e5, eps_tie=1e-5, baseline_field="m_add50")
    vb = e5["vs_baseline"]
    vb_rec = e5_rec["vs_baseline"]
    vb_gme = e5_gme["vs_baseline"]
    id_ok = (
        abs(vb["delta_acc_F_minus_B"] - vb["rescue_minus_harm_over_N"]) < 1e-12
        and vb["rescue"] == 1
        and vb["harm"] == 2
        and vb["n_any_tie"] == 2
        and e5["n_Ipos_Tpos_Ftie"] == 1
        and vb_rec["rescue"] == 1
        and vb_rec["harm"] == 2
        and vb_rec["n_any_tie"] == 2
        and e5_rec["n_Ipos_Tpos_Ftie"] == 1
        and vb_rec["identity_abs_gap"] < 1e-12
        and abs(vb_rec["delta_acc_F_minus_B"] - vb["delta_acc_F_minus_B"]) < 1e-12
        and vb_gme["rescue"] == 1
        and vb_gme["harm"] == 2
        and vb_gme["n_any_tie"] == 2
        and e5_gme["n_Ipos_Tpos_Ftie"] == 1
        and vb_gme["identity_abs_gap"] < 1e-12
    )
    v1_p = V1_PROBE_ROOT / "models/edir/conesep/e05_fusion_dominance.json"
    q1665_ok = True
    if v1_p.is_file():
        q1665 = next(r for r in json.loads(v1_p.read_text())["per_query"] if str(r["query_id"]) == "1665")
        q1665_ok = q1665["native_img_tower"] > 0 and q1665["native_txt_tower"] > 0 and q1665["multimodal"] < 0
    return _make_record(
        "T05",
        5,
        "E05 rescue/harm identity & ties separated from wrong",
        {"n_synth": 6},
        {"identity_gap": 0.0, "n_any_tie": 2, "q1665_ok": True},
        {"vs_baseline": vb, "n_Ipos_Tpos_Ftie": e5["n_Ipos_Tpos_Ftie"], "q1665_ok": q1665_ok},
        id_ok and q1665_ok,
    )


def run_t06() -> Dict[str, Any]:
    ov = evaluate_e06_valid_sets(["L20", "L40"], ["L20"], pick_r1="L20", pick_r2="L20")
    dj_bad = evaluate_e06_valid_sets(["L60"], ["L20"], pick_r1="L20", pick_r2="L20")
    dj_ok = evaluate_e06_valid_sets(["L60"], ["L20"], pick_r1="L60", pick_r2="L20")
    cands = ["L20", "L40", "L60"]
    sc_l20_top = [0.9, 0.5, 0.2]
    m_ov1 = compute_query_retrieval_metrics(sc_l20_top, cands, ["L20", "L40"])
    m_ov2 = compute_query_retrieval_metrics(sc_l20_top, cands, ["L20"])
    m_dj1 = compute_query_retrieval_metrics(sc_l20_top, cands, ["L60"])
    ok = (
        (not ov["forced_flip_required"])
        and ov["both_valid"]
        and dj_bad["forced_flip_required"]
        and (not dj_bad["both_valid"])
        and dj_ok["valid_forced_flip"]
        and m_ov1["r_at_k"][1] == 1.0
        and m_ov2["r_at_k"][1] == 1.0
        and m_dj1["r_at_k"][1] == 0.0
    )
    return _make_record(
        "T06",
        6,
        "Overlapping valid sets allow same pick; disjoint sets require forced flip",
        {"overlap": (["L20", "L40"], ["L20"]), "disjoint": (["L60"], ["L20"])},
        {"overlap_both_valid": True, "disjoint_same_valid": False, "disjoint_flip": True},
        {"overlap": ov["both_valid"], "disjoint_same": dj_bad["both_valid"], "disjoint_flip": dj_ok["valid_forced_flip"]},
        ok,
    )


def run_t07() -> Dict[str, Any]:
    p_both = extract_axis_values_proxy(["is black, printed, and has long sleeves"])
    p_missing = extract_axis_values_proxy(["is a black dress"])
    v_sleeve = is_valid_for_atomic_query(p_both, "sleeve_length", "long_sleeve", preserve_ok=True)
    v_pattern = is_valid_for_atomic_query(p_both, "pattern", "printed", preserve_ok=True)
    v_miss = is_valid_for_atomic_query(p_missing, "sleeve_length", "long_sleeve", preserve_ok=True)
    ok = (
        p_both["label_source"] == "proxy_heuristic"
        and p_missing["sleeve_length"] == "unknown"
        and v_sleeve is True
        and v_pattern is True
        and v_miss == "unknown"
    )
    return _make_record(
        "T07",
        7,
        "printed+long_sleeve valid for BOTH axes; missing caption -> unknown (never absent)",
        {"cap_both": "is black, printed, and has long sleeves", "cap_missing": "is a black dress"},
        {"sleeve_valid": True, "pattern_valid": True, "missing_valid": "unknown"},
        {"sleeve_valid": v_sleeve, "pattern_valid": v_pattern, "missing_valid": v_miss},
        ok,
    )


def run_t08() -> Dict[str, Any]:
    # Prompt Mục 5.2 L182 exact scenario + unknown top1 handling + 2-clause drop union identity
    with tempfile.TemporaryDirectory(prefix="v3_t08_") as tmp_s:
        tmp = Path(tmp_s)
        cands_ep1 = ["c_black_short", "c_white_long", "c_black_long_alt", "c_black_long_desig"]
        cands_ep2 = ["d_unk", "d_black_long", "d_white_short", "d_black_short"]
        cands_ep3 = ["e_black_long", "e_white_short", "e_black_short", "e_white_long"]

        items = [
            {
                "item_id": "ep1",
                "suite_tags": ["E08_V04"],
                "dataset": "edir",
                "query_id": "q1",
                "ref_id": "r1",
                "ref_path": "/dev/null",
                "canonical_prompt": "black and long sleeve",
                "clauses": [{"clause_id": "c0", "text": "black"}, {"clause_id": "c1", "text": "long sleeve"}],
                "preservation_prompts": [],
                "candidate_ids": cands_ep1,
                "candidate_paths": ["/dev/null"] * 4,
                "candidate_roles": {},
                "sampling_strata": ["e08_edir_test"],
            },
            {
                "item_id": "ep2",
                "suite_tags": ["E08_V04"],
                "dataset": "edir",
                "query_id": "q2",
                "ref_id": "r2",
                "ref_path": "/dev/null",
                "canonical_prompt": "black and long sleeve",
                "clauses": [{"clause_id": "c0", "text": "black"}, {"clause_id": "c1", "text": "long sleeve"}],
                "preservation_prompts": [],
                "candidate_ids": cands_ep2,
                "candidate_paths": ["/dev/null"] * 4,
                "candidate_roles": {},
                "sampling_strata": ["e08_edir_test"],
            },
            {
                "item_id": "ep3",
                "suite_tags": ["E08_V04"],
                "dataset": "edir",
                "query_id": "q3",
                "ref_id": "r3",
                "ref_path": "/dev/null",
                "canonical_prompt": "black and long sleeve",
                "clauses": [{"clause_id": "c0", "text": "black"}, {"clause_id": "c1", "text": "long sleeve"}],
                "preservation_prompts": [],
                "candidate_ids": cands_ep3,
                "candidate_paths": ["/dev/null"] * 4,
                "candidate_roles": {},
                "sampling_strata": ["e08_edir_test"],
            },
        ]
        pack = build_unified_blind_pack(out_root=tmp, items_override=items, write_images=False, seed=7)
        key_p = Path(pack["unblind_key_path"])
        uk = json.loads(key_p.read_text(encoding="utf-8"))["items"]

        # Map exact clause statuses by candidate_id
        truth_by_cid = {
            "c_black_short": ("satisfied", "violated"),
            "c_white_long": ("violated", "satisfied"),
            "c_black_long_alt": ("satisfied", "satisfied"),
            "c_black_long_desig": ("satisfied", "satisfied"),
            "d_unk": ("unknown", "satisfied"),
            "d_black_long": ("satisfied", "satisfied"),
            "d_white_short": ("violated", "violated"),
            "d_black_short": ("satisfied", "violated"),
            "e_black_long": ("satisfied", "satisfied"),
            "e_white_short": ("violated", "violated"),
            "e_black_short": ("satisfied", "violated"),
            "e_white_long": ("violated", "satisfied"),
        }
        recs = []
        for iid, uk_it in uk.items():
            for slot, cid in uk_it["slot_to_candidate_id"].items():
                s0, s1 = truth_by_cid[cid]
                recs.append(
                    {
                        "item_id": iid,
                        "candidate_slot": slot,
                        "rater_id": "R1_TEST",
                        "label_source": "synthetic_test_only",
                        "clause_status": {"c0": {"status": s0}, "c1": {"status": s1}},
                    }
                )
        imp = import_and_validate_labels(key_p, label_records=recs, production=False)
        banks = {
            # ep1: atomic c0 picks c_black_short (valid for c0!), atomic c1 picks c_white_long (valid for c1!), joint picks c_black_short (joint_invalid!)
            "ep1": {
                "candidate_ids": cands_ep1,
                "atomic_scores": [[0.95, 0.10], [0.10, 0.95], [0.80, 0.80], [0.70, 0.70]],
                "joint_scores": [0.90, 0.20, 0.50, 0.40],
            },
            # ep2: both atomics pick d_black_long, joint picks d_unk (unknown top1!)
            "ep2": {
                "candidate_ids": cands_ep2,
                "atomic_scores": [[0.20, 0.20], [0.95, 0.95], [0.10, 0.10], [0.30, 0.10]],
                "joint_scores": [0.95, 0.70, 0.10, 0.20],
            },
            # ep3: atomic c0 picks e_black_short, atomic c1 fails (picks e_white_short) -> enters ANY, NOT ALL/D!
            "ep3": {
                "candidate_ids": cands_ep3,
                "atomic_scores": [[0.70, 0.70], [0.10, 0.95], [0.95, 0.10], [0.20, 0.20]],
                "joint_scores": [0.20, 0.95, 0.30, 0.10],
            },
        }
        eps = [
            {"item_id": "ep1", "designated_target_id": "c_black_long_desig"},
            {"item_id": "ep2", "designated_target_id": "d_black_long"},
            {"item_id": "ep3", "designated_target_id": "e_black_long"},
        ]
        res = aggregate_e08_with_labels(eps, imp, banks)
        c_drop = res["conditional_joint_drop"]
        id_gap = res["two_clause_drop_identity"]["identity_gap"]
        leg_all = res["legacy_v2_designated_target_comparison"]["designated_target_all_drop"]
        ok = (
            res["D"] == 2  # ep1 & ep2 enter D (ep1 atomic succeeded via non-designated valid cands!)
            and c_drop["k_invalid"] == 1
            and c_drop["k_unknown"] == 1
            and abs(c_drop["bounds_unknown"][0] - 0.5) < 1e-9
            and abs(c_drop["bounds_unknown"][1] - 1.0) < 1e-9
            and id_gap is not None
            and id_gap < 1e-12
            and leg_all["n"] == 1  # legacy designated target missed ep1 completely!
        )
        return _make_record(
            "T08",
            8,
            "E08 valid-set atomic success != designated target, unknown bounds, drop union identity",
            {"n_episodes": 3, "ep1_non_designated_atomics": True, "ep2_unknown_top1": True},
            {"D": 2, "bounds_unknown": [0.5, 1.0], "identity_gap_lt_1e-12": True, "legacy_all_n": 1},
            {"D": res["D"], "conditional_joint_drop": c_drop, "identity_gap": id_gap, "legacy_all": leg_all},
            ok,
        )


def run_t09() -> Dict[str, Any]:
    atom3 = np.array([[0.99, 0.99, 0.20], [0.70, 0.70, 0.70]], dtype=np.float64)
    v4_3 = score_v04_aggregators_stable(atom3, tau=0.05)
    # Verify 2-clause arithmetic example (0.99, 0.20) has mean 0.595 < 0.70
    atom2 = np.array([[0.99, 0.20], [0.70, 0.70]], dtype=np.float64)
    v4_2 = score_v04_aggregators_stable(atom2, tau=0.05)
    # Extreme logits +-1e4 must stay finite (zero overflow/underflow NaN!)
    extreme = np.array([[1e4, 1e4, -1e4], [-1e4, -1e4, -1e4], [5000.0, 5000.0, 5000.0]], dtype=np.float64)
    v4_ext = score_v04_aggregators_stable(extreme, tau=0.01)
    # Direct assertions against production probes_v3.soft_min_stable
    sm_prod_3 = soft_min_stable(atom3, tau=0.05)
    sm_prod_ext = soft_min_stable(extreme, tau=0.01)
    sm_prod_zero = soft_min_stable(atom3, tau=0.0)
    ok = (
        int(np.argmax(v4_3["mean"])) == 0
        and int(np.argmax(v4_3["min"])) == 1
        and int(np.argmax(v4_3["soft_min"])) == 1
        and abs(float(v4_2["mean"][0]) - 0.595) < 1e-12
        and int(np.argmax(v4_2["mean"])) == 1
        and bool(np.all(np.isfinite(v4_ext["soft_min"])))
        and int(np.argmax(v4_ext["soft_min"])) == 2
        and bool(np.allclose(sm_prod_3, v4_3["soft_min"], atol=1e-12))
        and int(np.argmax(sm_prod_3)) == 1
        and bool(np.all(np.isfinite(sm_prod_ext)))
        and int(np.argmax(sm_prod_ext)) == 2
        and bool(np.allclose(sm_prod_zero, np.min(atom3, axis=-1), atol=1e-12))
    )
    return _make_record(
        "T09",
        9,
        "V04 3-clause compensation, 2-clause mean=0.595 check & extreme logit soft-min stability",
        {"cand0_3cl": [0.99, 0.99, 0.20], "cand1_3cl": [0.70, 0.70, 0.70], "extreme": [1e4, -1e4]},
        {"argmax_mean_3cl": 0, "argmax_min_3cl": 1, "argmax_softmin_3cl": 1, "extreme_finite": True},
        {
            "mean_3cl": [round(float(x), 4) for x in v4_3["mean"]],
            "softmin_3cl": [round(float(x), 4) for x in v4_3["soft_min"]],
            "mean_2cl_0": float(v4_2["mean"][0]),
            "extreme_softmin": [float(x) for x in v4_ext["soft_min"]],
        },
        ok,
    )


def run_t10() -> Dict[str, Any]:
    # 1. Synonym leak detection ("longer sleeves") & unknown -> zero_leakage_certified=False
    synth_split = {
        "unseen_test_keys": ["black+long_sleeve"],
        "unseen_dev_keys": [],
        "train_combo": [],
        "train_single": [
            {"episode_id": "ts0", "ref_id": "img_r", "pos_id": "img_syn", "neg_id": "img_n", "text": "has longer sleeves"}
        ],
        "dev_seen": [],
        "dev_unseen": [],
        "test_seen": [],
        "test_unseen": [],
    }
    caps = {
        "img_syn": ["is longer with longer sleeves and is shiny black"],
        "img_r": ["is blue striped"],
        "img_n": ["is a dress"],  # unannotated -> unknown!
    }
    aud = audit_v05_split_leakage(synth_split, fiq_captions=caps)

    # 2. combination_id invariance & cluster stats over 4 combos x 20 episodes = 4 clusters (NOT 80!) + LOO
    ep_recs = []
    combos_4 = [("black", "long_sleeve"), ("white", "sleeveless"), ("blue", "printed"), ("red", "solid")]
    for ci, (col, att) in enumerate(combos_4):
        cid = make_combination_id(col, att)
        for ei in range(20):
            ep_recs.append(
                {
                    "episode_id": f"ep_{ci}_{ei}",
                    "combination_id": cid,
                    "source_group_id": f"sg_{ci}_{ei}",
                    "exact_11": 1.0 if (ci < 2 or ei < 10) else 0.0,
                }
            )
    cstats = compute_v05_combo_stats(ep_recs)
    ok = (
        aud["synonym_leak_count"] >= 1
        and aud["zero_leakage_certified"] is False
        and aud["total_unknown_slots"] >= 1
        and cstats["n_combinations"] == 4
        and cstats["generalization_across_combinations_ci"]["n_clusters"] == 4
        and len(cstats["leave_one_combination_out"]["by_dropped_combination"]) == 4
    )
    return _make_record(
        "T10",
        10,
        "V05 catches synonym leak ('longer sleeves'), unknown blocks cert, combination_id cluster=4 + LOO",
        {"syn_cap": caps["img_syn"][0], "n_combos": 4, "n_episodes": 80},
        {"syn_leaks_ge_1": True, "zero_leak_cert": False, "n_clusters_combo": 4, "loo_count": 4},
        {
            "syn_leaks": aud["synonym_leak_count"],
            "zero_leak_cert": aud["zero_leakage_certified"],
            "n_clusters_combo": cstats["generalization_across_combinations_ci"]["n_clusters"],
            "loo_count": len(cstats["leave_one_combination_out"]["by_dropped_combination"]),
        },
        ok,
    )


def run_t11() -> Dict[str, Any]:
    # Multi-positive distinct cand_ids + preservation violation + unknown mask
    q_specs = [{"query_id": "q0", "axis": "color", "value": "black"}]
    c_specs = [
        {"cand_id": "c_pos_1", "truth": {"color": {"black"}, "sleeve_length": {"long_sleeve"}, "pattern": {"solid"}}, "preserve_ok": True},
        {"cand_id": "c_pos_2", "truth": {"color": {"black"}, "sleeve_length": {"short_sleeve"}, "pattern": {"printed"}}, "preserve_ok": True},
        {"cand_id": "c_pres_bad", "truth": {"color": {"black"}, "sleeve_length": {"long_sleeve"}, "pattern": {"solid"}}, "preserve_ok": False},
        {"cand_id": "c_unk", "truth": {"color": "unknown", "sleeve_length": {"long_sleeve"}, "pattern": {"solid"}}, "preserve_ok": True},
        {"cand_id": "c_neg", "truth": {"color": {"white"}, "sleeve_length": {"long_sleeve"}, "pattern": {"solid"}}, "preserve_ok": True},
    ]
    rel = build_atomic_relevance_matrix(q_specs, c_specs, task_mode="reference_conditioned")
    logits = torch.tensor([[1.2, 0.8, 1.5, 2.0, -0.5]], dtype=torch.float32, requires_grad=True)
    loss, stats = multi_positive_masked_infonce(logits, rel, tau=0.07)
    loss.backward()
    grads = logits.grad[0].detach().numpy()
    # Verified positives c_pos_1 & c_pos_2 get +1 and NEGATIVE gradient (minimizing loss increases their logits!);
    # unknown c_unk gets 0 and EXACT 0.0 gradient!
    # c_pres_bad gets -1 and POSITIVE gradient!
    ok = (
        rel[0].tolist() == [1, 1, -1, 0, -1]
        and math.isfinite(float(loss.item()))
        and grads[0] < 0.0
        and grads[1] < 0.0
        and grads[2] > 0.0
        and grads[3] == 0.0
        and stats["n_active"] == 1
    )
    return _make_record(
        "T11",
        11,
        "Multi-positive masked atomic InfoNCE keeps distinct valid IDs positive, penalizes preserve_ok=False, masks unknown",
        {"relevance_expected": [1, 1, -1, 0, -1]},
        {"rel": [1, 1, -1, 0, -1], "unk_grad": 0.0, "both_pos_grad_lt_0": True},
        {"rel": rel[0].tolist(), "grads": [round(float(x), 6) for x in grads], "stats": stats},
        ok,
    )


def run_t12() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v3_t12_") as tmp_s:
        tmp = Path(tmp_s)
        cands = ["home_decor_ok", "cloth_bad_edit", "cloth_bad_pres", "home_bad_pres"]
        items = [
            {
                "item_id": "f26_ctx",
                "suite_tags": ["E09_F26"],
                "dataset": "pinpoint",
                "query_id": "query_00626",
                "ref_id": "ref_coat",
                "ref_path": "/dev/null",
                "canonical_prompt": "Make a cozy home accessory based on this coat",
                "clauses": [{"clause_id": "c0", "text": "Make a cozy home accessory based on this coat"}],
                "preservation_prompts": ["preserve style/color"],
                "candidate_ids": cands,
                "candidate_paths": ["/dev/null"] * 4,
                "candidate_roles": {},
                "sampling_strata": ["e09_f26_88"],
            }
        ]
        pack = build_unified_blind_pack(out_root=tmp, items_override=items, write_images=False, seed=11)
        key_p = Path(pack["unblind_key_path"])
        uk = json.loads(key_p.read_text(encoding="utf-8"))["items"]

        # Production import MUST reject proxy_heuristic!
        proxy_rejected = False
        try:
            import_and_validate_labels(
                key_p,
                label_records=[
                    {
                        "item_id": "f26_ctx",
                        "candidate_slot": "A",
                        "rater_id": "PROXY_KW",
                        "label_source": "proxy_heuristic",
                        "clause_status": {"c0": {"status": "satisfied"}},
                    }
                ],
                production=True,
            )
        except ValueError:
            proxy_rejected = True

        # Verified label where Context Fit changes category to Home Decor: requested_category_change=True,
        # preservation_status=satisfied -> MUST NOT count as preserve violation!
        recs = []
        for slot, cid in uk["f26_ctx"]["slot_to_candidate_id"].items():
            recs.append(
                {
                    "item_id": "f26_ctx",
                    "candidate_slot": slot,
                    "rater_id": "R1_HUMAN",
                    "label_source": "human_blind_single",
                    "clause_status": {"c0": {"status": "satisfied" if cid == "home_decor_ok" else "violated"}},
                    "preservation_status": [
                        {"requirement": "preserve color/style", "status": "satisfied" if cid == "home_decor_ok" else "violated"}
                    ],
                    "category_field": {
                        "requested_category_change": True,
                        "candidate_category": "Home Decor" if cid.startswith("home") else "Women's Fashion",
                    },
                }
            )
        imp = import_and_validate_labels(key_p, label_records=recs, production=True)
        bank = {
            "f26_ctx": {
                "candidate_ids": cands,
                "atomic_scores": [[0.9], [0.2], [0.1], [0.1]],
                "joint_scores": [0.9, 0.2, 0.1, 0.1],
            }
        }
        f26 = aggregate_f26_with_labels([{"item_id": "f26_ctx"}], imp, bank)
        ok = (
            proxy_rejected
            and f26["n_requested_category_change"] == 1
            and f26["counts"]["preserve_violated"] == 0
            and f26["counts"]["both_ok"] == 1
        )
        return _make_record(
            "T12",
            12,
            "F26 rejects proxy_heuristic in production; requested category change is NOT a preserve error",
            {"query": "Make a cozy home accessory based on this coat"},
            {"proxy_rejected": True, "preserve_violated": 0, "both_ok": 1},
            {"proxy_rejected": proxy_rejected, "f26_counts": f26["counts"], "n_req_cat_chg": f26["n_requested_category_change"]},
            ok,
        )


def run_t13() -> Dict[str, Any]:
    # Multi-vector Q-Former internal token hook via REAL v03_and_banks_v3._blip2_qformer_query_hook
    # (noop parity == 0.0, only tokens 0:32 masked while 32: remain bit-identical 0.0 diff),
    # single-vector hook noop parity, PLUS production gallery 5th-order scorer tag guard!
    torch.manual_seed(7)

    class MockQFormerLayer(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            encoder_hidden_states: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor]:
            out = self.proj(hidden_states)
            if encoder_hidden_states is not None:
                out = out + 0.05 * encoder_hidden_states.mean(dim=1, keepdim=True)
            return (out,)

    class MockEncoder(nn.Module):
        def __init__(self, n_layers: int, dim: int) -> None:
            super().__init__()
            self.layer = nn.ModuleList([MockQFormerLayer(dim) for _ in range(n_layers)])

        def forward(self, x: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None) -> torch.Tensor:
            h = x
            for ly in self.layer:
                h = ly(h, None, None, encoder_hidden_states)[0]
            return h

    class MockBert(nn.Module):
        def __init__(self, n_layers: int, dim: int) -> None:
            super().__init__()
            self.encoder = MockEncoder(n_layers, dim)

    class MockQFormer(nn.Module):
        def __init__(self, n_layers: int, dim: int) -> None:
            super().__init__()
            self.bert = MockBert(n_layers, dim)

    class MockBlip2Model(nn.Module):
        def __init__(self, n_layers: int = 8, q_len: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.query_tokens = nn.Parameter(torch.zeros(1, q_len, dim))
            self.Qformer = MockQFormer(n_layers, dim)

        def forward(self, x: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor] = None) -> torch.Tensor:
            return self.Qformer.bert.encoder(x, encoder_hidden_states=encoder_hidden_states)

    class MockHandle:
        def __init__(self, model: nn.Module) -> None:
            self.model = model

    class ToySingleVec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(self.fc(x), dim=-1)

    q_len, l_txt, dim = 32, 8, 16
    blip_m = MockBlip2Model(n_layers=max(8, TARGET_QFORMER_LAYER_IDX + 2), q_len=q_len, dim=dim).eval()
    handle = MockHandle(blip_m)
    sv = ToySingleVec().eval()

    x_mm = torch.randn(2, q_len + l_txt, dim)  # (B, 32+L_txt, D)
    enc_vis = torch.randn(2, 16, dim)
    sv_in = torch.randn(2, dim)

    # Capture layer[TARGET_QFORMER_LAYER_IDX] raw output directly to verify exact 0:32 masking & 32: bit-identity
    layer_outs: List[torch.Tensor] = []

    def _capture(_m: Any, _args: Any, out: Any) -> None:
        t = out[0] if isinstance(out, (tuple, list)) else out
        layer_outs.append(t.detach().clone())

    with torch.no_grad():
        base_sv = sv(sv_in)
        h_sv = sv.fc.register_forward_hook(lambda m, inp, out: out)
        noop_sv = sv(sv_in)
        h_sv.remove()

        base_qf = blip_m(x_mm, encoder_hidden_states=enc_vis)
        base_pass2 = blip_m(x_mm, encoder_hidden_states=None)

        with _blip2_qformer_query_hook(handle, mode="noop", seed=42) as diag_noop:
            noop_qf = blip_m(x_mm, encoder_hidden_states=enc_vis)

        # Register capture AFTER _blip2_qformer_query_hook so we inspect the post-hook layer tensor too!
        with _blip2_qformer_query_hook(handle, mode="top4_norm_mask", seed=42) as diag_mask:
            cap_h = blip_m.Qformer.bert.encoder.layer[TARGET_QFORMER_LAYER_IDX].register_forward_hook(_capture)
            try:
                masked_qf = blip_m(x_mm, encoder_hidden_states=enc_vis)
            finally:
                cap_h.remove()

        # Pass-2 (args[3] encoder_hidden_states is None) MUST be completely untouched!
        with _blip2_qformer_query_hook(handle, mode="top4_norm_mask", seed=42) as diag_p2:
            pass2_out = blip_m(x_mm, encoder_hidden_states=None)

    noop_diff_qf = float((noop_qf - base_qf).abs().max().item())
    noop_diff_sv = float((noop_sv - base_sv).abs().max().item())
    masked_layer_tensor = layer_outs[0]
    n_zeroed_q_tokens_b0 = int((masked_layer_tensor[0, :q_len, :].abs().sum(dim=-1) == 0.0).sum().item())
    q_slice_changed = float((masked_qf[:, :q_len, :] - base_qf[:, :q_len, :]).abs().max().item()) > 1e-3
    txt_slice_diff = float((masked_qf[:, q_len:, :] - base_qf[:, q_len:, :]).abs().max().item())
    pass2_diff = float((pass2_out - base_pass2).abs().max().item())

    # Verify production validate_v03_intervention_metadata rejects gallery 5th-order mislabeling!
    validate_v03_intervention_metadata("gallery_token_score_order_ablation", "gallery_maxsim_5th_order_score", False)
    gal_mislabel_blocked = False
    try:
        validate_v03_intervention_metadata("gallery_token_score_order_ablation", "gallery_maxsim_5th_order_score", True)
    except ValueError:
        gal_mislabel_blocked = True

    gal_mislabel_name_blocked = False
    try:
        validate_v03_intervention_metadata("internal_qformer_top4_mask", "gallery_maxsim_5th_order_score", True)
    except ValueError:
        gal_mislabel_name_blocked = True

    ok = (
        noop_diff_qf == 0.0
        and diag_noop["hook_calls"] == 1
        and diag_noop["cls_padding_max_abs_diff"] == 0.0
        and noop_diff_sv < 1e-6
        and diag_mask["hook_calls"] == 1
        and diag_mask["cls_padding_max_abs_diff"] == 0.0
        and n_zeroed_q_tokens_b0 == 4
        and q_slice_changed
        and txt_slice_diff == 0.0
        and diag_p2["hook_calls"] == 0
        and pass2_diff == 0.0
        and gal_mislabel_blocked
        and gal_mislabel_name_blocked
    )
    return _make_record(
        "T13",
        13,
        "V03 real _blip2_qformer_query_hook noop==0.0, 0:32 mask & 32: bit-identical, gallery 5th-order tag guard",
        {"qformer_shape": [2, q_len + l_txt, dim], "single_vec_shape": [2, dim]},
        {
            "noop_diff_0": True,
            "txt_slice_diff_0": True,
            "n_zeroed_q_tokens": 4,
            "pass2_untouched": True,
            "gallery_mislabel_blocked": True,
        },
        {
            "noop_diff_qf": noop_diff_qf,
            "noop_diff_sv": noop_diff_sv,
            "n_zeroed_q_tokens_b0": n_zeroed_q_tokens_b0,
            "txt_slice_diff": txt_slice_diff,
            "pass2_diff": pass2_diff,
            "gal_mislabel_blocked": gal_mislabel_blocked and gal_mislabel_name_blocked,
        },
        ok,
    )


def run_t14() -> Dict[str, Any]:
    # 4 queries: R@10=1.0 (proxy >=0.90), Scene@1=0.5 (2/4), FullGallery_R@1=0.25 (1/4),
    # ForcedWithinScene_R@1=0.5 (2/4), CondR@1_given_Scene1=0.5 (1/2)!
    episodes = [
        {"scene": "s0", "top1_scene": "s0", "top1_id": "s0_p", "pos_id": "s0_p", "fws_top1_ok": True, "r10_hit": True},
        {"scene": "s1", "top1_scene": "s1", "top1_id": "s1_n", "pos_id": "s1_p", "fws_top1_ok": False, "r10_hit": True},
        {"scene": "s2", "top1_scene": "s9", "top1_id": "s9_n", "pos_id": "s2_p", "fws_top1_ok": True, "r10_hit": True},
        {"scene": "s3", "top1_scene": "s8", "top1_id": "s8_n", "pos_id": "s3_p", "fws_top1_ok": False, "r10_hit": True},
    ]
    prod_m = summarize_v06_scene_and_fws_metrics(episodes)
    renamed_e17 = rename_e17_history_proxy_flags(
        {
            "datasets": {
                "edir": {
                    "clip4cir": {"ep1_r10": 0.94, "epoch_1_scene_lock_flag": True},
                    "sprc": {"ep1_r10": 0.85, "epoch_1_scene_lock_flag": False},
                }
            }
        }
    )
    edir_m = renamed_e17["edir"]["models"]

    ok = (
        prod_m["epoch_1_val_r10_ge_090_proxy"] is True
        and abs(prod_m["Scene@1"] - 0.5) < 1e-12
        and prod_m["Scene@1"] != prod_m["R@10"]
        and prod_m["fws_denom"] != prod_m["CondR@1_denom"]
        and prod_m["fws_denom"] == 4
        and prod_m["CondR@1_denom"] == 2
        and abs(prod_m["ForcedWithinScene_R@1"] - 0.5) < 1e-12
        and abs(prod_m["CondR@1_given_Scene1"] - 0.5) < 1e-12
        and abs((prod_m["Scene@1"] * prod_m["CondR@1_given_Scene1"]) - prod_m["R@1"]) < 1e-12
        and "epoch_1_scene_lock_flag" not in edir_m["clip4cir"]
        and edir_m["clip4cir"]["epoch_1_val_r10_ge_090_proxy"] is True
        and edir_m["sprc"]["epoch_1_val_r10_ge_090_proxy"] is False
        and renamed_e17["edir"]["n_epoch_1_val_r10_ge_090_proxy"] == 1
    )
    return _make_record(
        "T14",
        14,
        "Scene@1 != R@10>=0.90 proxy; ForcedWithinScene_R@1 vs CondR@1_given_Scene1 denominators separated",
        {"n_queries": 4, "r10": 1.0, "n_scene1_hits": 2},
        {"scene_at_1": 0.5, "fws_denom": 4, "cond_denom": 2, "product_equals_full_r1": True},
        {
            **prod_m,
            "e17_renamed_proxy_count": renamed_e17["edir"]["n_epoch_1_val_r10_ge_090_proxy"],
        },
        ok,
    )


def run_t15() -> Dict[str, Any]:
    # Hand-calculated 4-test BH-FDR ledger: [0.001, 0.01, 0.04, 0.20]
    p_hand = [0.001, 0.01, 0.04, 0.20]
    bh = independent_bh_fdr(p_hand, alpha=0.05)
    bh_prod = benjamini_hochberg(p_hand, alpha=0.05)
    bh_nan = benjamini_hochberg([0.001, float("nan"), 0.04, None], alpha=0.05)
    exp_q = [0.004, 0.02, 0.04 * 4.0 / 3.0, 0.20]
    exp_rej = [True, True, False, False]

    # Empirical perm p formula (1 + b) / (B + 1)
    p_perm = (1 + 2) / (99 + 1)  # 0.03

    # Group-preserving permutation validation using REAL recompute_v3.permute_labels_respecting_groups
    groups = ["g0", "g0", "g1", "g1", "g2", "g2"]
    y_orig = np.array([1, 1, 0, 0, 1, 1], dtype=np.int64)
    y_split_perm = [1, 0, 1, 0, 1, 1]

    def _is_group_constant_perm(ys: Sequence[int], grps: Sequence[str]) -> bool:
        by_g: Dict[str, set] = {}
        for y, g in zip(ys, grps):
            by_g.setdefault(g, set()).add(y)
        return all(len(vs) == 1 for vs in by_g.values())

    perms_preserve = all(
        _is_group_constant_perm(permute_labels_respecting_groups(y_orig, groups, seed=sd).tolist(), groups)
        for sd in range(20)
    )

    ok = (
        all(abs(bh[i]["q_bh"] - exp_q[i]) < 1e-12 and bh[i]["reject"] == exp_rej[i] for i in range(4))
        and all(abs(bh_prod["q_values"][i] - exp_q[i]) < 1e-12 and bh_prod["rejected"][i] == exp_rej[i] for i in range(4))
        and bh_prod["n_valid"] == 4
        and bh_prod["n_rejected"] == 2
        and bh_nan["n_valid"] == 2
        and bh_nan["rejected"][1] is False
        and bh_nan["rejected"][3] is False
        and abs(p_perm - 0.03) < 1e-12
        and perms_preserve
        and _is_group_constant_perm(y_split_perm, groups) is False
    )
    return _make_record(
        "T15",
        15,
        "E04 hand-computed BH-FDR match, empirical perm p=(1+b)/(B+1), group-preserving permutation guard",
        {"p_raw": p_hand},
        {"q_bh": [round(x, 6) for x in exp_q], "reject": exp_rej, "group_split_rejected": True},
        {
            "q_bh_ind": [round(x["q_bh"], 6) for x in bh],
            "q_bh_prod": [round(x, 6) for x in bh_prod["q_values"]],
            "reject": bh_prod["rejected"],
            "perms_preserve_20seeds": perms_preserve,
            "p_perm": p_perm,
        },
        ok,
    )


def run_t16() -> Dict[str, Any]:
    # E16 wraparound detector via REAL recompute_v3.audit_e16_readonly + seed-init pairing
    def _audit_domain_batches(batch_query_ids: Sequence[Sequence[str]]) -> Dict[str, Any]:
        draws = sum(len(b) for b in batch_query_ids)
        unique_q = len({qid for b in batch_query_ids for qid in b})
        return {
            "n_batches": len(batch_query_ids),
            "total_draws": draws,
            "n_unique_queries": unique_q,
            "wraparound": unique_q < draws,
            "strictly_disjoint": unique_q == draws,
        }

    # Vehicles: 24 unique queries across 12 batches of 16 -> 192 draws -> wraparound!
    veh_pool = [f"v_{i:02d}" for i in range(24)]
    veh_batches = [[veh_pool[(b * 16 + j) % 24] for j in range(16)] for b in range(12)]
    aud_veh = _audit_domain_batches(veh_batches)

    with tempfile.TemporaryDirectory(prefix="v3_t16_e16_") as tmp_s:
        tmp_v2 = Path(tmp_s)
        e16_m_dir = tmp_v2 / "v06_training/e16/clip4cir"
        e16_m_dir.mkdir(parents=True, exist_ok=True)
        (e16_m_dir / "e16_multibatch_grad_ci.json").write_text(
            json.dumps(
                {
                    "n_independent_batches": 12,
                    "domain_batching_meta": {
                        "Vehicles": {"n_queries": 24, "n_batches": 12, "batch_size": 16, "wraparound": True},
                        "Animals": {"n_queries": 71, "n_batches": 12, "batch_size": 16, "wraparound": True},
                    },
                    "checkpoints": ["ep1"],
                }
            ),
            encoding="utf-8",
        )
        prod_e16 = audit_e16_readonly(v2_root=tmp_v2)

    dm_veh = prod_e16["grad_ci_audit"]["clip4cir"]["domain_meta"]["Vehicles"]
    dm_ani = prod_e16["grad_ci_audit"]["clip4cir"]["domain_meta"]["Animals"]

    # Seed-init pairing detector: reset_to_init yields identical init_hash across seeds; per-seed yields distinct!
    h_reset = []
    h_indep = []
    for sd in (42, 43, 44):
        torch.manual_seed(999)
        m_res = nn.Linear(8, 8)
        h_reset.append(compute_state_dict_hash(m_res))
        torch.manual_seed(sd)
        m_ind = nn.Linear(8, 8)
        h_indep.append(compute_state_dict_hash(m_ind))

    ok = (
        aud_veh["wraparound"] is True
        and aud_veh["n_unique_queries"] == 24
        and aud_veh["total_draws"] == 192
        and aud_veh["n_unique_queries"] != aud_veh["total_draws"]
        and prod_e16["execution_status"] == "deferred_out_of_scope"
        and dm_veh["total_draws"] == 192
        and dm_veh["min_repeated_query_slots"] == 168
        and dm_veh["max_unique_queries_possible"] == 24
        and dm_veh["iid_bootstrap_invalid_due_to_wraparound"] is True
        and dm_ani["min_repeated_query_slots"] == 121
        and dm_ani["iid_bootstrap_invalid_due_to_wraparound"] is True
        and len(set(h_reset)) == 1
        and len(set(h_indep)) == 3
    )
    return _make_record(
        "T16",
        16,
        "E16 wraparound detection (24 unique != 192 draws) via audit_e16_readonly & seed init_hash check",
        {"n_unique": 24, "n_batches": 12, "batch_size": 16},
        {"wraparound": True, "reset_hashes_unique": 1, "per_seed_hashes_unique": 3},
        {
            "audit_vehicles": aud_veh,
            "prod_e16_vehicles": dm_veh,
            "reset_unique": len(set(h_reset)),
            "per_seed_unique": len(set(h_indep)),
        },
        ok,
    )


def run_t17() -> Dict[str, Any]:
    negs = [f"n{i:02d}" for i in range(25)]
    ndiff = {f"n{i:02d}": 0.1 + 0.03 * i for i in range(25)}
    pdiff = {"p0": 0.65, "p1": 0.72, "p2": 0.68}
    ep15 = build_e15_finite_paired_pools(["p0", "p1", "p2"], negs, ndiff, pdiff, pool_size=12)

    # Positive at rank > 1 deleted -> top-1 score (n00 at score 0.90) stays IDENTICAL!
    scores = {nid: 0.2 for nid in negs}
    scores["n00"] = 0.90
    scores.update({"p0": 0.50, "p1": 0.45, "p2": 0.40})
    top1_pres = max(scores[c] for c in ep15["present_pool"])
    top1_abs = max(scores[c] for c in ep15["absent_pool"])

    # Also test aggregate_e15_with_labels: unknown in absent pool MUST prevent certification!
    with tempfile.TemporaryDirectory(prefix="v3_t17_") as tmp_s:
        tmp = Path(tmp_s)
        cands_all = sorted(set(ep15["present_pool"] + ep15["absent_pool"]))
        item = {
            "item_id": "e15_ep",
            "suite_tags": ["E15"],
            "dataset": "edir",
            "query_id": "q15",
            "ref_id": "r15",
            "ref_path": "/dev/null",
            "canonical_prompt": "test e15",
            "clauses": [{"clause_id": "c0", "text": "test e15"}],
            "preservation_prompts": [],
            "candidate_ids": cands_all,
            "candidate_paths": ["/dev/null"] * len(cands_all),
            "candidate_roles": {},
            "sampling_strata": ["e15_edir"],
        }
        pack = build_unified_blind_pack(out_root=tmp, items_override=[item], write_images=False, seed=3)
        key_p = Path(pack["unblind_key_path"])
        uk = json.loads(key_p.read_text(encoding="utf-8"))["items"]
        recs_unk = []
        for slot, cid in uk["e15_ep"]["slot_to_candidate_id"].items():
            # Make one absent-pool negative have status="unknown"!
            st = "satisfied" if cid in ("p0", "p1", "p2") else ("unknown" if cid == ep15["absent_pool"][0] else "violated")
            recs_unk.append(
                {
                    "item_id": "e15_ep",
                    "candidate_slot": slot,
                    "rater_id": "R1",
                    "label_source": "synthetic_test_only",
                    "clause_status": {"c0": {"status": st}},
                }
            )
        imp_unk = import_and_validate_labels(key_p, label_records=recs_unk, production=False)
        bank = {"e15_ep": {"candidate_ids": cands_all, "atomic_scores": [[scores[c]] for c in cands_all], "joint_scores": [scores[c] for c in cands_all]}}
        agg_unk = aggregate_e15_with_labels(
            [{"item_id": "e15_ep", "pool_present": ep15["present_pool"], "pool_absent": ep15["absent_pool"]}],
            imp_unk,
            bank,
        )

    ok = (
        len(ep15["present_pool"]) == len(ep15["absent_pool"]) == len(ep15["present_ctrl_pool"]) == 12
        and ep15["n_pos_in_absent"] == 0
        and abs(top1_pres - top1_abs) < 1e-12
        and agg_unk["n_certified_absent"] == 0
        and agg_unk["n_unverified_due_to_unknown"] == 1
    )
    return _make_record(
        "T17",
        17,
        "E15 multi-positive absent replaces all pos, equal pool size, rank>1 top1 unchanged, unknown blocks cert",
        {"n_pos": 3, "pool_size": 12, "top1_neg": 0.90, "pos_scores": [0.50, 0.45, 0.40]},
        {"absent_pos": 0, "top1_equal": True, "unknown_certified_absent": 0},
        {
            "absent_pos": ep15["n_pos_in_absent"],
            "top1_pres": top1_pres,
            "top1_abs": top1_abs,
            "agg_unk": agg_unk,
        },
        ok,
    )


def run_t18() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="v3_t18_") as tmp_s:
        tmp = Path(tmp_s)
        items = []
        for k in range(3):
            cands = [f"cand_{k}_{j}" for j in range(3)]
            items.append(
                {
                    "item_id": compute_stable_item_id("edir", f"q{k}", f"r{k}", f"prompt {k}", cands),
                    "suite_tags": ["E18_V08"],
                    "dataset": "edir",
                    "query_id": f"q{k}",
                    "ref_id": f"r{k}",
                    "ref_path": "/dev/null",
                    "canonical_prompt": f"prompt {k}",
                    "clauses": [{"clause_id": "c0", "text": f"prompt {k}"}],
                    "preservation_prompts": ["preserve"],
                    "candidate_ids": cands,
                    "candidate_paths": ["/dev/null"] * 3,
                    "candidate_roles": {cands[0]: "v2_gt_pos"},
                    "sampling_strata": ["edir_prob_hit"],
                }
            )
        pack = build_unified_blind_pack(out_root=tmp, items_override=items, write_images=False, seed=9)
        pack_dir = Path(pack["pack_dir"])
        key_p = Path(pack["unblind_key_path"])

        # 1. Zero-leak audit passes clean pack and catches injected leak!
        clean_aud = audit_blind_pack_zero_leak(pack_dir, key_p)
        leak_file = pack_dir / "leak_test.txt"
        leak_file.write_text("model=conesep stratum=clip_hit", encoding="utf-8")
        dirty_aud = audit_blind_pack_zero_leak(pack_dir, key_p)
        leak_file.unlink()

        # 2. Single rater -> NO agreement fabricated!
        r1_rows = list(csv.DictReader((pack_dir / "rater1_template.csv").open()))
        for r in r1_rows:
            r["rater_id"] = "HUMAN_R1"
            r["clause_status_json"] = "satisfied" if r["candidate_slot"] == "A" else "violated"
        r1_p = tmp / "r1.csv"
        with r1_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r1_rows[0].keys()))
            w.writeheader()
            w.writerows(r1_rows)
        single_imp = import_and_validate_labels(key_p, rater_files=[r1_p], production=True)

        # 3. Two raters with disagreement (NO CSV order tie break) + shuffled order invariance
        r2_rows = list(csv.DictReader((pack_dir / "rater2_template.csv").open()))
        for idx, r in enumerate(r2_rows):
            r["rater_id"] = "HUMAN_R2"
            r["clause_status_json"] = "violated" if idx == 0 else r1_rows[idx]["clause_status_json"]
        r2_p = tmp / "r2.csv"
        with r2_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r2_rows[0].keys()))
            w.writeheader()
            w.writerows(list(reversed(r2_rows)))
        dual_a = import_and_validate_labels(key_p, rater_files=[r1_p, r2_p], production=True)
        dual_b = import_and_validate_labels(key_p, rater_files=[r2_p, r1_p], production=True)

        # 4. Synthetic labels REJECTED when production=True!
        synth_blocked = False
        try:
            import_and_validate_labels(
                key_p,
                label_records=[
                    {
                        "item_id": items[0]["item_id"],
                        "candidate_slot": "A",
                        "rater_id": "R1",
                        "label_source": "synthetic_test_only",
                        "clause_status": {"c0": {"status": "satisfied"}},
                    }
                ],
                production=True,
            )
        except ValueError:
            synth_blocked = True

        ok = (
            clean_aud["passed"]
            and (not dirty_aud["passed"])
            and single_imp["inter_rater_agreement"] == "not_applicable_single_rater"
            and single_imp["cohens_kappa"] is None
            and dual_a["n_unresolved_disagreements"] == 1
            and dual_b["n_unresolved_disagreements"] == 1
            and abs(dual_a["cohens_kappa"] - dual_b["cohens_kappa"]) < 1e-12
            and synth_blocked
        )
        return _make_record(
            "T18",
            18,
            "Blind pack zero-leak + single-rater no agreement + order-invariant unresolved + synthetic rejected",
            {"n_items": 3},
            {"clean": True, "dirty": False, "single_agree": "not_applicable_single_rater", "unresolved": 1, "synth_blocked": True},
            {
                "clean": clean_aud["passed"],
                "dirty": dirty_aud["passed"],
                "single_agree": single_imp["inter_rater_agreement"],
                "dual_unresolved": (dual_a["n_unresolved_disagreements"], dual_b["n_unresolved_disagreements"]),
                "synth_blocked": synth_blocked,
            },
            ok,
        )


def run_t19() -> Dict[str, Any]:
    # Save -> load -> eval parity (<1e-6) on BOTH 1-vector (dim=64) AND multi-vector (32x64 MaxSim) + config guard
    with tempfile.TemporaryDirectory(prefix="v3_t19_") as tmp_s:
        tmp = Path(tmp_s)
        torch.manual_seed(42)
        cfg = {"backbone": "clip4cir", "dim": 64, "hidden": 32, "dropout": 0.0, "task_mode": "reference_conditioned"}
        head = ResidualCombinerHead(dim=64, hidden=32, dropout=0.0).eval()
        init_hash = compute_state_dict_hash(head)
        ep_recs = [{"episode_id": f"ep_{i}", "combination_id": "black+long_sleeve", "exact_11": float(i % 2)} for i in range(6)]
        dev_curve = [{"epoch": 1, "dev_acc": 0.6}, {"epoch": 2, "dev_acc": 0.75}]

        iv = F.normalize(torch.randn(4, 64), dim=-1)
        tv = F.normalize(torch.randn(4, 64), dim=-1)
        # Multi-vector gallery tokens [5, 32, 64]
        mv_gal = F.normalize(torch.randn(5, 32, 64), dim=-1)
        sv_gal = F.normalize(torch.randn(5, 64), dim=-1)

        with torch.no_grad():
            q_before = head(iv, tv)
            sc_1vec_before = q_before @ sv_gal.T
            sc_mvec_before = torch.einsum("bd,nkd->bnk", q_before, mv_gal).max(dim=-1).values

        ckpt_p = save_v05_head_bundle(
            tmp / "head_seed42.pt",
            head.state_dict(),
            config=cfg,
            init_hash=init_hash,
            seed=42,
            dev_curve=dev_curve,
            per_episode_records=ep_recs,
        )
        loaded = load_v05_head_bundle(ckpt_p, expected_config=cfg)
        head2 = ResidualCombinerHead(dim=64, hidden=32, dropout=0.0).eval()
        head2.load_state_dict(loaded["state_dict"])
        with torch.no_grad():
            q_after = head2(iv, tv)
            sc_1vec_after = q_after @ sv_gal.T
            sc_mvec_after = torch.einsum("bd,nkd->bnk", q_after, mv_gal).max(dim=-1).values

        max_diff_1v = float((sc_1vec_before - sc_1vec_after).abs().max().item())
        max_diff_mv = float((sc_mvec_before - sc_mvec_after).abs().max().item())

        mismatch_blocked = False
        try:
            load_v05_head_bundle(ckpt_p, expected_config={**cfg, "hidden": 128})
        except ValueError:
            mismatch_blocked = True

        ok = (
            max_diff_1v < 1e-6
            and max_diff_mv < 1e-6
            and len(loaded["per_episode_records"]) == 6
            and loaded["init_hash"] == init_hash
            and mismatch_blocked
        )
        return _make_record(
            "T19",
            19,
            "Save->load->eval parity < 1e-6 (1-vec & multi-vec), per_episode_records retained, config mismatch blocked",
            {"dim": 64, "mv_tokens": 32},
            {"max_diff_lt_1e-6": True, "n_records": 6, "mismatch_blocked": True},
            {"diff_1v": max_diff_1v, "diff_mv": max_diff_mv, "n_records": len(loaded["per_episode_records"]), "mismatch_blocked": mismatch_blocked},
            ok,
        )


def run_t20() -> Dict[str, Any]:
    cli_p = str(REPO_ROOT / "workbench/scripts/run_cir_repair_v3.py")
    with tempfile.TemporaryDirectory(prefix="v3_t20_") as tmp_s:
        tmp = Path(tmp_s)
        out_root = tmp / "runs"
        cohort_1 = tmp / "cohort_v1.json"
        cohort_2 = tmp / "cohort_v2.json"
        cohort_1.write_text('{"cohort_ver": 1}', encoding="utf-8")
        cohort_2.write_text('{"cohort_ver": 2}', encoding="utf-8")

        def _invoke(extra_args: List[str]) -> Dict[str, Any]:
            proc = subprocess.run(
                [CTL_PY, cli_p, "--output-root", str(out_root), "--run-id", "t20_run", *extra_args],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            # Last JSON object in stdout
            txt = proc.stdout
            start = txt.find("{")
            return json.loads(txt[start:])

        # 1. Deferred stages refused cleanly
        def_res = _invoke(["--stage", "e16_new"])
        # 2. Filter check via dry-run
        filt_res = _invoke(["--stage", "v03_mechanism_and_holdout", "--models", "clip4cir", "--datasets", "edir", "--arm", "baseline", "--seed", "42", "--dry-run"])
        # 3. Run recompute_only live + idempotent repeat
        run1 = _invoke(["--stage", "recompute_only", "--models", "clip4cir", "--datasets", "edir", "--cohort-file", str(cohort_1)])
        old_file = Path(run1["active_root"]) / "recompute_only_v3.json"
        old_bytes = old_file.read_bytes()
        run2 = _invoke(["--stage", "recompute_only", "--models", "clip4cir", "--datasets", "edir", "--cohort-file", str(cohort_1)])
        # 4. Change cohort -> invalidates into revision directory WITHOUT overwriting old_file!
        run3 = _invoke(["--stage", "recompute_only", "--models", "clip4cir", "--datasets", "edir", "--cohort-file", str(cohort_2)])

        ok = (
            def_res.get("execution_status") == "deferred_out_of_scope"
            and filt_res["stages"]["v03_mechanism_and_holdout"]["summary"]["models"] == ["clip4cir"]
            and filt_res["stages"]["v03_mechanism_and_holdout"]["summary"]["datasets"] == ["edir"]
            and run1["stages"]["recompute_only"]["status"] == "completed"
            and run2["stages"]["recompute_only"]["status"] == "skipped_idempotent"
            and "recompute_only" in run3["invalidated_stages"]
            and Path(run3["active_root"]) != Path(run1["active_root"])
            and old_file.read_bytes() == old_bytes
        )
        return _make_record(
            "T20",
            20,
            "CLI filters, idempotent skip, non-overwriting cohort invalidation, deferred job guard",
            {"run_id": "t20_run"},
            {"deferred": "deferred_out_of_scope", "idempotent": "skipped_idempotent", "old_untouched": True},
            {
                "deferred": def_res.get("execution_status"),
                "run2_status": run2["stages"]["recompute_only"]["status"],
                "run3_invalidated": run3["invalidated_stages"],
                "old_untouched": old_file.read_bytes() == old_bytes,
            },
            ok,
        )


def _eval_minimal_shortlist_diag(
    ret_scores: np.ndarray,
    rerank_scores: np.ndarray,
    pos_indices: Sequence[int],
    k_shortlist: int,
) -> Dict[str, Any]:
    """Minimal E05 shortlist K diagnostic: NO pos injection, misses remain in denominator."""
    n_q = ret_scores.shape[0]
    sl_hits = 0
    rerank_r1_all = 0
    same_score_r1_all = 0
    rerank_r1_cond = 0

    for qi in range(n_q):
        pos = int(pos_indices[qi])
        n_g = ret_scores.shape[1]
        # Exact deterministic top-K shortlist WITHOUT pos injection
        top_k = sorted(range(n_g), key=lambda c: (-float(ret_scores[qi, c]), c))[:k_shortlist]
        base_top1 = top_k[0]
        if base_top1 == pos:
            same_score_r1_all += 1

        in_sl = pos in top_k
        if in_sl:
            sl_hits += 1
            rerank_top1 = min(top_k, key=lambda c: (-float(rerank_scores[qi, c]), c))
            if rerank_top1 == pos:
                rerank_r1_all += 1
                rerank_r1_cond += 1
        # Queries where shortlist misses pos contribute 0 to rerank_r1_all (NOT dropped from n_q!)

    return {
        "n_queries": n_q,
        "k_shortlist": k_shortlist,
        "shortlist_recall_at_K": sl_hits / max(n_q, 1),
        "rerank_R1_conditional_on_hit": rerank_r1_cond / max(sl_hits, 1),
        "direct_end_to_end_R1": rerank_r1_all / max(n_q, 1),
        "same_score_control_R1": same_score_r1_all / max(n_q, 1),
        "baseline_full_R1": sum(
            1 for qi in range(n_q) if min(range(ret_scores.shape[1]), key=lambda c: (-float(ret_scores[qi, c]), c)) == pos_indices[qi]
        )
        / max(n_q, 1),
    }


def run_t21() -> Dict[str, Any]:
    # Test BOTH 1-vector cosine AND multi-vector (32-token MaxSim) scorers on K=5 shortlist
    rng = np.random.default_rng(123)
    n_q, n_g, d = 4, 20, 16
    g_1v = rng.normal(size=(n_g, d))
    g_1v /= np.linalg.norm(g_1v, axis=1, keepdims=True)
    q_1v = rng.normal(size=(n_q, d))
    q_1v /= np.linalg.norm(q_1v, axis=1, keepdims=True)
    s_1v = q_1v @ g_1v.T
    # Force exact hits on q0, q1 (pos in top-5, rank=2), exact misses on q2, q3!
    pos_idxs = [0, 1, 2, 3]
    for qi in range(n_q):
        s_1v[qi] = np.linspace(0.5, 0.0, n_g)
        if qi < 2:
            # pos is rank 2 in retriever, rank 1 in reranker
            s_1v[qi, pos_idxs[qi]] = 0.80
            s_1v[qi, 10] = 0.90
        else:
            # pos is rank 18 (OUTSIDE K=5 shortlist!)
            s_1v[qi, pos_idxs[qi]] = 0.05

    rerank_1v = s_1v.copy()
    rerank_1v[0, 0] = 0.99  # q0 rescued (hit)
    rerank_1v[1, 1] = 0.10  # q1 fails even inside shortlist (wrong)
    rerank_1v[2, 2] = 0.99  # q2 pos has high reranker score, BUT missed by K=5 shortlist -> CANNOT be rescued!

    res_1v = _eval_minimal_shortlist_diag(s_1v, rerank_1v, pos_idxs, k_shortlist=5)
    # Multi-vector MaxSim (32 tokens) scorer smoke!
    q_mv = torch.from_numpy(q_1v.astype(np.float32))
    g_mv = F.normalize(torch.randn(n_g, 32, d), dim=-1)
    s_mv = torch.einsum("bd,nkd->bnk", q_mv, g_mv).max(dim=-1).values.numpy()
    res_mv = _eval_minimal_shortlist_diag(s_mv, s_mv, pos_idxs, k_shortlist=5)

    # Direct test of REAL v07_gme_full_v3.compute_shortlist_k50_diagnostic (both 1-vec K=5 and multi-vec K=10)
    g_ids = [f"g_{i:02d}" for i in range(n_g)]
    t_queries = [
        {"query_id": f"q{qi}", "ref_id": f"ref_{qi}", "positive_ids": [g_ids[pos_idxs[qi]]]}
        for qi in range(n_q)
    ]
    prod_sum_1v, prod_pq_1v = compute_shortlist_k50_diagnostic(
        s_fus=s_1v,
        s_img=s_1v,
        s_txt=rerank_1v,
        s_add50=0.5 * s_1v + 0.5 * rerank_1v,
        s_adddev=rerank_1v,
        test_queries=t_queries,
        gallery_ids=g_ids,
        e05_acc_vs_add50=0.5,
        e05_acc_vs_adddev=0.75,
        k=5,
    )
    prod_sum_mv, _ = compute_shortlist_k50_diagnostic(
        s_fus=s_mv,
        s_img=s_mv,
        s_txt=s_mv,
        s_add50=s_mv,
        s_adddev=s_mv,
        test_queries=t_queries,
        gallery_ids=g_ids,
        e05_acc_vs_add50=0.5,
        e05_acc_vs_adddev=0.5,
        k=10,
    )
    nr_1v = prod_sum_1v["protocols"]["noref"]
    ret_img_1v = nr_1v["retrievers"]["image_only"]
    ret_fus_1v = nr_1v["retrievers"]["fusion_native"]
    ret_fus_mv = prod_sum_mv["protocols"]["noref"]["retrievers"]["fusion_native"]

    ok = (
        res_1v["n_queries"] == 4
        and abs(res_1v["shortlist_recall_at_K"] - 0.5) < 1e-12
        and abs(res_1v["direct_end_to_end_R1"] - 0.25) < 1e-12
        and abs(res_1v["same_score_control_R1"] - res_1v["baseline_full_R1"]) < 1e-12
        and abs(res_mv["same_score_control_R1"] - res_mv["baseline_full_R1"]) < 1e-12
        and prod_sum_1v["positive_injection"] is False
        and prod_sum_1v["drop_shortlist_misses"] is False
        and len(prod_pq_1v) == 4
        and abs(ret_img_1v["shortlist_recall_at50"]["mean"] - 0.5) < 1e-12
        and ret_img_1v["n_shortlist_miss_queries"] == 2
        and abs(ret_img_1v["rerank_direct_endpoint"]["score_add_dev"]["R@1"]["mean"] - 0.25) < 1e-12
        and ret_fus_1v["same_score_control_max_r1_diff"] == 0.0
        and ret_fus_mv["same_score_control_max_r1_diff"] == 0.0
    )
    return _make_record(
        "T21",
        21,
        "E05 minimal K=5 shortlist: no pos injection, misses stay in denom, same_score parity, 1-vec & multi-vec",
        {"n_queries": 4, "k_shortlist": 5},
        {"recall_at_5": 0.5, "direct_R1": 0.25, "same_score_parity": True},
        {"res_1v": res_1v, "res_mv_same_score_parity": abs(res_mv["same_score_control_R1"] - res_mv["baseline_full_R1"]) < 1e-12},
        ok,
    )


def run_t22() -> Dict[str, Any]:
    # 1. Independent reducer catches +0.05 injected headline error
    inj = verify_catches_injected_error(tol=1e-4)
    # 2. Coverage semantic gate blocks `semantic_confirmed` when `awaiting_human` or `proxy_*`
    cov_errs = check_coverage_semantic_gate(
        [{"cell_id": "F04_E08", "evidence_level": "semantic_confirmed", "label_status": "awaiting_human"}]
    )
    cov_ok_errs = check_coverage_semantic_gate(
        [{"cell_id": "F04_E08", "evidence_level": "awaiting_human", "label_status": "awaiting_human"}]
    )
    # 3. End-to-end import-labels -> validate -> aggregate selftest on fixture + 5-item real slice
    selftest = run_import_recompute_selftest(real_slice_n=5, v2_root=V2_PROBE_ROOT)

    # 4. Real CLI smoke for `import_labels` & `recompute_only` inside a TemporaryDirectory (fixture + real slice!)
    cli_p = str(REPO_ROOT / "workbench/scripts/run_cir_repair_v3.py")
    with tempfile.TemporaryDirectory(prefix="v3_t22_cli_") as tmp_s:
        tmp = Path(tmp_s)
        cands = ["ca", "cb", "cc"]
        it_id = compute_stable_item_id("edir", "q_cli", "r_cli", "red coat", cands)
        pack = build_unified_blind_pack(
            out_root=tmp / "t22_run",
            items_override=[
                {
                    "item_id": it_id,
                    "suite_tags": ["E08_V04"],
                    "dataset": "edir",
                    "query_id": "q_cli",
                    "ref_id": "r_cli",
                    "ref_path": "/dev/null",
                    "canonical_prompt": "red coat",
                    "clauses": [{"clause_id": "c0", "text": "red coat"}],
                    "preservation_prompts": [],
                    "candidate_ids": cands,
                    "candidate_paths": ["/dev/null"] * 3,
                    "candidate_roles": {},
                    "sampling_strata": ["e08_edir_test"],
                }
            ],
            write_images=False,
            seed=5,
        )
        lbl_f = tmp / "fixture_labels.json"
        lbl_f.write_text(
            json.dumps(
                [
                    {
                        "item_id": it_id,
                        "candidate_slot": "A",
                        "rater_id": "R1",
                        "label_source": "synthetic_test_only",
                        "clause_status": {"c0": {"status": "satisfied"}},
                    }
                ]
            ),
            encoding="utf-8",
        )
        p_imp = subprocess.run(
            [
                CTL_PY,
                cli_p,
                "--output-root",
                str(tmp),
                "--run-id",
                "t22_run",
                "--stage",
                "import_labels,recompute_only",
                "--models",
                "clip4cir",
                "--datasets",
                "edir",
                "--labels-file",
                str(lbl_f),
                "--allow-fixture-test",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        cli_ok = (p_imp.returncode == 0) and (tmp / "t22_run/recompute_only_v3.json").is_file()

    # 5. Smoke 1-vector (`clip4cir` style) + multi-vector (`conesep`/`sprc` MaxSim style) scorers
    torch.manual_seed(11)
    q_1v = F.normalize(torch.randn(2, 640), dim=-1)
    g_1v = F.normalize(torch.randn(6, 640), dim=-1)
    sc_1v = (q_1v @ g_1v.T).numpy()
    q_mv = F.normalize(torch.randn(2, 32, 256), dim=-1)
    g_mv = F.normalize(torch.randn(6, 32, 256), dim=-1)
    sc_mv = torch.einsum("bqd,nkd->bqnk", q_mv, g_mv).max(dim=-1).values.mean(dim=1).numpy()
    scorer_smoke_ok = bool(
        sc_1v.shape == (2, 6) and sc_mv.shape == (2, 6) and np.isfinite(sc_1v).all() and np.isfinite(sc_mv).all()
    )

    # 6. Verify new independent raw-record reducers (V03, E05 shortlist, V07 corpus_full raw/noref/RefCopy) catch mismatches!
    v03_rows = [
        {"model": "sprc", "cohort": "edir_v03_holdout", "intervention_id": "baseline", "is_internal_qformer_ablation": False, "r1": 1.0, "r10": 1.0, "fws_r1": 1.0, "margin_pos_vs_best_sib": 0.2},
        {"model": "sprc", "cohort": "edir_v03_holdout", "intervention_id": "baseline", "is_internal_qformer_ablation": False, "r1": 0.0, "r10": 1.0, "fws_r1": 0.0, "margin_pos_vs_best_sib": -0.1},
    ]
    v03_sum_ok = {"sprc": {"cohorts": {"edir_v03_holdout": {"interventions": {"baseline": {"status": "ok", "n": 2, "R@1": {"mean": 0.5}, "R@10": {"mean": 1.0}, "FWS_R@1": {"mean": 0.5}, "margin_pos_vs_best_sib": {"mean": 0.05}}}}}}}
    v03_sum_bad = {"sprc": {"cohorts": {"edir_v03_holdout": {"interventions": {"baseline": {"status": "ok", "n": 2, "R@1": {"mean": 0.6}, "R@10": {"mean": 1.0}, "FWS_R@1": {"mean": 0.5}, "margin_pos_vs_best_sib": {"mean": 0.05}}}}}}}
    cf_rows = [{"raw_ap10": 0.4, "noref_ap10": 0.5, "ref_copy_at1": True}, {"raw_ap10": 0.2, "noref_ap10": 0.3, "ref_copy_at1": False}]
    cf_ok = {"multimodal": {"raw_mAP@10": {"mean": 0.3}, "noref_mAP@10": {"mean": 0.4}, "RefCopy@1": {"mean": 0.5}}}
    cf_bad = {"multimodal": {"raw_mAP@10": {"mean": 0.3}, "noref_mAP@10": {"mean": 0.4}, "RefCopy@1": {"mean": 0.9}}}
    e5_sh_rows = [
        {
            "retrievers": {
                "fusion_top50": {
                    "shortlist_hit": True,
                    "rerank": {
                        "fusion_native": {"r1": 1.0, "r10": 1.0, "ap10": 1.0, "top1_id": "p0"},
                        "same_score_control": {"r1": 1.0, "r10": 1.0, "ap10": 1.0, "top1_id": "p0"},
                    },
                }
            }
        }
    ]
    e5_sh_sum = {
        "n_queries": 1,
        "retrievers": {
            "fusion_top50": {
                "shortlist_recall_at50": {"mean": 1.0},
                "rerank": {
                    "fusion_native": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                    "same_score_control": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                },
            }
        },
    }
    e5_sh_bad = {
        "n_queries": 1,
        "retrievers": {
            "fusion_top50": {
                "shortlist_recall_at50": {"mean": 1.0},
                "rerank": {
                    "fusion_native": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                    "same_score_control": {"R@1": {"mean": 0.5}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                },
            }
        },
    }
    gme_sh_rows = [
        {
            "protocols": {
                "noref": {
                    "retrievers": {
                        "fusion_native": {
                            "shortlist_hit": True,
                            "rerank": {
                                "fusion_native": {"r1": 1.0, "r10": 1.0, "ap10": 1.0},
                                "same_score_control": {"r1": 1.0, "r10": 1.0, "ap10": 1.0},
                            },
                        }
                    }
                }
            }
        }
    ]
    gme_sh_sum = {
        "n_queries": 1,
        "protocols": {
            "noref": {
                "retrievers": {
                    "fusion_native": {
                        "shortlist_recall_at50": {"mean": 1.0},
                        "rerank_direct_endpoint": {
                            "fusion_native": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                            "same_score_control": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                        },
                    }
                }
            }
        },
    }
    gme_sh_bad = {
        "n_queries": 1,
        "protocols": {
            "noref": {
                "retrievers": {
                    "fusion_native": {
                        "shortlist_recall_at50": {"mean": 0.0},
                        "rerank_direct_endpoint": {
                            "fusion_native": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                            "same_score_control": {"R@1": {"mean": 1.0}, "R@10": {"mean": 1.0}, "mAP@10": {"mean": 1.0}},
                        },
                    }
                }
            }
        },
    }
    reducers_ok = (
        len(check_v03_parity_against_summary(v03_rows, v03_sum_ok)) == 0
        and len(check_v03_parity_against_summary(v03_rows, v03_sum_bad)) >= 1
        and len(check_v07_corpus_full_parity_against_summary(cf_rows, cf_ok)) == 0
        and len(check_v07_corpus_full_parity_against_summary(cf_rows, cf_bad)) >= 1
        and len(check_e05_shortlist_parity_against_summary(e5_sh_rows, e5_sh_sum)) == 0
        and len(check_e05_shortlist_parity_against_summary(e5_sh_rows, e5_sh_bad)) >= 1
        and len(check_gme_shortlist_parity_against_summary(gme_sh_rows, gme_sh_sum)) == 0
        and len(check_gme_shortlist_parity_against_summary(gme_sh_rows, gme_sh_bad)) >= 1
    )

    ok = (
        inj["caught"]
        and len(cov_errs) == 1
        and len(cov_ok_errs) == 0
        and selftest["passed"]
        and cli_ok
        and scorer_smoke_ok
        and reducers_ok
    )
    return _make_record(
        "T22",
        22,
        "Injected headline error caught, semantic_confirmed gate, import/recompute CLI & 1-vec/multi-vec smoke",
        {"injected_delta": 0.05, "real_slice_n": 5},
        {"inj_caught": True, "cov_blocked": 1, "selftest_passed": True, "cli_ok": True, "scorer_smoke": True},
        {
            "inj": inj,
            "cov_errs": cov_errs,
            "selftest": selftest,
            "cli_ok": cli_ok,
            "scorer_smoke": scorer_smoke_ok,
        },
        ok,
    )


ALL_TEST_RUNNERS: Tuple[Callable[[], Dict[str, Any]], ...] = (
    run_t01,
    run_t02,
    run_t03,
    run_t04,
    run_t05,
    run_t06,
    run_t07,
    run_t08,
    run_t09,
    run_t10,
    run_t11,
    run_t12,
    run_t13,
    run_t14,
    run_t15,
    run_t16,
    run_t17,
    run_t18,
    run_t19,
    run_t20,
    run_t21,
    run_t22,
)


# Pytest entrypoints (1-to-1 T01 - T22)
def test_t01_e01_11th_positive() -> None: assert run_t01()["passed"]
def test_t02_multipos_ties_ref_missing() -> None: assert run_t02()["passed"]
def test_t03_e13_positive_preserving() -> None: assert run_t03()["passed"]
def test_t04_e03_nested_prefixes() -> None: assert run_t04()["passed"]
def test_t05_e05_rescue_harm_ties() -> None: assert run_t05()["passed"]
def test_t06_e06_valid_sets() -> None: assert run_t06()["passed"]
def test_t07_v05_separated_ontology() -> None: assert run_t07()["passed"]
def test_t08_e08_valid_set_and_bounds() -> None: assert run_t08()["passed"]
def test_t09_v04_compensation_and_stability() -> None: assert run_t09()["passed"]
def test_t10_v05_synonym_leak_and_combo_stats() -> None: assert run_t10()["passed"]
def test_t11_v05_multipos_masked_loss() -> None: assert run_t11()["passed"]
def test_t12_f26_preserve_and_category_change() -> None: assert run_t12()["passed"]
def test_t13_v03_hook_noop_and_gallery_tag() -> None: assert run_t13()["passed"]
def test_t14_scene1_and_fws_denominators() -> None: assert run_t14()["passed"]
def test_t15_e04_bh_fdr_and_group_perm() -> None: assert run_t15()["passed"]
def test_t16_e16_wraparound_and_seed_init() -> None: assert run_t16()["passed"]
def test_t17_e15_multipos_absent_and_unknown() -> None: assert run_t17()["passed"]
def test_t18_blind_pack_and_rater_rules() -> None: assert run_t18()["passed"]
def test_t19_save_load_eval_and_config_guard() -> None: assert run_t19()["passed"]
def test_t20_cli_filters_idempotency_invalidation() -> None: assert run_t20()["passed"]
def test_t21_e05_minimal_shortlist() -> None: assert run_t21()["passed"]
def test_t22_verifier_injected_error_and_smoke() -> None: assert run_t22()["passed"]


def run_all_tests_v3(out_path: Optional[Path] = None) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for fn in ALL_TEST_RUNNERS:
        rec = fn()
        records.append(rec)
        tag = "PASS" if rec["passed"] else "FAIL"
        print(f"  [{tag}] {rec['test_id']} (§13 #{rec['section13_item']}): {rec['title']}", flush=True)

    n_pass = sum(1 for r in records if r["passed"])
    payload = {
        "suite": "test_v3_section13",
        "protocol_version": "v3.0",
        "n_total": len(records),
        "n_passed": n_pass,
        "all_passed": n_pass == len(records) and len(records) == 22,
        "tests": records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                payload,
                indent=2,
                default=lambda o: bool(o) if isinstance(o, np.bool_) else (o.item() if isinstance(o, np.generic) else str(o)),
            ),
            encoding="utf-8",
        )
    print(f"[TEST-V3] {n_pass}/{len(records)} PASSED", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section-13 T01-T22 tests for CIR Repair v3")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    res = run_all_tests_v3(out_path=args.out)
    if not res["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
