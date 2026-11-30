#!/usr/bin/env python3
"""Known-Answer Logic Unit Tests for ALL Critical v2 Measurement & Metric Functions.

MUST pass 100% BEFORE any expensive GPU inference or training dispatch!
Implements all required known-answer tests from CIR_prompt_rerun_v2.md (Section 9.1):
  UT01: E01 11th positive invariance (11 positives, #11 has highest score, qrels shuffle invariance)
  UT02: E03 strict prefix nesting, zero duplicates, exact cardinality after category mask, monotonic ties
  UT03: E05 rescue/harm identity `Acc(F)-Acc(B) == (rescue-harm)/N` + tie sensitivity + ConeSep/EDIR q1665
  UT04: E06 overlapping vs strictly disjoint valid sets (natural darker vs one-step-darker ladder)
  UT05: E07 negation polarity validation (rejects sleeveless!=collar, unverified neg0) + exact 2x2+tie sum
  UT06: E08 any vs all denominator separation (`A pass, B fail, A+B fail`) + `drop_any == drop_A+drop_B-drop_both`
  UT07: V04 compensation logic (`(0.99,0.99,0.20)` vs `(0.70,0.70,0.70)` -> mean fails, min & soft-min pass)
  UT08: E15 multi-positive finite fully-judged equal-size present/absent pools + neg->neg control
  UT09: E18 zero-leak blind check, duplicate-rater guard, no CSV-order tie break, weighted HT + cluster CI
  UT10: E02 active/inactive extra-neg mask & off-diagonal false-negative InfoNCE gradient isolation
  UT11: E01 zero-shift degenerate NaN handling & best_mag_ratio / is_zero_shift presence
  UT12: V05 seen_test_keys ⊆ train_combo_keys & train ∩ unseen == ∅ (+ dev/style coverage)
  UT13: E03 multi-positive exact finite-population hypergeometric null & multi-seed obs_fold averaging
  UT14: E13 independent list check + exact size-matched random pool containing pi
  UT15: E14 CSLS self-similarity exclusion vs naive biased r_t

Saves full structured `{test_id, input, expected, actual, passed}` to `manifest/unit_test_results.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.worker_eval import _tangent_displacement_metrics  # noqa: E402
from workbench.probes_v2 import V1_PROBE_ROOT, V2_PROBE_ROOT  # noqa: E402


# ---------------------------------------------------------------------------
# Pure Reusable v2 Core Scoring & Reduction Primitives (tested right here!)
# ---------------------------------------------------------------------------

def compute_e01_all_positives(
    q_vec: np.ndarray,
    r_vec: np.ndarray,
    pos_ids: Sequence[str],
    pos_scores: Sequence[float],
    pos_vecs: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Order-invariant E01 over ALL valid positives (fixes v1's pos_ids[:10] truncation!)."""
    assert len(pos_ids) == len(pos_scores) == len(pos_vecs) and len(pos_ids) > 0
    per_pos = []
    for pid, sc, pv in zip(pos_ids, pos_scores, pos_vecs):
        g = _tangent_displacement_metrics(r_vec, q_vec, pv)
        per_pos.append({"pos_id": str(pid), "score": float(sc), **g})
    # Deterministic tie-break by (-score, pos_id) -> 100% invariant to qrels list order!
    best = min(per_pos, key=lambda x: (-x["score"], x["pos_id"]))
    non_deg = [x for x in per_pos if not x["degenerate_zero_delta"]]
    return {
        "n_positives": len(per_pos),
        "best_pos_id": best["pos_id"],
        "best_pos_score": best["score"],
        "best_tangent_cos": best.get("tangent_cos"),
        "best_mag_ratio": best.get("mag_ratio_geodesic"),
        "is_zero_shift": bool(best.get("degenerate_zero_delta")),
        "macro_tangent_cos": float(np.mean([x["tangent_cos"] for x in non_deg])) if non_deg else float("nan"),
        "macro_mag_ratio": float(np.mean([x["mag_ratio_geodesic"] for x in non_deg])) if non_deg else float("nan"),
        "per_pos": sorted(per_pos, key=lambda x: x["pos_id"]),
    }


def build_e03_nested_prefixes(
    valid_neg_ids: Sequence[str],
    hard_ranked_neg_ids: Sequence[str],
    pos_ids: Sequence[str],
    sizes: Sequence[int],
    seed: int,
    mixed_hard_frac: float = 0.5,
) -> Dict[str, Dict[int, List[str]]]:
    """Build ONE fixed permutation per mode (random/hard/mixed) so pools are strictly nested prefixes."""
    pos_list = sorted(set(pos_ids))
    pos_set = set(pos_list)
    vneg = sorted(set(valid_neg_ids) - pos_set)
    vneg_set = set(vneg)
    hard_clean = [x for x in hard_ranked_neg_ids if x in vneg_set]
    hard_seen = set(hard_clean)
    hard_full = hard_clean + [x for x in vneg if x not in hard_seen]

    rng = np.random.default_rng(seed)
    rand_order = [vneg[int(i)] for i in rng.permutation(len(vneg))]

    # Interleave hard and random deterministically without duplicates -> ONE unique sequence for mixed!
    mixed_seq: List[str] = []
    seen_m = set()
    hi, ri = 0, 0
    step = 0
    n_tot = len(vneg)
    while len(mixed_seq) < n_tot:
        want_hard = ((step * mixed_hard_frac) - int(step * mixed_hard_frac) < mixed_hard_frac) if mixed_hard_frac == 0.5 else ((step % 2) == 0)
        want_hard = (step % 2 == 0) if abs(mixed_hard_frac - 0.5) < 1e-9 else (rng.random() < mixed_hard_frac)
        picked = False
        if want_hard:
            while hi < len(hard_full):
                cand = hard_full[hi]
                hi += 1
                if cand not in seen_m:
                    seen_m.add(cand)
                    mixed_seq.append(cand)
                    picked = True
                    break
        if not picked:
            while ri < len(rand_order):
                cand = rand_order[ri]
                ri += 1
                if cand not in seen_m:
                    seen_m.add(cand)
                    mixed_seq.append(cand)
                    picked = True
                    break
        if not picked:
            while hi < len(hard_full):
                cand = hard_full[hi]
                hi += 1
                if cand not in seen_m:
                    seen_m.add(cand)
                    mixed_seq.append(cand)
                    break
        step += 1

    max_pool = len(pos_list) + len(vneg)
    out: Dict[str, Dict[int, List[str]]] = {"random": {}, "hard": {}, "mixed": {}}
    for mode, seq in [("random", rand_order), ("hard", hard_full), ("mixed", mixed_seq)]:
        for sz in sorted(sizes):
            if sz > max_pool or sz < len(pos_list):
                continue
            n_neg_need = sz - len(pos_list)
            pool = pos_list + seq[:n_neg_need]
            assert len(pool) == sz and len(set(pool)) == sz
            out[mode][sz] = pool
    return out


def summarize_e05_harm_rescue(
    m_img: Sequence[float],
    m_txt: Sequence[float],
    m_base: Sequence[float],
    m_fus: Sequence[float],
    eps_tie: float = 1e-5,
) -> Dict[str, Any]:
    """Exact 2-sided E05 sign table, tie accounting, and rescue/harm decomposition."""
    n = len(m_fus)
    assert len(m_img) == len(m_txt) == len(m_base) == n and n > 0

    def _sgn(x: float) -> str:
        if x > eps_tie:
            return "+"
        if x < -eps_tie:
            return "-"
        return "0"

    sign_cube: Dict[str, int] = {}
    n_it_pos = 0
    n_ppp_neg = 0
    n_ppp_tie = 0
    n_synergy = 0
    # Harm/rescue vs baseline B on non-ties (and full with ties separated)
    rescue = harm = both_ok = both_bad = any_tie = 0
    n_non_tie_bf = 0
    for mi, mt, mb, mf in zip(m_img, m_txt, m_base, m_fus):
        si, st, sf = _sgn(mi), _sgn(mt), _sgn(mf)
        sb = _sgn(mb)
        k = f"I{si}_T{st}_F{sf}"
        sign_cube[k] = sign_cube.get(k, 0) + 1
        if si == "+" and st == "+":
            n_it_pos += 1
            if sf == "-":
                n_ppp_neg += 1
            elif sf == "0":
                n_ppp_tie += 1
        if si == "-" and st == "-" and sf == "+":
            n_synergy += 1
        if sb == "0" or sf == "0":
            any_tie += 1
        else:
            n_non_tie_bf += 1
            if sb == "-" and sf == "+":
                rescue += 1
            elif sb == "+" and sf == "-":
                harm += 1
            elif sb == "+" and sf == "+":
                both_ok += 1
            else:
                both_bad += 1

    acc_f_nt = (both_ok + rescue) / max(n_non_tie_bf, 1)
    acc_b_nt = (both_ok + harm) / max(n_non_tie_bf, 1)
    return {
        "n_total": n,
        "eps_tie": eps_tie,
        "sign_cube": sign_cube,
        "n_Ipos_Tpos": n_it_pos,
        "n_Ipos_Tpos_Fneg": n_ppp_neg,
        "n_Ipos_Tpos_Ftie": n_ppp_tie,
        "f29_cond_rate_strict_neg": n_ppp_neg / max(n_it_pos, 1),
        "f29_uncond_rate_strict_neg": n_ppp_neg / n,
        "f29_v1_le0_rate": (n_ppp_neg + n_ppp_tie) / max(n_it_pos, 1),
        "n_synergy_Ineg_Tneg_Fpos": n_synergy,
        "vs_baseline": {
            "n_non_tie": n_non_tie_bf,
            "n_any_tie": any_tie,
            "rescue": rescue,
            "harm": harm,
            "both_right": both_ok,
            "both_wrong": both_bad,
            "acc_F_non_tie": acc_f_nt,
            "acc_B_non_tie": acc_b_nt,
            "delta_acc_F_minus_B": acc_f_nt - acc_b_nt,
            "rescue_minus_harm_over_N": (rescue - harm) / max(n_non_tie_bf, 1),
        },
    }


def evaluate_e06_valid_sets(
    valid_set_r1: Sequence[str],
    valid_set_r2: Sequence[str],
    pick_r1: str,
    pick_r2: str,
) -> Dict[str, Any]:
    """Check natural valid-set satisfaction vs strictly disjoint forced-flip requirement."""
    s1, s2 = set(valid_set_r1), set(valid_set_r2)
    disjoint = len(s1 & s2) == 0 and len(s1) > 0 and len(s2) > 0
    ok1 = pick_r1 in s1
    ok2 = pick_r2 in s2
    return {
        "valid_sets_disjoint": disjoint,
        "forced_flip_required": disjoint,
        "ok_r1": ok1,
        "ok_r2": ok2,
        "both_valid": ok1 and ok2,
        "same_choice": pick_r1 == pick_r2,
        "valid_forced_flip": disjoint and ok1 and ok2 and (pick_r1 != pick_r2),
    }


def evaluate_e07_pair(
    has_X_a: bool,
    has_X_b: bool,
    attr_scope_a: str,
    attr_scope_b: str,
    target_attr: str,
    score_pos_a: float,
    score_pos_b: float,
    score_neg_a: float,
    score_neg_b: float,
    eps_tie: float = 1e-5,
) -> Dict[str, Any]:
    """Validate polarity labels & compute strict bidirectional E07 outcome."""
    valid_pair = (
        attr_scope_a == target_attr
        and attr_scope_b == target_attr
        and (has_X_a != has_X_b)
    )
    if not valid_pair:
        return {"valid_pair": False, "reason": "polarity_or_scope_mismatch"}
    # Orient so cand_with has_X=True, cand_wo has_X=False
    if has_X_a:
        m_pos = score_pos_a - score_pos_b
        m_neg = score_neg_b - score_neg_a
    else:
        m_pos = score_pos_b - score_pos_a
        m_neg = score_neg_a - score_neg_b
    tie_pos = abs(m_pos) <= eps_tie
    tie_neg = abs(m_neg) <= eps_tie
    ok_pos = m_pos > eps_tie
    ok_neg = m_neg > eps_tie
    if tie_pos or tie_neg:
        cat = "tie"
    elif ok_pos and ok_neg:
        cat = "strict_bidirectional_ok"
    elif ok_pos and not ok_neg:
        cat = "stay_same_on_withX"
    elif (not ok_pos) and ok_neg:
        cat = "stay_same_on_absentX"
    else:
        cat = "wrong_flip_both"
    return {
        "valid_pair": True,
        "m_pos": float(m_pos),
        "m_neg": float(m_neg),
        "ok_pos": ok_pos,
        "ok_neg": ok_neg,
        "outcome": cat,
    }


def compute_e08_any_all_and_4state(
    clause_records: Sequence[Dict[str, Any]],
    four_state_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Separate ANY vs ALL clause pass denominators AND verify exact 4-state drop identity."""
    n_any = d_any = n_all = d_all = 0
    for r in clause_records:
        c_pass = [bool(x) for x in r["clause_pass"]]
        f_pass = bool(r["full_pass"])
        if any(c_pass):
            n_any += 1
            if not f_pass:
                d_any += 1
        if all(c_pass) and len(c_pass) > 0:
            n_all += 1
            if not f_pass:
                d_all += 1

    # 4-state on D (where top1 of A satisfies A AND top1 of B satisfies B)
    D = [r for r in four_state_records if r["top1_A_ok"] and r["top1_B_ok"]]
    nD = len(D)
    st_cnt = {"00": 0, "10": 0, "01": 0, "11": 0}
    for r in D:
        st_cnt[r["pick_AB"]] += 1
    drop_A = (st_cnt["00"] + st_cnt["01"]) / max(nD, 1)
    drop_B = (st_cnt["00"] + st_cnt["10"]) / max(nD, 1)
    drop_both = st_cnt["00"] / max(nD, 1)
    drop_any = (st_cnt["00"] + st_cnt["10"] + st_cnt["01"]) / max(nD, 1)
    return {
        "any_drop": {"k": d_any, "n": n_any, "rate": d_any / max(n_any, 1)},
        "all_drop": {"k": d_all, "n": n_all, "rate": d_all / max(n_all, 1)},
        "four_state_on_D": {
            "D": nD,
            "N": len(four_state_records),
            "D_over_N": nD / max(len(four_state_records), 1),
            "state_counts": st_cnt,
            "exact_11": st_cnt["11"] / max(nD, 1),
            "drop_A": drop_A,
            "drop_B": drop_B,
            "drop_both": drop_both,
            "drop_any": drop_any,
            "drop_identity_gap": abs(drop_any - (drop_A + drop_B - drop_both)),
        },
    }


def score_v04_aggregators(atomic_scores: np.ndarray, tau: float = 0.05) -> Dict[str, np.ndarray]:
    """Compute mean, min, and clause-count-normalized soft-min `-tau * log(mean_j exp(-s_j / tau))`."""
    # atomic_scores: [N_cand, M_clauses]
    s_mean = np.mean(atomic_scores, axis=-1)
    s_min = np.min(atomic_scores, axis=-1)
    # Numerically stable logsumexp(-s / tau) - log(M)
    scaled = -atomic_scores / tau
    m_max = np.max(scaled, axis=-1, keepdims=True)
    lse = m_max.squeeze(-1) + np.log(np.mean(np.exp(scaled - m_max), axis=-1))
    s_softmin = -tau * lse
    return {"mean": s_mean, "min": s_min, "soft_min": s_softmin}


def build_e15_finite_paired_pools(
    pos_ids: Sequence[str],
    verified_neg_ids: Sequence[str],
    neg_difficulties: Dict[str, float],
    pos_difficulties: Dict[str, float],
    pool_size: int,
) -> Dict[str, Any]:
    """Construct equal-size fully-judged present, present-control (neg->neg), and absent pools."""
    p_list = sorted(set(pos_ids))
    n_list = [x for x in verified_neg_ids if x not in set(p_list)]
    assert len(n_list) >= pool_size + len(p_list)
    # Present pool = ALL verified positives + (pool_size - len(p_list)) verified negatives
    n_bg = pool_size - len(p_list)
    assert n_bg >= len(p_list)
    bg_negs = n_list[:n_bg]
    reserve_negs = n_list[n_bg:]
    present_pool = p_list + bg_negs

    # Absent pool: replace EVERY verified positive with the closest-difficulty reserve negative!
    used_res = set()
    repl_negs = []
    for pid in p_list:
        td = pos_difficulties.get(pid, 0.5)
        cand = min((x for x in reserve_negs if x not in used_res), key=lambda x: abs(neg_difficulties.get(x, 0.5) - td))
        used_res.add(cand)
        repl_negs.append(cand)
    absent_pool = repl_negs + bg_negs

    # Control present pool: replace len(p_list) background negatives with difficulty-matched reserve negatives!
    ctrl_keep_bg = bg_negs[len(p_list):]
    ctrl_swap_out = bg_negs[:len(p_list)]
    used_ctrl = set()
    ctrl_repl = []
    for nid in ctrl_swap_out:
        td = neg_difficulties.get(nid, 0.5)
        cand = min((x for x in reserve_negs if x not in used_ctrl), key=lambda x: abs(neg_difficulties.get(x, 0.5) - td))
        used_ctrl.add(cand)
        ctrl_repl.append(cand)
    present_ctrl_pool = p_list + ctrl_repl + ctrl_keep_bg

    return {
        "pool_size": pool_size,
        "present_pool": present_pool,
        "present_ctrl_pool": present_ctrl_pool,
        "absent_pool": absent_pool,
        "n_pos_in_present": len(set(present_pool) & set(p_list)),
        "n_pos_in_present_ctrl": len(set(present_ctrl_pool) & set(p_list)),
        "n_pos_in_absent": len(set(absent_pool) & set(p_list)),
    }


def score_e18_ratings_v2(
    ratings_rows: Sequence[Dict[str, str]],
    sealed_meta: Dict[str, Dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-stage multi-rater scorer with duplicate-rater guard, unresolved ties, & Horvitz-Thompson weighted CI."""
    seen_pairs = set()
    by_item: Dict[str, List[Tuple[str, str]]] = {}
    dup_errors = []
    for row in ratings_rows:
        iid = row["item_id"].strip()
        rid = row["rater_id"].strip()
        lbl = row["label"].strip()
        if not rid or not lbl:
            continue
        if (iid, rid) in seen_pairs:
            dup_errors.append((iid, rid))
            continue
        seen_pairs.add((iid, rid))
        by_item.setdefault(iid, []).append((rid, lbl))

    # Resolve consensus WITHOUT CSV-order tie-breaking!
    resolved: Dict[str, str] = {}
    n_unresolved = 0
    for iid, pairs in sorted(by_item.items()):
        cnts: Dict[str, int] = {}
        for _, l in pairs:
            cnts[l] = cnts.get(l, 0) + 1
        max_c = max(cnts.values())
        winners = sorted(l for l, c in cnts.items() if c == max_c)
        if len(winners) == 1:
            resolved[iid] = winners[0]
        else:
            resolved[iid] = "unresolved"
            n_unresolved += 1

    # Stratified Horvitz-Thompson weighted prevalence & stratified-cluster bootstrap CI for each label
    by_stratum: Dict[str, List[Tuple[str, str, float, str]]] = {}
    for iid, meta in sealed_meta.items():
        if iid not in resolved:
            continue
        st = meta["stratum"]
        wt = float(meta["sampling_weight"])
        cl = str(meta["cluster_id"])
        by_stratum.setdefault(st, []).append((iid, resolved[iid], wt, cl))

    all_labels = sorted({l for l in resolved.values()})
    tot_w = sum(wt for rows in by_stratum.values() for _, _, wt, _ in rows)
    ht_point = {
        lbl: sum(wt for rows in by_stratum.values() for _, l, wt, _ in rows if l == lbl) / max(tot_w, 1e-12)
        for lbl in all_labels
    }
    rng = np.random.default_rng(seed)
    boot_vals: Dict[str, List[float]] = {lbl: [] for lbl in all_labels}
    for _ in range(n_boot):
        num = {lbl: 0.0 for lbl in all_labels}
        den = 0.0
        for st, rows in by_stratum.items():
            # Resample clusters within each stratum!
            by_cl: Dict[str, List[Tuple[str, str, float]]] = {}
            for iid, l, wt, cl in rows:
                by_cl.setdefault(cl, []).append((iid, l, wt))
            cls = sorted(by_cl.keys())
            picks = rng.integers(0, len(cls), size=len(cls))
            for pi in picks:
                for _, l, wt in by_cl[cls[int(pi)]]:
                    num[l] += wt
                    den += wt
        for lbl in all_labels:
            boot_vals[lbl].append(num[lbl] / max(den, 1e-12))
    ht_ci = {
        lbl: {
            "point": ht_point[lbl],
            "ci_low": float(np.quantile(boot_vals[lbl], 0.025)),
            "ci_high": float(np.quantile(boot_vals[lbl], 0.975)),
        }
        for lbl in all_labels
    }
    return {
        "duplicate_rater_blocked": len(dup_errors),
        "n_items_rated": len(resolved),
        "n_unresolved_ties": n_unresolved,
        "resolved_labels": resolved,
        "ht_weighted_prevalence_ci": ht_ci,
    }


def _hypgeom_tail_gt9(N_tot: int, M_bad: int, k_draw: int) -> float:
    """Exact P(HypGeom(N_tot, M_bad, k_draw) >= 10), i.e., P(best_pos_rank > 10)."""
    if M_bad <= 9 or k_draw <= 9:
        return 0.0
    if k_draw >= N_tot:
        return 1.0 if M_bad > 9 else 0.0
    p_le9 = 0.0
    log_denom = math.lgamma(N_tot + 1) - math.lgamma(k_draw + 1) - math.lgamma(N_tot - k_draw + 1)
    for x in range(0, min(10, M_bad + 1, k_draw + 1)):
        if k_draw - x > N_tot - M_bad:
            continue
        lp = (
            math.lgamma(M_bad + 1) - math.lgamma(x + 1) - math.lgamma(M_bad - x + 1)
            + math.lgamma(N_tot - M_bad + 1) - math.lgamma(k_draw - x + 1) - math.lgamma(N_tot - M_bad - k_draw + x + 1)
            - log_denom
        )
        p_le9 += math.exp(lp)
    return max(0.0, min(1.0, 1.0 - p_le9))


def compute_e03_exact_null_and_crossfit(
    m_full: Sequence[int],
    n_pos_list: Sequence[int],
    groups: Sequence[str],
    zp_by_seed: Sequence[Sequence[float]],
    ng: int,
    sz: int,
    n_folds: int = 5,
) -> Dict[str, Any]:
    """Multi-positive exact finite-population hypergeometric null + multi-seed cross-fit OOS null."""
    n_q = len(m_full)
    assert len(n_pos_list) == len(groups) == n_q and n_q > 0
    assert len(zp_by_seed) > 0 and all(len(z) == n_q for z in zp_by_seed)

    per_q_zp_null = []
    per_q_rk_null = []
    for mf, np_i in zip(m_full, n_pos_list):
        n_dist = max(0, ng - int(np_i))
        k_draw = max(0, min(n_dist, sz - int(np_i)))
        per_q_zp_null.append(_hypgeom_tail_gt9(n_dist, int(mf), k_draw))
        per_q_rk_null.append(1.0 + int(mf) * (k_draw / max(n_dist, 1)))

    u_groups = sorted(set(groups))
    g2fold = {g: i % n_folds for i, g in enumerate(u_groups)}
    oos_preds = []
    oos_obs = []
    oos_errs = []
    n_seeds = len(zp_by_seed)
    for f_i in range(n_folds):
        tr_idx = [j for j in range(n_q) if g2fold[groups[j]] != f_i]
        te_idx = [j for j in range(n_q) if g2fold[groups[j]] == f_i]
        if not tr_idx or not te_idx:
            continue
        pred_fold = float(np.mean([per_q_zp_null[j] for j in tr_idx]))
        # Multi-seed averaging across ALL seeds on held-out fold!
        obs_fold = float(np.mean([zp_by_seed[s][j] for s in range(n_seeds) for j in te_idx]))
        oos_preds.append(pred_fold)
        oos_obs.append(obs_fold)
        oos_errs.append(obs_fold - pred_fold)

    return {
        "null_a_exact_finite_pop_ZeroPos10": float(np.mean(per_q_zp_null)),
        "null_a_exact_finite_pop_mean_rank": float(np.mean(per_q_rk_null)),
        "oos_preds": oos_preds,
        "oos_obs": oos_obs,
        "oos_mean_obs": float(np.mean(oos_obs)) if oos_obs else float("nan"),
        "oos_mean_pred": float(np.mean(oos_preds)) if oos_preds else float("nan"),
        "oos_mean_err": float(np.mean(oos_errs)) if oos_errs else float("nan"),
    }


def build_e13_size_matched_random_pool(
    ng: int,
    target_pool_size: int,
    pos_indices: Sequence[int],
    seed: int = 42,
) -> np.ndarray:
    """Construct exact size-matched random control pool GUARANTEED to contain every positive in pos_indices."""
    pset = sorted(set(int(p) for p in pos_indices))
    assert 0 < len(pset) <= target_pool_size <= ng
    n_neg_need = target_pool_size - len(pset)
    pset_set = set(pset)
    rng = np.random.default_rng(seed)
    # Sample uniformly without replacement from distractors [0..ng) \ pset
    avail_neg = np.array([i for i in range(ng) if i not in pset_set], dtype=np.int64)
    neg_draw = rng.choice(avail_neg, size=n_neg_need, replace=False)
    pool = np.concatenate([np.array(pset, dtype=np.int64), neg_draw])
    assert len(pool) == target_pool_size and len(set(pool.tolist())) == target_pool_size
    assert pset_set.issubset(set(pool.tolist()))
    return pool


def build_e13_independent_pred_pool(
    gal_pred_labels: Sequence[str],
    target_label: str,
) -> np.ndarray:
    """Build predicted category pool strictly from independent gallery predictions (NEVER injects oracle qrels!)."""
    return np.array([i for i, lbl in enumerate(gal_pred_labels) if lbl == target_label], dtype=np.int64)


def compute_nontransductive_csls_rt(
    g_flat: np.ndarray,
    cal_idxs: Sequence[int],
    k: int = 10,
    exclude_self: bool = True,
) -> np.ndarray:
    """Compute CSLS neighborhood density r_t against cal_idxs, optionally masking self-similarity."""
    g = np.asarray(g_flat, dtype=np.float64)
    cal = np.asarray(cal_idxs, dtype=np.int64)
    sim_c = g @ g[cal].T  # [N, |cal|]
    if exclude_self:
        cal_pos = {int(ci): j for j, ci in enumerate(cal.tolist())}
        for row_i in range(g.shape[0]):
            if row_i in cal_pos:
                sim_c[row_i, cal_pos[row_i]] = -1e9
    k_eff = min(k, cal.shape[0] - (1 if exclude_self else 0))
    assert k_eff >= 1
    part = np.partition(sim_c, -k_eff, axis=-1)[:, -k_eff:]
    return part.mean(axis=-1)


# ---------------------------------------------------------------------------
# Execute ALL 15 Mandatory Known-Answer Unit Tests!
# ---------------------------------------------------------------------------

def run_all_unit_tests(out_dir: Path) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []

    def _rec(tid: str, desc: str, inp: Any, exp: Any, act: Any, ok: bool) -> None:
        results.append({"test_id": tid, "description": desc, "input": inp, "expected": exp, "actual": act, "passed": bool(ok)})
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {tid}: {desc}", flush=True)

    # UT01: E01 11th positive invariance
    r_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    q_v = np.array([math.cos(0.4), math.sin(0.4), 0.0], dtype=np.float64)
    pids = [f"pos_{i:02d}" for i in range(11)]
    scores = [0.20 + 0.01 * i for i in range(10)] + [0.95]  # #11 has highest score!
    pvecs = [np.array([math.cos(0.5), 0.0, math.sin(0.5)]) for _ in range(10)] + [np.array([math.cos(0.2), math.sin(0.2), 0.0])]
    res_orig = compute_e01_all_positives(q_v, r_v, pids, scores, pvecs)
    perm = [10, 3, 7, 1, 9, 0, 5, 2, 8, 4, 6]
    res_shuf = compute_e01_all_positives(q_v, r_v, [pids[i] for i in perm], [scores[i] for i in perm], [pvecs[i] for i in perm])
    ok1 = (
        res_orig["best_pos_id"] == "pos_10"
        and res_shuf["best_pos_id"] == "pos_10"
        and abs(res_orig["best_tangent_cos"] - 1.0) < 1e-6
        and abs(res_orig["macro_tangent_cos"] - res_shuf["macro_tangent_cos"]) < 1e-12
    )
    _rec("UT01_E01_11th_positive", "11 positives (#11 best), qrels order invariance",
         {"n_pos": 11, "score_pos_10": 0.95}, {"best_pos_id": "pos_10", "order_invariant": True},
         {"orig_best": res_orig["best_pos_id"], "shuf_best": res_shuf["best_pos_id"], "macro_diff": abs(res_orig["macro_tangent_cos"] - res_shuf["macro_tangent_cos"])}, ok1)

    # UT02: E03 strict prefix nesting + ties monotonicity
    vneg = [f"neg_{i:03d}" for i in range(100)]
    hard_ord = [f"neg_{i:03d}" for i in range(99, -1, -1)]
    pools = build_e03_nested_prefixes(vneg, hard_ord, ["pos_0"], sizes=[10, 25, 50, 101], seed=42)
    nest_ok = True
    for m in ("random", "hard", "mixed"):
        szs = sorted(pools[m].keys())
        for a, b in zip(szs, szs[1:]):
            if not set(pools[m][a]).issubset(set(pools[m][b])):
                nest_ok = False
        if set(pools[m][101]) != set(vneg + ["pos_0"]):
            nest_ok = False
    # Fixed tie scores -> expanding pool can NEVER improve best-pos rank!
    sc_map = {nid: 0.5 for nid in vneg}
    sc_map["pos_0"] = 0.5
    ranks_m = []
    for sz in [10, 25, 50, 101]:
        p = pools["mixed"][sz]
        ordered = sorted(p, key=lambda cid: (-sc_map[cid], cid))
        ranks_m.append(ordered.index("pos_0") + 1)
    mono_ok = all(r1 <= r2 for r1, r2 in zip(ranks_m, ranks_m[1:]))
    _rec("UT02_E03_prefix_nesting_ties", "Strict subset nesting, full equality, monotonic ties",
         {"sizes": [10, 25, 50, 101]}, {"nested": True, "monotonic_tie_ranks": True},
         {"nested": nest_ok, "tie_ranks_mixed": ranks_m, "monotonic": mono_ok}, nest_ok and mono_ok)

    # UT03: E05 rescue/harm identity + ConeSep/EDIR query 1665 regression
    e5_u = summarize_e05_harm_rescue(
        m_img=[0.2, 0.3, -0.1, -0.2, 0.2, 0.2],
        m_txt=[0.2, 0.3, -0.1, 0.3, 0.2, 0.2],
        m_base=[0.2, 0.3, -0.1, 0.05, 0.2, 0.0],
        m_fus=[-0.1, 0.2, 0.15, -0.02, 0.0, 0.1],
        eps_tie=1e-5,
    )
    vb = e5_u["vs_baseline"]
    id_ok = abs(vb["delta_acc_F_minus_B"] - vb["rescue_minus_harm_over_N"]) < 1e-12 and vb["rescue"] == 1 and vb["harm"] == 2 and e5_u["n_Ipos_Tpos_Ftie"] == 1
    # Regression check on real v1 ConeSep/EDIR query 1665
    v1_e5 = json.loads((V1_PROBE_ROOT / "models/edir/conesep/e05_fusion_dominance.json").read_text())
    q1665 = next(r for r in v1_e5["per_query"] if str(r["query_id"]) == "1665")
    q1665_ok = q1665["native_img_tower"] > 0 and q1665["native_txt_tower"] > 0 and q1665["multimodal"] < 0 and q1665["score_add_native"] > 0
    _rec("UT03_E05_rescue_harm_q1665", "Acc(F)-Acc(B)==(rescue-harm)/N, tie accounting & ConeSep q1665 regression",
         {"n_synth": 6, "q1665_id": "1665"}, {"identity_exact": True, "rescue": 1, "harm": 2, "q1665_I+_T+_F-": True},
         {"vs_baseline": vb, "q1665": q1665, "q1665_ok": q1665_ok}, id_ok and q1665_ok)

    # UT04: E06 overlapping vs strictly disjoint valid sets
    ov = evaluate_e06_valid_sets(["L20", "L40"], ["L20"], pick_r1="L20", pick_r2="L20")
    dj = evaluate_e06_valid_sets(["L60"], ["L20"], pick_r1="L60", pick_r2="L20")
    ok4 = (not ov["forced_flip_required"] and ov["both_valid"] and dj["forced_flip_required"] and dj["valid_forced_flip"])
    _rec("UT04_E06_valid_sets", "Overlapping natural darker vs disjoint 1-step ladder forced flip",
         {"overlap": (["L20", "L40"], ["L20"]), "disjoint": (["L60"], ["L20"])},
         {"overlap_forced_flip": False, "overlap_both_valid": True, "disjoint_valid_flip": True},
         {"overlap": ov, "disjoint": dj}, ok4)

    # UT05: E07 negation label validation & ties
    bad_scope = evaluate_e07_pair(True, False, "sleeves", "collar", "collar", 0.5, 0.4, 0.4, 0.5)
    same_pol = evaluate_e07_pair(True, True, "collar", "collar", "collar", 0.5, 0.4, 0.4, 0.5)
    tie_case = evaluate_e07_pair(True, False, "collar", "collar", "collar", 0.500001, 0.500000, 0.4, 0.6, eps_tie=1e-5)
    bidir_ok = evaluate_e07_pair(True, False, "collar", "collar", "collar", 0.7, 0.3, 0.2, 0.8, eps_tie=1e-5)
    ok5 = (not bad_scope["valid_pair"]) and (not same_pol["valid_pair"]) and tie_case["outcome"] == "tie" and bidir_ok["outcome"] == "strict_bidirectional_ok"
    _rec("UT05_E07_polarity_validation", "Rejects scope/polarity mismatch, detects ties & strict bidirectional flip",
         {"cases": 4}, {"bad_scope": False, "same_pol": False, "tie": "tie", "bidir": "strict_bidirectional_ok"},
         {"bad_scope": bad_scope["valid_pair"], "same_pol": same_pol["valid_pair"], "tie": tie_case["outcome"], "bidir": bidir_ok["outcome"]}, ok5)

    # UT06: E08 any vs all + 4-state drop identity
    c_recs = [
        {"clause_pass": [True, False], "full_pass": False},  # MUST enter ANY only, NOT ALL!
        {"clause_pass": [True, True], "full_pass": True},
        {"clause_pass": [True, True], "full_pass": False},
    ]
    fs_recs = [
        {"top1_A_ok": True, "top1_B_ok": True, "pick_AB": "11"},
        {"top1_A_ok": True, "top1_B_ok": True, "pick_AB": "10"},
        {"top1_A_ok": True, "top1_B_ok": True, "pick_AB": "01"},
        {"top1_A_ok": True, "top1_B_ok": True, "pick_AB": "00"},
        {"top1_A_ok": True, "top1_B_ok": False, "pick_AB": "10"},  # excluded from D!
    ]
    e8_u = compute_e08_any_all_and_4state(c_recs, fs_recs)
    ok6 = (
        e8_u["any_drop"]["n"] == 3 and e8_u["any_drop"]["k"] == 2
        and e8_u["all_drop"]["n"] == 2 and e8_u["all_drop"]["k"] == 1
        and e8_u["four_state_on_D"]["D"] == 4
        and e8_u["four_state_on_D"]["drop_identity_gap"] < 1e-12
    )
    _rec("UT06_E08_any_all_drop_identity", "A=T,B=F,AB=F enters ANY only; drop_any==drop_A+drop_B-drop_both",
         {"n_clause_recs": 3, "n_4state": 5}, {"any": "2/3", "all": "1/2", "D": 4, "gap": 0.0},
         {"any": e8_u["any_drop"], "all": e8_u["all_drop"], "4state": e8_u["four_state_on_D"]}, ok6)

    # UT07: V04 compensation synthetic (0.99, 0.99, 0.20) vs (0.70, 0.70, 0.70)
    atom = np.array([[0.99, 0.99, 0.20], [0.70, 0.70, 0.70]], dtype=np.float64)
    v4 = score_v04_aggregators(atom, tau=0.05)
    ok7 = (
        int(np.argmax(v4["mean"])) == 0        # mean prefers violating cand 0 (0.727 > 0.700)
        and int(np.argmax(v4["min"])) == 1     # min prefers valid cand 1 (0.70 > 0.20)
        and int(np.argmax(v4["soft_min"])) == 1  # soft-min prefers valid cand 1!
    )
    _rec("UT07_V04_compensation_mean_vs_min", "(0.99,0.99,0.20) vs (0.70,0.70,0.70): mean fails, min & soft-min pass",
         {"cand0_viol": [0.99, 0.99, 0.20], "cand1_valid": [0.70, 0.70, 0.70], "tau": 0.05},
         {"argmax_mean": 0, "argmax_min": 1, "argmax_softmin": 1},
         {k: [round(float(x), 4) for x in v] for k, v in v4.items()}, ok7)

    # UT08: E15 multi-positive equal-size finite pools + neg->neg control
    negs = [f"n{i:02d}" for i in range(25)]
    ndiff = {f"n{i:02d}": 0.1 + 0.03 * i for i in range(25)}
    pdiff = {"p0": 0.65, "p1": 0.72, "p2": 0.68}
    ep15 = build_e15_finite_paired_pools(["p0", "p1", "p2"], negs, ndiff, pdiff, pool_size=12)
    ok8 = (
        len(ep15["present_pool"]) == 12
        and len(ep15["present_ctrl_pool"]) == 12
        and len(ep15["absent_pool"]) == 12
        and ep15["n_pos_in_present"] == 3
        and ep15["n_pos_in_present_ctrl"] == 3
        and ep15["n_pos_in_absent"] == 0
        and len(set(ep15["absent_pool"])) == 12
    )
    _rec("UT08_E15_finite_multipos_pools", "Equal-size present/ctrl/absent pools, 0 pos in absent, 3 pos in ctrl",
         {"n_pos": 3, "pool_size": 12}, {"sizes": [12, 12, 12], "pos_counts": [3, 3, 0]},
         {"sizes": [len(ep15["present_pool"]), len(ep15["present_ctrl_pool"]), len(ep15["absent_pool"])],
          "pos_counts": [ep15["n_pos_in_present"], ep15["n_pos_in_present_ctrl"], ep15["n_pos_in_absent"]]}, ok8)

    # UT09: E18 duplicate-rater block, unresolved ties (no CSV-order bias), weighted HT + cluster CI
    sealed = {
        "item_0001": {"stratum": "s1", "sampling_weight": 10.0, "cluster_id": "c1"},
        "item_0002": {"stratum": "s1", "sampling_weight": 10.0, "cluster_id": "c2"},
        "item_0003": {"stratum": "s2", "sampling_weight": 2.0, "cluster_id": "c3"},
    }
    synth_rows = [
        {"item_id": "item_0001", "rater_id": "R1", "label": "model_error"},
        {"item_id": "item_0001", "rater_id": "R1", "label": "gt_error"},       # DUPLICATE rater -> MUST be blocked!
        {"item_id": "item_0001", "rater_id": "R2", "label": "model_error"},
        {"item_id": "item_0002", "rater_id": "R1", "label": "model_error"},
        {"item_id": "item_0002", "rater_id": "R2", "label": "alt_positive"},   # 1-1 tie -> MUST be `unresolved`!
        {"item_id": "item_0003", "rater_id": "R1", "label": "gt_error"},
        {"item_id": "item_0003", "rater_id": "R2", "label": "gt_error"},
    ]
    e18_u = score_e18_ratings_v2(synth_rows, sealed, n_boot=200, seed=42)
    # Also verify reversing CSV order gives IDENTICAL resolution!
    e18_rev = score_e18_ratings_v2(list(reversed(synth_rows)), sealed, n_boot=200, seed=42)
    exp_me_wt = 10.0 / 22.0
    ok9 = (
        e18_u["duplicate_rater_blocked"] == 1
        and e18_u["resolved_labels"]["item_0002"] == "unresolved"
        and e18_rev["resolved_labels"]["item_0002"] == "unresolved"
        and abs(e18_u["ht_weighted_prevalence_ci"]["model_error"]["point"] - exp_me_wt) < 1e-9
    )
    _rec("UT09_E18_dup_rater_ties_ht_ci", "Duplicate rater blocked, 1-1 tie unresolved (order-invariant), exact HT weight",
         {"n_rows": len(synth_rows)}, {"dup_blocked": 1, "item_0002": "unresolved", "ht_model_error": round(exp_me_wt, 4)},
         {"dup_blocked": e18_u["duplicate_rater_blocked"], "item_0002": e18_u["resolved_labels"]["item_0002"],
          "ht_model_error": round(e18_u["ht_weighted_prevalence_ci"]["model_error"]["point"], 4)}, ok9)

    # UT10: E02 InfoNCE active/inactive extra-neg mask & off-diagonal false-neg isolation
    torch.manual_seed(42)
    qf = F.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
    gf = F.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
    nf = F.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
    # Row 0 & 2 active extra-neg, Row 1 & 3 inactive; Row 0 shares positive with Row 1 (off-diag false neg!)
    en_mask = torch.diag(torch.tensor([True, False, True, False]))
    fn_mask = torch.zeros((4, 4), dtype=torch.bool)
    fn_mask[0, 1] = True
    logits_ib = (qf @ gf.T) / 0.05
    logits_ib = logits_ib.masked_fill(fn_mask, -1e9)
    logits_en = (qf @ nf.T) / 0.05
    logits_en = logits_en.masked_fill(~en_mask, -1e9)
    logits = torch.cat([logits_ib, logits_en], dim=1)
    loss = F.cross_entropy(logits, torch.arange(4))
    loss.backward()
    # Inactive extra negatives nf[1] & nf[3] MUST have exact 0 gradient!
    g_inact_max = max(float(nf.grad[1].abs().max().item()), float(nf.grad[3].abs().max().item()))
    g_act_min = min(float(nf.grad[0].abs().max().item()), float(nf.grad[2].abs().max().item()))
    ok10 = g_inact_max == 0.0 and g_act_min > 1e-5
    _rec("UT10_E02_mask_gradient_isolation", "Inactive extra-neg has 0.0 grad; active extra-neg has nonzero grad",
         {"batch_size": 4, "active": [0, 2], "false_neg": [(0, 1)]},
         {"inactive_grad_max": 0.0, "active_grad_min_gt_0": True},
         {"inactive_grad_max": g_inact_max, "active_grad_min": g_act_min}, ok10)

    # UT11: E01 zero-shift degenerate NaN handling & best_mag_ratio / is_zero_shift presence
    r11 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p11_deg = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p11_ok = np.array([math.cos(0.3), math.sin(0.3), 0.0], dtype=np.float64)
    q11_zero = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    q11_nz = np.array([math.cos(0.6), math.sin(0.6), 0.0], dtype=np.float64)
    res11_zero = compute_e01_all_positives(q11_zero, r11, ["p0", "p1"], [0.9, 0.4], [p11_deg, p11_ok])
    res11_best_deg = compute_e01_all_positives(q11_nz, r11, ["p0", "p1"], [0.9, 0.4], [p11_deg, p11_ok])
    res11_best_ok = compute_e01_all_positives(q11_nz, r11, ["p0", "p1"], [0.4, 0.9], [p11_deg, p11_ok])
    ok11 = (
        ("best_mag_ratio" in res11_zero and "is_zero_shift" in res11_zero)
        and res11_zero["is_zero_shift"] is True
        and math.isnan(res11_zero["best_mag_ratio"])
        and math.isnan(res11_zero["best_tangent_cos"])
        and math.isnan(res11_zero["macro_tangent_cos"])
        and res11_best_deg["is_zero_shift"] is True
        and math.isnan(res11_best_deg["best_mag_ratio"])
        and math.isfinite(res11_best_deg["macro_tangent_cos"])
        and abs(res11_best_deg["macro_mag_ratio"] - 2.0) < 1e-6
        and res11_best_ok["is_zero_shift"] is False
        and abs(res11_best_ok["best_mag_ratio"] - 2.0) < 1e-6
        and abs(res11_best_ok["best_tangent_cos"] - 1.0) < 1e-6
    )
    _rec("UT11_E01_zero_shift_nan_and_keys", "E01 returns best_mag_ratio & is_zero_shift; zero-shift NaN never poisons non-deg macro",
         {"cases": ["zero_q", "best_zero_target_with_nondeg_alt", "best_nondeg_with_zero_alt"]},
         {"zero_is_deg": True, "best_deg_macro_finite": True, "best_ok_mag_ratio": 2.0},
         {"zero_deg": res11_zero["is_zero_shift"], "best_deg_macro_mr": res11_best_deg["macro_mag_ratio"],
          "best_ok_mr": res11_best_ok["best_mag_ratio"], "best_ok_deg": res11_best_ok["is_zero_shift"]}, ok11)

    # UT12: V05 seen_test_keys ⊆ train_combo_keys & train ∩ unseen == ∅ (+ raw heldout & dev styles)
    from workbench.probes_v2.cohorts_v2 import FIQ_DIR, _build_v05_latin_square, _extract_fiq_attrs_v2
    if FIQ_DIR.is_dir():
        fiq_attrs_12 = _extract_fiq_attrs_v2()
        v05_12 = _build_v05_latin_square(fiq_attrs_12, seed=42)
        tr_k12 = set(v05_12["train_combo_keys"])
        st_k12 = set(v05_12["seen_test_keys"])
        sd_k12 = set(v05_12["seen_dev_keys"])
        ut_k12 = set(v05_12["unseen_test_keys"])
        ud_k12 = set(v05_12["unseen_dev_keys"])
        tr_styles_12 = {e["style"] for e in v05_12["train_combo"]}
        la12 = v05_12["leakage_audit"]
        tr_single_imgs_12 = {x for e in v05_12["train_single"] for x in (e["ref_id"], e["pos_id"], e["neg_id"])}
        tr_combo_imgs_12 = {x for e in v05_12["train_combo"] for x in (e["ref_id"], e["pos_id"], e["neg_10"], e["neg_01"], e["neg_00"])}
        dev_imgs_12 = {x for e in v05_12["dev_seen"] + v05_12["dev_unseen"] for x in [e["ref_id"]] + e["pool_ids"]}
        test_imgs_12 = {x for e in v05_12["test_seen"] + v05_12["test_unseen"] for x in [e["ref_id"]] + e["pool_ids"]}
        ok12 = (
            st_k12.issubset(tr_k12)
            and sd_k12.issubset(tr_k12)
            and len(tr_k12 & ut_k12) == 0
            and len(tr_k12 & ud_k12) == 0
            and v05_12["counts"]["dev_seen"] >= 15
            and v05_12["counts"]["dev_unseen"] >= 15
            and {"striped", "short_sleeve"}.issubset(tr_styles_12)
            and all(la12[k] == 0 for k in ("train_test_img_overlap", "train_dev_img_overlap", "dev_test_img_overlap", "train_unseen_test_key_overlap", "train_unseen_dev_key_overlap"))
            and len((tr_single_imgs_12 | tr_combo_imgs_12) & (dev_imgs_12 | test_imgs_12)) == 0
        )
        act12 = {
            "seen_test_in_train": st_k12.issubset(tr_k12),
            "seen_dev_in_train": sd_k12.issubset(tr_k12),
            "train_unseen_overlap": len(tr_k12 & (ut_k12 | ud_k12)),
            "counts": v05_12["counts"],
            "has_striped_short_sleeve_in_train": {"striped", "short_sleeve"}.issubset(tr_styles_12),
        }
    else:
        ok12 = False
        act12 = {"error": "FashionIQ dir missing"}
    _rec("UT12_V05_latin_square_split_integrity", "V05 seen_test/dev ⊆ train_combo_keys, train∩unseen==∅, 0 image leaks, striped/short_sleeve in train",
         {"seed": 42}, {"seen_subset_train": True, "train_unseen_overlap": 0, "dev_min": 15, "styles_covered": True}, act12, ok12)

    # UT13: E03 multi-positive exact finite-population hypergeometric null & multi-seed obs_fold averaging
    ng13, sz13 = 60, 20
    n_pos_list13 = [3] * 10
    m_full13 = [4, 12, 20, 28, 35, 6, 15, 22, 30, 40]
    groups13 = [f"g{i // 2}" for i in range(10)]
    # Synthetic multi-seed zp: seed 0 differs from seeds 1 & 2 so single-seed truncation bug would be caught!
    zp_s0 = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]  # mean 0.30
    zp_s1 = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]  # mean 0.80
    zp_s2 = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]  # mean 0.80
    e3_null = compute_e03_exact_null_and_crossfit(m_full13, n_pos_list13, groups13, [zp_s0, zp_s1, zp_s2], ng=ng13, sz=sz13, n_folds=5)
    # Cross-check multi-positive exact hypergeometric E[rank] & P(rank > 10) against direct random draws via build_e03_nested_prefixes!
    pos13 = ["p0", "p1", "p2"]
    vneg13 = [f"n{i:03d}" for i in range(ng13 - 3)]  # 57 distractors
    m_test = 24  # 24 distractors beat best pos
    beat_set = set(vneg13[:m_test])
    mc_ranks = []
    mc_zp10 = []
    for sd in range(100, 900):
        pools13 = build_e03_nested_prefixes(vneg13, vneg13, pos13, [sz13], seed=sd)
        pl = pools13["random"][sz13]
        n_gt = sum(1 for cid in pl if cid in beat_set)
        rk = 1 + n_gt
        mc_ranks.append(rk)
        mc_zp10.append(1.0 if rk > 10 else 0.0)
    exact_single = compute_e03_exact_null_and_crossfit([m_test], [3], ["g0"], [[0.0]], ng=ng13, sz=sz13, n_folds=1)
    # Wrong n_pos=1 formula gives k_draw=19, N_dist=59 -> 1 + 24 * 19/59 = 8.729 vs true 1 + 24 * 17/57 = 8.158!
    exp_true_rk = 1.0 + m_test * ((sz13 - 3) / (ng13 - 3))
    exp_multiseed_obs = (0.30 + 0.80 + 0.80) / 3.0
    ok13 = (
        abs(exact_single["null_a_exact_finite_pop_mean_rank"] - exp_true_rk) < 1e-12
        and abs(float(np.mean(mc_ranks)) - exact_single["null_a_exact_finite_pop_mean_rank"]) < 0.15
        and abs(float(np.mean(mc_zp10)) - exact_single["null_a_exact_finite_pop_ZeroPos10"]) < 0.025
        and abs(e3_null["oos_mean_obs"] - exp_multiseed_obs) < 1e-12
    )
    _rec("UT13_E03_multipos_hypgeom_and_multiseed", "Multi-pos HypGeom uses N-n_pos & sz-n_pos; crossfit obs_fold averages all seeds",
         {"ng": ng13, "sz": sz13, "n_pos": 3, "m_test": m_test, "n_seeds": 3},
         {"exact_rank": round(exp_true_rk, 4), "multiseed_obs_mean": round(exp_multiseed_obs, 4)},
         {"exact_rank": round(exact_single["null_a_exact_finite_pop_mean_rank"], 4),
          "mc_rank_800seeds": round(float(np.mean(mc_ranks)), 4),
          "exact_zp10": round(exact_single["null_a_exact_finite_pop_ZeroPos10"], 4),
          "mc_zp10_800seeds": round(float(np.mean(mc_zp10)), 4),
          "oos_mean_obs": round(e3_null["oos_mean_obs"], 4)}, ok13)

    # UT14: E13 independent list check + exact size-matched random pool containing pi
    ng14 = 100
    gal_preds14 = ["Fashion" if i % 4 == 0 else "Home" for i in range(ng14)]
    # Case A: pi=4 has predicted label "Fashion" (in pred_pool); Case B: pi=5 has predicted label "Home" (missed!)
    pred_pool_fashion = build_e13_independent_pred_pool(gal_preds14, "Fashion")
    sz_ok = True
    for sd in range(10, 30):
        szp_a = build_e13_size_matched_random_pool(ng14, len(pred_pool_fashion), [4], seed=sd)
        szp_multi = build_e13_size_matched_random_pool(ng14, len(pred_pool_fashion), [4, 19, 77], seed=sd)
        if len(szp_a) != len(pred_pool_fashion) or 4 not in set(szp_a.tolist()) or len(set(szp_a.tolist())) != len(pred_pool_fashion):
            sz_ok = False
        if len(szp_multi) != len(pred_pool_fashion) or not {4, 19, 77}.issubset(set(szp_multi.tolist())):
            sz_ok = False
    ok14 = (
        len(gal_preds14) == ng14
        and 4 in set(pred_pool_fashion.tolist())
        and 5 not in set(pred_pool_fashion.tolist())  # independent list MUST NOT inject mispredicted pi=5!
        and len(pred_pool_fashion) == 25
        and sz_ok
    )
    _rec("UT14_E13_independent_list_and_sz_pool", "Independent pred pool never force-injects missed pi; size-matched random pool always keeps pi",
         {"ng": ng14, "target_cat": "Fashion", "n_seeds_checked": 20},
         {"len_pred_pool": 25, "pi4_in_pred": True, "pi5_not_injected": True, "sz_pool_always_has_pi": True},
         {"len_pred_pool": int(len(pred_pool_fashion)), "pi4_in_pred": 4 in set(pred_pool_fashion.tolist()),
          "pi5_not_injected": 5 not in set(pred_pool_fashion.tolist()), "sz_pool_always_has_pi": sz_ok}, ok14)

    # UT15: E14 CSLS self-similarity exclusion vs naive biased r_t
    # Construct unit vectors in R^12: G[0] in cal_idxs=[0..9], G[10] NOT in cal_idxs.
    # Both G[0] and G[10] have exact dot=0.20 with G[1..9] and dot(G[0], G[10])=0.16!
    G15 = np.zeros((11, 12), dtype=np.float64)
    a15 = 0.4
    b15 = math.sqrt(1.0 - a15 * a15)
    G15[0, 0], G15[0, 1] = b15, a15
    G15[10, 2], G15[10, 1] = b15, a15
    for k_i in range(1, 10):
        G15[k_i, 1] = 0.5
        G15[k_i, 2 + k_i] = math.sqrt(1.0 - 0.25)
    cal15 = list(range(10))
    rt_naive = compute_nontransductive_csls_rt(G15, cal15, k=3, exclude_self=False)
    rt_unbiased = compute_nontransductive_csls_rt(G15, cal15, k=3, exclude_self=True)
    # Query with identical raw similarity (0.5) to G[0] and G[10]
    raw_q15 = np.zeros(11, dtype=np.float64)
    raw_q15[0] = 0.5
    raw_q15[10] = 0.5
    csls_naive = 2.0 * raw_q15 - rt_naive
    csls_unbiased = 2.0 * raw_q15 - rt_unbiased
    ok15 = (
        abs(float(rt_naive[0]) - (1.0 + 0.20 + 0.20) / 3.0) < 1e-6
        and abs(float(rt_naive[10]) - 0.20) < 1e-6
        and csls_naive[0] < csls_naive[10] - 0.1  # naive unfairly penalizes G[0]!
        and abs(float(rt_unbiased[0]) - 0.20) < 1e-6
        and abs(float(rt_unbiased[10]) - 0.20) < 1e-6
        and abs(float(csls_unbiased[0] - csls_unbiased[10])) < 1e-6
    )
    _rec("UT15_E14_csls_self_exclusion", "Self-excluded CSLS r_t removes calibration vs non-calibration self-similarity bias",
         {"k": 3, "n_cal": 10, "true_density": 0.20},
         {"naive_rt0": round((1.0 + 0.4) / 3.0, 4), "unbiased_rt0": 0.20, "unbiased_rt10": 0.20},
         {"naive_rt0": round(float(rt_naive[0]), 4), "naive_rt10": round(float(rt_naive[10]), 4),
          "unbiased_rt0": round(float(rt_unbiased[0]), 4), "unbiased_rt10": round(float(rt_unbiased[10]), 4),
          "unbiased_score_diff": round(float(abs(csls_unbiased[0] - csls_unbiased[10])), 8)}, ok15)

    n_pass = sum(1 for r in results if r["passed"])
    payload = {"n_total": len(results), "n_passed": n_pass, "all_passed": n_pass == len(results), "tests": results}
    man_dir = out_dir / "manifest"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "unit_test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[UNIT-TESTS-V2] {n_pass}/{len(results)} PASSED -> {man_dir / 'unit_test_results.json'}", flush=True)
    if not payload["all_passed"]:
        sys.exit(1)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    args = parser.parse_args()
    run_all_unit_tests(args.out_dir)


if __name__ == "__main__":
    main()
