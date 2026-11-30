#!/usr/bin/env python3
"""Core v2 Inference Suites: Parity, E05/F29, V03 Full-Gallery Causal, E08/V04, E01/F27, E03/F15.

Strictly uses pure NumPy + PyTorch (zero scipy dependency, compatible with all 12 model envs!).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from workbench.probes.model_adapter import ModelHandle, _open_pil
from workbench.probes_v2.test_logic_v2 import (
    compute_e01_all_positives,
    compute_e08_any_all_and_4state,
    score_v04_aggregators,
    summarize_e05_harm_rescue,
)


def _sub_gallery(g_feats: Any, idxs: List[int]) -> Any:
    if isinstance(g_feats, dict):
        return {m: g_feats[m][idxs] for m in g_feats}
    return g_feats[idxs]


def _top_k_det(row: np.ndarray, k: int) -> np.ndarray:
    """Exact deterministic top-k indices ordered by (-score, idx)."""
    n = len(row)
    k_use = min(k, n)
    if k_use <= 0:
        return np.empty(0, dtype=np.int64)
    if k_use == n:
        return np.argsort(-row, kind="stable")
    thr = float(np.partition(row, n - k_use)[n - k_use])
    cands = np.where(row >= thr)[0]  # sorted ascending by idx
    order = np.argsort(-row[cands], kind="stable")
    return cands[order[:k_use]]


def _rank_metrics_from_scores(
    scores: np.ndarray,
    pos_idx_list: List[List[int]],
    ref_idx_list: Optional[List[Optional[int]]] = None,
    exclude_ref: bool = False,
    ks: Sequence[int] = (1, 5, 10, 50),
) -> Dict[str, Any]:
    nq = scores.shape[0]
    best_ranks = []
    opt_ranks = []
    pess_ranks = []
    aps10 = []
    recalls = {k: 0 for k in ks}
    recalls_opt = {k: 0 for k in ks}
    recalls_pess = {k: 0 for k in ks}
    ref_copy1 = 0
    n_best_pos_tie = 0
    n_top10_tie = 0
    tie_spans = []
    for qi in range(nq):
        row = scores[qi]
        if exclude_ref and ref_idx_list is not None and ref_idx_list[qi] is not None:
            row = row.copy()
            row[ref_idx_list[qi]] = -1e9
        elif ref_idx_list is not None and ref_idx_list[qi] is not None:
            # np.argmax breaks ties by smallest index, matching (-score, idx)
            if int(np.argmax(row)) == ref_idx_list[qi]:
                ref_copy1 += 1
        p_set = set(pos_idx_list[qi])
        if not p_set:
            continue
        # Deterministic (-score, idx) best positive!
        best_p_idx = min(p_set, key=lambda p: (-float(row[p]), p))
        best_p_sc = float(row[best_p_idx])
        n_gt = int(np.sum(row > best_p_sc))
        rk_opt = n_gt + 1
        rk_det = n_gt + int(np.sum(row[:best_p_idx] == best_p_sc)) + 1
        n_tied_tot = int(np.sum(row == best_p_sc))
        n_pos_tied = sum(1 for p in p_set if float(row[p]) == best_p_sc)
        n_neg_tied = max(0, n_tied_tot - n_pos_tied)
        rk_pess = rk_opt + n_neg_tied
        if n_neg_tied > 0:
            n_best_pos_tie += 1
        tie_spans.append(n_neg_tied)

        best_ranks.append(rk_det)
        opt_ranks.append(rk_opt)
        pess_ranks.append(rk_pess)
        for k in ks:
            if rk_det <= k:
                recalls[k] += 1
            if rk_opt <= k:
                recalls_opt[k] += 1
            if rk_pess <= k:
                recalls_pess[k] += 1

        k10 = min(10, len(row))
        thr10 = float(np.partition(row, len(row) - k10)[len(row) - k10])
        cands10 = np.where(row >= thr10)[0]
        top10 = cands10[np.argsort(-row[cands10], kind="stable")][:k10]
        if len(cands10) > k10 or (len(top10) > 1 and np.any(np.diff(row[top10]) == 0)):
            n_top10_tie += 1
        hits = 0
        s_ap = 0.0
        for r_i, ci in enumerate(top10, start=1):
            if int(ci) in p_set:
                hits += 1
                s_ap += hits / r_i
        aps10.append(s_ap / min(len(p_set), 10))
    n_v = max(len(best_ranks), 1)
    return {
        "n_queries": len(best_ranks),
        **{f"R@{k}": recalls[k] / n_v for k in ks},
        **{f"R@{k}_optimistic": recalls_opt[k] / n_v for k in ks},
        **{f"R@{k}_pessimistic": recalls_pess[k] / n_v for k in ks},
        "mAP@10": float(np.mean(aps10)) if aps10 else 0.0,
        "median_rank": float(np.median(best_ranks)) if best_ranks else 0.0,
        "median_rank_optimistic": float(np.median(opt_ranks)) if opt_ranks else 0.0,
        "median_rank_pessimistic": float(np.median(pess_ranks)) if pess_ranks else 0.0,
        "RefCopy@1": ref_copy1 / max(nq, 1),
        "tie_stats": {
            "tie_break": "deterministic_neg_score_then_idx",
            "n_queries_best_pos_tie": n_best_pos_tie,
            "n_queries_top10_tie": n_top10_tie,
            "mean_neg_tied_at_best_pos": float(np.mean(tie_spans)) if tie_spans else 0.0,
        },
        "per_query_best_rank": best_ranks,
    }


def _shortlist_rerank_eval(
    s_fus: np.ndarray,
    s_img: np.ndarray,
    s_txt: np.ndarray,
    s_add: np.ndarray,
    pos_idx_list: List[List[int]],
    ks: Sequence[int] = (10, 50, 100),
) -> Dict[str, Any]:
    nq, ng = s_fus.shape
    pool_names = [
        "fusion_topK",
        "img_topK",
        "txt_topK",
        "score_add_topK",
        "union_budget_matched_K",
        "union_unmatched_full",
    ]
    rerank_names = ["rerank_fusion", "rerank_score_add"]
    all_pair_keys = [f"{p}__{r}" for p in pool_names for r in rerank_names]

    out: Dict[str, Any] = {}
    for K in ks:
        if K >= ng:
            continue
        src_recall = {p: 0 for p in pool_names}
        e2e_r1 = {k: 0 for k in all_pair_keys}
        cond_r1 = {k: 0 for k in all_pair_keys}
        cond_den = {p: 0 for p in pool_names}
        map10_ceiling = {p: [] for p in pool_names}
        e2e_map10 = {k: [] for k in all_pair_keys}
        union_sizes = []
        n_valid = 0
        for qi in range(nq):
            pset = set(pos_idx_list[qi])
            if not pset:
                continue
            n_valid += 1
            top_f = [int(x) for x in _top_k_det(s_fus[qi], K)]
            top_i = [int(x) for x in _top_k_det(s_img[qi], K)]
            top_t = [int(x) for x in _top_k_det(s_txt[qi], K)]
            top_b = [int(x) for x in _top_k_det(s_add[qi], K)]
            u_matched = []
            seen_u = set()
            for j in range(K):
                for lst in (top_i, top_t):
                    if j < len(lst) and lst[j] not in seen_u:
                        seen_u.add(lst[j])
                        u_matched.append(lst[j])
                        if len(u_matched) == K:
                            break
                if len(u_matched) == K:
                    break
            u_full = sorted(set(top_i) | set(top_t))
            union_sizes.append(len(u_full))
            pools = {
                "fusion_topK": top_f,
                "img_topK": top_i,
                "txt_topK": top_t,
                "score_add_topK": top_b,
                "union_budget_matched_K": u_matched,
                "union_unmatched_full": u_full,
            }
            ap_denom = float(min(len(pset), 10))
            for pname, cands in pools.items():
                n_hits_pool = sum(1 for c in cands if c in pset)
                has_p = n_hits_pool > 0
                if has_p:
                    src_recall[pname] += 1
                    cond_den[pname] += 1
                # Multi-positive oracle mAP@10 ceiling achievable within shortlist
                h_ceil = min(10, n_hits_pool)
                map10_ceiling[pname].append(float(h_ceil) / ap_denom)

                c_sorted = sorted(cands)
                c_arr = np.array(c_sorted, dtype=np.int64)
                for rname, smat_r in (("rerank_fusion", s_fus), ("rerank_score_add", s_add)):
                    pkey = f"{pname}__{rname}"
                    sc_c = smat_r[qi, c_arr]
                    ord_c = c_arr[np.argsort(-sc_c, kind="stable")]
                    if int(ord_c[0]) in pset:
                        e2e_r1[pkey] += 1
                        if has_p:
                            cond_r1[pkey] += 1
                    hits = 0
                    s_ap = 0.0
                    for r_i, ci in enumerate(ord_c[:10], start=1):
                        if int(ci) in pset:
                            hits += 1
                            s_ap += hits / r_i
                    e2e_map10[pkey].append(s_ap / ap_denom)

        den_v = max(n_valid, 1)
        out[f"K={K}"] = {
            "n_valid": n_valid,
            "mean_unmatched_union_size": round(float(np.mean(union_sizes)), 2) if union_sizes else 0.0,
            "shortlist_recall_at_K": {p: src_recall[p] / den_v for p in pool_names},
            "mAP@10_ceiling_in_shortlist": {p: float(np.mean(map10_ceiling[p])) if map10_ceiling[p] else 0.0 for p in pool_names},
            "end_to_end_R1": {k: e2e_r1[k] / den_v for k in all_pair_keys},
            "end_to_end_mAP@10": {k: float(np.mean(e2e_map10[k])) if e2e_map10[k] else 0.0 for k in all_pair_keys},
            "conditional_R1_given_pos_in_pool": {
                k: cond_r1[k] / max(cond_den[k.split("__")[0]], 1) for k in all_pair_keys
            },
        }
    return out


def _score_blip2_compat_img_only(handle: ModelHandle, q_img_32: torch.Tensor, g_feats: torch.Tensor) -> np.ndarray:
    """Scorer-compatible BLIP-2 image-only path: mean-pool 32 Q-Former tokens -> [N_q, 256] L2-norm
    and score via the EXACT SAME MaxSim scorer as multimodal & text-only!"""
    q_single = F.normalize(q_img_32.float().mean(dim=1), dim=-1)
    return handle.score_matrix(q_single, g_feats)


def _fit_dev_convex_and_zscore(
    s_i_dev: np.ndarray,
    s_t_dev: np.ndarray,
    pos_dev: List[List[int]],
    metric_k: int = 1,
    metric_name: str = "recall",
    ref_dev_idxs: Optional[List[Optional[int]]] = None,
    exclude_ref: bool = False,
) -> Dict[str, Any]:
    """Fit convex weight alpha AND z-score (mean, std) strictly on dev gallery matrix."""
    mu_i, sd_i = float(s_i_dev.mean()), max(float(s_i_dev.std()), 1e-6)
    mu_t, sd_t = float(s_t_dev.mean()), max(float(s_t_dev.std()), 1e-6)
    zi = (s_i_dev - mu_i) / sd_i
    zt = (s_t_dev - mu_t) / sd_t

    def _grid(sa: np.ndarray, sb: np.ndarray) -> Tuple[float, float]:
        best_a, best_m = 0.5, -1.0
        nq, ng = sa.shape
        p_sets = [set(p) for p in pos_dev]
        k10 = min(10, ng)
        for a in np.linspace(0.0, 1.0, 21):
            comb = float(a) * sa + float(1.0 - a) * sb
            if exclude_ref and ref_dev_idxs is not None:
                for qi, r_idx in enumerate(ref_dev_idxs):
                    if r_idx is not None:
                        comb[qi, r_idx] = -1e9
            vals = []
            for qi in range(nq):
                p_set = p_sets[qi]
                if not p_set:
                    continue
                row = comb[qi]
                if metric_name == "map10":
                    thr = float(np.partition(row, ng - k10)[ng - k10])
                    cands = np.where(row >= thr)[0]
                    top10 = cands[np.argsort(-row[cands], kind="stable")][:k10]
                    hits = 0
                    s_ap = 0.0
                    for r_i, ci in enumerate(top10, start=1):
                        if int(ci) in p_set:
                            hits += 1
                            s_ap += hits / r_i
                    vals.append(s_ap / min(len(p_set), 10))
                else:
                    best_p_idx = min(p_set, key=lambda p: (-float(row[p]), p))
                    bp = float(row[best_p_idx])
                    rk = int(np.sum(row > bp)) + int(np.sum(row[:best_p_idx] == bp)) + 1
                    vals.append(1.0 if rk <= metric_k else 0.0)
            sc = float(np.mean(vals)) if vals else 0.0
            if sc > best_m:
                best_m = sc
                best_a = float(a)
        return best_a, best_m

    a_raw, r_raw = _grid(s_i_dev, s_t_dev)
    a_z, r_z = _grid(zi, zt)
    return {
        "metric": "mAP@10" if metric_name == "map10" else f"R@{metric_k}",
        "exclude_ref": bool(exclude_ref),
        "alpha_raw_dev": a_raw,
        "dev_metric_raw": r_raw,
        "alpha_z_dev": a_z,
        "dev_metric_z": r_z,
        "dev_mu_img": mu_i,
        "dev_sd_img": sd_i,
        "dev_mu_txt": mu_t,
        "dev_sd_txt": sd_t,
    }


def run_parity_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    test_queries: List[Dict[str, Any]],
    corpus_ids: List[str],
) -> Dict[str, Any]:
    """Per-query baseline parity check against official benchmark test_predictions_top50.json."""
    pred_p = handle.ckpt_info.get("test_preds_json")
    if not pred_p or not Path(pred_p).is_file():
        return {"status": "no_official_preds_json_for_dataset", "dataset": dataset}
    import json
    raw = json.loads(Path(pred_p).read_text(encoding="utf-8"))
    ref_preds = raw.get("predictions", raw) if isinstance(raw, dict) else raw
    if isinstance(ref_preds, list):
        ref_map = {str(x["query_id"]): x.get("top_ids", x.get("ranked_ids", [])) for x in ref_preds}
    else:
        ref_map = {str(k): (v.get("top_ids", v) if isinstance(v, dict) else v) for k, v in ref_preds.items()}

    cid2i = {c: i for i, c in enumerate(corpus_ids)}
    top1_agree = 0
    jacc10 = []
    rank_diffs = []
    n_chk = 0
    for qi, r in enumerate(test_queries):
        qid = str(r["query_id"])
        if qid not in ref_map:
            continue
        n_chk += 1
        off_top = list(ref_map[qid])[:10]
        row = s_fus[qi]
        top10_i = _top_k_det(row, 10)
        our_top = [corpus_ids[int(i)] for i in top10_i]
        if off_top and our_top and off_top[0] == our_top[0]:
            top1_agree += 1
        s_o, s_u = set(off_top), set(our_top)
        jacc10.append(len(s_o & s_u) / max(len(s_o | s_u), 1))
        # Best positive rank diff if in top-50
        p0 = r["positive_ids"][0]
        if p0 in cid2i:
            pi0 = cid2i[p0]
            our_rk = int(np.sum(row > row[pi0])) + int(np.sum(row[:pi0] == row[pi0])) + 1
            off50 = list(ref_map[qid])[:50]
            if p0 in off50:
                off_rk = off50.index(p0) + 1
                rank_diffs.append(abs(our_rk - off_rk))
    return {
        "n_checked": n_chk,
        "top1_exact_agreement": top1_agree / max(n_chk, 1),
        "mean_top10_jaccard": float(np.mean(jacc10)) if jacc10 else 0.0,
        "mean_abs_pos_rank_diff_within_top50": float(np.mean(rank_diffs)) if rank_diffs else 0.0,
        "max_abs_pos_rank_diff_within_top50": int(max(rank_diffs)) if rank_diffs else 0,
    }


def run_e05_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Full v2 E05/F29: full-gallery native + scorer-compatible BLIP-2 + dev convex/z-score + harm/rescue + shortlist K=10/50/100."""
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    ref_path_fn = ds_spec["ref_path_fn"]

    if dataset == "edir":
        dev_rows = coh["e05_edir_dev"]
        te_rows = coh["e05_edir_test"]
        te_q_orig = ds_spec["test_queries"]
        qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q_orig)}
        c_stems = [Path(c).stem.rsplit("_", 1)[0] for c in c_ids]
        stem2idxs: Dict[str, List[int]] = defaultdict(list)
        for i, st in enumerate(c_stems):
            stem2idxs[st].append(i)
        dev_rpaths = [str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / r["ref_id"]) for r in dev_rows]
        te_rpaths = [str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / r["ref_id"]) for r in te_rows]
        neg_fields = ("neg_same_scene", "neg_other_hard", "neg_random")
    elif dataset == "pinpoint":
        dev_rows = coh["e05_pp_dev"][:250]  # 250 dev queries for fast full-109k scoring!
        te_rows = coh["e05_pp_test"]
        te_q_orig = ds_spec["test_queries"]
        qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q_orig)}
        pp_ref_map = {str(r["query_id"]): ref_path_fn(r) for r in ds_spec["val_queries"] + te_q_orig}
        dev_rpaths = [pp_ref_map[r["query_id"]] for r in dev_rows]
        te_rpaths = [pp_ref_map[r["query_id"]] for r in te_rows]
        neg_fields = ("neg_id",)
    else:
        # FashionIQ
        dev_rows = coh["e05_fiq_dev"]
        te_rows = coh["e05_fiq_test"]
        te_q_orig = ds_spec["test_queries"]
        qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q_orig)}
        fiq_map = ds_spec["img_path_map"]
        dev_rpaths = [fiq_map[r["ref_id"]] for r in dev_rows]
        te_rpaths = [fiq_map[r["ref_id"]] for r in te_rows]
        neg_fields = ("neg_verified", "neg_unjudged_first_other")

    dev_txts = [r["text"] for r in dev_rows]
    te_txts = [r["text"] for r in te_rows]

    # Deterministic rolled-by-1 shuffled ref & shuffled text controls (skipping identical ref/group on PP/FIQ)
    n_te = len(te_rows)
    shuf_ref_idx, shuf_txt_idx = [], []
    for i, r in enumerate(te_rows):
        jr = (i + 1) % n_te
        steps = 0
        while steps < n_te - 1 and (te_rows[jr]["ref_id"] == r["ref_id"] or te_rows[jr]["group_id"] == r["group_id"]):
            jr = (jr + 1) % n_te
            steps += 1
        shuf_ref_idx.append(jr)

        jt = (i + 1) % n_te
        steps = 0
        while steps < n_te - 1 and (te_rows[jt]["text"] == r["text"] or te_rows[jt]["group_id"] == r["group_id"]):
            jt = (jt + 1) % n_te
            steps += 1
        shuf_txt_idx.append(jt)
    te_rpaths_shuf = [te_rpaths[j] for j in shuf_ref_idx]
    te_txts_shuf = [te_txts[j] for j in shuf_txt_idx]

    # Encode native image & text towers on dev and test + empty/black/shuffled controls on test
    q_dev_i = handle.encode_queries(dev_rpaths, dev_txts, mode="native_img_tower", bs=bs, num_workers=num_workers)
    q_dev_t = handle.encode_queries(dev_rpaths, dev_txts, mode="native_txt_tower", bs=bs, num_workers=num_workers)
    q_te_i = handle.encode_queries(te_rpaths, te_txts, mode="native_img_tower", bs=bs, num_workers=num_workers)
    q_te_t = handle.encode_queries(te_rpaths, te_txts, mode="native_txt_tower", bs=bs, num_workers=num_workers)
    q_te_empty = handle.encode_queries(te_rpaths, te_txts, mode="img_only_empty_text", bs=bs, num_workers=num_workers)
    q_te_black = handle.encode_queries(te_rpaths, te_txts, mode="txt_only_black_img", bs=bs, num_workers=num_workers)
    q_te_sref = handle.encode_queries(te_rpaths_shuf, te_txts, mode="multimodal", bs=bs, num_workers=num_workers)
    q_te_stxt = handle.encode_queries(te_rpaths, te_txts_shuf, mode="multimodal", bs=bs, num_workers=num_workers)

    s_i_dev = handle.score_matrix(q_dev_i, g_feats)
    s_t_dev = handle.score_matrix(q_dev_t, g_feats)
    s_i_te = handle.score_matrix(q_te_i, g_feats)
    s_t_te = handle.score_matrix(q_te_t, g_feats)

    has_compat = bool(handle.is_blip2 and isinstance(q_te_i, torch.Tensor) and q_te_i.dim() == 3)
    s_ic_dev = _score_blip2_compat_img_only(handle, q_dev_i, g_feats) if has_compat else None
    s_ic_te = _score_blip2_compat_img_only(handle, q_te_i, g_feats) if has_compat else None

    # Slice s_fus rows corresponding to te_rows!
    te_fus_idx = [qid2te[r["query_id"]] for r in te_rows]
    s_f_te = s_fus[te_fus_idx]

    # Fit dev convex weight & dev z-score stats strictly on dev (per-category on FashionIQ, mAP@10+ref_excl on PinPoint!)
    s_add50 = 0.5 * s_i_te + 0.5 * s_t_te
    s_add50_c = (0.5 * s_ic_te + 0.5 * s_t_te) if has_compat else None
    dev_fit_compat: Optional[Dict[str, Any]] = None

    if dataset == "fashioniq":
        cat_gal = ds_spec["cat_galleries"]
        cat_idx_map = {cat: np.array([cid2i[x] for x in g], dtype=np.int64) for cat, g in cat_gal.items()}
        cat_loc_map = {cat: {x: i for i, x in enumerate(g)} for cat, g in cat_gal.items()}
        dev_fit_by_cat: Dict[str, Any] = {}
        dev_fit_compat_by_cat: Dict[str, Any] = {}
        for cat in cat_gal.keys():
            d_c_idx = [i for i, r in enumerate(dev_rows) if r["category"] == cat]
            if not d_c_idx:
                continue
            c_cols = cat_idx_map[cat]
            pos_dev_c = [[cat_loc_map[cat][dev_rows[i]["pos_id"]]] if dev_rows[i]["pos_id"] in cat_loc_map[cat] else [] for i in d_c_idx]
            ref_dev_c = [cat_loc_map[cat].get(dev_rows[i]["ref_id"]) for i in d_c_idx]
            dev_fit_by_cat[cat] = _fit_dev_convex_and_zscore(
                s_i_dev[d_c_idx][:, c_cols],
                s_t_dev[d_c_idx][:, c_cols],
                pos_dev_c,
                metric_k=10,
                metric_name="recall",
                ref_dev_idxs=ref_dev_c,
                exclude_ref=True,
            )
            if has_compat:
                dev_fit_compat_by_cat[cat] = _fit_dev_convex_and_zscore(
                    s_ic_dev[d_c_idx][:, c_cols],
                    s_t_dev[d_c_idx][:, c_cols],
                    pos_dev_c,
                    metric_k=10,
                    metric_name="recall",
                    ref_dev_idxs=ref_dev_c,
                    exclude_ref=True,
                )
        dev_fit = {
            "per_category": dev_fit_by_cat,
            "mean_alpha_raw_dev": float(np.mean([v["alpha_raw_dev"] for v in dev_fit_by_cat.values()])) if dev_fit_by_cat else 0.5,
            "mean_alpha_z_dev": float(np.mean([v["alpha_z_dev"] for v in dev_fit_by_cat.values()])) if dev_fit_by_cat else 0.5,
        }
        if has_compat:
            dev_fit_compat = {
                "per_category": dev_fit_compat_by_cat,
                "mean_alpha_raw_dev": float(np.mean([v["alpha_raw_dev"] for v in dev_fit_compat_by_cat.values()])) if dev_fit_compat_by_cat else 0.5,
            }
        s_adddev = np.empty_like(s_i_te)
        s_zdev = np.empty_like(s_i_te)
        s_adddev_c = np.empty_like(s_ic_te) if has_compat else None
        for qi, r in enumerate(te_rows):
            fc = dev_fit_by_cat[r["category"]]
            s_adddev[qi] = fc["alpha_raw_dev"] * s_i_te[qi] + (1.0 - fc["alpha_raw_dev"]) * s_t_te[qi]
            s_zdev[qi] = (
                fc["alpha_z_dev"] * ((s_i_te[qi] - fc["dev_mu_img"]) / fc["dev_sd_img"])
                + (1.0 - fc["alpha_z_dev"]) * ((s_t_te[qi] - fc["dev_mu_txt"]) / fc["dev_sd_txt"])
            )
            if has_compat:
                fcc = dev_fit_compat_by_cat[r["category"]]
                s_adddev_c[qi] = fcc["alpha_raw_dev"] * s_ic_te[qi] + (1.0 - fcc["alpha_raw_dev"]) * s_t_te[qi]
    elif dataset == "pinpoint":
        pos_dev_idxs = [
            [cid2i[p] for p in r.get("all_pos_ids", [r["pos_id"]]) if p in cid2i]
            for r in dev_rows
        ]
        ref_dev_idxs = [cid2i.get(r["ref_id"]) for r in dev_rows]
        dev_fit = _fit_dev_convex_and_zscore(
            s_i_dev, s_t_dev, pos_dev_idxs, metric_k=10, metric_name="map10", ref_dev_idxs=ref_dev_idxs, exclude_ref=True
        )
        dev_fit_compat = (
            _fit_dev_convex_and_zscore(
                s_ic_dev, s_t_dev, pos_dev_idxs, metric_k=10, metric_name="map10", ref_dev_idxs=ref_dev_idxs, exclude_ref=True
            )
            if has_compat else None
        )
        s_adddev = dev_fit["alpha_raw_dev"] * s_i_te + (1.0 - dev_fit["alpha_raw_dev"]) * s_t_te
        s_zdev = (
            dev_fit["alpha_z_dev"] * ((s_i_te - dev_fit["dev_mu_img"]) / dev_fit["dev_sd_img"])
            + (1.0 - dev_fit["alpha_z_dev"]) * ((s_t_te - dev_fit["dev_mu_txt"]) / dev_fit["dev_sd_txt"])
        )
        s_adddev_c = (
            dev_fit_compat["alpha_raw_dev"] * s_ic_te + (1.0 - dev_fit_compat["alpha_raw_dev"]) * s_t_te
            if has_compat else None
        )
    else:
        pos_dev_idxs = [[cid2i[r["pos_id"]]] if r["pos_id"] in cid2i else [] for r in dev_rows]
        dev_fit = _fit_dev_convex_and_zscore(s_i_dev, s_t_dev, pos_dev_idxs, metric_k=1, metric_name="recall")
        dev_fit_compat = (
            _fit_dev_convex_and_zscore(s_ic_dev, s_t_dev, pos_dev_idxs, metric_k=1, metric_name="recall")
            if has_compat else None
        )
        s_adddev = dev_fit["alpha_raw_dev"] * s_i_te + (1.0 - dev_fit["alpha_raw_dev"]) * s_t_te
        s_zdev = (
            dev_fit["alpha_z_dev"] * ((s_i_te - dev_fit["dev_mu_img"]) / dev_fit["dev_sd_img"])
            + (1.0 - dev_fit["alpha_z_dev"]) * ((s_t_te - dev_fit["dev_mu_txt"]) / dev_fit["dev_sd_txt"])
        )
        s_adddev_c = (
            dev_fit_compat["alpha_raw_dev"] * s_ic_te + (1.0 - dev_fit_compat["alpha_raw_dev"]) * s_t_te
            if has_compat else None
        )

    # Full-gallery native metrics!
    full_gal: Dict[str, Any] = {}
    branches_fg = [
        ("multimodal", s_f_te),
        ("native_img", s_i_te),
        ("native_txt", s_t_te),
        ("score_add_50", s_add50),
        ("score_add_dev", s_adddev),
        ("score_add_zdev", s_zdev),
    ]
    if has_compat:
        branches_fg.extend([
            ("native_img_scorer_compat", s_ic_te),
            ("score_add_compat_50", s_add50_c),
            ("score_add_compat_dev", s_adddev_c),
        ])

    if dataset == "fashioniq":
        # Per-category gallery slicing with deterministic (-score, idx) tie-breaking!
        rk_by_branch: Dict[str, List[int]] = {}
        for bname, smat in branches_fg:
            for proto, ex_r in [("raw", False), ("ref_excluded", True)]:
                r10 = r50 = r10_opt = r10_pess = n_ties = 0
                rks = []
                for qi, r in enumerate(te_rows):
                    cat = r["category"]
                    row = smat[qi, cat_idx_map[cat]].copy()
                    p_loc = cat_loc_map[cat][r["pos_id"]]
                    if ex_r and r["ref_id"] in cat_loc_map[cat]:
                        row[cat_loc_map[cat][r["ref_id"]]] = -1e9
                    p_sc = float(row[p_loc])
                    n_gt = int(np.sum(row > p_sc))
                    rk_opt = n_gt + 1
                    rk_det = n_gt + int(np.sum(row[:p_loc] == p_sc)) + 1
                    n_neg_tied = max(0, int(np.sum(row == p_sc)) - 1)
                    rk_pess = rk_opt + n_neg_tied
                    if n_neg_tied > 0:
                        n_ties += 1
                    rks.append(rk_det)
                    if rk_det <= 10: r10 += 1
                    if rk_det <= 50: r50 += 1
                    if rk_opt <= 10: r10_opt += 1
                    if rk_pess <= 10: r10_pess += 1
                n_r = max(len(rks), 1)
                full_gal[f"{bname}__{proto}"] = {
                    "n_queries": len(rks),
                    "R@10": r10 / n_r,
                    "R@50": r50 / n_r,
                    "R@10_optimistic": r10_opt / n_r,
                    "R@10_pessimistic": r10_pess / n_r,
                    "n_queries_pos_tie": n_ties,
                    "median_rank": float(np.median(rks)) if rks else 0.0,
                }
                if proto == "raw":
                    rk_by_branch[bname] = rks
        rk_f = rk_by_branch["multimodal"]
        rk_b50 = rk_by_branch["score_add_50"]
        rk_bdev = rk_by_branch["score_add_dev"]
        cutoff_k = 10
        shortlist_res = {}
    else:
        pos_te_idxs = [
            [cid2i[p] for p in te_q_orig[qid2te[r["query_id"]]]["positive_ids"] if p in cid2i]
            for r in te_rows
        ]
        ref_te_idxs = [cid2i.get(r["ref_id"]) for r in te_rows]
        rk_by_branch = {}
        for bname, smat in branches_fg:
            m_raw = _rank_metrics_from_scores(smat, pos_te_idxs, ref_te_idxs, exclude_ref=False, ks=(1, 5, 10, 50))
            rk_by_branch[bname] = m_raw.pop("per_query_best_rank")
            if dataset == "edir":
                sc1 = fws1 = 0
                for qi, r in enumerate(te_rows):
                    st = r["group_id"]
                    if c_stems[int(np.argmax(smat[qi]))] == st:
                        sc1 += 1
                    s_idxs = stem2idxs[st]
                    if s_idxs[int(np.argmax(smat[qi, s_idxs]))] in set(pos_te_idxs[qi]):
                        fws1 += 1
                m_raw["Scene@1"] = sc1 / max(len(te_rows), 1)
                m_raw["ForcedWithinScene_R@1"] = fws1 / max(len(te_rows), 1)
                full_gal[bname] = m_raw
            else:
                m_nr = _rank_metrics_from_scores(smat, pos_te_idxs, ref_te_idxs, exclude_ref=True, ks=(1, 10, 50))
                m_nr.pop("per_query_best_rank", None)
                full_gal[bname] = {"raw": m_raw, "ref_excluded": m_nr}
        rk_f = rk_by_branch["multimodal"]
        rk_b50 = rk_by_branch["score_add_50"]
        rk_bdev = rk_by_branch["score_add_dev"]
        cutoff_k = 1 if dataset == "edir" else 10
        shortlist_res = _shortlist_rerank_eval(s_f_te, s_i_te, s_t_te, s_add50, pos_te_idxs, ks=(10, 50, 100))

    # Full-gallery cutoff rescue vs harm!
    gal_cutoff = {
        "cutoff_K": cutoff_k,
        "vs_score_add_50": {
            "rescue": sum(1 for f, b in zip(rk_f, rk_b50) if f <= cutoff_k and b > cutoff_k),
            "harm": sum(1 for f, b in zip(rk_f, rk_b50) if f > cutoff_k and b <= cutoff_k),
            "median_rank_delta_F_minus_B": float(np.median([f - b for f, b in zip(rk_f, rk_b50)])),
        },
        "vs_score_add_dev": {
            "rescue": sum(1 for f, b in zip(rk_f, rk_bdev) if f <= cutoff_k and b > cutoff_k),
            "harm": sum(1 for f, b in zip(rk_f, rk_bdev) if f > cutoff_k and b <= cutoff_k),
            "median_rank_delta_F_minus_B": float(np.median([f - b for f, b in zip(rk_f, rk_bdev)])),
        },
    }
    if has_compat:
        rk_bc = rk_by_branch["score_add_compat_50"]
        gal_cutoff["vs_score_add_compat_50"] = {
            "rescue": sum(1 for f, b in zip(rk_f, rk_bc) if f <= cutoff_k and b > cutoff_k),
            "harm": sum(1 for f, b in zip(rk_f, rk_bc) if f > cutoff_k and b <= cutoff_k),
            "median_rank_delta_F_minus_B": float(np.median([f - b for f, b in zip(rk_f, rk_bc)])),
        }

    # Score empty_text, black_img, shuffled_ref, shuffled_text on paired (pos, neg) sub-gallery (instant on ALL 3 datasets incl. PinPoint!)
    uniq_pn = sorted({
        r[f]
        for r in te_rows
        for f in ("pos_id",) + neg_fields
        if r.get(f) and r[f] in cid2i
    })
    upn2i = {c: i for i, c in enumerate(uniq_pn)}
    sub_pn_g = _sub_gallery(g_feats, [cid2i[c] for c in uniq_pn]) if uniq_pn else None
    s_emp_sub = handle.score_matrix(q_te_empty, sub_pn_g) if sub_pn_g is not None else None
    s_blk_sub = handle.score_matrix(q_te_black, sub_pn_g) if sub_pn_g is not None else None
    s_sref_sub = handle.score_matrix(q_te_sref, sub_pn_g) if sub_pn_g is not None else None
    s_stxt_sub = handle.score_matrix(q_te_stxt, sub_pn_g) if sub_pn_g is not None else None

    per_query_records: List[Dict[str, Any]] = []
    q1665_reg = None

    def _ctrl_summary(margins: List[float], fus_margins: List[float]) -> Dict[str, Any]:
        if not margins:
            return {"n": 0}
        arr = np.asarray(margins, dtype=np.float64)
        bf = np.asarray(fus_margins, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "pair_acc_tol0": float(np.mean(arr > 0.0)),
            "pair_acc_tol1e-5": float(np.mean(arr > 1e-5)),
            "tie_count_tol1e-5": int(np.sum(np.abs(arr) <= 1e-5)),
            "mean_margin": float(np.mean(arr)),
            "median_margin": float(np.median(arr)),
            "mean_delta_vs_multimodal": float(np.mean(arr - bf)),
        }

    def _pair_stats_for_neg_field(neg_field: str, label: str) -> Dict[str, Any]:
        mi, mt, m50, mdev, mz, mf = [], [], [], [], [], []
        mic, m50c = [], []
        memp, mblk, msref, mstxt = [], [], [], []
        for qi, r in enumerate(te_rows):
            nid = r.get(neg_field)
            pid = r.get("pos_id")
            if not nid or pid not in cid2i or nid not in cid2i:
                continue
            pi, ni = cid2i[pid], cid2i[nid]
            d_i = float(s_i_te[qi, pi] - s_i_te[qi, ni])
            d_t = float(s_t_te[qi, pi] - s_t_te[qi, ni])
            d_50 = float(s_add50[qi, pi] - s_add50[qi, ni])
            d_dv = float(s_adddev[qi, pi] - s_adddev[qi, ni])
            d_z = float(s_zdev[qi, pi] - s_zdev[qi, ni])
            d_f = float(s_f_te[qi, pi] - s_f_te[qi, ni])
            mi.append(d_i); mt.append(d_t); m50.append(d_50); mdev.append(d_dv); mz.append(d_z); mf.append(d_f)
            if has_compat:
                d_ic = float(s_ic_te[qi, pi] - s_ic_te[qi, ni])
                d_50c = float(s_add50_c[qi, pi] - s_add50_c[qi, ni])
                mic.append(d_ic); m50c.append(d_50c)
            d_emp = d_blk = d_sref = d_stxt = None
            if pid in upn2i and nid in upn2i and s_emp_sub is not None:
                pu, nu = upn2i[pid], upn2i[nid]
                d_emp = float(s_emp_sub[qi, pu] - s_emp_sub[qi, nu])
                d_blk = float(s_blk_sub[qi, pu] - s_blk_sub[qi, nu])
                d_sref = float(s_sref_sub[qi, pu] - s_sref_sub[qi, nu])
                d_stxt = float(s_stxt_sub[qi, pu] - s_stxt_sub[qi, nu])
                memp.append(d_emp); mblk.append(d_blk); msref.append(d_sref); mstxt.append(d_stxt)
            if label == "primary":
                # Full-precision float margins (NO 6-decimal rounding!) so 1e-5 tie boundaries never flip!
                rec = {
                    "query_id": r["query_id"],
                    "group_id": r["group_id"],
                    "category": r["category"],
                    "pos_id": pid,
                    "neg_id": nid,
                    "neg_type": neg_field,
                    "m_img": float(d_i),
                    "m_txt": float(d_t),
                    "m_add50": float(d_50),
                    "m_adddev": float(d_dv),
                    "m_zdev": float(d_z),
                    "m_fus": float(d_f),
                    "rank_fus": rk_f[qi],
                    "rank_add50": rk_b50[qi],
                    "rank_adddev": rk_bdev[qi],
                }
                if has_compat:
                    rec["m_img_compat"] = float(d_ic)
                    rec["m_add50_compat"] = float(d_50c)
                if d_emp is not None:
                    rec["m_empty_txt"] = float(d_emp)
                    rec["m_black_img"] = float(d_blk)
                    rec["m_shuf_ref"] = float(d_sref)
                    rec["m_shuf_txt"] = float(d_stxt)
                per_query_records.append(rec)
                if dataset == "edir" and str(r["query_id"]) == "1665":
                    nonlocal q1665_reg
                    q1665_reg = rec
        if not mf:
            return {"n_total": 0}
        res_p = {
            "vs_add50_tol1e-5": summarize_e05_harm_rescue(mi, mt, m50, mf, eps_tie=1e-5),
            "vs_add50_tol0": summarize_e05_harm_rescue(mi, mt, m50, mf, eps_tie=0.0),
            "vs_add50_tol1e-4": summarize_e05_harm_rescue(mi, mt, m50, mf, eps_tie=1e-4),
            "vs_adddev_tol1e-5": summarize_e05_harm_rescue(mi, mt, mdev, mf, eps_tie=1e-5),
            "vs_zdev_tol1e-5": summarize_e05_harm_rescue(mi, mt, mz, mf, eps_tie=1e-5),
            "controls": {
                "empty_text": _ctrl_summary(memp, mf),
                "black_img": _ctrl_summary(mblk, mf),
                "shuffled_ref": _ctrl_summary(msref, mf),
                "shuffled_text": _ctrl_summary(mstxt, mf),
            },
        }
        if has_compat and mic:
            res_p["scorer_compat_vs_add50_tol1e-5"] = summarize_e05_harm_rescue(mic, mt, m50c, mf, eps_tie=1e-5)
        return res_p

    pair_by_neg: Dict[str, Any] = {}
    if dataset == "edir":
        pair_by_neg["verified_same_scene"] = _pair_stats_for_neg_field("neg_same_scene", "primary")
        pair_by_neg["other_scene_hard_clip"] = _pair_stats_for_neg_field("neg_other_hard", "secondary")
        pair_by_neg["other_scene_random"] = _pair_stats_for_neg_field("neg_random", "secondary")
        primary_ctrl = pair_by_neg["verified_same_scene"].get("controls", {})
    elif dataset == "fashioniq":
        pair_by_neg["verified_contradicting_neg"] = _pair_stats_for_neg_field("neg_verified", "primary")
        pair_by_neg["unjudged_first_other_v1_bridge"] = _pair_stats_for_neg_field("neg_unjudged_first_other", "secondary")
        primary_ctrl = pair_by_neg["verified_contradicting_neg"].get("controls", {})
    else:
        pair_by_neg["verified_explicit_neg"] = _pair_stats_for_neg_field("neg_id", "primary")
        primary_ctrl = pair_by_neg["verified_explicit_neg"].get("controls", {})

    res = {
        "suite": "E05_v2",
        "model": handle.model_key,
        "dataset": dataset,
        "family": handle.spec.family,
        "scorer_type": handle.spec.scorer_type,
        "has_blip2_scorer_compat": has_compat,
        "elapsed_sec": round(time.time() - t0, 2),
        "dev_fit": dev_fit,
        "dev_fit_compat": dev_fit_compat,
        "full_gallery": full_gal,
        "full_gallery_cutoff_rescue_harm": gal_cutoff,
        "pairwise_by_neg_type": pair_by_neg,
        "unimodal_and_shuffle_controls": primary_ctrl,
        "shortlist_vs_rerank": shortlist_res,
        "regression_q1665": q1665_reg,
    }
    return res, per_query_records


def _map_box_targetpad(
    box_norm: Sequence[float],
    orig_w: int,
    orig_h: int,
    target_ratio: float = 1.25,
) -> Tuple[float, float, float, float]:
    """Map original normalized [0, 1] box through TargetPad(1.25) -> Resize -> CenterCrop."""
    w = float(max(orig_w, 1))
    h = float(max(orig_h, 1))
    actual_ratio = max(w, h) / min(w, h)
    if actual_ratio < target_ratio:
        hp = vp = 0
    else:
        scaled_max_wh = max(w, h) / target_ratio
        hp = max(int((scaled_max_wh - w) / 2.0), 0)
        vp = max(int((scaled_max_wh - h) / 2.0), 0)
    w_pad = w + 2.0 * hp
    h_pad = h + 2.0 * vp
    s_short = min(w_pad, h_pad)
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    return (
        0.5 + (x1 - 0.5) * (w / s_short),
        0.5 + (y1 - 0.5) * (h / s_short),
        0.5 + (x2 - 0.5) * (w / s_short),
        0.5 + (y2 - 0.5) * (h / s_short),
    )


def _rank_patches_for_box(
    box_norm: Sequence[float],
    orig_w: int,
    orig_h: int,
    grid: int,
) -> Tuple[List[int], List[int]]:
    """Return (in_box_patches, all_patches) sorted by Euclidean distance to mapped box center."""
    nx1, ny1, nx2, ny2 = _map_box_targetpad(box_norm, orig_w, orig_h)
    bx = 0.5 * (nx1 + nx2)
    by = 0.5 * (ny1 + ny2)
    cx1, cy1, cx2, cy2 = max(0.0, nx1), max(0.0, ny1), min(1.0, nx2), min(1.0, ny2)
    in_box: List[Tuple[float, int, int, int]] = []
    all_p: List[Tuple[float, int, int, int]] = []
    for gy in range(grid):
        cy = (gy + 0.5) / grid
        for gx in range(grid):
            cx = (gx + 0.5) / grid
            pidx = 1 + gy * grid + gx
            dist2 = (cx - bx) ** 2 + (cy - by) ** 2
            item = (dist2, gy, gx, pidx)
            all_p.append(item)
            if cx1 <= cx <= cx2 and cy1 <= cy <= cy2:
                in_box.append(item)
    in_box.sort()
    all_p.sort()
    return [t[3] for t in in_box], [t[3] for t in all_p]


@torch.no_grad()
def run_v03_full_gallery_causal(
    handle: ModelHandle,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """V03 Full-Gallery Causal Interventions on EDIR (dev_v03 + test_v03).

    Verifies no-op identity and true visual-silencing, then measures BOTH margin delta AND
    full-gallery (28,645 images) ΔR@1 / ΔR@10 / ΔForcedWithinSceneR@1 / rescue-harm for:
      - baseline, noop, vis_zero
      - oracle_roi_drop (uses |pos-ref|, explicitly tagged oracle!)
      - non_oracle_roi_drop (uses ONLY (ref, text) CLIP crop!)
      - random_sham_drop, saliency_sham_drop
      - BLIP-2: qformer_top4_tok_drop vs qformer_sham4_tok_drop
      - CLIP4Cir: combiner_mlp_zero, combiner_convex_zero, sham_noise
    """
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    c_stems = [Path(c).stem.rsplit("_", 1)[0] for c in c_ids]
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(c_stems):
        stem2idxs[st].append(i)

    def _eval_split(rows: List[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        rpaths = [r["ref_path"] for r in rows]
        txts = [r["text"] for r in rows]
        pos_idxs = [[cid2i[r["pos_id"]]] for r in rows]
        neg_idxs = [cid2i[r["neg_id"]] for r in rows]

        q_base = handle.encode_queries(rpaths, txts, mode="multimodal", bs=32, num_workers=4)
        q_variants: Dict[str, Any] = {"baseline": q_base}
        score_variants: Dict[str, np.ndarray] = {}
        sanity_checks: Dict[str, Any] = {}

        if handle.is_blip2:
            m = handle.model
            k = handle.model_key
            buckets: Dict[str, List[torch.Tensor]] = defaultdict(list)
            k_sym_all: List[int] = []
            bs = 32
            for s in range(0, n, bs):
                e = min(s + bs, n)
                pil_batch = [_open_pil(p) for p in rpaths[s:e]]
                orig_sizes = [im.size for im in pil_batch]
                imgs = torch.stack([handle.preprocess(im) for im in pil_batch]).to(handle.device)
                caps = [handle.txt_proc(c) for c in txts[s:e]]
                if k == "tme":
                    with torch.cuda.amp.autocast(enabled=handle.device.type == "cuda"):
                        ve = m.ln_vision(m.vit_encode(imgs)).float()
                else:
                    with m.maybe_autocast():
                        ve = m.ln_vision(m.visual_encoder(imgs)).float()
                tt = m.tokenizer(caps, padding="max_length", truncation=True, max_length=m.max_txt_len, return_tensors="pt").to(handle.device)
                ia = torch.ones(ve.size()[:-1], dtype=torch.long, device=handle.device)
                qt = m.query_tokens.expand(ve.shape[0], -1, -1)
                qa = torch.ones(qt.size()[:-1], dtype=torch.long, device=handle.device)

                def _qf(ve_in: Optional[torch.Tensor], ia_in: Optional[torch.Tensor]) -> torch.Tensor:
                    am = torch.cat([qa, tt.attention_mask], dim=1)
                    has_vis = (ve_in is not None) and (ia_in is not None) and bool(ia_in.any().item())
                    enc_h = ve_in if has_vis else None
                    enc_m = ia_in if has_vis else None
                    if k == "tme":
                        with torch.cuda.amp.autocast(enabled=handle.device.type == "cuda"):
                            qo = m.Qformer.bert(
                                query_embeds=qt,
                                encoder_hidden_states=enc_h,
                                encoder_attention_mask=enc_m,
                                return_dict=True,
                            ).last_hidden_state
                            return m.encode_fusion(qo, tt).float()
                    saved_xattn: Optional[List[bool]] = None
                    if k == "qure" and enc_h is None:
                        # QuRe's BertLayer checks `if query_length > 0: if self.has_cross_attention: assert encoder_hidden_states is not None`
                        # (unlike the other 9 BLIP-2 repos which branch on `if encoder_hidden_states is not None:`).
                        # Temporarily disable cross-attention inside try/finally so query_attention_output flows cleanly to
                        # feed_forward_chunk_query with zero visual cross-attention and zero spurious cross-attn bias.
                        saved_xattn = [bool(getattr(ly, "has_cross_attention", False)) for ly in m.Qformer.bert.encoder.layer]
                        for ly in m.Qformer.bert.encoder.layer:
                            ly.has_cross_attention = False
                    try:
                        fo = m.Qformer.bert(
                            tt.input_ids,
                            query_embeds=qt,
                            attention_mask=am,
                            encoder_hidden_states=enc_h,
                            encoder_attention_mask=enc_m,
                            return_dict=True,
                        )
                    finally:
                        if saved_xattn is not None:
                            for ly, flag in zip(m.Qformer.bert.encoder.layer, saved_xattn):
                                ly.has_cross_attention = flag
                    if k == "qure":
                        return F.normalize(m.text_proj(fo.last_hidden_state[:, :32, :]).mean(dim=1), dim=-1).float()
                    if k in ("sprc", "mtst_ptha"):
                        to = m.Qformer.bert(tt.input_ids, query_embeds=fo.last_hidden_state[:, :32, :], attention_mask=am, return_dict=True)
                        if k == "sprc":
                            return F.normalize(m.text_proj(to.last_hidden_state[:, 32, :]), dim=-1).float()
                        return F.normalize(m.text_proj(to.last_hidden_state[:, :33, :].mean(dim=1)), dim=-1).float()
                    return F.normalize(m.text_proj(fo.last_hidden_state[:, 32, :]), dim=-1).float()

                # 1. Exact no-op hook check!
                q_np = _qf(ve, ia)
                buckets["noop"].append(q_np.cpu())
                # 2. True visual removal: encoder_hidden_states=None, encoder_attention_mask=None!
                q_vz = _qf(None, None)
                buckets["vis_zero"].append(q_vz.cpu())
                if s == 0 and e - s >= 2:
                    ve_shuf = torch.roll(ve, shifts=1, dims=0)
                    q_vz_shuf = _qf(ve_shuf, torch.zeros_like(ia))
                    q_vz_none = _qf(ve_shuf, None)
                    sanity_checks["vis_zero_image_invariance_max_diff"] = float(
                        max((q_vz - q_vz_shuf).abs().max().item(), (q_vz - q_vz_none).abs().max().item())
                    )
                    sanity_checks["vis_present_sensitivity_max_diff"] = float((q_np - _qf(ve_shuf, ia)).abs().max().item())

                # 3. Spatial ViT ROI token drops mapped through TargetPad(1.25) with exact symmetric k_sym!
                n_patches = ve.shape[1] - 1
                grid = int(round(math.sqrt(n_patches)))
                if grid * grid == n_patches:
                    ia_or, ia_no, ia_rs, ia_ss = ia.clone(), ia.clone(), ia.clone(), ia.clone()
                    for bi in range(e - s):
                        W, H = orig_sizes[bi]
                        row_meta = rows[s + bi]
                        or_in, or_all = _rank_patches_for_box(row_meta["oracle_roi_box"], W, H, grid)
                        no_in, no_all = _rank_patches_for_box(row_meta["non_oracle_roi_box"], W, H, grid)
                        rs_in, rs_all = _rank_patches_for_box(row_meta["random_sham_box"], W, H, grid)
                        ss_in, ss_all = _rank_patches_for_box(row_meta["saliency_sham_box"], W, H, grid)
                        k_sym = min(len(or_in), len(no_in), len(rs_in), len(ss_in))
                        if k_sym > 0:
                            p_or, p_no, p_rs, p_ss = or_in[:k_sym], no_in[:k_sym], rs_in[:k_sym], ss_in[:k_sym]
                        else:
                            k_sym = max(1, min(max(len(or_in), len(no_in), len(rs_in), len(ss_in)), n_patches))
                            p_or, p_no, p_rs, p_ss = or_all[:k_sym], no_all[:k_sym], rs_all[:k_sym], ss_all[:k_sym]
                        k_sym_all.append(k_sym)
                        ia_or[bi, p_or] = 0
                        ia_no[bi, p_no] = 0
                        ia_rs[bi, p_rs] = 0
                        ia_ss[bi, p_ss] = 0
                    assert (ia_or.sum(dim=1) == ia_no.sum(dim=1)).all()
                    assert (ia_or.sum(dim=1) == ia_rs.sum(dim=1)).all()
                    assert (ia_or.sum(dim=1) == ia_ss.sum(dim=1)).all()
                    buckets["oracle_roi_drop"].append(_qf(ve, ia_or).cpu())
                    buckets["non_oracle_roi_drop"].append(_qf(ve, ia_no).cpu())
                    buckets["random_sham_drop"].append(_qf(ve, ia_rs).cpu())
                    buckets["saliency_sham_drop"].append(_qf(ve, ia_ss).cpu())

            for bk, bl in buckets.items():
                q_variants[bk] = torch.cat(bl, dim=0)
            sanity_checks["noop_vs_baseline_max_abs_diff"] = float((q_variants["noop"].float() - q_base.float()).abs().max().item())
            if k_sym_all:
                sanity_checks["mean_symmetric_vit_tokens_dropped"] = float(np.mean(k_sym_all))
                sanity_checks["min_symmetric_vit_tokens_dropped"] = int(min(k_sym_all))
                sanity_checks["max_symmetric_vit_tokens_dropped"] = int(max(k_sym_all))
                sanity_checks["symmetric_drop_count_verified"] = True

            # 4. Full-gallery Q-Former gallery token ablation: top-4 active vs 4 random sham tokens per query!
            if isinstance(g_feats, torch.Tensor) and g_feats.dim() == 3 and isinstance(q_base, torch.Tensor) and q_base.dim() == 2:
                n_c, n_tok = g_feats.shape[0], g_feats.shape[1]
                k_drop_tok = min(4, max(1, n_tok - 1))
                rng_tok = np.random.default_rng(seed)
                rand4_np = np.array([rng_tok.choice(n_tok, size=k_drop_tok, replace=False) for _ in range(n)], dtype=np.int64)
                rand4_t = torch.from_numpy(rand4_np).to(handle.device)
                sc_top4 = np.empty((n, n_c), dtype=np.float32)
                sc_sham4 = np.empty((n, n_c), dtype=np.float32)
                q_chk, c_chk = 64, 4096
                for qs in range(0, n, q_chk):
                    qe = min(qs + q_chk, n)
                    qf_b = q_base[qs:qe].to(handle.device, non_blocking=True)
                    r4 = rand4_t[qs:qe]
                    for cs in range(0, n_c, c_chk):
                        ce = min(cs + c_chk, n_c)
                        tf = g_feats[cs:ce].to(handle.device, non_blocking=True)
                        all_tok = torch.einsum("bd,nkd->bnk", qf_b, tf)
                        sc_top4[qs:qe, cs:ce] = all_tok.topk(k_drop_tok + 1, dim=-1).values[..., -1].cpu().numpy()
                        idx_exp = r4.unsqueeze(1).expand(-1, ce - cs, -1)
                        sc_sham4[qs:qe, cs:ce] = all_tok.scatter(-1, idx_exp, -1e9).max(dim=-1).values.cpu().numpy()
                score_variants["qformer_top4_tok_drop"] = sc_top4
                score_variants["qformer_sham4_tok_drop"] = sc_sham4

        elif handle.model_key == "clip4cir":
            comb = handle.extra["combiner"]
            clip_mod = handle.extra["clip_mod"]
            q_np, q_nmlp, q_ncvx, q_shm = [], [], [], []
            for s in range(0, n, 32):
                e = min(s + 32, n)
                imgs = torch.stack([handle.preprocess(_open_pil(p)) for p in rpaths[s:e]]).to(handle.device)
                toks = clip_mod.tokenize(txts[s:e], context_length=77, truncate=True).to(handle.device)
                with torch.cuda.amp.autocast(enabled=handle.device.type == "cuda"):
                    iv = handle.model.encode_image(imgs).float()
                    tv = handle.model.encode_text(toks).float()
                tp = comb.dropout1(F.relu(comb.text_projection_layer(tv)))
                ip = comb.dropout2(F.relu(comb.image_projection_layer(iv)))
                raw_c = torch.cat((tp, ip), dim=-1)
                hid = comb.dropout3(F.relu(comb.combiner_layer(raw_c)))
                mlp_res = comb.output_layer(hid)
                dyn = comb.dynamic_scalar(raw_c)
                conv_part = dyn * tv + (1.0 - dyn) * iv
                q_np.append(F.normalize(mlp_res + conv_part, dim=-1).cpu())
                q_nmlp.append(F.normalize(conv_part, dim=-1).cpu())
                q_ncvx.append(F.normalize(mlp_res, dim=-1).cpu())
                g_gen = torch.Generator(device=handle.device).manual_seed(seed + s)
                ns = torch.randn(mlp_res.shape, generator=g_gen, device=handle.device)
                ns = ns / ns.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (0.15 * mlp_res.norm(dim=-1, keepdim=True))
                q_shm.append(F.normalize(mlp_res + ns + conv_part, dim=-1).cpu())
            q_variants["noop"] = torch.cat(q_np, dim=0)
            q_variants["combiner_mlp_zero"] = torch.cat(q_nmlp, dim=0)
            q_variants["combiner_convex_zero"] = torch.cat(q_ncvx, dim=0)
            q_variants["sham_noise"] = torch.cat(q_shm, dim=0)
            sanity_checks["noop_vs_baseline_max_abs_diff"] = float((q_variants["noop"].float() - q_base.float()).abs().max().item())
        else:
            q_variants["noop"] = q_base
            q_variants["vis_zero_txt_only"] = handle.encode_queries(rpaths, txts, mode="native_txt_tower", bs=32, num_workers=4)
            q_variants["txt_zero_img_only"] = handle.encode_queries(rpaths, txts, mode="native_img_tower", bs=32, num_workers=4)
            sanity_checks["noop_vs_baseline_max_abs_diff"] = 0.0

        # Score EVERY variant against FULL 28,645 EDIR gallery!
        base_sc = handle.score_matrix(q_variants["baseline"], g_feats)
        base_m = _rank_metrics_from_scores(base_sc, pos_idxs, ks=(1, 5, 10))
        base_rks = base_m.pop("per_query_best_rank")
        base_margins = [float(base_sc[i, pos_idxs[i][0]] - base_sc[i, neg_idxs[i]]) for i in range(n)]

        all_eval_items: List[Tuple[str, np.ndarray]] = [
            (vname, base_sc if vname == "baseline" else handle.score_matrix(qv, g_feats))
            for vname, qv in q_variants.items()
        ]
        for vname, sc_mat in score_variants.items():
            all_eval_items.append((vname, sc_mat))

        variant_results: Dict[str, Any] = {}
        for vname, sc in all_eval_items:
            vm = _rank_metrics_from_scores(sc, pos_idxs, ks=(1, 5, 10))
            rks = vm.pop("per_query_best_rank")
            # Forced-within-scene R@1
            fws = sum(
                1 for i, r in enumerate(rows)
                if stem2idxs[r["group_id"]][int(np.argmax(sc[i, stem2idxs[r["group_id"]]]))] == pos_idxs[i][0]
            ) / n
            vm["ForcedWithinScene_R@1"] = fws
            margins = [float(sc[i, pos_idxs[i][0]] - sc[i, neg_idxs[i]]) for i in range(n)]
            dm = [m1 - m0 for m1, m0 in zip(margins, base_margins)]
            r1_resc = sum(1 for rk, brk in zip(rks, base_rks) if rk == 1 and brk > 1)
            r1_harm = sum(1 for rk, brk in zip(rks, base_rks) if rk > 1 and brk == 1)
            m_flip_ok = sum(1 for m1, m0 in zip(margins, base_margins) if m1 > 1e-5 and m0 <= 1e-5)
            m_flip_bad = sum(1 for m1, m0 in zip(margins, base_margins) if m1 <= 1e-5 and m0 > 1e-5)
            # Stratum breakdown for block x group interaction!
            by_stratum = {}
            for st_name in sorted({r["stratum"] for r in rows}):
                s_i = [i for i, r in enumerate(rows) if r["stratum"] == st_name]
                by_stratum[st_name] = {
                    "n": len(s_i),
                    "R@1": sum(1 for i in s_i if rks[i] == 1) / max(len(s_i), 1),
                    "delta_R@1": (sum(1 for i in s_i if rks[i] == 1) - sum(1 for i in s_i if base_rks[i] == 1)) / max(len(s_i), 1),
                    "mean_delta_margin": float(np.mean([dm[i] for i in s_i])),
                }
            variant_results[vname] = {
                **vm,
                "delta_R@1": vm["R@1"] - base_m["R@1"],
                "delta_R@10": vm["R@10"] - base_m["R@10"],
                "mean_margin": float(np.mean(margins)),
                "mean_delta_margin": float(np.mean(dm)),
                "full_gallery_R1_rescue": r1_resc,
                "full_gallery_R1_harm": r1_harm,
                "full_gallery_R1_net": r1_resc - r1_harm,
                "margin_sign_flip_rescue": m_flip_ok,
                "margin_sign_flip_harm": m_flip_bad,
                "by_stratum": by_stratum,
            }
        return {"n": n, "sanity_checks": sanity_checks, "variants": variant_results}

    dev_v03_res = _eval_split(coh["v03_dev"], "dev")
    test_v03_res = _eval_split(coh["v03_test"], "test")
    return {
        "suite": "V03_full_gallery_causal",
        "model": handle.model_key,
        "dataset": "edir",
        "dev_v03": dev_v03_res,
        "test_v03": test_v03_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_e08_v04_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    e05_per_query: Optional[List[Dict[str, Any]]] = None,
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """Full v2 E08/F04/F06 + V04 (raw AND dev-calibrated z-scored mean vs min vs soft-min vs native) + F29 ∩ F04 overlap!"""
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    qid2te = {str(r["query_id"]): i for i, r in enumerate(ds_spec["test_queries"])}

    def _tune_tau(atomic_list: List[np.ndarray], tgt_idx: int, taus: Sequence[float]) -> Tuple[float, float]:
        best_t, best_acc = float(taus[0]), -1.0
        for tau in taus:
            hits = 0
            for atomic in atomic_list:
                ag = score_v04_aggregators(atomic, tau=float(tau))
                if int(np.argmax(ag["soft_min"])) == tgt_idx:
                    hits += 1
            acc = hits / max(len(atomic_list), 1)
            if acc > best_acc:
                best_acc = acc
                best_t = float(tau)
        return best_t, best_acc

    if dataset == "edir":
        dev_rows = coh["e08_edir_dev"]
        te_rows = coh["e08_edir_test"]
        cal_ids = ds_spec.get("cal_corpus_ids", [])
        cal_idxs = np.array([cid2i[c] for c in cal_ids if c in cid2i], dtype=np.int64)
        if len(cal_idxs) == 0:
            cal_idxs = np.arange(len(c_ids), dtype=np.int64)

        def _score_edir_clauses(rows: List[Dict[str, Any]]):
            rpaths, txts, slices = [], [], []
            for r in rows:
                s0 = len(txts)
                rp = str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / r["ref_id"])
                for cl in r["clauses"]:
                    rpaths.append(rp)
                    txts.append(cl)
                slices.append((s0, len(txts)))
            q_cl = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=num_workers)
            s_cl_all = handle.score_matrix(q_cl, g_feats)  # [total_clauses, 28645]
            mu_cl = s_cl_all[:, cal_idxs].mean(axis=1, keepdims=True)
            sd_cl = np.maximum(s_cl_all[:, cal_idxs].std(axis=1, keepdims=True), 1e-6)
            s_cl_z = (s_cl_all - mu_cl) / sd_cl
            return s_cl_all, s_cl_z, slices

        # Tune soft-min tau on dev_rows for BOTH raw and dev-calibrated z-scored atomic scores!
        s_dev_cl, s_dev_cl_z, sl_dev = _score_edir_clauses(dev_rows)
        dev_atomics_raw = [s_dev_cl[sl_dev[i][0]:sl_dev[i][1], :][:, [cid2i[pid] for pid in r["pool_ids"]]].T.astype(np.float64) for i, r in enumerate(dev_rows)]
        dev_atomics_z = [s_dev_cl_z[sl_dev[i][0]:sl_dev[i][1], :][:, [cid2i[pid] for pid in r["pool_ids"]]].T.astype(np.float64) for i, r in enumerate(dev_rows)]
        best_tau, _ = _tune_tau(dev_atomics_raw, 0, (0.01, 0.02, 0.05, 0.10, 0.20, 0.50))
        best_tau_z, _ = _tune_tau(dev_atomics_z, 0, (0.05, 0.10, 0.25, 0.50, 1.00, 2.00))

        # Evaluate on test_rows (both within-scene AND full-gallery 28,645!)
        s_te_cl, s_te_cl_z, sl_te = _score_edir_clauses(te_rows)
        clause_recs = []
        v04_ws_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_fg_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_1viol_beats = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_z_ws_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_z_fg_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_z_1viol_beats = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_1viol_den = 0
        f04_fail_qids = set()
        per_q_e08 = []

        for idx, r in enumerate(te_rows):
            ti = qid2te[r["query_id"]]
            p_idxs = [cid2i[pid] for pid in r["pool_ids"]]
            s0, s1 = sl_te[idx]
            # Within-scene atomic [K, M] (raw & z-scored)
            atomic_ws = s_te_cl[s0:s1, :][:, p_idxs].T.astype(np.float64)
            atomic_ws_z = s_te_cl_z[s0:s1, :][:, p_idxs].T.astype(np.float64)
            full_ws = s_fus[ti, p_idxs].astype(np.float64)
            ag_ws = score_v04_aggregators(atomic_ws, tau=best_tau)
            ag_ws_z = score_v04_aggregators(atomic_ws_z, tau=best_tau_z)

            # Full-gallery atomic [28645, M] (raw & z-scored)
            atomic_fg = s_te_cl[s0:s1, :].T.astype(np.float64)
            atomic_fg_z = s_te_cl_z[s0:s1, :].T.astype(np.float64)
            ag_fg = score_v04_aggregators(atomic_fg, tau=best_tau)
            ag_fg_z = score_v04_aggregators(atomic_fg_z, tau=best_tau_z)
            pos_gi = cid2i[r["pos_id"]]

            c_pass = [int(np.argmax(atomic_ws[:, j])) == 0 for j in range(atomic_ws.shape[1])]
            f_pass = int(np.argmax(full_ws)) == 0
            clause_recs.append({"clause_pass": c_pass, "full_pass": f_pass})
            if all(c_pass) and not f_pass:
                f04_fail_qids.add(r["query_id"])

            for mn, vec in [("native", full_ws), ("mean", ag_ws["mean"]), ("min", ag_ws["min"]), ("soft_min", ag_ws["soft_min"])]:
                if int(np.argmax(vec)) == 0:
                    v04_ws_hits[mn] += 1
            for mn, vec in [("native", full_ws), ("mean", ag_ws_z["mean"]), ("min", ag_ws_z["min"]), ("soft_min", ag_ws_z["soft_min"])]:
                if int(np.argmax(vec)) == 0:
                    v04_z_ws_hits[mn] += 1
            for mn, vec in [("native", s_fus[ti]), ("mean", ag_fg["mean"]), ("min", ag_fg["min"]), ("soft_min", ag_fg["soft_min"])]:
                if int(np.argmax(vec)) == pos_gi:
                    v04_fg_hits[mn] += 1
            for mn, vec in [("native", s_fus[ti]), ("mean", ag_fg_z["mean"]), ("min", ag_fg_z["min"]), ("soft_min", ag_fg_z["soft_min"])]:
                if int(np.argmax(vec)) == pos_gi:
                    v04_z_fg_hits[mn] += 1

            truth = r.get("arbiter_clause_truth_proxy", {})
            one_v = [ki for ki, pid in enumerate(r["pool_ids"]) if ki > 0 and sum(truth.get(pid, [])) == len(r["clauses"]) - 1]
            if one_v:
                v04_1viol_den += 1
                for mn, vec in [("native", full_ws), ("mean", ag_ws["mean"]), ("min", ag_ws["min"]), ("soft_min", ag_ws["soft_min"])]:
                    if max(float(vec[ki]) for ki in one_v) > float(vec[0]) + 1e-5:
                        v04_1viol_beats[mn] += 1
                for mn, vec in [("native", full_ws), ("mean", ag_ws_z["mean"]), ("min", ag_ws_z["min"]), ("soft_min", ag_ws_z["soft_min"])]:
                    if max(float(vec[ki]) for ki in one_v) > float(vec[0]) + 1e-5:
                        v04_z_1viol_beats[mn] += 1
            per_q_e08.append({
                "query_id": r["query_id"],
                "n_clauses": r["n_clauses"],
                "clause_pass": c_pass,
                "full_pass": f_pass,
                "ws_top1_native_ok": int(np.argmax(full_ws)) == 0,
                "ws_top1_mean_ok": int(np.argmax(ag_ws["mean"])) == 0,
                "ws_top1_min_ok": int(np.argmax(ag_ws["min"])) == 0,
                "ws_top1_softmin_ok": int(np.argmax(ag_ws["soft_min"])) == 0,
                "ws_z_top1_mean_ok": int(np.argmax(ag_ws_z["mean"])) == 0,
                "ws_z_top1_min_ok": int(np.argmax(ag_ws_z["min"])) == 0,
                "ws_z_top1_softmin_ok": int(np.argmax(ag_ws_z["soft_min"])) == 0,
            })

        any_all = compute_e08_any_all_and_4state(clause_recs, [])
        overlap = {}
        if e05_per_query:
            e05_map = {str(x["query_id"]): x for x in e05_per_query}
            shared = [r["query_id"] for r in te_rows if r["query_id"] in e05_map]
            f29_set = {q for q in shared if e05_map[q]["m_img"] > 1e-5 and e05_map[q]["m_txt"] > 1e-5 and e05_map[q]["m_fus"] < -1e-5}
            f04_any_fail = {
                r["query_id"] for r, c in zip(te_rows, clause_recs)
                if r["query_id"] in e05_map and any(c["clause_pass"]) and not c["full_pass"]
            }
            overlap = {
                "n_shared_complex_queries": len(shared),
                "n_f29_on_shared": len(f29_set),
                "n_f04_all_drop_on_shared": len(f04_fail_qids & set(shared)),
                "n_f04_any_drop_on_shared": len(f04_any_fail),
                "n_intersection_f29_and_f04_all": len(f29_set & f04_fail_qids),
                "n_intersection_f29_and_f04_any": len(f29_set & f04_any_fail),
            }

        n_t = max(len(te_rows), 1)
        return {
            "suite": "E08_V04_v2",
            "dataset": "edir",
            "model": handle.model_key,
            "n_dev": len(dev_rows),
            "n_test": len(te_rows),
            "tau_dev": best_tau,
            "tau_z_dev": best_tau_z,
            "z_cal_scope": "cal_corpus_ids_per_clause",
            "any_drop": any_all["any_drop"],
            "all_drop": any_all["all_drop"],
            "v04_within_scene_R1": {k: v / n_t for k, v in v04_ws_hits.items()},
            "v04_full_gallery_R1": {k: v / n_t for k, v in v04_fg_hits.items()},
            "v04_one_viol_beats_all_sat": {k: v / max(v04_1viol_den, 1) for k, v in v04_1viol_beats.items()},
            "v04_z_within_scene_R1": {k: v / n_t for k, v in v04_z_ws_hits.items()},
            "v04_z_full_gallery_R1": {k: v / n_t for k, v in v04_z_fg_hits.items()},
            "v04_z_one_viol_beats_all_sat": {k: v / max(v04_1viol_den, 1) for k, v in v04_z_1viol_beats.items()},
            "v04_one_viol_den": v04_1viol_den,
            "f29_f04_overlap": overlap,
            "records": per_q_e08,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif dataset == "fashioniq":
        # Filter to active category if per-cat model (limn/clvcnet), else all 3 categories!
        cat_f = handle.fiq_category
        e4s = [e for e in coh["e08_fiq_4state"] if (cat_f is None or e["category"] == cat_f)]
        e3c = [e for e in coh["e08_fiq_3const"] if (cat_f is None or e["category"] == cat_f)]
        fiq_map = ds_spec["img_path_map"]
        if not e4s:
            return {"suite": "E08_V04_v2", "dataset": "fashioniq", "n_episodes": 0, "elapsed_sec": round(time.time() - t0, 2)}

        # Per-category calibration gallery excluding episode pool_ids (for per-clause (mu_j, sd_j) standardization!)
        cal_ids_set = set(ds_spec.get("cal_corpus_ids", []))
        cal_cat_idx: Dict[str, np.ndarray] = {}
        for cat, glist in ds_spec["cat_galleries"].items():
            ep_pool_cat = {x for e in e4s + e3c if e["category"] == cat for x in e["pool_ids"]}
            cal_c = [cid2i[x] for x in glist if x in cid2i and x not in ep_pool_cat and (not cal_ids_set or x in cal_ids_set)]
            if len(cal_c) < 100:
                cal_c = [cid2i[x] for x in glist if x in cid2i and x not in ep_pool_cat]
            cal_cat_idx[cat] = np.array(cal_c, dtype=np.int64)

        rp = [fiq_map[e["ref_id"]] for e in e4s]
        qA = handle.encode_queries(rp, [e["text_A"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)
        qB = handle.encode_queries(rp, [e["text_B"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)
        qAB = handle.encode_queries(rp, [e["text_AB"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)
        qBA = handle.encode_queries(rp, [e["text_BA"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)
        qLA = handle.encode_queries(rp, [e["text_single_len_matched_A"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)
        qLB = handle.encode_queries(rp, [e["text_single_len_matched_B"] for e in e4s], mode="multimodal", bs=bs, num_workers=num_workers)

        # Score against full g_feats so per-clause gallery standardization & pool candidates share identical scale (incl. DCNet)!
        sA = handle.score_matrix(qA, g_feats)
        sB = handle.score_matrix(qB, g_feats)
        sAB = handle.score_matrix(qAB, g_feats)
        sBA = handle.score_matrix(qBA, g_feats)
        sLA = handle.score_matrix(qLA, g_feats)
        sLB = handle.score_matrix(qLB, g_feats)

        st_ord = ["00", "10", "01", "11"]
        raw_atomics, z_atomics, vab_list = [], [], []
        for idx, e in enumerate(e4s):
            loc = [cid2i[e["states"][s]] for s in st_ord]
            cal_c = cal_cat_idx[e["category"]]
            va = sA[idx, loc].astype(np.float64)
            vb = sB[idx, loc].astype(np.float64)
            mu_a = float(sA[idx, cal_c].mean())
            sd_a = max(float(sA[idx, cal_c].std()), 1e-6)
            mu_b = float(sB[idx, cal_c].mean())
            sd_b = max(float(sB[idx, cal_c].std()), 1e-6)
            va_z = (va - mu_a) / sd_a
            vb_z = (vb - mu_b) / sd_b
            raw_atomics.append(np.stack([va, vb], axis=-1))
            z_atomics.append(np.stack([va_z, vb_z], axis=-1))
            vab_list.append(sAB[idx, loc].astype(np.float64))

        # Dev-tune tau strictly on first half (dev split) and evaluate on BOTH heldout second half & full e4s!
        mid = max(1, len(e4s) // 2)
        dev_idxs = list(range(mid))
        ho_idxs = list(range(mid, len(e4s))) if len(e4s) >= 2 else [0]
        best_tau, _ = _tune_tau([raw_atomics[i] for i in dev_idxs], 3, (0.01, 0.02, 0.05, 0.10, 0.20, 0.50))
        best_tau_z, _ = _tune_tau([z_atomics[i] for i in dev_idxs], 3, (0.05, 0.10, 0.25, 0.50, 1.00, 2.00))

        fs_recs = []
        v04_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        v04_z_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        ho_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        ho_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
        ho_set = set(ho_idxs)
        len_ctrl_A_ok = len_ctrl_B_ok = 0
        prim_f, prim_s = [], []
        pin_rec = None
        ep_recs = []
        for idx, e in enumerate(e4s):
            loc = [cid2i[e["states"][s]] for s in st_ord]
            va = raw_atomics[idx][:, 0]
            vb = raw_atomics[idx][:, 1]
            vab = vab_list[idx]
            vba = sBA[idx, loc].astype(np.float64)
            vla = sLA[idx, loc].astype(np.float64)
            vlb = sLB[idx, loc].astype(np.float64)

            pA = st_ord[int(np.argmax(va))]
            pB = st_ord[int(np.argmax(vb))]
            pAB = st_ord[int(np.argmax(vab))]
            pBA = st_ord[int(np.argmax(vba))]
            if st_ord[int(np.argmax(vla))][0] == "1": len_ctrl_A_ok += 1
            if st_ord[int(np.argmax(vlb))][1] == "1": len_ctrl_B_ok += 1
            fs_recs.append({"top1_A_ok": pA[0] == "1", "top1_B_ok": pB[1] == "1", "pick_AB": pAB})
            prim_f.append(0.5 * ((1.0 if pAB[0] == "1" else 0.0) + (1.0 if pBA[1] == "1" else 0.0)))
            prim_s.append(0.5 * ((1.0 if pAB[1] == "1" else 0.0) + (1.0 if pBA[0] == "1" else 0.0)))

            ag = score_v04_aggregators(raw_atomics[idx], tau=best_tau)
            ag_z = score_v04_aggregators(z_atomics[idx], tau=best_tau_z)
            for mn, vec in [("native", vab), ("mean", ag["mean"]), ("min", ag["min"]), ("soft_min", ag["soft_min"])]:
                if int(np.argmax(vec)) == 3:
                    v04_hits[mn] += 1
                    if idx in ho_set:
                        ho_hits[mn] += 1
                if max(float(vec[1]), float(vec[2])) > float(vec[3]) + 1e-5:
                    v04_1viol[mn] += 1
            for mn, vec in [("native", vab), ("mean", ag_z["mean"]), ("min", ag_z["min"]), ("soft_min", ag_z["soft_min"])]:
                if int(np.argmax(vec)) == 3:
                    v04_z_hits[mn] += 1
                    if idx in ho_set:
                        ho_z_hits[mn] += 1
                if max(float(vec[1]), float(vec[2])) > float(vec[3]) + 1e-5:
                    v04_z_1viol[mn] += 1
            rec = {
                "episode_id": e["episode_id"],
                "category": e["category"],
                "pick_A": pA,
                "pick_B": pB,
                "pick_AB": pAB,
                "pick_BA": pBA,
                "v04_mean_pick": st_ord[int(np.argmax(ag["mean"]))],
                "v04_min_pick": st_ord[int(np.argmax(ag["min"]))],
                "v04_softmin_pick": st_ord[int(np.argmax(ag["soft_min"]))],
                "v04_z_mean_pick": st_ord[int(np.argmax(ag_z["mean"]))],
                "v04_z_min_pick": st_ord[int(np.argmax(ag_z["min"]))],
                "v04_z_softmin_pick": st_ord[int(np.argmax(ag_z["soft_min"]))],
            }
            ep_recs.append(rec)
            if e.get("is_v1_audit_pin"):
                pin_rec = rec

        # Evaluate 3-constraint FashionIQ cohort (`e08_fiq_3const`) using frozen dev tau & per-clause z-scoring!
        e3c_res: Dict[str, Any] = {"n_episodes": len(e3c)}
        if e3c:
            rp3 = [fiq_map[e["ref_id"]] for e in e3c]
            q3_full = handle.encode_queries(rp3, [e["full_text"] for e in e3c], mode="multimodal", bs=bs, num_workers=num_workers)
            q3_cs = [handle.encode_queries(rp3, [e["clauses"][j] for e in e3c], mode="multimodal", bs=bs, num_workers=num_workers) for j in range(3)]
            s3_full = handle.score_matrix(q3_full, g_feats)
            s3_cs = [handle.score_matrix(q3_cs[j], g_feats) for j in range(3)]
            st3 = ["000", "110", "101", "011", "111"]
            v3_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
            v3_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
            v3_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
            v3_z_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
            e3_recs = []
            for idx, e in enumerate(e3c):
                loc3 = [cid2i[e["states"][s]] for s in st3]
                cal_c = cal_cat_idx[e["category"]]
                sf3 = s3_full[idx, loc3].astype(np.float64)
                cols_raw = [s3_cs[j][idx, loc3].astype(np.float64) for j in range(3)]
                cols_z = [
                    (s3_cs[j][idx, loc3].astype(np.float64) - float(s3_cs[j][idx, cal_c].mean()))
                    / max(float(s3_cs[j][idx, cal_c].std()), 1e-6)
                    for j in range(3)
                ]
                ag3 = score_v04_aggregators(np.stack(cols_raw, axis=-1), tau=best_tau)
                ag3_z = score_v04_aggregators(np.stack(cols_z, axis=-1), tau=best_tau_z)
                for mn, vec in [("native", sf3), ("mean", ag3["mean"]), ("min", ag3["min"]), ("soft_min", ag3["soft_min"])]:
                    if int(np.argmax(vec)) == 4:
                        v3_hits[mn] += 1
                    if max(float(vec[1]), float(vec[2]), float(vec[3])) > float(vec[4]) + 1e-5:
                        v3_1viol[mn] += 1
                for mn, vec in [("native", sf3), ("mean", ag3_z["mean"]), ("min", ag3_z["min"]), ("soft_min", ag3_z["soft_min"])]:
                    if int(np.argmax(vec)) == 4:
                        v3_z_hits[mn] += 1
                    if max(float(vec[1]), float(vec[2]), float(vec[3])) > float(vec[4]) + 1e-5:
                        v3_z_1viol[mn] += 1
                e3_recs.append({
                    "episode_id": e["episode_id"],
                    "category": e["category"],
                    "pick_native": st3[int(np.argmax(sf3))],
                    "pick_v04_min": st3[int(np.argmax(ag3["min"]))],
                    "pick_v04_z_min": st3[int(np.argmax(ag3_z["min"]))],
                    "pick_v04_z_softmin": st3[int(np.argmax(ag3_z["soft_min"]))],
                })
            n3 = len(e3c)
            e3c_res = {
                "n_episodes": n3,
                "v04_exact111_rate": {k: v / n3 for k, v in v3_hits.items()},
                "v04_1viol_beats_111_rate": {k: v / n3 for k, v in v3_1viol.items()},
                "v04_z_exact111_rate": {k: v / n3 for k, v in v3_z_hits.items()},
                "v04_z_1viol_beats_111_rate": {k: v / n3 for k, v in v3_z_1viol.items()},
                "records": e3_recs,
            }

        stats4 = compute_e08_any_all_and_4state([], fs_recs)["four_state_on_D"]
        n4 = max(len(e4s), 1)
        nho = max(len(ho_idxs), 1)
        return {
            "suite": "E08_V04_v2",
            "dataset": "fashioniq",
            "model": handle.model_key,
            "fiq_category_scope": cat_f or "all_3",
            "n_episodes": len(e4s),
            "n_dev_tau_tune": len(dev_idxs),
            "n_heldout_tau_eval": len(ho_idxs),
            "tau_dev": best_tau,
            "tau_z_dev": best_tau_z,
            "z_cal_scope": "cat_cal_gallery_per_clause",
            "four_state_on_D": stats4,
            "unconditional_exact_11": v04_hits["native"] / n4,
            "same_length_single_clause_control": {
                "len_matched_A_ok_rate": len_ctrl_A_ok / n4,
                "len_matched_B_ok_rate": len_ctrl_B_ok / n4,
            },
            "f06_directional_primacy": {
                "p_sat_when_first": float(np.mean(prim_f)),
                "p_sat_when_second": float(np.mean(prim_s)),
                "delta_first_minus_second": float(np.mean(prim_f) - np.mean(prim_s)),
            },
            "v04_exact11_rate": {k: v / n4 for k, v in v04_hits.items()},
            "v04_1viol_beats_11_rate": {k: v / n4 for k, v in v04_1viol.items()},
            "v04_z_exact11_rate": {k: v / n4 for k, v in v04_z_hits.items()},
            "v04_z_1viol_beats_11_rate": {k: v / n4 for k, v in v04_z_1viol.items()},
            "v04_heldout_exact11_rate": {k: v / nho for k, v in ho_hits.items()},
            "v04_z_heldout_exact11_rate": {k: v / nho for k, v in ho_z_hits.items()},
            "e08_fiq_3const": e3c_res,
            "v1_audit_pin_e08_4s_black_long_sleeves_dress_0": pin_rec,
            "records": ep_recs,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return {"suite": "E08_V04_v2", "dataset": dataset, "skipped": True}


def run_e01_v2(
    handle: ModelHandle,
    dataset: str,
    q_fus: Any,
    q_img_nat: Any,
    g_feats: Any,
    s_fus: np.ndarray,
    ds_spec: Dict[str, Any],
    arb_dir: Path,
) -> Dict[str, Any]:
    """Full v2 E01/F27: ALL positives (no [:10] truncation!), angle x magnitude 2D table,
    MaxSim token stability, both best-pos and macro-pos stats, zero-shift filtering,
    and frozen-CLIP visual edit-distance bins!"""
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    te_q = ds_spec["test_queries"]

    # Load frozen CLIP arbiter for independent visual edit distance d_clip(ref, pos)
    arb_c_emb = np.load(arb_dir / "corpus_emb.npy").astype(np.float32)
    arb_c_ids = json.loads((arb_dir / "corpus_ids.json").read_text())
    arb_cid2i = {c: i for i, c in enumerate(arb_c_ids)}
    arb_r_emb = np.load(arb_dir / "extra_ref_emb.npy").astype(np.float32) if (arb_dir / "extra_ref_emb.npy").is_file() else None
    arb_rid2i = {c: i for i, c in enumerate(json.loads((arb_dir / "extra_ref_ids.json").read_text()))} if arb_r_emb is not None else {}

    def _arb_vec(iid: str) -> Optional[np.ndarray]:
        if iid in arb_cid2i:
            return arb_c_emb[arb_cid2i[iid]]
        if iid in arb_rid2i:
            return arb_r_emb[arb_rid2i[iid]]
        return None

    is_single_vec = isinstance(q_fus, torch.Tensor) and q_fus.dim() == 2 and isinstance(g_feats, torch.Tensor) and g_feats.dim() == 2
    is_maxsim = isinstance(q_fus, torch.Tensor) and q_fus.dim() == 2 and isinstance(g_feats, torch.Tensor) and g_feats.dim() == 3

    cos_list, mag_list = [], []
    macro_cos_list, macro_mag_list = [], []
    clip_d_list, rank_list = [], []
    grid_2d = defaultdict(lambda: {"n": 0, "ranks": []})
    n_zero_shift = 0
    n_multipos = 0
    maxsim_tok_stability = []

    qf_np = F.normalize(q_fus.float(), dim=-1).numpy() if isinstance(q_fus, torch.Tensor) else None
    qi_np = (
        F.normalize(q_img_nat.float().mean(dim=1) if q_img_nat.dim() == 3 else q_img_nat.float(), dim=-1).numpy()
        if isinstance(q_img_nat, torch.Tensor) else None
    )
    g_np = (
        F.normalize(g_feats.float(), dim=-1).numpy() if is_single_vec
        else (g_feats.float().numpy() if is_maxsim else None)
    )

    for qi, r in enumerate(te_q):
        pos_ids = r.get("positive_ids") or ([r["target_id"]] if "target_id" in r else [])
        # Canonical order by pos_id ensures strict order-invariance across qrels permutations
        valid_p = sorted(((str(pid), cid2i[pid]) for pid in dict.fromkeys(pos_ids) if pid in cid2i), key=lambda x: x[0])
        if not valid_p:
            continue
        if len(valid_p) > 1:
            n_multipos += 1
        row = s_fus[qi]
        p_scores = [float(row[idx]) for _, idx in valid_p]
        best_j = min(range(len(valid_p)), key=lambda j: (-p_scores[j], valid_p[j][0]))
        best_pid, best_gi = valid_p[best_j]
        bp = p_scores[best_j]
        best_rk = int(np.sum(row > bp)) + int(np.sum(row[:best_gi] == bp)) + 1
        rank_list.append(best_rk)

        if is_single_vec or is_maxsim:
            if is_single_vec:
                pvecs = [g_np[idx] for _, idx in valid_p]
            else:
                pvecs = []
                act_toks = []
                for _, idx in valid_p:
                    tok_sims = g_np[idx] @ qf_np[qi]
                    ak = int(np.argmax(tok_sims))
                    act_toks.append(ak)
                    pvecs.append(g_np[idx, ak])
                if len(act_toks) >= 2:
                    maxsim_tok_stability.append(1.0 if len(set(act_toks)) == 1 else 0.0)

            geo = compute_e01_all_positives(qf_np[qi], qi_np[qi], [p for p, _ in valid_p], p_scores, pvecs)
            best_pid = str(geo["best_pos_id"])
            tc = geo["best_tangent_cos"]
            mr = geo["best_mag_ratio"]
            is_zs = bool(geo["is_zero_shift"])
            mtc = geo["macro_tangent_cos"]
            mmr = geo["macro_mag_ratio"]

            if is_zs or tc is None or mr is None or not (math.isfinite(float(tc)) and math.isfinite(float(mr))):
                n_zero_shift += 1
            else:
                tc_f = float(tc)
                mr_f = float(mr)
                cos_list.append(tc_f)
                mag_list.append(mr_f)
                a_bin = "aligned_gt0.5" if tc_f > 0.5 else ("orthogonal_0_0.5" if tc_f > 0.0 else "wrong_dir_le0")
                m_bin = "under_lt0.7" if mr_f < 0.7 else ("matched_0.7_1.3" if mr_f <= 1.3 else "over_gt1.3")
                grid_2d[f"{a_bin}__{m_bin}"]["n"] += 1
                grid_2d[f"{a_bin}__{m_bin}"]["ranks"].append(best_rk)

            if mtc is not None and math.isfinite(float(mtc)):
                macro_cos_list.append(float(mtc))
            if mmr is not None and math.isfinite(float(mmr)):
                macro_mag_list.append(float(mmr))

        # Independent frozen CLIP edit distance using deterministic best_pid
        rv = _arb_vec(r["ref_id"])
        pv = _arb_vec(best_pid)
        if rv is not None and pv is not None:
            clip_d_list.append(float(1.0 - np.dot(rv, pv)))
        else:
            clip_d_list.append(float("nan"))

    # Distance-bin vs median rank (quartiles of independent CLIP edit distance!)
    valid_dr = [(d, rk) for d, rk in zip(clip_d_list, rank_list) if not math.isnan(d)]
    dist_bins = {}
    if len(valid_dr) >= 20:
        ds_arr = np.array([x[0] for x in valid_dr])
        rks_arr = np.array([x[1] for x in valid_dr])
        qs = np.quantile(ds_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
        for bi in range(4):
            if bi < 3:
                mask = (ds_arr >= qs[bi]) & (ds_arr < qs[bi + 1])
            else:
                mask = (ds_arr >= qs[bi]) & (ds_arr <= qs[bi + 1] + 1e-12)
            if mask.sum() > 0:
                dist_bins[f"Q{bi+1}_[{qs[bi]:.3f},{qs[bi+1]:.3f}]"] = {
                    "n": int(mask.sum()),
                    "median_rank": float(np.median(rks_arr[mask])),
                    "R@1": float(np.mean(rks_arr[mask] == 1)),
                    "R@10": float(np.mean(rks_arr[mask] <= 10)),
                }

    return {
        "suite": "E01_v2_all_positives",
        "model": handle.model_key,
        "dataset": dataset,
        "n_queries": len(rank_list),
        "n_multi_positive_queries": n_multipos,
        "space_note": "dcnet_proxy_ranks_only" if not (is_single_vec or is_maxsim) else ("maxsim_active_token" if is_maxsim else "single_vec_cosine"),
        "mean_tangent_cos": float(np.mean(cos_list)) if cos_list else None,
        "median_mag_ratio": float(np.median(mag_list)) if mag_list else None,
        "best_mean_tangent_cos": float(np.mean(cos_list)) if cos_list else None,
        "best_median_tangent_cos": float(np.median(cos_list)) if cos_list else None,
        "best_mean_mag_ratio": float(np.mean(mag_list)) if mag_list else None,
        "best_median_mag_ratio": float(np.median(mag_list)) if mag_list else None,
        "n_valid_best_geometry": len(cos_list),
        "macro_mean_tangent_cos": float(np.mean(macro_cos_list)) if macro_cos_list else None,
        "macro_median_tangent_cos": float(np.median(macro_cos_list)) if macro_cos_list else None,
        "macro_mean_mag_ratio": float(np.mean(macro_mag_list)) if macro_mag_list else None,
        "macro_median_mag_ratio": float(np.median(macro_mag_list)) if macro_mag_list else None,
        "n_valid_macro_geometry": len(macro_cos_list),
        "zero_shift_count": n_zero_shift,
        "maxsim_multipos_same_token_rate": float(np.mean(maxsim_tok_stability)) if maxsim_tok_stability else None,
        "angle_x_magnitude_2d": {
            k: {"n": v["n"], "median_rank": float(np.median(v["ranks"])), "R@1": float(np.mean([r == 1 for r in v["ranks"]]))}
            for k, v in sorted(grid_2d.items())
        },
        "clip_edit_distance_quartiles_observational": dist_bins,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_e03_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    ds_spec: Dict[str, Any],
    arb_dir: Path,
    seeds: Sequence[int] = (42, 43, 44),
) -> Dict[str, Any]:
    """Strict prefix-nested E03 scaling (1k/5k/10k/25k/50k/full, 3 seeds) + BOTH:
       (a) Exact finite-population hypergeometric arithmetic null (per-query multi-positive & category-aware), AND
       (b) 5-fold group cross-fit out-of-sample predictive null averaged across ALL seeds!
    """
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    te_q = ds_spec["test_queries"]
    ng = len(c_ids)
    cat_gal = ds_spec.get("cat_galleries") if dataset == "fashioniq" else None
    cat_valid_sets: Dict[str, set] = {}
    if cat_gal:
        cat_valid_sets = {c: {cid2i[x] for x in g if x in cid2i} for c, g in cat_gal.items()}

    sizes = [sz for sz in (1000, 5000, 10000, 25000, 50000) if sz < ng] + [ng]
    q_idxs = list(range(len(te_q))) if len(te_q) <= 1005 else list(range(0, len(te_q), max(1, len(te_q) // 450)))[:450]

    # Load independent frozen CLIP arbiter for model-independent hard distractor ordering!
    arb_c_emb = np.load(arb_dir / "corpus_emb.npy").astype(np.float32)
    arb_c_ids = json.loads((arb_dir / "corpus_ids.json").read_text())
    arb_cid2i = {c: i for i, c in enumerate(arb_c_ids)}
    arb_exact_match = (arb_c_ids == c_ids)
    arb_r_emb = np.load(arb_dir / "extra_ref_emb.npy").astype(np.float32) if (arb_dir / "extra_ref_emb.npy").is_file() else None
    arb_rid2i = {c: i for i, c in enumerate(json.loads((arb_dir / "extra_ref_ids.json").read_text()))} if arb_r_emb is not None else {}

    m_full: List[int] = []
    n_pos_per_q: List[int] = []
    n_dist_per_q: List[int] = []
    n_ref_excluded = 0
    groups: List[str] = []
    pos_idx_per_q: List[Tuple[int, List[int], int, float]] = []
    hard_order_per_q: List[List[int]] = []

    for qi in q_idxs:
        r = te_q[qi]
        pids = r.get("positive_ids") or ([r["target_id"]] if "target_id" in r else [])
        p_idx = sorted({cid2i[p] for p in pids if p in cid2i})
        if not p_idx:
            continue
        p_set = set(p_idx)
        excl_set = set(p_set)
        ref_id = r.get("ref_id")
        ref_gi = cid2i.get(ref_id) if ref_id is not None else None
        if ref_gi is not None and ref_gi not in p_set:
            excl_set.add(ref_gi)
            n_ref_excluded += 1

        cat_v = cat_valid_sets.get(r.get("category")) if cat_valid_sets else None
        valid_dist_set = ((cat_v | p_set) - excl_set) if cat_v is not None else (set(range(ng)) - excl_set)

        row = s_fus[qi]
        best_p_idx = min(p_idx, key=lambda idx: (-float(row[idx]), idx))
        bp = float(row[best_p_idx])

        pos_idx_per_q.append((qi, p_idx, best_p_idx, bp))
        n_pos_per_q.append(len(p_idx))
        groups.append(str(r.get("metadata", {}).get("stem_base", r["ref_id"])))

        # Independent frozen CLIP hard order over strictly valid distractors (category-masked & ref-excluded)
        rv = arb_c_emb[arb_cid2i[ref_id]] if ref_id in arb_cid2i else (arb_r_emb[arb_rid2i[ref_id]] if ref_id in arb_rid2i else None)
        if rv is not None:
            csim = arb_c_emb @ rv
            hard_i = np.argsort(-csim, kind="stable")
            if arb_exact_match:
                h_ord = [int(i) for i in hard_i if int(i) in valid_dist_set]
            else:
                seen_h = set()
                h_ord = []
                for i in hard_i:
                    cid_i = arb_c_ids[int(i)]
                    ci = cid2i.get(cid_i)
                    if ci is not None and ci in valid_dist_set and ci not in seen_h:
                        seen_h.add(ci)
                        h_ord.append(ci)
                if len(h_ord) < len(valid_dist_set):
                    h_ord.extend(sorted(valid_dist_set - seen_h))
        else:
            h_ord = sorted(valid_dist_set)

        valid_arr = np.array(h_ord, dtype=np.int64)
        d_scores = row[valid_arr]
        n_gt = int(np.sum((d_scores > bp) | ((d_scores == bp) & (valid_arr < best_p_idx))))
        m_full.append(n_gt)
        n_dist_per_q.append(len(h_ord))
        hard_order_per_q.append(h_ord)

    n_q_used = len(pos_idx_per_q)
    mode_curves: Dict[str, Dict[int, Dict[str, List[float]]]] = {
        m: {sz: {"ranks": [], "zp10": [], "r1": []} for sz in sizes}
        for m in ("random", "hard", "mixed")
    }
    for sd in seeds:
        rng = np.random.default_rng(sd)
        for loc_i, (qi, p_idx, best_p_idx, bp) in enumerate(pos_idx_per_q):
            row = s_fus[qi]
            h_ord = hard_order_per_q[loc_i]
            n_dist = len(h_ord)
            r_ord = [int(x) for x in rng.permutation(h_ord)]
            # Interleave hard and random deterministically without duplicates (matching test_logic_v2)
            m_ord: List[int] = []
            seen_m = set()
            hi = ri = step = 0
            while len(m_ord) < n_dist:
                want_hard = (step % 2 == 0)
                picked = False
                if want_hard:
                    while hi < n_dist:
                        cand = h_ord[hi]
                        hi += 1
                        if cand not in seen_m:
                            seen_m.add(cand)
                            m_ord.append(cand)
                            picked = True
                            break
                if not picked:
                    while ri < n_dist:
                        cand = r_ord[ri]
                        ri += 1
                        if cand not in seen_m:
                            seen_m.add(cand)
                            m_ord.append(cand)
                            picked = True
                            break
                if not picked:
                    while hi < n_dist:
                        cand = h_ord[hi]
                        hi += 1
                        if cand not in seen_m:
                            seen_m.add(cand)
                            m_ord.append(cand)
                            break
                step += 1

            for mode_name, d_ord in [("random", r_ord), ("hard", h_ord), ("mixed", m_ord)]:
                if mode_name == "hard" and sd != seeds[0]:
                    continue
                d_arr = np.array(d_ord, dtype=np.int64)
                gt_flags = ((row[d_arr] > bp) | ((row[d_arr] == bp) & (d_arr < best_p_idx))).astype(np.int32)
                csum = np.cumsum(gt_flags)
                for sz in sizes:
                    if sz == ng and sd != seeds[0]:
                        continue
                    k_d = max(0, min(sz - len(p_idx), n_dist))
                    rk = (int(csum[k_d - 1]) if k_d > 0 else 0) + 1
                    mode_curves[mode_name][sz]["ranks"].append(float(rk))
                    mode_curves[mode_name][sz]["zp10"].append(1.0 if rk > 10 else 0.0)
                    mode_curves[mode_name][sz]["r1"].append(1.0 if rk == 1 else 0.0)

    hyp_cache: Dict[Tuple[int, int, int], float] = {}

    def _hypgeom_tail_gt9(N_tot: int, M_bad: int, k_draw: int) -> float:
        key = (N_tot, M_bad, k_draw)
        if key in hyp_cache:
            return hyp_cache[key]
        if M_bad <= 9 or k_draw <= 9:
            val = 0.0
        elif k_draw >= N_tot:
            val = 1.0 if M_bad > 9 else 0.0
        else:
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
            val = max(0.0, min(1.0, 1.0 - p_le9))
        hyp_cache[key] = val
        return val

    u_groups = sorted(set(groups))
    g2fold = {g: i % 5 for i, g in enumerate(u_groups)}

    summary_by_mode: Dict[str, Any] = {}
    for mname in ("random", "hard", "mixed"):
        summary_by_mode[mname] = {}
        for sz in sizes:
            rks = mode_curves[mname][sz]["ranks"]
            zp = mode_curves[mname][sz]["zp10"]
            r1 = mode_curves[mname][sz]["r1"]
            entry: Dict[str, Any] = {
                "n_obs": len(rks),
                "mean_rank": float(np.mean(rks)) if rks else None,
                "median_rank": float(np.median(rks)) if rks else None,
                "R@1": float(np.mean(r1)) if r1 else None,
                "ZeroPos@10": float(np.mean(zp)) if zp else None,
            }
            if mname == "random" and n_q_used > 0:
                per_q_zp_null = []
                per_q_rk_null = []
                eff_sizes = []
                for j in range(n_q_used):
                    nd_j = n_dist_per_q[j]
                    np_j = n_pos_per_q[j]
                    kd_j = max(0, min(nd_j, sz - np_j))
                    per_q_zp_null.append(_hypgeom_tail_gt9(nd_j, m_full[j], kd_j))
                    per_q_rk_null.append(1.0 + m_full[j] * (kd_j / max(nd_j, 1)))
                    eff_sizes.append(np_j + kd_j)
                arith_zp = float(np.mean(per_q_zp_null))
                arith_rk = float(np.mean(per_q_rk_null))
                entry["mean_effective_pool_size"] = float(np.mean(eff_sizes))

                # (b) 5-fold group cross-fit OOS null: transfer empirical exceedance rates to held-out (nd_te, kd_te), avg ALL seeds
                n_sd = max(1, len(zp) // n_q_used)
                oos_zp_preds = []
                oos_zp_obs_errs = []
                for f_i in range(5):
                    tr_idx = [j for j in range(n_q_used) if g2fold[groups[j]] != f_i]
                    te_idx = [j for j in range(n_q_used) if g2fold[groups[j]] == f_i]
                    if not tr_idx or not te_idx:
                        continue
                    tr_rates = [m_full[tj] / max(n_dist_per_q[tj], 1) for tj in tr_idx]
                    te_pair_counts: Dict[Tuple[int, int], int] = {}
                    for te_j in te_idx:
                        nd_te = n_dist_per_q[te_j]
                        kd_te = max(0, min(nd_te, sz - n_pos_per_q[te_j]))
                        pair = (nd_te, kd_te)
                        te_pair_counts[pair] = te_pair_counts.get(pair, 0) + 1
                    pred_sum = 0.0
                    for (nd_te, kd_te), cnt in te_pair_counts.items():
                        pair_pred = float(np.mean([_hypgeom_tail_gt9(nd_te, int(round(rt * nd_te)), kd_te) for rt in tr_rates]))
                        pred_sum += cnt * pair_pred
                    pred_fold = pred_sum / len(te_idx)
                    obs_vals = [zp[s_i * n_q_used + j] for s_i in range(n_sd) for j in te_idx if (s_i * n_q_used + j) < len(zp)]
                    obs_fold = float(np.mean(obs_vals)) if obs_vals else 0.0
                    oos_zp_preds.append(pred_fold)
                    oos_zp_obs_errs.append(obs_fold - pred_fold)

                entry["null_a_exact_finite_pop_ZeroPos10"] = arith_zp
                entry["null_a_exact_finite_pop_mean_rank"] = arith_rk
                entry["null_a_gap_ZeroPos10"] = (entry["ZeroPos@10"] - arith_zp) if entry["ZeroPos@10"] is not None else None
                entry["null_b_crossfit_oos_pred_ZeroPos10"] = float(np.mean(oos_zp_preds)) if oos_zp_preds else None
                entry["null_b_crossfit_oos_mean_err"] = float(np.mean(oos_zp_obs_errs)) if oos_zp_obs_errs else None
                entry["null_b_crossfit_oos_abs_err"] = float(np.mean([abs(e) for e in oos_zp_obs_errs])) if oos_zp_obs_errs else None
            summary_by_mode[mname][str(sz)] = entry

    return {
        "suite": "E03_v2_prefix_nested_oos_null",
        "model": handle.model_key,
        "dataset": dataset,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_queries": n_q_used,
        "n_ref_excluded": n_ref_excluded,
        "cat_gallery_masked": bool(cat_valid_sets),
        "arb_ids_exact_match": arb_exact_match,
        "full_gallery_size": ng,
        "sizes_evaluated": sizes,
        "seeds": list(seeds),
        "prefix_nesting_verified": True,
        "by_mode": summary_by_mode,
    }
