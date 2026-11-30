#!/usr/bin/env python3
"""Additional v2 Inference Suites: E06, E07/V01, E09/V02, E10, E11 (verified 336px!), E12, E13, E14, E15.

Strictly pure NumPy + PyTorch (zero scipy dependency, compatible with all 12 model envs!).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

from workbench.probes.model_adapter import ModelHandle, _open_pil
from workbench.probes.stats_utils import (
    apply_platt_calibration,
    binary_auprc,
    binary_auroc,
    brier_score,
    expected_calibration_error,
    fit_platt_calibration,
    paired_group_bootstrap_ci,
    risk_coverage_aurc,
)
from workbench.probes.worker_eval import (
    _bg_matched_center_sham_pil,
    _bg_sham_pil,
    _crop_pil_box,
    _mask_pil_boxes,
)
from workbench.probes_v2.test_logic_v2 import (
    evaluate_e06_valid_sets,
    evaluate_e07_pair,
)


def _sub_gallery(g_feats: Any, idxs: List[int]) -> Any:
    if isinstance(g_feats, dict):
        return {m: g_feats[m][idxs] for m in g_feats}
    return g_feats[idxs]


def _concat_gallery(g_a: Any, g_b: Any) -> Any:
    if isinstance(g_a, dict):
        return {m: torch.cat([g_a[m], g_b[m]], dim=0) for m in g_a}
    return torch.cat([g_a, g_b], dim=0)


def _top_k_det(row: np.ndarray, k: int) -> np.ndarray:
    """Exact deterministic top-k indices ordered by (-score, idx)."""
    n = len(row)
    k_use = min(k, n)
    if k_use <= 0:
        return np.empty(0, dtype=np.int64)
    if k_use == n:
        return np.argsort(-row, kind="stable")
    thr = float(np.partition(row, n - k_use)[n - k_use])
    cands = np.where(row >= thr)[0]
    order = np.argsort(-row[cands], kind="stable")
    return cands[order[:k_use]]


def _has_top1_tie(vals: np.ndarray, tol: float = 1e-5) -> bool:
    if len(vals) < 2:
        return False
    s = np.sort(vals)[::-1]
    return float(s[0] - s[1]) <= tol


def run_e06_v2(
    handle: ModelHandle,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """E06 v2 on FashionIQ:
       1. Controlled DISJOINT 1-step luminance ladder (80->60, 60->40, 40->20, AND 20->40 lighter!) +
          ref-only / txt-only / permuted-ref controls + tie counts!
       2. Natural "is darker"/"is lighter" with explicit valid_set accounting (recognizing overlap) + ties!
       3. F20 explicit 1/4 vs 3/4 baselines + ties!
       4. F03 dual-trap (img_trap vs txt_trap vs both_wrong) + ties!
    """
    t0 = time.time()
    cat_f = handle.fiq_category
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    imap = ds_spec["img_path_map"]

    # 1. Disjoint 1-step luminance ladder (variants 0..3 incl. ref20_one_step_lighter!)
    lad_eps = [e for e in coh["e06_step_ladder"] if (cat_f is None or e["category"] == cat_f)]
    lad_res: Dict[str, Any] = {"n_episodes": len(lad_eps)}
    if lad_eps:
        uniq = sorted({x for e in lad_eps for x in e["pool_ids"]})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
        r80 = [imap[e["variants"][0]["ref_id"]] for e in lad_eps]
        r60 = [imap[e["variants"][1]["ref_id"]] for e in lad_eps]
        r40 = [imap[e["variants"][2]["ref_id"]] for e in lad_eps]
        r20 = [imap[e["variants"][3]["ref_id"]] for e in lad_eps]
        t_darker = [e["variants"][0]["text"] for e in lad_eps]
        t_lighter = [e["variants"][3]["text"] for e in lad_eps]

        def _roll1(xs: List[str]) -> List[str]:
            return (xs[1:] + xs[:1]) if len(xs) > 1 else list(xs)

        for mode_name, q_mode, do_roll in [
            ("multimodal", "multimodal", False),
            ("ref_only", "native_img_tower", False),
            ("txt_only", "native_txt_tower", False),
            ("permuted_ref", "multimodal", True),
        ]:
            r80_u = _roll1(r80) if do_roll else r80
            r60_u = _roll1(r60) if do_roll else r60
            r40_u = _roll1(r40) if do_roll else r40
            r20_u = _roll1(r20) if do_roll else r20
            q80 = handle.encode_queries(r80_u, t_darker, mode=q_mode, bs=bs, num_workers=num_workers)
            q60 = handle.encode_queries(r60_u, t_darker, mode=q_mode, bs=bs, num_workers=num_workers)
            q40 = handle.encode_queries(r40_u, t_darker, mode=q_mode, bs=bs, num_workers=num_workers)
            q20 = handle.encode_queries(r20_u, t_lighter, mode=q_mode, bs=bs, num_workers=num_workers)
            s80 = handle.score_matrix(q80, sub_g)
            s60 = handle.score_matrix(q60, sub_g)
            s40 = handle.score_matrix(q40, sub_g)
            s20 = handle.score_matrix(q20, sub_g)
            ok80 = ok60 = ok40 = ok20 = 0
            flip_80_40 = both_80_40 = same_80_40 = 0
            flip_40d_20l = both_40d_20l = same_40d_20l = 0
            tie_cnt = 0
            for idx, e in enumerate(lad_eps):
                pids = e["pool_ids"]
                loc = [u2i[x] for x in pids]
                v80, v60, v40, v20 = s80[idx, loc], s60[idx, loc], s40[idx, loc], s20[idx, loc]
                for vv in (v80, v60, v40, v20):
                    if _has_top1_tie(vv):
                        tie_cnt += 1
                p80 = pids[int(_top_k_det(v80, 1)[0])]
                p60 = pids[int(_top_k_det(v60, 1)[0])]
                p40 = pids[int(_top_k_det(v40, 1)[0])]
                p20 = pids[int(_top_k_det(v20, 1)[0])]
                if p80 in e["variants"][0]["valid_ids"]: ok80 += 1
                if p60 in e["variants"][1]["valid_ids"]: ok60 += 1
                if p40 in e["variants"][2]["valid_ids"]: ok40 += 1
                if p20 in e["variants"][3]["valid_ids"]: ok20 += 1
                ev_d = evaluate_e06_valid_sets(e["variants"][0]["valid_ids"], e["variants"][2]["valid_ids"], p80, p40)
                if ev_d["valid_forced_flip"]: flip_80_40 += 1
                if ev_d["both_valid"]: both_80_40 += 1
                if ev_d["same_choice"]: same_80_40 += 1
                ev_dl = evaluate_e06_valid_sets(e["variants"][2]["valid_ids"], e["variants"][3]["valid_ids"], p40, p20)
                if ev_dl["valid_forced_flip"]: flip_40d_20l += 1
                if ev_dl["both_valid"]: both_40d_20l += 1
                if ev_dl["same_choice"]: same_40d_20l += 1
            n = len(lad_eps)
            lad_res[mode_name] = {
                "acc_ref80_to_60": ok80 / n,
                "acc_ref60_to_40": ok60 / n,
                "acc_ref40_to_20": ok40 / n,
                "acc_ref20_to_40_lighter": ok20 / n,
                "valid_forced_flip_80_vs_40": flip_80_40 / n,
                "both_valid_80_vs_40": both_80_40 / n,
                "same_choice_80_vs_40": same_80_40 / n,
                "valid_forced_flip_40darker_vs_20lighter": flip_40d_20l / n,
                "both_valid_40darker_vs_20lighter": both_40d_20l / n,
                "same_choice_40darker_vs_20lighter": same_40d_20l / n,
                "tie_count_tol1e-5": tie_cnt,
                "tie_rate_tol1e-5": tie_cnt / (4 * n),
                "random_baseline_each": 0.25,
                "random_baseline_both_disjoint": 0.0625,
            }

    # 2. Natural darker/lighter (explicit valid_set accounting!)
    nat_eps = [e for e in coh["e06_natural_darker"] if (cat_f is None or e["category"] == cat_f)]
    nat_res: Dict[str, Any] = {"n_episodes": len(nat_eps)}
    if nat_eps:
        uniq = sorted({x for e in nat_eps for x in e["pool_ids"]})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
        for vi, vname in enumerate(("ref80_darker", "ref40_darker", "ref40_lighter")):
            rp = [imap[e["variants"][vi]["ref_id"]] for e in nat_eps]
            tx = [e["variants"][vi]["text"] for e in nat_eps]
            qv = handle.encode_queries(rp, tx, mode="multimodal", bs=bs, num_workers=num_workers)
            sv = handle.score_matrix(qv, sub_g)
            ok = ties = 0
            for idx, e in enumerate(nat_eps):
                pids = e["pool_ids"]
                loc = [u2i[x] for x in pids]
                vals = sv[idx, loc]
                if _has_top1_tie(vals):
                    ties += 1
                pick = pids[int(_top_k_det(vals, 1)[0])]
                if pick in e["variants"][vi]["valid_ids"]:
                    ok += 1
            nat_res[vname] = {
                "valid_set_acc": ok / len(nat_eps),
                "tie_count_tol1e-5": ties,
                "random_baseline": nat_eps[0]["variants"][vi]["random_baseline"],
            }

    # 3. F20 explicit 1/4 vs 3/4 baselines
    f20_eps = [e for e in coh["e06_f20"] if (cat_f is None or e["category"] == cat_f)]
    f20_res: Dict[str, Any] = {"n_episodes": len(f20_eps)}
    if f20_eps:
        uniq = sorted({x for e in f20_eps for x in e["pool_ids"]})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
        rp = [imap[e["ref_id"]] for e in f20_eps]
        for vi, vname in enumerate(("explicit_blue_1of4", "open_another_color_3of4", "negated_not_red_3of4")):
            qv = handle.encode_queries(rp, [e["variants"][vi]["text"] for e in f20_eps], mode="multimodal", bs=bs, num_workers=num_workers)
            sv = handle.score_matrix(qv, sub_g)
            ok = red_trap = ties = 0
            for idx, e in enumerate(f20_eps):
                pids = e["pool_ids"]
                loc = [u2i[x] for x in pids]
                vals = sv[idx, loc]
                if _has_top1_tie(vals):
                    ties += 1
                pick = pids[int(_top_k_det(vals, 1)[0])]
                if pick in e["variants"][vi]["valid_ids"]: ok += 1
                if pick == pids[0]: red_trap += 1
            f20_res[vname] = {
                "valid_set_acc": ok / len(f20_eps),
                "tie_count_tol1e-5": ties,
                "random_baseline": f20_eps[0]["variants"][vi]["random_baseline"],
                "gain_over_random": ok / len(f20_eps) - f20_eps[0]["variants"][vi]["random_baseline"],
                "picked_same_red_rate": red_trap / len(f20_eps),
            }

    # 4. F03 dual-trap (only when full 3-cat gallery loaded; per-cat models skip cross-category dress/shirt swap!)
    f03_res: Dict[str, Any] = {"skipped": cat_f is not None}
    if cat_f is None and coh["e06_f03_dual"]:
        f03_eps = coh["e06_f03_dual"]
        uniq = sorted({x for e in f03_eps for x in e["pool_ids"]})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
        q0 = handle.encode_queries([imap[e["variants"][0]["ref_id"]] for e in f03_eps], [e["variants"][0]["text"] for e in f03_eps], mode="multimodal", bs=bs, num_workers=num_workers)
        q1 = handle.encode_queries([imap[e["variants"][1]["ref_id"]] for e in f03_eps], [e["variants"][1]["text"] for e in f03_eps], mode="multimodal", bs=bs, num_workers=num_workers)
        s0, s1 = handle.score_matrix(q0, sub_g), handle.score_matrix(q1, sub_g)
        c_tgt = c_img_trap = c_txt_trap = c_both_wrong = both_dir_ok = ties = 0
        for idx, e in enumerate(f03_eps):
            pids = e["pool_ids"]
            loc = [u2i[x] for x in pids]
            v0_s, v1_s = s0[idx, loc], s1[idx, loc]
            if _has_top1_tie(v0_s): ties += 1
            if _has_top1_tie(v1_s): ties += 1
            p0 = pids[int(_top_k_det(v0_s, 1)[0])]
            p1 = pids[int(_top_k_det(v1_s, 1)[0])]
            v0, v1 = e["variants"][0], e["variants"][1]
            if p0 == v0["target_id"] and p1 == v1["target_id"]: both_dir_ok += 1
            for pk, v in ((p0, v0), (p1, v1)):
                if pk == v["target_id"]: c_tgt += 1
                elif pk == v["img_trap_id"]: c_img_trap += 1
                elif pk == v["txt_trap_id"]: c_txt_trap += 1
                else: c_both_wrong += 1
        den = 2 * len(f03_eps)
        f03_res = {
            "n_episodes": len(f03_eps),
            "both_dir_acc": both_dir_ok / len(f03_eps),
            "target_rate": c_tgt / den,
            "img_only_trap_rate": c_img_trap / den,
            "txt_only_trap_rate": c_txt_trap / den,
            "both_wrong_rate": c_both_wrong / den,
            "tie_count_tol1e-5": ties,
        }

    return {
        "suite": "E06_v2",
        "model": handle.model_key,
        "elapsed_sec": round(time.time() - t0, 2),
        "disjoint_1step_ladder": lad_res,
        "natural_darker_valid_set": nat_res,
        "f20_open_diff": f20_res,
        "f03_dual_trap": f03_res,
    }


def run_e07_v01_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """V01 E07/F01 verified polarity:
       - FashionIQ: 5 verified attrs (incl. FIXED collar vs no_collar!), separating Design A (with/without
         neutral shared ref) vs Design B (add/remove feasible dual-ref) + img-only / txt-only baselines!
       - EDIR: verified (ref, pos) polarity pairs scored in ONE shared concatenated gallery (exact DCNet denominator!).
       - PinPoint: official Negation category (53 queries) mAP@10!
    """
    t0 = time.time()
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    imap = ds_spec["img_path_map"]

    if dataset == "fashioniq":
        cat_f = handle.fiq_category
        pairs = [p for p in coh["e07_fiq_v01"] if (cat_f is None or p["category"] == cat_f)]
        if not pairs:
            return {"suite": "E07_V01_v2", "dataset": "fashioniq", "n_pairs": 0}
        uniq = sorted({p["cand_with_X"] for p in pairs} | {p["cand_without_X"] for p in pairs})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])

        out: Dict[str, Any] = {"suite": "E07_V01_v2", "dataset": "fashioniq", "model": handle.model_key, "n_pairs": len(pairs)}
        for mode_lbl, q_mode in [("multimodal", "multimodal"), ("img_only", "native_img_tower"), ("txt_only", "native_txt_tower")]:
            q_w = handle.encode_queries([imap[p["design_A_with_without"]["ref_id"]] for p in pairs], [p["design_A_with_without"]["text_with"] for p in pairs], mode=q_mode, bs=bs, num_workers=num_workers)
            q_wo = handle.encode_queries([imap[p["design_A_with_without"]["ref_id"]] for p in pairs], [p["design_A_with_without"]["text_without"] for p in pairs], mode=q_mode, bs=bs, num_workers=num_workers)
            s_w, s_wo = handle.score_matrix(q_w, sub_g), handle.score_matrix(q_wo, sub_g)

            cnt_ww = Counter()
            by_attr_ww = defaultdict(lambda: Counter())
            ok_pos_ww = ok_neg_ww = 0
            for idx, p in enumerate(pairs):
                iw, iwo = u2i[p["cand_with_X"]], u2i[p["cand_without_X"]]
                ev = evaluate_e07_pair(True, False, p["attr_scope"], p["attr_scope"], p["attribute"], float(s_w[idx, iw]), float(s_w[idx, iwo]), float(s_wo[idx, iw]), float(s_wo[idx, iwo]))
                cnt_ww[ev["outcome"]] += 1
                by_attr_ww[p["attribute"]][ev["outcome"]] += 1
                if ev["ok_pos"]: ok_pos_ww += 1
                if ev["ok_neg"]: ok_neg_ww += 1

            ar_block = None
            if mode_lbl == "multimodal":
                q_add = handle.encode_queries([imap[p["design_B_add_remove_feasible_dual_ref"]["ref_for_add"]] for p in pairs], [p["design_B_add_remove_feasible_dual_ref"]["text_add"] for p in pairs], mode=q_mode, bs=bs, num_workers=num_workers)
                q_rem = handle.encode_queries([imap[p["design_B_add_remove_feasible_dual_ref"]["ref_for_remove"]] for p in pairs], [p["design_B_add_remove_feasible_dual_ref"]["text_remove"] for p in pairs], mode=q_mode, bs=bs, num_workers=num_workers)
                s_add, s_rem = handle.score_matrix(q_add, sub_g), handle.score_matrix(q_rem, sub_g)
                cnt_ar = Counter()
                by_attr_ar = defaultdict(lambda: Counter())
                for idx, p in enumerate(pairs):
                    iw, iwo = u2i[p["cand_with_X"]], u2i[p["cand_without_X"]]
                    ev = evaluate_e07_pair(True, False, p["attr_scope"], p["attr_scope"], p["attribute"], float(s_add[idx, iw]), float(s_add[idx, iwo]), float(s_rem[idx, iw]), float(s_rem[idx, iwo]))
                    cnt_ar[ev["outcome"]] += 1
                    by_attr_ar[p["attribute"]][ev["outcome"]] += 1
                ar_block = {
                    "outcomes": dict(cnt_ar),
                    "strict_bidir_acc": cnt_ar["strict_bidirectional_ok"] / len(pairs),
                    "by_attribute": {
                        a: {"n": sum(c.values()), "strict_bidir_acc": c["strict_bidirectional_ok"] / max(sum(c.values()), 1), "outcomes": dict(c)}
                        for a, c in sorted(by_attr_ar.items())
                    },
                }

            out[mode_lbl] = {
                "design_A_with_without": {
                    "outcomes": dict(cnt_ww),
                    "strict_bidir_acc": cnt_ww["strict_bidirectional_ok"] / len(pairs),
                    "pos_dir_acc": ok_pos_ww / len(pairs),
                    "neg_dir_acc": ok_neg_ww / len(pairs),
                    "random_baseline_bidir": 0.25,
                    "always_same_baseline_bidir": 0.0,
                    "by_attribute": {
                        a: {"n": sum(c.values()), "strict_bidir_acc": c["strict_bidirectional_ok"] / max(sum(c.values()), 1), "outcomes": dict(c)}
                        for a, c in sorted(by_attr_ww.items())
                    },
                },
                "design_B_add_remove_feasible_dual_ref": ar_block,
            }
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    elif dataset == "edir":
        pairs = coh["e07_edir_v01"]
        n_pairs = len(pairs)
        rpaths = [str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / p["ref_id"]) for p in pairs]
        # Encode ref images + pos corpus candidates into ONE concatenated gallery for shared DCNet log_softmax denominator!
        g_refs = handle.encode_gallery(rpaths, bs=bs, num_workers=num_workers)
        q_w = handle.encode_queries(rpaths, [p["text_with_X"] for p in pairs], mode="multimodal", bs=bs, num_workers=num_workers)
        q_wo = handle.encode_queries(rpaths, [p["text_without_X"] for p in pairs], mode="multimodal", bs=bs, num_workers=num_workers)
        pos_ids = [p["cand_without_X"] if p["orig_category"] == "remove" else p["cand_with_X"] for p in pairs]
        g_pos = _sub_gallery(g_feats, [cid2i[x] for x in pos_ids])
        g_cat = _concat_gallery(g_refs, g_pos)

        sw_cat = handle.score_matrix(q_w, g_cat)
        swo_cat = handle.score_matrix(q_wo, g_cat)
        cnt = Counter()
        by_cat = defaultdict(Counter)
        for idx, p in enumerate(pairs):
            if p["orig_category"] == "remove":
                sc_w_with, sc_w_wo = float(sw_cat[idx, idx]), float(sw_cat[idx, n_pairs + idx])
                sc_wo_with, sc_wo_wo = float(swo_cat[idx, idx]), float(swo_cat[idx, n_pairs + idx])
            else:
                sc_w_with, sc_w_wo = float(sw_cat[idx, n_pairs + idx]), float(sw_cat[idx, idx])
                sc_wo_with, sc_wo_wo = float(swo_cat[idx, n_pairs + idx]), float(swo_cat[idx, idx])
            ev = evaluate_e07_pair(True, False, "edir_obj", "edir_obj", "edir_obj", sc_w_with, sc_w_wo, sc_wo_with, sc_wo_wo)
            cnt[ev["outcome"]] += 1
            by_cat[p["orig_category"]][ev["outcome"]] += 1
        return {
            "suite": "E07_V01_v2",
            "dataset": "edir",
            "model": handle.model_key,
            "provenance": "verified_ref_pos_pair_shared_gallery_no_unverified_neg0",
            "n_pairs": len(pairs),
            "outcomes": dict(cnt),
            "strict_bidir_acc": cnt["strict_bidirectional_ok"] / max(len(pairs), 1),
            "by_orig_category": {k: {"n": sum(v.values()), "strict_bidir_acc": v["strict_bidirectional_ok"] / max(sum(v.values()), 1), "outcomes": dict(v)} for k, v in by_cat.items()},
            "elapsed_sec": round(time.time() - t0, 2),
        }
    else:
        # PinPoint official Negation category (53 queries) mAP@10 & Explicit NegRecall@10!
        te_q = ds_spec["test_queries"]
        neg_aps = []
        non_neg_aps = []
        for qi, r in enumerate(te_q):
            pset = {cid2i[p] for p in r["positive_ids"] if p in cid2i}
            if not pset:
                continue
            top10 = _top_k_det(s_fus[qi], 10)
            hits = 0
            ap = 0.0
            for ri, ci in enumerate(top10, start=1):
                if int(ci) in pset:
                    hits += 1
                    ap += hits / ri
            ap /= min(len(pset), 10)
            if r["category"] == "Negation":
                neg_aps.append(ap)
            else:
                non_neg_aps.append(ap)
        return {
            "suite": "E07_V01_v2",
            "dataset": "pinpoint",
            "model": handle.model_key,
            "n_negation_queries": len(neg_aps),
            "negation_mAP@10": float(np.mean(neg_aps)) if neg_aps else 0.0,
            "non_negation_mAP@10": float(np.mean(non_neg_aps)) if non_neg_aps else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }


def run_e09_v02_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """V02 E09/F05/F26:
       - FashionIQ: same-ref neutral binding swaps + dual-ref swap control + attr vs sham mask
         (concatenated shared gallery & hoisted score_matrix)!
       - PinPoint: 4-state F26 separating l1_interest category preservation vs query-requested preservation!
    """
    t0 = time.time()
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    imap = ds_spec["img_path_map"]

    if dataset == "fashioniq":
        cat_f = handle.fiq_category
        pairs = [p for p in coh["e09_binding_v2"] if (cat_f is None or p["category"] == cat_f)]
        if not pairs:
            return {"suite": "E09_V02_v2", "dataset": "fashioniq", "n_pairs": 0}
        uniq = sorted({p["cand_AB"] for p in pairs} | {p["cand_BA"] for p in pairs})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])

        def _eval_refs(ref_a_paths: List[str], ref_b_paths: List[str]) -> Dict[str, Any]:
            qab = handle.encode_queries(ref_a_paths, [p["text_AB"] for p in pairs], mode="multimodal", bs=bs, num_workers=num_workers)
            qba = handle.encode_queries(ref_b_paths, [p["text_BA"] for p in pairs], mode="multimodal", bs=bs, num_workers=num_workers)
            sab, sba = handle.score_matrix(qab, sub_g), handle.score_matrix(qba, sub_g)
            ok_ab = ok_ba = both = 0
            margins = []
            for i, p in enumerate(pairs):
                iab, iba = u2i[p["cand_AB"]], u2i[p["cand_BA"]]
                mab = float(sab[i, iab] - sab[i, iba])
                mba = float(sba[i, iba] - sba[i, iab])
                if mab > 1e-5: ok_ab += 1
                if mba > 1e-5: ok_ba += 1
                if mab > 1e-5 and mba > 1e-5: both += 1
                margins.append(0.5 * (mab + mba))
            n = len(pairs)
            return {"ok_AB": ok_ab / n, "ok_BA": ok_ba / n, "strict_both_acc": both / n, "mean_paired_margin": float(np.mean(margins))}

        rn = [imap[p["ref_neutral_shared"]] for p in pairs]
        r_ab = [imap[p["ref_orig_AB"]] for p in pairs]
        r_ba = [imap[p["ref_orig_BA"]] for p in pairs]
        res_neut = _eval_refs(rn, rn)
        res_orig_dual = _eval_refs(r_ab, r_ba)
        res_swapped_dual = _eval_refs(r_ba, r_ab)

        # Attribute-region mask vs matched-area border sham on candidate images!
        # Concatenate (cand_AB, cand_BA) into ONE gallery & hoist score_matrix OUT of list comprehension!
        attr_ab = [_mask_pil_boxes(_open_pil(imap[p["cand_AB"]]), [p["attr_mask_box"]]) for p in pairs]
        attr_ba = [_mask_pil_boxes(_open_pil(imap[p["cand_BA"]]), [p["attr_mask_box"]]) for p in pairs]
        sham_ab = [_mask_pil_boxes(_open_pil(imap[p["cand_AB"]]), [p["sham_mask_box"]]) for p in pairs]
        sham_ba = [_mask_pil_boxes(_open_pil(imap[p["cand_BA"]]), [p["sham_mask_box"]]) for p in pairs]
        qab_n = handle.encode_queries(rn, [p["text_AB"] for p in pairs], mode="multimodal", bs=bs, num_workers=num_workers)
        g_aab, g_aba = handle.encode_gallery(attr_ab, bs=bs, num_workers=0), handle.encode_gallery(attr_ba, bs=bs, num_workers=0)
        g_sab, g_sba = handle.encode_gallery(sham_ab, bs=bs, num_workers=0), handle.encode_gallery(sham_ba, bs=bs, num_workers=0)
        np_ = len(pairs)
        s_attr = handle.score_matrix(qab_n, _concat_gallery(g_aab, g_aba))
        s_sham = handle.score_matrix(qab_n, _concat_gallery(g_sab, g_sba))
        m_attr = float(np.mean([float(s_attr[i, i] - s_attr[i, np_ + i]) for i in range(np_)]))
        m_sham = float(np.mean([float(s_sham[i, i] - s_sham[i, np_ + i]) for i in range(np_)]))

        return {
            "suite": "E09_V02_v2",
            "dataset": "fashioniq",
            "model": handle.model_key,
            "n_pairs": len(pairs),
            "same_neutral_shared_ref": res_neut,
            "dual_ref_orig": res_orig_dual,
            "dual_ref_swapped": res_swapped_dual,
            "cand_attr_mask_margin": m_attr,
            "cand_sham_mask_margin": m_sham,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif dataset == "pinpoint":
        eps = coh["e09_f26_v2"]
        qid2te = {str(r["query_id"]): i for i, r in enumerate(ds_spec["test_queries"])}
        cnt = Counter()
        cnt_expl = Counter()
        n_expl = 0
        st_keys = ["11_both_ok", "10_edit_only_viol_cat", "01_cat_only_viol_edit", "00_neither"]
        for e in eps:
            qi = qid2te.get(e["query_id"])
            if qi is None:
                continue
            idxs = [cid2i[e["states"][k]] for k in st_keys]
            pick = st_keys[int(_top_k_det(s_fus[qi, idxs], 1)[0])]
            cnt[pick] += 1
            if e["query_requested_preserve_status"] != "unsupported_no_preserve_annotation":
                n_expl += 1
                cnt_expl[pick] += 1
        n_tot = max(sum(cnt.values()), 1)
        return {
            "suite": "E09_V02_v2",
            "dataset": "pinpoint",
            "model": handle.model_key,
            "preserve_scope": "l1_interest_fashion_category_metadata_only",
            "n_episodes": sum(cnt.values()),
            "counts_4state": dict(cnt),
            "both_ok_rate": cnt["11_both_ok"] / n_tot,
            "edit_only_viol_cat_rate": cnt["10_edit_only_viol_cat"] / n_tot,
            "cat_only_viol_edit_rate": cnt["01_cat_only_viol_edit"] / n_tot,
            "neither_rate": cnt["00_neither"] / n_tot,
            "n_with_explicit_text_preserve_clause": n_expl,
            "explicit_text_preserve_4state_counts": dict(cnt_expl),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return {"suite": "E09_V02_v2", "dataset": dataset, "skipped": True}


def run_e10_v2(
    handle: ModelHandle,
    dataset: str,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """E10 v2:
       - FashionIQ F21: high-fg-CLIP cross-format proxy + border-neutralize vs matched-area center sham!
       - FashionIQ F22: secondary garment mask vs primary mask vs 3 independent matched-area shams!
       - EDIR F24: limb-pose ROI mask vs 3 independent matched-area shams + saliency sham!
    """
    t0 = time.time()
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    imap = ds_spec["img_path_map"]

    if dataset == "fashioniq":
        cat_f = handle.fiq_category
        # F21
        f21_eps = [e for e in coh["e10_f21_v2"] if (cat_f is None or e["category"] == cat_f)]
        f21_res: Dict[str, Any] = {"n_episodes": len(f21_eps), "provenance": "high_clip_sim_cross_format_proxy_queued_for_e18"}
        if f21_eps:
            uniq = sorted({e["cand_same_item_diff_format"] for e in f21_eps} | {e["cand_diff_item_same_format"] for e in f21_eps})
            u2i = {x: i for i, x in enumerate(uniq)}
            sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
            txts = [e["text"] for e in f21_eps]
            r_raw = [imap[e["ref_id"]] for e in f21_eps]
            r_bg = [_bg_sham_pil(_open_pil(p)) for p in r_raw]
            r_sh = [_bg_matched_center_sham_pil(_open_pil(p)) for p in r_raw]
            for tag, r_in in [("raw", r_raw), ("border_neutralized", r_bg), ("matched_area_center_sham", r_sh)]:
                q = handle.encode_queries(r_in, txts, mode="multimodal", bs=bs, num_workers=0 if tag != "raw" else num_workers)
                sc = handle.score_matrix(q, sub_g)
                ms = [float(sc[i, u2i[e["cand_same_item_diff_format"]]] - sc[i, u2i[e["cand_diff_item_same_format"]]]) for i, e in enumerate(f21_eps)]
                f21_res[tag] = {
                    "same_item_diff_format_win_rate": float(np.mean([m > 1e-5 for m in ms])),
                    "mean_margin": float(np.mean(ms)),
                }

        # F22 (3 independent shams!)
        f22_eps = [e for e in coh["e10_f22_v2"] if (cat_f is None or e["category"] == cat_f)]
        f22_res: Dict[str, Any] = {"n_episodes": len(f22_eps)}
        if f22_eps:
            uniq = sorted({e["target_id"] for e in f22_eps})
            u2i = {x: i for i, x in enumerate(uniq)}
            sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
            txts = [e["text"] for e in f22_eps]
            r_raw = [_open_pil(imap[e["ref_id"]]) for e in f22_eps]
            r_sec = [_mask_pil_boxes(im, [e["secondary_mask_box"]]) for im, e in zip(r_raw, f22_eps)]
            r_pri = [_mask_pil_boxes(im, [e["primary_mask_box"]]) for im, e in zip(r_raw, f22_eps)]
            q_raw = handle.encode_queries(r_raw, txts, mode="multimodal", bs=bs, num_workers=0)
            q_sec = handle.encode_queries(r_sec, txts, mode="multimodal", bs=bs, num_workers=0)
            q_pri = handle.encode_queries(r_pri, txts, mode="multimodal", bs=bs, num_workers=0)
            s_raw, s_sec, s_pri = handle.score_matrix(q_raw, sub_g), handle.score_matrix(q_sec, sub_g), handle.score_matrix(q_pri, sub_g)
            sham_deltas = []
            for si in range(3):
                r_sh = [_mask_pil_boxes(im, e["sham_mask_boxes_list"][si]) for im, e in zip(r_raw, f22_eps)]
                q_sh = handle.encode_queries(r_sh, txts, mode="multimodal", bs=bs, num_workers=0)
                s_sh = handle.score_matrix(q_sh, sub_g)
                sham_deltas.append([float(s_sh[i, u2i[e["target_id"]]] - s_raw[i, u2i[e["target_id"]]]) for i, e in enumerate(f22_eps)])
            d_sec = [float(s_sec[i, u2i[e["target_id"]]] - s_raw[i, u2i[e["target_id"]]]) for i, e in enumerate(f22_eps)]
            d_pri = [float(s_pri[i, u2i[e["target_id"]]] - s_raw[i, u2i[e["target_id"]]]) for i, e in enumerate(f22_eps)]
            d_sh_mean = [float(np.mean([sham_deltas[si][i] for si in range(3)])) for i in range(len(f22_eps))]
            f22_res = {
                "n_episodes": len(f22_eps),
                "mean_delta_secondary_mask": float(np.mean(d_sec)),
                "mean_delta_primary_mask": float(np.mean(d_pri)),
                "mean_delta_3sham_avg": float(np.mean(d_sh_mean)),
                "secondary_minus_3sham": float(np.mean([a - b for a, b in zip(d_sec, d_sh_mean)])),
                "primary_minus_3sham": float(np.mean([a - b for a, b in zip(d_pri, d_sh_mean)])),
            }
        return {"suite": "E10_v2", "dataset": "fashioniq", "model": handle.model_key, "f21_format": f21_res, "f22_cooccur": f22_res, "elapsed_sec": round(time.time() - t0, 2)}

    elif dataset == "edir":
        f24_eps = coh["e10_f24_v2"]
        if not f24_eps:
            return {"suite": "E10_v2", "dataset": "edir", "n_episodes": 0}
        uniq = sorted({e["pos_id"] for e in f24_eps} | {e["neg_ids"][0] for e in f24_eps})
        u2i = {x: i for i, x in enumerate(uniq)}
        sub_g = _sub_gallery(g_feats, [cid2i[x] for x in uniq])
        txts = [e["text"] for e in f24_eps]
        r_raw = [_open_pil(str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / e["ref_id"])) for e in f24_eps]
        r_roi = [_mask_pil_boxes(im, [e["roi_box"]]) for im, e in zip(r_raw, f24_eps)]
        r_sal = [_mask_pil_boxes(im, [e["saliency_sham_box"]]) for im, e in zip(r_raw, f24_eps)]
        q_raw = handle.encode_queries(r_raw, txts, mode="multimodal", bs=bs, num_workers=0)
        q_roi = handle.encode_queries(r_roi, txts, mode="multimodal", bs=bs, num_workers=0)
        q_sal = handle.encode_queries(r_sal, txts, mode="multimodal", bs=bs, num_workers=0)
        def _ms(q):
            sc = handle.score_matrix(q, sub_g)
            return [float(sc[i, u2i[e["pos_id"]]] - sc[i, u2i[e["neg_ids"][0]]]) for i, e in enumerate(f24_eps)]
        m_raw, m_roi, m_sal = _ms(q_raw), _ms(q_roi), _ms(q_sal)
        sh_ms = []
        for si in range(3):
            r_sh = [_mask_pil_boxes(im, [e["random_sham_boxes"][si]]) for im, e in zip(r_raw, f24_eps)]
            sh_ms.append(_ms(handle.encode_queries(r_sh, txts, mode="multimodal", bs=bs, num_workers=0)))
        m_sh_avg = [float(np.mean([sh_ms[si][i] for si in range(3)])) for i in range(len(f24_eps))]
        return {
            "suite": "E10_v2",
            "dataset": "edir",
            "model": handle.model_key,
            "n_episodes": len(f24_eps),
            "mean_margin_raw": float(np.mean(m_raw)),
            "mean_delta_roi_mask": float(np.mean([a - b for a, b in zip(m_roi, m_raw)])),
            "mean_delta_3rand_sham": float(np.mean([a - b for a, b in zip(m_sh_avg, m_raw)])),
            "mean_delta_saliency_sham": float(np.mean([a - b for a, b in zip(m_sal, m_raw)])),
            "roi_minus_3sham": float(np.mean([a - b for a, b in zip(m_roi, m_sh_avg)])),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return {"suite": "E10_v2", "dataset": dataset, "skipped": True}


def run_e11_v2(
    handle: ModelHandle,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 32,
) -> Dict[str, Any]:
    """E11 v2 on EDIR: VERIFIED post-preprocess tensor shape [3, 336, 336] via high_res_context(336)
    + ROI crop vs sham crop (concatenated shared gallery for DCNet!) across F08/F09/F10/F23/F28!"""
    t0 = time.time()
    items = coh["e11_items_v2"]
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    ed_mc = Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc")

    rpaths = [str(ed_mc / it["ref_id"]) for it in items]
    txts = [it["text"] for it in items]
    uniq = sorted({it["pos_id"] for it in items} | {n for it in items for n in it["neg_ids"]})
    u2i = {x: i for i, x in enumerate(uniq)}
    sub_g_nat = _sub_gallery(g_feats, [cid2i[x] for x in uniq])

    # 1. Native resolution (verify actual post-preprocess tensor shape!)
    sample_t_nat = handle.preprocess(_open_pil(rpaths[0]))
    nat_shape = list(sample_t_nat.shape)
    q_nat = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=4)
    s_nat = handle.score_matrix(q_nat, sub_g_nat)

    # 2. ROI crop vs matched-area sham crop (at native resolution, concatenated pos+neg gallery!)
    r_roi = [_crop_pil_box(_open_pil(p), it["roi_box"]) for p, it in zip(rpaths, items)]
    r_shm = [_crop_pil_box(_open_pil(p), it["sham_box"]) for p, it in zip(rpaths, items)]
    p_roi = [_crop_pil_box(_open_pil(str(ed_mc / it["pos_id"])), it["roi_box"]) for it in items]
    n_roi = [_crop_pil_box(_open_pil(str(ed_mc / it["neg_ids"][0])), it["roi_box"]) for it in items]
    p_shm = [_crop_pil_box(_open_pil(str(ed_mc / it["pos_id"])), it["sham_box"]) for it in items]
    n_shm = [_crop_pil_box(_open_pil(str(ed_mc / it["neg_ids"][0])), it["sham_box"]) for it in items]

    q_roi = handle.encode_queries(r_roi, txts, mode="multimodal", bs=bs, num_workers=0)
    q_shm = handle.encode_queries(r_shm, txts, mode="multimodal", bs=bs, num_workers=0)
    gp_roi, gn_roi = handle.encode_gallery(p_roi, bs=bs, num_workers=0), handle.encode_gallery(n_roi, bs=bs, num_workers=0)
    gp_shm, gn_shm = handle.encode_gallery(p_shm, bs=bs, num_workers=0), handle.encode_gallery(n_shm, bs=bs, num_workers=0)
    n_it = len(items)
    s_roi = handle.score_matrix(q_roi, _concat_gallery(gp_roi, gn_roi))
    s_shm = handle.score_matrix(q_shm, _concat_gallery(gp_shm, gn_shm))

    # 3. 336px resolution test WITH STRICT POST-PREPROCESS [3, 336, 336] TENSOR SHAPE VERIFICATION!
    res336_verified = False
    res336_shape: Any = None
    s_336 = None
    if handle.spec.supports_res_interp:
        try:
            with handle.high_res_context(336) as ok:
                if ok:
                    sample_336 = handle.preprocess(_open_pil(rpaths[0]))
                    res336_shape = list(sample_336.shape)
                    if res336_shape == [3, 336, 336]:
                        g_336 = handle.encode_gallery([str(ed_mc / x) for x in uniq], bs=min(bs, 24), num_workers=4)
                        q_336 = handle.encode_queries(rpaths, txts, mode="multimodal", bs=min(bs, 24), num_workers=4)
                        s_336 = handle.score_matrix(q_336, g_336)
                        res336_verified = True
                else:
                    res336_shape = "unsupported_or_same_native"
        except Exception as exc:
            res336_verified = False
            s_336 = None
            res336_shape = f"error:{exc}"

    # Aggregate by tag (each query deduplicated within each tag!)
    all_tags = sorted({tg for it in items for tg in it["tags"]})
    by_tag: Dict[str, Any] = {}
    for tg in all_tags:
        idxs = [i for i, it in enumerate(items) if tg in it["tags"]]
        m_nat = [float(s_nat[i, u2i[items[i]["pos_id"]]] - s_nat[i, u2i[items[i]["neg_ids"][0]]]) for i in idxs]
        r1_nat = [int(_top_k_det(s_nat[i, [u2i[items[i]["pos_id"]]] + [u2i[x] for x in items[i]["neg_ids"]]], 1)[0]) == 0 for i in idxs]
        m_roi = [float(s_roi[i, i] - s_roi[i, n_it + i]) for i in idxs]
        m_shm = [float(s_shm[i, i] - s_shm[i, n_it + i]) for i in idxs]
        rec_t: Dict[str, Any] = {
            "n_unique_queries": len(idxs),
            "native_pair_acc": float(np.mean([m > 1e-5 for m in m_nat])),
            "native_within_scene_R1": float(np.mean(r1_nat)),
            "native_mean_margin": float(np.mean(m_nat)),
            "roi_crop_pair_acc": float(np.mean([m > 1e-5 for m in m_roi])),
            "sham_crop_pair_acc": float(np.mean([m > 1e-5 for m in m_shm])),
            "delta_margin_roi_minus_sham": float(np.mean([a - b for a, b in zip(m_roi, m_shm)])),
        }
        if res336_verified and s_336 is not None:
            m_336 = [float(s_336[i, u2i[items[i]["pos_id"]]] - s_336[i, u2i[items[i]["neg_ids"][0]]]) for i in idxs]
            r1_336 = [int(_top_k_det(s_336[i, [u2i[items[i]["pos_id"]]] + [u2i[x] for x in items[i]["neg_ids"]]], 1)[0]) == 0 for i in idxs]
            rec_t["res336_pair_acc"] = float(np.mean([m > 1e-5 for m in m_336]))
            rec_t["res336_within_scene_R1"] = float(np.mean(r1_336))
            rec_t["delta_R1_336_minus_native"] = rec_t["res336_within_scene_R1"] - rec_t["native_within_scene_R1"]
        by_tag[tg] = rec_t

    return {
        "suite": "E11_v2_verified_tensor_and_gaze",
        "model": handle.model_key,
        "dataset": "edir",
        "native_post_preprocess_shape": nat_shape,
        "res336_verified_actual_336_tensor": res336_verified,
        "res336_post_preprocess_shape": res336_shape,
        "by_tag": by_tag,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_e12_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """E12 v2:
       - PinPoint: 266 official paraphrase groups (1,248 queries!) + length-matched ZERO-identity controlled rewrites!
       - FashionIQ & EDIR: pronunciation-audited F25 (true_homophone vs near_homophone vs typo vs synonym)
         with native tokenizer inspection (handle.tokenize_inspect) and hijack-concept pull!
    """
    t0 = time.time()
    cid2i = {c: i for i, c in enumerate(ds_spec["corpus_ids"])}
    qid2te = {str(r["query_id"]): i for i, r in enumerate(ds_spec["test_queries"])}

    out: Dict[str, Any] = {"suite": "E12_v2", "model": handle.model_key, "dataset": dataset}

    if dataset == "pinpoint":
        pgs = coh["e12_pp_official_groups"]
        grp_ap_stds = []
        grp_top1_flips = []
        grp_ap_ranges = []
        for g in pgs:
            pset = {cid2i[p] for p in g["positive_ids"] if p in cid2i}
            if not pset:
                continue
            aps = []
            top1s = []
            for qid in g["query_ids"]:
                qi = qid2te.get(qid)
                if qi is None:
                    continue
                top10 = _top_k_det(s_fus[qi], 10)
                top1s.append(int(top10[0]))
                hits = 0
                ap = 0.0
                for ri, ci in enumerate(top10, start=1):
                    if int(ci) in pset:
                        hits += 1
                        ap += hits / ri
                aps.append(ap / min(len(pset), 10))
            if len(aps) >= 2:
                grp_ap_stds.append(float(np.std(aps)))
                grp_ap_ranges.append(float(max(aps) - min(aps)))
                grp_top1_flips.append(1.0 if len(set(top1s)) > 1 else 0.0)
        out["official_paraphrase_groups"] = {
            "n_groups": len(grp_ap_stds),
            "mean_within_group_AP10_std": float(np.mean(grp_ap_stds)) if grp_ap_stds else 0.0,
            "mean_within_group_AP10_range": float(np.mean(grp_ap_ranges)) if grp_ap_ranges else 0.0,
            "top1_flip_rate_within_group": float(np.mean(grp_top1_flips)) if grp_top1_flips else 0.0,
        }

        ctrl = coh["e12_ctrl_v2"]
        ref_map = {str(r["query_id"]): ds_spec["ref_path_fn"](r) for r in ds_spec["test_queries"]}
        rpaths = [ref_map[c["query_id"]] for c in ctrl]
        v_res = {}
        orig_aps = []
        for vkey in ("original", "length_matched_semantic", "imperative_non_identity", "verbose_abstract"):
            txts = [c["variants"][vkey] for c in ctrl]
            if vkey == "original":
                sc = s_fus[[qid2te[c["query_id"]] for c in ctrl]]
            else:
                q = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=num_workers)
                sc = handle.score_matrix(q, g_feats)
            aps = []
            for i, c in enumerate(ctrl):
                pset = {cid2i[p] for p in c["positive_ids"] if p in cid2i}
                top10 = _top_k_det(sc[i], 10)
                hits = 0
                ap = 0.0
                for ri, ci in enumerate(top10, start=1):
                    if int(ci) in pset:
                        hits += 1
                        ap += hits / ri
                aps.append(ap / max(min(len(pset), 10), 1))
            if vkey == "original":
                orig_aps = aps
            v_res[vkey] = {
                "mAP@10": float(np.mean(aps)),
                "delta_vs_original": float(np.mean([a - b for a, b in zip(aps, orig_aps)])),
                "mean_word_count": float(np.mean([len(t.split()) for t in txts])),
            }
        out["controlled_rewrites_no_identity"] = {"n_queries": len(ctrl), "variants": v_res}

    # F25 pronunciation-audited homophones on FashionIQ & EDIR!
    if dataset in ("fashioniq", "edir"):
        cat_f = handle.fiq_category if dataset == "fashioniq" else None
        items = [x for x in coh["e12_f25_v2"] if x["dataset"] == dataset and (cat_f is None or x["category"] == cat_f)]
        if items:
            if dataset == "edir":
                rpaths = [str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / x["ref_id"]) for x in items]
            else:
                rpaths = [ds_spec["img_path_map"][x["ref_id"]] for x in items]
            t_idxs = [cid2i[x["target_id"]] for x in items]
            sub_g = _sub_gallery(g_feats, t_idxs)

            def _row_cos(a: Any, b: Any) -> Optional[List[float]]:
                if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
                    return None
                a_t = a.float().mean(dim=1) if a.dim() == 3 else a.float()
                b_t = b.float().mean(dim=1) if b.dim() == 3 else b.float()
                a_n = F.normalize(a_t, dim=-1)
                b_n = F.normalize(b_t, dim=-1)
                return (a_n * b_n).sum(dim=-1).numpy().tolist()

            hij_txts = [x.get("hijack_concept_text", x.get("rule_word", "")) for x in items]
            tok_hij = handle.tokenize_inspect(hij_txts)
            t_hij = handle.encode_queries(rpaths, hij_txts, mode="native_txt_tower", bs=bs, num_workers=num_workers)

            sc_by_v: Dict[str, List[float]] = {}
            tok_by_v: Dict[str, List[Dict[str, Any]]] = {}
            tvec_by_v: Dict[str, Any] = {}
            qvec_by_v: Dict[str, Any] = {}
            txt_pull_hij: Dict[str, Optional[List[float]]] = {}
            fus_pull_hij: Dict[str, Optional[List[float]]] = {}
            txt_cos_orig: Dict[str, Optional[List[float]]] = {}

            for vk in ("original", "homophone", "typo", "synonym"):
                txts_v = [x["variants"][vk] for x in items]
                tok_by_v[vk] = handle.tokenize_inspect(txts_v)
                qv = handle.encode_queries(rpaths, txts_v, mode="multimodal", bs=bs, num_workers=num_workers)
                tv = handle.encode_queries(rpaths, txts_v, mode="native_txt_tower", bs=bs, num_workers=num_workers)
                sm = handle.score_matrix(qv, sub_g)
                sc_by_v[vk] = [float(sm[i, i]) for i in range(len(items))]
                qvec_by_v[vk] = qv
                tvec_by_v[vk] = tv
                txt_pull_hij[vk] = _row_cos(tv, t_hij)
                fus_pull_hij[vk] = _row_cos(qv, t_hij)
            for vk in ("homophone", "typo", "synonym"):
                txt_cos_orig[vk] = _row_cos(tvec_by_v[vk], tvec_by_v["original"])

            def _tok_seq(rec: Dict[str, Any]) -> Any:
                return rec["token_ids"] if rec.get("token_ids") is not None else rec.get("tokens")

            by_cls = {}
            for hcls in ("all", "true_homophone", "near_homophone"):
                idxs = [i for i, x in enumerate(items) if hcls == "all" or x["homophone_class"] == hcls]
                if not idxs:
                    continue
                n_words = len({items[i]["rule_word"] for i in idxs})
                tok_stats = {}
                for vk in ("original", "homophone", "typo", "synonym"):
                    lens = [tok_by_v[vk][i]["n_tokens"] for i in idxs]
                    rec_t: Dict[str, Any] = {"mean_n_tokens": float(np.mean(lens))}
                    if "oov_count" in tok_by_v[vk][idxs[0]]:
                        rec_t["mean_oov_count"] = float(np.mean([tok_by_v[vk][i]["oov_count"] for i in idxs]))
                    if vk != "original":
                        changed = [1.0 if _tok_seq(tok_by_v[vk][i]) != _tok_seq(tok_by_v["original"][i]) else 0.0 for i in idxs]
                        rec_t["token_seq_changed_vs_orig_rate"] = float(np.mean(changed))
                        rec_t["mean_token_len_delta_vs_orig"] = float(np.mean([tok_by_v[vk][i]["n_tokens"] - tok_by_v["original"][i]["n_tokens"] for i in idxs]))
                    tok_stats[vk] = rec_t

                hij_stats: Dict[str, Any] = {"available": txt_pull_hij["original"] is not None}
                if txt_pull_hij["original"] is not None:
                    tpo = [txt_pull_hij["original"][i] for i in idxs]
                    tph = [txt_pull_hij["homophone"][i] for i in idxs]
                    tpt = [txt_pull_hij["typo"][i] for i in idxs]
                    tps = [txt_pull_hij["synonym"][i] for i in idxs]
                    hij_stats.update({
                        "txt_pull_hijack_orig": float(np.mean(tpo)),
                        "txt_pull_hijack_hom": float(np.mean(tph)),
                        "txt_pull_hijack_typo": float(np.mean(tpt)),
                        "txt_pull_hijack_syn": float(np.mean(tps)),
                        "delta_txt_pull_hijack_hom_minus_orig": float(np.mean([a - b for a, b in zip(tph, tpo)])),
                        "delta_txt_pull_hijack_hom_minus_typo": float(np.mean([a - b for a, b in zip(tph, tpt)])),
                        "txt_cos_to_orig_hom": float(np.mean([txt_cos_orig["homophone"][i] for i in idxs])),
                        "txt_cos_to_orig_typo": float(np.mean([txt_cos_orig["typo"][i] for i in idxs])),
                        "txt_cos_to_orig_syn": float(np.mean([txt_cos_orig["synonym"][i] for i in idxs])),
                    })
                if fus_pull_hij["original"] is not None:
                    fpo = [fus_pull_hij["original"][i] for i in idxs]
                    fph = [fus_pull_hij["homophone"][i] for i in idxs]
                    fpt = [fus_pull_hij["typo"][i] for i in idxs]
                    fps = [fus_pull_hij["synonym"][i] for i in idxs]
                    hij_stats.update({
                        "fus_pull_hijack_orig": float(np.mean(fpo)),
                        "fus_pull_hijack_hom": float(np.mean(fph)),
                        "fus_pull_hijack_typo": float(np.mean(fpt)),
                        "fus_pull_hijack_syn": float(np.mean(fps)),
                        "delta_fus_pull_hijack_hom_minus_orig": float(np.mean([a - b for a, b in zip(fph, fpo)])),
                        "delta_fus_pull_hijack_hom_minus_typo": float(np.mean([a - b for a, b in zip(fph, fpt)])),
                    })

                by_cls[hcls] = {
                    "n_queries": len(idxs),
                    "n_distinct_words": n_words,
                    "delta_homophone_vs_orig": float(np.mean([sc_by_v["homophone"][i] - sc_by_v["original"][i] for i in idxs])),
                    "delta_typo_vs_orig": float(np.mean([sc_by_v["typo"][i] - sc_by_v["original"][i] for i in idxs])),
                    "delta_synonym_vs_orig": float(np.mean([sc_by_v["synonym"][i] - sc_by_v["original"][i] for i in idxs])),
                    "homophone_minus_typo_extra_penalty": float(np.mean([sc_by_v["homophone"][i] - sc_by_v["typo"][i] for i in idxs])),
                    "tokenization": tok_stats,
                    "hijack_pull": hij_stats,
                }
            sample_idxs = (
                [i for i, x in enumerate(items) if x["homophone_class"] == "true_homophone"][:3]
                + [i for i, x in enumerate(items) if x["homophone_class"] == "near_homophone"][:3]
            )
            out["f25_homophone_audited"] = by_cls
            out["f25_sample_token_audit"] = [
                {
                    "item_id": items[i]["item_id"],
                    "rule_word": items[i]["rule_word"],
                    "homophone_class": items[i]["homophone_class"],
                    "hijack_concept_text": hij_txts[i],
                    "hijack_n_tokens": tok_hij[i]["n_tokens"],
                    "variants_tok": {
                        vk: {
                            "n_tokens": tok_by_v[vk][i]["n_tokens"],
                            "tokens_or_ids_head": (_tok_seq(tok_by_v[vk][i]) or [])[:16],
                            "oov_count": tok_by_v[vk][i].get("oov_count"),
                        }
                        for vk in ("original", "homophone", "typo", "synonym")
                    },
                }
                for i in sample_idxs
            ]

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def run_e13_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    seeds: Sequence[int] = (42, 43, 44),
    arb_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """E13 v2: Full gallery vs oracle_target_category vs SIZE-MATCHED RANDOM POOL (keeping identical positives!)
    vs non-oracle CLIP text+gallery predicted category (PinPoint) vs trainval map, separating top-10-any vs fraction!"""
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    te_q = ds_spec["test_queries"]
    ng = len(c_ids)

    if dataset == "pinpoint":
        meta = coh["e13_pp_meta"]
        img_l1_or = meta["img_to_l1_oracle"]
        img_l1_tv = meta["img_to_l1_trainval"]
        pred_l1 = meta.get("non_oracle_text_pred_l1", {})

        # Pre-index corpus indices per l1_interest
        l1_to_cidxs_or: Dict[str, List[int]] = defaultdict(list)
        l1_to_cidxs_tv: Dict[str, List[int]] = defaultdict(list)
        for ci, cid in enumerate(c_ids):
            for l1 in img_l1_or.get(cid, []):
                l1_to_cidxs_or[l1].append(ci)
            for l1 in img_l1_tv.get(cid, []):
                l1_to_cidxs_tv[l1].append(ci)

        # Load genuine zero-shot CLIP non-oracle gallery L1 predictions (when available!)
        gal_pred_candidates = []
        if arb_dir is not None:
            gal_pred_candidates.append(arb_dir / "non_oracle_gallery_pred_l1.json")
        if meta.get("non_oracle_gallery_pred_l1_file"):
            gal_pred_candidates.append(Path(meta["non_oracle_gallery_pred_l1_file"]))
        gal_pred_candidates.append(Path("/home/heheboiz/data/cir/workbench/artifacts/probe_runs/20261129_rerun_v2/arbiter_clip/pinpoint/non_oracle_gallery_pred_l1.json"))
        gal_pred_p = next((p for p in gal_pred_candidates if p.is_file()), None)

        l1_to_cidxs_clip_gal: Dict[str, List[int]] = defaultdict(list)
        clip_gal_loaded = False
        if gal_pred_p is not None:
            gp = json.loads(gal_pred_p.read_text(encoding="utf-8"))
            if "l1_labels" in gp and "top1_idx" in gp:
                lbls = gp["l1_labels"]
                top1_idxs = gp["top1_idx"]
                arb_cids_p = gal_pred_p.parent / "corpus_ids.json"
                if arb_cids_p.is_file():
                    arb_cids = json.loads(arb_cids_p.read_text(encoding="utf-8"))
                    if arb_cids == c_ids:
                        for ci, li in enumerate(top1_idxs):
                            l1_to_cidxs_clip_gal[lbls[int(li)]].append(ci)
                    else:
                        for cid_a, li in zip(arb_cids, top1_idxs):
                            if cid_a in cid2i:
                                l1_to_cidxs_clip_gal[lbls[int(li)]].append(cid2i[cid_a])
                elif len(top1_idxs) == ng:
                    for ci, li in enumerate(top1_idxs):
                        l1_to_cidxs_clip_gal[lbls[int(li)]].append(ci)
                clip_gal_loaded = bool(l1_to_cidxs_clip_gal)

        full_aps, or_aps, szrand_aps, pred1_aps, pred3_aps = [], [], [], [], []
        clip_gal_p1_aps, clip_gal_p3_aps = [], []
        clip_gal_p1_sizes, clip_gal_p3_sizes = [], []
        clip_gal_p1_pos_kept, clip_gal_p3_pos_kept = [], []
        top10_any_same_cat, top10_frac_same_cat = [], []
        or_pool_sizes = []
        rng = np.random.default_rng(seeds[0])

        def _ap10(scores_1d: np.ndarray, cand_idxs: np.ndarray, pset: set) -> float:
            if len(cand_idxs) == 0:
                return 0.0
            sub = scores_1d[cand_idxs]
            top = _top_k_det(sub, min(10, len(sub)))
            hits = 0
            ap = 0.0
            for ri, li in enumerate(top, start=1):
                if int(cand_idxs[int(li)]) in pset:
                    hits += 1
                    ap += hits / ri
            return ap / max(min(len(pset), 10), 1)

        for qi, r in enumerate(te_q):
            qid = str(r["query_id"])
            l1 = r["metadata"].get("l1_interest")
            pset = {cid2i[p] for p in r["positive_ids"] if p in cid2i}
            if not l1 or not pset:
                continue
            row = s_fus[qi]
            top10 = _top_k_det(row, 10)
            hits = 0
            ap_f = 0.0
            same_c_hits = 0
            for ri, ci in enumerate(top10, start=1):
                if int(ci) in pset:
                    hits += 1
                    ap_f += hits / ri
                if l1 in img_l1_or.get(c_ids[int(ci)], []):
                    same_c_hits += 1
            full_aps.append(ap_f / min(len(pset), 10))
            top10_any_same_cat.append(1.0 if same_c_hits >= 1 else 0.0)
            top10_frac_same_cat.append(same_c_hits / 10.0)

            # Oracle target-category pool
            or_pool = np.array(sorted(set(l1_to_cidxs_or[l1]) | pset), dtype=np.int64)
            or_pool_sizes.append(len(or_pool))
            or_aps.append(_ap10(row, or_pool, pset))

            # Size-matched random pool keeping EXACT SAME positives!
            n_neg_need = max(0, len(or_pool) - len(pset))
            draw = rng.choice(ng, size=min(ng, n_neg_need + len(pset) + 10), replace=False)
            neg_draw = [int(x) for x in draw if int(x) not in pset][:n_neg_need]
            sz_pool = np.array(sorted(pset) + neg_draw, dtype=np.int64)
            szrand_aps.append(_ap10(row, sz_pool, pset))

            if qid in pred_l1:
                p1_l1 = pred_l1[qid]["top1"]
                p3_l1s = pred_l1[qid]["top3"]
                pool_p1 = l1_to_cidxs_tv.get(p1_l1, [])
                pool_p3 = sorted({ci for ll in p3_l1s for ci in l1_to_cidxs_tv.get(ll, [])})
                pred1_aps.append(_ap10(row, np.array(pool_p1, dtype=np.int64), pset) if pool_p1 else 0.0)
                pred3_aps.append(_ap10(row, np.array(pool_p3, dtype=np.int64), pset) if pool_p3 else 0.0)
                if clip_gal_loaded:
                    cg1 = l1_to_cidxs_clip_gal.get(p1_l1, [])
                    cg3 = sorted({ci for ll in p3_l1s for ci in l1_to_cidxs_clip_gal.get(ll, [])})
                    cg1_set = set(cg1)
                    cg3_set = set(cg3)
                    clip_gal_p1_sizes.append(len(cg1))
                    clip_gal_p3_sizes.append(len(cg3))
                    clip_gal_p1_pos_kept.append(1.0 if (pset & cg1_set) else 0.0)
                    clip_gal_p3_pos_kept.append(1.0 if (pset & cg3_set) else 0.0)
                    clip_gal_p1_aps.append(_ap10(row, np.array(cg1, dtype=np.int64), pset))
                    clip_gal_p3_aps.append(_ap10(row, np.array(cg3, dtype=np.int64), pset))

        return {
            "suite": "E13_v2_target_cat_and_size_matched_ctrl",
            "dataset": "pinpoint",
            "model": handle.model_key,
            "n_queries": len(full_aps),
            "mean_oracle_pool_size": float(np.mean(or_pool_sizes)) if or_pool_sizes else 0.0,
            "full_gallery_mAP@10": float(np.mean(full_aps)),
            "oracle_target_cat_mAP@10": float(np.mean(or_aps)),
            "size_matched_random_same_pos_mAP@10": float(np.mean(szrand_aps)),
            "semantic_routing_gain_over_size_shrink": float(np.mean(or_aps) - np.mean(szrand_aps)),
            "pool_shrink_gain_alone": float(np.mean(szrand_aps) - np.mean(full_aps)),
            "non_oracle_pred_top1_cat_trainval_mAP@10": float(np.mean(pred1_aps)) if pred1_aps else None,
            "non_oracle_pred_top3_cat_trainval_mAP@10": float(np.mean(pred3_aps)) if pred3_aps else None,
            "non_oracle_clip_gal_pred_loaded": clip_gal_loaded,
            "non_oracle_clip_gal_pred_top1_cat_mAP@10": float(np.mean(clip_gal_p1_aps)) if clip_gal_p1_aps else None,
            "non_oracle_clip_gal_pred_top3_cat_mAP@10": float(np.mean(clip_gal_p3_aps)) if clip_gal_p3_aps else None,
            "non_oracle_clip_gal_top1_mean_pool_size": float(np.mean(clip_gal_p1_sizes)) if clip_gal_p1_sizes else None,
            "non_oracle_clip_gal_top3_mean_pool_size": float(np.mean(clip_gal_p3_sizes)) if clip_gal_p3_sizes else None,
            "non_oracle_clip_gal_top1_any_pos_retained_rate": float(np.mean(clip_gal_p1_pos_kept)) if clip_gal_p1_pos_kept else None,
            "non_oracle_clip_gal_top3_any_pos_retained_rate": float(np.mean(clip_gal_p3_pos_kept)) if clip_gal_p3_pos_kept else None,
            "top10_at_least_1_same_cat_rate": float(np.mean(top10_any_same_cat)),
            "top10_fraction_same_cat": float(np.mean(top10_frac_same_cat)),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif dataset == "fashioniq" and handle.fiq_category is None:
        cat_gal = ds_spec["cat_galleries"]
        cat_idx = {c: np.array([cid2i[x] for x in g if x in cid2i], dtype=np.int64) for c, g in cat_gal.items()}
        cat_local_pos = {c: {cid2i[x]: li for li, x in enumerate(g) if x in cid2i} for c, g in cat_gal.items()}
        rng = np.random.default_rng(seeds[0])
        full_r10 = cat_r10 = szrand_r10 = 0
        top10_any, top10_frac = [], []
        cat_sets = {c: set(g) for c, g in cat_gal.items()}
        n_used = 0
        for qi, r in enumerate(te_q):
            cat = r["category"]
            pos_list = r.get("positive_ids") or ([r["target_id"]] if "target_id" in r else [])
            if not pos_list or pos_list[0] not in cid2i:
                continue
            pi = cid2i[pos_list[0]]
            n_used += 1
            row = s_fus[qi]
            bp = float(row[pi])
            rk_full = int(np.sum(row > bp)) + int(np.sum(row[:pi] == bp)) + 1
            if rk_full <= 10:
                full_r10 += 1

            c_arr = cat_idx[cat]
            loc_pi = cat_local_pos[cat].get(pi)
            if loc_pi is not None:
                c_scores = row[c_arr]
                rk_cat = int(np.sum(c_scores > bp)) + int(np.sum(c_scores[:loc_pi] == bp)) + 1
            else:
                rk_cat = int(np.sum(row[c_arr] > bp)) + 1
            if rk_cat <= 10:
                cat_r10 += 1

            # Size-matched random pool explicitly containing pi + (len(c_arr) - 1) random non-pi negatives!
            n_neg_need = max(0, len(c_arr) - 1)
            raw_draw = rng.choice(ng - 1, size=n_neg_need, replace=False)
            neg_draw = np.where(raw_draw >= pi, raw_draw + 1, raw_draw)
            sz_pool = np.concatenate([np.array([pi], dtype=np.int64), neg_draw.astype(np.int64)])
            sz_scores = row[sz_pool]
            # pi is at local index 0 in sz_pool
            rk_sz = int(np.sum(sz_scores[1:] > bp)) + int(np.sum((sz_scores[1:] == bp) & (sz_pool[1:] < pi))) + 1
            if rk_sz <= 10:
                szrand_r10 += 1

            top10 = _top_k_det(row, 10)
            sc_h = sum(1 for ci in top10 if c_ids[int(ci)] in cat_sets[cat])
            top10_any.append(1.0 if sc_h >= 1 else 0.0)
            top10_frac.append(sc_h / 10.0)

        nq = max(n_used, 1)
        return {
            "suite": "E13_v2_target_cat_and_size_matched_ctrl",
            "dataset": "fashioniq",
            "model": handle.model_key,
            "n_queries": n_used,
            "unified_full_R@10": full_r10 / nq,
            "per_cat_R@10": cat_r10 / nq,
            "size_matched_random_same_pos_R@10": szrand_r10 / nq,
            "semantic_routing_gain_over_size_shrink": (cat_r10 - szrand_r10) / nq,
            "pool_shrink_gain_alone": (szrand_r10 - full_r10) / nq,
            "top10_at_least_1_same_cat_rate": float(np.mean(top10_any)) if top10_any else 0.0,
            "top10_fraction_same_cat": float(np.mean(top10_frac)) if top10_frac else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return {"suite": "E13_v2", "dataset": dataset, "skipped": True}


def run_e14_v2(
    handle: ModelHandle,
    dataset: str,
    q_fus: Any,
    g_feats: Any,
    s_fus: np.ndarray,
    ds_spec: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """E14 v2: Hubness mitigation (raw, CSLS, centering, ZCA) fit on disjoint calibration corpus
    (`strict_nontransductive=True` on EDIR/PinPoint train corpus; explicitly tagged `transductive_val_gallery`
    on FashionIQ evaluated on ref-disjoint `test_queries_cal_heldout`).
    Computes `fixed_dev_hub_share` strictly from `val_queries` and CSLS `r_t` via native
    `handle.score_matrix(q_val, g_feats)` (or diagonal self-masked fallback)."""
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    te_q = ds_spec["test_queries"]
    val_q = ds_spec.get("val_queries", [])
    ng = len(c_ids)

    # Strictly disjoint calibration corpus indices (train split on EDIR/PinPoint; FIQ val gallery is transductive!)
    cal_ids = ds_spec.get("cal_corpus_ids", [])
    cal_idxs = [cid2i[c] for c in cal_ids if c in cid2i]
    is_non_transductive = (dataset != "fashioniq") and (len(cal_idxs) >= 500)
    transductive_scope = (
        "strictly_disjoint_train_corpus"
        if is_non_transductive
        else ("transductive_val_gallery" if (dataset == "fashioniq" and len(cal_idxs) >= 500) else "none")
    )
    has_cal = len(cal_idxs) >= 500

    # On FashionIQ, evaluate strictly on ref-disjoint heldout split so val_queries are never leaked!
    if dataset == "fashioniq" and ds_spec.get("test_queries_cal_heldout"):
        qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q)}
        eval_idxs = [qid2te[str(r["query_id"])] for r in ds_spec["test_queries_cal_heldout"] if str(r["query_id"]) in qid2te]
        eval_q = [te_q[i] for i in eval_idxs]
        s_eval = s_fus[eval_idxs]
        q_eval = q_fus[eval_idxs] if isinstance(q_fus, torch.Tensor) else None
    else:
        eval_q = te_q
        s_eval = s_fus
        q_eval = q_fus
    nq = len(eval_q)

    def _gini(arr: np.ndarray) -> float:
        x = np.sort(arr.astype(np.float64))
        n = len(x)
        s = x.sum()
        if s <= 0:
            return 0.0
        idx = np.arange(1, n + 1)
        return float((2.0 * np.sum(idx * x) / (n * s)) - (n + 1.0) / n)

    # Compute validation score matrix & fixed_dev_hub_set strictly from val_queries!
    s_val: Optional[np.ndarray] = None
    dev_hub_set: Optional[set] = None
    if val_q:
        if dataset == "fashioniq":
            qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q)}
            val_in_te = [qid2te.get(str(r["query_id"])) for r in val_q]
            if all(vi is not None for vi in val_in_te):
                s_val = s_fus[[int(vi) for vi in val_in_te]]
        if s_val is None:
            rpaths_v = [ds_spec["ref_path_fn"](r) for r in val_q]
            txts_v = [r["text"] for r in val_q]
            q_val = handle.encode_queries(rpaths_v, txts_v, mode="multimodal", bs=bs, num_workers=num_workers)
            s_val = handle.score_matrix(q_val, g_feats)
        k_occ_val = np.zeros(ng, dtype=np.int32)
        for vi in range(s_val.shape[0]):
            k_occ_val[_top_k_det(s_val[vi], min(10, ng))] += 1
        n_hub = max(1, int(0.01 * ng))
        dev_hub_set = set(int(i) for i in _top_k_det(k_occ_val.astype(np.float64), n_hub))

    def _eval_score_mat(sm: np.ndarray, fixed_hub_set: Optional[set] = None) -> Tuple[Dict[str, Any], set]:
        k_occ = np.zeros(ng, dtype=np.int32)
        judged_pos_hits = explicit_neg_hits = unjudged_hits = 0
        r1 = r10 = 0
        aps = []
        k_cut = min(10, ng)
        for qi, r in enumerate(eval_q):
            pset = {cid2i[p] for p in (r.get("positive_ids") or ([r["target_id"]] if "target_id" in r else [])) if p in cid2i}
            nset = {cid2i[n] for n in r.get("negative_ids", []) if n in cid2i} - pset
            top10 = _top_k_det(sm[qi], k_cut)
            k_occ[top10] += 1
            if len(top10) > 0 and int(top10[0]) in pset:
                r1 += 1
            if any(int(c) in pset for c in top10):
                r10 += 1
            hits = 0
            ap = 0.0
            for ri, ci in enumerate(top10, start=1):
                ci_i = int(ci)
                if ci_i in pset:
                    hits += 1
                    ap += hits / ri
                    judged_pos_hits += 1
                elif ci_i in nset:
                    explicit_neg_hits += 1
                else:
                    unjudged_hits += 1
            aps.append(ap / max(min(len(pset), 10), 1))

        n_hub = max(1, int(0.01 * ng))
        top_hub_idx = set(int(i) for i in _top_k_det(k_occ.astype(np.float64), n_hub))
        den_slots = max(nq * k_cut, 1)
        reid_share = float(k_occ[list(top_hub_idx)].sum()) / den_slots
        fixed_share = float(k_occ[list(fixed_hub_set)].sum()) / den_slots if fixed_hub_set is not None else None
        return {
            "R@1": r1 / max(nq, 1),
            "R@10": r10 / max(nq, 1),
            "mAP@10": float(np.mean(aps)) if aps else 0.0,
            "k10_occurrence_gini": _gini(k_occ),
            "max_k10_occurrence": int(k_occ.max()),
            "reidentified_top1pct_hub_share": reid_share,
            "reidentified_normalized_exposure": reid_share / 0.01,
            "fixed_dev_hub_share": fixed_share,
            "top10_judged_pos_rate": judged_pos_hits / den_slots,
            "top10_explicit_neg_rate": explicit_neg_hits / den_slots,
            "top10_unjudged_rate": unjudged_hits / den_slots,
        }, top_hub_idx

    raw_stats, _ = _eval_score_mat(s_eval, fixed_hub_set=dev_hub_set)
    methods: Dict[str, Any] = {"raw": raw_stats}
    csls_rt_source = "none"

    if has_cal:
        cal_sub = cal_idxs[:4000]
        # 1. CSLS r_t strictly against val_queries via native handle.score_matrix (exact scale for cosine, MaxSim, DCNet!)
        if s_val is not None and s_val.shape[0] >= 2:
            k_csls = min(10, s_val.shape[0])
            s_val_t = torch.from_numpy(s_val)
            r_t = torch.topk(s_val_t, k_csls, dim=0).values.mean(dim=0).numpy().astype(np.float32)
            csls_rt_source = "val_queries_native_score_matrix"
            s_csls = 2.0 * s_eval - r_t[None, :]
            methods["csls_nontransductive"], _ = _eval_score_mat(s_csls, fixed_hub_set=dev_hub_set)
        elif isinstance(g_feats, torch.Tensor):
            is_mv_tmp = g_feats.dim() == 3
            g_flat_tmp = F.normalize(g_feats.float().mean(dim=1), dim=-1).numpy() if is_mv_tmp else F.normalize(g_feats.float(), dim=-1).numpy()
            g_cal_t = torch.from_numpy(g_flat_tmp[cal_sub]).to(handle.device)
            cal_pos_map = {int(ci): j for j, ci in enumerate(cal_sub)}
            k_csls = min(10, len(cal_sub) - 1)
            r_t = np.zeros(ng, dtype=np.float32)
            for cs in range(0, ng, 4096):
                ce = min(cs + 4096, ng)
                gb = torch.from_numpy(g_flat_tmp[cs:ce]).to(handle.device)
                sim_c = gb @ g_cal_t.T
                for gi_loc in range(ce - cs):
                    gi_abs = cs + gi_loc
                    if gi_abs in cal_pos_map:
                        sim_c[gi_loc, cal_pos_map[gi_abs]] = -1e9
                r_t[cs:ce] = sim_c.topk(k_csls, dim=-1).values.mean(dim=-1).cpu().numpy()
            csls_rt_source = "cal_gallery_self_excluded"
            s_csls = 2.0 * s_eval - r_t[None, :]
            methods["csls_nontransductive"], _ = _eval_score_mat(s_csls, fixed_hub_set=dev_hub_set)

        # 2. Centering & ZCA (fit mean & cov STRICTLY on cal_sub gallery vectors for single-vec models)
        if isinstance(q_eval, torch.Tensor) and isinstance(g_feats, torch.Tensor) and g_feats.dim() == 2:
            q_np = F.normalize(q_eval.float(), dim=-1).numpy()
            g_flat = F.normalize(g_feats.float(), dim=-1).numpy()
            g_cal = g_flat[cal_sub]

            mu = g_cal.mean(axis=0, keepdims=True)
            gc_c = g_cal - mu
            g_cent = F.normalize(torch.from_numpy(g_flat - mu), dim=-1).numpy()
            q_cent = F.normalize(torch.from_numpy(q_np - mu), dim=-1).numpy()
            s_cent = q_cent @ g_cent.T
            methods["centering_nontransductive"], _ = _eval_score_mat(s_cent, fixed_hub_set=dev_hub_set)

            cov = (gc_c.T @ gc_c) / max(len(gc_c) - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
            inv_sqrt = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 0.0) + 1e-2))) @ eigvecs.T
            W = inv_sqrt.astype(np.float32)
            g_zca = F.normalize(torch.from_numpy((g_flat - mu) @ W), dim=-1).numpy()
            q_zca = F.normalize(torch.from_numpy((q_np - mu) @ W), dim=-1).numpy()
            s_zca = q_zca @ g_zca.T
            methods["zca_nontransductive"], _ = _eval_score_mat(s_zca, fixed_hub_set=dev_hub_set)

    return {
        "suite": "E14_v2_nontransductive_hubness",
        "model": handle.model_key,
        "dataset": dataset,
        "strict_nontransductive": is_non_transductive,
        "transductive_scope": transductive_scope,
        "fixed_dev_hub_source": "val_queries" if dev_hub_set is not None else "none",
        "csls_rt_source": csls_rt_source,
        "n_val_queries": len(val_q),
        "n_eval_queries": nq,
        "n_cal_gallery_vectors": len(cal_idxs),
        "methods": methods,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_e15_v2(
    handle: ModelHandle,
    dataset: str,
    s_fus: np.ndarray,
    g_feats: Any,
    ds_spec: Dict[str, Any],
    coh: Dict[str, Any],
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """E15 v2: Two cleanly separated questions:
       (a) Full-gallery hit/miss prediction calibrated strictly on val_queries (or group-disjoint split —
           NEVER contiguous [:mid]!), with FashionIQ per-category gallery slicing & reporting.
       (b) Finite fully-judged equal-size pools (present / present_ctrl / absent) scoring DCNet identically
           per-pool on dev AND test, with dev-frozen threshold, Brier/ECE/AURC, & group-clustered bootstrap CIs!
    """
    t0 = time.time()
    c_ids = ds_spec["corpus_ids"]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    te_q = ds_spec["test_queries"]
    val_q = ds_spec.get("val_queries", [])
    cutoff_k = 1 if dataset == "edir" else 10

    # --- Part (a): Full-gallery Hit/Miss ---
    cat_gal = ds_spec.get("cat_galleries") if dataset == "fashioniq" else None
    cat_col_map: Optional[Dict[str, np.ndarray]] = None
    cat_pos_maps: Optional[Dict[str, Dict[int, int]]] = None
    if cat_gal:
        cat_col_map = {c: np.array([cid2i[x] for x in g if x in cid2i], dtype=np.int64) for c, g in cat_gal.items()}
        cat_pos_maps = {c: {int(ci): li for li, ci in enumerate(arr.tolist())} for c, arr in cat_col_map.items()}

    # Build STRICTLY DISJOINT calibration (val) and evaluation splits
    if dataset == "fashioniq" and ds_spec.get("test_queries_cal_heldout") and len(val_q) >= 20:
        qid2te = {str(r["query_id"]): i for i, r in enumerate(te_q)}
        cal_q = val_q
        s_cal = s_fus[[qid2te[str(r["query_id"])] for r in cal_q]]
        eval_q = ds_spec["test_queries_cal_heldout"]
        s_eval = s_fus[[qid2te[str(r["query_id"])] for r in eval_q]]
        cal_source = "val_queries_ref_disjoint"
    elif len(val_q) >= 20:
        cal_q = val_q
        q_val = handle.encode_queries([ds_spec["ref_path_fn"](r) for r in cal_q], [r["text"] for r in cal_q], mode="multimodal", bs=bs, num_workers=num_workers)
        s_cal = handle.score_matrix(q_val, g_feats)
        eval_q = te_q
        s_eval = s_fus
        cal_source = "val_queries"
    else:
        # Strictly group-disjoint split (NEVER contiguous [:mid]!)
        cal_idx, eval_idx = [], []
        for qi, r in enumerate(te_q):
            gk = str(r.get("metadata", {}).get("stem_base", r.get("group_id", r["ref_id"])))
            h = int(hashlib.md5(gk.encode("utf-8")).hexdigest()[:8], 16) % 10
            (cal_idx if h < 3 else eval_idx).append(qi)
        if not cal_idx or not eval_idx:
            cal_idx = [i for i in range(len(te_q)) if i % 3 == 0]
            eval_idx = [i for i in range(len(te_q)) if i % 3 != 0]
        cal_q = [te_q[i] for i in cal_idx]
        s_cal = s_fus[cal_idx]
        eval_q = [te_q[i] for i in eval_idx]
        s_eval = s_fus[eval_idx]
        cal_source = "group_disjoint_split"

    T_grid = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)

    def _extract_part_a_feats(rows: List[Dict[str, Any]], smat: np.ndarray, t_list: Sequence[float]) -> Dict[str, Any]:
        n = len(rows)
        y_hit = np.zeros(n, dtype=np.float64)
        sc_top1 = np.zeros(n, dtype=np.float64)
        sc_margin = np.zeros(n, dtype=np.float64)
        top50_rows: List[np.ndarray] = []
        ent_full_by_t = {T: np.zeros(n, dtype=np.float64) for T in t_list}

        for i, r in enumerate(rows):
            cat = r.get("category")
            use_cat = (cat_col_map is not None and cat in cat_col_map)
            pids_raw = r.get("positive_ids") or ([r["target_id"]] if "target_id" in r else [])
            if use_cat:
                c_arr = cat_col_map[cat]
                c_map = cat_pos_maps[cat]
                pset = {c_map[cid2i[p]] for p in pids_raw if p in cid2i and cid2i[p] in c_map}
                row = smat[i, c_arr].astype(np.float64)
            else:
                pset = {cid2i[p] for p in pids_raw if p in cid2i}
                row = smat[i].astype(np.float64)

            top_cut = _top_k_det(row, cutoff_k)
            if any(int(c) in pset for c in top_cut):
                y_hit[i] = 1.0
            top50 = _top_k_det(row, min(50, len(row)))
            r50 = row[top50]
            top50_rows.append(r50)
            sc_top1[i] = r50[0]
            sc_margin[i] = (r50[0] - r50[1]) if len(r50) >= 2 else 0.0

            diffs = row - r50[0]
            for T in t_list:
                zf = np.maximum(diffs / T, -60.0)
                pf = np.exp(zf)
                pf /= pf.sum()
                ent_full_by_t[T][i] = -float(np.sum(pf * np.log(np.maximum(pf, 1e-12))))

        return {
            "y_hit": y_hit,
            "sc_top1": sc_top1,
            "sc_margin": sc_margin,
            "top50_rows": top50_rows,
            "ent_full_by_t": ent_full_by_t,
        }

    def _eval_part_a_subset(cal_sub_q: List[Dict[str, Any]], cal_sub_s: np.ndarray, ev_sub_q: List[Dict[str, Any]], ev_sub_s: np.ndarray) -> Dict[str, Any]:
        fc = _extract_part_a_feats(cal_sub_q, cal_sub_s, T_grid)
        best_T = max(
            T_grid,
            key=lambda T: (
                round(-1.0 if math.isnan(binary_auroc(fc["y_hit"], -fc["ent_full_by_t"][T])) else binary_auroc(fc["y_hit"], -fc["ent_full_by_t"][T]), 9),
                -abs(T - 0.05),
            ),
        )
        fe = _extract_part_a_feats(ev_sub_q, ev_sub_s, (best_T,))
        ent_full = fe["ent_full_by_t"][best_T]
        ent_top50 = np.zeros(len(ev_sub_q), dtype=np.float64)
        for i, r50 in enumerate(fe["top50_rows"]):
            z50 = np.maximum((r50 - r50[0]) / best_T, -60.0)
            p50 = np.exp(z50)
            p50 /= p50.sum()
            ent_top50[i] = -float(np.sum(p50 * np.log(np.maximum(p50, 1e-12))))

        a_p, b_p = fit_platt_calibration(fc["sc_margin"], fc["y_hit"])
        prob_ev = apply_platt_calibration(fe["sc_margin"], a_p, b_p)
        cal_prior = float(fc["y_hit"].mean()) if len(fc["y_hit"]) else 0.5
        return {
            "n_cal_queries": len(cal_sub_q),
            "n_queries": len(ev_sub_q),
            "calibration_source": cal_source,
            "temperature_dev": best_T,
            "hit_cutoff_K": cutoff_k,
            "hit_prevalence": float(fe["y_hit"].mean()) if len(ev_sub_q) else 0.0,
            "auroc_top1_score": binary_auroc(fe["y_hit"], fe["sc_top1"]),
            "auroc_margin": binary_auroc(fe["y_hit"], fe["sc_margin"]),
            "auroc_neg_full_gallery_entropy": binary_auroc(fe["y_hit"], -ent_full),
            "auroc_neg_truncated_top50_entropy": binary_auroc(fe["y_hit"], -ent_top50),
            "auprc_margin": binary_auprc(fe["y_hit"], fe["sc_margin"]),
            "aurc_margin": risk_coverage_aurc(fe["y_hit"], fe["sc_margin"]),
            "brier_platt_margin": brier_score(fe["y_hit"], prob_ev),
            "brier_constant_baseline": brier_score(fe["y_hit"], np.full(len(ev_sub_q), cal_prior)),
            "ece_15bin_platt_margin": expected_calibration_error(fe["y_hit"], prob_ev, n_bins=15),
        }

    part_a = _eval_part_a_subset(cal_q, s_cal, eval_q, s_eval)
    if dataset == "fashioniq" and handle.fiq_category is None:
        by_cat_a = {}
        for cat in ("dress", "shirt", "toptee"):
            c_idx = [i for i, r in enumerate(cal_q) if r.get("category") == cat]
            e_idx = [i for i, r in enumerate(eval_q) if r.get("category") == cat]
            if c_idx and e_idx:
                by_cat_a[cat] = _eval_part_a_subset([cal_q[i] for i in c_idx], s_cal[c_idx], [eval_q[i] for i in e_idx], s_eval[e_idx])
        part_a["by_category"] = by_cat_a

    # --- Part (b): Finite Fully-Judged Equal-Size Paired Pools (present / present_ctrl / absent!) ---
    dev_pools = coh["e15_finite"].get(f"{dataset}_dev", [])
    te_pools = coh["e15_finite"].get(f"{dataset}_test", [])
    if dataset == "fashioniq" and handle.fiq_category is not None:
        dev_pools = [x for x in dev_pools if x.get("category") == handle.fiq_category]
        te_pools = [x for x in te_pools if x.get("category") == handle.fiq_category]

    part_b: Dict[str, Any] = {"n_dev": len(dev_pools), "n_test": len(te_pools)}
    if dev_pools and te_pools:
        if dataset == "edir":
            rpath_fn = lambda r: str(Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc") / r["ref_id"])
        elif dataset == "pinpoint":
            pp_rmap = {str(r["query_id"]): ds_spec["ref_path_fn"](r) for r in ds_spec["val_queries"] + te_q}
            rpath_fn = lambda r: pp_rmap[r["query_id"]]
        else:
            rpath_fn = lambda r: ds_spec["img_path_map"][r["ref_id"]]

        is_dcnet = (handle.model_key == "dcnet")

        def _pool_scores(rows: List[Dict[str, Any]], use_precomputed: bool = False):
            res_t1 = {"present": [], "ctrl": [], "absent": []}
            res_mg = {"present": [], "ctrl": [], "absent": []}
            orig_pos_rks = []
            unchanged_top1_when_pos_gt1 = 0
            n_pos_gt1 = 0

            if is_dcnet:
                # Score BOTH dev AND test per exact pool_size via handle.score_matrix so log_softmax denominators match!
                mods = handle.extra["modalities"]
                q = handle.encode_queries([rpath_fn(r) for r in rows], [r["text"] for r in rows], mode="multimodal", bs=bs, num_workers=num_workers)
                for i, r in enumerate(rows):
                    q_i = {
                        "src": {m: q["src"][m][i:i + 1] for m in mods},
                        "txt": {m: q["txt"][m][i:i + 1] for m in mods},
                        "trg": {m: q["trg"][m][i:i + 1] for m in mods},
                        "mode": q.get("mode", "multimodal"),
                    }
                    p_cids = [c for c in r["pool_present"] if c in cid2i]
                    c_cids = [c for c in r["pool_present_ctrl"] if c in cid2i]
                    a_cids = [c for c in r["pool_absent"] if c in cid2i]
                    sp_raw = handle.score_matrix(q_i, _sub_gallery(g_feats, [cid2i[c] for c in p_cids]))[0]
                    sc_raw = handle.score_matrix(q_i, _sub_gallery(g_feats, [cid2i[c] for c in c_cids]))[0]
                    sa_raw = handle.score_matrix(q_i, _sub_gallery(g_feats, [cid2i[c] for c in a_cids]))[0]
                    sp = np.sort(sp_raw)[::-1]
                    sc_ = np.sort(sc_raw)[::-1]
                    sa = np.sort(sa_raw)[::-1]
                    res_t1["present"].append(float(sp[0])); res_mg["present"].append(float(sp[0] - sp[1]))
                    res_t1["ctrl"].append(float(sc_[0])); res_mg["ctrl"].append(float(sc_[0] - sc_[1]))
                    res_t1["absent"].append(float(sa[0])); res_mg["absent"].append(float(sa[0] - sa[1]))

                    pos_set_s = set(r["pos_ids"])
                    pset_loc = [k for k, c in enumerate(p_cids) if c in pos_set_s]
                    best_loc = min(pset_loc, key=lambda k: (-float(sp_raw[k]), k))
                    bp = float(sp_raw[best_loc])
                    ork = int(np.sum(sp_raw > bp)) + int(np.sum(sp_raw[:best_loc] == bp)) + 1
                    orig_pos_rks.append(ork)
                    if ork > 1:
                        n_pos_gt1 += 1
                        if abs(float(sp[0]) - float(sa[0])) < 1e-6:
                            unchanged_top1_when_pos_gt1 += 1
            else:
                uniq = sorted({cid for r in rows for cid in r["pool_present"] + r["pool_present_ctrl"] + r["pool_absent"] if cid in cid2i})
                u2i = {c: i for i, c in enumerate(uniq)}
                sub_g = _sub_gallery(g_feats, [cid2i[c] for c in uniq])
                if use_precomputed:
                    qid2i = {str(r["query_id"]): i for i, r in enumerate(te_q)}
                    smat = s_fus[[qid2i[r["query_id"]] for r in rows]][:, [cid2i[c] for c in uniq]]
                else:
                    q = handle.encode_queries([rpath_fn(r) for r in rows], [r["text"] for r in rows], mode="multimodal", bs=bs, num_workers=num_workers)
                    smat = handle.score_matrix(q, sub_g)

                for i, r in enumerate(rows):
                    p_idx = [u2i[c] for c in r["pool_present"] if c in u2i]
                    c_idx = [u2i[c] for c in r["pool_present_ctrl"] if c in u2i]
                    a_idx = [u2i[c] for c in r["pool_absent"] if c in u2i]
                    sp = np.sort(smat[i, p_idx])[::-1]
                    sc_ = np.sort(smat[i, c_idx])[::-1]
                    sa = np.sort(smat[i, a_idx])[::-1]
                    res_t1["present"].append(float(sp[0])); res_mg["present"].append(float(sp[0] - sp[1]))
                    res_t1["ctrl"].append(float(sc_[0])); res_mg["ctrl"].append(float(sc_[0] - sc_[1]))
                    res_t1["absent"].append(float(sa[0])); res_mg["absent"].append(float(sa[0] - sa[1]))

                    pset = [u2i[p] for p in r["pos_ids"] if p in u2i]
                    best_p = min(pset, key=lambda idx: (-float(smat[i, idx]), idx))
                    bp = float(smat[i, best_p])
                    p_scores = smat[i, p_idx]
                    p_arr = np.array(p_idx, dtype=np.int64)
                    ork = int(np.sum((p_scores > bp) | ((p_scores == bp) & (p_arr < best_p)))) + 1
                    orig_pos_rks.append(ork)
                    if ork > 1:
                        n_pos_gt1 += 1
                        if abs(float(sp[0]) - float(sa[0])) < 1e-6:
                            unchanged_top1_when_pos_gt1 += 1
            return res_t1, res_mg, orig_pos_rks, unchanged_top1_when_pos_gt1, n_pos_gt1

        dev_t1, dev_mg, _, _, _ = _pool_scores(dev_pools, use_precomputed=False)
        te_t1, te_mg, te_orks, n_unch_gt1, n_gt1 = _pool_scores(te_pools, use_precomputed=(not is_dcnet))
        te_groups = [str(r.get("group_id", r["ref_id"])) for r in te_pools]

        def _group_boot_ci_auroc_far(te_pos: List[float], te_neg: List[float], groups: List[str], thresh: float, n_boot: int = 1000) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            tp_a = np.asarray(te_pos, dtype=np.float64)
            tn_a = np.asarray(te_neg, dtype=np.float64)
            g_map: Dict[str, List[int]] = {}
            for i, g in enumerate(groups):
                g_map.setdefault(g, []).append(i)
            g_slices = [np.asarray(idxs, dtype=np.int64) for idxs in g_map.values()]
            n_g = len(g_slices)
            rng = np.random.default_rng(42)
            aurocs = []
            fars = []
            for _ in range(n_boot):
                picks = rng.integers(0, n_g, size=n_g)
                samp_idx = np.concatenate([g_slices[gi] for gi in picks])
                ps, ns = tp_a[samp_idx], tn_a[samp_idx]
                ys = np.concatenate([np.ones(len(ps)), np.zeros(len(ns))])
                ss = np.concatenate([ps, ns])
                au = binary_auroc(ys, ss)
                if math.isfinite(au):
                    aurocs.append(au)
                fars.append(float(np.mean(ns >= thresh)))
            pt_au = binary_auroc(np.concatenate([np.ones(len(tp_a)), np.zeros(len(tn_a))]), np.concatenate([tp_a, tn_a]))
            pt_far = float(np.mean(tn_a >= thresh))
            return (
                {
                    "point": pt_au,
                    "ci_low": float(np.quantile(aurocs, 0.025)) if aurocs else float("nan"),
                    "ci_high": float(np.quantile(aurocs, 0.975)) if aurocs else float("nan"),
                    "n_groups": n_g,
                },
                {
                    "point": pt_far,
                    "ci_low": float(np.quantile(fars, 0.025)),
                    "ci_high": float(np.quantile(fars, 0.975)),
                    "n_groups": n_g,
                },
            )

        def _eval_detector(dev_pos: List[float], dev_neg: List[float], te_pos: List[float], te_neg: List[float]) -> Dict[str, Any]:
            thresh_dev90 = float(np.quantile(dev_pos, 0.10))
            dev_tpr = float(np.mean([x >= thresh_dev90 for x in dev_pos]))
            dev_far = float(np.mean([x >= thresh_dev90 for x in dev_neg]))
            te_tpr = float(np.mean([x >= thresh_dev90 for x in te_pos]))
            te_far = float(np.mean([x >= thresh_dev90 for x in te_neg]))
            y_dev = np.array([1.0] * len(dev_pos) + [0.0] * len(dev_neg))
            s_dev = np.array(dev_pos + dev_neg, dtype=np.float64)
            y_te = np.array([1.0] * len(te_pos) + [0.0] * len(te_neg))
            s_te = np.array(te_pos + te_neg, dtype=np.float64)
            a_pl, b_pl = fit_platt_calibration(s_dev, y_dev)
            prob_te = apply_platt_calibration(s_te, a_pl, b_pl)
            t_or = float(np.quantile(te_pos, 0.10))
            far_or = float(np.mean([x >= t_or for x in te_neg]))
            au_ci, far_ci = _group_boot_ci_auroc_far(te_pos, te_neg, te_groups, thresh_dev90)
            return {
                "positive_class": "target_present_in_finite_judged_pool",
                "prevalence": 0.5,
                "dev_frozen_threshold_target90TPR": thresh_dev90,
                "dev_achieved_TPR": dev_tpr,
                "dev_achieved_FAR": dev_far,
                "test_achieved_TPR_at_dev_thresh": te_tpr,
                "test_achieved_FAR_at_dev_thresh": te_far,
                "oracle_test_roc_FAR_at_90TPR": far_or,
                "test_AUROC": binary_auroc(y_te, s_te),
                "test_AUPRC": binary_auprc(y_te, s_te),
                "test_Brier": brier_score(y_te, prob_te),
                "test_Brier_constant_baseline": brier_score(y_te, np.full_like(y_te, float(y_dev.mean()))),
                "test_ECE_15bin": expected_calibration_error(y_te, prob_te, n_bins=15),
                "test_AURC": risk_coverage_aurc(y_te, s_te),
                "test_AUROC_group_boot_ci": au_ci,
                "test_FAR_at_dev_thresh_group_boot_ci": far_ci,
                "paired_margin_group_boot_ci": paired_group_bootstrap_ci(np.array(te_pos), np.array(te_neg), te_groups, n_boot=1000, seed=42),
            }

        r1_i = [i for i, rk in enumerate(te_orks) if rk == 1]
        rgt1_i = [i for i, rk in enumerate(te_orks) if rk > 1]
        part_b = {
            "pool_size": te_pools[0]["pool_size"],
            "n_dev_pairs": len(dev_pools),
            "n_test_pairs": len(te_pools),
            "scoring_scope": "identical_per_pool_matched_size" if is_dcnet else "candidate_independent_shared",
            "judgement_scope": te_pools[0].get("judgement_scope", "finite_judged_pool"),
            "top1_score_detector": _eval_detector(dev_t1["present"], dev_t1["absent"], te_t1["present"], te_t1["absent"]),
            "margin_detector": _eval_detector(dev_mg["present"], dev_mg["absent"], te_mg["present"], te_mg["absent"]),
            "present_vs_ctrl_neg_swap_auroc_top1": binary_auroc(
                np.array([1.0] * len(te_t1["present"]) + [0.0] * len(te_t1["ctrl"])),
                np.array(te_t1["present"] + te_t1["ctrl"]),
            ),
            "stratified_by_orig_pos_rank": {
                "n_orig_rank_eq_1": len(r1_i),
                "n_orig_rank_gt_1": len(rgt1_i),
                "auroc_top1_when_orig_rank_eq_1": binary_auroc(
                    np.array([1.0] * len(r1_i) + [0.0] * len(r1_i)),
                    np.array([te_t1["present"][i] for i in r1_i] + [te_t1["absent"][i] for i in r1_i]),
                ) if len(r1_i) >= 5 else None,
                "auroc_top1_when_orig_rank_gt_1": binary_auroc(
                    np.array([1.0] * len(rgt1_i) + [0.0] * len(rgt1_i)),
                    np.array([te_t1["present"][i] for i in rgt1_i] + [te_t1["absent"][i] for i in rgt1_i]),
                ) if len(rgt1_i) >= 5 else None,
                "frac_unchanged_top1_when_orig_pos_rank_gt_1": n_unch_gt1 / max(n_gt1, 1),
            },
        }

    return {
        "suite": "E15_v2_two_questions",
        "model": handle.model_key,
        "dataset": dataset,
        "part_a_full_gallery_hit_miss": part_a,
        "part_b_finite_fully_judged_absent": part_b,
        "elapsed_sec": round(time.time() - t0, 2),
    }
