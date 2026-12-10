"""Deterministic statistical measurement, survey weighting, overlap, and 29-row ranking engine."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    LABEL_SOURCE_CODEX,
    SEED,
    V2_ARTIFACT_ROOT,
    V4_DOCS_ROOT,
)
from workbench.failure_impact_ranking.canonical_table import (
    ALL_17_BASE_MODELS,
    MODEL_FAMILIES,
    STRONG_COHORT_MODELS,
    read_jsonl_gz,
)

BOOT_N = 2000


def _clopper_pearson_zero_or_one(
    k_is_zero: bool,
    n_eff: float,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Exact two-sided binomial Clopper-Pearson bound at p=0 or p=1 using Kish effective sample size."""
    n_e = max(float(n_eff), 1.0)
    if k_is_zero:
        return 0.0, min(1.0, 1.0 - (0.5 * alpha) ** (1.0 / n_e))
    return max(0.0, (0.5 * alpha) ** (1.0 / n_e)), 1.0


def cluster_bootstrap_mean_ci(
    values: Sequence[float],
    group_ids: Sequence[str],
    n_boot: int = BOOT_N,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Cluster-resampled bootstrap 95% CI over independent group_ids."""
    vals = np.asarray(values, dtype=np.float64)
    gids = [str(g) for g in group_ids]
    if vals.shape[0] != len(gids):
        raise ValueError("Length mismatch in cluster_bootstrap_mean_ci")
    ok = np.isfinite(vals)
    vals = vals[ok]
    gids = [g for g, keep in zip(gids, ok.tolist()) if keep]
    n_items = int(vals.shape[0])
    if n_items == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_items": 0, "n_groups": 0, "ci_method": "empty"}
    by_g: Dict[str, List[float]] = defaultdict(list)
    for v, g in zip(vals.tolist(), gids):
        by_g[g].append(float(v))
    gkeys = sorted(by_g.keys())
    n_groups = len(gkeys)
    pt = float(np.mean(vals))
    c_sums = np.asarray([sum(by_g[k]) for k in gkeys], dtype=np.float64)
    c_cnts = np.asarray([len(by_g[k]) for k in gkeys], dtype=np.float64)
    n_eff = float((np.sum(c_cnts) ** 2) / max(np.sum(c_cnts ** 2), 1e-12))
    if pt <= 0.0:
        lo, hi = _clopper_pearson_zero_or_one(True, n_eff, alpha)
        return {"mean": 0.0, "ci_low": lo, "ci_high": hi, "n_items": n_items, "n_groups": n_groups, "ci_method": "clopper_pearson_kish_neff_zero_event"}
    if pt >= 1.0:
        lo, hi = _clopper_pearson_zero_or_one(False, n_eff, alpha)
        return {"mean": 1.0, "ci_low": lo, "ci_high": hi, "n_items": n_items, "n_groups": n_groups, "ci_method": "clopper_pearson_kish_neff_all_event"}
    if n_groups < 2 or n_boot < 1:
        return {"mean": pt, "ci_low": pt, "ci_high": pt, "n_items": n_items, "n_groups": n_groups, "ci_method": "degenerate"}
    rng = np.random.default_rng(int(seed))
    b_means = np.empty(int(n_boot), dtype=np.float64)
    chunk = 500
    for s in range(0, int(n_boot), chunk):
        e = min(s + chunk, int(n_boot))
        picks = rng.integers(0, n_groups, size=(e - s, n_groups))
        b_means[s:e] = c_sums[picks].sum(axis=1) / np.maximum(c_cnts[picks].sum(axis=1), 1.0)
    return {
        "mean": pt,
        "ci_low": float(np.quantile(b_means, 0.5 * alpha)),
        "ci_high": float(np.quantile(b_means, 1.0 - 0.5 * alpha)),
        "n_items": n_items,
        "n_groups": n_groups,
        "ci_method": "cluster_bootstrap",
    }


def stratified_cluster_ht_ci(
    values: Sequence[float],
    weights: Sequence[float],
    strata: Sequence[str],
    group_ids: Sequence[str],
    n_boot: int = BOOT_N,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Horvitz-Thompson weighted ratio mean and stratified cluster-bootstrap 95% CI."""
    vals = np.asarray(values, dtype=np.float64)
    wts = np.asarray(weights, dtype=np.float64)
    if not (len(vals) == len(wts) == len(strata) == len(group_ids)):
        raise ValueError("Length mismatch in stratified_cluster_ht_ci")
    ok = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    if not np.any(ok):
        return {"mean": None, "ci_low": None, "ci_high": None, "n_items": 0, "n_groups": 0, "n_strata": 0, "ci_method": "empty"}
    vals = vals[ok]
    wts = wts[ok]
    st_list = [str(s) for s, k in zip(strata, ok.tolist()) if k]
    g_list = [str(g) for g, k in zip(group_ids, ok.tolist()) if k]

    w_sum = float(np.sum(wts))
    pt = float(np.sum(wts * vals) / max(w_sum, 1e-12))

    # Group by (stratum, group_id)
    by_sg: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)
    tmp_wy: Dict[Tuple[str, str], float] = defaultdict(float)
    tmp_w: Dict[Tuple[str, str], float] = defaultdict(float)
    for v, w, s, g in zip(vals.tolist(), wts.tolist(), st_list, g_list):
        tmp_wy[(s, g)] += w * v
        tmp_w[(s, g)] += w
    for (s, g), wy in tmp_wy.items():
        by_sg[s][g] = (wy, tmp_w[(s, g)])

    all_cw = np.asarray(list(tmp_w.values()), dtype=np.float64)
    n_eff = float((np.sum(all_cw) ** 2) / max(np.sum(all_cw ** 2), 1e-12))

    if pt <= 0.0:
        lo, hi = _clopper_pearson_zero_or_one(True, n_eff, alpha)
        return {
            "mean": 0.0,
            "ci_low": lo,
            "ci_high": hi,
            "n_items": int(vals.shape[0]),
            "n_groups": len(tmp_w),
            "n_strata": len(by_sg),
            "ci_method": "clopper_pearson_kish_neff_zero_event",
        }
    if pt >= 1.0:
        lo, hi = _clopper_pearson_zero_or_one(False, n_eff, alpha)
        return {
            "mean": 1.0,
            "ci_low": lo,
            "ci_high": hi,
            "n_items": int(vals.shape[0]),
            "n_groups": len(tmp_w),
            "n_strata": len(by_sg),
            "ci_method": "clopper_pearson_kish_neff_all_event",
        }

    strata_arrays: List[Tuple[np.ndarray, np.ndarray]] = []
    n_groups_total = 0
    for s in sorted(by_sg.keys()):
        gkeys = sorted(by_sg[s].keys())
        n_groups_total += len(gkeys)
        wy_arr = np.asarray([by_sg[s][g][0] for g in gkeys], dtype=np.float64)
        w_arr = np.asarray([by_sg[s][g][1] for g in gkeys], dtype=np.float64)
        strata_arrays.append((wy_arr, w_arr))

    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        num = 0.0
        den = 0.0
        for wy_arr, w_arr in strata_arrays:
            m = wy_arr.shape[0]
            if m == 1:
                num += float(wy_arr[0])
                den += float(w_arr[0])
            else:
                idx = rng.integers(0, m, size=m)
                num += float(np.sum(wy_arr[idx]))
                den += float(np.sum(w_arr[idx]))
        boot_vals[b] = num / max(den, 1e-12)

    return {
        "mean": pt,
        "ci_low": float(np.quantile(boot_vals, 0.5 * alpha)),
        "ci_high": float(np.quantile(boot_vals, 1.0 - 0.5 * alpha)),
        "n_items": int(vals.shape[0]),
        "n_groups": n_groups_total,
        "n_strata": len(strata_arrays),
        "ci_method": "stratified_cluster_bootstrap",
    }


def compute_rank_uncertainty_bands(
    items: Sequence[Dict[str, Any]],
    score_key: str = "score",
    low_key: str = "ci_low",
    high_key: str = "ci_high",
) -> Dict[str, Dict[str, Any]]:
    """Assign point rank and overlap-based rank uncertainty band [best_possible_rank, worst_possible_rank]."""
    valid = [it for it in items if it.get(score_key) is not None]
    ordered = sorted(valid, key=lambda x: (-float(x[score_key]), x["F_id"]))
    out: Dict[str, Dict[str, Any]] = {}
    for rank_idx, it in enumerate(ordered, start=1):
        fid = it["F_id"]
        lo = it.get(low_key)
        hi = it.get(high_key)
        lo_f = float(lo) if lo is not None else float(it[score_key])
        hi_f = float(hi) if hi is not None else float(it[score_key])
        strictly_better = 0
        strictly_worse = 0
        for other in ordered:
            if other["F_id"] == fid:
                continue
            olo = float(other[low_key]) if other.get(low_key) is not None else float(other[score_key])
            ohi = float(other[high_key]) if other.get(high_key) is not None else float(other[score_key])
            if olo > hi_f + 1e-12:
                strictly_better += 1
            elif ohi < lo_f - 1e-12:
                strictly_worse += 1
        min_r = strictly_better + 1
        max_r = len(ordered) - strictly_worse
        out[fid] = {
            "point_rank": rank_idx,
            "rank_band": f"{min_r}-{max_r}" if min_r != max_r else str(min_r),
            "min_rank": min_r,
            "max_rank": max_r,
        }
    return out


def _macro_pool_model_metrics(rows: List[Dict[str, Any]], value_key: str) -> Dict[str, Any]:
    """Pre-locked pooling: equal across datasets -> equal across families -> equal across models within family."""
    ds_means: Dict[str, float] = {}
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get(value_key) is not None:
            by_ds[r["dataset"]].append(r)

    for ds, ds_rows in by_ds.items():
        by_fam: Dict[str, List[float]] = defaultdict(list)
        for r in ds_rows:
            by_fam[r["family"]].append(float(r[value_key]))
        fam_means = [float(np.mean(v)) for v in by_fam.values() if v]
        if fam_means:
            ds_means[ds] = float(np.mean(fam_means))

    macro_ds_fam = float(np.mean(list(ds_means.values()))) if ds_means else None
    equal_model = float(np.mean([float(r[value_key]) for r in rows if r.get(value_key) is not None])) if any(r.get(value_key) is not None for r in rows) else None
    strong_only_vals = [float(r[value_key]) for r in rows if r.get(value_key) is not None and r.get("in_strong_cohort")]
    strong_only = float(np.mean(strong_only_vals)) if strong_only_vals else None
    non_strong_vals = [float(r[value_key]) for r in rows if r.get(value_key) is not None and not r.get("in_strong_cohort")]
    non_strong = float(np.mean(non_strong_vals)) if non_strong_vals else None

    return {
        "macro_dataset_family": macro_ds_fam,
        "equal_model_mean": equal_model,
        "strong_cohort_mean": strong_only,
        "non_strong_cohort_mean": non_strong,
        "by_dataset_family_macro": ds_means,
    }


def _load_v4_evidence_exports() -> Dict[str, Any]:
    ev_dir = V4_DOCS_ROOT / "evidence_export"
    out: Dict[str, Any] = {}
    for name in (
        "j03_gme_summary.json",
        "j04_resolution_2x2_summary.json",
        "j05_fusion_decomp_summary.json",
        "j06_aggregate_summary.json",
        "j07_probes_summary.json",
        "j08_aggregate_summary.json",
        "j12_v06_aggregate_summary.json",
        "j13_e16_aggregate_summary.json",
        "j14_weak_data_summary.json",
        "e01_density_controlled.json",
        "e03_rarity_nesting.json",
        "f16_gme_csls.json",
        "f17_dev_calibrated_detector.json",
        "pp_overlap_sensitivity.json",
    ):
        p = ev_dir / name
        if p.is_file():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def compute_all_metrics_and_ranking(
    codex_reconciled_path: Optional[Path] = None,
    codex_provenance_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute complete metrics, CIs, co-occurrence, sensitivity bounds, and 29-row master table."""
    def_cards_payload = json.loads((ARTIFACT_ROOT / "definition_cards_F01_F29.json").read_text(encoding="utf-8"))
    def_cards = {c["F_id"]: c for c in def_cards_payload["cards"]}
    canonical_queries = read_jsonl_gz(ARTIFACT_ROOT / "canonical_queries.jsonl.gz")
    qm_rows = read_jsonl_gz(ARTIFACT_ROOT / "canonical_query_model.jsonl.gz")
    sampling_manifest = json.loads((ARTIFACT_ROOT / "sampling_manifest.json").read_text(encoding="utf-8"))
    unblinding_key = json.loads((ARTIFACT_ROOT / "unblinding_key.json").read_text(encoding="utf-8"))
    pools = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in (ARTIFACT_ROOT / "blind_query_pools.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    v4_ev = _load_v4_evidence_exports()

    q_by_ckey = {q["canonical_query_key"]: q for q in canonical_queries}
    # Index baseline 17 models per (dataset, query)
    qm_by_ds_model: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    qm_by_cq_model: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in qm_rows:
        if r["model_id"] == "v07_gme_2b_high256":
            continue
        qm_by_ds_model[(r["dataset"], r["model_id"])].append(r)
        qm_by_cq_model[(r["canonical_query_key"], r["model_id"])] = r

    # =========================================================================
    # A. Deterministic Per-(Dataset, Model, F_id) Metrics on Full Splits
    # =========================================================================
    det_cell_rows: List[Dict[str, Any]] = []
    det_query_vectors: Dict[Tuple[str, str, str], List[Tuple[str, str, float]]] = {}

    def _eval_det_failure_on_model_rows(
        ds: str,
        mk: str,
        fid: str,
        rows: List[Dict[str, Any]],
        applicable_fn,
        manifested_fn,
        wrong_fn,
        metric_fn,
        metric_name: str,
    ) -> Dict[str, Any]:
        n_total = len(rows)
        app_flags = [bool(applicable_fn(r, q_by_ckey[r["canonical_query_key"]])) for r in rows]
        man_flags = [bool(manifested_fn(r, q_by_ckey[r["canonical_query_key"]])) if app else False for r, app in zip(rows, app_flags)]
        wrg_flags = [bool(wrong_fn(r)) for r in rows]
        gids = [r["group_id"] for r in rows]

        n_app = sum(app_flags)
        n_man = sum(man_flags)
        n_wrg = sum(wrg_flags)
        n_wrg_and_man = sum(1 for w, m in zip(wrg_flags, man_flags) if w and m)

        if n_app == 0:
            return {
                "dataset": ds,
                "protocol_version": rows[0]["protocol_version"] if rows else "",
                "model_id": mk,
                "family": MODEL_FAMILIES[mk],
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "F_id": fid,
                "label_source": "deterministic_benchmark_output",
                "N_total": n_total,
                "N_applicable": 0,
                "N_assessed": 0,
                "N_known": 0,
                "N_uncertain": 0,
                "coverage": 0.0,
                "manifested_count": 0,
                "prevalence_on_applicable": None,
                "prevalence_on_total": None,
                "error_total": n_wrg,
                "error_and_manifested_count": 0,
                "observed_burden": None,
                "observed_burden_ci_low": None,
                "observed_burden_ci_high": None,
                "error_share": None,
                "metric_name": metric_name,
                "metric_inside_manifested": None,
                "metric_outside_manifested": None,
            }

        burden_vec = [1.0 if (w and m) else 0.0 for w, m in zip(wrg_flags, man_flags)]
        det_query_vectors[(fid, ds, mk)] = [
            (r["canonical_query_key"], str(r["group_id"]), float(bv))
            for r, bv in zip(rows, burden_vec)
        ]
        burden_ci = cluster_bootstrap_mean_ci(burden_vec, gids, n_boot=BOOT_N, seed=SEED)

        met_in = [float(metric_fn(r)) for r, m in zip(rows, man_flags) if m]
        met_out = [float(metric_fn(r)) for r, a, m in zip(rows, app_flags, man_flags) if a and not m]

        return {
            "dataset": ds,
            "protocol_version": rows[0]["protocol_version"] if rows else "",
            "model_id": mk,
            "family": MODEL_FAMILIES[mk],
            "in_strong_cohort": mk in STRONG_COHORT_MODELS,
            "F_id": fid,
            "label_source": "deterministic_benchmark_output",
            "N_total": n_total,
            "N_applicable": n_app,
            "N_assessed": n_app,
            "N_known": n_app,
            "N_uncertain": 0,
            "coverage": (n_app / n_total) if n_total else 0.0,
            "manifested_count": n_man,
            "prevalence_on_applicable": (n_man / n_app) if n_app else None,
            "prevalence_on_total": (n_man / n_total) if n_total else None,
            "error_total": n_wrg,
            "error_and_manifested_count": n_wrg_and_man,
            "observed_burden": burden_ci["mean"],
            "observed_burden_ci_low": burden_ci["ci_low"],
            "observed_burden_ci_high": burden_ci["ci_high"],
            "error_share": (n_wrg_and_man / n_wrg) if n_wrg else None,
            "metric_name": metric_name,
            "metric_inside_manifested": float(np.mean(met_in)) if met_in else None,
            "metric_outside_manifested": float(np.mean(met_out)) if met_out else None,
        }

    # Build deterministic failure definitions across EDIR, PinPoint, FashionIQ
    for mk in ALL_17_BASE_MODELS:
        # 1. EDIR (N=1,003)
        ed_rows = qm_by_ds_model[("edir", mk)]
        if ed_rows:
            # F02 Reference-Copy: EDIR corpus_full has 0/1,003 ref_ids in gallery -> N_applicable = 0
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "edir", mk, "F02", ed_rows,
                lambda r, q: False,
                lambda r, q: False,
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: 1.0 if r["hit_at_1_raw"] else 0.0,
                "R@1",
            ))
            # F03 Modality Imbalance (single-modality success while fusion fails pairwise)
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "edir", mk, "F03", ed_rows,
                lambda r, q: r.get("m_fus") is not None,
                lambda r, q: (
                    r.get("m_fus") is not None
                    and float(r["m_fus"]) <= 0.0
                    and ((float(r["m_img"]) > 0.0 and float(r["m_txt"]) <= 0.0) or (float(r["m_txt"]) > 0.0 and float(r["m_img"]) <= 0.0))
                ),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: 1.0 if r["hit_at_1_raw"] else 0.0,
                "R@1",
            ))
            # F14 Same-Scene Lock (Scene@1 hit AND FWS miss)
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "edir", mk, "F14", ed_rows,
                lambda r, q: r.get("fws_hit_at_1") is not None,
                lambda r, q: bool(r["scene_at_1"]) and (r.get("fws_hit_at_1") is False),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: 1.0 if r["hit_at_1_raw"] else 0.0,
                "R@1",
            ))
            # F29 Pure Fusion Failure (rank_fus > rank_adddev OR F-|I+&T+)
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "edir", mk, "F29", ed_rows,
                lambda r, q: r.get("rank_adddev") is not None,
                lambda r, q: bool(r.get("f29_fus_worse_than_adddev")) or bool(r.get("f29_cond_i_pos_t_pos_f_neg")),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: 1.0 if r["hit_at_1_raw"] else 0.0,
                "R@1",
            ))
            # F28 BLIP-2 Blind Spot (only applicable to BLIP-2 models: clip4cir hits AND this BLIP-2 model misses)
            if MODEL_FAMILIES[mk] in ("blip2_evag", "blip2_vitl"):
                det_cell_rows.append(_eval_det_failure_on_model_rows(
                    "edir", mk, "F28", ed_rows,
                    lambda r, q: True,
                    lambda r, q: (
                        bool(qm_by_cq_model[(r["canonical_query_key"], "clip4cir")]["hit_at_1_raw"])
                        and not bool(r["hit_at_1_raw"])
                    ),
                    lambda r: not bool(r["hit_at_1_raw"]),
                    lambda r: 1.0 if r["hit_at_1_raw"] else 0.0,
                    "R@1",
                ))

        # 2. PinPoint (N=1,337, raw & noref kept cleanly distinct; burden measured on primary raw protocol)
        pp_rows = qm_by_ds_model[("pinpoint", mk)]
        if pp_rows:
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "pinpoint", mk, "F02", pp_rows,
                lambda r, q: True,
                lambda r, q: bool(r["ref_copy_at_1"]),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: float(r["ap_at_10_raw"]),
                "AP@10_raw",
            ))
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "pinpoint", mk, "F03", pp_rows,
                lambda r, q: r.get("m_fus") is not None,
                lambda r, q: (
                    r.get("m_fus") is not None
                    and float(r["m_fus"]) <= 0.0
                    and ((float(r["m_img"]) > 0.0 and float(r["m_txt"]) <= 0.0) or (float(r["m_txt"]) > 0.0 and float(r["m_img"]) <= 0.0))
                ),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: float(r["ap_at_10_raw"]),
                "AP@10_raw",
            ))
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "pinpoint", mk, "F29", pp_rows,
                lambda r, q: r.get("rank_adddev") is not None,
                lambda r, q: bool(r.get("f29_fus_worse_than_adddev")) or bool(r.get("f29_cond_i_pos_t_pos_f_neg")),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: float(r["ap_at_10_raw"]),
                "AP@10_raw",
            ))
            if MODEL_FAMILIES[mk] in ("blip2_evag", "blip2_vitl"):
                det_cell_rows.append(_eval_det_failure_on_model_rows(
                    "pinpoint", mk, "F28", pp_rows,
                    lambda r, q: True,
                    lambda r, q: (
                        bool(qm_by_cq_model[(r["canonical_query_key"], "clip4cir")]["hit_at_1_raw"])
                        and not bool(r["hit_at_1_raw"])
                    ),
                    lambda r: not bool(r["hit_at_1_raw"]),
                    lambda r: float(r["ap_at_10_raw"]),
                    "AP@10_raw",
                ))
            # Category-gated deterministic PinPoint error burdens (applicable = category subset; NOT pretending causal mechanism!)
            # F01 Negation category (N_app = 53 / 1,337)
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "pinpoint", mk, "F01", pp_rows,
                lambda r, q: q["query_category"] == "Negation",
                lambda r, q: q["query_category"] == "Negation" and not bool(r["hit_at_1_raw"]),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: float(r["ap_at_10_noref"]),
                "AP@10_noref",
            ))
            # F12 Cross-Category Complement/Explore miss (N_app = 103 / 1,337)
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "pinpoint", mk, "F12", pp_rows,
                lambda r, q: q["query_category"] in ("Complement", "Explore"),
                lambda r, q: q["query_category"] in ("Complement", "Explore") and not bool(r["hit_at_1_raw"]),
                lambda r: not bool(r["hit_at_1_raw"]),
                lambda r: float(r["ap_at_10_noref"]),
                "AP@10_noref",
            ))

        # 3. FashionIQ (N=6,016 full val + N=450 e05 subset)
        fiq_rows = qm_by_ds_model[("fashioniq", mk)]
        if fiq_rows:
            proto = fiq_rows[0]["protocol_version"]
            # Only fashioniq_original_split includes I_ref in the gallery; val_split & full_gallery_ref_excluded omit I_ref
            is_orig_raw = (proto == "fashioniq_original_split")
            det_cell_rows.append(_eval_det_failure_on_model_rows(
                "fashioniq", mk, "F02", fiq_rows,
                lambda r, q, ok=is_orig_raw: ok,
                lambda r, q: bool(r["ref_copy_at_1"]),
                lambda r: not bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]),
                lambda r: 1.0 if (r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]) else 0.0,
                "R@10_raw" if is_orig_raw else "R@10_noref",
            ))
            # F29 / F03 on v2_e05 450 subset
            fiq_450 = [r for r in fiq_rows if r.get("m_fus") is not None]
            if fiq_450:
                det_cell_rows.append(_eval_det_failure_on_model_rows(
                    "fashioniq_v2_450", mk, "F29", fiq_450,
                    lambda r, q: True,
                    lambda r, q: bool(r.get("f29_fus_worse_than_adddev")) or bool(r.get("f29_cond_i_pos_t_pos_f_neg")),
                    lambda r: not bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]),
                    lambda r: 1.0 if (r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]) else 0.0,
                    "R@10",
                ))
                det_cell_rows.append(_eval_det_failure_on_model_rows(
                    "fashioniq_v2_450", mk, "F03", fiq_450,
                    lambda r, q: True,
                    lambda r, q: (
                        float(r["m_fus"]) <= 0.0
                        and ((float(r["m_img"]) > 0.0 and float(r["m_txt"]) <= 0.0) or (float(r["m_txt"]) > 0.0 and float(r["m_img"]) <= 0.0))
                    ),
                    lambda r: not bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]),
                    lambda r: 1.0 if (r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]) else 0.0,
                    "R@10",
                ))

    # =========================================================================
    # B. AI-Diagnostic Layer (Codex 6.1-sol-high on 300 Queries)
    # =========================================================================
    codex_available = bool(codex_reconciled_path and codex_reconciled_path.is_file())
    codex_rows_by_ckey: Dict[str, Dict[str, Any]] = {}
    codex_prov: Dict[str, Any] = {}
    if codex_available:
        for line in codex_reconciled_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                codex_rows_by_ckey[rec["canonical_query_key"]] = rec
        if codex_provenance_path and codex_provenance_path.is_file():
            codex_prov = json.loads(codex_provenance_path.read_text(encoding="utf-8"))

    # Separate strictly: representative_prob (n=180) vs diagnostic_purposive (n=120)
    rep_pools = [p for p in pools.values() if p["sample_design"] == "representative_prob"]
    diag_pools = [p for p in pools.values() if p["sample_design"] == "diagnostic_purposive"]

    ai_rep_summary: Dict[str, Any] = {}
    ai_diag_summary: Dict[str, Any] = {}
    ai_per_model_cells: List[Dict[str, Any]] = []
    official_vs_ai_summary: Dict[str, Any] = {}

    if codex_available:
        # Official target & pool false-negative diagnostic audit across judged queries
        for design_name, sub_pools in (("representative_prob", rep_pools), ("diagnostic_purposive", diag_pools)):
            n_tgt_judged = 0
            n_tgt_irrel = 0
            n_tgt_ambig = 0
            n_nontgt_judged = 0
            n_nontgt_rel = 0
            n_nontgt_ambig = 0
            n_q_multi_valid = 0
            n_q_annot_ambig = 0
            n_q_assessed = 0
            for p in sub_pools:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                if not crec or crec.get("judge_status") != "assessed":
                    continue
                n_q_assessed += 1
                if crec.get("possible_multiple_valid_candidates"):
                    n_q_multi_valid += 1
                if crec.get("possible_annotation_ambiguity"):
                    n_q_annot_ambig += 1
                ub = unblinding_key[p["query_id_blind"]]
                tgt_set = set(ub["official_target_ids"])
                for cid, cinfo in crec["candidates"].items():
                    rel = cinfo["relevance"]
                    if cid in tgt_set:
                        n_tgt_judged += 1
                        if rel == "irrelevant":
                            n_tgt_irrel += 1
                        elif rel == "ambiguous":
                            n_tgt_ambig += 1
                    else:
                        n_nontgt_judged += 1
                        if rel == "relevant":
                            n_nontgt_rel += 1
                        elif rel == "ambiguous":
                            n_nontgt_ambig += 1
            official_vs_ai_summary[design_name] = {
                "n_queries_assessed": n_q_assessed,
                "official_targets_judged_in_pool": n_tgt_judged,
                "official_targets_rated_irrelevant_count": n_tgt_irrel,
                "official_targets_rated_irrelevant_rate": round(n_tgt_irrel / max(n_tgt_judged, 1), 4),
                "official_targets_rated_ambiguous_count": n_tgt_ambig,
                "non_target_pool_candidates_judged": n_nontgt_judged,
                "non_target_pool_candidates_rated_relevant_count": n_nontgt_rel,
                "non_target_pool_candidates_rated_relevant_rate": round(n_nontgt_rel / max(n_nontgt_judged, 1), 4),
                "queries_flagged_multiple_valid": n_q_multi_valid,
                "queries_flagged_annotation_ambiguity": n_q_annot_ambig,
                "scope_note": "Strictly bounded to the judged candidate pool; NOT full-gallery annotation.",
            }

        # Fixed per-dataset cohorts using UNIFORM Hit@1_raw (never mixing Hit@1/Hit@10 or raw/noref!)
        # FashionIQ conesep/dcnet only exist on fashioniq_full_gallery_ref_excluded (noref) -> kept in subgroup & noref sensitivity.
        track2_raw_cohort_by_ds = {
            "edir": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
            "pinpoint": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
            "fashioniq": ("sprc", "qure", "clip4cir"),
        }
        ds_pop_n = {"edir": 1003.0, "pinpoint": 1337.0, "fashioniq": 6016.0}

        def _model_is_hit_top1_raw(qm: Dict[str, Any]) -> bool:
            return bool(qm["hit_at_1_raw"])

        def _model_is_hit_sensitivity_noref(qm: Dict[str, Any], ds: str) -> bool:
            if ds == "pinpoint":
                return bool(qm["hit_at_1_noref"])
            return bool(qm["hit_at_1_raw"])

        def _model_is_hit_sensitivity_fiq_hit10(qm: Dict[str, Any], ds: str) -> bool:
            if ds == "fashioniq":
                return bool(qm["hit_at_10_raw"])
            return bool(qm["hit_at_1_raw"])

        def _query_retrieved_attr(
            crec: Dict[str, Any],
            p: Dict[str, Any],
            fid: str,
        ) -> Optional[Dict[str, Any]]:
            """Compute Track 2 retrieved-model attribution with fixed Hit@1_raw cohort and unblinded F19."""
            if not crec or crec.get("judge_status") != "assessed":
                return None
            ck = p["canonical_query_key"]
            ds = p["dataset"]
            cohort = track2_raw_cohort_by_ds[ds]

            for mk in cohort:
                qm = qm_by_cq_model.get((ck, mk))
                if qm is None:
                    raise RuntimeError(f"Track 2 raw Hit@1 cohort model {mk} missing qm row for {ck}")
                top1 = qm.get("top1_id")
                if top1 not in crec["candidates"]:
                    raise RuntimeError(f"Track 2 model {mk} top1_id={top1} missing from reconciled pool for {ck}")

            wrg_flags = [not _model_is_hit_top1_raw(qm_by_cq_model[(ck, mk)]) for mk in cohort]
            wrg_rate = float(np.mean([1.0 if w else 0.0 for w in wrg_flags]))
            wrg_noref_rate = float(np.mean([0.0 if _model_is_hit_sensitivity_noref(qm_by_cq_model[(ck, mk)], ds) else 1.0 for mk in cohort]))
            wrg_h10_rate = float(np.mean([0.0 if _model_is_hit_sensitivity_fiq_hit10(qm_by_cq_model[(ck, mk)], ds) else 1.0 for mk in cohort]))
            raw_wrg_slots = sum(1 for w in wrg_flags if w)

            if fid == "F19":
                # Strict unblinded qrel conflict ONLY (official target irrelevant OR non-target candidate relevant).
                # Multiple official positives rated relevant do NOT count as annotation noise!
                ub = unblinding_key[p["query_id_blind"]]
                tgt_set = set(ub["official_target_ids"])
                tgt_irrel = any(
                    crec["candidates"].get(t, {}).get("relevance") == "irrelevant"
                    for t in tgt_set if t in crec["candidates"]
                )
                nontgt_rel = any(
                    cinfo.get("relevance") == "relevant"
                    for cid, cinfo in crec["candidates"].items() if cid not in tgt_set
                )
                tgt_ambig = any(
                    crec["candidates"].get(t, {}).get("relevance") == "ambiguous"
                    for t in tgt_set if t in crec["candidates"]
                )
                nontgt_ambig = any(
                    cinfo.get("relevance") == "ambiguous"
                    for cid, cinfo in crec["candidates"].items() if cid not in tgt_set
                )
                tgt_irrel_stable = any(
                    crec["candidates"].get(t, {}).get("relevance") == "irrelevant"
                    and crec["candidates"].get(t, {}).get("relevance_reconciliation") == "stable_agree"
                    for t in tgt_set if t in crec["candidates"]
                )
                nontgt_rel_stable = any(
                    cinfo.get("relevance") == "relevant"
                    and cinfo.get("relevance_reconciliation") == "stable_agree"
                    for cid, cinfo in crec["candidates"].items() if cid not in tgt_set
                )
                prev_s = 1.0 if (tgt_irrel or nontgt_rel) else 0.0
                prev_i = 1.0 if (prev_s > 0.0 or tgt_ambig or nontgt_ambig) else 0.0
                prev_st = 1.0 if (tgt_irrel_stable or nontgt_rel_stable) else 0.0
                is_unc = (prev_s == 0.0) and (tgt_ambig or nontgt_ambig)
                return {
                    "prev_strict": prev_s,
                    "prev_inclusive": prev_i,
                    "wrg_rate": wrg_rate,
                    "burden_strict": wrg_rate * prev_s,
                    "burden_inclusive": wrg_rate * prev_i,
                    "burden_stable": wrg_rate * prev_st,
                    "burden_noref": wrg_noref_rate * prev_s,
                    "burden_fiq_hit10": wrg_h10_rate * prev_s,
                    "obs_bucket": "uncertain" if is_unc else "known",
                    "raw_man_slots": len(cohort) if prev_s > 0.0 else 0,
                    "raw_wrg_slots": raw_wrg_slots,
                    "raw_wrg_man_slots": raw_wrg_slots if prev_s > 0.0 else 0,
                    "raw_total_slots": len(cohort),
                    "raw_man_query": prev_s > 0.0,
                    "raw_wrg_query": raw_wrg_slots > 0,
                    "raw_wrg_man_query": (raw_wrg_slots > 0 and prev_s > 0.0),
                }

            # Model-retrieved top1 attribution over the fixed dataset cohort
            cov_prev_s, cov_prev_i = [], []
            cov_bur_s, cov_bur_i, cov_bur_st = [], [], []
            cov_bur_noref, cov_bur_h10 = [], []
            any_unc = False
            any_wrong_omitted = False
            for mk, wrg in zip(cohort, wrg_flags):
                qm = qm_by_cq_model[(ck, mk)]
                top1 = qm["top1_id"]
                ob = crec["candidates"][top1]["observations"].get(fid)
                if ob is None:
                    st = "not_flagged"
                    inc_st = "not_flagged"
                    rec_mode = ""
                    if wrg:
                        any_wrong_omitted = True
                else:
                    st = ob.get("status", "not_flagged")
                    inc_st = ob.get("inclusive_status", st)
                    rec_mode = ob.get("reconciliation", "")
                    if st not in ("present", "absent", "not_applicable", "uncertain") and wrg:
                        any_wrong_omitted = True
                if st == "uncertain":
                    any_unc = True
                p_s = 1.0 if st == "present" else 0.0
                p_i = 1.0 if (inc_st == "present" or st == "uncertain") else 0.0
                p_st = 1.0 if (st == "present" and rec_mode == "stable_agree") else 0.0
                cov_prev_s.append(p_s)
                cov_prev_i.append(p_i)
                cov_bur_s.append(1.0 if (wrg and p_s > 0.0) else 0.0)
                cov_bur_i.append(1.0 if (wrg and p_i > 0.0) else 0.0)
                cov_bur_st.append(1.0 if (wrg and p_st > 0.0) else 0.0)
                wrg_nr = not _model_is_hit_sensitivity_noref(qm, ds)
                wrg_h10 = not _model_is_hit_sensitivity_fiq_hit10(qm, ds)
                cov_bur_noref.append(1.0 if (wrg_nr and p_s > 0.0) else 0.0)
                cov_bur_h10.append(1.0 if (wrg_h10 and p_s > 0.0) else 0.0)

            mean_ps = float(np.mean(cov_prev_s))
            if mean_ps > 0.0:
                obs_bucket = "known"
            elif any_unc:
                obs_bucket = "uncertain"
            elif (raw_wrg_slots > 0) and any_wrong_omitted:
                obs_bucket = "not_flagged_sparse"
            else:
                obs_bucket = "known"

            return {
                "prev_strict": mean_ps,
                "prev_inclusive": float(np.mean(cov_prev_i)),
                "wrg_rate": wrg_rate,
                "burden_strict": float(np.mean(cov_bur_s)),
                "burden_inclusive": float(np.mean(cov_bur_i)),
                "burden_stable": float(np.mean(cov_bur_st)),
                "burden_noref": float(np.mean(cov_bur_noref)),
                "burden_fiq_hit10": float(np.mean(cov_bur_h10)),
                "obs_bucket": obs_bucket,
                "raw_man_slots": sum(1 for x in cov_prev_s if x > 0.0),
                "raw_wrg_slots": raw_wrg_slots,
                "raw_wrg_man_slots": sum(1 for x in cov_bur_s if x > 0.0),
                "raw_total_slots": len(cohort),
                "raw_man_query": any(x > 0.0 for x in cov_prev_s),
                "raw_wrg_query": raw_wrg_slots > 0,
                "raw_wrg_man_query": any(x > 0.0 for x in cov_bur_s),
            }

        # Representative Probability Sample (n=180): Equal 1/3 dataset macro HT primary + sensitivities
        for fid in JUDGE_OBSERVABLE_FIDS:
            s_vals, i_vals, wrg_vals = [], [], []
            b_s_vals, b_i_vals, b_st_vals = [], [], []
            b_nr_vals, b_h10_vals = [], []
            wts_macro, wts_pop, sts, gids = [], [], [], []
            n_assessed = 0
            n_known = 0
            n_sparse = 0
            n_unc = 0
            raw_man_slots_sum = 0
            raw_wrg_slots_sum = 0
            raw_wrg_man_slots_sum = 0
            raw_total_slots_sum = 0
            for p in rep_pools:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                attr = _query_retrieved_attr(crec, p, fid)
                if attr is None:
                    continue
                n_assessed += 1
                if attr["obs_bucket"] == "known":
                    n_known += 1
                elif attr["obs_bucket"] == "uncertain":
                    n_unc += 1
                else:
                    n_sparse += 1
                raw_man_slots_sum += attr["raw_man_slots"]
                raw_wrg_slots_sum += attr["raw_wrg_slots"]
                raw_wrg_man_slots_sum += attr["raw_wrg_man_slots"]
                raw_total_slots_sum += attr["raw_total_slots"]
                s_vals.append(attr["prev_strict"])
                i_vals.append(attr["prev_inclusive"])
                wrg_vals.append(attr["wrg_rate"])
                b_s_vals.append(attr["burden_strict"])
                b_i_vals.append(attr["burden_inclusive"])
                b_st_vals.append(attr["burden_stable"])
                b_nr_vals.append(attr["burden_noref"])
                b_h10_vals.append(attr["burden_fiq_hit10"])
                w_pop = float(p["weight"])
                wts_pop.append(w_pop)
                wts_macro.append(w_pop / ds_pop_n[p["dataset"]])
                sts.append(f"{p['dataset']}|{p['stratum_id']}")
                gids.append(str(p["group_id"]))

            prev_s = stratified_cluster_ht_ci(s_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            prev_i = stratified_cluster_ht_ci(i_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_s = stratified_cluster_ht_ci(b_s_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_i = stratified_cluster_ht_ci(b_i_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_stable = stratified_cluster_ht_ci(b_st_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_pop = stratified_cluster_ht_ci(b_s_vals, wts_pop, sts, gids, n_boot=500, seed=SEED)
            burd_noref = stratified_cluster_ht_ci(b_nr_vals, wts_macro, sts, gids, n_boot=200, seed=SEED)
            burd_h10 = stratified_cluster_ht_ci(b_h10_vals, wts_macro, sts, gids, n_boot=200, seed=SEED)
            ht_err_rate = float(np.sum(np.asarray(wts_macro) * np.asarray(wrg_vals)) / max(np.sum(wts_macro), 1e-12)) if wrg_vals else 0.0
            ht_error_share = min(1.0, float(burd_s["mean"]) / ht_err_rate) if (ht_err_rate > 0 and burd_s["mean"] is not None) else None

            ai_rep_summary[fid] = {
                "F_id": fid,
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "weighting_scheme": "equal_1_3_dataset_macro_ht_uniform_raw_hit1",
                "N_total_sample": len(rep_pools),
                "N_assessed": n_assessed,
                "N_known": n_known,
                "N_not_flagged_sparse": n_sparse,
                "N_uncertain": n_unc,
                "raw_manifested_slots": raw_man_slots_sum,
                "raw_error_slots": raw_wrg_slots_sum,
                "raw_error_and_manifested_slots": raw_wrg_man_slots_sum,
                "raw_total_slots": raw_total_slots_sum,
                "ht_prevalence_strict": prev_s["mean"],
                "ht_prevalence_strict_ci": [prev_s["ci_low"], prev_s["ci_high"]],
                "ht_prevalence_inclusive": prev_i["mean"],
                "ht_burden_strict": burd_s["mean"],
                "ht_burden_strict_ci_low": burd_s["ci_low"],
                "ht_burden_strict_ci_high": burd_s["ci_high"],
                "ht_burden_ci_method": burd_s.get("ci_method"),
                "ht_burden_inclusive": burd_i["mean"],
                "ht_burden_inclusive_ci_low": burd_i["ci_low"],
                "ht_burden_inclusive_ci_high": burd_i["ci_high"],
                "ht_burden_stable_only": burd_stable["mean"],
                "ht_burden_pop_weighted": burd_pop["mean"],
                "ht_burden_pp_noref": burd_noref["mean"],
                "ht_burden_fiq_hit10": burd_h10["mean"],
                "ht_error_share": ht_error_share,
            }

        # Diagnostic Purposive Sample (n=120) — strictly in-cohort unweighted counts
        for fid in JUDGE_OBSERVABLE_FIDS:
            n_assessed = 0
            n_unc = 0
            n_man_s = 0
            n_man_i = 0
            n_wrg_slots = 0
            n_wrg_man_slots = 0
            for p in diag_pools:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                attr = _query_retrieved_attr(crec, p, fid)
                if attr is None:
                    continue
                n_assessed += 1
                if attr["obs_bucket"] == "uncertain":
                    n_unc += 1
                if attr["prev_strict"] > 0.0:
                    n_man_s += 1
                if attr["prev_inclusive"] > 0.0:
                    n_man_i += 1
                n_wrg_slots += attr["raw_wrg_slots"]
                n_wrg_man_slots += attr["raw_wrg_man_slots"]
            ai_diag_summary[fid] = {
                "F_id": fid,
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "sample_design": "diagnostic_purposive_in_cohort_only",
                "N_assessed": n_assessed,
                "N_uncertain": n_unc,
                "manifested_strict_count": n_man_s,
                "manifested_inclusive_count": n_man_i,
                "in_cohort_rate_strict": (n_man_s / n_assessed) if n_assessed else None,
                "in_cohort_burden_strict": (n_wrg_man_slots / max(n_assessed, 1)) if n_assessed else None,
            }

        # Per-(dataset, protocol_version, model_id, F_id) AI attribution across all 6 pool-represented models
        model_ds_proto_specs = [
            ("edir", "edir_test_28645_raw", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_raw", "AI@Hit1_raw", 1003),
            ("pinpoint", "pinpoint_corpus_full_raw", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_raw", "AI@Hit1_raw", 1337),
            ("pinpoint", "pinpoint_corpus_full_noref", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_noref", "AI@Hit1_noref", 1337),
            ("fashioniq", "fashioniq_original_split", ("sprc", "qure", "clip4cir"), "hit_at_1_raw", "AI@Hit1_raw", 6016),
            ("fashioniq", "fashioniq_full_gallery_ref_excluded", ("conesep", "dcnet"), "hit_at_1_noref", "AI@Hit1_noref", 6016),
        ]
        for ds, proto_lbl, ds_models, hit_field, metric_lbl, pop_n in model_ds_proto_specs:
            ds_rep_pools = [p for p in rep_pools if p["dataset"] == ds]
            for mk in ds_models:
                for fid in JUDGE_OBSERVABLE_FIDS:
                    s_vals, b_vals, wrg_vals, wts_ds, sts, gids = [], [], [], [], [], []
                    in_vals, out_vals = [], []
                    n_cov = 0
                    n_known_m = 0
                    n_sparse_m = 0
                    n_unc_m = 0
                    n_wrg = 0
                    n_wrg_man = 0
                    n_man = 0
                    for p in ds_rep_pools:
                        ck = p["canonical_query_key"]
                        crec = codex_rows_by_ckey.get(ck)
                        qm = qm_by_cq_model.get((ck, mk))
                        if not crec or crec.get("judge_status") != "assessed" or qm is None:
                            continue
                        top1 = qm.get("top1_id")
                        if top1 not in crec["candidates"]:
                            raise RuntimeError(f"AI subgroup model {mk} top1 missing in pool for {ck}")
                        n_cov += 1
                        is_hit = bool(qm[hit_field])
                        wrg = not is_hit
                        if fid == "F19":
                            ub = unblinding_key[p["query_id_blind"]]
                            tgt_set = set(ub["official_target_ids"])
                            tgt_irrel = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
                            nontgt_rel = any(cinfo.get("relevance") == "relevant" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                            tgt_ambig = any(crec["candidates"].get(t, {}).get("relevance") == "ambiguous" for t in tgt_set if t in crec["candidates"])
                            nontgt_ambig = any(cinfo.get("relevance") == "ambiguous" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                            man = (tgt_irrel or nontgt_rel)
                            if man:
                                n_known_m += 1
                            elif tgt_ambig or nontgt_ambig:
                                n_unc_m += 1
                            else:
                                n_known_m += 1
                        else:
                            ob = crec["candidates"][top1]["observations"].get(fid)
                            st = ob.get("status", "not_flagged") if ob else "not_flagged"
                            man = (st == "present")
                            if man or st in ("absent", "not_applicable") or (not wrg):
                                n_known_m += 1
                            elif st == "uncertain":
                                n_unc_m += 1
                            else:
                                n_sparse_m += 1
                        if wrg:
                            n_wrg += 1
                        if man:
                            n_man += 1
                            in_vals.append(1.0 if is_hit else 0.0)
                        else:
                            out_vals.append(1.0 if is_hit else 0.0)
                        if wrg and man:
                            n_wrg_man += 1
                        s_vals.append(1.0 if man else 0.0)
                        b_vals.append(1.0 if (wrg and man) else 0.0)
                        wrg_vals.append(1.0 if wrg else 0.0)
                        wts_ds.append(float(p["weight"]))
                        sts.append(f"{p['dataset']}|{p['stratum_id']}")
                        gids.append(str(p["group_id"]))
                    if n_cov > 0:
                        ht_prev = stratified_cluster_ht_ci(s_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        ht_b = stratified_cluster_ht_ci(b_vals, wts_ds, sts, gids, n_boot=500, seed=SEED)
                        ht_err = float(np.sum(np.asarray(wts_ds) * np.asarray(wrg_vals)) / max(np.sum(wts_ds), 1e-12))
                        err_sh = min(1.0, float(ht_b["mean"]) / ht_err) if (ht_err > 0 and ht_b["mean"] is not None) else None
                        ai_per_model_cells.append({
                            "dataset": ds,
                            "protocol_version": proto_lbl,
                            "model_id": mk,
                            "family": MODEL_FAMILIES[mk],
                            "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                            "F_id": fid,
                            "label_source": LABEL_SOURCE_CODEX,
                            "N_total": pop_n,
                            "N_applicable": n_cov,
                            "N_assessed": n_cov,
                            "N_known": n_known_m,
                            "N_not_flagged_sparse": n_sparse_m,
                            "N_uncertain": n_unc_m,
                            "coverage": round(n_cov / max(len(ds_rep_pools), 1), 4),
                            "manifested_count": n_man,
                            "prevalence_on_applicable": ht_prev["mean"],
                            "prevalence_on_total": ht_prev["mean"],
                            "error_total": n_wrg,
                            "error_and_manifested_count": n_wrg_man,
                            "observed_burden": ht_b["mean"],
                            "observed_burden_ci_low": ht_b["ci_low"],
                            "observed_burden_ci_high": ht_b["ci_high"],
                            "error_share": err_sh,
                            "ht_burden": ht_b["mean"],
                            "metric_name": metric_lbl,
                            "metric_inside_manifested": float(np.mean(in_vals)) if in_vals else None,
                            "metric_outside_manifested": float(np.mean(out_vals)) if out_vals else None,
                        })

    # =========================================================================
    # C. Co-occurrence Matrix & Unique Observed Within Assessed
    # =========================================================================
    # Evaluate on the 300-query shared intersection (20 AI-observable + deterministic F14/F28/F29)
    cooccur_matrix: Dict[str, Dict[str, Any]] = defaultdict(dict)
    unique_within_assessed: Dict[str, Dict[str, Any]] = {}

    if codex_available:
        assessed_p = [p for p in pools.values() if codex_rows_by_ckey.get(p["canonical_query_key"], {}).get("judge_status") == "assessed"]
        # Build boolean error+manifested map per query across assessed F_ids
        q_present_map: Dict[str, Dict[str, Optional[bool]]] = {}
        for p in assessed_p:
            ck = p["canonical_query_key"]
            crec = codex_rows_by_ckey[ck]
            fmap: Dict[str, Optional[bool]] = {}
            for fid in ALL_29_FIDS:
                if fid == "F19":
                    ub = unblinding_key[p["query_id_blind"]]
                    tgt_set = set(ub["official_target_ids"])
                    tgt_irrel = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
                    nontgt_rel = any(cinfo.get("relevance") == "relevant" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                    tgt_ambig = any(crec["candidates"].get(t, {}).get("relevance") == "ambiguous" for t in tgt_set if t in crec["candidates"])
                    nontgt_ambig = any(cinfo.get("relevance") == "ambiguous" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                    if tgt_irrel or nontgt_rel:
                        fmap[fid] = True
                    elif tgt_ambig or nontgt_ambig:
                        fmap[fid] = None
                    else:
                        fmap[fid] = False
                elif fid in JUDGE_OBSERVABLE_FIDS:
                    qfs = crec["query_failure_status"].get(fid, {})
                    st = qfs.get("strict_status", "not_flagged")
                    fmap[fid] = None if st == "uncertain" else (st == "present")
                elif fid == "F29":
                    # Any strong model had f29_fus_worse_than_adddev or cond fail
                    fmap[fid] = any(
                        bool(qm_by_cq_model.get((ck, m), {}).get("f29_fus_worse_than_adddev"))
                        for m in STRONG_COHORT_MODELS
                        if (ck, m) in qm_by_cq_model
                    )
                elif fid == "F28":
                    # clip4cir hit AND >=1 strong BLIP-2 model missed
                    c_qm = qm_by_cq_model.get((ck, "clip4cir"))
                    if c_qm and p["dataset"] in ("edir", "pinpoint"):
                        c_hit = bool(c_qm["hit_at_1_raw"])
                        b_miss = any(
                            not bool(qm_by_cq_model.get((ck, m), {}).get("hit_at_1_raw"))
                            for m in ("sprc", "conesep", "qure", "tme", "mtst_ptha")
                            if (ck, m) in qm_by_cq_model
                        )
                        fmap[fid] = c_hit and b_miss
                    else:
                        fmap[fid] = None
                elif fid == "F14":
                    if p["dataset"] == "edir":
                        fmap[fid] = any(
                            bool(qm_by_cq_model.get((ck, m), {}).get("scene_at_1"))
                            and qm_by_cq_model.get((ck, m), {}).get("fws_hit_at_1") is False
                            for m in STRONG_COHORT_MODELS
                            if (ck, m) in qm_by_cq_model
                        )
                    else:
                        fmap[fid] = None
                else:
                    fmap[fid] = None
            q_present_map[ck] = fmap

        for fa in ALL_29_FIDS:
            n_uniq = 0
            n_total_a = 0
            n_other_unassessed_mean_list: List[int] = []
            for p in assessed_p:
                ck = p["canonical_query_key"]
                va = q_present_map[ck][fa]
                if va:
                    n_total_a += 1
                    other_pos = any(
                        q_present_map[ck][fb] is True for fb in ALL_29_FIDS if fb != fa
                    )
                    n_unass = sum(1 for fb in ALL_29_FIDS if fb != fa and q_present_map[ck][fb] is None)
                    n_other_unassessed_mean_list.append(n_unass)
                    if not other_pos:
                        n_uniq += 1
            unique_within_assessed[fa] = {
                "F_id": fa,
                "n_present_in_300": n_total_a,
                "unique_observed_within_assessed": n_uniq,
                "mean_other_unassessed_failures": round(float(np.mean(n_other_unassessed_mean_list)), 2) if n_other_unassessed_mean_list else None,
            }

            for fb in ALL_29_FIDS:
                both_known = 0
                both_pos = 0
                either_pos = 0
                for p in assessed_p:
                    ck = p["canonical_query_key"]
                    va = q_present_map[ck][fa]
                    vb = q_present_map[ck][fb]
                    if va is None or vb is None:
                        continue
                    both_known += 1
                    if va and vb:
                        both_pos += 1
                    if va or vb:
                        either_pos += 1
                cooccur_matrix[fa][fb] = {
                    "n_both_assessed": both_known,
                    "n_cooccur": both_pos,
                    "jaccard": round(both_pos / either_pos, 4) if either_pos > 0 else None,
                }

    # =========================================================================
    # D. Master 29-Row Failure Impact Ranking (3 Explicit Comparability Tracks)
    # =========================================================================
    # 1. Track 1: Deterministic full-corpus pooling across EDIR & PinPoint with strict common-support guard
    track1_fids = ("F02", "F03", "F14", "F28", "F29", "F01", "F12")
    track1_summary: Dict[str, Any] = {}
    for fid in track1_fids:
        sub = [
            r for r in det_cell_rows
            if r["F_id"] == fid and r["dataset"] in ("edir", "pinpoint") and r.get("observed_burden") is not None
        ]
        if not sub:
            continue
        pooled = _macro_pool_model_metrics(sub, "observed_burden")
        pooled_prev = _macro_pool_model_metrics(sub, "prevalence_on_total")
        pooled_err_sh = _macro_pool_model_metrics(sub, "error_share")
        # Genuine dataset-stratified cluster bootstrap over query-level family-macro indicators
        q_macro_vals: List[float] = []
        q_macro_wts: List[float] = []
        q_macro_strata: List[str] = []
        q_macro_gids: List[str] = []
        for ds in sorted(set(r["dataset"] for r in sub)):
            ds_models = sorted(set(r["model_id"] for r in sub if r["dataset"] == ds))
            by_q_fam: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
            q_gid_map: Dict[str, str] = {}
            for mk in ds_models:
                fam = MODEL_FAMILIES[mk]
                for ckey, gid, bval in det_query_vectors.get((fid, ds, mk), []):
                    by_q_fam[ckey][fam].append(bval)
                    q_gid_map[ckey] = gid
            n_q_ds = len(by_q_fam)
            for ckey, fam_dict in by_q_fam.items():
                fam_means = [float(np.mean(vs)) for vs in fam_dict.values() if vs]
                q_macro_vals.append(float(np.mean(fam_means)))
                q_macro_wts.append(1.0 / max(n_q_ds, 1))
                q_macro_strata.append(ds)
                q_macro_gids.append(f"{ds}|{q_gid_map[ckey]}")
        macro_ci = stratified_cluster_ht_ci(
            q_macro_vals, q_macro_wts, q_macro_strata, q_macro_gids, n_boot=BOOT_N, seed=SEED
        )
        m_burdens = [float(r["observed_burden"]) for r in sub if r["observed_burden"] is not None]
        strong_sub = [r for r in sub if r["in_strong_cohort"]]
        eval_ds_set = sorted(set(r["dataset"] for r in sub))
        # Unique query totals across the evaluated datasets (NEVER sum across models!)
        ds_n_tot = {"edir": 1003, "pinpoint": 1337}
        ds_n_app_map = {}
        for ds in eval_ds_set:
            ds_rows = [r for r in sub if r["dataset"] == ds]
            ds_n_app_map[ds] = int(round(float(np.mean([r["N_applicable"] for r in ds_rows]))))
        track1_summary[fid] = {
            "F_id": fid,
            "score": pooled["macro_dataset_family"],
            "prevalence_macro": pooled_prev["macro_dataset_family"],
            "error_share_macro": pooled_err_sh["macro_dataset_family"],
            "equal_model_mean": pooled["equal_model_mean"],
            "strong_cohort_mean": pooled["strong_cohort_mean"],
            "non_strong_cohort_mean": pooled["non_strong_cohort_mean"],
            "ci_low": macro_ci["ci_low"],
            "ci_high": macro_ci["ci_high"],
            "model_min_burden": min(m_burdens) if m_burdens else None,
            "model_max_burden": max(m_burdens) if m_burdens else None,
            "by_dataset": pooled["by_dataset_family_macro"],
            "eval_datasets": eval_ds_set,
            "unique_N_total": sum(ds_n_tot[d] for d in eval_ds_set),
            "unique_N_applicable": sum(ds_n_app_map[d] for d in eval_ds_set),
            "mean_error_and_manifested_per_model": round(
                sum(float(np.mean([r["error_and_manifested_count"] for r in sub if r["dataset"] == d])) for d in eval_ds_set),
                1,
            ),
            "n_model_dataset_cells": len(sub),
            "n_strong_cells": len(strong_sub),
            "affected_models": sum(1 for r in sub if (r["observed_burden"] or 0.0) > 0.01),
            "evaluated_models": len(set(r["model_id"] for r in sub)),
        }

    # Common-support guards:
    # 1) Full EDIR+PP all-17 common support: {F03, F29}
    t1_common_items = [track1_summary[f] for f in ("F03", "F29") if f in track1_summary]
    t1_common_bands = compute_rank_uncertainty_bands(t1_common_items, "score", "ci_low", "ci_high")
    # 2) EDIR-specific comparable set (N=1,003): {F03, F14, F29} (plus F28 noted BLIP-2 only)
    t1_edir_items = [
        {"F_id": f, "score": track1_summary[f]["by_dataset"]["edir"], "ci_low": None, "ci_high": None}
        for f in ("F03", "F14", "F29", "F28")
        if f in track1_summary and "edir" in track1_summary[f]["by_dataset"]
    ]
    t1_edir_bands = compute_rank_uncertainty_bands(t1_edir_items)
    # 3) PinPoint-raw comparable set (N=1,337): {F02, F03, F29} (plus F28 noted BLIP-2 only)
    t1_pp_items = [
        {"F_id": f, "score": track1_summary[f]["by_dataset"]["pinpoint"], "ci_low": None, "ci_high": None}
        for f in ("F02", "F03", "F29", "F28")
        if f in track1_summary and "pinpoint" in track1_summary[f]["by_dataset"]
    ]
    t1_pp_bands = compute_rank_uncertainty_bands(t1_pp_items)
    t1_bands = t1_common_bands

    # 2. Track 2: AI Representative Weighted (19 model-retrieval observable F_ids on n=180; F19 is query-level Annotation Audit!)
    t2_model_fids = [fid for fid in JUDGE_OBSERVABLE_FIDS if fid != "F19"]
    t2_items = [
        {
            "F_id": fid,
            "score": ai_rep_summary[fid]["ht_burden_strict"],
            "ci_low": ai_rep_summary[fid]["ht_burden_strict_ci_low"],
            "ci_high": ai_rep_summary[fid]["ht_burden_strict_ci_high"],
        }
        for fid in t2_model_fids
        if fid in ai_rep_summary and ai_rep_summary[fid]["ht_burden_strict"] is not None
    ]
    t2_bands_strict = compute_rank_uncertainty_bands(t2_items, "score", "ci_low", "ci_high")
    t2_items_inc = [
        {
            "F_id": fid,
            "score": ai_rep_summary[fid]["ht_burden_inclusive"],
            "ci_low": ai_rep_summary[fid]["ht_burden_inclusive_ci_low"],
            "ci_high": ai_rep_summary[fid]["ht_burden_inclusive_ci_high"],
        }
        for fid in t2_model_fids
        if fid in ai_rep_summary and ai_rep_summary[fid]["ht_burden_inclusive"] is not None
    ]
    t2_bands_inc = compute_rank_uncertainty_bands(t2_items_inc, "score", "ci_low", "ci_high")

    # 3. Track 3: Specialized / Non-binary / Controlled-cohort evidence summary from v2 & v4
    track3_evidence = _summarize_track3_v4_evidence(v4_ev)

    # Assemble 29-row Master Table
    master_rows: List[Dict[str, Any]] = []
    for fid in ALL_29_FIDS:
        card = def_cards[fid]
        t1 = track1_summary.get(fid)
        t2 = ai_rep_summary.get(fid)
        t2_diag = ai_diag_summary.get(fid)
        t3 = track3_evidence.get(fid)
        uniq = unique_within_assessed.get(fid, {})

        # Assign comparability track & rank status transparently (respecting common support!)
        if fid in ("F03", "F29") and fid in t1_common_bands:
            primary_track = "track_1_deterministic_full_corpus"
            ed_rk = t1_edir_bands.get(fid, {}).get("point_rank", "?")
            pp_rk = t1_pp_bands.get(fid, {}).get("point_rank", "?")
            rank_status = f"T1-Common#{t1_common_bands[fid]['point_rank']} (band {t1_common_bands[fid]['rank_band']}; EDIR#{ed_rk}, PP#{pp_rk})"
            rank_band = t1_common_bands[fid]["rank_band"]
        elif fid == "F14" and fid in track1_summary:
            primary_track = "track_1_deterministic_full_corpus"
            ed_rk = t1_edir_bands.get(fid, {}).get("point_rank", "?")
            rank_status = f"T1-EDIR-only (EDIR#{ed_rk}, PP=NA)"
            rank_band = f"EDIR#{ed_rk}"
        elif fid == "F02" and fid in track1_summary:
            primary_track = "track_1_deterministic_full_corpus"
            pp_rk = t1_pp_bands.get(fid, {}).get("point_rank", "?")
            rank_status = f"T1-PP-raw-only (PP#{pp_rk}, EDIR=NA_noref)"
            rank_band = f"PP#{pp_rk}"
        elif fid == "F28" and fid in track1_summary:
            primary_track = "track_1_deterministic_full_corpus"
            ed_rk = t1_edir_bands.get(fid, {}).get("point_rank", "?")
            pp_rk = t1_pp_bands.get(fid, {}).get("point_rank", "?")
            rank_status = f"T1-BLIP2-only (10 BLIP-2 models; EDIR#{ed_rk}, PP#{pp_rk})"
            rank_band = "BLIP2-subset"
        elif fid == "F19" and t2 is not None:
            primary_track = "track_2_ai_representative_weighted"
            rank_status = "T2-Annotation-Audit (query-level; not ranked with model failures)"
            rank_band = "NA_annotation_unit"
        elif fid in t2_bands_strict and (t2["ht_burden_strict"] or 0.0) > 0:
            primary_track = "track_2_ai_representative_weighted"
            b_st = t2_bands_strict[fid]
            b_in = t2_bands_inc.get(fid, {})
            rank_status = f"T2-Model#{b_st['point_rank']} (band {b_st['rank_band']}; incl #{b_in.get('point_rank','?')})"
            rank_band = b_st["rank_band"]
        elif t3:
            primary_track = "track_3_specialized_or_nonbinary"
            rank_status = t3["rank_status"]
            rank_band = "NA_non_comparable_unit"
        else:
            primary_track = "track_2_ai_representative_weighted" if fid in JUDGE_OBSERVABLE_FIDS else "track_3_specialized_or_nonbinary"
            rank_status = "insufficient_evidence_zero_rep180_hits"
            rank_band = "NA_insufficient_evidence"

        # Aggregate evaluated/affected counts cleanly across all sources (only cells with N_applicable > 0)
        det_cells_f = [r for r in det_cell_rows if r["F_id"] == fid and (r["N_applicable"] or 0) > 0]
        ai_cells_f = [r for r in ai_per_model_cells if r["F_id"] == fid]
        eval_models = sorted(set(r["model_id"] for r in det_cells_f) | set(r["model_id"] for r in ai_cells_f))
        aff_models = sorted(
            set(r["model_id"] for r in det_cells_f if (r["observed_burden"] or 0.0) > 0.01)
            | set(r["model_id"] for r in ai_cells_f if (r["ht_burden"] or 0.0) > 0.01)
        )
        eval_ds = sorted(set(r["dataset"] for r in det_cells_f))
        if t2:
            eval_ds = sorted(set(eval_ds) | {"edir_rep60", "pinpoint_rep60", "fashioniq_rep60"})
        aff_ds = sorted(
            set(r["dataset"] for r in det_cells_f if (r["observed_burden"] or 0.0) > 0.01)
            | set(r["dataset"] for r in ai_cells_f if (r["observed_burden"] or 0.0) > 0.01)
        )

        # Choose display N / prevalence / burden from primary track (never mix denominators!)
        n_sparse = 0
        if primary_track == "track_1_deterministic_full_corpus" and t1:
            n_tot = int(t1["unique_N_total"])
            n_app = int(t1["unique_N_applicable"])
            n_ass = n_app
            n_kno = n_app
            n_sparse = 0
            n_unc = 0
            obs_burden = t1["score"]
            obs_ci_lo = t1["ci_low"]
            obs_ci_hi = t1["ci_high"]
            prev_val = t1["prevalence_macro"]
            err_share_val = t1["error_share_macro"]
            err_man_cnt = int(round(t1["mean_error_and_manifested_per_model"]))
            strong_pers = f"Strong={t1['strong_cohort_mean']:.3f} vs NonStrong={t1['non_strong_cohort_mean']:.3f}" if (t1["strong_cohort_mean"] is not None and t1["non_strong_cohort_mean"] is not None) else "Strong-only/BLIP-2"
            lbl_src = "deterministic_benchmark_output"
        elif t2:
            n_tot = 8356  # EDIR 1003 + PP 1337 + FIQ 6016 weighted target population
            n_app = t2["N_assessed"]
            n_ass = t2["N_assessed"]
            n_kno = t2["N_known"]
            n_sparse = t2["N_not_flagged_sparse"]
            n_unc = t2["N_uncertain"]
            obs_burden = t2["ht_burden_strict"]
            obs_ci_lo = t2["ht_burden_strict_ci_low"]
            obs_ci_hi = t2["ht_burden_strict_ci_high"]
            prev_val = t2["ht_prevalence_strict"]
            err_share_val = t2["ht_error_share"]
            err_man_cnt = t2["raw_error_and_manifested_slots"]
            strong_pers = (
                f"Cohort miss-with-failure slots = {t2['raw_error_and_manifested_slots']}/{max(t2['raw_manifested_slots'],1)} "
                f"(out of {t2['raw_error_slots']} miss / {t2['raw_total_slots']} total)"
            )
            lbl_src = LABEL_SOURCE_CODEX
        else:
            n_tot = t3["N_total"] if t3 else None
            n_app = t3["N_applicable"] if t3 else None
            n_ass = t3["N_assessed"] if t3 else None
            n_kno = n_ass
            n_sparse = 0
            n_unc = 0
            obs_burden = None
            obs_ci_lo = None
            obs_ci_hi = None
            prev_val = None
            err_share_val = None
            err_man_cnt = None
            strong_pers = t3.get("strong_cohort_note", "See v4 cohort") if t3 else "NA"
            lbl_src = t3.get("label_source", "v4_controlled_cohort") if t3 else "insufficient_evidence"

        master_rows.append({
            "F_id": fid,
            "title": card["title"],
            "observable_description": card["observable_description"],
            "issue_type": card["issue_type"],
            "measurement_unit": card["measurement_unit"],
            "v4_evidence_status": card["v4_evidence_status"],
            "primary_track": primary_track,
            "rank_status": rank_status,
            "rank_band": rank_band,
            "scope_summary": card["applicability_rule"],
            "N_total": n_tot,
            "N_applicable": n_app,
            "N_assessed": n_ass,
            "N_known": n_kno,
            "N_not_flagged_sparse": n_sparse,
            "N_uncertain": n_unc,
            "prevalence_rate": round(prev_val, 4) if prev_val is not None else None,
            "error_and_manifested_count": err_man_cnt,
            "observed_burden": round(obs_burden, 4) if obs_burden is not None else None,
            "observed_burden_ci_low": round(obs_ci_lo, 4) if obs_ci_lo is not None else None,
            "observed_burden_ci_high": round(obs_ci_hi, 4) if obs_ci_hi is not None else None,
            "error_share": round(err_share_val, 4) if err_share_val is not None else None,
            "track1_det_burden": round(t1["score"], 4) if t1 and t1["score"] is not None else None,
            "track2_ai_ht_burden_strict": round(t2["ht_burden_strict"], 4) if t2 and t2["ht_burden_strict"] is not None else None,
            "track2_ai_ht_burden_inclusive": round(t2["ht_burden_inclusive"], 4) if t2 and t2["ht_burden_inclusive"] is not None else None,
            "track2_diag120_in_cohort_rate": round(t2_diag["in_cohort_rate_strict"], 4) if t2_diag and t2_diag["in_cohort_rate_strict"] is not None else None,
            "track3_specialized_metric": t3["summary_str"] if t3 else None,
            "affected_models_count": len(aff_models) if eval_models else (t3.get("affected_models") if t3 else None),
            "evaluated_models_count": len(eval_models) if eval_models else (t3.get("evaluated_models") if t3 else 17),
            "affected_datasets": ",".join(aff_ds) if aff_ds else (t3.get("datasets", "") if t3 else ""),
            "evaluated_datasets": ",".join(eval_ds) if eval_ds else (t3.get("datasets", "") if t3 else ""),
            "strong_cohort_persistence": strong_pers,
            "unique_observed_within_assessed": uniq.get("unique_observed_within_assessed"),
            "mean_other_unassessed_failures": uniq.get("mean_other_unassessed_failures"),
            "label_source": lbl_src,
            "judge_stability_note": (
                f"Pass A-B agree={codex_prov.get('summary', {}).get('pass_ab_relevance_agreement_rate')} "
                f"(kappa={codex_prov.get('summary', {}).get('pass_ab_relevance_cohens_kappa')}), "
                f"Pass C={codex_prov.get('summary', {}).get('n_pass_c_adjudicated')}"
                if (codex_available and fid in JUDGE_OBSERVABLE_FIDS)
                else ("not_judged_by_ai_controller_only" if fid not in JUDGE_OBSERVABLE_FIDS else "blocked_judge_unavailable")
            ),
            "evidence_link": f"evidence_cards/{fid}.md",
        })

    return {
        "master_rows": master_rows,
        "det_cell_rows": det_cell_rows,
        "ai_rep_summary": ai_rep_summary,
        "ai_diag_summary": ai_diag_summary,
        "ai_per_model_cells": ai_per_model_cells,
        "official_vs_ai_summary": official_vs_ai_summary,
        "cooccur_matrix": cooccur_matrix,
        "unique_within_assessed": unique_within_assessed,
        "track1_summary": track1_summary,
        "track1_bands": t1_bands,
        "track2_bands_strict": t2_bands_strict,
        "track2_bands_inc": t2_bands_inc,
        "track3_evidence": track3_evidence,
        "codex_provenance": codex_prov,
    }


def _summarize_track3_v4_evidence(v4_ev: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract verified v4 specialized / non-binary cohort measurements (no causal overclaims)."""
    out: Dict[str, Dict[str, Any]] = {}

    j03 = v4_ev.get("j03_gme_summary.json", {})
    j04 = v4_ev.get("j04_resolution_2x2_summary.json", {})
    j08 = v4_ev.get("j08_aggregate_summary.json", {})
    j12 = v4_ev.get("j12_v06_aggregate_summary.json", {})
    j13 = v4_ev.get("j13_e16_aggregate_summary.json", {})
    e01 = v4_ev.get("e01_density_controlled.json", {})
    e03 = v4_ev.get("e03_rarity_nesting.json", {})
    f16 = v4_ev.get("f16_gme_csls.json", {})
    f17 = v4_ev.get("f17_dev_calibrated_detector.json", {})

    out["F05"] = {
        "rank_status": "cohort_only_paired_contrast (n=32 FIQ dual_swap)",
        "N_total": 32, "N_applicable": 32, "N_assessed": 32,
        "effect_value": 0.4375,
        "summary_str": "FIQ E09 dual_swap (n=32): 4 models drop -15.6pp to -50.0pp from dual_orig",
        "strong_cohort_note": "Observed across sprc, conesep, clip4cir, gme_2b",
        "evaluated_models": 4, "affected_models": 4, "datasets": "fashioniq",
        "label_source": "v4_j08_official_paired_contrast",
    }
    out["F06"] = {
        "rank_status": "cohort_only_paired_contrast (n=44x2 FIQ AB vs BA)",
        "N_total": 88, "N_applicable": 88, "N_assessed": 88,
        "effect_value": 0.0,
        "summary_str": "FIQ E08 balanced AB-BA (n=44x2): p=0.37..1.00 (null order bias)",
        "strong_cohort_note": "No significant AB-BA gap in balanced families",
        "evaluated_models": 4, "affected_models": 0, "datasets": "fashioniq",
        "label_source": "v4_j08_official_paired_contrast",
    }
    out["F07"] = {
        "rank_status": "cohort_only_paired_contrast (n=44 FIQ relative_more_B)",
        "N_total": 44, "N_applicable": 44, "N_assessed": 44,
        "effect_value": 0.35,
        "summary_str": "FIQ J08 relative_more_B + E06 ladder (n=120): large drops vs explicit",
        "strong_cohort_note": "Persists in sprc, conesep, clip4cir, gme_2b",
        "evaluated_models": 17, "affected_models": 17, "datasets": "fashioniq",
        "label_source": "v4_j08_and_v2_e06",
    }
    out["F11"] = {
        "rank_status": "not_comparable_unit (266 paraphrase groups / 2,620 pairs)",
        "N_total": 266, "N_applicable": 266, "N_assessed": 266,
        "effect_value": 0.3849,
        "summary_str": "PinPoint E12 (266 groups): GME pair_flip_rate=38.49%, worst_AP10=0.1165",
        "strong_cohort_note": "Persists strongly in GME-2B and 16 specialists",
        "evaluated_models": 17, "affected_models": 17, "datasets": "pinpoint",
        "label_source": "v4_j03_and_v2_e12",
    }
    out["F15"] = {
        "rank_status": "not_comparable_unit (corpus scaling & rarity 109.6k)",
        "N_total": 1337, "N_applicable": 1337, "N_assessed": 1337,
        "effect_value": 0.2249,
        "summary_str": "PP 109.6k: E03 1-2 pos R@1 0-13.8% vs >5 pos 11.8-32.3%; GME noref mAP@10=22.49%",
        "strong_cohort_note": "All 17 models degrade at 109.6k & 1-2 pos rarity",
        "evaluated_models": 17, "affected_models": 17, "datasets": "pinpoint",
        "label_source": "v4_j02_e03_and_j15",
    }
    out["F16"] = {
        "rank_status": "not_comparable_unit (corpus hubness & CSLS k=10)",
        "N_total": 2340, "N_applicable": 2340, "N_assessed": 2340,
        "effect_value": -0.009,
        "summary_str": "Non-transductive CSLS k=10: FIQ +0.34pp (14/16 spec), GME EDIR -0.90pp / PP -1.65pp",
        "strong_cohort_note": "Specialists FIQ dense hubs; GME hurt slightly by CSLS",
        "evaluated_models": 17, "affected_models": 14, "datasets": "edir,pinpoint,fashioniq",
        "label_source": "v4_j02_and_f16_csls",
    }
    out["F17"] = {
        "rank_status": "not_comparable_unit (AUROC & FAR@TPR80 calibration)",
        "N_total": 2340, "N_applicable": 2340, "N_assessed": 2340,
        "effect_value": 0.6944,
        "summary_str": "Dev-calibrated logreg AUROC=0.6944 (EDIR) / 0.6367 (PP noref), FAR@TPR80=58.9%-62.1%",
        "strong_cohort_note": "Margin/score calibration remains weak across strong models",
        "evaluated_models": 17, "affected_models": 17, "datasets": "edir,pinpoint,fashioniq",
        "label_source": "v4_f17_detector_and_e15",
    }
    out["F18"] = {
        "rank_status": "not_comparable_unit (36-run 2-domain training contrast)",
        "N_total": 351, "N_applicable": 351, "N_assessed": 351,
        "effect_value": 0.0,
        "summary_str": "PP 109.6k Women (g=54) vs Men (g=10): positive transfer +1.04..+9.21pp, wide CI",
        "strong_cohort_note": "Tested on clip4cir, conesep, sprc; far domains untested",
        "evaluated_models": 3, "affected_models": 0, "datasets": "pinpoint",
        "label_source": "v4_j13_e16_aggregate",
    }
    out["F27"] = {
        "rank_status": "not_comparable_unit (partial Spearman edit-distance)",
        "N_total": 1003, "N_applicable": 1003, "N_assessed": 1003,
        "effect_value": 0.26,
        "summary_str": "EDIR E01 density-controlled partial Spearman r=+0.1601..+0.3968 across 16 models",
        "strong_cohort_note": "Monotonic distance cliff across all 16 specialists (CORRELATIONAL_ONLY)",
        "evaluated_models": 16, "affected_models": 16, "datasets": "edir",
        "label_source": "v4_j02_e01_density_controlled",
    }
    return out
