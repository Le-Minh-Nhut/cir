"""Deterministic statistical measurement, survey weighting, overlap, and 29-row ranking engine."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    LABEL_SOURCE_CODEX,
    SEED,
    V2_ARTIFACT_ROOT,
    V3_ARTIFACT_ROOT,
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
    tie_tol: float = 1e-12,
) -> Dict[str, Dict[str, Any]]:
    """Assign tie-aware competition point ranks (never breaking ties by F_id) and overlap-based uncertainty bands."""
    valid = [it for it in items if it.get(score_key) is not None]
    ordered = sorted(valid, key=lambda x: (-float(x[score_key]), str(x["F_id"])))
    scores = [float(it[score_key]) for it in ordered]
    out: Dict[str, Dict[str, Any]] = {}
    for it, sc in zip(ordered, scores):
        fid = it["F_id"]
        # Standard competition rank: 1 + count(strictly greater unrounded scores)
        comp_rank = 1 + sum(1 for os_v in scores if os_v > sc + tie_tol)
        tie_group = sum(1 for os_v in scores if abs(os_v - sc) <= tie_tol)
        lo = it.get(low_key)
        hi = it.get(high_key)
        lo_f = float(lo) if lo is not None else sc
        hi_f = float(hi) if hi is not None else sc
        strictly_better = 0
        strictly_worse = 0
        for other in ordered:
            if other["F_id"] == fid:
                continue
            olo = float(other[low_key]) if other.get(low_key) is not None else float(other[score_key])
            ohi = float(other[high_key]) if other.get(high_key) is not None else float(other[score_key])
            if olo > hi_f + tie_tol:
                strictly_better += 1
            elif ohi < lo_f - tie_tol:
                strictly_worse += 1
        min_r = strictly_better + 1
        max_r = len(ordered) - strictly_worse
        out[fid] = {
            "point_rank": comp_rank,
            "is_tied": tie_group > 1,
            "tie_group_size": tie_group,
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


def _sha256_file_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_v4_evidence_exports(
    v4_ev_dir: Optional[Path] = None,
    v3_root: Optional[Path] = None,
    v2_root: Optional[Path] = None,
) -> Dict[str, Any]:
    ev_dir = v4_ev_dir if v4_ev_dir is not None else (V4_DOCS_ROOT / "evidence_export")
    v3_r = v3_root if v3_root is not None else V3_ARTIFACT_ROOT
    v2_r = v2_root if v2_root is not None else V2_ARTIFACT_ROOT
    out: Dict[str, Any] = {}
    meta: Dict[str, Dict[str, str]] = {}
    for name in (
        "j03_gme_summary.json",
        "j04_resolution_2x2_summary.json",
        "j05_fusion_decomp_summary.json",
        "j06_aggregate_summary.json",
        "j07_probes_summary.json",
        "j08_aggregate_summary.json",
        "j12_v06_aggregate_summary.json",
        "j13_domain_lock.json",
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
            meta[name] = {"path": str(p), "sha256": _sha256_file_short(p)}

    # Supplementary verified v3 GME PinPoint corpus_full summary (for F15 mAP@10/R@1)
    v3_pp = v3_r / "v07_gme_pinpoint_full" / "v07_gme_pinpoint_full_summary.json"
    if v3_pp.is_file():
        out["v3_gme_pinpoint_full_summary.json"] = json.loads(v3_pp.read_text(encoding="utf-8"))
        meta["v3_gme_pinpoint_full_summary.json"] = {"path": str(v3_pp), "sha256": _sha256_file_short(v3_pp)}

    # Supplementary verified v2 specialist summaries (e14 hubness CSLS, e12 paraphrase, e06 brightness ladder)
    v2_models_dir = v2_r / "models"
    if v2_models_dir.is_dir():
        e14_by_ds: Dict[str, Dict[str, Any]] = {}
        for ds in ("edir", "pinpoint", "fashioniq"):
            ds_d = v2_models_dir / ds
            if ds_d.is_dir():
                m_map: Dict[str, Any] = {}
                for mdir in sorted(ds_d.iterdir()):
                    fp = mdir / "e14_v2.json"
                    if fp.is_file():
                        m_map[mdir.name] = json.loads(fp.read_text(encoding="utf-8"))
                if m_map:
                    e14_by_ds[ds] = m_map
        if e14_by_ds:
            out["v2_e14_specialists"] = e14_by_ds
            meta["v2_e14_specialists"] = {"path": str(v2_models_dir), "sha256": "multi_file_v2_e14"}

        pp_e12: Dict[str, Any] = {}
        pp_dir = v2_models_dir / "pinpoint"
        if pp_dir.is_dir():
            for mdir in sorted(pp_dir.iterdir()):
                fp = mdir / "e12_v2.json"
                if fp.is_file():
                    pp_e12[mdir.name] = json.loads(fp.read_text(encoding="utf-8"))
        if pp_e12:
            out["v2_e12_pinpoint_specialists"] = pp_e12
            meta["v2_e12_pinpoint_specialists"] = {"path": str(pp_dir), "sha256": "multi_file_v2_e12"}

        fiq_e06: Dict[str, Any] = {}
        fiq_dir = v2_models_dir / "fashioniq"
        if fiq_dir.is_dir():
            for mdir in sorted(fiq_dir.iterdir()):
                fp = mdir / "e06_v2.json"
                if fp.is_file():
                    fiq_e06[mdir.name] = json.loads(fp.read_text(encoding="utf-8"))
        if fiq_e06:
            out["v2_e06_fiq_specialists"] = fiq_e06
            meta["v2_e06_fiq_specialists"] = {"path": str(fiq_dir), "sha256": "multi_file_v2_e06"}

        pp_e03: Dict[str, Any] = {}
        if pp_dir.is_dir():
            for mdir in sorted(pp_dir.iterdir()):
                fp = mdir / "e03_v2.json"
                if fp.is_file():
                    pp_e03[mdir.name] = json.loads(fp.read_text(encoding="utf-8"))
        if pp_e03:
            out["v2_e03_pinpoint_specialists"] = pp_e03
            meta["v2_e03_pinpoint_specialists"] = {"path": str(pp_dir), "sha256": "multi_file_v2_e03"}

    if meta:
        out["_source_meta"] = meta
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

        def _slot_obs_tuple(
            crec: Dict[str, Any],
            cand_id: Optional[str],
            fid: str,
            wrg: bool,
        ) -> Optional[Dict[str, Any]]:
            """Evaluate one atomic (query, model, F_id) slot, strictly separating manifestation M from error E."""
            if cand_id is None or cand_id not in crec["candidates"]:
                return None
            ann_mode = str(crec.get("annotation_mode", "sparse_v1"))
            ob = crec["candidates"][cand_id]["observations"].get(fid)
            if ob is None:
                st = "missing_label" if ann_mode.startswith("dense") else "not_flagged"
                inc_st = st
                rec_mode = ""
            else:
                st = ob.get("status", "missing_label" if ann_mode.startswith("dense") else "not_flagged")
                inc_st = ob.get("inclusive_status", st)
                rec_mode = ob.get("reconciliation", "")

            # Pure manifestation indicators (INDEPENDENT of hit/miss!)
            p_s = 1.0 if st == "present" else 0.0
            p_exp_i = 1.0 if (st == "present" or st == "uncertain" or inc_st == "present") else 0.0
            p_upper = 0.0 if st in ("absent", "not_applicable") else 1.0
            is_app_resolved = st in ("present", "absent")
            is_resolved_neg = st in ("absent", "not_applicable")

            if st == "present":
                label_bucket = "present"
            elif st == "absent":
                label_bucket = "absent"
            elif st == "not_applicable":
                label_bucket = "not_applicable"
            elif st == "uncertain" or inc_st == "present":
                label_bucket = "uncertain"
            elif st == "not_flagged":
                label_bucket = "not_flagged_sparse"
            else:
                label_bucket = "missing_label"

            if not wrg:
                # Hit: burden E*M is guaranteed 0, while manifestation M remains faithful to AI label!
                return {
                    "label_status": st,
                    "label_bucket": label_bucket,
                    "is_applicable_resolved": is_app_resolved,
                    "is_resolved_negative": is_resolved_neg,
                    "prev_s": p_s,
                    "prev_exp_i": p_exp_i,
                    "prev_upper": p_upper,
                    "bur_s": 0.0,
                    "bur_exp_i": 0.0,
                    "bur_upper": 0.0,
                    "bur_stable": 0.0,
                    "slot_bucket": "known",
                    "raw_man": p_s > 0.0,
                    "raw_wrg": False,
                    "raw_wrg_man": False,
                }

            if st == "present":
                slot_bucket = "known"
                b_s, b_ei, b_up = 1.0, 1.0, 1.0
                b_st = 1.0 if rec_mode == "stable_agree" else 0.0
            elif st in ("absent", "not_applicable"):
                slot_bucket = "known"
                b_s, b_ei, b_up, b_st = 0.0, 0.0, 0.0, 0.0
            elif st == "uncertain" or inc_st == "present":
                slot_bucket = "uncertain"
                b_s, b_ei, b_up, b_st = 0.0, 1.0, 1.0, 0.0
            elif st == "not_flagged":
                slot_bucket = "not_flagged_sparse"
                b_s, b_ei, b_up, b_st = 0.0, 0.0, 1.0, 0.0
            else:
                slot_bucket = "missing_label"
                b_s, b_ei, b_up, b_st = 0.0, 0.0, 1.0, 0.0

            return {
                "label_status": st,
                "label_bucket": label_bucket,
                "is_applicable_resolved": is_app_resolved,
                "is_resolved_negative": is_resolved_neg,
                "prev_s": p_s,
                "prev_exp_i": p_exp_i,
                "prev_upper": p_upper,
                "bur_s": b_s,
                "bur_exp_i": b_ei,
                "bur_upper": b_up,
                "bur_stable": b_st,
                "slot_bucket": slot_bucket,
                "raw_man": p_s > 0.0,
                "raw_wrg": True,
                "raw_wrg_man": b_s > 0.0,
            }

        def _query_retrieved_attr(
            crec: Dict[str, Any],
            p: Dict[str, Any],
            fid: str,
        ) -> Optional[Dict[str, Any]]:
            """Compute Track 2 attribution at exact query-model-failure slot granularity (and query-level for F19)."""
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
            wrg_h10_rate = float(np.mean([0.0 if _model_is_hit_sensitivity_fiq_hit10(qm_by_cq_model[(ck, mk)], ds) else 1.0 for mk in cohort]))
            raw_wrg_slots = sum(1 for w in wrg_flags if w)

            # Protocol-matched noref miss rates using top1_id_noref (never borrowing raw top1!)
            wrg_nr_cov: List[bool] = []
            noref_missing_cands = 0
            for mk in cohort:
                qm = qm_by_cq_model[(ck, mk)]
                cand_nr = qm.get("top1_id_noref") if ds == "pinpoint" else qm.get("top1_id")
                if cand_nr is not None and cand_nr in crec["candidates"]:
                    wrg_nr_cov.append(not _model_is_hit_sensitivity_noref(qm, ds))
                elif ds == "pinpoint":
                    noref_missing_cands += 1
            wrg_noref_rate = float(np.mean([1.0 if w else 0.0 for w in wrg_nr_cov])) if wrg_nr_cov else None

            if fid == "F19":
                # Strict unblinded qrel conflict ONLY (official target irrelevant OR non-target candidate relevant).
                # Multiple official positives rated relevant do NOT count as annotation noise!
                ub = unblinding_key[p["query_id_blind"]]
                tgt_set = set(ub["official_target_ids"])
                unc_rels = ("ambiguous", "insufficient_visual_evidence")
                tgt_irrel = any(
                    crec["candidates"].get(t, {}).get("relevance") == "irrelevant"
                    for t in tgt_set if t in crec["candidates"]
                )
                nontgt_rel = any(
                    cinfo.get("relevance") == "relevant"
                    for cid, cinfo in crec["candidates"].items() if cid not in tgt_set
                )
                tgt_ambig = any(
                    crec["candidates"].get(t, {}).get("relevance") in unc_rels
                    for t in tgt_set if t in crec["candidates"]
                )
                nontgt_ambig = any(
                    cinfo.get("relevance") in unc_rels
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
                    "prev_explicit_inc": prev_i,
                    "prev_inclusive": prev_i,
                    "app_known_rate": 0.0 if is_unc else 1.0,
                    "wrg_rate": wrg_rate,
                    "burden_strict": wrg_rate * prev_s,
                    "burden_explicit_inc": wrg_rate * prev_i,
                    "burden_inclusive": wrg_rate * prev_i,
                    "burden_stable": wrg_rate * prev_st,
                    "burden_noref": (wrg_noref_rate * prev_s) if wrg_noref_rate is not None else None,
                    "burden_fiq_hit10": wrg_h10_rate * prev_s,
                    "slot_buckets": ["uncertain" if is_unc else "known"],
                    "label_buckets": ["present" if prev_s > 0.0 else ("uncertain" if is_unc else "absent")],
                    "noref_missing_cands": noref_missing_cands,
                    "raw_man_slots": len(cohort) if prev_s > 0.0 else 0,
                    "raw_wrg_slots": raw_wrg_slots,
                    "raw_wrg_man_slots": raw_wrg_slots if prev_s > 0.0 else 0,
                    "raw_total_slots": len(cohort),
                    "raw_flagged_query": 1 if prev_s > 0.0 else 0,
                    "raw_wrg_man_query": 1 if (prev_s > 0.0 and raw_wrg_slots > 0) else 0,
                }

            # Model-retrieved top1 attribution over the fixed dataset cohort (slot-level granularity)
            cov_prev_s, cov_prev_ei, cov_prev_up, cov_app_kno = [], [], [], []
            cov_bur_s, cov_bur_ei, cov_bur_up, cov_bur_st = [], [], [], []
            cov_bur_noref, cov_bur_h10 = [], []
            slot_buckets: List[str] = []
            label_buckets: List[str] = []
            for mk, wrg in zip(cohort, wrg_flags):
                qm = qm_by_cq_model[(ck, mk)]
                res_s = _slot_obs_tuple(crec, qm.get("top1_id"), fid, wrg)
                assert res_s is not None
                cov_prev_s.append(res_s["prev_s"])
                cov_prev_ei.append(res_s["prev_exp_i"])
                cov_prev_up.append(res_s["prev_upper"])
                cov_app_kno.append(1.0 if res_s["is_applicable_resolved"] else 0.0)
                cov_bur_s.append(res_s["bur_s"])
                cov_bur_ei.append(res_s["bur_exp_i"])
                cov_bur_up.append(res_s["bur_upper"])
                cov_bur_st.append(res_s["bur_stable"])
                slot_buckets.append(res_s["slot_bucket"])
                label_buckets.append(res_s["label_bucket"])

                wrg_h10 = not _model_is_hit_sensitivity_fiq_hit10(qm, ds)
                cov_bur_h10.append(1.0 if (wrg_h10 and res_s["prev_s"] > 0.0) else 0.0)

                # Protocol-matched noref candidate strictly via top1_id_noref on PinPoint (never raw top1!)
                cand_nr = qm.get("top1_id_noref") if ds == "pinpoint" else qm.get("top1_id")
                wrg_nr = not _model_is_hit_sensitivity_noref(qm, ds)
                res_nr = _slot_obs_tuple(crec, cand_nr, fid, wrg_nr)
                if res_nr is not None:
                    cov_bur_noref.append(res_nr["bur_s"])

            n_man_q_slots = sum(1 for x in cov_prev_s if x > 0.0)
            n_wrg_man_q_slots = sum(1 for x in cov_bur_s if x > 0.0)
            return {
                "prev_strict": float(np.mean(cov_prev_s)),
                "prev_explicit_inc": float(np.mean(cov_prev_ei)),
                "prev_inclusive": float(np.mean(cov_prev_up)),
                "app_known_rate": float(np.mean(cov_app_kno)),
                "wrg_rate": wrg_rate,
                "burden_strict": float(np.mean(cov_bur_s)),
                "burden_explicit_inc": float(np.mean(cov_bur_ei)),
                "burden_inclusive": float(np.mean(cov_bur_up)),
                "burden_stable": float(np.mean(cov_bur_st)),
                "burden_noref": float(np.mean(cov_bur_noref)) if cov_bur_noref else None,
                "burden_fiq_hit10": float(np.mean(cov_bur_h10)),
                "slot_buckets": slot_buckets,
                "label_buckets": label_buckets,
                "noref_missing_cands": noref_missing_cands,
                "raw_man_slots": n_man_q_slots,
                "raw_wrg_slots": raw_wrg_slots,
                "raw_wrg_man_slots": n_wrg_man_q_slots,
                "raw_total_slots": len(cohort),
                "raw_flagged_query": 1 if n_man_q_slots > 0 else 0,
                "raw_wrg_man_query": 1 if n_wrg_man_q_slots > 0 else 0,
            }

        # Representative Probability Sample (n=180): Equal 1/3 dataset macro HT + slot-level accounting & missingness bounds
        rep_ann_modes = {
            str(codex_rows_by_ckey.get(p["canonical_query_key"], {}).get("annotation_mode", "sparse_v1"))
            for p in rep_pools
            if p["canonical_query_key"] in codex_rows_by_ckey
        }
        rep_annotation_mode = sorted(rep_ann_modes)[0] if len(rep_ann_modes) == 1 else ("mixed:" + ",".join(sorted(rep_ann_modes)))
        for fid in JUDGE_OBSERVABLE_FIDS:
            s_vals, ei_prev_vals, up_prev_vals, app_kno_vals, wrg_vals = [], [], [], [], []
            b_s_vals, b_ei_vals, b_up_vals, b_st_vals = [], [], [], []
            b_nr_vals, nr_wts, nr_sts, nr_gids = [], [], [], []
            pp_raw_vals, pp_raw_wts, pp_raw_sts, pp_raw_gids = [], [], [], []
            pp_nr_vals, pp_nr_wts, pp_nr_sts, pp_nr_gids = [], [], [], []
            b_h10_vals = []
            wts_macro, wts_pop, sts, gids = [], [], [], []
            n_assessed_units = 0
            n_known_units = 0
            n_sparse_units = 0
            n_unc_units = 0
            n_missing_lbl_units = 0
            lbl_counts: Counter = Counter()
            n_noref_missing_slots = 0
            raw_man_slots_sum = 0
            raw_wrg_slots_sum = 0
            raw_wrg_man_slots_sum = 0
            raw_total_slots_sum = 0
            raw_flagged_queries_sum = 0
            raw_wrg_man_queries_sum = 0
            for p in rep_pools:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                attr = _query_retrieved_attr(crec, p, fid)
                if attr is None:
                    continue
                for bkt in attr["slot_buckets"]:
                    n_assessed_units += 1
                    if bkt == "known":
                        n_known_units += 1
                    elif bkt == "uncertain":
                        n_unc_units += 1
                    elif bkt == "missing_label":
                        n_missing_lbl_units += 1
                    else:
                        n_sparse_units += 1
                for lb in attr["label_buckets"]:
                    lbl_counts[lb] += 1
                n_noref_missing_slots += attr["noref_missing_cands"]
                raw_man_slots_sum += attr["raw_man_slots"]
                raw_wrg_slots_sum += attr["raw_wrg_slots"]
                raw_wrg_man_slots_sum += attr["raw_wrg_man_slots"]
                raw_total_slots_sum += attr["raw_total_slots"]
                raw_flagged_queries_sum += attr["raw_flagged_query"]
                raw_wrg_man_queries_sum += attr["raw_wrg_man_query"]
                s_vals.append(attr["prev_strict"])
                ei_prev_vals.append(attr["prev_explicit_inc"])
                up_prev_vals.append(attr["prev_inclusive"])
                app_kno_vals.append(attr["app_known_rate"])
                wrg_vals.append(attr["wrg_rate"])
                b_s_vals.append(attr["burden_strict"])
                b_ei_vals.append(attr["burden_explicit_inc"])
                b_up_vals.append(attr["burden_inclusive"])
                b_st_vals.append(attr["burden_stable"])
                b_h10_vals.append(attr["burden_fiq_hit10"])
                w_pop = float(p["weight"])
                w_mac = w_pop / ds_pop_n[p["dataset"]]
                wts_pop.append(w_pop)
                wts_macro.append(w_mac)
                sts.append(f"{p['dataset']}|{p['stratum_id']}")
                gids.append(str(p["group_id"]))
                if attr["burden_noref"] is not None:
                    b_nr_vals.append(attr["burden_noref"])
                    nr_wts.append(w_mac)
                    nr_sts.append(f"{p['dataset']}|{p['stratum_id']}")
                    nr_gids.append(str(p["group_id"]))
                if p["dataset"] == "pinpoint":
                    pp_raw_vals.append(attr["burden_strict"])
                    pp_raw_wts.append(w_pop)
                    pp_raw_sts.append(f"pinpoint|{p['stratum_id']}")
                    pp_raw_gids.append(str(p["group_id"]))
                    if attr["burden_noref"] is not None:
                        pp_nr_vals.append(attr["burden_noref"])
                        pp_nr_wts.append(w_pop)
                        pp_nr_sts.append(f"pinpoint|{p['stratum_id']}")
                        pp_nr_gids.append(str(p["group_id"]))

            prev_s = stratified_cluster_ht_ci(s_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            prev_ei = stratified_cluster_ht_ci(ei_prev_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            prev_i = stratified_cluster_ht_ci(up_prev_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_s = stratified_cluster_ht_ci(b_s_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_ei = stratified_cluster_ht_ci(b_ei_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_up = stratified_cluster_ht_ci(b_up_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_stable = stratified_cluster_ht_ci(b_st_vals, wts_macro, sts, gids, n_boot=BOOT_N, seed=SEED)
            burd_pop = stratified_cluster_ht_ci(b_s_vals, wts_pop, sts, gids, n_boot=500, seed=SEED)
            burd_noref = stratified_cluster_ht_ci(b_nr_vals, nr_wts, nr_sts, nr_gids, n_boot=200, seed=SEED) if b_nr_vals else {"mean": None}
            burd_pp_raw = stratified_cluster_ht_ci(pp_raw_vals, pp_raw_wts, pp_raw_sts, pp_raw_gids, n_boot=200, seed=SEED) if pp_raw_vals else {"mean": None}
            burd_pp_nr_only = stratified_cluster_ht_ci(pp_nr_vals, pp_nr_wts, pp_nr_sts, pp_nr_gids, n_boot=200, seed=SEED) if pp_nr_vals else {"mean": None}
            burd_h10 = stratified_cluster_ht_ci(b_h10_vals, wts_macro, sts, gids, n_boot=200, seed=SEED)
            ht_err_rate = float(np.sum(np.asarray(wts_macro) * np.asarray(wrg_vals)) / max(np.sum(wts_macro), 1e-12)) if wrg_vals else 0.0
            ht_error_share = min(1.0, float(burd_s["mean"]) / ht_err_rate) if (ht_err_rate > 0 and burd_s["mean"] is not None) else None
            ht_p_e_given_m = (
                min(1.0, float(burd_s["mean"]) / float(prev_s["mean"]))
                if (prev_s["mean"] is not None and float(prev_s["mean"]) > 0.0 and burd_s["mean"] is not None)
                else None
            )
            raw_p_e_given_m = (raw_wrg_man_slots_sum / raw_man_slots_sum) if raw_man_slots_sum > 0 else None
            n_app_kno = int(lbl_counts["present"] + lbl_counts["absent"])
            # Horvitz-Thompson (Hajek) domain ratio on equal-1/3-dataset-mixture applicable_known slots:
            # sum(w_slot_mac * I[present]) / sum(w_slot_mac * I[present or absent])
            w_arr_mac = np.asarray(wts_macro, dtype=np.float64)
            w_pres_mac = float(np.sum(w_arr_mac * np.asarray(s_vals, dtype=np.float64))) if s_vals else 0.0
            w_app_kno_mac = float(np.sum(w_arr_mac * np.asarray(app_kno_vals, dtype=np.float64))) if app_kno_vals else 0.0
            prev_on_app_kno = min(1.0, w_pres_mac / w_app_kno_mac) if w_app_kno_mac > 1e-12 else None

            ai_rep_summary[fid] = {
                "F_id": fid,
                "label_source": LABEL_SOURCE_CODEX,
                "annotation_mode": rep_annotation_mode,
                "human_verified": False,
                "weighting_scheme": "equal_1_3_dataset_macro_ht_uniform_raw_hit1",
                "unit_granularity": "query" if fid == "F19" else "query_model",
                "N_total_sample": len(rep_pools) if fid == "F19" else raw_total_slots_sum,
                "N_assessed": n_assessed_units,
                "N_known": n_known_units,
                "N_not_flagged_sparse": n_sparse_units,
                "N_uncertain": n_unc_units,
                "N_missing_label": n_missing_lbl_units,
                "n_present_slots": int(lbl_counts["present"]),
                "n_absent_slots": int(lbl_counts["absent"]),
                "n_not_applicable_slots": int(lbl_counts["not_applicable"]),
                "n_uncertain_label_slots": int(lbl_counts["uncertain"]),
                "n_not_flagged_label_slots": int(lbl_counts["not_flagged_sparse"]),
                "n_missing_label_slots": int(lbl_counts["missing_label"]),
                "n_applicable_known_slots": n_app_kno,
                "noref_missing_candidate_slots": n_noref_missing_slots,
                "raw_manifested_slots": raw_man_slots_sum,
                "raw_hit_manifested_slots": raw_man_slots_sum - raw_wrg_man_slots_sum,
                "raw_error_slots": raw_wrg_slots_sum,
                "raw_error_and_manifested_slots": raw_wrg_man_slots_sum,
                "raw_total_slots": raw_total_slots_sum,
                "raw_flagged_queries": raw_flagged_queries_sum,
                "raw_error_and_manifested_queries": raw_wrg_man_queries_sum,
                "raw_p_error_given_manifested": round(raw_p_e_given_m, 4) if raw_p_e_given_m is not None else None,
                "ht_prevalence_strict": prev_s["mean"],
                "ht_prevalence_strict_ci": [prev_s["ci_low"], prev_s["ci_high"]],
                "ht_prevalence_explicit_inclusive": prev_ei["mean"],
                "ht_prevalence_inclusive": prev_i["mean"],
                "ht_prevalence_on_applicable_known": prev_on_app_kno,
                "ht_burden_strict": burd_s["mean"],
                "ht_burden_strict_ci_low": burd_s["ci_low"],
                "ht_burden_strict_ci_high": burd_s["ci_high"],
                "ht_burden_ci_method": burd_s.get("ci_method"),
                "ht_burden_explicit_inclusive": burd_ei["mean"],
                "ht_burden_explicit_inclusive_ci_low": burd_ei["ci_low"],
                "ht_burden_explicit_inclusive_ci_high": burd_ei["ci_high"],
                "ht_burden_inclusive": burd_up["mean"],
                "ht_burden_inclusive_ci_low": burd_up["ci_low"],
                "ht_burden_inclusive_ci_high": burd_up["ci_high"],
                "ht_burden_stable_only": burd_stable["mean"],
                "ht_burden_pop_weighted": burd_pop["mean"],
                "ht_burden_pp_raw_only": burd_pp_raw["mean"],
                "ht_burden_pp_noref_only": burd_pp_nr_only["mean"],
                "ht_burden_pp_noref": burd_noref["mean"],
                "ht_burden_fiq_hit10": burd_h10["mean"],
                "ht_error_share": ht_error_share,
                "ht_p_error_given_manifested": ht_p_e_given_m,
            }

        # Diagnostic Purposive Sample (n=120) — strictly in-cohort unweighted counts (separate query rate vs slot burden!)
        diag_ann_modes = {
            str(codex_rows_by_ckey.get(p["canonical_query_key"], {}).get("annotation_mode", "sparse_v1"))
            for p in diag_pools
            if p["canonical_query_key"] in codex_rows_by_ckey
        }
        diag_annotation_mode = sorted(diag_ann_modes)[0] if len(diag_ann_modes) == 1 else ("sparse_v1" if not diag_ann_modes else "mixed")
        for fid in JUDGE_OBSERVABLE_FIDS:
            n_assessed_q = 0
            n_unc_q = 0
            n_man_q = 0
            n_man_i_q = 0
            n_wrg_man_q = 0
            n_man_slots = 0
            n_wrg_slots = 0
            n_wrg_man_slots = 0
            n_total_slots = 0
            for p in diag_pools:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                attr = _query_retrieved_attr(crec, p, fid)
                if attr is None:
                    continue
                n_assessed_q += 1
                if any(b == "uncertain" for b in attr["slot_buckets"]):
                    n_unc_q += 1
                if attr["prev_strict"] > 0.0:
                    n_man_q += 1
                if attr["prev_explicit_inc"] > 0.0:
                    n_man_i_q += 1
                if attr["raw_wrg_man_query"] > 0:
                    n_wrg_man_q += 1
                n_man_slots += attr["raw_man_slots"]
                n_wrg_slots += attr["raw_wrg_slots"]
                n_wrg_man_slots += attr["raw_wrg_man_slots"]
                n_total_slots += attr["raw_total_slots"]
            q_rate = (n_man_q / n_assessed_q) if n_assessed_q > 0 else None
            q_bur = (n_wrg_man_q / n_assessed_q) if n_assessed_q > 0 else None
            slot_bur = (n_wrg_man_slots / n_total_slots) if n_total_slots > 0 else None
            ai_diag_summary[fid] = {
                "F_id": fid,
                "label_source": LABEL_SOURCE_CODEX,
                "annotation_mode": diag_annotation_mode,
                "human_verified": False,
                "sample_design": "diagnostic_purposive_in_cohort_only",
                "N_assessed": n_assessed_q,
                "N_assessed_slots": n_total_slots,
                "N_uncertain": n_unc_q,
                "manifested_strict_count": n_man_q,
                "manifested_inclusive_count": n_man_i_q,
                "manifested_strict_slots": n_man_slots,
                "error_slots": n_wrg_slots,
                "error_and_manifested_slots": n_wrg_man_slots,
                "in_cohort_rate_strict": q_rate,
                "in_cohort_query_rate_strict": q_rate,
                "in_cohort_query_burden_strict": q_bur,
                "in_cohort_slot_burden_strict": slot_bur,
                "in_cohort_burden_strict": slot_bur,
            }

        # Per-(dataset, protocol_version, model_id, F_id) AI attribution across all 6 pool-represented models
        # STRICTLY separates manifestation M from retrieval error E AND uses protocol-matched top1 candidate!
        model_ds_proto_specs = [
            ("edir", "edir_test_28645_raw", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_raw", "top1_id", "AI@Hit1_raw", 1003),
            ("pinpoint", "pinpoint_corpus_full_raw", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_raw", "top1_id", "AI@Hit1_raw", 1337),
            ("pinpoint", "pinpoint_corpus_full_noref", ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"), "hit_at_1_noref", "top1_id_noref", "AI@Hit1_noref", 1337),
            ("fashioniq", "fashioniq_original_split", ("sprc", "qure", "clip4cir"), "hit_at_1_raw", "top1_id", "AI@Hit1_raw", 6016),
            ("fashioniq", "fashioniq_full_gallery_ref_excluded", ("conesep", "dcnet"), "hit_at_1_noref", "top1_id_noref", "AI@Hit1_noref", 6016),
        ]
        for ds, proto_lbl, ds_models, hit_field, cand_field, metric_lbl, pop_n in model_ds_proto_specs:
            ds_rep_pools = [p for p in rep_pools if p["dataset"] == ds]
            for mk in ds_models:
                for fid in JUDGE_OBSERVABLE_FIDS:
                    s_vals, s_ei_vals, s_up_vals, app_kno_m_vals = [], [], [], []
                    b_vals, b_ei_vals, b_up_vals, wrg_vals = [], [], [], []
                    wts_ds, sts, gids = [], [], []
                    in_vals, out_vals = [], []
                    n_cov = 0
                    n_missing_cand = 0
                    n_known_m = 0
                    n_sparse_m = 0
                    n_unc_m = 0
                    n_miss_lbl_m = 0
                    lbl_c_m: Counter = Counter()
                    n_wrg = 0
                    n_wrg_man = 0
                    n_man = 0
                    for p in ds_rep_pools:
                        ck = p["canonical_query_key"]
                        crec = codex_rows_by_ckey.get(ck)
                        qm = qm_by_cq_model.get((ck, mk))
                        if not crec or crec.get("judge_status") != "assessed" or qm is None:
                            continue
                        cand_id = qm.get(cand_field)
                        if cand_id is None or cand_id not in crec["candidates"]:
                            n_missing_cand += 1
                            continue
                        n_cov += 1
                        is_hit = bool(qm[hit_field])
                        wrg = not is_hit
                        if fid == "F19":
                            ub = unblinding_key[p["query_id_blind"]]
                            tgt_set = set(ub["official_target_ids"])
                            unc_rels = ("ambiguous", "insufficient_visual_evidence")
                            tgt_irrel = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
                            nontgt_rel = any(cinfo.get("relevance") == "relevant" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                            tgt_ambig = any(crec["candidates"].get(t, {}).get("relevance") in unc_rels for t in tgt_set if t in crec["candidates"])
                            nontgt_ambig = any(cinfo.get("relevance") in unc_rels for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                            man = (tgt_irrel or nontgt_rel)
                            is_abs_neg = (not man) and (not (tgt_ambig or nontgt_ambig))
                            is_app_kno_m = man or is_abs_neg
                            p_ei_v = 1.0 if (man or tgt_ambig or nontgt_ambig) else 0.0
                            p_up_v = p_ei_v
                            b_ei_v = 1.0 if (wrg and p_ei_v > 0.0) else 0.0
                            b_up_v = b_ei_v
                            if man:
                                n_known_m += 1
                                lbl_c_m["present"] += 1
                            elif is_abs_neg:
                                n_known_m += 1
                                lbl_c_m["absent"] += 1
                            else:
                                n_unc_m += 1
                                lbl_c_m["uncertain"] += 1
                        else:
                            sl = _slot_obs_tuple(crec, cand_id, fid, wrg)
                            assert sl is not None
                            man = sl["raw_man"]  # True even on hits when AI marks present!
                            # Strictly exclude not_applicable from negative control (matching Track 1 `a and not m`)
                            is_abs_neg = sl["label_status"] == "absent"
                            is_app_kno_m = sl["is_applicable_resolved"]
                            p_ei_v = sl["prev_exp_i"]
                            p_up_v = sl["prev_upper"]
                            b_ei_v = sl["bur_exp_i"]
                            b_up_v = sl["bur_upper"]
                            lbl_c_m[sl["label_bucket"]] += 1
                            if sl["slot_bucket"] == "known":
                                n_known_m += 1
                            elif sl["slot_bucket"] == "uncertain":
                                n_unc_m += 1
                            elif sl["slot_bucket"] == "missing_label":
                                n_miss_lbl_m += 1
                            else:
                                n_sparse_m += 1
                        if wrg:
                            n_wrg += 1
                        if man:
                            n_man += 1
                            in_vals.append(1.0 if is_hit else 0.0)
                        elif is_abs_neg:
                            # ONLY explicitly absent (applicable & resolved negative) cases enter outside-manifested control!
                            out_vals.append(1.0 if is_hit else 0.0)
                        if wrg and man:
                            n_wrg_man += 1
                        s_vals.append(1.0 if man else 0.0)
                        s_ei_vals.append(p_ei_v)
                        s_up_vals.append(p_up_v)
                        app_kno_m_vals.append(1.0 if is_app_kno_m else 0.0)
                        b_vals.append(1.0 if (wrg and man) else 0.0)
                        b_ei_vals.append(b_ei_v)
                        b_up_vals.append(b_up_v)
                        wrg_vals.append(1.0 if wrg else 0.0)
                        wts_ds.append(float(p["weight"]))
                        sts.append(f"{p['dataset']}|{p['stratum_id']}")
                        gids.append(str(p["group_id"]))
                    n_app_kno_m = int(lbl_c_m["present"] + lbl_c_m["absent"])
                    if n_cov > 0:
                        ht_prev = stratified_cluster_ht_ci(s_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        ht_prev_ei = stratified_cluster_ht_ci(s_ei_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        ht_prev_up = stratified_cluster_ht_ci(s_up_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        ht_b = stratified_cluster_ht_ci(b_vals, wts_ds, sts, gids, n_boot=500, seed=SEED)
                        ht_b_ei = stratified_cluster_ht_ci(b_ei_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        ht_b_up = stratified_cluster_ht_ci(b_up_vals, wts_ds, sts, gids, n_boot=200, seed=SEED)
                        w_ds_arr = np.asarray(wts_ds, dtype=np.float64)
                        ht_err = float(np.sum(w_ds_arr * np.asarray(wrg_vals, dtype=np.float64)) / max(float(np.sum(w_ds_arr)), 1e-12))
                        w_pres_m = float(np.sum(w_ds_arr * np.asarray(s_vals, dtype=np.float64)))
                        w_app_kno_m = float(np.sum(w_ds_arr * np.asarray(app_kno_m_vals, dtype=np.float64)))
                        ht_prev_app_kno_m = min(1.0, w_pres_m / w_app_kno_m) if w_app_kno_m > 1e-12 else None
                        n_app_m = n_cov - int(lbl_c_m["not_applicable"])
                        err_sh = min(1.0, float(ht_b["mean"]) / ht_err) if (ht_err > 0 and ht_b["mean"] is not None) else None
                        p_e_g_m = (
                            min(1.0, float(ht_b["mean"]) / float(ht_prev["mean"]))
                            if (ht_prev["mean"] is not None and float(ht_prev["mean"]) > 0.0 and ht_b["mean"] is not None)
                            else None
                        )
                        ai_per_model_cells.append({
                            "dataset": ds,
                            "protocol_version": proto_lbl,
                            "model_id": mk,
                            "family": MODEL_FAMILIES[mk],
                            "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                            "F_id": fid,
                            "label_source": LABEL_SOURCE_CODEX,
                            "N_total": pop_n,
                            "N_applicable": n_app_m,
                            "N_assessed": n_cov,
                            "N_missing_candidate": n_missing_cand,
                            "N_known": n_known_m,
                            "N_not_flagged_sparse": n_sparse_m,
                            "N_uncertain": n_unc_m,
                            "N_missing_label": n_miss_lbl_m,
                            "n_present": int(lbl_c_m["present"]),
                            "n_absent": int(lbl_c_m["absent"]),
                            "n_not_applicable": int(lbl_c_m["not_applicable"]),
                            "n_applicable_known": n_app_kno_m,
                            "coverage": round(n_cov / max(len(ds_rep_pools), 1), 4),
                            "manifested_count": n_man,
                            "prevalence_on_applicable": ht_prev_app_kno_m,
                            "prevalence_on_applicable_known": ht_prev_app_kno_m,
                            "prevalence_explicit_inclusive": ht_prev_ei["mean"],
                            "prevalence_inclusive": ht_prev_up["mean"],
                            "prevalence_on_total": ht_prev["mean"],
                            "error_total": n_wrg,
                            "error_and_manifested_count": n_wrg_man,
                            "observed_burden": ht_b["mean"],
                            "observed_burden_ci_low": ht_b["ci_low"],
                            "observed_burden_ci_high": ht_b["ci_high"],
                            "observed_burden_explicit_inclusive": ht_b_ei["mean"],
                            "observed_burden_inclusive": ht_b_up["mean"],
                            "error_share": err_sh,
                            "p_error_given_manifested": p_e_g_m,
                            "ht_burden": ht_b["mean"],
                            "metric_name": metric_lbl,
                            "metric_inside_manifested": float(np.mean(in_vals)) if in_vals else None,
                            "metric_outside_manifested": float(np.mean(out_vals)) if out_vals else None,
                        })
                    elif n_missing_cand > 0:
                        ai_per_model_cells.append({
                            "dataset": ds,
                            "protocol_version": proto_lbl,
                            "model_id": mk,
                            "family": MODEL_FAMILIES[mk],
                            "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                            "F_id": fid,
                            "label_source": LABEL_SOURCE_CODEX,
                            "N_total": pop_n,
                            "N_applicable": len(ds_rep_pools),
                            "N_assessed": 0,
                            "N_missing_candidate": n_missing_cand,
                            "N_known": 0,
                            "N_not_flagged_sparse": 0,
                            "N_uncertain": 0,
                            "N_missing_label": 0,
                            "n_present": 0,
                            "n_absent": 0,
                            "n_not_applicable": 0,
                            "n_applicable_known": 0,
                            "coverage": 0.0,
                            "manifested_count": 0,
                            "prevalence_on_applicable": None,
                            "prevalence_on_applicable_known": None,
                            "prevalence_explicit_inclusive": None,
                            "prevalence_inclusive": None,
                            "prevalence_on_total": None,
                            "error_total": 0,
                            "error_and_manifested_count": 0,
                            "observed_burden": None,
                            "observed_burden_ci_low": None,
                            "observed_burden_ci_high": None,
                            "observed_burden_explicit_inclusive": None,
                            "observed_burden_inclusive": None,
                            "error_share": None,
                            "p_error_given_manifested": None,
                            "ht_burden": None,
                            "metric_name": metric_lbl,
                            "metric_inside_manifested": None,
                            "metric_outside_manifested": None,
                        })

    # =========================================================================
    # C. Co-occurrence Matrix (Slot-Level Primary + Query-Pool Separate) & Unique Cases
    # =========================================================================
    cooccur_matrix: Dict[str, Dict[str, Any]] = defaultdict(dict)
    cooccur_query_pool_rows: List[Dict[str, Any]] = []
    unique_within_assessed: Dict[str, Dict[str, Any]] = {}
    track2_19_overlap_analysis: List[Dict[str, Any]] = []

    if codex_available:
        # C1. Primary Slot-Level Co-occurrence on rep180 cohort wrong retrieval slots (compatible model-retrieval failures ONLY!)
        # Track BOTH population occurrence state (smap_occ: not_applicable -> False) AND
        # common-applicable resolved state (smap_app: not_applicable -> None) consistently across AI & deterministic codes.
        comparable_slot_fids = [f for f in JUDGE_OBSERVABLE_FIDS if f != "F19"] + ["F14", "F28", "F29"]
        t2_19_fids_co = [f for f in JUDGE_OBSERVABLE_FIDS if f != "F19"]
        slot_records: List[Tuple[float, Dict[str, Optional[bool]], Dict[str, Optional[bool]], bool]] = []
        tot_w_mac_all_slots = 0.0
        for p in rep_pools:
            ck = p["canonical_query_key"]
            crec = codex_rows_by_ckey.get(ck)
            if not crec or crec.get("judge_status") != "assessed":
                continue
            ds = p["dataset"]
            cohort = track2_raw_cohort_by_ds[ds]
            w_slot = (float(p["weight"]) / ds_pop_n[ds]) / len(cohort)
            for mk in cohort:
                qm = qm_by_cq_model.get((ck, mk))
                if qm is None:
                    continue
                tot_w_mac_all_slots += w_slot
                if _model_is_hit_top1_raw(qm):
                    continue  # Wrong retrieval slots only for failure co-occurrence on misses
                cand_id = qm.get("top1_id")
                is_exact_ref_copy = bool(qm.get("ref_copy_at_1"))
                smap_occ: Dict[str, Optional[bool]] = {fid: None for fid in ALL_29_FIDS}
                smap_app: Dict[str, Optional[bool]] = {fid: None for fid in ALL_29_FIDS}
                for fid in comparable_slot_fids:
                    if fid in JUDGE_OBSERVABLE_FIDS:
                        sl = _slot_obs_tuple(crec, cand_id, fid, True)
                        if sl is None:
                            smap_occ[fid] = None
                            smap_app[fid] = None
                        elif sl["label_status"] == "present":
                            smap_occ[fid] = True
                            smap_app[fid] = True
                        elif sl["label_status"] == "absent":
                            smap_occ[fid] = False
                            smap_app[fid] = False
                        elif sl["label_status"] == "not_applicable":
                            # Population occurrence: genuinely did not occur (False);
                            # Common-applicable support: precondition does not apply (None).
                            smap_occ[fid] = False
                            smap_app[fid] = None
                        else:
                            # not_flagged, uncertain, missing_label -> unresolved (NEVER False!)
                            smap_occ[fid] = None
                            smap_app[fid] = None
                    elif fid == "F29":
                        if qm.get("rank_adddev") is not None:
                            val29 = bool(qm.get("f29_fus_worse_than_adddev")) or bool(qm.get("f29_cond_i_pos_t_pos_f_neg"))
                            smap_occ[fid] = val29
                            smap_app[fid] = val29
                        else:
                            # Genuine missingness (decomposition not run on non-e05 FIQ), NOT non-applicability
                            smap_occ[fid] = None
                            smap_app[fid] = None
                    elif fid == "F28":
                        c_qm = qm_by_cq_model.get((ck, "clip4cir"))
                        if ds in ("edir", "pinpoint") and MODEL_FAMILIES[mk] in ("blip2_evag", "blip2_vitl") and c_qm is not None:
                            val28 = bool(c_qm["hit_at_1_raw"]) and (not bool(qm["hit_at_1_raw"]))
                            smap_occ[fid] = val28
                            smap_app[fid] = val28
                        else:
                            # Structurally not applicable outside BLIP-2 EDIR/PinPoint cohort
                            smap_occ[fid] = False
                            smap_app[fid] = None
                    elif fid == "F14":
                        if ds == "edir" and qm.get("fws_hit_at_1") is not None:
                            val14 = bool(qm["scene_at_1"]) and (qm.get("fws_hit_at_1") is False)
                            smap_occ[fid] = val14
                            smap_app[fid] = val14
                        else:
                            # Structurally EDIR-only (not applicable on PinPoint/FashionIQ)
                            smap_occ[fid] = False
                            smap_app[fid] = None
                slot_records.append((w_slot, smap_occ, smap_app, is_exact_ref_copy))

        n_wrong_slots_tot = len(slot_records)
        for fa in ALL_29_FIDS:
            n_pos_a = 0
            n_uniq_confirmed = 0
            n_uniq_observed = 0
            n_other_unass_list: List[int] = []
            if fa in comparable_slot_fids:
                for _, smap, _, _ in slot_records:
                    if smap[fa] is True:
                        n_pos_a += 1
                        other_fids = [fb for fb in comparable_slot_fids if fb != fa]
                        other_pos = any(smap[fb] is True for fb in other_fids)
                        n_unass = sum(1 for fb in other_fids if smap[fb] is None)
                        n_other_unass_list.append(n_unass)
                        if not other_pos:
                            n_uniq_observed += 1
                            if n_unass == 0:
                                n_uniq_confirmed += 1
                unique_within_assessed[fa] = {
                    "F_id": fa,
                    "unit": "rep180_cohort_wrong_slot",
                    "n_present_in_300": n_pos_a,
                    "n_positive_slots": n_pos_a,
                    "unique_confirmed_all_others_resolved": n_uniq_confirmed,
                    "unique_observed_within_assessed": n_uniq_observed,
                    "mean_other_unassessed_failures": round(float(np.mean(n_other_unass_list)), 2) if n_other_unass_list else None,
                }
            elif fa == "F19":
                # Query-level F19 kept separate from slot-level model failures
                n_f19_q = int(ai_rep_summary.get("F19", {}).get("raw_flagged_queries", 0))
                unique_within_assessed[fa] = {
                    "F_id": fa,
                    "unit": "rep180_query_annotation_audit",
                    "n_present_in_300": n_f19_q,
                    "n_positive_slots": n_f19_q,
                    "unique_confirmed_all_others_resolved": None,
                    "unique_observed_within_assessed": None,
                    "mean_other_unassessed_failures": None,
                }
            else:
                unique_within_assessed[fa] = {
                    "F_id": fa,
                    "unit": "track3_non_comparable",
                    "n_present_in_300": 0,
                    "n_positive_slots": 0,
                    "unique_confirmed_all_others_resolved": None,
                    "unique_observed_within_assessed": None,
                    "mean_other_unassessed_failures": None,
                }

            for fb in ALL_29_FIDS:
                if fa not in comparable_slot_fids or fb not in comparable_slot_fids:
                    cooccur_matrix[fa][fb] = {
                        "unit": "rep180_cohort_wrong_slot",
                        "weighting": "unweighted_and_ht_macro",
                        "n_both_assessed": 0,
                        "n_cooccur": 0,
                        "n_either_pos": 0,
                        "n_unresolved_or_na": n_wrong_slots_tot,
                        "jaccard": None,
                        "weighted_jaccard": None,
                        "n_both_applicable": 0,
                        "jaccard_common_applicable": None,
                        "weighted_jaccard_common_applicable": None,
                    }
                    continue
                both_known = 0
                both_pos = 0
                either_pos = 0
                w_both_pos = 0.0
                w_either_pos = 0.0
                both_app = 0
                both_pos_app = 0
                either_pos_app = 0
                w_both_pos_app = 0.0
                w_either_pos_app = 0.0
                for w_sl, smap, smap_a, _ in slot_records:
                    va = smap[fa]
                    vb = smap[fb]
                    if va is not None and vb is not None:
                        both_known += 1
                        if va and vb:
                            both_pos += 1
                            w_both_pos += w_sl
                        if va or vb:
                            either_pos += 1
                            w_either_pos += w_sl
                    aa = smap_a[fa]
                    ab = smap_a[fb]
                    if aa is not None and ab is not None:
                        both_app += 1
                        if aa and ab:
                            both_pos_app += 1
                            w_both_pos_app += w_sl
                        if aa or ab:
                            either_pos_app += 1
                            w_either_pos_app += w_sl
                cooccur_matrix[fa][fb] = {
                    "unit": "rep180_cohort_wrong_slot",
                    "weighting": "unweighted_and_ht_macro",
                    "n_both_assessed": both_known,
                    "n_cooccur": both_pos,
                    "n_either_pos": either_pos,
                    "n_unresolved_or_na": n_wrong_slots_tot - both_known,
                    "jaccard": round(both_pos / either_pos, 4) if either_pos > 0 else None,
                    "weighted_jaccard": round(w_both_pos / w_either_pos, 4) if w_either_pos > 1e-12 else None,
                    "n_both_applicable": both_app,
                    "jaccard_common_applicable": round(both_pos_app / either_pos_app, 4) if (both_app > 0 and either_pos_app > 0) else None,
                    "weighted_jaccard_common_applicable": round(w_both_pos_app / w_either_pos_app, 4) if (both_app > 0 and w_either_pos_app > 1e-12) else None,
                }

        # C3. Directed Overlap & Marginal/Shared/Residual/Unique Decomposition for the 19 Track 2 Model Failures
        # All quantities computed DIRECTLY from slot indicators (NEVER by subtracting rounded figures!).
        if tot_w_mac_all_slots > 1e-12:
            for fi in sorted(t2_19_fids_co, key=lambda f: (-(ai_rep_summary.get(f, {}).get("ht_burden_strict") or 0.0), f)):
                pos_i = [rec for rec in slot_records if rec[1][fi] is True]
                n_i = len(pos_i)
                w_i = sum(rec[0] for rec in pos_i)
                marg_b = w_i / tot_w_mac_all_slots
                if n_i == 0:
                    track2_19_overlap_analysis.append({
                        "F_id": fi,
                        "title": def_cards[fi]["title"],
                        "marginal_observed_burden": round(marg_b, 4),
                        "n_wrong_manifested_slots": 0,
                        "top_cooccurring_failure": None,
                        "top_cooccur_wrong_slots": 0,
                        "directed_overlap_unweighted": None,
                        "directed_overlap_weighted": None,
                        "shared_observed_burden": 0.0,
                        "residual_observed_burden_excl_top": 0.0,
                        "second_cooccurring_failure": None,
                        "second_cooccur_wrong_slots": 0,
                        "second_directed_overlap_weighted": None,
                        "unique_observed_slots_within_19": 0,
                        "unique_observed_burden_within_19": 0.0,
                        "unique_confirmed_slots_within_19": 0,
                        "n_unresolved_top_cooccur_on_fi": 0,
                        "n_unresolved_any_other18_on_fi": 0,
                        "exact_ref_copy_wrong_slots": 0,
                        "exact_ref_copy_share_of_fi": None,
                    })
                    continue
                pair_stats = []
                for fj in t2_19_fids_co:
                    if fj == fi:
                        continue
                    both_ij = [rec for rec in pos_i if rec[1][fj] is True]
                    w_ij = sum(rec[0] for rec in both_ij)
                    pair_stats.append((w_ij, len(both_ij), fj))
                pair_stats.sort(key=lambda t: (-t[0], -t[1], t[2]))
                best_w_ij, best_cnt, best_j = pair_stats[0]
                sec_w_ij, sec_cnt, sec_j = pair_stats[1] if len(pair_stats) > 1 and pair_stats[1][1] > 0 else (0.0, 0, None)
                # Direct slot sum for residual burden (F_i present AND top F_j NOT present on wrong slots)
                w_resid = sum(rec[0] for rec in pos_i if rec[1][best_j] is not True)
                unres_top = sum(1 for rec in pos_i if rec[1][best_j] is None)
                other_18 = [fk for fk in t2_19_fids_co if fk != fi]
                uniq_obs = [rec for rec in pos_i if not any(rec[1][fk] is True for fk in other_18)]
                uniq_cnf = [rec for rec in uniq_obs if all(rec[1][fk] is False for fk in other_18)]
                unres_any18 = sum(1 for rec in pos_i if any(rec[1][fk] is None for fk in other_18))
                n_ref_copy_i = sum(1 for rec in pos_i if rec[3])
                track2_19_overlap_analysis.append({
                    "F_id": fi,
                    "title": def_cards[fi]["title"],
                    "marginal_observed_burden": round(marg_b, 4),
                    "n_wrong_manifested_slots": n_i,
                    "top_cooccurring_failure": best_j if best_cnt > 0 else None,
                    "top_cooccur_wrong_slots": best_cnt,
                    "directed_overlap_unweighted": round(best_cnt / n_i, 4) if best_cnt > 0 else 0.0,
                    "directed_overlap_weighted": round(best_w_ij / w_i, 4) if (w_i > 1e-12 and best_cnt > 0) else 0.0,
                    "shared_observed_burden": round(best_w_ij / tot_w_mac_all_slots, 4),
                    "residual_observed_burden_excl_top": round(w_resid / tot_w_mac_all_slots, 4),
                    "second_cooccurring_failure": sec_j,
                    "second_cooccur_wrong_slots": sec_cnt,
                    "second_directed_overlap_weighted": round(sec_w_ij / w_i, 4) if (w_i > 1e-12 and sec_j is not None) else None,
                    "unique_observed_slots_within_19": len(uniq_obs),
                    "unique_observed_burden_within_19": round(sum(rec[0] for rec in uniq_obs) / tot_w_mac_all_slots, 4),
                    "unique_confirmed_slots_within_19": len(uniq_cnf),
                    "n_unresolved_top_cooccur_on_fi": unres_top,
                    "n_unresolved_any_other18_on_fi": unres_any18,
                    "exact_ref_copy_wrong_slots": n_ref_copy_i,
                    "exact_ref_copy_share_of_fi": round(n_ref_copy_i / n_i, 4),
                })

        # C2. Separate Query-Level Pool Any-Candidate Co-occurrence (strictly split rep180 vs diag120; NEVER not_flagged -> False!)
        for design_lbl, sub_p_list in (("representative_prob", rep_pools), ("diagnostic_purposive", diag_pools)):
            q_maps_sub: List[Dict[str, Optional[bool]]] = []
            for p in sub_p_list:
                ck = p["canonical_query_key"]
                crec = codex_rows_by_ckey.get(ck)
                if not crec or crec.get("judge_status") != "assessed":
                    continue
                qmap: Dict[str, Optional[bool]] = {}
                for fid in JUDGE_OBSERVABLE_FIDS:
                    if fid == "F19":
                        ub = unblinding_key[p["query_id_blind"]]
                        tgt_set = set(ub["official_target_ids"])
                        unc_rels = ("ambiguous", "insufficient_visual_evidence")
                        ti = any(crec["candidates"].get(t, {}).get("relevance") == "irrelevant" for t in tgt_set if t in crec["candidates"])
                        nr = any(cinfo.get("relevance") == "relevant" for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                        ta = any(crec["candidates"].get(t, {}).get("relevance") in unc_rels for t in tgt_set if t in crec["candidates"])
                        na = any(cinfo.get("relevance") in unc_rels for cid, cinfo in crec["candidates"].items() if cid not in tgt_set)
                        qmap[fid] = True if (ti or nr) else (None if (ta or na) else False)
                    else:
                        c_sts = [
                            cinfo["observations"][fid]["status"]
                            for cinfo in crec["candidates"].values()
                            if fid in cinfo["observations"]
                        ]
                        n_cands_q = len(crec["candidates"])
                        if "present" in c_sts:
                            qmap[fid] = True
                        elif len(c_sts) == n_cands_q and n_cands_q > 0 and all(s in ("absent", "not_applicable") for s in c_sts):
                            qmap[fid] = False
                        else:
                            # If any candidate is not_flagged/uncertain/missing, query-level negative is NOT proven!
                            qmap[fid] = None
                q_maps_sub.append(qmap)
            n_q_sub = len(q_maps_sub)
            for fa in JUDGE_OBSERVABLE_FIDS:
                for fb in JUDGE_OBSERVABLE_FIDS:
                    bk, bp, ep = 0, 0, 0
                    for qm_d in q_maps_sub:
                        va, vb = qm_d[fa], qm_d[fb]
                        if va is None or vb is None:
                            continue
                        bk += 1
                        if va and vb:
                            bp += 1
                        if va or vb:
                            ep += 1
                    cooccur_query_pool_rows.append({
                        "sample_design": design_lbl,
                        "unit": "query_any_candidate_in_pool",
                        "F_a": fa,
                        "F_b": fb,
                        "n_both_assessed": bk,
                        "n_cooccur": bp,
                        "n_either_pos": ep,
                        "n_unresolved_or_na": n_q_sub - bk,
                        "jaccard": round(bp / ep, 4) if ep > 0 else None,
                    })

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

    # 2. Track 2: AI Representative Weighted (19 model-retrieval observable F_ids on 780 slots; F19 is query-level Annotation Audit!)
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
    t2_items_exp_inc = [
        {
            "F_id": fid,
            "score": ai_rep_summary[fid]["ht_burden_explicit_inclusive"],
            "ci_low": ai_rep_summary[fid]["ht_burden_explicit_inclusive_ci_low"],
            "ci_high": ai_rep_summary[fid]["ht_burden_explicit_inclusive_ci_high"],
        }
        for fid in t2_model_fids
        if fid in ai_rep_summary and ai_rep_summary[fid]["ht_burden_explicit_inclusive"] is not None
    ]
    t2_bands_exp_inc = compute_rank_uncertainty_bands(t2_items_exp_inc, "score", "ci_low", "ci_high")
    # Pure missingness/uncertainty identification intervals: [strict, inclusive_upper] ONLY (NEVER mixing sampling CI!)
    t2_items_ident = [
        {
            "F_id": fid,
            "score": ai_rep_summary[fid]["ht_burden_strict"],
            "ci_low": ai_rep_summary[fid]["ht_burden_strict"],
            "ci_high": ai_rep_summary[fid]["ht_burden_inclusive"],
        }
        for fid in t2_model_fids
        if fid in ai_rep_summary and ai_rep_summary[fid]["ht_burden_strict"] is not None
    ]
    t2_bands_ident = compute_rank_uncertainty_bands(t2_items_ident, "score", "ci_low", "ci_high")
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
    # Compute PinPoint known-positive rarity strata directly from canonical table (covers GME-2B + all 16 specialists on raw & noref!)
    pp_rarity_extra: Dict[str, Dict[str, Any]] = {}
    for mk in ALL_17_BASE_MODELS:
        pp_m_rows = qm_by_ds_model.get(("pinpoint", mk), [])
        b12, bgt5 = [], []
        for r in pp_m_rows:
            q_rec = q_by_ckey.get(r["canonical_query_key"], {})
            npos = q_rec.get("n_positives")
            if npos is None:
                continue
            item = (
                1.0 if bool(r["hit_at_1_raw"]) else 0.0,
                1.0 if bool(r["hit_at_1_noref"]) else 0.0,
                float(r["ap_at_10_noref"]),
            )
            if int(npos) <= 2:
                b12.append(item)
            elif int(npos) > 5:
                bgt5.append(item)
        if b12 and bgt5:
            pp_rarity_extra[mk] = {
                "n_1_2": len(b12),
                "n_gt5": len(bgt5),
                "r1_raw_1_2": float(np.mean([x[0] for x in b12])),
                "r1_raw_gt5": float(np.mean([x[0] for x in bgt5])),
                "r1_noref_1_2": float(np.mean([x[1] for x in b12])),
                "r1_noref_gt5": float(np.mean([x[1] for x in bgt5])),
                "map10_noref_1_2": float(np.mean([x[2] for x in b12])),
                "map10_noref_gt5": float(np.mean([x[2] for x in bgt5])),
            }
    track3_evidence = _summarize_track3_v4_evidence(v4_ev, pp_rarity_extra=pp_rarity_extra or None)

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
            b_ei = t2_bands_exp_inc.get(fid, {})
            b_id = t2_bands_ident.get(fid, {})
            ident_b = b_id.get("rank_band", b_st["rank_band"])
            rank_status = (
                f"T2-Model#{b_st['point_rank']} (samp {b_st['rank_band']}; "
                f"ident {ident_b}; exp-incl #{b_ei.get('point_rank', '?')})"
            )
            rank_band = ident_b
        elif t2 is not None and (t2["ht_burden_strict"] or 0.0) == 0.0 and fid in t2_bands_ident:
            primary_track = "track_2_ai_representative_weighted"
            ident_b = t2_bands_ident[fid]["rank_band"]
            samp_b = t2_bands_strict.get(fid, {}).get("rank_band", ident_b)
            n_unres_tot = int(t2.get("N_not_flagged_sparse", 0)) + int(t2.get("N_missing_label", 0))
            if n_unres_tot == 0:
                n_app_k = int(t2.get("n_applicable_known_slots", 0))
                rank_status = (
                    f"zero_observed_dense ({n_app_k}/{t2['N_assessed']} applicable; "
                    f"samp {samp_b}; ident {ident_b})"
                )
            else:
                rank_status = (
                    f"insufficient_evidence_zero_strict (sparse={t2['N_not_flagged_sparse']}/{t2['N_assessed']} slots; "
                    f"ident {ident_b})"
                )
            rank_band = ident_b
        elif t3:
            primary_track = "track_3_specialized_or_nonbinary"
            rank_status = t3["rank_status"]
            rank_band = "NA_non_comparable_unit"
        else:
            primary_track = "track_2_ai_representative_weighted" if fid in JUDGE_OBSERVABLE_FIDS else "track_3_specialized_or_nonbinary"
            rank_status = "insufficient_evidence_zero_rep180_hits"
            rank_band = "NA_insufficient_evidence"

        # Aggregate evaluated/affected counts STRICTLY separated by source & cohort (A7: NEVER mix det proxy with AI, or DCNet with primary T2 cohort!)
        det_cells_f = [r for r in det_cell_rows if r["F_id"] == fid and (r["N_applicable"] or 0) > 0]
        ai_cells_f = [r for r in ai_per_model_cells if r["F_id"] == fid]
        t2_primary_raw_models_by_ds = {
            "edir": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
            "pinpoint": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
            "fashioniq": ("sprc", "qure", "clip4cir"),
        }
        ai_cohort_cells_f = [
            r for r in ai_cells_f
            if r["protocol_version"] in ("edir_test_28645_raw", "pinpoint_corpus_full_raw", "fashioniq_original_split")
            and r["model_id"] in t2_primary_raw_models_by_ds.get(r["dataset"], ())
        ]
        ai_shared_edpp_cells_f = [
            r for r in ai_cells_f
            if r["protocol_version"] in ("edir_test_28645_raw", "pinpoint_corpus_full_raw")
        ]

        det_eval_m = sorted(set(r["model_id"] for r in det_cells_f))
        det_aff_gt1 = sorted(set(r["model_id"] for r in det_cells_f if (r["observed_burden"] or 0.0) > 0.01))
        det_aff_gt0 = sorted(set(r["model_id"] for r in det_cells_f if (r["observed_burden"] or 0.0) > 0.0))

        ai_coh_eval_m = sorted(set(r["model_id"] for r in ai_cohort_cells_f))
        ai_coh_aff_gt1 = sorted(set(r["model_id"] for r in ai_cohort_cells_f if (r["observed_burden"] or 0.0) > 0.01))
        ai_coh_aff_gt0 = sorted(set(r["model_id"] for r in ai_cohort_cells_f if (r["observed_burden"] or 0.0) > 0.0))

        ai_all6_eval_m = sorted(set(r["model_id"] for r in ai_cells_f if r["protocol_version"] in ("edir_test_28645_raw", "pinpoint_corpus_full_raw", "fashioniq_original_split")))
        ai_all6_aff_gt1 = sorted(set(r["model_id"] for r in ai_cells_f if r["protocol_version"] in ("edir_test_28645_raw", "pinpoint_corpus_full_raw", "fashioniq_original_split") and (r["observed_burden"] or 0.0) > 0.01))

        # Strong-cohort persistence on primary AI cohort (5 strong models) vs DCNet (single non-strong baseline on EDIR/PP raw)
        strong_ai_by_m: Dict[str, List[float]] = defaultdict(list)
        for r in ai_cohort_cells_f:
            if r["in_strong_cohort"] and r["observed_burden"] is not None:
                strong_ai_by_m[r["model_id"]].append(float(r["observed_burden"]))
        strong_ai_means = {mk: float(np.mean(vs)) for mk, vs in strong_ai_by_m.items() if vs}
        strong_ai_gt1 = sum(1 for v in strong_ai_means.values() if v > 0.01)
        strong_ai_gt0 = sum(1 for v in strong_ai_means.values() if v > 0.0)

        edpp_strong_vals = [float(r["observed_burden"]) for r in ai_shared_edpp_cells_f if r["in_strong_cohort"] and r["observed_burden"] is not None]
        edpp_dcnet_vals = [float(r["observed_burden"]) for r in ai_shared_edpp_cells_f if (not r["in_strong_cohort"]) and r["observed_burden"] is not None]

        if strong_ai_means:
            s_min_ai = min(strong_ai_means.values())
            s_max_ai = max(strong_ai_means.values())
            if edpp_strong_vals and edpp_dcnet_vals:
                dc_str_ai = f"; EDIR+PP Strong={float(np.mean(edpp_strong_vals)):.3f} vs DCNet(1 non-strong)={float(np.mean(edpp_dcnet_vals)):.3f}"
            else:
                dc_str_ai = "; no matched non-strong AI control"
            ai_strong_pers_str = f"Strong T2 cohort: {strong_ai_gt1}/{len(strong_ai_means)} >1% ({strong_ai_gt0}/{len(strong_ai_means)} >0, range {100*s_min_ai:.2f}%..{100*s_max_ai:.2f}%){dc_str_ai}"
        else:
            ai_strong_pers_str = "NA (no strong cohort AI cells)"

        # Choose display N / prevalence / burden / breadth / persistence strictly from PRIMARY track!
        n_sparse = 0
        p_e_given_m_val: Optional[float] = None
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
            p_e_given_m_val = (obs_burden / prev_val) if (prev_val is not None and prev_val > 0.0 and obs_burden is not None) else None
            err_man_cnt = int(round(t1["mean_error_and_manifested_per_model"]))
            strong_pers = f"Strong={t1['strong_cohort_mean']:.3f} vs NonStrong={t1['non_strong_cohort_mean']:.3f}" if (t1["strong_cohort_mean"] is not None and t1["non_strong_cohort_mean"] is not None) else "BLIP-2 strong-subset only"
            lbl_src = "deterministic_benchmark_output"
            prim_aff_models = len(det_aff_gt1)
            prim_eval_models = len(det_eval_m)
            prim_aff_ds = sorted(set(r["dataset"] for r in det_cells_f if (r["observed_burden"] or 0.0) > 0.01))
            prim_eval_ds = sorted(set(r["dataset"] for r in det_cells_f))
        elif t2:
            n_tot = 8356 if fid == "F19" else 29748
            # Post-assessment applicability screening: exclude slots ruled not_applicable (0 on F23, 5 on F24, 780 on F03, 180 on F19)
            n_app = int(t2["N_assessed"]) - int(t2.get("n_not_applicable_slots", 0))
            n_ass = t2["N_assessed"]
            n_kno = t2["N_known"]
            n_sparse = t2["N_not_flagged_sparse"]
            n_unc = t2["N_uncertain"]
            obs_burden = t2["ht_burden_strict"]
            obs_ci_lo = t2["ht_burden_strict_ci_low"]
            obs_ci_hi = t2["ht_burden_strict_ci_high"]
            prev_val = t2["ht_prevalence_strict"]
            err_share_val = t2["ht_error_share"]
            p_e_given_m_val = t2["ht_p_error_given_manifested"]
            err_man_cnt = t2["raw_flagged_queries"] if fid == "F19" else t2["raw_error_and_manifested_slots"]
            strong_pers = ai_strong_pers_str
            lbl_src = LABEL_SOURCE_CODEX
            prim_aff_models = len(ai_coh_aff_gt1)
            prim_eval_models = len(ai_coh_eval_m)
            prim_aff_ds = sorted(set(r["dataset"] + "_rep60" for r in ai_cohort_cells_f if (r["observed_burden"] or 0.0) > 0.01))
            prim_eval_ds = sorted(set(r["dataset"] + "_rep60" for r in ai_cohort_cells_f))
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
            strong_pers = t3.get("strong_cohort_note", "NA") if t3 else "NA"
            lbl_src = t3.get("label_source", "missing_evidence") if t3 else "missing_evidence"
            prim_aff_models = t3.get("affected_models") if t3 else None
            prim_eval_models = t3.get("evaluated_models") if t3 else None
            prim_eval_ds = [d for d in str(t3.get("datasets", "")).split(",") if d] if t3 else []
            prim_aff_ds = [d for d in str(t3.get("affected_datasets", t3.get("datasets", ""))).split(",") if d] if t3 else []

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
            "p_error_given_manifested": round(p_e_given_m_val, 4) if p_e_given_m_val is not None else None,
            "track1_det_burden": round(t1["score"], 4) if t1 and t1["score"] is not None else None,
            "track2_ai_ht_burden_strict": round(t2["ht_burden_strict"], 4) if t2 and t2["ht_burden_strict"] is not None else None,
            "track2_ai_ht_burden_explicit_inclusive": round(t2["ht_burden_explicit_inclusive"], 4) if t2 and t2.get("ht_burden_explicit_inclusive") is not None else None,
            "track2_ai_ht_burden_inclusive": round(t2["ht_burden_inclusive"], 4) if t2 and t2["ht_burden_inclusive"] is not None else None,
            "track2_diag120_in_cohort_rate": round(t2_diag["in_cohort_query_rate_strict"], 4) if t2_diag and t2_diag.get("in_cohort_query_rate_strict") is not None else None,
            "track2_diag120_slot_burden": round(t2_diag["in_cohort_slot_burden_strict"], 4) if t2_diag and t2_diag.get("in_cohort_slot_burden_strict") is not None else None,
            "track3_specialized_metric": t3["summary_str"] if t3 else None,
            "affected_models_count": prim_aff_models,
            "evaluated_models_count": prim_eval_models,
            "breadth_threshold": ">1% observed_burden (primary track source only)",
            "breadth_det_gt1pct": f"{len(det_aff_gt1)}/{len(det_eval_m)}" if det_eval_m else None,
            "breadth_det_gt0": f"{len(det_aff_gt0)}/{len(det_eval_m)}" if det_eval_m else None,
            "breadth_ai_cohort_gt1pct": f"{len(ai_coh_aff_gt1)}/{len(ai_coh_eval_m)}" if ai_coh_eval_m else None,
            "breadth_ai_cohort_gt0": f"{len(ai_coh_aff_gt0)}/{len(ai_coh_eval_m)}" if ai_coh_eval_m else None,
            "breadth_ai_all6_with_dcnet_gt1pct": f"{len(ai_all6_aff_gt1)}/{len(ai_all6_eval_m)}" if ai_all6_eval_m else None,
            "affected_datasets": ",".join(prim_aff_ds),
            "evaluated_datasets": ",".join(prim_eval_ds),
            "strong_cohort_persistence": strong_pers,
            "ai_strong_cohort_persistence": ai_strong_pers_str if t2 else None,
            "unique_confirmed_all_others_resolved": uniq.get("unique_confirmed_all_others_resolved"),
            "unique_observed_within_assessed": uniq.get("unique_observed_within_assessed"),
            "mean_other_unassessed_failures": uniq.get("mean_other_unassessed_failures"),
            "label_source": lbl_src,
            "judge_stability_note": (
                (lambda ps, abf: (
                    f"Rel agree={ps.get('pass_ab_relevance_agreement_rate')} "
                    f"(kappa={ps.get('pass_ab_relevance_cohens_kappa')}); "
                    + (
                        f"{fid} A-B exact={abf.get('exact_agreement_rate')}, "
                        f"pos={abf.get('positive_agreement_rate') if abf.get('positive_agreement_rate') is not None else 'NA'}, "
                        f"kappa={abf.get('cohens_kappa') if abf.get('cohens_kappa') is not None else 'NA'}"
                        if abf
                        else (
                            f"Pass C={ps.get('n_batches_disagreed_ab')} batches / {ps.get('n_pass_c_adjudicated_queries')} queries"
                            if ps.get("n_pass_c_adjudicated_queries") is not None
                            else f"Pass C={ps.get('n_pass_c_adjudicated') if ps.get('n_pass_c_adjudicated') is not None else 'NA'}"
                        )
                    )
                ))(codex_prov.get("summary", {}), codex_prov.get("summary", {}).get("per_failure_ab_agreement", {}).get(fid))
                if (codex_available and fid in JUDGE_OBSERVABLE_FIDS)
                else ("not_judged_by_ai_controller_only" if fid not in JUDGE_OBSERVABLE_FIDS else "blocked_judge_unavailable")
            ),
            "evidence_link": f"evidence_cards/{fid}.md",
        })

    # Dedicated 19-failure Track 2 Model-Retrieval Table (includes F02 & F03 on identical 780-slot Hit@1_raw cohort; excludes F19!)
    track2_19_table: List[Dict[str, Any]] = []
    if codex_available:
        for fid in sorted(t2_model_fids, key=lambda f: (-(ai_rep_summary[f]["ht_burden_strict"] or 0.0), f)):
            t2 = ai_rep_summary[fid]
            b_st = t2_bands_strict.get(fid, {})
            b_ei = t2_bands_exp_inc.get(fid, {})
            b_id = t2_bands_ident.get(fid, {})
            mr_row = next(r for r in master_rows if r["F_id"] == fid)
            track2_19_table.append({
                "F_id": fid,
                "title": def_cards[fid]["title"],
                "primary_track": mr_row["primary_track"],
                "annotation_mode": t2.get("annotation_mode"),
                "t2_point_rank_strict": b_st.get("point_rank") if (t2["ht_burden_strict"] or 0.0) > 0 else None,
                "t2_is_tied_strict": b_st.get("is_tied"),
                "t2_sampling_rank_band": b_st.get("rank_band"),
                "t2_missingness_ident_band": b_id.get("rank_band"),
                "t2_point_rank_exp_incl": b_ei.get("point_rank") if (t2["ht_burden_explicit_inclusive"] or 0.0) > 0 else None,
                "N_assessed_slots": t2["N_assessed"],
                "n_present": t2["n_present_slots"],
                "n_absent": t2["n_absent_slots"],
                "n_not_applicable": t2["n_not_applicable_slots"],
                "n_uncertain": t2["n_uncertain_label_slots"],
                "n_not_flagged_sparse": t2["n_not_flagged_label_slots"],
                "n_missing": t2["n_missing_label_slots"],
                "raw_manifested_slots": t2["raw_manifested_slots"],
                "raw_hit_manifested_slots": t2["raw_hit_manifested_slots"],
                "raw_error_and_manifested_slots": t2["raw_error_and_manifested_slots"],
                "ht_prevalence_strict": round(t2["ht_prevalence_strict"], 4) if t2["ht_prevalence_strict"] is not None else None,
                "ht_prevalence_exp_incl": round(t2["ht_prevalence_explicit_inclusive"], 4) if t2["ht_prevalence_explicit_inclusive"] is not None else None,
                "ht_prevalence_upper": round(t2["ht_prevalence_inclusive"], 4) if t2["ht_prevalence_inclusive"] is not None else None,
                "ht_prevalence_on_applicable_known": round(t2["ht_prevalence_on_applicable_known"], 4) if t2["ht_prevalence_on_applicable_known"] is not None else None,
                "ht_burden_strict": round(t2["ht_burden_strict"], 4) if t2["ht_burden_strict"] is not None else None,
                "ht_burden_strict_ci_low": round(t2["ht_burden_strict_ci_low"], 4) if t2["ht_burden_strict_ci_low"] is not None else None,
                "ht_burden_strict_ci_high": round(t2["ht_burden_strict_ci_high"], 4) if t2["ht_burden_strict_ci_high"] is not None else None,
                "ht_burden_exp_incl": round(t2["ht_burden_explicit_inclusive"], 4) if t2["ht_burden_explicit_inclusive"] is not None else None,
                "ht_burden_miss_upper": round(t2["ht_burden_inclusive"], 4) if t2["ht_burden_inclusive"] is not None else None,
                "ht_error_share": round(t2["ht_error_share"], 4) if t2["ht_error_share"] is not None else None,
                "ht_p_error_given_manifested": round(t2["ht_p_error_given_manifested"], 4) if t2["ht_p_error_given_manifested"] is not None else None,
                "ht_burden_pp_raw_only": round(t2["ht_burden_pp_raw_only"], 4) if t2["ht_burden_pp_raw_only"] is not None else None,
                "ht_burden_pp_noref_only": round(t2["ht_burden_pp_noref_only"], 4) if t2["ht_burden_pp_noref_only"] is not None else None,
                "ht_burden_pp_noref_3ds": round(t2["ht_burden_pp_noref"], 4) if t2["ht_burden_pp_noref"] is not None else None,
                "ht_burden_fiq_hit10": round(t2["ht_burden_fiq_hit10"], 4) if t2["ht_burden_fiq_hit10"] is not None else None,
                "ht_burden_pop_weighted": round(t2["ht_burden_pop_weighted"], 4) if t2["ht_burden_pop_weighted"] is not None else None,
                "breadth_ai_cohort_gt1pct": mr_row["breadth_ai_cohort_gt1pct"],
                "breadth_ai_cohort_gt0": mr_row["breadth_ai_cohort_gt0"],
                "breadth_ai_all6_with_dcnet_gt1pct": mr_row["breadth_ai_all6_with_dcnet_gt1pct"],
            })

    return {
        "master_rows": master_rows,
        "track2_19_table": track2_19_table,
        "track2_19_overlap_analysis": track2_19_overlap_analysis,
        "det_cell_rows": det_cell_rows,
        "ai_rep_summary": ai_rep_summary,
        "ai_diag_summary": ai_diag_summary,
        "ai_per_model_cells": ai_per_model_cells,
        "official_vs_ai_summary": official_vs_ai_summary,
        "cooccur_matrix": cooccur_matrix,
        "cooccur_query_pool_rows": cooccur_query_pool_rows,
        "unique_within_assessed": unique_within_assessed,
        "track1_summary": track1_summary,
        "track1_bands": t1_bands,
        "track2_bands_strict": t2_bands_strict,
        "track2_bands_exp_inc": t2_bands_exp_inc,
        "track2_bands_ident": t2_bands_ident,
        "track2_bands_inc": t2_bands_inc,
        "track3_evidence": track3_evidence,
        "codex_provenance": codex_prov,
    }


def _summarize_track3_v4_evidence(
    v4_ev: Dict[str, Any],
    pp_rarity_extra: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute EVERY Track 3 metric, range, model count, and provenance dynamically from evidence JSONs (zero hardcoding)."""
    out: Dict[str, Dict[str, Any]] = {}
    src_meta = v4_ev.get("_source_meta", {})

    def _prov_entry(keys: Sequence[str], json_paths: Sequence[str], metric: str, split: str, protocol: str, agg: str) -> Dict[str, Any]:
        return {
            "source_files": [src_meta.get(k, {}).get("path", k) for k in keys if k in v4_ev],
            "source_sha256s": {k: src_meta.get(k, {}).get("sha256") for k in keys if k in v4_ev},
            "json_paths": list(json_paths),
            "metric": metric,
            "split": split,
            "protocol": protocol,
            "aggregation": agg,
        }

    def _missing_entry(fid: str, unit_desc: str, missing_keys: Sequence[str], datasets: str) -> Dict[str, Any]:
        return {
            "F_id": fid,
            "evidence_status": "missing_evidence",
            "missing_sources": list(missing_keys),
            "rank_status": f"missing_evidence ({unit_desc})",
            "N_total": None,
            "N_applicable": None,
            "N_assessed": None,
            "effect_value": None,
            "summary_str": f"NA (missing evidence source: {', '.join(missing_keys)})",
            "strong_cohort_note": f"NA (missing source: {', '.join(missing_keys)})",
            "evaluated_models": None,
            "affected_models": None,
            "datasets": datasets,
            "label_source": "missing_evidence",
            "evidence_provenance": _prov_entry([], [], "NA", "NA", "NA", "NA"),
        }

    j03 = v4_ev.get("j03_gme_summary.json")
    j08 = v4_ev.get("j08_aggregate_summary.json")
    j13 = v4_ev.get("j13_e16_aggregate_summary.json")
    j13_lock = v4_ev.get("j13_domain_lock.json")
    e01 = v4_ev.get("e01_density_controlled.json")
    e03 = v4_ev.get("e03_rarity_nesting.json")
    f16 = v4_ev.get("f16_gme_csls.json")
    f17 = v4_ev.get("f17_dev_calibrated_detector.json")
    v3_pp = v4_ev.get("v3_gme_pinpoint_full_summary.json")
    v2_e14 = v4_ev.get("v2_e14_specialists")
    v2_e12 = v4_ev.get("v2_e12_pinpoint_specialists")
    v2_e06 = v4_ev.get("v2_e06_fiq_specialists")
    v2_e03_pp = v4_ev.get("v2_e03_pinpoint_specialists")

    # F05: Attribute Misbinding (J08 f05_binding)
    if isinstance(j08, dict) and isinstance(j08.get("f05_binding"), dict) and j08["f05_binding"]:
        f05_d = j08["f05_binding"]
        models_f05 = sorted(f05_d.keys())
        drops_pp: List[float] = []
        n_ep_vals: List[int] = []
        aff_m = 0
        per_m_strs: List[str] = []
        for mk in models_f05:
            md = f05_d[mk]
            ab_drop = float(md["dual_swap_AB"]["acc"]) - float(md["dual_orig_AB"]["acc"])
            ba_drop = float(md["dual_swap_BA"]["acc"]) - float(md["dual_orig_BA"]["acc"])
            drops_pp.extend([100.0 * ab_drop, 100.0 * ba_drop])
            n_ep_vals.append(int(md["dual_swap_AB"]["n"]))
            if ab_drop < -0.05 or ba_drop < -0.05:
                aff_m += 1
            per_m_strs.append(f"{mk}: AB {100*ab_drop:+.1f}pp / BA {100*ba_drop:+.1f}pp")
        n_ep = n_ep_vals[0] if n_ep_vals else 0
        sem_st = str(j08.get("semantic_status", "unknown"))
        out["F05"] = {
            "F_id": "F05",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"cohort_only_paired_contrast (n={n_ep} FIQ dual_swap)",
            "N_total": n_ep, "N_applicable": n_ep, "N_assessed": n_ep,
            "effect_value": round(min(drops_pp) / 100.0, 4),
            "summary_str": (
                f"FIQ J08 dual_swap vs dual_orig (n={n_ep}, {len(models_f05)} models): "
                f"drop {min(drops_pp):+.2f}pp..{max(drops_pp):+.2f}pp ({'; '.join(per_m_strs)}; status={sem_st})"
            ),
            "strong_cohort_note": f"{aff_m}/{len(models_f05)} strong models ({', '.join(models_f05)}) drop >5pp under dual_swap",
            "evaluated_models": len(models_f05),
            "affected_models": aff_m,
            "datasets": "fashioniq",
            "label_source": "v4_j08_official_paired_contrast",
            "evidence_provenance": _prov_entry(
                ["j08_aggregate_summary.json"],
                ["f05_binding.<model>.dual_orig_{AB,BA}.acc", "f05_binding.<model>.dual_swap_{AB,BA}.acc"],
                "paired_accuracy_drop_dual_swap_minus_dual_orig",
                f"fashioniq_e09_n{n_ep}",
                "paired_4candidate_contrast",
                "min_max_across_models_and_AB_BA_orders",
            ),
        }
    else:
        out["F05"] = _missing_entry("F05", "FIQ dual_swap", ["j08_aggregate_summary.json:f05_binding"], "fashioniq")

    # F06: Caption Primacy Bias (J08 f06_order_attr — DO NOT claim zero effect from high p!)
    if isinstance(j08, dict) and isinstance(j08.get("f06_order_attr"), dict) and j08["f06_order_attr"]:
        f06_d = j08["f06_order_attr"]
        models_f06 = sorted(f06_d.keys())
        diffs: List[float] = []
        pvals: List[float] = []
        ci_los: List[float] = []
        ci_his: List[float] = []
        fam_names: Set[str] = set()
        n_ep_list: List[int] = []
        sig_models = 0
        for mk in models_f06:
            by_af = f06_d[mk].get("by_attribute_family", {})
            m_sig = False
            for af, ad in sorted(by_af.items()):
                fam_names.add(af)
                n_ep_list.append(int(ad["n_episodes"]))
                ac = ad["acc_contrast_AB_minus_BA"]
                diffs.append(float(ac["mean"]))
                pvals.append(float(ac["p_value_two_sided"]))
                ci_los.append(float(ac["ci_low"]))
                ci_his.append(float(ac["ci_high"]))
                if float(ac["p_value_two_sided"]) < 0.05:
                    m_sig = True
            if m_sig:
                sig_models += 1
        n_per_fam = n_ep_list[0] if n_ep_list else 0
        n_total_f06 = n_per_fam * max(len(fam_names), 1)
        out["F06"] = {
            "F_id": "F06",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"cohort_only_paired_contrast (n={n_per_fam}x{len(fam_names)} FIQ AB-BA)",
            "N_total": n_total_f06, "N_applicable": n_total_f06, "N_assessed": n_total_f06,
            "effect_value": round(max(abs(x) for x in diffs), 4) if diffs else None,
            "summary_str": (
                f"FIQ J08 balanced AB-BA ({', '.join(sorted(fam_names))}, n={n_per_fam}/fam, {len(models_f06)} models): "
                f"AB-BA diff {100*min(diffs):+.2f}pp..{100*max(diffs):+.2f}pp, 95% CI spanning [{100*min(ci_los):+.2f}pp, {100*max(ci_his):+.2f}pp], "
                f"p={min(pvals):.4f}..{max(pvals):.4f} (inconclusive / no p<0.05 order effect detected; wide CIs do not prove zero effect)"
            ),
            "strong_cohort_note": f"{sig_models}/{len(models_f06)} models reach p<0.05 across balanced families (wide CIs; cannot rule out small effects)",
            "evaluated_models": len(models_f06),
            "affected_models": sig_models,
            "datasets": "fashioniq",
            "label_source": "v4_j08_official_paired_contrast",
            "evidence_provenance": _prov_entry(
                ["j08_aggregate_summary.json"],
                ["f06_order_attr.<model>.by_attribute_family.<fam>.acc_contrast_AB_minus_BA.{mean,ci_low,ci_high,p_value_two_sided}"],
                "paired_accuracy_contrast_AB_minus_BA",
                f"fashioniq_j08_n{n_per_fam}x{len(fam_names)}",
                "balanced_AB_BA_order_swap",
                "range_across_models_and_attribute_families",
            ),
        }
    else:
        out["F06"] = _missing_entry("F06", "FIQ AB-BA order swap", ["j08_aggregate_summary.json:f06_order_attr"], "fashioniq")

    # F07: Pseudo-Relative Reasoning (J08 f07_f20_non_color separating pattern_print vs sleeve_length + v2 E06 ladder)
    if isinstance(j08, dict) and isinstance(j08.get("f07_f20_non_color"), dict) and j08["f07_f20_non_color"]:
        f07_d = j08["f07_f20_non_color"]
        models_f07 = sorted(f07_d.keys())
        pat_drops, slv_drops = [], []
        n_ep_f07 = 0
        sem_rel_set: Set[str] = set()
        aff_f07 = 0
        for mk in models_f07:
            md = f07_d[mk]
            p_exp = float(md["pattern_print"]["explicit_has_B"]["hit_in_has_B"])
            p_rel = float(md["pattern_print"]["relative_more_B"]["hit_in_has_B"])
            s_exp = float(md["sleeve_length"]["explicit_has_B"]["hit_in_has_B"])
            s_rel = float(md["sleeve_length"]["relative_more_B"]["hit_in_has_B"])
            n_ep_f07 = int(md["pattern_print"]["relative_more_B"]["n"])
            sem_rel_set.add(str(md["pattern_print"]["relative_more_B"].get("semantic_status", "unknown")))
            pat_drops.append(p_rel - p_exp)
            slv_drops.append(s_rel - s_exp)
            if (p_rel - p_exp) < -0.05 or (s_rel - s_exp) < -0.05:
                aff_f07 += 1
        e06_note = ""
        eval_m_f07 = len(models_f07)
        aff_m_f07 = aff_f07
        prov_keys = ["j08_aggregate_summary.json"]
        if isinstance(v2_e06, dict) and v2_e06:
            prov_keys.append("v2_e06_fiq_specialists")
            flip_by_m: Dict[str, float] = {}
            for mk_e06, d_e06 in sorted(v2_e06.items()):
                if isinstance(d_e06.get("disjoint_1step_ladder"), dict) and "multimodal" in d_e06["disjoint_1step_ladder"]:
                    flip_by_m[mk_e06] = float(d_e06["disjoint_1step_ladder"]["multimodal"]["valid_forced_flip_80_vs_40"])
                elif isinstance(d_e06.get("by_category"), dict):
                    cat_flips = [
                        float(cd["disjoint_1step_ladder"]["multimodal"]["valid_forced_flip_80_vs_40"])
                        for cd in d_e06["by_category"].values()
                        if isinstance(cd, dict)
                        and isinstance(cd.get("disjoint_1step_ladder"), dict)
                        and "multimodal" in cd["disjoint_1step_ladder"]
                    ]
                    if cat_flips:
                        flip_by_m[mk_e06] = float(np.mean(cat_flips))
            if flip_by_m:
                flip_vals = list(flip_by_m.values())
                e06_note = f"; v2 E06 1-step ladder (n=120, {len(flip_vals)} spec) valid_forced_flip={100*min(flip_vals):.1f}%..{100*max(flip_vals):.1f}%"
                eval_m_f07 = len(set(flip_by_m.keys()) | set(models_f07))
                aff_m_f07 = len(
                    {k for k, v in flip_by_m.items() if v < 0.25}
                    | {mk for mk, d in zip(models_f07, pat_drops) if d < -0.05}
                )
        out["F07"] = {
            "F_id": "F07",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"cohort_only_paired_contrast (n={n_ep_f07}x2 FIQ relative_more_B)",
            "N_total": n_ep_f07 * 2, "N_applicable": n_ep_f07 * 2, "N_assessed": n_ep_f07 * 2,
            "effect_value": round(float(np.mean(pat_drops)), 4),
            "summary_str": (
                f"FIQ J08 relative_more_B vs explicit_has_B (n={n_ep_f07}/fam, {len(models_f07)} models; semantic={','.join(sorted(sem_rel_set))}): "
                f"pattern_print {100*min(pat_drops):+.2f}pp..{100*max(pat_drops):+.2f}pp; "
                f"sleeve_length {100*min(slv_drops):+.2f}pp..{100*max(slv_drops):+.2f}pp{e06_note}"
            ),
            "strong_cohort_note": f"{aff_f07}/{len(models_f07)} strong models drop >5pp on pattern_print; sleeve_length gap smaller ({100*min(slv_drops):+.1f}..{100*max(slv_drops):+.1f}pp)",
            "evaluated_models": eval_m_f07,
            "affected_models": aff_m_f07,
            "datasets": "fashioniq",
            "label_source": "v4_j08_and_v2_e06" if e06_note else "v4_j08_official_paired_contrast",
            "evidence_provenance": _prov_entry(
                prov_keys,
                ["f07_f20_non_color.<model>.{pattern_print,sleeve_length}.{explicit_has_B,relative_more_B}.hit_in_has_B"],
                "hit_in_has_B_drop_relative_minus_explicit",
                f"fashioniq_j08_n{n_ep_f07}x2",
                "relative_vs_explicit_4candidate_contrast",
                "separate_ranges_by_attribute_family",
            ),
        }
    else:
        out["F07"] = _missing_entry("F07", "FIQ relative_more_B", ["j08_aggregate_summary.json:f07_f20_non_color"], "fashioniq")

    # F11: Paraphrase Brittleness (J03 e12_paraphrase_266 distinguishing 266-group mean vs 2,620-pair pooled + v2 e12)
    if isinstance(j03, dict) and isinstance(j03.get("e12_paraphrase_266"), dict):
        p11 = j03["e12_paraphrase_266"]
        n_grp = int(p11["n_groups"])
        mean_grp_flip = float(p11["mean_pair_flip_rate"])
        worst_ap10 = float(p11["raw_ap10_worst_across_groups"])
        mean_ap10 = float(p11["raw_ap10_mean_across_groups"])
        fd = p11.get("flip_decomposition", {})
        tot_pairs = int(fd.get("total_pairs", 0))
        ident_pairs = int(fd.get("identical_top1", 0))
        pooled_pair_flip = ((tot_pairs - ident_pairs) / tot_pairs) if tot_pairs > 0 else None
        spec_note = ""
        eval_m_f11 = 1
        aff_m_f11 = 1 if mean_grp_flip > 0.1 else 0
        prov_keys = ["j03_gme_summary.json"]
        if isinstance(v2_e12, dict) and v2_e12:
            prov_keys.append("v2_e12_pinpoint_specialists")
            sp_flips = [
                float(d["official_paraphrase_groups"]["top1_flip_rate_within_group"])
                for d in v2_e12.values()
                if isinstance(d.get("official_paraphrase_groups"), dict)
            ]
            if sp_flips:
                spec_note = f"; 16 spec group-any-flip={100*min(sp_flips):.1f}%..{100*max(sp_flips):.1f}%"
                eval_m_f11 = 1 + len(sp_flips)
                aff_m_f11 = (1 if mean_grp_flip > 0.1 else 0) + sum(1 for x in sp_flips if x > 0.1)
        pooled_s = f"{100*pooled_pair_flip:.2f}% ({tot_pairs - ident_pairs}/{tot_pairs} pairs)" if pooled_pair_flip is not None else "NA"
        out["F11"] = {
            "F_id": "F11",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"not_comparable_unit ({n_grp} paraphrase groups / {tot_pairs:,} pairs)",
            "N_total": n_grp, "N_applicable": n_grp, "N_assessed": n_grp,
            "effect_value": round(mean_grp_flip, 4),
            "summary_str": (
                f"PP E12 ({n_grp} groups, {tot_pairs:,} pairs): GME-2B group-mean pair flip={100*mean_grp_flip:.2f}%, "
                f"pooled pair flip={pooled_s}, raw_AP@10 mean={100*mean_ap10:.2f}% / worst={100*worst_ap10:.2f}%{spec_note}"
            ),
            "strong_cohort_note": f"Observed in GME-2B ({100*mean_grp_flip:.2f}% group-mean pair flip) and {aff_m_f11 - 1}/{max(eval_m_f11 - 1, 0)} specialists",
            "evaluated_models": eval_m_f11,
            "affected_models": aff_m_f11,
            "datasets": "pinpoint",
            "label_source": "v4_j03_and_v2_e12" if spec_note else "v4_j03_gme_summary",
            "evidence_provenance": _prov_entry(
                prov_keys,
                ["e12_paraphrase_266.mean_pair_flip_rate", "e12_paraphrase_266.flip_decomposition.{identical_top1,total_pairs}", "e12_paraphrase_266.raw_ap10_worst_across_groups"],
                "top1_pair_flip_rate_and_raw_AP10",
                f"pinpoint_test_{n_grp}groups_{tot_pairs}pairs",
                "pinpoint_corpus_full_raw",
                "group_mean_and_pooled_pair_rate_kept_distinct",
            ),
        }
    else:
        out["F11"] = _missing_entry("F11", "PinPoint paraphrase groups", ["j03_gme_summary.json:e12_paraphrase_266"], "pinpoint")

    # F15: Large-Scale Retrieval Degradation — strictly separate Construct A (within-query gallery-size scaling)
    # from Construct B (between-query known-positive rarity at fixed 109.6k); NEVER unconditionally increment aff_m_f15
    # and NEVER overwrite effect_value with an absolute single-scale accuracy metric!
    if isinstance(e03, dict) and isinstance(e03.get("strata"), dict) and e03["strata"]:
        strata = e03["strata"]
        sp_models = sorted(strata.keys())
        r1_12 = {m: float(strata[m]["known_pos_1_2"]["mean"]) for m in sp_models}
        r1_gt5 = {m: float(strata[m]["known_pos_gt5"]["mean"]) for m in sp_models}
        min_12_m, min_12_v = min(r1_12.items(), key=lambda kv: kv[1])
        max_12_m, max_12_v = max(r1_12.items(), key=lambda kv: kv[1])
        min_gt5_m, min_gt5_v = min(r1_gt5.items(), key=lambda kv: kv[1])
        max_gt5_m, max_gt5_v = max(r1_gt5.items(), key=lambda kv: kv[1])
        aff_sp_rarity_raw = sum(1 for m in sp_models if r1_12[m] < r1_gt5[m])

        prov_keys = ["e03_rarity_nesting.json"]
        json_paths_f15 = [
            "strata.<model>.known_pos_1_2.mean",
            "strata.<model>.known_pos_gt5.mean",
        ]
        n_pp = 1337

        # Construct A1: 16-specialist prefix-nested gallery scaling (1k -> 109.6k, noref) from v2_e03_pinpoint_specialists
        scaling_parts: List[str] = []
        sp_scale_drops: Dict[str, float] = {}
        sp_scale_r1k: List[float] = []
        sp_scale_rfull: List[float] = []
        sp_scale_zp1k: List[float] = []
        sp_scale_zpfull: List[float] = []
        if isinstance(v2_e03_pp, dict) and v2_e03_pp:
            prov_keys.append("v2_e03_pinpoint_specialists")
            json_paths_f15.append("v2_e03_pinpoint_specialists.<model>.by_mode.random.{1000,109598}.{R@1,ZeroPos@10,null_a_gap_ZeroPos10}")
            for mk_s, md_s in sorted(v2_e03_pp.items()):
                rand_m = (md_s.get("by_mode") or {}).get("random") or {}
                if "1000" in rand_m and "109598" in rand_m:
                    v1k = float(rand_m["1000"]["R@1"])
                    vfull = float(rand_m["109598"]["R@1"])
                    sp_scale_drops[mk_s] = vfull - v1k
                    sp_scale_r1k.append(v1k)
                    sp_scale_rfull.append(vfull)
                    sp_scale_zp1k.append(float(rand_m["1000"]["ZeroPos@10"]))
                    sp_scale_zpfull.append(float(rand_m["109598"]["ZeroPos@10"]))
            if sp_scale_drops:
                n_sp_drop = sum(1 for d in sp_scale_drops.values() if d < 0.0)
                scaling_parts.append(
                    f"[Scaling A] {len(sp_scale_drops)} spec PP prefix-nested 1k->109.6k (n=450, noref): "
                    f"med R@1 {100*float(np.median(sp_scale_r1k)):.2f}%->{100*float(np.median(sp_scale_rfull)):.2f}% "
                    f"(ΔR@1 {100*min(sp_scale_drops.values()):+.2f}pp..{100*max(sp_scale_drops.values()):+.2f}pp, {n_sp_drop}/{len(sp_scale_drops)} drop; "
                    f"med ZeroPos@10 {100*float(np.median(sp_scale_zp1k)):.2f}%->{100*float(np.median(sp_scale_zpfull)):.2f}%; "
                    f"Null A exact hypergeometric gap ~0.00pp = combinatorial tail dilution)"
                )

        # Construct A2: GME-2B 2-point scaling (corpus_test_parity 8.6k -> corpus_full 109.6k, separate protocol, no Null A/B)
        eval_m_f15 = len(sp_scale_drops) if sp_scale_drops else len(sp_models)
        aff_m_f15 = sum(1 for d in sp_scale_drops.values() if d < 0.0) if sp_scale_drops else aff_sp_rarity_raw
        gme_scale_note = ""
        gme_scale_checked = False
        gme_scale_dropped = False
        if isinstance(v3_pp, dict) and isinstance(v3_pp.get("gallery_metrics_corpus_full"), dict):
            prov_keys.append("v3_gme_pinpoint_full_summary.json")
            gm = v3_pp["gallery_metrics_corpus_full"]["multimodal"]
            n_pp = int(v3_pp.get("n_test_queries", 1337))
            nr_map_full = float(gm["noref_mAP@10"]["mean"])
            nr_r1_full = float(gm["noref_R@1"]["mean"])
            raw_r1_full = float(gm["raw_R@1"]["mean"])
            ctp_mm = ((v3_pp.get("corpus_test_parity") or {}).get("v3_metrics") or {}).get("multimodal")
            if isinstance(ctp_mm, dict) and "noref_mAP@10" in ctp_mm and "noref_R@1" in ctp_mm:
                json_paths_f15.append("corpus_test_parity.v3_metrics.multimodal.{noref_mAP@10,noref_R@1,raw_R@1}")
                json_paths_f15.append("gallery_metrics_corpus_full.multimodal.{noref_mAP@10,noref_R@1,raw_R@1}.mean")
                nr_map_8k = float(ctp_mm["noref_mAP@10"])
                nr_r1_8k = float(ctp_mm["noref_R@1"])
                raw_r1_8k = float(ctp_mm.get("raw_R@1", raw_r1_full))
                d_nr_map = nr_map_full - nr_map_8k
                d_nr_r1 = nr_r1_full - nr_r1_8k
                d_raw_r1 = raw_r1_full - raw_r1_8k
                gme_scale_checked = True
                # Strictly data-driven check: GME-2B counted affected on scaling ONLY if both noref mAP@10 and noref R@1 drop!
                gme_scale_dropped = (d_nr_map < 0.0) and (d_nr_r1 < 0.0)
                eval_m_f15 += 1
                if gme_scale_dropped:
                    aff_m_f15 += 1
                gme_scale_note = (
                    f"; GME-2B 2-point scaling 8.6k->109.6k (n={n_pp}, separate protocol, no Null A/B): "
                    f"noref mAP@10 {100*nr_map_8k:.2f}%->{100*nr_map_full:.2f}% ({100*d_nr_map:+.2f}pp), "
                    f"noref R@1 {100*nr_r1_8k:.2f}%->{100*nr_r1_full:.2f}% ({100*d_nr_r1:+.2f}pp), "
                    f"raw R@1 {100*raw_r1_8k:.2f}%->{100*raw_r1_full:.2f}% ({100*d_raw_r1:+.2f}pp)"
                )
            else:
                json_paths_f15.append("gallery_metrics_corpus_full.multimodal.{noref_mAP@10,noref_R@1,raw_R@1}.mean")
                gme_scale_note = (
                    f"; GME-2B 109.6k single-scale only (no 8.6k baseline -> not added to scaling affected count): "
                    f"noref mAP@10={100*nr_map_full:.2f}%, noref R@1={100*nr_r1_full:.2f}%"
                )

        # Construct B: Between-query known-positive rarity at fixed 109.6k (separate observational stratification, confounded!)
        rarity_gme_txt = ""
        rarity_noref_note = ""
        if isinstance(pp_rarity_extra, dict):
            g_rar = pp_rarity_extra.get("v07_gme_2b")
            if g_rar:
                rarity_gme_txt = (
                    f"; GME-2B 109.6k rarity (n={g_rar['n_1_2']} vs {g_rar['n_gt5']}): "
                    f"raw R@1 {100*g_rar['r1_raw_1_2']:.2f}% vs {100*g_rar['r1_raw_gt5']:.2f}%, "
                    f"noref R@1 {100*g_rar['r1_noref_1_2']:.2f}% vs {100*g_rar['r1_noref_gt5']:.2f}%, "
                    f"noref mAP@10 {100*g_rar['map10_noref_1_2']:.2f}% vs {100*g_rar['map10_noref_gt5']:.2f}%"
                )
            n_m_nr_lower = sum(1 for v in pp_rarity_extra.values() if v["map10_noref_1_2"] < v["map10_noref_gt5"])
            rarity_noref_note = f" (under noref mAP@10, {n_m_nr_lower}/{len(pp_rarity_extra)} models lower on 1-2 pos; confounded by 8.5x positive multiplicity, raw RefCopy@1, category mix & incomplete qrels)"

        rarity_txt = (
            f"[Rarity B, fixed 109.6k observational] {len(sp_models)} spec E03 R@1_raw: "
            f"known_pos_1_2={100*min_12_v:.2f}%..{100*max_12_v:.2f}% ({min_12_m}..{max_12_m}) vs "
            f"known_pos_gt5={100*min_gt5_v:.2f}%..{100*max_gt5_v:.2f}% ({min_gt5_m}={100*min_gt5_v:.2f}%"
            + (f", dcnet={100*r1_gt5['dcnet']:.2f}%" if "dcnet" in r1_gt5 else "")
            + f"..{max_gt5_m}={100*max_gt5_v:.2f}%){rarity_gme_txt}{rarity_noref_note}"
        )

        # Invariant effect_value (negative = degradation): NEVER overwritten by GME absolute accuracy!
        if sp_scale_drops:
            eff_f15 = round(float(np.mean(list(sp_scale_drops.values()))), 4)
            eff_metric_f15 = "specialist_mean_delta_R@1_noref_1k_to_109k"
            summary_f15 = f"{'; '.join(scaling_parts)}{gme_scale_note}; {rarity_txt}"
        else:
            eff_f15 = round(float(np.mean([r1_12[m] - r1_gt5[m] for m in sp_models])), 4)
            eff_metric_f15 = "specialist_mean_delta_R@1_raw_rarity_1_2_minus_gt5"
            summary_f15 = f"{rarity_txt}{gme_scale_note}"

        if sp_scale_drops:
            strong_note_f15 = (
                f"Gallery scaling: {sum(1 for d in sp_scale_drops.values() if d < 0)}/{len(sp_scale_drops)} spec drop 1k->109.6k noref (tracks Null A tail dilution)"
                + (
                    f" + GME-2B {'drops' if gme_scale_dropped else 'does NOT drop'} 8.6k->109.6k noref (2-point protocol)"
                    if gme_scale_checked else ""
                )
                + f"; Rarity separated ({aff_sp_rarity_raw}/{len(sp_models)} spec R@1_raw; multi-positive & incomplete-qrel confounds)"
            )
        else:
            strong_note_f15 = (
                f"{aff_sp_rarity_raw}/{len(sp_models)} spec lower R@1_raw on 1-2 pos vs >5 pos (multi-positive & incomplete-qrel confounds)"
                + (
                    f"; GME-2B {'drops' if gme_scale_dropped else 'does NOT drop'} 8.6k->109.6k noref (2-point protocol)"
                    if gme_scale_checked else ""
                )
            )

        out["F15"] = {
            "F_id": "F15",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"not_comparable_unit (gallery scaling & rarity separated, {eval_m_f15} models)",
            "N_total": n_pp, "N_applicable": n_pp, "N_assessed": n_pp,
            "effect_value": eff_f15,
            "summary_str": summary_f15,
            "strong_cohort_note": strong_note_f15,
            "evaluated_models": eval_m_f15,
            "affected_models": aff_m_f15,
            "datasets": "pinpoint",
            "affected_datasets": "pinpoint" if aff_m_f15 > 0 else "",
            "label_source": "v2_e03_v4_rarity_and_v3_gme_scaling" if (sp_scale_drops and gme_scale_checked) else ("v4_e03_and_v3_gme_pp_full" if gme_scale_note else "v4_e03_rarity_nesting"),
            "evidence_provenance": _prov_entry(
                prov_keys,
                json_paths_f15,
                eff_metric_f15,
                f"pinpoint_test_n{n_pp}_gallery109598",
                "scaling_1k_and_8.6k_to_109.6k_separated_from_fixed_109.6k_rarity",
                "separate_16_specialists_and_GME_no_metric_conflation",
            ),
        }
    else:
        out["F15"] = _missing_entry("F15", "PinPoint 109.6k scaling & rarity", ["e03_rarity_nesting.json"], "pinpoint")

    # F16: Embedding Hubness & CSLS — parse actual schema ("csls_nontransductive" + FashionIQ per-category by_category),
    # report strictly separated by dataset, metric, and protocol; NEVER conflate hubness incidence with uncalibrated CSLS delta
    # into a single bogus 0/17 or 16/17 breadth count!
    if isinstance(f16, dict) and "edir" in f16 and "pinpoint" in f16:
        g_ed = f16["edir"]["delta_R@1_csls_minus_cos"]
        g_pp_raw = f16["pinpoint"]["raw"]["delta_R@1_csls_minus_cos"]
        g_pp_nr = f16["pinpoint"]["noref"]["delta_R@1_csls_minus_cos"]
        g_pp_nr_map = f16["pinpoint"]["noref"].get("delta_mAP@10_csls_minus_cos")
        n_tot_f16 = int(f16["edir"]["n_test_queries"]) + int(f16["pinpoint"]["raw"]["n_test_queries"])
        sp_parts: List[str] = []
        sp_short_notes: List[str] = []
        eval_m_f16 = 1
        prov_keys = ["f16_gme_csls.json"]
        ds_list_f16 = ["edir", "pinpoint"]
        if isinstance(v2_e14, dict) and v2_e14:
            prov_keys.append("v2_e14_specialists")
            sp_models_set: Set[str] = set()
            for ds_k in ("edir", "pinpoint", "fashioniq"):
                m_map = v2_e14.get(ds_k, {})
                if not m_map:
                    continue
                if ds_k not in ds_list_f16:
                    ds_list_f16.append(ds_k)
                dr1_list: List[float] = []
                dr10_list: List[float] = []
                dmap_list: List[float] = []
                dhub_list: List[float] = []
                dgini_list: List[float] = []
                scopes: Set[str] = set()
                n_per_cat = 0
                for mk, md in sorted(m_map.items()):
                    sp_models_set.add(mk)
                    if "methods" in md and isinstance(md["methods"], dict):
                        scopes.add(str(md.get("transductive_scope", "unknown")))
                        meths = md["methods"]
                        if "raw" in meths and "csls_nontransductive" in meths:
                            raw_m = meths["raw"]
                            csls_m = meths["csls_nontransductive"]
                            dr1_list.append(float(csls_m["R@1"]) - float(raw_m["R@1"]))
                            dr10_list.append(float(csls_m["R@10"]) - float(raw_m["R@10"]))
                            dmap_list.append(float(csls_m["mAP@10"]) - float(raw_m["mAP@10"]))
                            if "fixed_dev_hub_share" in raw_m and "fixed_dev_hub_share" in csls_m:
                                dhub_list.append(float(csls_m["fixed_dev_hub_share"]) - float(raw_m["fixed_dev_hub_share"]))
                            if "k10_occurrence_gini" in raw_m and "k10_occurrence_gini" in csls_m:
                                dgini_list.append(float(csls_m["k10_occurrence_gini"]) - float(raw_m["k10_occurrence_gini"]))
                    elif isinstance(md.get("by_category"), dict):
                        n_per_cat += 1
                        cat_w, c_dr1, c_dr10, c_dmap, c_dhub, c_dgini = [], [], [], [], [], []
                        for cd in md["by_category"].values():
                            if not isinstance(cd, dict):
                                continue
                            scopes.add(str(cd.get("transductive_scope", "unknown")))
                            meths = cd.get("methods", {})
                            if "raw" in meths and "csls_nontransductive" in meths:
                                w_q = float(cd.get("n_eval_queries", 1))
                                raw_m = meths["raw"]
                                csls_m = meths["csls_nontransductive"]
                                cat_w.append(w_q)
                                c_dr1.append(float(csls_m["R@1"]) - float(raw_m["R@1"]))
                                c_dr10.append(float(csls_m["R@10"]) - float(raw_m["R@10"]))
                                c_dmap.append(float(csls_m["mAP@10"]) - float(raw_m["mAP@10"]))
                                if "fixed_dev_hub_share" in raw_m and "fixed_dev_hub_share" in csls_m:
                                    c_dhub.append(float(csls_m["fixed_dev_hub_share"]) - float(raw_m["fixed_dev_hub_share"]))
                                if "k10_occurrence_gini" in raw_m and "k10_occurrence_gini" in csls_m:
                                    c_dgini.append(float(csls_m["k10_occurrence_gini"]) - float(raw_m["k10_occurrence_gini"]))
                        if cat_w:
                            w_arr_c = np.asarray(cat_w, dtype=np.float64)
                            w_sum_c = float(np.sum(w_arr_c))
                            dr1_list.append(float(np.sum(w_arr_c * np.asarray(c_dr1)) / w_sum_c))
                            dr10_list.append(float(np.sum(w_arr_c * np.asarray(c_dr10)) / w_sum_c))
                            dmap_list.append(float(np.sum(w_arr_c * np.asarray(c_dmap)) / w_sum_c))
                            if len(c_dhub) == len(cat_w):
                                dhub_list.append(float(np.sum(w_arr_c * np.asarray(c_dhub)) / w_sum_c))
                            if len(c_dgini) == len(cat_w):
                                dgini_list.append(float(np.sum(w_arr_c * np.asarray(c_dgini)) / w_sum_c))
                if dr1_list:
                    n_m_ds = len(dr1_list)
                    n_r1_pos = sum(1 for d in dr1_list if d > 0.0)
                    n_r10_pos = sum(1 for d in dr10_list if d > 0.0)
                    n_map_pos = sum(1 for d in dmap_list if d > 0.0)
                    n_hub_dn = sum(1 for d in dhub_list if d < 0.0)
                    n_gini_dn = sum(1 for d in dgini_list if d < 0.0)
                    scope_s = ",".join(sorted(scopes)) if scopes else "unknown"
                    if ds_k == "fashioniq":
                        cat_note = f", {n_per_cat} per-cat ckpt" if n_per_cat else ""
                        sp_parts.append(
                            f"spec FIQ ({scope_s}, strict_nontransductive=False, n={n_m_ds}{cat_note}, no GME, no CIs): "
                            f"ΔR@10 med {100*float(np.median(dr10_list)):+.2f}pp ({n_r10_pos}/{n_m_ds} >0), "
                            f"ΔR@1 med {100*float(np.median(dr1_list)):+.2f}pp ({n_r1_pos}/{n_m_ds} >0), "
                            f"ΔmAP@10 med {100*float(np.median(dmap_list)):+.2f}pp ({n_map_pos}/{n_m_ds} >0), "
                            f"Gini↓ {n_gini_dn}/{len(dgini_list)} & fixed_dev_hub↓ {n_hub_dn}/{len(dhub_list)}"
                        )
                        sp_short_notes.append(f"FIQ {scope_s} ({n_r10_pos}/{n_m_ds} ΔR@10>0, {n_gini_dn}/{len(dgini_list)} Gini↓)")
                    elif ds_k == "pinpoint":
                        sp_parts.append(
                            f"spec PP raw ({scope_s}, n={n_m_ds}, raw only, no CIs): "
                            f"ΔR@1 med {100*float(np.median(dr1_list)):+.2f}pp / mean {100*float(np.mean(dr1_list)):+.2f}pp ({n_r1_pos}/{n_m_ds} >0), "
                            f"ΔmAP@10 med {100*float(np.median(dmap_list)):+.2f}pp ({n_map_pos}/{n_m_ds} >0), "
                            f"fixed_dev_hub↓ {n_hub_dn}/{len(dhub_list)}"
                        )
                        sp_short_notes.append(f"PP raw ({n_r1_pos}/{n_m_ds} ΔR@1>0, {n_map_pos}/{n_m_ds} ΔmAP@10>0; noref untested)")
                    else:
                        sp_parts.append(
                            f"spec EDIR ({scope_s}, n={n_m_ds}, no CIs): "
                            f"ΔR@1 med {100*float(np.median(dr1_list)):+.2f}pp / mean {100*float(np.mean(dr1_list)):+.2f}pp ({n_r1_pos}/{n_m_ds} >0), "
                            f"fixed_dev_hub↓ {n_hub_dn}/{len(dhub_list)}"
                        )
                        sp_short_notes.append(f"EDIR ({n_r1_pos}/{n_m_ds} ΔR@1>0)")
            eval_m_f16 = 1 + len(sp_models_set)
        sp_txt = ("; " + "; ".join(sp_parts)) if sp_parts else ""
        sp_short_txt = ("; specialists: " + "; ".join(sp_short_notes)) if sp_short_notes else "; specialists not loaded"
        g_nr_map_txt = (
            f" (ΔmAP@10 {100*float(g_pp_nr_map['mean']):+.2f}pp, p={float(g_pp_nr_map['p_value_two_sided']):.4f})"
            if isinstance(g_pp_nr_map, dict)
            else ""
        )
        out["F16"] = {
            "F_id": "F16",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": "not_comparable_unit (hubness & CSLS k=10 split by dataset/protocol)",
            "N_total": n_tot_f16, "N_applicable": n_tot_f16, "N_assessed": n_tot_f16,
            "effect_value": round(float(g_ed["mean"]), 4),
            "summary_str": (
                f"GME-2B strict non-transductive CSLS k=10 ΔR@1 (no FIQ): "
                f"EDIR {100*float(g_ed['mean']):+.2f}pp (p={float(g_ed['p_value_two_sided']):.4f}), "
                f"PP raw {100*float(g_pp_raw['mean']):+.2f}pp (p={float(g_pp_raw['p_value_two_sided']):.4f}), "
                f"PP noref {100*float(g_pp_nr['mean']):+.2f}pp (p={float(g_pp_nr['p_value_two_sided']):.4f}){g_nr_map_txt}{sp_txt}"
            ),
            "strong_cohort_note": (
                "Protocol-split (no single pooled X/17 affected count: CSLS gain != hubness incidence & specialist deltas lack p-values): "
                f"GME-2B shows non-sig ΔR@1 drops on EDIR/PP (FIQ untested){sp_short_txt}"
            ),
            "evaluated_models": eval_m_f16,
            "affected_models": None,
            "datasets": ",".join(ds_list_f16),
            "affected_datasets": "",
            "label_source": "v4_f16_gme_csls_and_v2_e14" if sp_parts else "v4_f16_gme_csls",
            "evidence_provenance": _prov_entry(
                prov_keys,
                [
                    "edir.delta_R@1_csls_minus_cos",
                    "pinpoint.{raw,noref}.delta_{R@1,mAP@10}_csls_minus_cos",
                    "v2_e14_specialists.<ds>.<model>.{methods,by_category.<cat>.methods}.{raw,csls_nontransductive}.{R@1,R@10,mAP@10,fixed_dev_hub_share,k10_occurrence_gini}",
                ],
                "delta_csls_nontransductive_minus_raw_and_hubness_split_by_protocol",
                "edir_1003_pinpoint_1337_fiq_4169_separated",
                "strict_nontransductive_EDIR_PP_vs_transductive_val_gallery_FIQ",
                "per_dataset_metric_and_protocol_no_pooled_affected_count",
            ),
        }
    else:
        out["F16"] = _missing_entry("F16", "CSLS hubness", ["f16_gme_csls.json"], "edir,pinpoint")

    # F17: Uncertainty Blindness (f17_dev_calibrated_detector.json — match AUROC & FAR@TPR80 strictly within same protocol!)
    if isinstance(f17, dict) and isinstance(f17.get("datasets"), dict) and "gme_edir" in f17["datasets"]:
        ds17 = f17["datasets"]
        ed17 = ds17["gme_edir"]
        ppr17 = ds17["gme_pinpoint_109k"]
        ppn17 = ds17["gme_pinpoint_109k_noref"]
        sp17 = ds17.get("specialists_e15_part_a", {})
        sp_ed_m = sorted(sp17.get("edir", {}).keys())
        sp_ed_auroc = [float(sp17["edir"][m]["auroc_margin"]) for m in sp_ed_m]
        sp_pp_m = sorted(sp17.get("pinpoint", {}).keys())
        sp_pp_auroc = [float(sp17["pinpoint"][m]["auroc_margin"]) for m in sp_pp_m]
        n_eval_m17 = 1 + len(set(sp_ed_m) | set(sp_pp_m))
        n_aff_m17 = (1 if float(ed17["logreg_auroc"]) < 0.75 else 0) + sum(
            1 for m in set(sp_ed_m) | set(sp_pp_m)
            if float(sp17.get("edir", {}).get(m, {}).get("auroc_margin", 1.0)) < 0.75
            or float(sp17.get("pinpoint", {}).get(m, {}).get("auroc_margin", 1.0)) < 0.75
        )
        n_tot_17 = int(ed17["n_test"]) + int(ppr17["n_test"])
        sp_txt17 = ""
        if sp_ed_auroc and sp_pp_auroc:
            sp_txt17 = f"; 16 spec margin-AUROC: EDIR {min(sp_ed_auroc):.4f}..{max(sp_ed_auroc):.4f}, PP {min(sp_pp_auroc):.4f}..{max(sp_pp_auroc):.4f}"
        out["F17"] = {
            "F_id": "F17",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": "not_comparable_unit (AUROC & FAR@TPR80 calibration)",
            "N_total": n_tot_17, "N_applicable": n_tot_17, "N_assessed": n_tot_17,
            "effect_value": round(float(ed17["logreg_auroc"]), 4),
            "summary_str": (
                f"GME-2B dev-calibrated logreg (protocol-matched): "
                f"EDIR AUROC={float(ed17['logreg_auroc']):.4f} / FAR@TPR80={100*float(ed17['logreg_far_at_tpr80']):.2f}%; "
                f"PP raw AUROC={float(ppr17['logreg_auroc']):.4f} / FAR@TPR80={100*float(ppr17['logreg_far_at_tpr80']):.2f}%; "
                f"PP noref AUROC={float(ppn17['logreg_auroc']):.4f} / FAR@TPR80={100*float(ppn17['logreg_far_at_tpr80']):.2f}%{sp_txt17}"
            ),
            "strong_cohort_note": f"{n_aff_m17}/{n_eval_m17} models have calibration AUROC < 0.75 with FAR@TPR80 ~58.9%-62.1%",
            "evaluated_models": n_eval_m17,
            "affected_models": n_aff_m17,
            "datasets": "edir,pinpoint",
            "label_source": "v4_f17_detector_and_e15",
            "evidence_provenance": _prov_entry(
                ["f17_dev_calibrated_detector.json"],
                ["datasets.{gme_edir,gme_pinpoint_109k,gme_pinpoint_109k_noref}.{logreg_auroc,logreg_far_at_tpr80}", "datasets.specialists_e15_part_a.{edir,pinpoint}.<model>.auroc_margin"],
                "logreg_AUROC_and_FAR_at_TPR80",
                f"edir_test_{ed17['n_test']}_pp_test_{ppr17['n_test']}",
                "strictly_protocol_matched_raw_vs_noref",
                "exact_per_protocol_values_plus_specialist_range",
            ),
        }
    else:
        out["F17"] = _missing_entry("F17", "calibration AUROC & FAR@TPR80", ["f17_dev_calibrated_detector.json"], "edir,pinpoint")

    # F18: Negative Transfer & Domain Disparity (J13 E16 — separate Domain A vs Domain B, group counts & compute mismatch!)
    if isinstance(j13, dict) and isinstance(j13.get("models"), dict) and j13["models"]:
        m13 = j13["models"]
        ms13 = sorted(m13.keys())
        dom_a_name = str(j13.get("domains", {}).get("domain_a", "Domain A"))
        dom_b_name = str(j13.get("domains", {}).get("domain_b", "Domain B"))
        dA_vals = [float(m13[m]["transfer_contrasts"]["mean_mixed_minus_singleA_on_A"]) for m in ms13]
        dB_vals = [float(m13[m]["transfer_contrasts"]["mean_mixed_minus_singleB_on_B"]) for m in ms13]
        neg_a = sum(1 for v in dA_vals if v < -0.01)
        neg_b = sum(1 for v in dB_vals if v < -0.01)
        exp_note = str(m13[ms13[0]].get("exposure_note", ""))
        n_a_test = int(m13[ms13[0]]["init_test_metrics"]["domain_A"]["n"])
        n_b_test = int(m13[ms13[0]]["init_test_metrics"]["domain_B"]["n"])
        g_a = j13_lock["domain_a_counts"]["test"]["n_distinct_refs"] if isinstance(j13_lock, dict) and "domain_a_counts" in j13_lock else None
        g_b = j13_lock["domain_b_counts"]["test"]["n_distinct_refs"] if isinstance(j13_lock, dict) and "domain_b_counts" in j13_lock else None
        ga_s = f", g={g_a}" if g_a is not None else ""
        gb_s = f", g={g_b}" if g_b is not None else ""
        n_runs_tot = sum(len(m13[m].get("runs", [])) for m in ms13)
        out["F18"] = {
            "F_id": "F18",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": f"not_comparable_unit ({n_runs_tot}-run 2-domain training contrast)",
            "N_total": n_a_test + n_b_test, "N_applicable": n_a_test + n_b_test, "N_assessed": n_a_test + n_b_test,
            "effect_value": round(min(dA_vals + dB_vals), 4),
            "summary_str": (
                f"PP 109.6k J13 ({n_runs_tot} runs, {', '.join(ms13)}): "
                f"Domain A ({dom_a_name}, n={n_a_test}{ga_s}) mixed-singleA={100*min(dA_vals):+.2f}..{100*max(dA_vals):+.2f}pp; "
                f"Domain B ({dom_b_name}, n={n_b_test}{gb_s}) mixed-singleB={100*min(dB_vals):+.2f}..{100*max(dB_vals):+.2f}pp "
                f"({exp_note})"
            ),
            "strong_cohort_note": f"Tested on {', '.join(ms13)} ({neg_a} neg>1pp on A, {neg_b} neg>1pp on B); wide CI on small Domain B (g={g_b}) & far domains untested",
            "evaluated_models": len(ms13),
            "affected_models": max(neg_a, neg_b),
            "datasets": "pinpoint",
            "label_source": "v4_j13_e16_aggregate",
            "evidence_provenance": _prov_entry(
                ["j13_e16_aggregate_summary.json", "j13_domain_lock.json"],
                ["models.<model>.transfer_contrasts.{mean_mixed_minus_singleA_on_A,mean_mixed_minus_singleB_on_B}", "domain_{a,b}_counts.test"],
                "noref_mAP@10_mixed_minus_single_domain",
                f"pinpoint_A_n{n_a_test}_B_n{n_b_test}",
                "pinpoint_corpus_full_noref_3seed_contrast",
                "separate_domain_A_and_domain_B_ranges_across_models",
            ),
        }
    else:
        out["F18"] = _missing_entry("F18", "2-domain training contrast", ["j13_e16_aggregate_summary.json"], "pinpoint")

    # F27: Visual Edit-Distance Cliff (e01_density_controlled.json)
    if isinstance(e01, dict) and isinstance(e01.get("correlations"), dict) and e01["correlations"]:
        corrs = e01["correlations"]
        ms27 = sorted(corrs.keys())
        part_r = [float(corrs[m]["partial_spearman_ctrl_density_and_category"]) for m in ms27]
        raw_r = [float(corrs[m]["raw_spearman_dist_vs_rank"]) for m in ms27]
        aff27 = sum(1 for r in part_r if r > 0.0)
        out["F27"] = {
            "F_id": "F27",
            "evidence_status": "available",
            "missing_sources": [],
            "rank_status": "not_comparable_unit (partial Spearman edit-distance)",
            "N_total": 1003, "N_applicable": 1003, "N_assessed": 1003,
            "effect_value": round(float(np.mean(part_r)), 4),
            "summary_str": (
                f"EDIR E01 density+category-controlled partial Spearman r={min(part_r):+.4f}..{max(part_r):+.4f} "
                f"(raw r={min(raw_r):+.4f}..{max(raw_r):+.4f}) across {len(ms27)} specialists (CORRELATIONAL_ONLY)"
            ),
            "strong_cohort_note": f"{aff27}/{len(ms27)} specialists show positive partial Spearman rank-distance correlation (CORRELATIONAL_ONLY; not causal)",
            "evaluated_models": len(ms27),
            "affected_models": aff27,
            "datasets": "edir",
            "label_source": "v4_e01_density_controlled",
            "evidence_provenance": _prov_entry(
                ["e01_density_controlled.json"],
                ["correlations.<model>.partial_spearman_ctrl_density_and_category", "correlations.<model>.raw_spearman_dist_vs_rank"],
                "partial_spearman_r_ctrl_density_and_category",
                "edir_test_n1003",
                "edir_test_28645_raw",
                "min_max_across_all_16_specialists",
            ),
        }
    else:
        out["F27"] = _missing_entry("F27", "partial Spearman edit-distance", ["e01_density_controlled.json"], "edir")

    return out
