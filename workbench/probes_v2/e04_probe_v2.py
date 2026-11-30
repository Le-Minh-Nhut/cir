#!/usr/bin/env python3
"""Dev-Locked E04 Linear Probing Suite (Fixing ALL v1 leakage & baseline flaws!).

Strict protocol:
  1. Fit StandardScaler, optional PCA (dim in {None, 64, 128}), and LogisticRegression / Ridge
     (C in {0.01, 0.1, 1.0, 10.0}) strictly on `train` split.
  2. Select (layer, pca_dim, C) STRICTLY on `dev` using imbalance-aware metric:
     - Binary/multiclass: balanced_accuracy (primary) & macro-F1; AUROC reported when both classes present!
     - Cardinality (1..4 count): MAE & 4x4 rounded confusion matrix (`counts 1..4`)!
     NEVER reads test accuracy or test AUROC during selection!
  3. Baselines evaluated on EXACT SAME splits & layer-selection budget:
     - `majority_prior` (`majority_prior_test_mae` for regression, `majority_prior_test_bal_acc` for cls)
     - `lexical_regex_text_only` (TF-IDF word+char n-grams on query text ONLY -> separates text-tag from image!)
     - `image_only_vit_patch` (pure vision-only layer before text fusion:
       `qry_vit_patch_mean` / `qry_vis_final` / `qry_vis_512` / `qry_vis_im_feat`)
     - `group_shuffled_same_budget` (K=25 independent permutations with seeds 101..125; permutes whole group
       labels when strictly group-constant, else class-multiset-preserving query permutation; given the
       EXACT SAME layer + C + PCA selection budget on dev!)
  4. Paired difference `native - shuf_mean` evaluated with group-clustered paired bootstrap CI (2000 draws),
     empirical permutation p-value `(1 + count(shuf_score >= nat_score)) / (K + 1)`, and pre-locked
     Benjamini-Hochberg FDR (alpha=0.05) across the model x task family!
  5. Covers:
     - EDIR query tasks (F01_is_negation_text, F04_is_complex_text, F08_geom_vs_color,
       F09_cardinality_1to4 [paired pre- vs post-pooling on gallery!], F10_has_ocr_text,
       F23_is_genuine_subject_gaze [explicitly reporting small-N precision], F24_is_pose_text).
     - Paired V01 FashionIQ gallery tasks (`sleeves, floral_print, stripes, graphic_logo, collar`),
       including per-category `limn` & `clvcnet` fit separately in their own spaces and aggregated with
       exact sample-size weights across `dress, shirt, toptee`!
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Force single-threaded BLAS/OpenMP BEFORE importing numpy/scipy/sklearn so
# parent and `spawn`ed workers never suffer OpenBLAS thread-sync overhead.
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - optional runtime dependency
    _threadpool_limits = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402

MAX_WORKERS: int = 8
EDIR_TASKS: Tuple[Tuple[str, bool, str], ...] = (
    ("F01_is_negation_text", False, "text_tag_only"),
    ("F04_is_complex_text", False, "text_tag_only"),
    ("F08_geom_vs_color", False, "edit_category_label"),
    ("F09_cardinality_1to4", True, "count_label_1to4"),
    ("F10_has_ocr_text", False, "text_tag_only"),
    ("F23_is_genuine_subject_gaze", False, "genuine_subject_gaze_low_N"),
    ("F24_is_pose_text", False, "text_tag_only"),
)

_W_COH: Optional[Dict[str, Any]] = None
_W_THREADPOOL_GUARD: Any = None

PERM_SEEDS: Tuple[int, ...] = tuple(range(101, 126))  # K = 25 independent permutations
PCA_GRID: Tuple[Optional[int], ...] = (None, 64, 128)
C_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
VISION_ONLY_QUERY_LAYERS: Tuple[str, ...] = (
    "qry_vit_patch_mean",
    "qry_vis_final",
    "qry_vis_512",
    "qry_vis_im_feat",
)
F09_PRE_POOL_LAYERS: Tuple[str, ...] = ("gal_vit_patch_mean", "gal_vis_mid", "gal_inter1", "gal_local_512")
F09_POST_POOL_LAYERS: Tuple[str, ...] = ("gal_vision_proj_mean", "gal_vis_final", "gal_im_feat", "gal_final_1024")


def _bh_fdr(pvals: List[float], alpha: float = 0.05) -> List[Dict[str, Any]]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    qvals = [1.0] * m
    prev_q = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = order[rank_idx]
        rank = rank_idx + 1
        q = min(prev_q, pvals[orig_i] * m / rank)
        qvals[orig_i] = min(1.0, q)
        prev_q = qvals[orig_i]
    return [{"p_raw": pvals[i], "q_bh": qvals[i], "reject_fdr05": qvals[i] <= alpha} for i in range(m)]


def _score_probe_metric(yt: np.ndarray, yp: np.ndarray, is_regression: bool) -> float:
    """Unified higher-is-better metric: -MAE for regression, balanced_accuracy for classification."""
    if is_regression:
        return -float(mean_absolute_error(yt, yp))
    if len(set(yt.tolist())) < 2:
        return float(np.mean(yt == yp))
    return float(balanced_accuracy_score(yt, yp))


def _paired_cluster_boot_against_controls(
    y_true: np.ndarray,
    pred_nat: np.ndarray,
    ctrl_preds: Sequence[np.ndarray],
    groups: Sequence[str],
    is_regression: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired group-clustered bootstrap CI of `nat - mean(ctrl)` plus empirical permutation p-value."""
    by_g: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[str(g)].append(i)
    gkeys = sorted(by_g.keys())
    n_g = len(gkeys)

    pt_nat = _score_probe_metric(y_true, pred_nat, is_regression=is_regression)
    ctrl_scores = [_score_probe_metric(y_true, cp, is_regression=is_regression) for cp in ctrl_preds]
    pt_ctrl_mean = float(np.mean(ctrl_scores)) if ctrl_scores else 0.0
    pt_ctrl_std = float(np.std(ctrl_scores)) if ctrl_scores else 0.0
    pt_diff = pt_nat - pt_ctrl_mean
    n_ge = sum(1 for sc in ctrl_scores if sc >= pt_nat)
    p_perm = float((1 + n_ge) / (len(ctrl_scores) + 1)) if ctrl_scores else 1.0
    metric_tag = "neg_mae" if is_regression else "balanced_accuracy"

    if n_g < 2 or not ctrl_preds:
        return {
            "metric": metric_tag,
            "metric_a": pt_nat,
            "metric_b": pt_ctrl_mean,
            "metric_b_std": pt_ctrl_std,
            "delta": pt_diff,
            "ci_low": pt_diff,
            "ci_high": pt_diff,
            "p_onesided": 1.0,
            "p_perm_empirical": p_perm,
            "n_perm": len(ctrl_preds),
            "perm_count_shuf_ge_nat": n_ge,
        }

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    n_ctrl = len(ctrl_preds)

    if is_regression:
        yt_f = y_true.astype(np.float64)
        cnt_g = np.array([len(by_g[gk]) for gk in gkeys], dtype=np.float64)
        err_nat_g = np.array([np.sum(np.abs(yt_f[by_g[gk]] - pred_nat[by_g[gk]])) for gk in gkeys], dtype=np.float64)
        err_ctrl_g = np.empty((n_g, n_ctrl), dtype=np.float64)
        for k, cp in enumerate(ctrl_preds):
            abs_e = np.abs(yt_f - cp.astype(np.float64))
            err_ctrl_g[:, k] = [np.sum(abs_e[by_g[gk]]) for gk in gkeys]
        denom = cnt_g[picks].sum(axis=1)
        m_nat = -(err_nat_g[picks].sum(axis=1) / denom)
        m_ctrl = -(err_ctrl_g[picks].sum(axis=1) / denom[:, None]).mean(axis=1)
        arr = m_nat - m_ctrl
    else:
        classes = sorted(set(y_true.tolist()))
        n_cls = len(classes)
        tot_g = np.zeros((n_g, n_cls), dtype=np.float64)
        hit_nat_g = np.zeros((n_g, n_cls), dtype=np.float64)
        hit_ctrl_g = np.zeros((n_g, n_ctrl, n_cls), dtype=np.float64)
        for gi, gk in enumerate(gkeys):
            idxs = by_g[gk]
            yt_sub = y_true[idxs]
            pn_sub = pred_nat[idxs]
            for ci, cval in enumerate(classes):
                mask_c = yt_sub == cval
                tot_g[gi, ci] = float(np.sum(mask_c))
                hit_nat_g[gi, ci] = float(np.sum(mask_c & (pn_sub == cval)))
                for k, cp in enumerate(ctrl_preds):
                    hit_ctrl_g[gi, k, ci] = float(np.sum(mask_c & (cp[idxs] == cval)))

        tot_b = tot_g[picks].sum(axis=1)  # [n_boot, n_cls]
        valid = (tot_b > 0).sum(axis=1) >= 2
        if not np.any(valid):
            return {
                "metric": metric_tag,
                "metric_a": pt_nat,
                "metric_b": pt_ctrl_mean,
                "metric_b_std": pt_ctrl_std,
                "delta": pt_diff,
                "ci_low": pt_diff,
                "ci_high": pt_diff,
                "p_onesided": 1.0,
                "p_perm_empirical": p_perm,
                "n_perm": len(ctrl_preds),
                "perm_count_shuf_ge_nat": n_ge,
            }
        tv = tot_b[valid]  # [M, n_cls]
        pres = tv > 0
        n_pres = pres.sum(axis=1).astype(np.float64)
        safe_tv = np.maximum(tv, 1.0)
        hn = hit_nat_g[picks[valid]].sum(axis=1)
        m_nat = np.where(pres, hn / safe_tv, 0.0).sum(axis=1) / n_pres
        hc = hit_ctrl_g[picks[valid]].sum(axis=1)  # [M, n_ctrl, n_cls]
        m_ctrl_k = np.where(pres[:, None, :], hc / safe_tv[:, None, :], 0.0).sum(axis=2) / n_pres[:, None]
        arr = m_nat - m_ctrl_k.mean(axis=1)

    p_one = float((np.sum(arr <= 0.0) + 1.0) / (len(arr) + 1.0))
    return {
        "metric": metric_tag,
        "metric_a": pt_nat,
        "metric_b": pt_ctrl_mean,
        "metric_b_std": pt_ctrl_std,
        "delta": pt_diff,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "p_onesided": p_one,
        "p_perm_empirical": p_perm,
        "n_perm": len(ctrl_preds),
        "perm_count_shuf_ge_nat": n_ge,
    }


def _paired_cluster_boot_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: Sequence[str],
    is_regression: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired group-clustered bootstrap CI & one-sided p-value for metric(pred_a) - metric(pred_b)."""
    return _paired_cluster_boot_against_controls(
        y_true, pred_a, [pred_b], groups, is_regression=is_regression, n_boot=n_boot, seed=seed
    )


def _permute_labels_by_group(y: np.ndarray, groups: Sequence[str], seed: int) -> np.ndarray:
    """Permute labels preserving cluster structure when group-constant, else class-multiset across queries."""
    rng = np.random.default_rng(seed)
    if len(y) == 0:
        return y.copy()
    by_g: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[str(g)].append(i)
    all_group_constant = all(len(set(y[idxs].tolist())) == 1 for idxs in by_g.values())
    if all_group_constant:
        gkeys = sorted(by_g.keys())
        g_lbls = np.array([y[by_g[g][0]] for g in gkeys], dtype=y.dtype)
        perm_lbls = g_lbls[rng.permutation(len(gkeys))]
        y_shuf = np.empty_like(y)
        for g, pl in zip(gkeys, perm_lbls):
            for i in by_g[g]:
                y_shuf[i] = pl
        return y_shuf
    return y[rng.permutation(len(y))].copy()


def _build_feature_grid(
    reps_tr: Dict[str, np.ndarray],
    reps_dv: Dict[str, np.ndarray],
    reps_te: Dict[str, np.ndarray],
    pca_grid: Sequence[Optional[int]] = PCA_GRID,
) -> Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray]]]:
    """Precompute StandardScaler + PCA transforms once per split/layer (strictly fit on train!)."""
    grid: Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray]]] = {}
    for lname in sorted(reps_tr.keys()):
        Xtr0 = reps_tr[lname].astype(np.float64)
        Xdv0 = reps_dv[lname].astype(np.float64)
        Xte0 = reps_te[lname].astype(np.float64)
        scaler = StandardScaler()
        Xtr_s = np.ascontiguousarray(scaler.fit_transform(Xtr0), dtype=np.float64)
        Xdv_s = np.ascontiguousarray(scaler.transform(Xdv0), dtype=np.float64)
        Xte_s = np.ascontiguousarray(scaler.transform(Xte0), dtype=np.float64)
        entries: List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray]] = []
        for pca_d in pca_grid:
            if pca_d is not None and (min(Xtr_s.shape) <= pca_d + 2):
                continue
            if pca_d is not None:
                pca = PCA(n_components=pca_d, random_state=42)
                Xtr = np.ascontiguousarray(pca.fit_transform(Xtr_s), dtype=np.float64)
                Xdv = np.ascontiguousarray(pca.transform(Xdv_s), dtype=np.float64)
                Xte = np.ascontiguousarray(pca.transform(Xte_s), dtype=np.float64)
            else:
                Xtr, Xdv, Xte = Xtr_s, Xdv_s, Xte_s
            entries.append((pca_d, Xtr, Xdv, Xte))
        grid[lname] = entries
    return grid


def _fit_and_select_dev_locked(
    reps_tr: Dict[str, np.ndarray],
    reps_dv: Dict[str, np.ndarray],
    reps_te: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    is_regression: bool = False,
    precomputed_grid: Optional[Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """Select (layer, pca_dim, C) STRICTLY on dev, then evaluate ONCE on test!"""
    feat_grid = precomputed_grid if precomputed_grid is not None else _build_feature_grid(reps_tr, reps_dv, reps_te)
    best_cfg = None
    best_dev_sc = -1e9
    best_te_pred = None
    best_te_prob = None
    layer_dev_scores: Dict[str, float] = {}
    layer_test_scores: Dict[str, float] = {}

    y_tr_reg = y_tr.astype(np.float64) if is_regression else y_tr
    for lname in sorted(feat_grid.keys()):
        best_l_dev = -1e9
        best_l_te = 0.0
        for pca_d, Xtr, Xdv, Xte in feat_grid[lname]:
            for reg_c in C_GRID:
                if is_regression:
                    clf = Ridge(alpha=1.0 / reg_c)
                    clf.fit(Xtr, y_tr_reg)
                    dv_p = clf.predict(Xdv)
                    te_p = clf.predict(Xte)
                    dv_sc = -float(mean_absolute_error(y_dv, dv_p))
                    te_sc = float(mean_absolute_error(y_te, te_p))
                    te_prob = None
                else:
                    clf = LogisticRegression(C=reg_c, max_iter=500, class_weight="balanced", solver="lbfgs")
                    clf.fit(Xtr, y_tr)
                    dv_p = clf.predict(Xdv)
                    te_p = clf.predict(Xte)
                    dv_sc = float(balanced_accuracy_score(y_dv, dv_p))
                    te_sc = float(balanced_accuracy_score(y_te, te_p))
                    te_prob = clf.predict_proba(Xte)[:, 1] if len(clf.classes_) == 2 else None

                if dv_sc > best_l_dev:
                    best_l_dev = dv_sc
                    best_l_te = te_sc
                if dv_sc > best_dev_sc:
                    best_dev_sc = dv_sc
                    best_cfg = {"layer": lname, "pca_dim": pca_d, "C": reg_c}
                    best_te_pred = te_p
                    best_te_prob = te_prob
        layer_dev_scores[lname] = best_l_dev
        layer_test_scores[lname] = best_l_te

    out: Dict[str, Any] = {
        "selected_on_dev": best_cfg,
        "dev_best_score": best_dev_sc,
        "dev_metric": "dev_neg_mae" if is_regression else "dev_balanced_accuracy",
        "test_metric": "test_mae" if is_regression else "test_balanced_accuracy",
        "per_layer_dev_score_metric": "dev_neg_mae" if is_regression else "dev_balanced_accuracy",
        "per_layer_dev_score": layer_dev_scores,
        "per_layer_test_at_dev_hparam_metric": "test_mae" if is_regression else "test_balanced_accuracy",
        "per_layer_test_at_dev_hparam": layer_test_scores,
        "test_pred": best_te_pred,
    }
    if is_regression:
        assert best_te_pred is not None
        y_cls = np.clip(np.rint(y_te).astype(int), 1, 4)
        p_cls = np.clip(np.rint(best_te_pred).astype(int), 1, 4)
        out["per_layer_dev_neg_mae"] = dict(layer_dev_scores)
        out["per_layer_dev_mae"] = {k: -float(v) for k, v in layer_dev_scores.items()}
        out["per_layer_test_mae"] = dict(layer_test_scores)
        out["test_mae"] = float(mean_absolute_error(y_te, best_te_pred))
        out["test_rounded_exact_acc"] = float(np.mean(np.rint(best_te_pred) == y_te))
        out["confusion_matrix_labels"] = [1, 2, 3, 4]
        out["confusion_matrix_rounded_1to4"] = confusion_matrix(y_cls, p_cls, labels=[1, 2, 3, 4]).tolist()
    else:
        assert best_te_pred is not None
        out["test_balanced_acc"] = float(balanced_accuracy_score(y_te, best_te_pred))
        out["test_macro_f1"] = float(f1_score(y_te, best_te_pred, average="macro", zero_division=0))
        out["test_auroc"] = (
            float(roc_auc_score(y_te, best_te_prob))
            if (best_te_prob is not None and len(set(y_te.tolist())) == 2) else None
        )
        out["test_prob"] = best_te_prob
    return out


def _run_perm_controls_dev_locked(
    reps_tr: Dict[str, np.ndarray],
    reps_dv: Dict[str, np.ndarray],
    reps_te: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    g_tr: Sequence[str],
    g_dv: Sequence[str],
    g_te: Sequence[str],
    nat: Dict[str, Any],
    is_regression: bool = False,
    precomputed_grid: Optional[Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray]]]] = None,
    perm_seeds: Sequence[int] = PERM_SEEDS,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[np.ndarray]]:
    """Run K=25 independent same-budget dev-locked shuffled controls + paired bootstrap & empirical p."""
    feat_grid = precomputed_grid if precomputed_grid is not None else _build_feature_grid(reps_tr, reps_dv, reps_te)
    shuf_preds: List[np.ndarray] = []
    shuf_display_scores: List[float] = []
    layer_counts: Counter = Counter()

    for sd in perm_seeds:
        ytr_sh = _permute_labels_by_group(y_tr, g_tr, seed=sd)
        ydv_sh = _permute_labels_by_group(y_dv, g_dv, seed=sd + 1000)
        shf = _fit_and_select_dev_locked(
            reps_tr, reps_dv, reps_te, ytr_sh, ydv_sh, y_te,
            is_regression=is_regression, precomputed_grid=feat_grid,
        )
        shuf_preds.append(shf["test_pred"])
        sc = shf["test_mae"] if is_regression else shf["test_balanced_acc"]
        shuf_display_scores.append(float(sc))
        if shf["selected_on_dev"] is not None:
            layer_counts[shf["selected_on_dev"]["layer"]] += 1

    paired = _paired_cluster_boot_against_controls(
        y_te, nat["test_pred"], shuf_preds, g_te,
        is_regression=is_regression, n_boot=2000, seed=42,
    )
    shuf_summary = {
        "n_permutations": len(perm_seeds),
        "seeds": list(perm_seeds),
        "test_metric": "test_mae" if is_regression else "test_balanced_accuracy",
        "test_score_mean": float(np.mean(shuf_display_scores)),
        "test_score_std": float(np.std(shuf_display_scores)),
        "test_score_min": float(np.min(shuf_display_scores)),
        "test_score_max": float(np.max(shuf_display_scores)),
        "selected_layers_freq": dict(layer_counts),
        "p_perm_empirical": paired["p_perm_empirical"],
    }
    return shuf_summary, paired, shuf_preds


def _fit_lexical_text_baseline(
    texts_tr: List[str],
    texts_dv: List[str],
    texts_te: List[str],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    is_regression: bool = False,
) -> Dict[str, Any]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    Xtr = vec.fit_transform(texts_tr)
    Xdv = vec.transform(texts_dv)
    Xte = vec.transform(texts_te)
    best_sc, best_p = -1e9, None
    for C in (0.1, 1.0, 5.0):
        if is_regression:
            clf = Ridge(alpha=1.0 / C).fit(Xtr, y_tr.astype(np.float64))
            sc = -float(mean_absolute_error(y_dv, clf.predict(Xdv)))
            if sc > best_sc:
                best_sc = sc; best_p = clf.predict(Xte)
        else:
            clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit(Xtr, y_tr)
            sc = float(balanced_accuracy_score(y_dv, clf.predict(Xdv)))
            if sc > best_sc:
                best_sc = sc; best_p = clf.predict(Xte)
    if is_regression:
        assert best_p is not None
        y_cls = np.clip(np.rint(y_te).astype(int), 1, 4)
        p_cls = np.clip(np.rint(best_p).astype(int), 1, 4)
        return {
            "test_mae": float(mean_absolute_error(y_te, best_p)),
            "test_rounded_exact_acc": float(np.mean(np.rint(best_p) == y_te)),
            "confusion_matrix_labels": [1, 2, 3, 4],
            "confusion_matrix_rounded_1to4": confusion_matrix(y_cls, p_cls, labels=[1, 2, 3, 4]).tolist(),
            "test_pred": best_p,
        }
    return {
        "test_balanced_acc": float(balanced_accuracy_score(y_te, best_p)),
        "test_macro_f1": float(f1_score(y_te, best_p, average="macro", zero_division=0)),
        "test_pred": best_p,
    }


def _strip_preds(res: Dict[str, Any]) -> Dict[str, Any]:
    res.pop("test_pred", None)
    res.pop("test_prob", None)
    return res


def _set_single_thread_env() -> None:
    """Force single-threaded BLAS/OpenMP env vars before worker spawn or numpy init."""
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env_k] = "1"


def _init_worker(coh_path_str: str) -> None:
    """Initialize spawned worker: pin BLAS/OMP to 1 thread, silence ConvergenceWarning, cache cohorts."""
    global _W_COH, _W_THREADPOOL_GUARD
    _set_single_thread_env()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if _threadpool_limits is not None:
        _W_THREADPOOL_GUARD = _threadpool_limits(limits=1)
    _W_COH = json.loads(Path(coh_path_str).read_text(encoding="utf-8"))


def _load_npz_dict(npz_p: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_p) as z:
        return {k: z[k] for k in z.files}


def _align_fiq_v01_split(
    npz_p: Path, rows: List[Dict[str, Any]], scope: str
) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[str]]:
    with np.load(npz_p, allow_pickle=True) as z:
        id2i = {str(x): i for i, x in enumerate(z["image_ids"].tolist())}
        filt = [r for r in rows if (scope == "all" or r["category"] == scope) and r["image_id"] in id2i]
        idxs = [id2i[r["image_id"]] for r in filt]
        reps = {k: z[k][idxs] for k in z.files if k != "image_ids"}
    y = np.array([int(r["has_X"]) for r in filt])
    g = [r["group_id"] for r in filt]
    return reps, y, g


def _run_edir_model_probes(
    mk: str,
    out_root: Path,
    coh: Dict[str, Any],
    edir_tasks: Sequence[Tuple[str, bool, str]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[Tuple[str, float]]]:
    """Run all EDIR query tasks and F09 pre/post-pooling gallery probes for a single model."""
    e04_d = out_root / "models/edir" / mk / "e04_reps"
    if not (
        (e04_d / "edir_query_train.npz").is_file()
        and (e04_d / "edir_query_dev.npz").is_file()
        and (e04_d / "edir_query_test.npz").is_file()
    ):
        return None, None, []

    r_tr = _load_npz_dict(e04_d / "edir_query_train.npz")
    r_dv = _load_npz_dict(e04_d / "edir_query_dev.npz")
    r_te = _load_npz_dict(e04_d / "edir_query_test.npz")
    edir_m: Dict[str, Any] = {}
    fdr_edir: List[Tuple[str, float]] = []

    for tname, is_reg, tag_scope in edir_tasks:
        i_tr = [i for i, r in enumerate(coh["e04_edir_v2"]["train"]) if r["labels"][tname] != -1]
        i_dv = [i for i, r in enumerate(coh["e04_edir_v2"]["dev"]) if r["labels"][tname] != -1]
        i_te = [i for i, r in enumerate(coh["e04_edir_v2"]["test"]) if r["labels"][tname] != -1]
        ytr = np.array([coh["e04_edir_v2"]["train"][i]["labels"][tname] for i in i_tr])
        ydv = np.array([coh["e04_edir_v2"]["dev"][i]["labels"][tname] for i in i_dv])
        yte = np.array([coh["e04_edir_v2"]["test"][i]["labels"][tname] for i in i_te])
        gtr = [coh["e04_edir_v2"]["train"][i]["group_id"] for i in i_tr]
        gdv = [coh["e04_edir_v2"]["dev"][i]["group_id"] for i in i_dv]
        gte = [coh["e04_edir_v2"]["test"][i]["group_id"] for i in i_te]
        if len(set(ytr.tolist())) < 2 or len(set(ydv.tolist())) < 2 or len(set(yte.tolist())) < 2:
            edir_m[tname] = {"skipped": "insufficient_classes"}
            continue
        sub_tr = {k: v[i_tr] for k, v in r_tr.items()}
        sub_dv = {k: v[i_dv] for k, v in r_dv.items()}
        sub_te = {k: v[i_te] for k, v in r_te.items()}

        feat_grid = _build_feature_grid(sub_tr, sub_dv, sub_te)
        nat = _fit_and_select_dev_locked(
            sub_tr, sub_dv, sub_te, ytr, ydv, yte,
            is_regression=is_reg, precomputed_grid=feat_grid,
        )
        shuf_summary, paired, _ = _run_perm_controls_dev_locked(
            sub_tr, sub_dv, sub_te, ytr, ydv, yte, gtr, gdv, gte, nat,
            is_regression=is_reg, precomputed_grid=feat_grid,
        )

        # Pure vision-only pre-fusion baseline (`image_only_vit_patch`)
        vis_key = next(
            (k for k in VISION_ONLY_QUERY_LAYERS if k in sub_tr and k in sub_dv and k in sub_te),
            None,
        )
        img_only_entry: Optional[Dict[str, Any]] = None
        if vis_key is not None:
            vis_grid = {vis_key: feat_grid[vis_key]}
            img_res = _fit_and_select_dev_locked(
                {vis_key: sub_tr[vis_key]}, {vis_key: sub_dv[vis_key]}, {vis_key: sub_te[vis_key]},
                ytr, ydv, yte, is_regression=is_reg, precomputed_grid=vis_grid,
            )
            paired_vis = _paired_cluster_boot_diff(
                yte, nat["test_pred"], img_res["test_pred"], gte, is_regression=is_reg, n_boot=2000, seed=42
            )
            _strip_preds(img_res)
            img_res["layer_name"] = vis_key
            img_res["paired_native_minus_image_only"] = paired_vis
            img_only_entry = img_res

        _strip_preds(nat)
        fdr_edir.append((f"edir|{mk}|{tname}", paired["p_onesided"]))
        edir_m[tname] = {
            "label_scope": tag_scope,
            "native_dev_locked": nat,
            "image_only_vit_patch": img_only_entry,
            "shuffled_same_budget": shuf_summary,
            "paired_native_minus_shuffled": paired,
        }

    del r_tr, r_dv, r_te

    # Paired F09 pre- vs post-pooling gallery probe on EDIR cardinality positives!
    f09_m: Optional[Dict[str, Any]] = None
    if (
        (e04_d / "edir_f09_gal_train.npz").is_file()
        and (e04_d / "edir_f09_gal_dev.npz").is_file()
        and (e04_d / "edir_f09_gal_test.npz").is_file()
    ):
        g_tr = _load_npz_dict(e04_d / "edir_f09_gal_train.npz")
        g_dv = _load_npz_dict(e04_d / "edir_f09_gal_dev.npz")
        g_te = _load_npz_dict(e04_d / "edir_f09_gal_test.npz")
        tr_f09 = [r for r in coh["e04_edir_v2"]["train"] if r["labels"]["F09_cardinality_1to4"] != -1]
        dv_f09 = [r for r in coh["e04_edir_v2"]["dev"] if r["labels"]["F09_cardinality_1to4"] != -1]
        te_f09 = [r for r in coh["e04_edir_v2"]["test"] if r["labels"]["F09_cardinality_1to4"] != -1]
        ytr_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in tr_f09])
        ydv_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in dv_f09])
        yte_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in te_f09])
        gte_f = [r["group_id"] for r in te_f09]
        if len(ytr_f) >= 10 and len(ydv_f) >= 5 and len(yte_f) >= 10:
            f09_grid = _build_feature_grid(g_tr, g_dv, g_te)
            res_f09 = _fit_and_select_dev_locked(
                g_tr, g_dv, g_te, ytr_f, ydv_f, yte_f, is_regression=True, precomputed_grid=f09_grid
            )
            _strip_preds(res_f09)
            tr_med_f = float(np.median(ytr_f))
            res_f09["majority_prior_train_median"] = tr_med_f
            res_f09["majority_prior_test_mae"] = float(
                mean_absolute_error(yte_f, np.full_like(yte_f, tr_med_f, dtype=np.float64))
            )
            pre_k = next((k for k in F09_PRE_POOL_LAYERS if k in g_tr and k in g_dv and k in g_te), None)
            post_k = next((k for k in F09_POST_POOL_LAYERS if k in g_tr and k in g_dv and k in g_te), None)
            if pre_k is not None and post_k is not None:
                pre_res = _fit_and_select_dev_locked(
                    {pre_k: g_tr[pre_k]}, {pre_k: g_dv[pre_k]}, {pre_k: g_te[pre_k]},
                    ytr_f, ydv_f, yte_f, is_regression=True, precomputed_grid={pre_k: f09_grid[pre_k]},
                )
                post_res = _fit_and_select_dev_locked(
                    {post_k: g_tr[post_k]}, {post_k: g_dv[post_k]}, {post_k: g_te[post_k]},
                    ytr_f, ydv_f, yte_f, is_regression=True, precomputed_grid={post_k: f09_grid[post_k]},
                )
                paired_pp = _paired_cluster_boot_diff(
                    yte_f, pre_res["test_pred"], post_res["test_pred"], gte_f,
                    is_regression=True, n_boot=2000, seed=42,
                )
                _strip_preds(pre_res)
                _strip_preds(post_res)
                # paired_pp["delta"] = (-pre_mae) - (-post_mae) = post_mae - pre_mae
                res_f09["paired_pre_vs_post_pooling"] = {
                    "pre_layer": pre_k,
                    "post_layer": post_k,
                    "pre_probe": pre_res,
                    "post_probe": post_res,
                    "pre_test_mae": pre_res["test_mae"],
                    "post_test_mae": post_res["test_mae"],
                    "mae_diff_post_minus_pre": {
                        "delta": paired_pp["delta"],
                        "ci_low": paired_pp["ci_low"],
                        "ci_high": paired_pp["ci_high"],
                        "p_onesided_post_worse": paired_pp["p_onesided"],
                    },
                    "mae_diff_pre_minus_post": {
                        "delta": -paired_pp["delta"],
                        "ci_low": -paired_pp["ci_high"],
                        "ci_high": -paired_pp["ci_low"],
                    },
                }
            f09_m = res_f09

    return edir_m, f09_m, fdr_edir


def _run_fiq_v01_model_probes(
    mk: str,
    out_root: Path,
    coh: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[Tuple[str, float]]]:
    """Run paired V01 FashionIQ gallery attribute probes for a single model."""
    e04_f = out_root / "models/fashioniq" / mk / "e04_reps"
    if not e04_f.is_dir():
        return None, []

    is_percat = mk in ("limn", "clvcnet")
    fiq_m: Dict[str, Any] = {}
    fdr_fiq: List[Tuple[str, float]] = []
    scopes = ("dress", "shirt", "toptee") if is_percat else ("all",)

    for attr_name, split_dict in coh["e04_v01_fiq_gal"].items():
        scope_res: Dict[str, Any] = {}
        percat_raw_preds: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[np.ndarray], List[str]]] = {}
        for sc in scopes:
            sfx = f"_{sc}" if is_percat else ""
            p_tr = e04_f / f"fiq_v01_gal_train{sfx}.npz"
            p_dv = e04_f / f"fiq_v01_gal_dev{sfx}.npz"
            p_te = e04_f / f"fiq_v01_gal_test{sfx}.npz"
            if not (p_tr.is_file() and p_dv.is_file() and p_te.is_file()):
                continue

            rtr, ytr, gtr = _align_fiq_v01_split(p_tr, split_dict["train"], sc)
            rdv, ydv, gdv = _align_fiq_v01_split(p_dv, split_dict["dev"], sc)
            rte, yte, gte = _align_fiq_v01_split(p_te, split_dict["test"], sc)
            if len(set(ytr.tolist())) < 2 or len(set(ydv.tolist())) < 2 or len(set(yte.tolist())) < 2:
                continue
            feat_grid = _build_feature_grid(rtr, rdv, rte)
            nat = _fit_and_select_dev_locked(
                rtr, rdv, rte, ytr, ydv, yte, is_regression=False, precomputed_grid=feat_grid
            )
            shuf_summary, paired, shuf_preds = _run_perm_controls_dev_locked(
                rtr, rdv, rte, ytr, ydv, yte, gtr, gdv, gte, nat,
                is_regression=False, precomputed_grid=feat_grid,
            )
            if is_percat:
                percat_raw_preds[sc] = (
                    yte,
                    nat["test_pred"],
                    nat.get("test_prob"),
                    shuf_preds,
                    [f"{sc}:{g}" for g in gte],
                )
            _strip_preds(nat)
            fdr_fiq.append((f"fiq_v01|{mk}|{attr_name}|{sc}", paired["p_onesided"]))
            scope_res[sc] = {
                "n_test": len(yte),
                "native_dev_locked": nat,
                "shuffled_same_budget": shuf_summary,
                "shuffled_same_budget_bal_acc": shuf_summary["test_score_mean"],
                "paired_native_minus_shuffled": paired,
            }
        if is_percat and scope_res:
            cats_present = [c for c in ("dress", "shirt", "toptee") if c in scope_res]
            tot_n = sum(scope_res[c]["n_test"] for c in cats_present)
            if tot_n > 0:
                w_bal = sum(
                    scope_res[c]["n_test"] * scope_res[c]["native_dev_locked"]["test_balanced_acc"]
                    for c in cats_present
                ) / tot_n
                w_f1 = sum(
                    scope_res[c]["n_test"] * scope_res[c]["native_dev_locked"]["test_macro_f1"]
                    for c in cats_present
                ) / tot_n
                w_shuf = sum(
                    scope_res[c]["n_test"] * scope_res[c]["shuffled_same_budget"]["test_score_mean"]
                    for c in cats_present
                ) / tot_n
                w_delta = sum(
                    scope_res[c]["n_test"] * scope_res[c]["paired_native_minus_shuffled"]["delta"]
                    for c in cats_present
                ) / tot_n
                auroc_cats = [
                    c for c in cats_present if scope_res[c]["native_dev_locked"].get("test_auroc") is not None
                ]
                w_auroc = (
                    sum(
                        scope_res[c]["n_test"] * scope_res[c]["native_dev_locked"]["test_auroc"]
                        for c in auroc_cats
                    ) / sum(scope_res[c]["n_test"] for c in auroc_cats)
                    if auroc_cats else None
                )
                y_all = np.concatenate([percat_raw_preds[c][0] for c in cats_present])
                p_all = np.concatenate([percat_raw_preds[c][1] for c in cats_present])
                shuf_all = [
                    np.concatenate([percat_raw_preds[c][3][k] for c in cats_present])
                    for k in range(len(PERM_SEEDS))
                ]
                g_all = [g for c in cats_present for g in percat_raw_preds[c][4]]
                pooled_paired = _paired_cluster_boot_against_controls(
                    y_all, p_all, shuf_all, g_all, is_regression=False, n_boot=2000, seed=42
                )
                probs_list = [percat_raw_preds[c][2] for c in cats_present]
                pooled_auroc = (
                    float(roc_auc_score(y_all, np.concatenate(probs_list)))  # type: ignore[arg-type]
                    if (all(pr is not None for pr in probs_list) and len(set(y_all.tolist())) == 2)
                    else None
                )
                scope_res["aggregate_weighted"] = {
                    "weighting": "exact_n_test_weighted_across_categories",
                    "categories_included": cats_present,
                    "n_test": tot_n,
                    "n_by_category": {c: scope_res[c]["n_test"] for c in cats_present},
                    "weighted_test_balanced_acc": float(w_bal),
                    "weighted_test_macro_f1": float(w_f1),
                    "weighted_test_auroc": float(w_auroc) if w_auroc is not None else None,
                    "weighted_shuffled_same_budget_bal_acc": float(w_shuf),
                    "weighted_delta_native_minus_shuffled": float(w_delta),
                    "pooled_test_balanced_acc": float(balanced_accuracy_score(y_all, p_all)),
                    "pooled_test_macro_f1": float(f1_score(y_all, p_all, average="macro", zero_division=0)),
                    "pooled_test_auroc": pooled_auroc,
                    "pooled_paired_native_minus_shuffled": pooled_paired,
                }
        if scope_res:
            fiq_m[attr_name] = scope_res if is_percat else scope_res["all"]

    return fiq_m, fdr_fiq


def _probe_single_model(
    args_tuple: Sequence[str],
) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[Tuple[str, float]], float]:
    """Top-level picklable worker running all EDIR, F09, and FIQ V01 probes for one model."""
    if len(args_tuple) == 2:
        mk, out_root_str = args_tuple
        coh_path_str = str(Path(out_root_str) / "manifest/cohorts_v2.json")
    else:
        mk, out_root_str, coh_path_str = args_tuple[:3]

    t_m = time.time()
    out_root = Path(out_root_str)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    limit_ctx = _threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext()
    with limit_ctx:
        coh = _W_COH if _W_COH is not None else json.loads(Path(coh_path_str).read_text(encoding="utf-8"))
        edir_m, f09_m, fdr_edir = _run_edir_model_probes(mk, out_root, coh, EDIR_TASKS)
        fiq_m, fdr_fiq = _run_fiq_v01_model_probes(mk, out_root, coh)

    fdr_entries_m = fdr_edir + fdr_fiq
    elapsed_sec = time.time() - t_m
    return (mk, edir_m, f09_m, fiq_m, fdr_entries_m, elapsed_sec)


def run_e04_probes_v2(out_root: Path, workers: int = MAX_WORKERS) -> Dict[str, Any]:
    t0 = time.time()
    _set_single_thread_env()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    workers_clamped = max(1, min(MAX_WORKERS, int(workers)))

    coh_path = out_root / "manifest/cohorts_v2.json"
    coh = json.loads(coh_path.read_text(encoding="utf-8"))

    edir_results: Dict[str, Any] = {}
    fiq_v01_results: Dict[str, Any] = {}
    f09_pre_post_pooling: Dict[str, Any] = {}
    fdr_ledger: List[Tuple[str, float]] = []

    # Pre-compute lexical text-only baselines ONCE on EDIR!
    lex_baselines: Dict[str, Any] = {}
    limit_ctx = _threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext()
    with limit_ctx:
        for tname, is_reg, tag_scope in EDIR_TASKS:
            tr_r = [r for r in coh["e04_edir_v2"]["train"] if r["labels"][tname] != -1]
            dv_r = [r for r in coh["e04_edir_v2"]["dev"] if r["labels"][tname] != -1]
            te_r = [r for r in coh["e04_edir_v2"]["test"] if r["labels"][tname] != -1]
            ytr = np.array([r["labels"][tname] for r in tr_r])
            ydv = np.array([r["labels"][tname] for r in dv_r])
            yte = np.array([r["labels"][tname] for r in te_r])
            if len(set(ytr.tolist())) < 2 or len(set(ydv.tolist())) < 2 or len(set(yte.tolist())) < 2:
                lex_baselines[tname] = {"skipped": "insufficient_classes"}
                continue
            lb = _fit_lexical_text_baseline(
                [r["text"] for r in tr_r], [r["text"] for r in dv_r], [r["text"] for r in te_r],
                ytr, ydv, yte, is_regression=is_reg,
            )
            lb.pop("test_pred", None)
            if is_reg:
                tr_med = float(np.median(ytr))
                lb["majority_prior_train_median"] = tr_med
                lb["majority_prior_test_mae"] = float(
                    mean_absolute_error(yte, np.full_like(yte, tr_med, dtype=np.float64))
                )
            else:
                maj = int(Counter(ytr.tolist()).most_common(1)[0][0])
                lb["majority_prior_test_bal_acc"] = float(balanced_accuracy_score(yte, np.full_like(yte, maj)))
            lb["split_counts"] = {"train": len(tr_r), "dev": len(dv_r), "test": len(te_r)}
            lb["test_class_balance"] = dict(Counter(int(x) for x in yte))
            lb["label_scope"] = tag_scope
            lex_baselines[tname] = lb
    del coh

    # Run per-model EDIR + F09 + FIQ V01 probes in parallel across <= 8 spawned single-thread workers.
    model_keys = [spec.key for spec in MODEL_SPECS]
    total_models = len(model_keys)
    effective_workers = max(1, min(workers_clamped, total_models)) if total_models else 1
    results_by_mk: Dict[
        str,
        Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[Tuple[str, float]]],
    ] = {}

    if total_models > 0:
        print(
            f"[E04-PROBE-V2] Dispatching {total_models} models across {effective_workers} spawned workers (1 BLAS/OMP thread each)",
            flush=True,
        )
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(str(coh_path),),
        ) as pool:
            future_to_mk = {
                pool.submit(_probe_single_model, (mk, str(out_root), str(coh_path))): mk
                for mk in model_keys
            }
            done_cnt = 0
            for fut in as_completed(future_to_mk):
                mk_ret, edir_m, f09_m, fiq_m, fdr_entries_m, dt_m = fut.result()
                done_cnt += 1
                print(f"[E04-PROBE {done_cnt}/{total_models}] {mk_ret} finished in {dt_m:.1f}s", flush=True)
                results_by_mk[mk_ret] = (edir_m, f09_m, fiq_m, fdr_entries_m)

    # Assemble strictly in MODEL_SPECS canonical order (EDIR+F09 first, then FIQ V01) for deterministic JSON & BH-FDR!
    for mk in model_keys:
        edir_m, f09_m, _, fdr_entries_m = results_by_mk[mk]
        if edir_m is not None:
            edir_results[mk] = edir_m
        if f09_m is not None:
            f09_pre_post_pooling[mk] = f09_m
        fdr_ledger.extend(entry for entry in fdr_entries_m if entry[0].startswith("edir|"))

    for mk in model_keys:
        _, _, fiq_m, fdr_entries_m = results_by_mk[mk]
        if fiq_m is not None:
            fiq_v01_results[mk] = fiq_m
        fdr_ledger.extend(entry for entry in fdr_entries_m if entry[0].startswith("fiq_v01|"))

    # Apply pre-locked BH-FDR across the entire family of E04 tests!
    bh_out = _bh_fdr([p for _, p in fdr_ledger], alpha=0.05)
    fdr_map = {k: bh_out[i] for i, (k, _) in enumerate(fdr_ledger)}

    payload = {
        "suite": "E04_v2_dev_locked_probes",
        "code_version": V2_CODE_VERSION,
        "selection_rule": "Strictly selected (layer, pca_dim, C) on dev balanced_accuracy / -MAE; ZERO test leakage.",
        "n_permutations": len(PERM_SEEDS),
        "perm_seeds": list(PERM_SEEDS),
        "pca_grid": [x if x is not None else "none" for x in PCA_GRID],
        "n_models_edir": len(edir_results),
        "n_models_fiq_v01": len(fiq_v01_results),
        "n_fdr_tests": len(fdr_ledger),
        "n_fdr_rejected_alpha05": sum(1 for x in bh_out if x["reject_fdr05"]),
        "edir_lexical_and_majority_baselines": lex_baselines,
        "edir_by_model": edir_results,
        "edir_f09_pre_vs_post_pooling_gallery": f09_pre_post_pooling,
        "fiq_v01_paired_gallery_by_model": fiq_v01_results,
        "bh_fdr_table": fdr_map,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = out_root / "aggregated/e04_probes_v2.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[E04-PROBE-V2 DONE] Wrote {out_p} ({len(fdr_ledger)} tests, {payload['n_fdr_rejected_alpha05']} FDR<0.05) in {payload['elapsed_sec']}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()
    run_e04_probes_v2(args.out_dir, workers=max(1, min(MAX_WORKERS, args.workers)))


if __name__ == "__main__":
    main()
