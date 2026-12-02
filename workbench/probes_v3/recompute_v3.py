#!/usr/bin/env python3
"""Pure-CPU Recomputation & Statistical Audit Core for CIR v3 (`ctl312h`, <= 8 workers, OMP=1).

Implements both pure-CPU stages without touching v1/v2 files or invoking any GPU calls:
  1. `e04_fdr_recompute` (CPU Job 4):
       - Audits v2's `201/212` (p_onesided) vs `198/212` (p_perm K=25) discrepancy & logs all 11 flipped cells.
       - Computes TWO clearly separated permutation-FDR families on all 156 `.npz` representations:
           (a) `fixed_predictor_group_perm` (`B=999`, `p_min=0.001`) across all 212 cells,
           (b) `full_pipeline_refit_perm` (`B=99`, `p_min=0.01`) refitting scaler+PCA+probe on targeted models.
       - Outputs `20261201_repair_v3/e04_fdr/e04_fdr_v3.json` (zero `sklearn` dependency -> runs in `ctl312h`!).
  2. `recompute_core_v3` (CPU Job 5):
       - `e05_independent_recompute`: recomputes 48 JSONLs + GME EDIR (+ optional GME PP full) + exact identities & CIs.
       - `e13_reanalysis`: separates 3 contrasts, 30/30 monotonicity, CLIP retention 913/1337, conditional/unconditional.
       - `e16_readonly_audit`: 100% read-only wraparound (`Vehicles 16/16`, `Animals 14/16`), non-IID note, `deferred_out_of_scope`.
       - `v06_e17_reanalysis`: all-sibling caliper support on 3,500 EDIR queries (`0.04/0.06/0.08/0.10`), SMD before/after/dropped,
         enforces `F14 >= 0.02`, renames `epoch_1_val_r10_ge_090_proxy`, extracts V06 ep1 `Scene@1`, flags shared base_state.
       - `e08_v04_f26_e15_v05_reanalysis`: V04 aggregators from locked banks (`proxy_awaiting_human`), `(0.99,0.99,0.20)` check,
         F26 88-episode audit & valid RefCopy/mAP vs invalidated 2-3x claim, E15 separation, V05 4-combo LOO + ontology/synonym audit.
       - Outputs all artifacts cleanly under `20261201_repair_v3/recompute/` with full SHA-256 digests!
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    _threadpool_limits = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v3 import (  # noqa: E402
    PRACTICAL_EFFECT_THRESHOLDS,
    PROTOCOL_VERSION,
    RUN_ID,
    TIE_TOLERANCE_PRIMARY,
    TIE_TOLERANCE_SENSITIVITY,
    V1_ARTIFACT_ROOT,
    V2_ARTIFACT_ROOT,
    V3_ARTIFACT_ROOT,
    V3_CODE_VERSION,
    benjamini_hochberg,
    cluster_bootstrap_ci,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    record_file_digest,
    soft_min_stable,
    write_json_atomic,
)

MAX_WORKERS: int = 8
PCA_GRID: Tuple[Optional[int], ...] = (None, 64, 128)
C_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)

EDIR_TASKS: Tuple[Tuple[str, bool, str], ...] = (
    ("F01_is_negation_text", False, "text_tag_only"),
    ("F04_is_complex_text", False, "text_tag_only"),
    ("F08_geom_vs_color", False, "edit_category_label"),
    ("F09_cardinality_1to4", True, "count_label_1to4"),
    ("F10_has_ocr_text", False, "text_tag_only"),
    ("F23_is_genuine_subject_gaze", False, "genuine_subject_gaze_low_N"),
    ("F24_is_pose_text", False, "text_tag_only"),
)
VISION_ONLY_QUERY_LAYERS: Tuple[str, ...] = (
    "qry_vit_patch_mean",
    "qry_vis_final",
    "qry_vis_512",
    "qry_vis_im_feat",
)
F09_PRE_POOL_LAYERS: Tuple[str, ...] = ("gal_vit_patch_mean", "gal_vis_mid", "gal_inter1", "gal_local_512")
F09_POST_POOL_LAYERS: Tuple[str, ...] = ("gal_vision_proj_mean", "gal_vis_final", "gal_im_feat", "gal_final_1024")
DEFAULT_REFIT_MODELS: Tuple[str, ...] = ("clip4cir", "conesep", "sprc", "qure", "csmcir")

_W_COH: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Probe Engine (Zero sklearn Dependency!)
# ---------------------------------------------------------------------------

def _balanced_accuracy_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    if classes.size < 2:
        return float(np.mean(y_true == y_pred))
    recalls = []
    for c in classes:
        mask = y_true == c
        denom = float(np.sum(mask))
        recalls.append(float(np.sum(y_pred[mask] == c)) / denom if denom > 0.0 else 0.0)
    return float(np.mean(recalls))


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in np.unique(y_true):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _binary_auroc_np(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.int64)
    if np.unique(yt).size != 2:
        return None
    pos = yt == 1
    n_pos = int(np.sum(pos))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    sorted_sc = y_score[order]
    # Average rank for ties
    ranks = np.empty(yt.size, dtype=np.float64)
    i = 0
    while i < yt.size:
        j = i + 1
        while j < yt.size and sorted_sc[j] == sorted_sc[i]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))))


def _score_probe_metric_np(yt: np.ndarray, yp: np.ndarray, is_regression: bool) -> float:
    return -_mae_np(yt, yp) if is_regression else _balanced_accuracy_np(yt, yp)


def _standardize_split(
    X_tr: np.ndarray,
    X_dv: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, ddof=0, keepdims=True)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return (
        np.ascontiguousarray((X_tr - mu) / sd, dtype=np.float64),
        np.ascontiguousarray((X_dv - mu) / sd, dtype=np.float64),
        np.ascontiguousarray((X_te - mu) / sd, dtype=np.float64),
    )


def _pca_split(
    X_tr: np.ndarray,
    X_dv: np.ndarray,
    X_te: np.ndarray,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    _, _, vt = np.linalg.svd(Xc_tr, full_matrices=False)
    comp = vt[:n_components]
    # Deterministic SVD sign convention matching sklearn svd_flip
    max_abs_cols = np.argmax(np.abs(comp), axis=1)
    signs = np.sign(comp[np.arange(comp.shape[0]), max_abs_cols])
    signs = np.where(signs == 0.0, 1.0, signs)
    comp = comp * signs[:, None]
    return (
        np.ascontiguousarray(Xc_tr @ comp.T, dtype=np.float64),
        np.ascontiguousarray((X_dv - mu) @ comp.T, dtype=np.float64),
        np.ascontiguousarray((X_te - mu) @ comp.T, dtype=np.float64),
    )


def _fit_ridge_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    X_te: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    y_mu = float(np.mean(y_tr))
    x_mu = np.mean(X_tr, axis=0)
    Xc = X_tr - x_mu[None, :]
    yc = y_tr.astype(np.float64) - y_mu
    n, d = Xc.shape
    if n >= d:
        gram = Xc.T @ Xc
        gram[np.diag_indices(d)] += float(alpha)
        w = np.linalg.solve(gram, Xc.T @ yc)
    else:
        gram = Xc @ Xc.T
        gram[np.diag_indices(n)] += float(alpha)
        dual = np.linalg.solve(gram, yc)
        w = Xc.T @ dual
    b = y_mu - float(x_mu @ w)
    return (X_dv @ w + b).astype(np.float64), (X_te @ w + b).astype(np.float64)


def _fit_logreg_balanced_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    X_te: np.ndarray,
    reg_c: float,
    max_iter: int = 250,
    ftol: float = 1e-9,
    gtol: float = 1e-4,
    x0: Optional[np.ndarray] = None,
    X_tr_T: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Binary (or multiclass) L2-regularized balanced LogisticRegression solved via scipy L-BFGS-B.

    Objective is divided by N (both sample weights and L2 penalty) so its argmin is identical
    while keeping gradient norms O(1) independent of sample size N.
    """
    classes = np.unique(y_tr)
    n, d = X_tr.shape
    counts = {int(c): float(np.sum(y_tr == c)) for c in classes}
    n_cls = float(len(classes))
    sample_w = np.array([1.0 / (n_cls * counts[int(y)]) for y in y_tr], dtype=np.float64)
    lam = 1.0 / max(float(n) * float(reg_c), 1e-12)
    Xt = X_tr_T if X_tr_T is not None else np.ascontiguousarray(X_tr.T)

    if len(classes) == 2 and classes[0] == 0 and classes[1] == 1:
        y_bin = y_tr.astype(np.float64)
        init_p = x0.copy() if (x0 is not None and x0.shape == (d + 1,)) else np.zeros(d + 1, dtype=np.float64)

        def _obj_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            z = X_tr @ w + b
            loss_vec = np.logaddexp(0.0, z) - y_bin * z
            loss = float(np.dot(sample_w, loss_vec) + 0.5 * lam * np.dot(w, w))
            p = expit(z)
            diff_w = sample_w * (p - y_bin)
            grad = np.empty_like(params)
            grad[:d] = Xt @ diff_w + lam * w
            grad[d] = float(np.sum(diff_w))
            return loss, grad

        res = minimize(
            _obj_grad,
            x0=init_p,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "ftol": ftol, "gtol": gtol},
        )
        w_opt = res.x[:d]
        b_opt = float(res.x[d])
        prob_dv = expit(X_dv @ w_opt + b_opt)
        prob_te = expit(X_te @ w_opt + b_opt)
        return (prob_dv >= 0.5).astype(y_tr.dtype), (prob_te >= 0.5).astype(y_tr.dtype), prob_te.astype(np.float64), res.x

    # Generic multiclass fallback via softmax cross-entropy
    k_cls = len(classes)
    c2i = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.array([c2i[int(y)] for y in y_tr], dtype=np.int64)
    Y_oh = np.zeros((n, k_cls), dtype=np.float64)
    Y_oh[np.arange(n), y_idx] = 1.0
    init_mc = x0.copy() if (x0 is not None and x0.shape == (k_cls * d + k_cls,)) else np.zeros(k_cls * d + k_cls, dtype=np.float64)

    def _obj_grad_mc(params: np.ndarray) -> Tuple[float, np.ndarray]:
        W = params[: k_cls * d].reshape(k_cls, d)
        b = params[k_cls * d :]
        logits = X_tr @ W.T + b[None, :]
        lmax = np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits - lmax)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        log_p = (logits - lmax) - np.log(np.sum(ex, axis=1, keepdims=True))
        nll = -np.sum(Y_oh * log_p, axis=1)
        loss = float(np.dot(sample_w, nll) + 0.5 * lam * np.sum(W * W))
        diff = sample_w[:, None] * (probs - Y_oh)
        grad_W = diff.T @ X_tr + lam * W
        grad_b = np.sum(diff, axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    res = minimize(
        _obj_grad_mc,
        x0=init_mc,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": ftol, "gtol": gtol},
    )
    W_opt = res.x[: k_cls * d].reshape(k_cls, d)
    b_opt = res.x[k_cls * d :]
    pred_dv = classes[np.argmax(X_dv @ W_opt.T + b_opt[None, :], axis=1)]
    pred_te = classes[np.argmax(X_te @ W_opt.T + b_opt[None, :], axis=1)]
    return pred_dv.astype(y_tr.dtype), pred_te.astype(y_tr.dtype), None, res.x


def permute_labels_respecting_groups(
    y: np.ndarray,
    groups: Sequence[Any],
    seed: int,
) -> np.ndarray:
    """Permute labels preserving whole-group atomic units so constant groups are NEVER torn apart."""
    arr = np.asarray(y)
    n = int(arr.shape[0])
    if n == 0:
        return arr.copy()
    gids = [str(g) for g in groups]
    if len(gids) != n:
        raise ValueError(f"Length mismatch y={n} vs groups={len(gids)}")

    by_g: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(gids):
        by_g[g].append(i)
    gkeys = sorted(by_g.keys())
    rng = np.random.default_rng(int(seed))

    all_group_constant = all(len(set(arr[idxs].tolist())) == 1 for idxs in by_g.values())
    if all_group_constant:
        # Bucket by exact group size when >=2 groups share size so marginals stay exact,
        # OR permute across all groups if sizes are mostly distinct.
        by_size: Dict[int, List[str]] = defaultdict(list)
        for g in gkeys:
            by_size[len(by_g[g])].append(g)
        multi_size_ok = all(len(gs) >= 2 for gs in by_size.values())
        y_out = np.empty_like(arr)
        if multi_size_ok:
            for _, gs in sorted(by_size.items()):
                vals = np.array([arr[by_g[g][0]] for g in gs], dtype=arr.dtype)
                perm = vals[rng.permutation(len(gs))]
                for g, pv in zip(gs, perm):
                    for idx in by_g[g]:
                        y_out[idx] = pv
            return y_out
        g_vals = np.array([arr[by_g[g][0]] for g in gkeys], dtype=arr.dtype)
        perm_vals = g_vals[rng.permutation(len(gkeys))]
        for g, pv in zip(gkeys, perm_vals):
            for idx in by_g[g]:
                y_out[idx] = pv
        return y_out

    # Mixed within-group labels: permute whole-group tuples ONLY across equal-size groups!
    by_size2: Dict[int, List[str]] = defaultdict(list)
    for g in gkeys:
        by_size2[len(by_g[g])].append(g)
    y_out = np.empty_like(arr)
    for sz, gs in sorted(by_size2.items()):
        if len(gs) >= 2:
            tuples = [arr[by_g[g]].copy() for g in gs]
            perm_idx = rng.permutation(len(gs))
            for g, pi in zip(gs, perm_idx):
                tup = tuples[int(pi)]
                # Shuffle order inside mixed group tuple too, while keeping constant groups identical
                if len(set(tup.tolist())) > 1:
                    tup = tup[rng.permutation(sz)]
                for pos_i, idx in enumerate(by_g[g]):
                    y_out[idx] = tup[pos_i]
        else:
            for g in gs:
                tup = arr[by_g[g]].copy()
                if len(set(tup.tolist())) > 1:
                    tup = tup[rng.permutation(len(tup))]
                for pos_i, idx in enumerate(by_g[g]):
                    y_out[idx] = tup[pos_i]
    return y_out


# ---------------------------------------------------------------------------
# Stage 1: `e04_fdr_recompute` (CPU Job 4)
# ---------------------------------------------------------------------------

def _precompute_ridge_spectral(X_tr: np.ndarray) -> Dict[str, Any]:
    """Precompute eigendecomposition of centered X_tr once so Ridge refits take <0.1ms per perm."""
    n, d = X_tr.shape
    x_mu = np.mean(X_tr, axis=0)
    Xc = X_tr - x_mu[None, :]
    is_primal = n >= d
    gram = (Xc.T @ Xc) if is_primal else (Xc @ Xc.T)
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    return {
        "x_mu": x_mu,
        "Xc_T": np.ascontiguousarray(Xc.T),
        "evals": evals,
        "evecs": evecs,
        "evecs_T": np.ascontiguousarray(evecs.T),
        "is_primal": is_primal,
    }


def _fit_ridge_from_spectral_predict(
    spec: Dict[str, Any],
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    X_te: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    y_mu = float(np.mean(y_tr))
    yc = y_tr.astype(np.float64) - y_mu
    denom = spec["evals"] + float(alpha)
    if spec["is_primal"]:
        rhs = spec["Xc_T"] @ yc
        w = spec["evecs"] @ ((spec["evecs_T"] @ rhs) / denom)
    else:
        dual = spec["evecs"] @ ((spec["evecs_T"] @ yc) / denom)
        w = spec["Xc_T"] @ dual
    b = y_mu - float(spec["x_mu"] @ w)
    return (X_dv @ w + b).astype(np.float64), (X_te @ w + b).astype(np.float64)


def _build_feature_grid_np(
    reps_tr: Dict[str, np.ndarray],
    reps_dv: Dict[str, np.ndarray],
    reps_te: Dict[str, np.ndarray],
    pca_grid: Sequence[Optional[int]] = PCA_GRID,
    with_ridge_cache: bool = False,
) -> Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]]]:
    grid: Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]]] = {}
    for lname in sorted(reps_tr.keys()):
        Xtr_s, Xdv_s, Xte_s = _standardize_split(
            reps_tr[lname].astype(np.float64),
            reps_dv[lname].astype(np.float64),
            reps_te[lname].astype(np.float64),
        )
        entries: List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]] = []
        for pca_d in pca_grid:
            if pca_d is not None and (min(Xtr_s.shape) <= pca_d + 2):
                continue
            if pca_d is not None:
                Xtr, Xdv, Xte = _pca_split(Xtr_s, Xdv_s, Xte_s, pca_d)
            else:
                Xtr, Xdv, Xte = Xtr_s, Xdv_s, Xte_s
            Xt = np.ascontiguousarray(Xtr.T)
            rcache = _precompute_ridge_spectral(Xtr) if with_ridge_cache else None
            entries.append((pca_d, Xtr, Xdv, Xte, Xt, rcache))
        grid[lname] = entries
    return grid


def _fit_and_select_dev_locked_np(
    feat_grid: Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]]],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    is_regression: bool = False,
    fast_perm_mode: bool = False,
) -> Dict[str, Any]:
    best_cfg: Optional[Dict[str, Any]] = None
    best_dev_sc = -1e18
    best_te_pred: Optional[np.ndarray] = None
    best_te_prob: Optional[np.ndarray] = None
    layer_dev_scores: Dict[str, float] = {}
    layer_test_scores: Dict[str, float] = {}

    ftol = 1e-6 if fast_perm_mode else 1e-9
    gtol = 1e-3 if fast_perm_mode else 1e-4
    max_iter = 100 if fast_perm_mode else 250

    for lname in sorted(feat_grid.keys()):
        best_l_dev = -1e18
        best_l_te = 0.0
        for pca_d, Xtr, Xdv, Xte, Xt, rcache in feat_grid[lname]:
            prev_x: Optional[np.ndarray] = None
            for reg_c in C_GRID:
                if is_regression:
                    if rcache is not None:
                        dv_p, te_p = _fit_ridge_from_spectral_predict(rcache, y_tr, Xdv, Xte, alpha=1.0 / reg_c)
                    else:
                        dv_p, te_p = _fit_ridge_predict(Xtr, y_tr, Xdv, Xte, alpha=1.0 / reg_c)
                    dv_sc = -_mae_np(y_dv, dv_p)
                    te_sc = _mae_np(y_te, te_p)
                    te_prob = None
                else:
                    dv_p, te_p, te_prob, prev_sol = _fit_logreg_balanced_predict(
                        Xtr,
                        y_tr,
                        Xdv,
                        Xte,
                        reg_c=reg_c,
                        max_iter=max_iter,
                        ftol=ftol,
                        gtol=gtol,
                        x0=(prev_x if fast_perm_mode else None),
                        X_tr_T=Xt,
                    )
                    if fast_perm_mode:
                        prev_x = prev_sol
                    dv_sc = _balanced_accuracy_np(y_dv, dv_p)
                    te_sc = _balanced_accuracy_np(y_te, te_p)
                if dv_sc > best_l_dev:
                    best_l_dev = dv_sc
                    best_l_te = te_sc
                if dv_sc > best_dev_sc:
                    best_dev_sc = dv_sc
                    best_cfg = {"layer": lname, "pca_dim": pca_d, "C": reg_c}
                    best_te_pred = te_p
                    best_te_prob = te_prob
        layer_dev_scores[lname] = float(best_l_dev)
        layer_test_scores[lname] = float(best_l_te)

    assert best_te_pred is not None
    out: Dict[str, Any] = {
        "selected_on_dev": best_cfg,
        "dev_best_score": float(best_dev_sc),
        "per_layer_dev_score": layer_dev_scores,
        "per_layer_test_at_dev_hparam": layer_test_scores,
        "test_pred": best_te_pred,
        "test_prob": best_te_prob,
    }
    if is_regression:
        out["test_mae"] = _mae_np(y_te, best_te_pred)
        out["effect_metric"] = "neg_mae"
        out["effect_score"] = -float(out["test_mae"])
    else:
        out["test_balanced_acc"] = _balanced_accuracy_np(y_te, best_te_pred)
        out["test_macro_f1"] = _macro_f1_np(y_te, best_te_pred)
        out["test_auroc"] = _binary_auroc_np(y_te, best_te_prob) if best_te_prob is not None else None
        out["effect_metric"] = "balanced_accuracy"
        out["effect_score"] = float(out["test_balanced_acc"])
    return out


def _fixed_predictor_perm_eval(
    y_te: np.ndarray,
    pred_nat: np.ndarray,
    g_te: Sequence[str],
    is_regression: bool,
    n_perm: int = 999,
    seed_offset: int = 1001,
) -> Dict[str, Any]:
    """Fixed-predictor group-preserving permutation test (B=999, p_min=0.001) + paired cluster CI."""
    obs = _score_probe_metric_np(y_te, pred_nat, is_regression=is_regression)
    null_scores = np.empty(int(n_perm), dtype=np.float64)
    n_ge = 0
    for b in range(int(n_perm)):
        y_sh = permute_labels_respecting_groups(y_te, g_te, seed=seed_offset + b)
        sc = _score_probe_metric_np(y_sh, pred_nat, is_regression=is_regression)
        null_scores[b] = sc
        if sc >= obs:
            n_ge += 1
    p_perm = float((1 + n_ge) / (int(n_perm) + 1))

    # Group-clustered 95% bootstrap CI on test metric itself!
    if is_regression:
        errs = -np.abs(y_te.astype(np.float64) - pred_nat.astype(np.float64))
        ci_95 = cluster_bootstrap_ci(errs.tolist(), g_te, n_boot=2000, seed=42)
    else:
        # Group-clustered balanced accuracy bootstrap
        by_g: Dict[str, List[int]] = defaultdict(list)
        for i, g in enumerate(g_te):
            by_g[str(g)].append(i)
        gkeys = sorted(by_g.keys())
        n_g = len(gkeys)
        classes = sorted(set(y_te.tolist()))
        tot_g = np.zeros((n_g, len(classes)), dtype=np.float64)
        hit_g = np.zeros((n_g, len(classes)), dtype=np.float64)
        for gi, gk in enumerate(gkeys):
            idxs = by_g[gk]
            ys = y_te[idxs]
            ps = pred_nat[idxs]
            for ci_idx, cv in enumerate(classes):
                m_c = ys == cv
                tot_g[gi, ci_idx] = float(np.sum(m_c))
                hit_g[gi, ci_idx] = float(np.sum(m_c & (ps == cv)))
        if n_g >= 2:
            rng = np.random.default_rng(42)
            picks = rng.integers(0, n_g, size=(2000, n_g))
            tot_b = tot_g[picks].sum(axis=1)
            hit_b = hit_g[picks].sum(axis=1)
            pres = tot_b > 0
            b_vals = np.where(pres, hit_b / np.maximum(tot_b, 1.0), 0.0).sum(axis=1) / np.maximum(pres.sum(axis=1), 1)
            ci_95 = {
                "mean": obs,
                "std": float(np.std(b_vals, ddof=1)),
                "ci_low": float(np.quantile(b_vals, 0.025)),
                "ci_high": float(np.quantile(b_vals, 0.975)),
                "n_items": int(y_te.size),
                "n_groups": n_g,
            }
        else:
            ci_95 = {"mean": obs, "std": 0.0, "ci_low": obs, "ci_high": obs, "n_items": int(y_te.size), "n_groups": n_g}

    return {
        "p_method": "fixed_predictor_group_perm",
        "B": int(n_perm),
        "p_resolution": float(1.0 / (int(n_perm) + 1)),
        "raw_p": p_perm,
        "perm_count_ge": n_ge,
        "null_mean": float(np.mean(null_scores)),
        "null_std": float(np.std(null_scores)),
        "null_max": float(np.max(null_scores)),
        "effect": float(obs),
        "delta_vs_null_mean": float(obs - float(np.mean(null_scores))),
        "ci_95": ci_95,
    }


def _full_pipeline_refit_perm_eval(
    feat_grid: Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]]],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    g_tr: Sequence[str],
    g_dv: Sequence[str],
    g_te: Sequence[str],
    nat: Dict[str, Any],
    is_regression: bool,
    n_perm: int = 99,
    seed_offset: int = 201,
) -> Dict[str, Any]:
    """Full-pipeline refit permutation null (refits scaler+PCA+probe+dev-selection for B permutations)."""
    obs = float(nat["effect_score"])
    null_scores = np.empty(int(n_perm), dtype=np.float64)
    n_ge = 0
    layer_freq: Counter = Counter()
    for b in range(int(n_perm)):
        ytr_sh = permute_labels_respecting_groups(y_tr, g_tr, seed=seed_offset + b)
        ydv_sh = permute_labels_respecting_groups(y_dv, g_dv, seed=seed_offset + 5000 + b)
        if not is_regression and (len(set(ytr_sh.tolist())) < 2 or len(set(ydv_sh.tolist())) < 2):
            null_scores[b] = _score_probe_metric_np(y_te, np.full_like(y_te, ytr_sh[0]), is_regression=False)
        else:
            sh = _fit_and_select_dev_locked_np(
                feat_grid, ytr_sh, ydv_sh, y_te, is_regression=is_regression, fast_perm_mode=True
            )
            null_scores[b] = float(sh["effect_score"])
            if sh["selected_on_dev"]:
                layer_freq[sh["selected_on_dev"]["layer"]] += 1
        if null_scores[b] >= obs:
            n_ge += 1
    p_perm = float((1 + n_ge) / (int(n_perm) + 1))
    return {
        "p_method": "full_pipeline_refit_perm",
        "B": int(n_perm),
        "p_resolution": float(1.0 / (int(n_perm) + 1)),
        "raw_p": p_perm,
        "perm_count_ge": n_ge,
        "null_mean": float(np.mean(null_scores)),
        "null_std": float(np.std(null_scores)),
        "null_max": float(np.max(null_scores)),
        "effect": float(obs),
        "delta_vs_null_mean": float(obs - float(np.mean(null_scores))),
        "selected_layers_freq": dict(layer_freq),
    }


def _fit_lexical_tfidf_baseline_np(
    texts_tr: Sequence[str],
    texts_dv: Sequence[str],
    texts_te: Sequence[str],
    y_tr: np.ndarray,
    y_dv: np.ndarray,
    y_te: np.ndarray,
    is_regression: bool,
    max_features: int = 2000,
) -> Dict[str, Any]:
    """Pure-NumPy word+char n-gram TF-IDF lexical text-only control (no sklearn dependency)."""
    def _ngrams(txt: str) -> List[str]:
        s = f" {re.sub(r'[^a-z0-9 ]+', ' ', str(txt).lower()).strip()} "
        words = s.split()
        toks = list(words)
        toks.extend(f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1))
        toks.extend(f"c_{s[i:i+4]}" for i in range(max(0, len(s) - 3)))
        return toks

    df: Counter = Counter()
    tr_toks = [_ngrams(t) for t in texts_tr]
    for toks in tr_toks:
        df.update(set(toks))
    vocab_items = [w for w, _ in df.most_common(max_features)]
    v2i = {w: i for i, w in enumerate(vocab_items)}
    n_tr = float(len(tr_toks))
    idf = np.array([math.log((1.0 + n_tr) / (1.0 + df[w])) + 1.0 for w in vocab_items], dtype=np.float64)

    def _encode(texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(v2i)), dtype=np.float64)
        for ri, txt in enumerate(texts):
            cnts = Counter(_ngrams(txt))
            for tok, c in cnts.items():
                j = v2i.get(tok)
                if j is not None:
                    mat[ri, j] = (1.0 + math.log(float(c))) * idf[j]
            nm = np.linalg.norm(mat[ri])
            if nm > 1e-12:
                mat[ri] /= nm
        return mat

    Xtr = _encode(texts_tr)
    Xdv = _encode(texts_dv)
    Xte = _encode(texts_te)
    best_dv = -1e18
    best_te_p = None
    for reg_c in (0.1, 1.0, 5.0):
        if is_regression:
            dv_p, te_p = _fit_ridge_predict(Xtr, y_tr, Xdv, Xte, alpha=1.0 / reg_c)
            sc = -_mae_np(y_dv, dv_p)
        else:
            dv_p, te_p, _, _ = _fit_logreg_balanced_predict(Xtr, y_tr, Xdv, Xte, reg_c=reg_c)
            sc = _balanced_accuracy_np(y_dv, dv_p)
        if sc > best_dv:
            best_dv = sc
            best_te_p = te_p
    assert best_te_p is not None
    if is_regression:
        tr_med = float(np.median(y_tr))
        return {
            "lexical_test_mae": _mae_np(y_te, best_te_p),
            "majority_prior_test_mae": _mae_np(y_te, np.full_like(y_te, tr_med, dtype=np.float64)),
        }
    maj = int(Counter(y_tr.tolist()).most_common(1)[0][0])
    return {
        "lexical_test_bal_acc": _balanced_accuracy_np(y_te, best_te_p),
        "majority_prior_test_bal_acc": _balanced_accuracy_np(y_te, np.full_like(y_te, maj)),
    }


def _load_npz_dict(npz_p: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_p) as z:
        return {k: z[k] for k in z.files}


def _align_fiq_v01_split(
    npz_p: Path,
    rows: List[Dict[str, Any]],
    scope: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[str]]:
    with np.load(npz_p, allow_pickle=True) as z:
        id2i = {str(x): i for i, x in enumerate(z["image_ids"].tolist())}
        filt = [r for r in rows if (scope == "all" or r["category"] == scope) and str(r["image_id"]) in id2i]
        idxs = [id2i[str(r["image_id"])] for r in filt]
        reps = {k: z[k][idxs] for k in z.files if k != "image_ids"}
    y = np.array([int(r["has_X"]) for r in filt], dtype=np.int64)
    g = [str(r["group_id"]) for r in filt]
    return reps, y, g


def _init_e04_worker(coh_path_str: str) -> None:
    global _W_COH
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_k] = "1"
    _W_COH = read_json(coh_path_str)


def _e04_worker_task(args_tuple: Tuple[str, str, str, int, int, bool]) -> Dict[str, Any]:
    mk, v2_root_str, coh_path_str, b_fixed, _, _ = args_tuple
    limit_ctx = _threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext()
    t0 = time.time()
    v2_root = Path(v2_root_str)
    with limit_ctx:
        coh = _W_COH if _W_COH is not None else read_json(coh_path_str)

        cells: List[Dict[str, Any]] = []
        f09_gallery_entry: Optional[Dict[str, Any]] = None
        nat_cache: Dict[str, Any] = {}

        # 1. EDIR query tasks (7 tasks)
        e04_ed = v2_root / "models/edir" / mk / "e04_reps"
        if (e04_ed / "edir_query_train.npz").is_file():
            r_tr = _load_npz_dict(e04_ed / "edir_query_train.npz")
            r_dv = _load_npz_dict(e04_ed / "edir_query_dev.npz")
            r_te = _load_npz_dict(e04_ed / "edir_query_test.npz")
            for tname, is_reg, tag_scope in EDIR_TASKS:
                i_tr = [i for i, r in enumerate(coh["e04_edir_v2"]["train"]) if r["labels"][tname] != -1]
                i_dv = [i for i, r in enumerate(coh["e04_edir_v2"]["dev"]) if r["labels"][tname] != -1]
                i_te = [i for i, r in enumerate(coh["e04_edir_v2"]["test"]) if r["labels"][tname] != -1]
                ytr = np.array([coh["e04_edir_v2"]["train"][i]["labels"][tname] for i in i_tr])
                ydv = np.array([coh["e04_edir_v2"]["dev"][i]["labels"][tname] for i in i_dv])
                yte = np.array([coh["e04_edir_v2"]["test"][i]["labels"][tname] for i in i_te])
                gte = [str(coh["e04_edir_v2"]["test"][i]["group_id"]) for i in i_te]
                sub_tr = {k: v[i_tr] for k, v in r_tr.items()}
                sub_dv = {k: v[i_dv] for k, v in r_dv.items()}
                sub_te = {k: v[i_te] for k, v in r_te.items()}

                feat_grid = _build_feature_grid_np(sub_tr, sub_dv, sub_te, with_ridge_cache=is_reg)
                nat = _fit_and_select_dev_locked_np(feat_grid, ytr, ydv, yte, is_regression=is_reg)
                fixed_res = _fixed_predictor_perm_eval(
                    yte, nat["test_pred"], gte, is_regression=is_reg, n_perm=b_fixed
                )

                vis_key = next((k for k in VISION_ONLY_QUERY_LAYERS if k in feat_grid), None)
                img_only_info: Optional[Dict[str, Any]] = None
                if vis_key is not None:
                    vis_nat = _fit_and_select_dev_locked_np({vis_key: feat_grid[vis_key]}, ytr, ydv, yte, is_regression=is_reg)
                    img_only_info = {
                        "layer": vis_key,
                        "effect_score": float(vis_nat["effect_score"]),
                        "delta_native_minus_image_only": float(nat["effect_score"]) - float(vis_nat["effect_score"]),
                    }

                cid = f"edir|{mk}|{tname}"
                nat_cache[cid] = {"effect_score": float(nat["effect_score"]), "selected_on_dev": nat["selected_on_dev"]}
                cells.append({
                    "cell_id": cid,
                    "dataset": "edir",
                    "model": mk,
                    "task": tname,
                    "scope": "query",
                    "label_scope": tag_scope,
                    "is_regression": is_reg,
                    "n_train": int(ytr.size),
                    "n_dev": int(ydv.size),
                    "n_test": int(yte.size),
                    "selected_on_dev": nat["selected_on_dev"],
                    "native_effect": float(nat["effect_score"]),
                    "test_auroc": nat.get("test_auroc"),
                    "test_macro_f1": nat.get("test_macro_f1"),
                    "image_only_control": img_only_info,
                    "fixed_predictor_group_perm": fixed_res,
                    "full_pipeline_refit_perm": None,
                })
            del r_tr, r_dv, r_te

        # 2. F09 pre- vs post-pooling gallery probes
        if (e04_ed / "edir_f09_gal_train.npz").is_file():
            g_tr = _load_npz_dict(e04_ed / "edir_f09_gal_train.npz")
            g_dv = _load_npz_dict(e04_ed / "edir_f09_gal_dev.npz")
            g_te = _load_npz_dict(e04_ed / "edir_f09_gal_test.npz")
            tr_f09 = [r for r in coh["e04_edir_v2"]["train"] if r["labels"]["F09_cardinality_1to4"] != -1]
            dv_f09 = [r for r in coh["e04_edir_v2"]["dev"] if r["labels"]["F09_cardinality_1to4"] != -1]
            te_f09 = [r for r in coh["e04_edir_v2"]["test"] if r["labels"]["F09_cardinality_1to4"] != -1]
            ytr_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in tr_f09])
            ydv_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in dv_f09])
            yte_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in te_f09])
            gte_f = [str(r["group_id"]) for r in te_f09]

            f09_grid = _build_feature_grid_np(g_tr, g_dv, g_te, with_ridge_cache=True)
            nat_f09 = _fit_and_select_dev_locked_np(f09_grid, ytr_f, ydv_f, yte_f, is_regression=True)
            pre_k = next((k for k in F09_PRE_POOL_LAYERS if k in f09_grid), None)
            post_k = next((k for k in F09_POST_POOL_LAYERS if k in f09_grid), None)
            pre_post: Dict[str, Any] = {
                "overall_selected": nat_f09["selected_on_dev"],
                "overall_test_mae": nat_f09["test_mae"],
                "native_effect_score": float(nat_f09["effect_score"]),
                "fixed_predictor_group_perm": _fixed_predictor_perm_eval(
                    yte_f, nat_f09["test_pred"], gte_f, is_regression=True, n_perm=b_fixed
                ),
                "full_pipeline_refit_perm": None,
            }
            if pre_k and post_k:
                pre_res = _fit_and_select_dev_locked_np({pre_k: f09_grid[pre_k]}, ytr_f, ydv_f, yte_f, is_regression=True)
                post_res = _fit_and_select_dev_locked_np({post_k: f09_grid[post_k]}, ytr_f, ydv_f, yte_f, is_regression=True)
                abs_pre = np.abs(yte_f.astype(np.float64) - pre_res["test_pred"])
                abs_post = np.abs(yte_f.astype(np.float64) - post_res["test_pred"])
                pre_post["pre_layer"] = pre_k
                pre_post["post_layer"] = post_k
                pre_post["pre_test_mae"] = pre_res["test_mae"]
                pre_post["post_test_mae"] = post_res["test_mae"]
                pre_post["paired_mae_post_minus_pre_ci"] = paired_cluster_bootstrap_ci(abs_post, abs_pre, gte_f)
            f09_gallery_entry = pre_post

        # 3. FIQ V01 paired gallery tasks
        e04_f = v2_root / "models/fashioniq" / mk / "e04_reps"
        if e04_f.is_dir():
            is_percat = mk in ("limn", "clvcnet")
            scopes = ("dress", "shirt", "toptee") if is_percat else ("all",)
            for attr_name, split_dict in coh["e04_v01_fiq_gal"].items():
                for sc in scopes:
                    sfx = f"_{sc}" if is_percat else ""
                    p_tr = e04_f / f"fiq_v01_gal_train{sfx}.npz"
                    p_dv = e04_f / f"fiq_v01_gal_dev{sfx}.npz"
                    p_te = e04_f / f"fiq_v01_gal_test{sfx}.npz"
                    if not (p_tr.is_file() and p_dv.is_file() and p_te.is_file()):
                        continue
                    rtr, ytr, _ = _align_fiq_v01_split(p_tr, split_dict["train"], sc)
                    rdv, ydv, _ = _align_fiq_v01_split(p_dv, split_dict["dev"], sc)
                    rte, yte, gte = _align_fiq_v01_split(p_te, split_dict["test"], sc)
                    if len(set(ytr.tolist())) < 2 or len(set(ydv.tolist())) < 2 or len(set(yte.tolist())) < 2:
                        continue
                    feat_grid = _build_feature_grid_np(rtr, rdv, rte)
                    nat = _fit_and_select_dev_locked_np(feat_grid, ytr, ydv, yte, is_regression=False)
                    fixed_res = _fixed_predictor_perm_eval(
                        yte, nat["test_pred"], gte, is_regression=False, n_perm=b_fixed
                    )
                    cid = f"fiq_v01|{mk}|{attr_name}|{sc}"
                    nat_cache[cid] = {"effect_score": float(nat["effect_score"]), "selected_on_dev": nat["selected_on_dev"]}
                    cells.append({
                        "cell_id": cid,
                        "dataset": "fashioniq",
                        "model": mk,
                        "task": attr_name,
                        "scope": sc,
                        "label_scope": "verified_human_caption_gallery_attr",
                        "is_regression": False,
                        "n_train": int(ytr.size),
                        "n_dev": int(ydv.size),
                        "n_test": int(yte.size),
                        "selected_on_dev": nat["selected_on_dev"],
                        "native_effect": float(nat["effect_score"]),
                        "test_auroc": nat.get("test_auroc"),
                        "test_macro_f1": nat.get("test_macro_f1"),
                        "fixed_predictor_group_perm": fixed_res,
                        "full_pipeline_refit_perm": None,
                    })

    return {
        "model": mk,
        "cells": cells,
        "f09_gallery": f09_gallery_entry,
        "nat_cache": nat_cache,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _e04_refit_subtask(
    args_tuple: Tuple[str, str, str, str, str, str, int, Dict[str, Any]],
) -> Tuple[str, str, Dict[str, Any], float]:
    """Run B full-pipeline refit permutations for ONE `(model, task)` cell so all 8 CPU cores stay busy."""
    kind, mk, tname, sc, v2_root_str, coh_path_str, b_refit, nat_info = args_tuple
    limit_ctx = _threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext()
    t0 = time.time()
    v2_root = Path(v2_root_str)
    with limit_ctx:
        coh = _W_COH if _W_COH is not None else read_json(coh_path_str)
        e04_ed = v2_root / "models/edir" / mk / "e04_reps"

        if kind == "edir":
            r_tr = _load_npz_dict(e04_ed / "edir_query_train.npz")
            r_dv = _load_npz_dict(e04_ed / "edir_query_dev.npz")
            r_te = _load_npz_dict(e04_ed / "edir_query_test.npz")
            is_reg = (tname == "F09_cardinality_1to4")
            i_tr = [i for i, r in enumerate(coh["e04_edir_v2"]["train"]) if r["labels"][tname] != -1]
            i_dv = [i for i, r in enumerate(coh["e04_edir_v2"]["dev"]) if r["labels"][tname] != -1]
            i_te = [i for i, r in enumerate(coh["e04_edir_v2"]["test"]) if r["labels"][tname] != -1]
            ytr = np.array([coh["e04_edir_v2"]["train"][i]["labels"][tname] for i in i_tr])
            ydv = np.array([coh["e04_edir_v2"]["dev"][i]["labels"][tname] for i in i_dv])
            yte = np.array([coh["e04_edir_v2"]["test"][i]["labels"][tname] for i in i_te])
            gtr = [str(coh["e04_edir_v2"]["train"][i]["group_id"]) for i in i_tr]
            gdv = [str(coh["e04_edir_v2"]["dev"][i]["group_id"]) for i in i_dv]
            gte = [str(coh["e04_edir_v2"]["test"][i]["group_id"]) for i in i_te]
            feat_grid = _build_feature_grid_np(
                {k: v[i_tr] for k, v in r_tr.items()},
                {k: v[i_dv] for k, v in r_dv.items()},
                {k: v[i_te] for k, v in r_te.items()},
                with_ridge_cache=is_reg,
            )
            res = _full_pipeline_refit_perm_eval(feat_grid, ytr, ydv, yte, gtr, gdv, gte, nat_info, is_regression=is_reg, n_perm=b_refit)
            return kind, f"edir|{mk}|{tname}", res, round(time.time() - t0, 2)

        if kind == "f09_gal":
            g_tr = _load_npz_dict(e04_ed / "edir_f09_gal_train.npz")
            g_dv = _load_npz_dict(e04_ed / "edir_f09_gal_dev.npz")
            g_te = _load_npz_dict(e04_ed / "edir_f09_gal_test.npz")
            tr_f09 = [r for r in coh["e04_edir_v2"]["train"] if r["labels"]["F09_cardinality_1to4"] != -1]
            dv_f09 = [r for r in coh["e04_edir_v2"]["dev"] if r["labels"]["F09_cardinality_1to4"] != -1]
            te_f09 = [r for r in coh["e04_edir_v2"]["test"] if r["labels"]["F09_cardinality_1to4"] != -1]
            ytr_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in tr_f09])
            ydv_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in dv_f09])
            yte_f = np.array([r["labels"]["F09_cardinality_1to4"] for r in te_f09])
            gtr_f = [str(r["group_id"]) for r in tr_f09]
            gdv_f = [str(r["group_id"]) for r in dv_f09]
            gte_f = [str(r["group_id"]) for r in te_f09]
            f09_grid = _build_feature_grid_np(g_tr, g_dv, g_te, with_ridge_cache=True)
            res = _full_pipeline_refit_perm_eval(f09_grid, ytr_f, ydv_f, yte_f, gtr_f, gdv_f, gte_f, nat_info, is_regression=True, n_perm=b_refit)
            return kind, mk, res, round(time.time() - t0, 2)

        # kind == "fiq"
        e04_f = v2_root / "models/fashioniq" / mk / "e04_reps"
        is_percat = mk in ("limn", "clvcnet")
        sfx = f"_{sc}" if is_percat else ""
        split_dict = coh["e04_v01_fiq_gal"][tname]
        rtr, ytr, gtr = _align_fiq_v01_split(e04_f / f"fiq_v01_gal_train{sfx}.npz", split_dict["train"], sc)
        rdv, ydv, gdv = _align_fiq_v01_split(e04_f / f"fiq_v01_gal_dev{sfx}.npz", split_dict["dev"], sc)
        rte, yte, gte = _align_fiq_v01_split(e04_f / f"fiq_v01_gal_test{sfx}.npz", split_dict["test"], sc)
        feat_grid = _build_feature_grid_np(rtr, rdv, rte)
        res = _full_pipeline_refit_perm_eval(feat_grid, ytr, ydv, yte, gtr, gdv, gte, nat_info, is_regression=False, n_perm=b_refit)
        return kind, f"fiq_v01|{mk}|{tname}|{sc}", res, round(time.time() - t0, 2)


def _audit_v2_e04_fdr_discrepancy(v2_e04_path: Path) -> Dict[str, Any]:
    """Reproduce exact 201/212 (p_onesided) vs 198/212 (p_perm K=25) discrepancy and list all 11 flips."""
    d = read_json(v2_e04_path)
    bh_v2 = d["bh_fdr_table"]
    cell_keys = list(bh_v2.keys())
    p_boot: List[float] = []
    p_perm_k25: List[float] = []

    for ck in cell_keys:
        parts = ck.split("|")
        if parts[0] == "edir":
            _, mk, tname = parts
            node = d["edir_by_model"][mk][tname]
        else:
            _, mk, attr, sc = parts
            node_parent = d["fiq_v01_paired_gallery_by_model"][mk][attr]
            node = node_parent[sc] if mk in ("limn", "clvcnet") else node_parent
        paired = node["paired_native_minus_shuffled"]
        p_boot.append(float(paired["p_onesided"]))
        p_perm_k25.append(float(paired["p_perm_empirical"]))

    bh_boot = benjamini_hochberg(p_boot, alpha=0.05)
    bh_perm = benjamini_hochberg(p_perm_k25, alpha=0.05)

    flips: List[Dict[str, Any]] = []
    for i, ck in enumerate(cell_keys):
        if bh_boot["rejected"][i] != bh_perm["rejected"][i]:
            flips.append({
                "cell_id": ck,
                "p_onesided_boot": p_boot[i],
                "q_bh_boot": bh_boot["q_values"][i],
                "reject_boot": bh_boot["rejected"][i],
                "p_perm_k25": p_perm_k25[i],
                "q_bh_perm_k25": bh_perm["q_values"][i],
                "reject_perm_k25": bh_perm["rejected"][i],
                "flip_direction": "boot_only" if bh_boot["rejected"][i] else "perm_only",
            })

    return {
        "v2_source_file": str(v2_e04_path),
        "n_fdr_tests": len(cell_keys),
        "v2_reported_rejected": int(d.get("n_fdr_rejected_alpha05", -1)),
        "recomputed_bh_on_p_onesided_rejected": int(bh_boot["n_rejected"]),
        "recomputed_bh_on_p_perm_k25_rejected": int(bh_perm["n_rejected"]),
        "n_flipped_cells": len(flips),
        "n_boot_only": sum(1 for f in flips if f["flip_direction"] == "boot_only"),
        "n_perm_only": sum(1 for f in flips if f["flip_direction"] == "perm_only"),
        "flipped_cells": flips,
    }


def run_e04_fdr_recompute(
    v2_root: Path = V2_ARTIFACT_ROOT,
    output_dir: Optional[Path] = None,
    workers: int = MAX_WORKERS,
    b_fixed: int = 999,
    b_refit: int = 99,
    refit_models: Sequence[str] = DEFAULT_REFIT_MODELS,
    run_models: Optional[Sequence[str]] = None,
    root_mirror_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CPU Job 4: audit v2 FDR flip, fixed-predictor group perm (B=999), and targeted refit perm (B=99)."""
    t0 = time.time()
    out_d = Path(output_dir) if output_dir is not None else (V3_ARTIFACT_ROOT / "e04_fdr")
    out_d.mkdir(parents=True, exist_ok=True)

    v2_e04_p = v2_root / "aggregated/e04_probes_v2.json"
    if not v2_e04_p.is_file() and (v2_root / "e04_v2_results.json").is_file():
        v2_e04_p = v2_root / "e04_v2_results.json"
    v2_audit = _audit_v2_e04_fdr_discrepancy(v2_e04_p)

    coh_p = v2_root / "manifest/cohorts_v2.json"
    coh = read_json(coh_p)

    # Pure-CPU lexical & majority baselines on EDIR
    lex_baselines: Dict[str, Any] = {}
    for tname, is_reg, tag_scope in EDIR_TASKS:
        tr_r = [r for r in coh["e04_edir_v2"]["train"] if r["labels"][tname] != -1]
        dv_r = [r for r in coh["e04_edir_v2"]["dev"] if r["labels"][tname] != -1]
        te_r = [r for r in coh["e04_edir_v2"]["test"] if r["labels"][tname] != -1]
        ytr = np.array([r["labels"][tname] for r in tr_r])
        ydv = np.array([r["labels"][tname] for r in dv_r])
        yte = np.array([r["labels"][tname] for r in te_r])
        lex = _fit_lexical_tfidf_baseline_np(
            [r["text"] for r in tr_r],
            [r["text"] for r in dv_r],
            [r["text"] for r in te_r],
            ytr,
            ydv,
            yte,
            is_regression=is_reg,
        )
        lex["n_train"] = len(tr_r)
        lex["n_dev"] = len(dv_r)
        lex["n_test"] = len(te_r)
        lex["label_scope"] = tag_scope
        lex_baselines[tname] = lex
    del coh

    panel_keys = [spec.key for spec in MODEL_SPECS]
    if run_models is None or any(m == "all" for m in run_models):
        model_keys = list(panel_keys)
    else:
        model_keys = [m for m in run_models if m != "gme" and m in panel_keys]
    is_subset = set(model_keys) != set(panel_keys)
    subset_hash = (
        hashlib.sha256(",".join(sorted(model_keys)).encode("utf-8")).hexdigest()[:10]
        if is_subset
        else None
    )
    refit_req = [m.strip().lower() for m in refit_models if m.strip()]
    refit_set = {m for m in refit_req if m in model_keys}
    missing_refit = [m for m in refit_req if m not in panel_keys]

    n_workers = max(1, min(MAX_WORKERS, int(workers), max(1, len(model_keys))))
    results_by_mk: Dict[str, Dict[str, Any]] = {}
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_init_e04_worker,
        initargs=(str(coh_p),),
    ) as pool:
        futs = {
            pool.submit(_e04_worker_task, (mk, str(v2_root), str(coh_p), int(b_fixed), int(b_refit), False)): mk
            for mk in model_keys
        }
        for fut in as_completed(futs):
            res_m = fut.result()
            results_by_mk[res_m["model"]] = res_m
            print(f"[E04-FIXED-V3] {res_m['model']} finished ({len(res_m['cells'])} cells in {res_m['elapsed_sec']}s)", flush=True)

        # Phase B: Dispatch fine-grained (model, task) refit permutations across ALL n_workers!
        if refit_set and int(b_refit) > 0:
            refit_jobs = []
            for mk in model_keys:
                if mk not in refit_set:
                    continue
                rm = results_by_mk[mk]
                nc = rm["nat_cache"]
                for c in rm["cells"]:
                    kind = "edir" if c["dataset"] == "edir" else "fiq"
                    refit_jobs.append((kind, mk, c["task"], c["scope"], str(v2_root), str(coh_p), int(b_refit), nc[c["cell_id"]]))
                if rm["f09_gallery"] is not None:
                    nat_f = {
                        "effect_score": rm["f09_gallery"]["native_effect_score"],
                        "selected_on_dev": rm["f09_gallery"]["overall_selected"],
                    }
                    refit_jobs.append(("f09_gal", mk, "F09_gallery", "gallery", str(v2_root), str(coh_p), int(b_refit), nat_f))

            cell_lookup = {c["cell_id"]: c for mk in model_keys for c in results_by_mk[mk]["cells"]}
            futs_r = [pool.submit(_e04_refit_subtask, j) for j in refit_jobs]
            done_cnt = 0
            for fut in as_completed(futs_r):
                kind, key, ref_res, dt_r = fut.result()
                done_cnt += 1
                if kind == "f09_gal":
                    results_by_mk[key]["f09_gallery"]["full_pipeline_refit_perm"] = ref_res
                else:
                    cell_lookup[key]["full_pipeline_refit_perm"] = ref_res
                if done_cnt % 10 == 0 or done_cnt == len(futs_r):
                    print(f"[E04-REFIT-V3] {done_cnt}/{len(futs_r)} tasks complete (last={key} {dt_r}s)", flush=True)

    # Canonical ordering matching v2 (EDIR first, then FIQ V01) for clean comparison
    all_cells: List[Dict[str, Any]] = []
    f09_gal_by_model: Dict[str, Any] = {}
    for mk in model_keys:
        if results_by_mk[mk]["f09_gallery"] is not None:
            f09_gal_by_model[mk] = results_by_mk[mk]["f09_gallery"]
        all_cells.extend(c for c in results_by_mk[mk]["cells"] if c["dataset"] == "edir")
    for mk in model_keys:
        all_cells.extend(c for c in results_by_mk[mk]["cells"] if c["dataset"] == "fashioniq")

    # Apply BH-FDR across exact valid family for fixed_predictor_group_perm
    p_fixed = [c["fixed_predictor_group_perm"]["raw_p"] for c in all_cells]
    bh_fixed = benjamini_hochberg(p_fixed, alpha=0.05)
    for i, c in enumerate(all_cells):
        c["fixed_predictor_group_perm"]["q_bh"] = bh_fixed["q_values"][i]
        c["fixed_predictor_group_perm"]["reject_fdr05"] = bh_fixed["rejected"][i]
        c["fixed_predictor_group_perm"]["family_size"] = bh_fixed["n_valid"]

    # Apply BH-FDR cleanly over targeted full_pipeline_refit_perm cells!
    refit_indices = [i for i, c in enumerate(all_cells) if c["full_pipeline_refit_perm"] is not None]
    if refit_indices:
        p_refit = [all_cells[i]["full_pipeline_refit_perm"]["raw_p"] for i in refit_indices]
        bh_refit = benjamini_hochberg(p_refit, alpha=0.05)
        for ri, ci in enumerate(refit_indices):
            all_cells[ci]["full_pipeline_refit_perm"]["q_bh"] = bh_refit["q_values"][ri]
            all_cells[ci]["full_pipeline_refit_perm"]["reject_fdr05"] = bh_refit["rejected"][ri]
            all_cells[ci]["full_pipeline_refit_perm"]["family_size"] = bh_refit["n_valid"]

    # Compare v2 bootstrap FDR vs fixed_predictor_group_perm (B=999) + full_pipeline_refit_perm
    v2_table = read_json(v2_e04_p)["bh_fdr_table"]
    v2_vs_v3_fixed_flips = []
    for c in all_cells:
        cid = c["cell_id"]
        if cid in v2_table:
            v2_rej = bool(v2_table[cid]["reject_fdr05"])
            v3_rej = bool(c["fixed_predictor_group_perm"]["reject_fdr05"])
            if v2_rej != v3_rej:
                v2_vs_v3_fixed_flips.append({
                    "cell_id": cid,
                    "v2_reject_fdr05": v2_rej,
                    "v2_p_onesided": v2_table[cid]["p_raw"],
                    "v3_fixed_reject_fdr05": v3_rej,
                    "v3_fixed_p_perm": c["fixed_predictor_group_perm"]["raw_p"],
                    "v3_fixed_q_bh": c["fixed_predictor_group_perm"]["q_bh"],
                })

    bh_fdr_ledger = [
        {
            "cell_id": c["cell_id"],
            "dataset": c["dataset"],
            "model": c["model"],
            "task": c["task"],
            "scope": c["scope"],
            "p_perm_empirical": c["fixed_predictor_group_perm"]["raw_p"],
            "q_bh_perm": c["fixed_predictor_group_perm"]["q_bh"],
            "reject_fdr05": c["fixed_predictor_group_perm"]["reject_fdr05"],
        }
        for c in all_cells
    ]

    npz_files = sorted(v2_root.glob("models/*/*/e04_reps/*.npz"))
    out_p = out_d / (f"e04_fdr_v3_subset_{subset_hash}.json" if is_subset else "e04_fdr_v3.json")
    payload = {
        "suite": "E04_v3_fdr_recompute",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "code_version": V3_CODE_VERSION,
        "evidence_tier": "reanalysis_of_seen_test",
        "is_subset": is_subset,
        "models_evaluated": model_keys,
        "pca_method": "exact_svd_numpy",
        "pca_method_note": (
            "Uses deterministic numpy.linalg.svd with svd_flip sign convention on standardized train features; "
            "minor deterministic differences vs v2 sklearn randomized SVD may occur on pca=64/128 cells."
        ),
        "n_npz_files_discovered": len(npz_files),
        "n_models_evaluated": len(model_keys),
        "v2_ledger_discrepancy_audit": v2_audit,
        "family_1_fixed_predictor_group_perm": {
            "p_method": "fixed_predictor_group_perm",
            "B": int(b_fixed),
            "p_resolution": float(1.0 / (int(b_fixed) + 1)),
            "family_size": bh_fixed["n_valid"],
            "n_rejected_alpha05": bh_fixed["n_rejected"],
            "flips_vs_v2_reported": v2_vs_v3_fixed_flips,
        },
        "family_2_full_pipeline_refit_perm": {
            "p_method": "full_pipeline_refit_perm",
            "B": int(b_refit),
            "p_resolution": float(1.0 / (int(b_refit) + 1)),
            "targeted_models": sorted(refit_set),
            "not_present_in_panel": missing_refit,
            "family_size": len(refit_indices),
            "n_rejected_alpha05": (sum(1 for i in refit_indices if all_cells[i]["full_pipeline_refit_perm"]["reject_fdr05"])),
        },
        "bh_fdr_ledger": bh_fdr_ledger,
        "controls": {
            "edir_lexical_and_majority_baselines": lex_baselines,
        },
        "edir_f09_pre_vs_post_pooling_gallery": f09_gal_by_model,
        "cells": all_cells,
        "elapsed_sec": round(time.time() - t0, 2),
        "source_digests": {"e04_probes_v2": record_file_digest(v2_e04_p)},
    }
    write_json_atomic(out_p, payload)
    mirror_root = (
        Path(root_mirror_dir)
        if root_mirror_dir is not None
        else (out_d.parent if out_d.name == "e04_fdr" else out_d)
    )
    mirror_name = (
        f"e04_fdr_recompute_v3_subset_{subset_hash}.json" if is_subset else "e04_fdr_recompute_v3.json"
    )
    write_json_atomic(mirror_root / mirror_name, payload)
    print(
        f"[E04-FDR-V3 DONE] fixed({b_fixed}): {bh_fixed['n_rejected']}/{bh_fixed['n_valid']} | "
        f"refit({b_refit}): {payload['family_2_full_pipeline_refit_perm']['n_rejected_alpha05']}/{len(refit_indices)} "
        f"-> {out_p} ({payload['elapsed_sec']}s)",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 2: `recompute_core_v3` (CPU Job 5)
# ---------------------------------------------------------------------------

def _e05_table_from_rows(
    rows: Sequence[Dict[str, Any]],
    base_field: str = "m_add50",
    eps_tie: float = TIE_TOLERANCE_PRIMARY,
) -> Dict[str, Any]:
    def _sgn(v: float) -> str:
        if v > eps_tie:
            return "+"
        if v < -eps_tie:
            return "-"
        return "0"

    sign_cube: Counter = Counter()
    n_it_pos = n_ppp_neg = n_ppp_tie = n_synergy = 0
    rescue = harm = both_ok = both_bad = any_tie = 0
    f_vals: List[float] = []
    b_vals: List[float] = []
    grps: List[str] = []

    for r in rows:
        mi = float(r["m_img"])
        mt = float(r["m_txt"])
        mb = float(r[base_field])
        mf = float(r["m_fus"])
        si, st, sf, sb = _sgn(mi), _sgn(mt), _sgn(mf), _sgn(mb)
        sign_cube[f"I{si}_T{st}_F{sf}"] += 1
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
            f_ok = sf == "+"
            b_ok = sb == "+"
            if f_ok and not b_ok:
                rescue += 1
                f_vals.append(1.0); b_vals.append(0.0)
            elif b_ok and not f_ok:
                harm += 1
                f_vals.append(0.0); b_vals.append(1.0)
            elif f_ok and b_ok:
                both_ok += 1
                f_vals.append(1.0); b_vals.append(1.0)
            else:
                both_bad += 1
                f_vals.append(0.0); b_vals.append(0.0)
            grps.append(str(r.get("source_group_id", r.get("group_id", r["query_id"]))))

    n_tot = len(rows)
    n_nt = rescue + harm + both_ok + both_bad
    acc_f = (both_ok + rescue) / max(n_nt, 1)
    acc_b = (both_ok + harm) / max(n_nt, 1)
    delta_acc = acc_f - acc_b
    rh_diff = (rescue - harm) / max(n_nt, 1)
    id_gap = abs(delta_acc - rh_diff)
    assert id_gap < 1e-12, f"E05 identity gap {id_gap}"

    ci_acc = paired_cluster_bootstrap_ci(f_vals, b_vals, grps, n_boot=2000, seed=42)
    all_grps = [str(r.get("source_group_id", r.get("group_id", r["query_id"]))) for r in rows]
    ci_margin = paired_cluster_bootstrap_ci(
        [float(r["m_fus"]) for r in rows],
        [float(r[base_field]) for r in rows],
        all_grps,
        n_boot=2000,
        seed=42,
    )
    return {
        "n_total": n_tot,
        "eps_tie": float(eps_tie),
        "baseline_field": base_field,
        "sign_cube": dict(sorted(sign_cube.items())),
        "n_Ipos_Tpos": n_it_pos,
        "n_Ipos_Tpos_Fneg": n_ppp_neg,
        "n_Ipos_Tpos_Ftie": n_ppp_tie,
        "f29_cond_rate_strict_neg": n_ppp_neg / max(n_it_pos, 1),
        "f29_uncond_rate_strict_neg": n_ppp_neg / max(n_tot, 1),
        "f29_v1_le0_rate": (n_ppp_neg + n_ppp_tie) / max(n_it_pos, 1),
        "n_synergy_Ineg_Tneg_Fpos": n_synergy,
        "vs_baseline": {
            "n_non_tie": n_nt,
            "n_any_tie": any_tie,
            "rescue": rescue,
            "harm": harm,
            "both_right": both_ok,
            "both_wrong": both_bad,
            "acc_F_non_tie": acc_f,
            "acc_B_non_tie": acc_b,
            "delta_acc_F_minus_B": delta_acc,
            "rescue_minus_harm_over_N": rh_diff,
            "identity_abs_gap": id_gap,
            "paired_cluster_ci_acc_delta": ci_acc,
            "paired_cluster_ci_pair_margin_delta": ci_margin,
        },
    }


def recompute_e05_independent(
    v2_root: Path = V2_ARTIFACT_ROOT,
    v3_root: Path = V3_ARTIFACT_ROOT,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recompute E05/F29 completely from raw per-query JSONL files (48 panel + GME EDIR + optional GME PP full)."""
    datasets_out: Dict[str, Any] = {}
    diff_table: List[Dict[str, Any]] = []
    primary_neg_by_ds = {
        "edir": ("neg_same_scene", ("pairwise_by_neg_type", "verified_same_scene", "vs_add50_tol1e-5")),
        "fashioniq": ("neg_verified", ("pairwise_by_neg_type", "verified_contradicting_neg", "vs_add50_tol1e-5")),
        "pinpoint": ("neg_id", ("pairwise_by_neg_type", "verified_explicit_neg", "vs_add50_tol1e-5")),
    }
    blip_keys = {s.key for s in MODEL_SPECS if s.family.startswith("blip2")}

    for ds in ("edir", "fashioniq", "pinpoint"):
        neg_t, v2_path_keys = primary_neg_by_ds[ds]
        models_res: Dict[str, Any] = {}
        for spec in MODEL_SPECS:
            pq_p = v2_root / "models" / ds / spec.key / "e05_v2_per_query.jsonl"
            js_p = v2_root / "models" / ds / spec.key / "e05_v2.json"
            if not pq_p.is_file():
                continue
            rows_all = read_jsonl(pq_p)
            rows_prim = [r for r in rows_all if r.get("neg_type") == neg_t]
            by_tol_50 = {
                str(tol): _e05_table_from_rows(rows_prim, base_field="m_add50", eps_tie=tol)
                for tol in TIE_TOLERANCE_SENSITIVITY
            }
            vs_dev = _e05_table_from_rows(rows_prim, base_field="m_adddev", eps_tie=TIE_TOLERANCE_PRIMARY)

            # Diff against v2 e05_v2.json reported summary numbers (unpacking per_category_3ckpt for limn/clvcnet)
            if js_p.is_file():
                v2_d = read_json(js_p)
                if v2_d.get("per_category_3ckpt"):
                    for cat, cat_d in sorted((v2_d.get("by_category") or {}).items()):
                        cur = cat_d
                        for k in v2_path_keys:
                            cur = cur.get(k, {})
                        if isinstance(cur, dict) and "vs_baseline" in cur:
                            cat_rows = [r for r in rows_prim if r.get("category") == cat]
                            v3_cat = _e05_table_from_rows(
                                cat_rows, base_field="m_add50", eps_tie=TIE_TOLERANCE_PRIMARY
                            )
                            diff_table.append({
                                "dataset": ds,
                                "model": spec.key,
                                "category": cat,
                                "v2_f29_cond": cur.get("f29_cond_rate_strict_neg"),
                                "v3_f29_cond": v3_cat["f29_cond_rate_strict_neg"],
                                "abs_diff_f29_cond": abs(float(cur["f29_cond_rate_strict_neg"]) - float(v3_cat["f29_cond_rate_strict_neg"])),
                                "v2_delta_acc": cur["vs_baseline"].get("delta_acc_F_minus_B"),
                                "v3_delta_acc": v3_cat["vs_baseline"]["delta_acc_F_minus_B"],
                                "abs_diff_delta_acc": abs(float(cur["vs_baseline"]["delta_acc_F_minus_B"]) - float(v3_cat["vs_baseline"]["delta_acc_F_minus_B"])),
                            })
                else:
                    cur = v2_d
                    for k in v2_path_keys:
                        cur = cur.get(k, {})
                    if isinstance(cur, dict) and "vs_baseline" in cur:
                        v3_c = by_tol_50[str(TIE_TOLERANCE_PRIMARY)]
                        diff_table.append({
                            "dataset": ds,
                            "model": spec.key,
                            "v2_f29_cond": cur.get("f29_cond_rate_strict_neg"),
                            "v3_f29_cond": v3_c["f29_cond_rate_strict_neg"],
                            "abs_diff_f29_cond": abs(float(cur["f29_cond_rate_strict_neg"]) - float(v3_c["f29_cond_rate_strict_neg"])),
                            "v2_delta_acc": cur["vs_baseline"].get("delta_acc_F_minus_B"),
                            "v3_delta_acc": v3_c["vs_baseline"]["delta_acc_F_minus_B"],
                            "abs_diff_delta_acc": abs(float(cur["vs_baseline"]["delta_acc_F_minus_B"]) - float(v3_c["vs_baseline"]["delta_acc_F_minus_B"])),
                        })

            models_res[spec.key] = {
                "family": spec.family,
                "n_primary_pairs": len(rows_prim),
                "vs_add50_by_tol": by_tol_50,
                "vs_adddev_tol1e5": vs_dev,
            }

        all_k = sorted(models_res.keys())
        blip_k = [k for k in all_k if k in blip_keys]
        non_k = [k for k in all_k if k not in blip_keys]

        def _med(keys: Sequence[str], fn) -> Optional[float]:
            vals = [fn(models_res[k]) for k in keys]
            return float(np.median(vals)) if vals else None

        t1e5 = str(TIE_TOLERANCE_PRIMARY)
        datasets_out[ds] = {
            "n_models": len(all_k),
            "summary_medians": {
                "all_16": {
                    "f29_cond": _med(all_k, lambda x: x["vs_add50_by_tol"][t1e5]["f29_cond_rate_strict_neg"]),
                    "f29_uncond": _med(all_k, lambda x: x["vs_add50_by_tol"][t1e5]["f29_uncond_rate_strict_neg"]),
                    "delta_acc_vs_add50": _med(all_k, lambda x: x["vs_add50_by_tol"][t1e5]["vs_baseline"]["delta_acc_F_minus_B"]),
                    "delta_acc_vs_adddev": _med(all_k, lambda x: x["vs_adddev_tol1e5"]["vs_baseline"]["delta_acc_F_minus_B"]),
                },
                "blip2_10": {
                    "f29_cond": _med(blip_k, lambda x: x["vs_add50_by_tol"][t1e5]["f29_cond_rate_strict_neg"]),
                    "delta_acc_vs_add50": _med(blip_k, lambda x: x["vs_add50_by_tol"][t1e5]["vs_baseline"]["delta_acc_F_minus_B"]),
                },
                "non_blip2_6": {
                    "f29_cond": _med(non_k, lambda x: x["vs_add50_by_tol"][t1e5]["f29_cond_rate_strict_neg"]),
                    "delta_acc_vs_add50": _med(non_k, lambda x: x["vs_add50_by_tol"][t1e5]["vs_baseline"]["delta_acc_F_minus_B"]),
                },
            },
            "models": models_res,
        }

    # Include GME EDIR JSONL + optional GME PinPoint corpus_full JSONL (if Job 1 has already run!)
    gme_extra: Dict[str, Any] = {}
    gme_ed_pq = v2_root / "v07_gme_generalist/v07_gme_edir_e05_per_query.jsonl"
    if gme_ed_pq.is_file():
        g_rows = read_jsonl(gme_ed_pq)
        gme_extra["v07_gme_edir"] = {
            "vs_add50": _e05_table_from_rows(g_rows, base_field="m_add50", eps_tie=TIE_TOLERANCE_PRIMARY),
            "vs_adddev": _e05_table_from_rows(g_rows, base_field="m_adddev", eps_tie=TIE_TOLERANCE_PRIMARY),
        }
    gme_pp_pq = v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_e05_per_query.jsonl"
    if gme_pp_pq.is_file():
        gp_rows = read_jsonl(gme_pp_pq)
        gme_extra["v07_gme_pinpoint_full"] = {
            "status": "present",
            "vs_add50": _e05_table_from_rows(gp_rows, base_field="m_add50", eps_tie=TIE_TOLERANCE_PRIMARY),
            "vs_adddev": _e05_table_from_rows(gp_rows, base_field="m_adddev", eps_tie=TIE_TOLERANCE_PRIMARY),
        }
    else:
        gme_extra["v07_gme_pinpoint_full"] = {"status": "pending_gpu_job_1", "expected_path": str(gme_pp_pq)}

    max_v2_diff = max(
        (max(r["abs_diff_f29_cond"], r["abs_diff_delta_acc"]) for r in diff_table),
        default=0.0,
    )
    payload = {
        "suite": "E05_independent_recompute_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "evidence_tier": "reanalysis_of_seen_test",
        "n_panel_jsonl_files_read": sum(d["n_models"] for d in datasets_out.values()),
        "n_panel_files_parity_checked": len({(r["dataset"], r["model"]) for r in diff_table}),
        "datasets": datasets_out,
        "v07_gme": gme_extra,
        "v2_parity_diff_table": diff_table,
        "max_abs_diff_vs_v2": float(max_v2_diff),
        "all_identities_verified_lt_1e12": True,
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "e05_independent_recompute.json", payload)
    return payload


def recompute_e13_reanalysis(
    v2_root: Path = V2_ARTIFACT_ROOT,
    v3_root: Path = V3_ARTIFACT_ROOT,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recompute E13 3 separated contrasts, 30/30 monotonicity, CLIP retention & optional GME PP full."""
    coh = read_json(v2_root / "manifest/cohorts_v2.json")
    pp_te = read_jsonl(REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/test.jsonl")
    gal_pred_p = v2_root / "arbiter_clip/pinpoint/non_oracle_gallery_pred_l1.json"
    gp = read_json(gal_pred_p)
    arb_cids = read_json(gal_pred_p.parent / "corpus_ids.json")
    lbls = gp["l1_labels"]
    l1_to_cids_clip: Dict[str, set] = defaultdict(set)
    for cid_a, li in zip(arb_cids, gp["top1_idx"]):
        l1_to_cids_clip[lbls[int(li)]].add(str(cid_a))

    pred_l1 = coh["e13_pp_meta"]["non_oracle_text_pred_l1"]
    n_ret = 0
    pos_fracs = []
    for r in pp_te:
        qid = str(r["query_id"])
        pset = {str(p) for p in r["positive_ids"]}
        p1 = pred_l1.get(qid, {}).get("top1")
        pool = l1_to_cids_clip.get(p1, set())
        kept = pset & pool
        if kept:
            n_ret += 1
        pos_fracs.append(len(kept) / max(len(pset), 1))
    n_pp = len(pp_te)
    retention_rate = n_ret / max(n_pp, 1)

    pp_models: Dict[str, Any] = {}
    fiq_models: Dict[str, Any] = {}
    mono_checks: List[Dict[str, Any]] = []

    for spec in MODEL_SPECS:
        p_pp = v2_root / "models/pinpoint" / spec.key / "e13_v2.json"
        if p_pp.is_file():
            d = read_json(p_pp)
            full_m = float(d["full_gallery_mAP@10"])
            orac_m = float(d["oracle_target_cat_mAP@10"])
            rand_m = float(d["size_matched_random_same_pos_mAP@10"])
            clip_u = float(d["non_oracle_clip_gal_pred_top1_cat_mAP@10"])
            ret_m = float(d["non_oracle_clip_gal_top1_any_pos_retained_rate"])
            clip_c = clip_u / max(ret_m, 1e-12)
            c1 = orac_m - full_m
            c2 = orac_m - rand_m
            c3_u = clip_u - full_m
            c3_c = clip_c - full_m
            mono_checks.append({"dataset": "pinpoint", "model": spec.key, "oracle_minus_full": c1, "monotone": c1 >= -1e-12})
            pp_models[spec.key] = {
                "full_mAP@10": full_m,
                "oracle_pos_preserving_mAP@10": orac_m,
                "random_pos_preserving_same_size_mAP@10": rand_m,
                "clip_pred_routing_uncond_mAP@10": clip_u,
                "clip_pred_routing_cond_given_retained_mAP@10": clip_c,
                "contrast_1_oracle_minus_full": c1,
                "contrast_2_oracle_minus_random_same_size": c2,
                "contrast_3_clip_pred_uncond_minus_full": c3_u,
                "contrast_3_clip_pred_cond_minus_full": c3_c,
                "clip_any_pos_retained_rate": ret_m,
                "clip_top1_mean_pool_size": d.get("non_oracle_clip_gal_top1_mean_pool_size"),
            }

        p_fiq = v2_root / "models/fashioniq" / spec.key / "e13_v2.json"
        if p_fiq.is_file():
            d = read_json(p_fiq)
            if d.get("skipped"):
                fiq_models[spec.key] = {"status": "unsupported", "reason": "per_cat_3ckpt_model"}
            else:
                full_r = float(d["unified_full_R@10"])
                orac_r = float(d["per_cat_R@10"])
                rand_r = float(d["size_matched_random_same_pos_R@10"])
                c1 = orac_r - full_r
                c2 = orac_r - rand_r
                mono_checks.append({"dataset": "fashioniq", "model": spec.key, "oracle_minus_full": c1, "monotone": c1 >= -1e-12})
                fiq_models[spec.key] = {
                    "status": "ok",
                    "unified_full_R@10": full_r,
                    "oracle_pos_preserving_cat_R@10": orac_r,
                    "random_pos_preserving_same_size_R@10": rand_r,
                    "contrast_1_oracle_minus_full": c1,
                    "contrast_2_oracle_minus_random_same_size": c2,
                }
        elif spec.key in ("limn", "clvcnet"):
            fiq_models[spec.key] = {"status": "unsupported", "reason": "per_cat_3ckpt_model"}

    gme_e13_p = v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json"
    gme_e13 = (
        read_json(gme_e13_p).get("e13_corpus_full")
        if gme_e13_p.is_file()
        else {"status": "pending_gpu_job_1"}
    )

    n_mono = sum(1 for x in mono_checks if x["monotone"])
    assert len(mono_checks) == 30 and n_mono == 30, f"Expected 30/30 monotone E13 cells, got {n_mono}/{len(mono_checks)}"

    payload = {
        "suite": "E13_reanalysis_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "evidence_tier": "reanalysis_of_seen_test",
        "n_cells_checked": len(mono_checks),
        "n_monotone_oracle_ge_full": n_mono,
        "all_30_cells_monotone": n_mono == 30,
        "clip_top1_routing_retention_audit": {
            "n_test_queries": n_pp,
            "n_queries_any_pos_retained": n_ret,
            "any_pos_retained_rate": retention_rate,
            "n_zero_pos_pools": n_pp - n_ret,
            "mean_pos_fraction_retained": float(np.mean(pos_fracs)),
        },
        "pinpoint_16": pp_models,
        "fashioniq_14_plus_2_unsupported": fiq_models,
        "v07_gme_pinpoint_full_e13": gme_e13,
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "e13_reanalysis.json", payload)
    return payload


def _summarize_e16_domain_wraparound(dom_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact total draws, pigeonhole repeat slots, and wraparound IID invalidity per domain."""
    dom_wrap: Dict[str, Any] = {}
    for dom, dm in dom_meta.items():
        nq = int(dm["n_queries"])
        nb = int(dm["n_batches"])
        bs = int(dm["batch_size"])
        total_draws = nb * bs
        min_dup_slots = max(0, total_draws - nq)
        max_uniq = min(nq, total_draws)
        wrap_detected = bool(dm.get("wraparound", False)) or (total_draws > nq)
        dom_wrap[dom] = {
            **dm,
            "total_draws": total_draws,
            "min_repeated_query_slots": min_dup_slots,
            "max_unique_queries_possible": max_uniq,
            "pigeonhole_overlap_ratio": max(0.0, (total_draws - nq) / total_draws) if total_draws > 0 else 0.0,
            "iid_bootstrap_invalid_due_to_wraparound": wrap_detected,
        }
    return dom_wrap


def audit_e16_readonly(
    v2_root: Path = V2_ARTIFACT_ROOT,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pure 100% READ-ONLY audit of v2 E16 gradient & 3-seed balanced vs PCGrad runs (ZERO new E16 execution)."""
    e16_dir = v2_root / "v06_training/e16"
    models = ("clip4cir", "conesep", "sprc")
    grad_audit: Dict[str, Any] = {}
    arm_audit: Dict[str, Any] = {}

    for mk in models:
        gd_p = e16_dir / mk / "e16_multibatch_grad_ci.json"
        if gd_p.is_file():
            gd = read_json(gd_p)
            dom_meta = gd.get("domain_batching_meta", {})
            dom_wrap = _summarize_e16_domain_wraparound(dom_meta)
            grad_audit[mk] = {
                "n_independent_batches_reported": gd.get("n_independent_batches"),
                "batch_query_ids_persisted": False,
                "iid_ci_limitation": "Vehicles (n=24, bs=16 -> 192 draws) & Animals (n=71, bs=16 -> 192 draws) wrap around across batches; 12 batches are NOT IID.",
                "domain_meta": dom_wrap,
                "checkpoints": gd.get("checkpoints"),
            }

        seed_pairs: Dict[str, Any] = {}
        bal_vals, pc_vals = [], []
        for sd in ("42", "43", "44"):
            bp = e16_dir / mk / f"seed{sd}_mixed_balanced_top7.json"
            pp = e16_dir / mk / f"seed{sd}_mixed_pcgrad_top7.json"
            if not (bp.is_file() and pp.is_file()):
                continue
            b_d = read_json(bp)
            p_d = read_json(pp)
            b_nr = float(b_d["eval_corpus_test"]["noref_mAP@10"])
            p_nr = float(p_d["eval_corpus_test"]["noref_mAP@10"])
            bal_vals.append(b_nr)
            pc_vals.append(p_nr)
            arm_match = {
                "total_steps_match": b_d["total_steps"] == p_d["total_steps"],
                "total_exposures_match": b_d["total_exposures"] == p_d["total_exposures"],
                "exposure_per_domain_match": b_d["exposure_per_domain"] == p_d["exposure_per_domain"],
                "eval_corpus_scope": b_d["eval_corpus_test"]["corpus_scope"],
                "eval_n_corpus": b_d["eval_corpus_test"]["n_corpus"],
            }
            seed_pairs[sd] = {
                "balanced_noref_mAP@10": b_nr,
                "pcgrad_noref_mAP@10": p_nr,
                "delta_pcgrad_minus_balanced": p_nr - b_nr,
                "pcgrad_conflict_steps": p_d.get("pcgrad_conflict_steps"),
                "arm_match_check": arm_match,
            }
        arm_audit[mk] = {
            "seed_pairing_scope": "paired_stochastic_repeats_from_shared_base_state",
            "eval_corpus_scope": "corpus_test_8609_only",
            "per_query_or_ckpt_persisted": False,
            "by_seed": seed_pairs,
            "balanced_mean_noref_mAP10": float(np.mean(bal_vals)) if bal_vals else None,
            "pcgrad_mean_noref_mAP10": float(np.mean(pc_vals)) if pc_vals else None,
            "mean_delta_pcgrad_minus_balanced": (float(np.mean(pc_vals) - np.mean(bal_vals)) if bal_vals and pc_vals else None),
        }

    payload = {
        "suite": "E16_readonly_audit_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "execution_status": "deferred_out_of_scope",
        "audit_mode": "100pct_read_only",
        "evidence_tier": "reanalysis_of_seen_test",
        "grad_ci_audit": grad_audit,
        "balanced_vs_pcgrad_audit": arm_audit,
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "e16_readonly_audit.json", payload)
    return payload


def _smd_pair(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 0.0
    pooled = math.sqrt(0.5 * (float(a.var(ddof=1)) + float(b.var(ddof=1))))
    return (float(a.mean()) - float(b.mean())) / max(pooled, 1e-6)


def _cov_summary(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    return {
        "n": int(a.size),
        "sib_mean": float(a.mean()) if a.size else 0.0,
        "sib_std": float(a.std()) if a.size else 0.0,
        "oth_mean": float(b.mean()) if b.size else 0.0,
        "oth_std": float(b.std()) if b.size else 0.0,
        "mean_diff": float(a.mean() - b.mean()) if a.size else 0.0,
        "smd": _smd_pair(a, b),
    }


def _audit_all_sibling_caliper_support(
    v2_root: Path,
    calipers: Sequence[float] = (0.04, 0.06, 0.08, 0.10),
) -> Dict[str, Any]:
    """Re-scan ALL 3,500 EDIR train queries across ALL siblings vs single_median_sibling under calipers {0.04..0.10}."""
    edir_tr = read_jsonl(REPO_ROOT / "data/EDIR/splits/70_10_20_seed42/train.jsonl")
    tr_corp = read_jsonl(REPO_ROOT / "data/EDIR/splits/70_10_20_seed42/corpus_train.jsonl")
    tr_c_ids = [str(r["image_id"]) for r in tr_corp]
    tr_c_ids_arr = np.array(tr_c_ids, dtype=object)
    tr_c_stems = np.array([Path(c).stem.rsplit("_", 1)[0] for c in tr_c_ids], dtype=object)

    arb_d = v2_root / "arbiter_clip/edir"
    c_emb = np.load(arb_d / "corpus_emb.npy").astype(np.float32)
    c_ids = read_json(arb_d / "corpus_ids.json")
    c2i = {str(c): i for i, c in enumerate(c_ids)}
    r_emb = np.load(arb_d / "extra_ref_emb.npy").astype(np.float32)
    r_ids = read_json(arb_d / "extra_ref_ids.json")
    r2i = {str(c): i for i, c in enumerate(r_ids)}
    t_emb = np.load(arb_d / "train_text_emb.npy").astype(np.float32)
    t_qids = read_json(arb_d / "train_query_ids.json")
    tq2i = {str(q): i for i, q in enumerate(t_qids)}
    tr_c_emb = np.ascontiguousarray(c_emb[[c2i[c] for c in tr_c_ids]], dtype=np.float32)

    v2_cal = read_json(v2_root / "v06_training/v06_edir_caliper_match.json")
    v2_retained_qids = {qid for qid, info in v2_cal["by_query_id"].items() if info.get("in_caliper")}

    med_srs, med_ems = [], []
    all_items = []
    for r in edir_tr:
        qid = str(r["query_id"])
        rv = r_emb[r2i[str(r["ref_id"])]]
        tv = t_emb[tq2i[qid]]
        pos_id = str(r["positive_ids"][0])
        pv = c_emb[c2i[pos_id]]
        t_pos = float(np.dot(tv, pv))
        sibs = []
        for nid in r["negative_ids"]:
            nid_s = str(nid)
            if nid_s in c2i:
                nv = c_emb[c2i[nid_s]]
                sr = float(np.dot(rv, nv))
                em = float(t_pos - np.dot(tv, nv))
                sibs.append((sr, nid_s, em))
        sibs.sort(key=lambda x: (x[0], x[1]))
        med = sibs[len(sibs) // 2]
        med_srs.append(med[0])
        med_ems.append(med[2])
        all_items.append({
            "qid": qid,
            "stem": str(r["metadata"]["stem_base"]),
            "ref_id": str(r["ref_id"]),
            "pos_id": pos_id,
            "t_pos": t_pos,
            "sibs": sibs,
            "med_sib": med,
        })

    sd_sr = max(float(np.std(med_srs, ddof=1)), 1e-6)
    sd_em = max(float(np.std(med_ems, ddof=1)), 1e-6)
    cov = np.cov(np.stack([np.array(med_srs), np.array(med_ems)], axis=0))
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.diag([1.0 / (sd_sr * sd_sr), 1.0 / (sd_em * sd_em)])

    per_cal_all_sib: Dict[float, List[Tuple[str, float, float, float, float, float]]] = {float(c): [] for c in calipers}
    per_cal_med_sib: Dict[float, List[Tuple[str, float, float, float, float, float]]] = {float(c): [] for c in calipers}

    for s in range(0, len(all_items), 128):
        e = min(s + 128, len(all_items))
        chunk = all_items[s:e]
        rv = np.stack([r_emb[r2i[it["ref_id"]]] for it in chunk], axis=0)
        tv = np.stack([t_emb[tq2i[it["qid"]]] for it in chunk], axis=0)
        sim_ref_all = rv @ tr_c_emb.T
        sim_txt_all = tv @ tr_c_emb.T

        for bi, it in enumerate(chunk):
            s_ref_row = sim_ref_all[bi]
            m_edit_row = it["t_pos"] - sim_txt_all[bi]
            valid = (tr_c_stems != it["stem"]) & (s_ref_row < 0.99) & (tr_c_ids_arr != it["pos_id"]) & (tr_c_ids_arr != it["ref_id"])
            s_ref_v = s_ref_row[valid].astype(np.float64)
            m_edit_v = m_edit_row[valid].astype(np.float64)

            for cal in calipers:
                cf = float(cal)
                # 1. Single median sibling check
                msr, _, mem = it["med_sib"]
                ok_med = (np.abs(s_ref_v - msr) <= cf) & (np.abs(m_edit_v - mem) <= cf)
                if np.any(ok_med):
                    d_s = s_ref_v[ok_med] - msr
                    d_e = m_edit_v[ok_med] - mem
                    diff2 = np.stack([d_s, d_e], axis=-1)
                    maha = np.einsum("ni,ij,nj->n", diff2, inv_cov, diff2)
                    j = int(np.argmin(maha))
                    per_cal_med_sib[cf].append((it["qid"], msr, mem, float(s_ref_v[ok_med][j]), float(m_edit_v[ok_med][j]), float(math.sqrt(max(maha[j], 0.0)))))

                # 2. All-sibling search (minimum Mahalanobis distance across ANY sibling inside caliper box)
                best_pair = None
                for sib_sr, _, sib_em in it["sibs"]:
                    ok_s = (np.abs(s_ref_v - sib_sr) <= cf) & (np.abs(m_edit_v - sib_em) <= cf)
                    if not np.any(ok_s):
                        continue
                    d_s = s_ref_v[ok_s] - sib_sr
                    d_e = m_edit_v[ok_s] - sib_em
                    diff2 = np.stack([d_s, d_e], axis=-1)
                    maha = np.einsum("ni,ij,nj->n", diff2, inv_cov, diff2)
                    j = int(np.argmin(maha))
                    cand = (float(maha[j]), it["qid"], float(sib_sr), float(sib_em), float(s_ref_v[ok_s][j]), float(m_edit_v[ok_s][j]))
                    if best_pair is None or cand[0] < best_pair[0]:
                        best_pair = cand
                if best_pair is not None:
                    per_cal_all_sib[cf].append((best_pair[1], best_pair[2], best_pair[3], best_pair[4], best_pair[5], float(math.sqrt(max(best_pair[0], 0.0)))))

    sweep_report: Dict[str, Any] = {}
    for cal in calipers:
        cf = float(cal)
        all_hits = per_cal_all_sib[cf]
        med_hits = per_cal_med_sib[cf]
        all_qids = {x[0] for x in all_hits}
        med_qids = {x[0] for x in med_hits}
        newly_recovered = len(all_qids - v2_retained_qids)
        sib_a = np.array([x[1] for x in all_hits], dtype=np.float64)
        sib_e = np.array([x[2] for x in all_hits], dtype=np.float64)
        oth_a = np.array([x[3] for x in all_hits], dtype=np.float64)
        oth_e = np.array([x[4] for x in all_hits], dtype=np.float64)

        # Greedy SMD pruning (< 0.05) to measure retained vs dropped covariates on all-sibling pool
        keep = list(range(len(all_hits)))
        while len(keep) > 50:
            csr = _smd_pair(sib_a[keep], oth_a[keep])
            cem = _smd_pair(sib_e[keep], oth_e[keep])
            if abs(csr) < 0.05 and abs(cem) < 0.05:
                break
            dsr = (sib_a[keep] - oth_a[keep]) / sd_sr
            dem = (sib_e[keep] - oth_e[keep]) / sd_em
            keep.pop(int(np.argmax(csr * dsr + cem * dem)))
        keep_set = set(keep)
        drop_idx = [i for i in range(len(all_hits)) if i not in keep_set]

        sweep_report[f"{cf:.2f}"] = {
            "caliper": cf,
            "n_total_queries": len(all_items),
            "single_median_sibling_in_box": len(med_qids),
            "all_sibling_in_box": len(all_qids),
            "all_sibling_support_rate": len(all_qids) / max(len(all_items), 1),
            "unmatched_outside_caliper": len(all_items) - len(all_qids),
            "unmatched_rate": (len(all_items) - len(all_qids)) / max(len(all_items), 1),
            "newly_recovered_vs_v2_322": newly_recovered,
            "recovery_rate_among_v2_3178_excluded": newly_recovered / max(len(all_items) - len(v2_retained_qids), 1),
            "all_sibling_pre_prune_sim_ref": _cov_summary(sib_a, oth_a),
            "all_sibling_pre_prune_edit_margin": _cov_summary(sib_e, oth_e),
            "all_sibling_post_prune_005_n": len(keep),
            "all_sibling_post_prune_005_sim_ref": _cov_summary(sib_a[keep], oth_a[keep]),
            "all_sibling_post_prune_005_edit_margin": _cov_summary(sib_e[keep], oth_e[keep]),
            "all_sibling_dropped_n": len(drop_idx),
            "all_sibling_dropped_sim_ref": _cov_summary(sib_a[drop_idx], oth_a[drop_idx]) if drop_idx else None,
            "all_sibling_dropped_edit_margin": _cov_summary(sib_e[drop_idx], oth_e[drop_idx]) if drop_idx else None,
        }

    return {
        "v2_algorithm_retained_median_sibling_caliper06": len(v2_retained_qids),
        "v2_pre_match_sim_ref": v2_cal.get("pre_match_sim_ref"),
        "v2_post_match_sim_ref": v2_cal.get("post_match_sim_ref"),
        "v2_pre_match_edit_margin": v2_cal.get("pre_match_edit_margin"),
        "v2_post_match_edit_margin": v2_cal.get("post_match_edit_margin"),
        "caliper_sweep": sweep_report,
    }


def rename_e17_history_proxy_flags(e17_hist: Dict[str, Any]) -> Dict[str, Any]:
    """Rename v1/v2 `epoch_1_scene_lock_flag` -> `epoch_1_val_r10_ge_090_proxy` with provenance note."""
    renamed_e17: Dict[str, Any] = {}
    for ds, ds_models in (e17_hist.get("datasets", {}) or {}).items():
        ds_out = {}
        n_proxy_true = 0
        for mk, info in ds_models.items():
            rec = dict(info)
            if "epoch_1_scene_lock_flag" in rec:
                flag = bool(rec.pop("epoch_1_scene_lock_flag"))
                rec["epoch_1_val_r10_ge_090_proxy"] = flag
                rec["flag_provenance_note"] = (
                    "Proxy indicator ep1[R@10] >= 0.90 only; direct ep1 Scene@1 not logged in benchmark_runs."
                )
                if flag:
                    n_proxy_true += 1
            elif rec.get("epoch_1_val_r10_ge_090_proxy"):
                n_proxy_true += 1
            ds_out[mk] = rec
        renamed_e17[ds] = {
            "n_models": len(ds_out),
            "n_epoch_1_val_r10_ge_090_proxy": n_proxy_true,
            "models": ds_out,
        }
    return renamed_e17


def summarize_v06_scene_and_fws_metrics(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Scene@1, R@10 proxy, ForcedWithinScene_R@1 (denom=N), and CondR@1_given_Scene1 (denom=Scene1 hits)."""
    n = len(episodes)
    if n == 0:
        return {
            "n_queries": 0,
            "R@1": 0.0,
            "R@10": 0.0,
            "epoch_1_val_r10_ge_090_proxy": False,
            "Scene@1": 0.0,
            "ForcedWithinScene_R@1": 0.0,
            "fws_denom": 0,
            "CondR@1_given_Scene1": 0.0,
            "CondR@1_denom": 0,
        }
    r10 = sum(1 for e in episodes if e["r10_hit"]) / n
    scene1_hits = [e for e in episodes if e["top1_scene"] == e["scene"]]
    scene_at_1 = len(scene1_hits) / n
    full_r1 = sum(1 for e in episodes if e["top1_id"] == e["pos_id"]) / n
    fws_r1 = sum(1 for e in episodes if e["fws_top1_ok"]) / n
    cond_r1 = (sum(1 for e in scene1_hits if e["top1_id"] == e["pos_id"]) / len(scene1_hits)) if scene1_hits else 0.0
    return {
        "n_queries": n,
        "R@1": float(full_r1),
        "R@10": float(r10),
        "epoch_1_val_r10_ge_090_proxy": bool(r10 >= 0.90),
        "Scene@1": float(scene_at_1),
        "ForcedWithinScene_R@1": float(fws_r1),
        "fws_denom": int(n),
        "CondR@1_given_Scene1": float(cond_r1),
        "CondR@1_denom": int(len(scene1_hits)),
    }


def recompute_v06_e17(
    v2_root: Path = V2_ARTIFACT_ROOT,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recompute V06/E17: all-sibling caliper support, F14>=0.02 check, ep1 proxy rename + direct Scene@1."""
    cal_audit = _audit_all_sibling_caliper_support(v2_root)
    f14_thresh = PRACTICAL_EFFECT_THRESHOLDS["F14_same_scene_vs_matched_other_min"]

    v06_edir_dir = v2_root / "v06_training/edir"
    models = ("clip4cir", "conesep", "sprc")
    arms = (
        "baseline_0pct",
        "rand_other_25pct",
        "hard_other_matched_25pct",
        "hard_samescene_matched_25pct",
        "samescene_10pct",
        "samescene_50pct",
        "samescene_100pct",
    )
    f14_by_model: Dict[str, Any] = {}
    v06_ep1_scene1: Dict[str, Any] = {}

    for mk in models:
        arm_seed_res: Dict[str, Dict[str, Any]] = {}
        ep1_seeds: Dict[str, Any] = {}
        for arm in arms:
            arm_seed_res[arm] = {}
            for sd in ("42", "43", "44"):
                p = v06_edir_dir / mk / f"seed{sd}_{arm}.json"
                if not p.is_file():
                    continue
                d = read_json(p)
                bd = d["trajectory"]["best_dev"]
                arm_seed_res[arm][sd] = {
                    "R@1": float(bd["R@1"]),
                    "R@10": float(bd["R@10"]),
                    "Scene@1": float(bd["Scene@1"]),
                    "CondR@1_given_Scene1": float(bd["CondR@1_given_Scene1"]),
                    "CondR@1_denom": int(bd["CondR@1_denom"]),
                    "ForcedWithinScene_R@1": float(bd["ForcedWithinScene_R@1"]),
                }
                if arm == "baseline_0pct":
                    ep1 = d["trajectory"]["ep1"]
                    init_d = d["trajectory"]["init"]
                    ep1_seeds[sd] = {
                        "init_Scene@1": float(init_d["Scene@1"]),
                        "ep1_Scene@1": float(ep1["Scene@1"]),
                        "ep1_R@1": float(ep1["R@1"]),
                        "ep1_R@10": float(ep1["R@10"]),
                        "ep1_CondR@1_given_Scene1": float(ep1["CondR@1_given_Scene1"]),
                        "ep1_CondR@1_denom": int(ep1["CondR@1_denom"]),
                        "ep1_ForcedWithinScene_R@1": float(ep1["ForcedWithinScene_R@1"]),
                    }
        v06_ep1_scene1[mk] = {
            "seed_pairing_scope": "paired_stochastic_repeats_from_shared_base_state",
            "by_seed": ep1_seeds,
            "mean_ep1_Scene@1": float(np.mean([v["ep1_Scene@1"] for v in ep1_seeds.values()])),
            "mean_ep1_CondR@1_given_Scene1": float(np.mean([v["ep1_CondR@1_given_Scene1"] for v in ep1_seeds.values()])),
            "mean_ep1_ForcedWithinScene_R@1": float(np.mean([v["ep1_ForcedWithinScene_R@1"] for v in ep1_seeds.values()])),
        }

        # F14 exact contrast: `hard_samescene_matched_25pct - hard_other_matched_25pct` vs >= 0.02 threshold!
        by_seed_f14 = {}
        deltas = []
        for sd in ("42", "43", "44"):
            if sd in arm_seed_res["hard_samescene_matched_25pct"] and sd in arm_seed_res["hard_other_matched_25pct"]:
                ss_r1 = arm_seed_res["hard_samescene_matched_25pct"][sd]["R@1"]
                oh_r1 = arm_seed_res["hard_other_matched_25pct"][sd]["R@1"]
                delta = ss_r1 - oh_r1
                deltas.append(delta)
                by_seed_f14[sd] = {
                    "hard_samescene_R@1": ss_r1,
                    "hard_other_R@1": oh_r1,
                    "delta_F14": delta,
                    "meets_2pp_threshold": bool(delta >= f14_thresh),
                }
        mean_d = float(np.mean(deltas)) if deltas else float("nan")
        sd_d = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
        f14_by_model[mk] = {
            "seed_pairing_scope": "paired_stochastic_repeats_from_shared_base_state",
            "threshold_min": f14_thresh,
            "by_seed": by_seed_f14,
            "mean_delta_F14": mean_d,
            "seed_std": sd_d,
            "meets_practical_effect_2pp": bool(mean_d >= f14_thresh),
            "verdict": (
                "confirmed_ge_2pp" if mean_d >= f14_thresh else ("positive_below_2pp_threshold" if mean_d > 0 else "negative_reversal")
            ),
            "arms_summary": {
                arm: {
                    "mean_R@1": float(np.mean([x["R@1"] for x in sd_map.values()])),
                    "mean_ForcedWithinScene_R@1": float(np.mean([x["ForcedWithinScene_R@1"] for x in sd_map.values()])),
                    "mean_Scene@1": float(np.mean([x["Scene@1"] for x in sd_map.values()])),
                }
                for arm, sd_map in arm_seed_res.items() if sd_map
            },
        }

    # Rename E17 `epoch_1_scene_lock_flag` -> `epoch_1_val_r10_ge_090_proxy` across 16-model v1 history!
    e17_hist_p = v2_root / "v1_reanalysis/v1_e17_history_reanalysis.json"
    e17_hist = read_json(e17_hist_p) if e17_hist_p.is_file() else {}
    renamed_e17 = rename_e17_history_proxy_flags(e17_hist)

    payload = {
        "suite": "V06_E17_reanalysis_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "evidence_tier": "reanalysis_of_seen_test",
        "seed_pairing_scope": "paired_stochastic_repeats_from_shared_base_state",
        "caliper_all_sibling_support": cal_audit,
        "f14_practical_threshold_check": f14_by_model,
        "v06_baseline_direct_ep1_Scene1": v06_ep1_scene1,
        "e17_16model_history_renamed": renamed_e17,
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "v06_e17_reanalysis.json", payload)
    return payload


def _score_locked_bank_v04(
    bank_jsonl: Path,
    dev_ids: Optional[set] = None,
    taus: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50),
    taus_z: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 1.00, 2.00),
    target_idx_fn: Any = None,
    use_split_field: Optional[str] = None,
) -> Dict[str, Any]:
    rows = read_jsonl(bank_jsonl)
    if use_split_field == "split":
        dev_rows = [r for r in rows if r.get("split") == "dev"]
        eval_rows = [r for r in rows if r.get("split") == "test"]
    elif use_split_field == "stratified_split":
        dev_rows = [r for r in rows if r.get("stratified_split") == "dev"]
        eval_rows = [r for r in rows if r.get("stratified_split") == "test"]
    else:
        dev_rows = [r for r in rows if (dev_ids is not None and r["episode_id"] in dev_ids)]
        eval_rows = [r for r in rows if (dev_ids is None or r["episode_id"] not in dev_ids)]

    def _tune(drows: Sequence[Dict[str, Any]], field: str, grid: Sequence[float]) -> float:
        best_t, best_sc = float(grid[0]), -1.0
        for tau in grid:
            hits = 0
            for r in drows:
                sc = soft_min_stable(np.asarray(r[field], dtype=np.float64), tau=float(tau))
                t_i = target_idx_fn(r)
                if int(np.argmax(sc)) == t_i:
                    hits += 1
            acc = hits / max(len(drows), 1)
            if acc > best_sc + 1e-12:
                best_sc = acc
                best_t = float(tau)
        return best_t

    tau_raw = _tune(dev_rows, "atomic_scores", taus)
    tau_z = _tune(dev_rows, "atomic_scores_z", taus_z)

    def _eval_subset(erows: Sequence[Dict[str, Any]], tau_r: float, tau_zv: float) -> Dict[str, Any]:
        counts_raw: Counter = Counter()
        counts_z: Counter = Counter()
        for r in erows:
            t_i = target_idx_fn(r)
            joint = np.asarray(r["joint_scores"], dtype=np.float64)
            at_r = np.asarray(r["atomic_scores"], dtype=np.float64)
            at_z = np.asarray(r["atomic_scores_z"], dtype=np.float64)
            if int(np.argmax(joint)) == t_i:
                counts_raw["native"] += 1
                counts_z["native"] += 1
            if int(np.argmax(np.mean(at_r, axis=-1))) == t_i:
                counts_raw["mean"] += 1
            if int(np.argmax(np.min(at_r, axis=-1))) == t_i:
                counts_raw["min"] += 1
            if int(np.argmax(soft_min_stable(at_r, tau=tau_r))) == t_i:
                counts_raw["soft_min"] += 1
            if int(np.argmax(np.mean(at_z, axis=-1))) == t_i:
                counts_z["mean"] += 1
            if int(np.argmax(np.min(at_z, axis=-1))) == t_i:
                counts_z["min"] += 1
            if int(np.argmax(soft_min_stable(at_z, tau=tau_zv))) == t_i:
                counts_z["soft_min"] += 1
        n_e = max(len(erows), 1)
        return {
            "n_eval": len(erows),
            "raw_rates": {m: counts_raw[m] / n_e for m in ("native", "mean", "min", "soft_min")},
            "z_rates": {m: counts_z[m] / n_e for m in ("native", "mean", "min", "soft_min")},
        }

    return {
        "label_source": "proxy_awaiting_human",
        "n_dev": len(dev_rows),
        "tau_raw_dev": tau_raw,
        "tau_z_dev": tau_z,
        "eval_heldout": _eval_subset(eval_rows, tau_raw, tau_z),
        "eval_all": _eval_subset(rows, tau_raw, tau_z),
    }


def recompute_e08_v04_f26_e15_v05(
    v2_root: Path = V2_ARTIFACT_ROOT,
    v3_root: Path = V3_ARTIFACT_ROOT,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recompute & audit E08/V04, F26 PinPoint, E15, and V05 compositional split/4-combo LOO."""
    coh = read_json(v2_root / "manifest/cohorts_v2.json")

    # 1. Exact V04 arithmetic verification (A03_arith)
    v_good_a = np.array([0.99, 0.99, 0.20], dtype=np.float64)
    v_good_b = np.array([0.70, 0.70, 0.70], dtype=np.float64)
    v_bad_a = np.array([0.99, 0.20], dtype=np.float64)
    v_bad_b = np.array([0.70, 0.70], dtype=np.float64)
    sm_mat = soft_min_stable(np.stack([v_good_a, v_good_b], axis=0), tau=0.05)
    arith_chk = {
        "valid_3clause_A_099_099_020_mean": float(np.mean(v_good_a)),
        "valid_3clause_B_070_070_070_mean": float(np.mean(v_good_b)),
        "valid_3clause_mean_prefers_violator_A": bool(np.mean(v_good_a) > np.mean(v_good_b)),
        "valid_3clause_min_prefers_B": bool(np.min(v_good_b) > np.min(v_good_a)),
        "valid_3clause_softmin_prefers_B": bool(sm_mat[1] > sm_mat[0]),
        "invalid_2clause_A_099_020_mean": float(np.mean(v_bad_a)),
        "invalid_2clause_B_070_070_mean": float(np.mean(v_bad_b)),
        "invalid_2clause_mean_lt_070": bool(np.mean(v_bad_a) < np.mean(v_bad_b)),
    }
    assert arith_chk["valid_3clause_mean_prefers_violator_A"]
    assert arith_chk["valid_3clause_softmin_prefers_B"]
    assert arith_chk["invalid_2clause_mean_lt_070"]

    # E08/V04 from v2 JSONs + locked v3 banks (if present)
    e08_v2_summary: Dict[str, Any] = {"edir": {}, "fashioniq": {}}
    e08_locked_banks: Dict[str, Any] = {"edir": {}, "fashioniq": {}}
    for spec in MODEL_SPECS:
        pe = v2_root / "models/edir" / spec.key / "e08_v04_v2.json"
        if pe.is_file():
            d = read_json(pe)
            e08_v2_summary["edir"][spec.key] = {
                "label_source": "proxy_awaiting_human",
                "any_drop": d.get("any_drop"),
                "designated_target_ALL_drop": d.get("all_drop"),
                "v04_within_scene_R1": d.get("v04_within_scene_R1"),
                "v04_z_within_scene_R1": d.get("v04_z_within_scene_R1"),
                "v04_one_viol_den": d.get("v04_one_viol_den"),
                "f29_f04_overlap": d.get("f29_f04_overlap"),
            }
        pf = v2_root / "models/fashioniq" / spec.key / "e08_v04_v2.json"
        if pf.is_file():
            df = read_json(pf)
            e08_v2_summary["fashioniq"][spec.key] = {
                "label_source": "proxy_awaiting_human",
                "per_category_3ckpt": bool(df.get("per_category_3ckpt", False)),
                "summary": {k: v for k, v in df.items() if k != "records"},
            }
        b_ed = v3_root / f"locked_banks/edir/{spec.key}_e08_edir_scores.jsonl"
        if b_ed.is_file():
            e08_locked_banks["edir"][spec.key] = _score_locked_bank_v04(
                b_ed, target_idx_fn=lambda r: 0, use_split_field="split"
            )
        b_fq = v3_root / f"locked_banks/fashioniq/{spec.key}_e08_fiq_scores.jsonl"
        if b_fq.is_file():
            e08_locked_banks["fashioniq"][spec.key] = _score_locked_bank_v04(
                b_fq, target_idx_fn=lambda r: 3, use_split_field="stratified_split"
            )

    # 2. F26 PinPoint 88-episode audit + 36 V06 PinPoint runs
    pp_te = read_jsonl(REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/test.jsonl")
    pp_te_map = {str(r["query_id"]): r for r in pp_te}
    img_to_l1_or = coh["e13_pp_meta"]["img_to_l1_oracle"]
    f26_eps = coh["e09_f26_v2"]
    home_decor_rx = re.compile(r"\b(home\s+decor|home\s+accessory|pillow|cushion|light\s+fixture|lamp|sofa|couch|living\s+room|rug|make\s+a\s+light)\b", re.I)

    n_home_decor_conv = 0
    neg0_match_l1 = 0
    neg0_unlabeled = 0
    neg0_mismatch_l1 = 0
    n_expl_pres = 0
    for e in f26_eps:
        q_row = pp_te_map[str(e["query_id"])]
        q_l1 = q_row["metadata"].get("l1_interest")
        q_cat = str(q_row.get("category", ""))
        if home_decor_rx.search(e["text"]) or (q_cat == "Context Fit" and any(w in e["text"].lower() for w in ("pillow", "cushion", "light", "decor"))):
            n_home_decor_conv += 1
        c01 = str(e["states"]["01_cat_only_viol_edit"])
        c01_l1s = img_to_l1_or.get(c01, [])
        if not c01_l1s:
            neg0_unlabeled += 1
        elif q_l1 in c01_l1s:
            neg0_match_l1 += 1
        else:
            neg0_mismatch_l1 += 1
        if e.get("query_requested_preserve_status") != "unsupported_no_preserve_annotation":
            n_expl_pres += 1

    pp_v06_runs: Dict[str, Any] = {}
    v06_pp_dir = v2_root / "v06_training/pinpoint_e02"
    for mk in ("clip4cir", "conesep", "sprc"):
        arms_out: Dict[str, Any] = {}
        for arm in ("pp_baseline", "pp_explicit_neg", "pp_random_extra_neg", "pp_ref_negative"):
            seed_vals = []
            for sd in ("42", "43", "44"):
                p = v06_pp_dir / mk / f"seed{sd}_{arm}.json"
                if p.is_file():
                    d = read_json(p)
                    ef = d["eval_corpus_full"]
                    seed_vals.append({
                        "seed": sd,
                        "corpus_full_raw_mAP10": ef["raw_mAP@10"],
                        "corpus_full_noref_mAP10": ef["noref_mAP@10"],
                        "corpus_full_RefCopy1": ef["RefCopy@1"],
                        "f26_proxy_both_ok": ef["f26_preservation_audit"]["both_ok_rate"],
                        "f26_proxy_viol_cat": ef["f26_preservation_audit"]["edit_only_viol_cat_rate"],
                    })
            if seed_vals:
                arms_out[arm] = {
                    "by_seed": seed_vals,
                    "mean_corpus_full_noref_mAP10": float(np.mean([x["corpus_full_noref_mAP10"] for x in seed_vals])),
                    "mean_corpus_full_RefCopy1": float(np.mean([x["corpus_full_RefCopy1"] for x in seed_vals])),
                    "mean_f26_proxy_both_ok": float(np.mean([x["f26_proxy_both_ok"] for x in seed_vals])),
                    "mean_f26_proxy_viol_cat": float(np.mean([x["f26_proxy_viol_cat"] for x in seed_vals])),
                }
        ratio = None
        if "pp_baseline" in arms_out and "pp_ref_negative" in arms_out:
            b_vc = arms_out["pp_baseline"]["mean_f26_proxy_viol_cat"]
            r_vc = arms_out["pp_ref_negative"]["mean_f26_proxy_viol_cat"]
            ratio = (r_vc / b_vc) if b_vc > 0 else None
        pp_v06_runs[mk] = {
            "seed_pairing_scope": "paired_stochastic_repeats_from_shared_base_state",
            "arms": arms_out,
            "f26_proxy_viol_cat_ratio_refneg_over_baseline": ratio,
            "f26_2_to_3x_claim_status": "invalidated_proxy_overclaim",
        }

    # 3. E15 finite pools separation & GT audit
    pp_va = read_jsonl(REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/val.jsonl")
    pp_pos_all = {str(r["query_id"]): {str(p) for p in r["positive_ids"]} for r in pp_te + pp_va}
    e15_pp_te = coh["e15_finite"]["pinpoint_test"]
    e15_pp_dv = coh["e15_finite"]["pinpoint_dev"]
    n_abs_pos_leak_te = sum(1 for r in e15_pp_te if (set(r["pool_absent"]) & pp_pos_all.get(str(r["query_id"]), set())))
    n_abs_pos_leak_dv = sum(1 for r in e15_pp_dv if (set(r["pool_absent"]) & pp_pos_all.get(str(r["query_id"]), set())))
    assert n_abs_pos_leak_te == 0 and n_abs_pos_leak_dv == 0

    e15_models: Dict[str, Any] = {"pinpoint": {}, "edir": {}, "fashioniq": {}}
    for ds in ("pinpoint", "edir", "fashioniq"):
        for spec in MODEL_SPECS:
            p15 = v2_root / "models" / ds / spec.key / "e15_v2.json"
            if p15.is_file():
                d15 = read_json(p15)
                if "part_b_finite_fully_judged_absent" in d15:
                    pb = d15["part_b_finite_fully_judged_absent"]
                    e15_models[ds][spec.key] = {
                        "pool_size": pb.get("pool_size"),
                        "margin_detector_AUROC": pb.get("margin_detector", {}).get("test_AUROC"),
                        "margin_detector_FAR90": pb.get("margin_detector", {}).get("test_achieved_FAR_at_dev_thresh"),
                        "top1_detector_AUROC": pb.get("top1_score_detector", {}).get("test_AUROC"),
                        "top1_detector_FAR90": pb.get("top1_score_detector", {}).get("test_achieved_FAR_at_dev_thresh"),
                    }
    e15_summary_medians: Dict[str, Any] = {}
    for ds, md in e15_models.items():
        e15_summary_medians[ds] = {
            "n_models": len(md),
            **{
                k: float(np.median([float(v[k]) for v in md.values() if v.get(k) is not None]))
                for k in ("top1_detector_AUROC", "top1_detector_FAR90", "margin_detector_AUROC", "margin_detector_FAR90")
                if any(v.get(k) is not None for v in md.values())
            },
        }

    # 4. V05 reanalysis (4-combo LOO + ontology overlap & synonym leaks)
    from workbench.probes_v2.cohorts_v2 import _extract_fiq_attrs_v2

    fiq_val_caps: Dict[str, List[str]] = defaultdict(list)
    for cat in ("dress", "shirt", "toptee"):
        for r in read_json(REPO_ROOT / f"data/FashionIQ/captions/cap.{cat}.val.json"):
            fiq_val_caps[str(r["target"])].extend(r["captions"])
    for cat in ("dress", "shirt", "toptee"):
        for r in read_json(REPO_ROOT / f"data/FashionIQ/captions/cap.{cat}.train.json"):
            fiq_val_caps[str(r["target"])].extend(r["captions"])

    fa = _extract_fiq_attrs_v2()
    all_pos_attrs: Dict[str, Counter] = defaultdict(Counter)
    all_neg_attrs: Dict[str, Counter] = defaultdict(Counter)
    for sp in ("train", "val"):
        for iid, cnt in fa[f"{sp}_pos"].items():
            all_pos_attrs[iid].update(cnt)
        for iid, cnt in fa[f"{sp}_neg"].items():
            all_neg_attrs[iid].update(cnt)

    v5_style_keys = ("sleeve_long", "sleeve_none", "pat_print", "pat_solid", "pat_stripe", "sleeve_short")
    n_targets_with_any_v05_style = sum(
        1 for iid, cnt in all_pos_attrs.items()
        if any(cnt[sk] >= 1 and all_neg_attrs[iid][sk] == 0 for sk in v5_style_keys)
    )
    n_multi_style = sum(
        1 for iid, cnt in all_pos_attrs.items()
        if sum(1 for sk in v5_style_keys if cnt[sk] >= 1 and all_neg_attrs[iid][sk] == 0) >= 2
    )

    # Check train_single synonym leaks matching A04b
    v05_sp = coh["v05_split"]
    heldout_test_combos = {("black", "long_sleeve"), ("white", "sleeveless"), ("blue", "printed"), ("red", "solid")}
    syn_rules = {
        "long_sleeve": re.compile(r"\b(long(?:er)?\s*-?\s*sleeves?|full\s*-?\s*sleeves?)\b", re.I),
        "sleeveless": re.compile(r"\b(sleeveless|no\s+sleeves?|tank\s+top|spaghetti\s+straps?|speggati\s+strap|strapless|with\s+straps?)\b", re.I),
        "printed": re.compile(r"\b(print|printed|pattern(?:ed)?|graphic|logo|floral|design)\b", re.I),
        "solid": re.compile(r"\b(solid|plain|single\s+color)\b", re.I),
        "black": re.compile(r"\b(black|dark)\b", re.I),
        "white": re.compile(r"\b(white|cream|ivory)\b", re.I),
        "blue": re.compile(r"\b(blue|navy|denim|teal)\b", re.I),
        "red": re.compile(r"\b(red|burgundy|maroon|crimson)\b", re.I),
    }
    n_synonym_leak_slots = 0
    for ep in v05_sp.get("train_single", []):
        for field_id in ("ref_id", "pos_id", "neg_id"):
            iid = str(ep[field_id])
            joined = " ; ".join(fiq_val_caps.get(iid, []))
            if not joined:
                continue
            for c_val, s_val in heldout_test_combos:
                if syn_rules[c_val].search(joined) and syn_rules[s_val].search(joined):
                    n_synonym_leak_slots += 1
                    break

    v05_models_reanalysis: Dict[str, Any] = {}
    for mk in ("clip4cir", "conesep"):
        p5 = v2_root / f"v05_compositional/v05_{mk}.json"
        if not p5.is_file():
            continue
        d5 = read_json(p5)
        methods_out: Dict[str, Any] = {}
        seeds_sorted = sorted(d5["by_seed"].keys())
        mnames = sorted(d5["by_seed"][seeds_sorted[0]]["test_unseen"]["methods"].keys())
        for mn in mnames:
            per_seed_combo: List[Dict[str, float]] = []
            for sd in seeds_sorted:
                by_c = d5["by_seed"][sd]["test_unseen"]["methods"][mn]["by_combination_exact_11"]
                per_seed_combo.append({ck: float(val) for ck, val in by_c.items()})
            combo_keys = sorted(per_seed_combo[0].keys())
            combo_means = {
                ck: float(np.mean([sc[ck] for sc in per_seed_combo]))
                for ck in combo_keys
            }
            macro_4 = float(np.mean(list(combo_means.values())))
            loo_means = {
                f"drop_{ck}": float(np.mean([v for k2, v in combo_means.items() if k2 != ck]))
                for ck in combo_keys
            }
            methods_out[mn] = {
                "n_combinations": len(combo_keys),
                "by_combination_3seed_mean": combo_means,
                "macro_combination_mean": macro_4,
                "leave_one_combination_out": loo_means,
                "loo_min": float(min(loo_means.values())),
                "loo_max": float(max(loo_means.values())),
            }
        v05_models_reanalysis[mk] = {
            "status": "proxy_caption_regex_invalidated_for_official_unseen",
            "official_unseen_retrain_status": "awaiting_human",
            "effective_independent_units": 4,
            "methods": methods_out,
        }

    payload = {
        "suite": "E08_V04_F26_E15_V05_reanalysis_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "evidence_tier": "reanalysis_of_seen_test",
        "e08_v04": {
            "label_source": "proxy_awaiting_human",
            "v04_arithmetic_check": arith_chk,
            "v2_summary": e08_v2_summary,
            "locked_banks_reaggregation": e08_locked_banks,
        },
        "f26_pinpoint_audit": {
            "n_episodes": len(f26_eps),
            "n_unique_refs": len({e["ref_id"] for e in f26_eps}),
            "n_context_fit_home_decor_conversions": n_home_decor_conv,
            "n_explicit_text_preserve_clause": n_expl_pres,
            "n_unsupported_no_preserve_annotation": len(f26_eps) - n_expl_pres,
            "neg0_l1_interest_audit": {
                "matches_query_l1": neg0_match_l1,
                "unlabeled_l1": neg0_unlabeled,
                "mismatched_l1": neg0_mismatch_l1,
                "missing_or_mismatched_total": neg0_unlabeled + neg0_mismatch_l1,
            },
            "v06_pinpoint_36_runs": pp_v06_runs,
        },
        "e15_audit": {
            "pinpoint_gt_provenance": {
                "pool_size": 16,
                "judgement_scope": "100pct_official_explicit_qrels",
                "n_absent_pos_leaks_dev": n_abs_pos_leak_dv,
                "n_absent_pos_leaks_test": n_abs_pos_leak_te,
            },
            "edir_provenance": {"pool_size": 6, "judgement_scope": "unverified_clip_hard_other_proxy"},
            "fashioniq_provenance": {"pool_size": 12, "judgement_scope": "caption_regex_contradiction_proxy"},
            "summary_medians_by_dataset": e15_summary_medians,
            "models_by_dataset": e15_models,
        },
        "v05_reanalysis": {
            "status": "proxy_caption_regex_invalidated_for_official_unseen",
            "official_unseen_retrain_status": "awaiting_human",
            "fiq_targets_with_captions_scanned": len(fiq_val_caps),
            "n_targets_with_any_v05_style": n_targets_with_any_v05_style,
            "n_targets_entangled_ge2_v05_styles": n_multi_style,
            "entangled_style_rate_among_styled": n_multi_style / max(n_targets_with_any_v05_style, 1),
            "entangled_style_rate_among_all": n_multi_style / max(len(fiq_val_caps), 1),
            "n_train_single_synonym_leak_slots": n_synonym_leak_slots,
            "models": v05_models_reanalysis,
        },
    }
    if out_dir is not None:
        write_json_atomic(out_dir / "e08_v04_f26_e15_v05_reanalysis.json", payload)
    return payload


def run_recompute_core_v3(
    v2_root: Path = V2_ARTIFACT_ROOT,
    v3_root: Path = V3_ARTIFACT_ROOT,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute all 5 CPU Job 5 modules cleanly under `output_dir` (default `20261201_repair_v3/recompute/`)."""
    t0 = time.time()
    out_d = Path(output_dir) if output_dir is not None else (v3_root / "recompute")
    out_d.mkdir(parents=True, exist_ok=True)

    r_e05 = recompute_e05_independent(v2_root=v2_root, v3_root=v3_root, out_dir=out_d)
    r_e13 = recompute_e13_reanalysis(v2_root=v2_root, v3_root=v3_root, out_dir=out_d)
    r_e16 = audit_e16_readonly(v2_root=v2_root, out_dir=out_d)
    r_v06 = recompute_v06_e17(v2_root=v2_root, out_dir=out_d)
    r_e08 = recompute_e08_v04_f26_e15_v05(v2_root=v2_root, v3_root=v3_root, out_dir=out_d)

    out_files = [
        out_d / "e05_independent_recompute.json",
        out_d / "e13_reanalysis.json",
        out_d / "e16_readonly_audit.json",
        out_d / "v06_e17_reanalysis.json",
        out_d / "e08_v04_f26_e15_v05_reanalysis.json",
    ]
    summary = {
        "suite": "Recompute_Core_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "code_version": V3_CODE_VERSION,
        "elapsed_sec": round(time.time() - t0, 2),
        "highlights": {
            "e05_max_abs_diff_vs_v2": r_e05["max_abs_diff_vs_v2"],
            "e13_monotone_cells": f"{r_e13['n_monotone_oracle_ge_full']}/{r_e13['n_cells_checked']}",
            "e13_clip_pos_retained": r_e13["clip_top1_routing_retention_audit"]["n_queries_any_pos_retained"],
            "e16_execution_status": r_e16["execution_status"],
            "v06_caliper06_all_sib": r_v06["caliper_all_sibling_support"]["caliper_sweep"]["0.06"]["all_sibling_in_box"],
            "f14_conesep_meets_2pp": r_v06["f14_practical_threshold_check"]["conesep"]["meets_practical_effect_2pp"],
            "v05_entangled_styles": r_e08["v05_reanalysis"]["n_targets_entangled_ge2_v05_styles"],
            "v05_synonym_leak_slots": r_e08["v05_reanalysis"]["n_train_single_synonym_leak_slots"],
        },
        "file_digests": {p.name: record_file_digest(p) for p in out_files if p.is_file()},
    }
    write_json_atomic(out_d / "recompute_core_v3_summary.json", summary)
    print(f"[RECOMPUTE-V3 DONE] {len(out_files)} outputs written to {out_d} in {summary['elapsed_sec']}s", flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-CPU E04 FDR & Core Recompute Engine (v3).")
    parser.add_argument(
        "--stage",
        type=str,
        default="recompute_core_v3",
        choices=["e04_fdr_recompute", "recompute_core_v3", "all"],
    )
    parser.add_argument("--v2-root", "--v2-dir", dest="v2_root", type=Path, default=V2_ARTIFACT_ROOT)
    parser.add_argument("--v3-root", type=Path, default=V3_ARTIFACT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None, help="Explicit output directory for stage.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Run root directory (writes e04_fdr/ and recompute/ subdirs).")
    parser.add_argument("--datasets", type=str, default="edir,fashioniq,pinpoint")
    parser.add_argument("--arm", type=str, default="all")
    parser.add_argument("--seed", type=str, default="42")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--b-fixed", type=int, default=999)
    parser.add_argument("--b-refit", type=int, default=99)
    parser.add_argument("--refit-models", type=str, default=",".join(DEFAULT_REFIT_MODELS))
    parser.add_argument("--models", type=str, default=None, help="Optional comma-separated subset of models (or 'all').")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    refit_list = [x.strip().lower() for x in args.refit_models.split(",") if x.strip()]
    run_models = [x.strip().lower() for x in args.models.split(",") if x.strip()] if args.models else None
    v3_base = args.out_dir if args.out_dir is not None else args.v3_root

    if args.stage in ("e04_fdr_recompute", "all"):
        if args.output_dir is not None and args.stage == "e04_fdr_recompute":
            out_e04 = args.output_dir
            mirror_root = args.out_dir if args.out_dir is not None else (out_e04.parent if out_e04.name == "e04_fdr" else out_e04)
        else:
            out_e04 = v3_base / "e04_fdr"
            mirror_root = v3_base
        run_e04_fdr_recompute(
            v2_root=args.v2_root,
            output_dir=out_e04,
            workers=max(1, min(MAX_WORKERS, args.workers)),
            b_fixed=args.b_fixed,
            b_refit=args.b_refit,
            refit_models=refit_list,
            run_models=run_models,
            root_mirror_dir=mirror_root,
        )
    if args.stage in ("recompute_core_v3", "all"):
        out_rec = args.output_dir if (args.output_dir is not None and args.stage == "recompute_core_v3") else (v3_base / "recompute")
        run_recompute_core_v3(
            v2_root=args.v2_root,
            v3_root=v3_base,
            output_dir=out_rec,
        )


if __name__ == "__main__":
    main()
