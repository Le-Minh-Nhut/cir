"""J07: Pre/post-fusion representation capture & scene-grouped linear probes with lexical & shuffled controls."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_SEED,
    EDIR_DIR,
    PROTOCOL_VERSION,
    RUN_ROOT,
    atomic_write_json,
    bh_fdr,
    read_json,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_edir_bundle  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-NumPy Binary L2-Regularized Logistic Regression & Balanced Metrics
# ---------------------------------------------------------------------------

def _balanced_acc(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> float:
    yp = (y_prob >= thr).astype(np.int32)
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(yp[pos] == 1)) if np.any(pos) else 0.0
    tnr = float(np.mean(yp[neg] == 0)) if np.any(neg) else 0.0
    return 0.5 * (tpr + tnr)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    n = len(s_sorted)
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * ((i + 1) + j)
        i = j
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    sum_pos_r = float(np.sum(ranks[y_true == 1]))
    return float((sum_pos_r - pos * (pos + 1) / 2.0) / (pos * neg))


def _fit_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, C: float = 1.0, max_iter: int = 80) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit balanced L2-regularized logistic regression via L-BFGS-B in SciPy."""
    from scipy.optimize import minimize

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xs = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float64)
    n, d = Xs.shape
    lam = 1.0 / max(float(C) * n, 1e-6)

    # Inverse-frequency class balance weights (mean 1.0)
    n_pos = max(float(np.sum(y_tr == 1)), 1.0)
    n_neg = max(float(np.sum(y_tr == 0)), 1.0)
    sample_w = np.where(y_tr == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    y_f = y_tr.astype(np.float64)

    def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        z = Xs @ w + b
        loss = float(np.mean(sample_w * (np.logaddexp(0.0, z) - y_f * z)) + 0.5 * lam * np.dot(w, w))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
        diff = sample_w * (p - y_f)
        grad_w = (Xs.T @ diff) / n + lam * w
        grad_b = float(np.mean(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    theta0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_obj, theta0, method="L-BFGS-B", jac=True, options={"maxiter": max(int(max_iter), 200)})
    w = res.x[:d].copy()
    b = float(res.x[d])
    return w, b, mu.squeeze(0), sd.squeeze(0)


def _predict_l2_logreg(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = np.clip((X - mu[None, :]) / sd[None, :], -10.0, 10.0).astype(np.float64)
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_dev_selected(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> Dict[str, Any]:
    best_c = 1.0
    best_val_ba = -1.0
    best_model = None
    for C in (0.01, 0.1, 1.0, 10.0):
        params = _fit_l2_logreg(X_tr, y_tr, C=C)
        p_val = _predict_l2_logreg(X_val, *params)
        ba = _balanced_acc(y_val, p_val)
        if ba > best_val_ba:
            best_val_ba = ba
            best_c = C
            best_model = params
    assert best_model is not None
    p_te = _predict_l2_logreg(X_te, *best_model)
    return {
        "best_C": best_c,
        "val_bal_acc": float(best_val_ba),
        "test_bal_acc": _balanced_acc(y_te, p_te),
        "test_auroc": _auroc(y_te, p_te),
        "test_probs": p_te,
    }


LAYER_METADATA: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("clip4cir", "pre_vis_rn50x4"): {"pooling": "clip_rn50x4_attention_pool_640d", "architecture_stage": "pre_vision", "raw_dim": 640},
    ("clip4cir", "pre_txt_rn50x4"): {"pooling": "clip_eos_token_640d", "architecture_stage": "pre_text", "raw_dim": 640},
    ("clip4cir", "post_fusion_comb"): {"pooling": "combiner_output_640d", "architecture_stage": "post_fusion_projected", "raw_dim": 640},
    ("conesep", "pre_vis_vit_mean"): {"pooling": "vit_patch_mean_1408d", "architecture_stage": "pre_vision", "raw_dim": 1408},
    ("conesep", "post_fusion_out"): {"pooling": "vision_proj_cls_token_256d", "architecture_stage": "post_fusion_projected", "raw_dim": 256},
    ("sprc", "pre_vis_vit_mean"): {"pooling": "vit_patch_mean_1408d", "architecture_stage": "pre_vision", "raw_dim": 1408},
    ("sprc", "post_fusion_out"): {"pooling": "pass2_text_proj_cls32_256d", "architecture_stage": "post_fusion_projected", "raw_dim": 256},
}
for _mk_l in ("conesep", "sprc"):
    for _li_l in (0, 3, 5, 8, 11):
        _p_note = "pass1_" if _mk_l == "sprc" else ""
        LAYER_METADATA[(_mk_l, f"qformer_l{_li_l}")] = {
            "pooling": f"{_p_note}mean_32_query_tokens_768d_excludes_cls32",
            "architecture_stage": "qformer_intermediate",
            "raw_dim": 768,
        }


def _permute_by_stem_size_buckets(y_tr: np.ndarray, tr_stems: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """Permute binary label blocks across stem_base clusters of identical size so class counts & stem correlations are exact."""
    stem_to_idxs: Dict[str, List[int]] = defaultdict(list)
    for idx_i, st in enumerate(tr_stems):
        stem_to_idxs[st].append(idx_i)
    by_size: Dict[int, List[str]] = defaultdict(list)
    for st, idxs in stem_to_idxs.items():
        by_size[len(idxs)].append(st)
    y_shuf = np.empty_like(y_tr)
    for _sz, sts in by_size.items():
        perm = list(sts)
        if len(perm) > 1:
            rng.shuffle(perm)
        for orig_st, src_st in zip(sts, perm):
            y_shuf[stem_to_idxs[orig_st]] = y_tr[stem_to_idxs[src_st]]
    return y_shuf


def _ba_and_auroc_cluster_ci(
    y_true: np.ndarray,
    p_te: np.ndarray,
    te_stems: Sequence[str],
    n_boot_ba: int = 2000,
    n_boot_auc: int = 500,
    seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Compute scene-grouped cluster-bootstrap 95% CIs for test balanced accuracy and AUROC."""
    by_g: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(te_stems):
        by_g[g].append(i)
    gkeys = sorted(by_g.keys())
    ng = len(gkeys)
    yp = (p_te >= 0.5).astype(np.int32)
    c_stats = np.zeros((ng, 4), dtype=np.float64)
    g_slices: List[np.ndarray] = []
    for gi, gk in enumerate(gkeys):
        idxs = np.asarray(by_g[gk], dtype=np.int64)
        g_slices.append(idxs)
        yt_g = y_true[idxs]
        yp_g = yp[idxs]
        pos_g = yt_g == 1
        neg_g = yt_g == 0
        c_stats[gi, 0] = float(np.sum(pos_g & (yp_g == 1)))
        c_stats[gi, 1] = float(np.sum(pos_g))
        c_stats[gi, 2] = float(np.sum(neg_g & (yp_g == 0)))
        c_stats[gi, 3] = float(np.sum(neg_g))

    rng = np.random.default_rng(int(seed))
    picks_ba = rng.integers(0, ng, size=(int(n_boot_ba), ng))
    sums = c_stats[picks_ba].sum(axis=1)
    tp, pos, tn, neg = sums[:, 0], sums[:, 1], sums[:, 2], sums[:, 3]
    tpr = np.where(pos > 0, tp / np.maximum(pos, 1.0), 0.0)
    tnr = np.where(neg > 0, tn / np.maximum(neg, 1.0), 0.0)
    ba_boots = 0.5 * (tpr + tnr)

    auc_boots: List[float] = []
    rng_auc = np.random.default_rng(int(seed) + 99)
    for _ in range(int(n_boot_auc)):
        gp = rng_auc.integers(0, ng, size=ng)
        sel = np.concatenate([g_slices[gi] for gi in gp])
        av = _auroc(y_true[sel], p_te[sel])
        if math.isfinite(av):
            auc_boots.append(float(av))

    return {
        "n_groups": ng,
        "bal_acc_ci_low": float(np.quantile(ba_boots, 0.025)),
        "bal_acc_ci_high": float(np.quantile(ba_boots, 0.975)),
        "bal_acc_se": float(np.std(ba_boots, ddof=1)),
        "auroc_ci_low": float(np.quantile(auc_boots, 0.025)) if auc_boots else float("nan"),
        "auroc_ci_high": float(np.quantile(auc_boots, 0.975)) if auc_boots else float("nan"),
    }


def _paired_ba_cluster_contrast(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    te_stems: Sequence[str],
    n_boot: int = 2000,
    n_perm: int = 9999,
    seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Paired scene-cluster bootstrap CI + two-sided cluster sign-flip p-value for bal_acc(A) - bal_acc(B)."""
    ba_a = _balanced_acc(y_true, p_a)
    ba_b = _balanced_acc(y_true, p_b)
    delta = float(ba_a - ba_b)

    by_g: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(te_stems):
        by_g[g].append(i)
    gkeys = sorted(by_g.keys())
    ng = len(gkeys)

    n_pos_tot = max(float(np.sum(y_true == 1)), 1.0)
    n_neg_tot = max(float(np.sum(y_true == 0)), 1.0)
    yp_a = (p_a >= 0.5).astype(np.int32)
    yp_b = (p_b >= 0.5).astype(np.int32)

    # Exact linear cluster delta contributions summing to ba_a - ba_b
    g_delta_contrib = np.zeros(ng, dtype=np.float64)
    g_ab_stats = np.zeros((ng, 6), dtype=np.float64)  # tp_a, pos, tn_a, neg, tp_b, tn_b
    for gi, gk in enumerate(gkeys):
        idxs = np.asarray(by_g[gk], dtype=np.int64)
        yt_g = y_true[idxs]
        pos_g = yt_g == 1
        neg_g = yt_g == 0
        tp_ag = float(np.sum(pos_g & (yp_a[idxs] == 1)))
        tn_ag = float(np.sum(neg_g & (yp_a[idxs] == 0)))
        tp_bg = float(np.sum(pos_g & (yp_b[idxs] == 1)))
        tn_bg = float(np.sum(neg_g & (yp_b[idxs] == 0)))
        g_ab_stats[gi] = [tp_ag, float(np.sum(pos_g)), tn_ag, float(np.sum(neg_g)), tp_bg, tn_bg]
        g_delta_contrib[gi] = (tp_ag - tp_bg) / (2.0 * n_pos_tot) + (tn_ag - tn_bg) / (2.0 * n_neg_tot)

    rng = np.random.default_rng(int(seed))
    picks = rng.integers(0, ng, size=(int(n_boot), ng))
    sums = g_ab_stats[picks].sum(axis=1)
    ba_a_b = 0.5 * (np.where(sums[:, 1] > 0, sums[:, 0] / np.maximum(sums[:, 1], 1.0), 0.0) + np.where(sums[:, 3] > 0, sums[:, 2] / np.maximum(sums[:, 3], 1.0), 0.0))
    ba_b_b = 0.5 * (np.where(sums[:, 1] > 0, sums[:, 4] / np.maximum(sums[:, 1], 1.0), 0.0) + np.where(sums[:, 3] > 0, sums[:, 5] / np.maximum(sums[:, 3], 1.0), 0.0))
    diff_boots = ba_a_b - ba_b_b

    rng_p = np.random.default_rng(int(seed) + 17)
    signs = rng_p.choice(np.asarray([-1.0, 1.0]), size=(int(n_perm), ng))
    perm_abs = np.abs(signs @ g_delta_contrib)
    exceed = int(np.sum(perm_abs >= abs(delta) - 1e-12))

    return {
        "ba_a": float(ba_a),
        "ba_b": float(ba_b),
        "delta": delta,
        "ci_low": float(np.quantile(diff_boots, 0.025)),
        "ci_high": float(np.quantile(diff_boots, 0.975)),
        "se_cluster": float(np.std(diff_boots, ddof=1)),
        "p_value_two_sided": float((exceed + 1) / (int(n_perm) + 1)),
        "n_groups": ng,
    }


def _build_tfidf_features(tr_texts: Sequence[str], val_texts: Sequence[str], te_texts: Sequence[str], max_vocab: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _toks(s: str) -> List[str]:
        ws = re.findall(r"[a-z0-9]+", str(s).lower())
        bigrams = [f"{ws[i]}_{ws[i+1]}" for i in range(max(0, len(ws) - 1))]
        return ws + bigrams

    df: Counter = Counter()
    tr_tk = [_toks(t) for t in tr_texts]
    for tk in tr_tk:
        for w in set(tk):
            df[w] += 1
    vocab = [w for w, _ in df.most_common(max_vocab)]
    v2i = {w: i for i, w in enumerate(vocab)}
    n_tr = max(len(tr_texts), 1)
    idf = np.asarray([math.log((1.0 + n_tr) / (1.0 + df[w])) + 1.0 for w in vocab], dtype=np.float64)

    def _mat(texts: Sequence[str]) -> np.ndarray:
        M = np.zeros((len(texts), len(vocab)), dtype=np.float64)
        for ri, t in enumerate(texts):
            cnt = Counter(_toks(t))
            for w, c in cnt.items():
                if w in v2i:
                    M[ri, v2i[w]] = c * idf[v2i[w]]
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(nrm, 1e-8)

    return _mat(tr_texts), _mat(val_texts), _mat(te_texts)


# ---------------------------------------------------------------------------
# Single-Pass Feature Capture (Worker inside Model Env)
# ---------------------------------------------------------------------------

def run_capture(model_key: str, run_root: Path, batch_size: int, hb_path: Optional[str]) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from workbench.probes.cohort import MODEL_BY_KEY

    for p in MODEL_BY_KEY[model_key].pythonpath.split(os.pathsep):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    from workbench.probes.model_adapter import ModelHandle, _PairListDataset

    out_dir = run_root / "j07_probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    edir = load_edir_bundle()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mh = ModelHandle(model_key, "edir", dev)
    mh.model.eval()
    if model_key == "clip4cir":
        mh.extra["combiner"].eval()

    splits = [("train", edir["train"]), ("val", edir["val"]), ("test", edir["test"])]
    npz_paths: Dict[str, str] = {}
    layer_names: List[str] = []

    for si, (sname, rows) in enumerate(splits):
        write_heartbeat(hb_path, f"j07_capture_{model_key}", f"split_{sname}", si, len(splits))
        q_imgs = [str(EDIR_DIR / r["ref_image_rel"]) for r in rows]
        q_txts = [str(r["text"]) for r in rows]
        ds_p = _PairListDataset(q_imgs, q_txts, mh.preprocess)
        dl = DataLoader(ds_p, batch_size=batch_size, shuffle=False, num_workers=2)

        buckets: Dict[str, List[np.ndarray]] = defaultdict(list)
        if model_key == "clip4cir":
            comb = mh.extra["combiner"]
            for imgs, txts in dl:
                imgs = imgs.to(dev)
                toks = mh.extra["clip_mod"].tokenize(list(txts), context_length=77, truncate=True).to(dev)
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=dev.type == "cuda"):
                    iv = mh.model.encode_image(imgs).float()
                    tv = mh.model.encode_text(toks).float()
                    fv = F.normalize(comb.combine_features(iv, tv).float(), dim=-1)
                buckets["pre_vis_rn50x4"].append(iv.cpu().numpy().astype(np.float16))
                buckets["pre_txt_rn50x4"].append(tv.cpu().numpy().astype(np.float16))
                buckets["post_fusion_comb"].append(fv.cpu().numpy().astype(np.float16))
        else:
            m = mh.model
            q_len = int(m.query_tokens.shape[1]) if hasattr(m, "query_tokens") else 32
            cap_layers = (0, 3, 5, 8, 11)
            for imgs, txts in dl:
                imgs = imgs.to(dev)
                caps = [mh.txt_proc(c) for c in txts]
                captured: Dict[int, torch.Tensor] = {}
                handles = []
                for li in cap_layers:
                    if li < len(m.Qformer.bert.encoder.layer):
                        def _mk(idx: int):
                            def _hk(_mod: Any, args: Tuple[Any, ...], output: Any) -> None:
                                enc_h = args[3] if len(args) >= 4 else None
                                h = output[0] if isinstance(output, (tuple, list)) else output
                                if enc_h is not None and h.dim() == 3 and h.shape[1] > q_len:
                                    captured[idx] = h[:, :q_len, :].mean(dim=1).detach().cpu()
                            return _hk
                        handles.append(m.Qformer.bert.encoder.layer[li].register_forward_hook(_mk(li)))
                try:
                    with torch.no_grad():
                        with m.maybe_autocast():
                            ve = m.ln_vision(m.visual_encoder(imgs))
                        ve_f = ve.float()
                        buckets["pre_vis_vit_mean"].append(ve_f[:, 1:, :].mean(dim=1).cpu().numpy().astype(np.float16))
                        if model_key == "conesep":
                            out_f = m.extract_retrieval_compose(imgs, caps).reshape(imgs.size(0), -1).float()
                        else:
                            ia = torch.ones(ve_f.size()[:-1], dtype=torch.long, device=dev)
                            qt = m.query_tokens.expand(ve_f.shape[0], -1, -1)
                            qa = torch.ones(qt.size()[:-1], dtype=torch.long, device=dev)
                            tt = m.tokenizer(caps, padding="max_length", truncation=True, max_length=m.max_txt_len, return_tensors="pt").to(dev)
                            am = torch.cat([qa, tt.attention_mask], dim=1)
                            fo = m.Qformer.bert(tt.input_ids, query_embeds=qt, attention_mask=am, encoder_hidden_states=ve_f, encoder_attention_mask=ia, return_dict=True)
                            to = m.Qformer.bert(tt.input_ids, query_embeds=fo.last_hidden_state[:, :q_len, :], attention_mask=am, return_dict=True)
                            out_f = F.normalize(m.text_proj(to.last_hidden_state[:, q_len, :]), dim=-1).float()
                        buckets["post_fusion_out"].append(out_f.cpu().numpy().astype(np.float16))
                        for li, ten in sorted(captured.items()):
                            buckets[f"qformer_l{li}"].append(ten.numpy().astype(np.float16))
                finally:
                    for h in handles:
                        h.remove()

        arrays = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
        layer_names = sorted(arrays.keys())
        npz_p = out_dir / f"{model_key}_edir_{sname}.npz"
        np.savez(npz_p, **arrays)
        npz_paths[sname] = str(npz_p)

    atomic_write_json(out_dir / f"{model_key}_reps_manifest.json", {
        "model": model_key,
        "layers": layer_names,
        "npz_paths": npz_paths,
        "n_train": len(edir["train"]),
        "n_val": len(edir["val"]),
        "n_test": len(edir["test"]),
    })
    print(f"[J07-CAP-{model_key}] Captured {len(layer_names)} layers across train/val/test.", flush=True)


# ---------------------------------------------------------------------------
# Fit Scene-Grouped Probes & Controls (CPU in ctl312h)
# ---------------------------------------------------------------------------

def run_fit(run_root: Path) -> None:
    out_dir = run_root / "j07_probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    edir = load_edir_bundle()

    tr_txts = [str(r["text"]) for r in edir["train"]]
    va_txts = [str(r["text"]) for r in edir["val"]]
    te_txts = [str(r["text"]) for r in edir["test"]]

    # Tasks explicitly labeled as dataset_edit_category_tag (NOT direct visual truth!)
    cat_tasks = ["color", "spatial", "cardinality", "action", "material"]
    neg_rx = re.compile(r"\b(no|not|without|remove|never)\b", re.I)

    def _labels(rows: Sequence[Dict[str, Any]], tname: str) -> np.ndarray:
        if tname == "edit_tag_negation":
            return np.asarray([1 if (r.get("category") == "remove" or neg_rx.search(str(r["text"]))) else 0 for r in rows], dtype=np.int32)
        c = tname.replace("edit_tag_", "")
        return np.asarray([1 if str(r.get("category")) == c else 0 for r in rows], dtype=np.int32)

    task_names = ["edit_tag_negation"] + [f"edit_tag_{c}" for c in cat_tasks]

    X_lex_tr, X_lex_va, X_lex_te = _build_tfidf_features(tr_txts, va_txts, te_txts)
    lex_by_task: Dict[str, Dict[str, Any]] = {}
    for tn in task_names:
        y_tr = _labels(edir["train"], tn)
        y_va = _labels(edir["val"], tn)
        y_te = _labels(edir["test"], tn)
        lex_by_task[tn] = _fit_dev_selected(X_lex_tr, y_tr, X_lex_va, y_va, X_lex_te, y_te)

    # Group-level train label permutation preserving stem_base groups & exact class balance
    tr_stems = [str(r["metadata"]["stem_base"]) for r in edir["train"]]
    te_stems = [str(r["metadata"]["stem_base"]) for r in edir["test"]]
    rng = np.random.default_rng(DEFAULT_BOOT_SEED)
    n_shuf_draws = 20

    table_rows: List[Dict[str, Any]] = []
    probes_out: Dict[str, Any] = {}
    layer_test_probs: Dict[Tuple[str, str, str], np.ndarray] = {}

    for mk in ("clip4cir", "conesep", "sprc"):
        man_p = out_dir / f"{mk}_reps_manifest.json"
        if not man_p.is_file():
            continue
        man = read_json(man_p)
        z_tr = np.load(man["npz_paths"]["train"])
        z_va = np.load(man["npz_paths"]["val"])
        z_te = np.load(man["npz_paths"]["test"])
        probes_out[mk] = {}

        for li, lname in enumerate(man["layers"]):
            write_heartbeat(hb, "j07_probes_fit", f"{mk}:{lname}", li, len(man["layers"]))
            X_tr = z_tr[lname].astype(np.float64)
            X_va = z_va[lname].astype(np.float64)
            X_te = z_te[lname].astype(np.float64)
            raw_dim = int(X_tr.shape[1])
            pca_to: Optional[int] = None
            # PCA compression if dim > 512 using train SVD only for speed & matched capacity
            if raw_dim > 512:
                mu_p = X_tr.mean(axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(X_tr - mu_p, full_matrices=False)
                proj = vt[:256].T
                X_tr = (X_tr - mu_p) @ proj
                X_va = (X_va - mu_p) @ proj
                X_te = (X_te - mu_p) @ proj
                pca_to = 256
            lmeta = LAYER_METADATA.get((mk, lname), {"pooling": "unknown", "architecture_stage": "unknown", "raw_dim": raw_dim})

            probes_out[mk][lname] = {}
            for tn in task_names:
                y_tr = _labels(edir["train"], tn)
                y_va = _labels(edir["val"], tn)
                y_te = _labels(edir["test"], tn)
                real_res = _fit_dev_selected(X_tr, y_tr, X_va, y_va, X_te, y_te)
                p_te = real_res["test_probs"]
                layer_test_probs[(mk, lname, tn)] = p_te
                ci_stat = _ba_and_auroc_cluster_ci(y_te, p_te, te_stems, n_boot_ba=2000, n_boot_auc=500, seed=DEFAULT_BOOT_SEED)

                # Exact class-balance-preserving stem-size-bucket cluster permutation (20 draws)
                shuf_scores: List[float] = []
                for _pdraw in range(n_shuf_draws):
                    y_shuf = _permute_by_stem_size_buckets(y_tr, tr_stems, rng)
                    if len(set(y_shuf.tolist())) < 2:
                        shuf_scores.append(0.5)
                    else:
                        s_res = _fit_dev_selected(X_tr, y_shuf, X_va, y_va, X_te, y_te)
                        shuf_scores.append(float(s_res["test_bal_acc"]))
                shuf_mean = float(np.mean(shuf_scores))
                shuf_sd = float(np.std(shuf_scores, ddof=1)) if len(shuf_scores) > 1 else 0.0
                exceed_shuf = sum(1 for sc in shuf_scores if sc >= float(real_res["test_bal_acc"]) - 1e-12)
                shuf_perm_p = float((exceed_shuf + 1) / (len(shuf_scores) + 1))

                lex_res = lex_by_task[tn]
                lex_ba = float(lex_res["test_bal_acc"])
                lex_contrast = _paired_ba_cluster_contrast(y_te, p_te, lex_res["test_probs"], te_stems, n_boot=2000, n_perm=9999, seed=DEFAULT_BOOT_SEED)
                sel_delta = float(real_res["test_bal_acc"] - shuf_mean)

                probes_out[mk][lname][tn] = {
                    "label_nature": "dataset_edit_category_tag",
                    "pooling": lmeta["pooling"],
                    "architecture_stage": lmeta["architecture_stage"],
                    "raw_dim": raw_dim,
                    "probe_dim": int(X_tr.shape[1]),
                    "pca_compressed_to": pca_to,
                    "best_C": real_res["best_C"],
                    "test_bal_acc": real_res["test_bal_acc"],
                    "bal_acc_ci_low": ci_stat["bal_acc_ci_low"],
                    "bal_acc_ci_high": ci_stat["bal_acc_ci_high"],
                    "bal_acc_se_cluster": ci_stat["bal_acc_se"],
                    "test_auroc": (None if not math.isfinite(real_res["test_auroc"]) else float(real_res["test_auroc"])),
                    "auroc_ci_low": (None if not math.isfinite(ci_stat["auroc_ci_low"]) else ci_stat["auroc_ci_low"]),
                    "auroc_ci_high": (None if not math.isfinite(ci_stat["auroc_ci_high"]) else ci_stat["auroc_ci_high"]),
                    "n_test_groups": ci_stat["n_groups"],
                    "shuffled_ctrl_bal_acc": shuf_mean,
                    "shuffled_ctrl_sd": shuf_sd,
                    "shuffled_ctrl_n_draws": n_shuf_draws,
                    "shuffled_perm_p_min1_over_21": shuf_perm_p,
                    "lexical_ctrl_bal_acc": lex_ba,
                    "selectivity_minus_shuf": sel_delta,
                    "model_minus_lexical": float(real_res["test_bal_acc"] - lex_ba),
                    "model_minus_lexical_ci": lex_contrast,
                }
                table_rows.append({
                    "model": mk,
                    "layer": lname,
                    "task": tn,
                    "label_nature": "dataset_edit_category_tag",
                    "test_score": round(real_res["test_bal_acc"], 6),
                    "shuffled_ctrl": round(shuf_mean, 6),
                    "lexical_ctrl": round(lex_ba, 6),
                    "test_auroc": round(real_res["test_auroc"], 6) if math.isfinite(real_res["test_auroc"]) else "nan",
                    "bal_acc_ci_low": round(ci_stat["bal_acc_ci_low"], 6),
                    "bal_acc_ci_high": round(ci_stat["bal_acc_ci_high"], 6),
                    "auroc_ci_low": round(ci_stat["auroc_ci_low"], 6) if math.isfinite(ci_stat["auroc_ci_low"]) else "nan",
                    "auroc_ci_high": round(ci_stat["auroc_ci_high"], 6) if math.isfinite(ci_stat["auroc_ci_high"]) else "nan",
                    "shuf_sd": round(shuf_sd, 6),
                    "raw_dim": raw_dim,
                    "probe_dim": int(X_tr.shape[1]),
                    "pooling": lmeta["pooling"],
                })

    # Compute formal paired layer contrast families + BH-FDR q-values
    def _build_contrast_family(pairs: Sequence[Tuple[str, str, str, str]], confound_flag: bool, confound_note: str) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        pvals: List[float] = []
        for mk, l_a, l_b, tn in pairs:
            if (mk, l_a, tn) not in layer_test_probs or (mk, l_b, tn) not in layer_test_probs:
                continue
            y_te = _labels(edir["test"], tn)
            c_res = _paired_ba_cluster_contrast(
                y_te,
                layer_test_probs[(mk, l_a, tn)],
                layer_test_probs[(mk, l_b, tn)],
                te_stems,
                n_boot=2000,
                n_perm=9999,
                seed=DEFAULT_BOOT_SEED,
            )
            items.append({
                "model": mk,
                "layer_a": l_a,
                "layer_b": l_b,
                "task": tn,
                "pooling_a": LAYER_METADATA.get((mk, l_a), {}).get("pooling"),
                "pooling_b": LAYER_METADATA.get((mk, l_b), {}).get("pooling"),
                **c_res,
            })
            pvals.append(float(c_res["p_value_two_sided"]))
        fdr = bh_fdr(pvals, alpha=0.05) if pvals else {"q_values": [], "rejected": [], "n_rejected": 0, "n_valid": 0}
        for it, qv, rej in zip(items, fdr["q_values"], fdr["rejected"]):
            it["bh_fdr_q"] = float(qv)
            it["bh_fdr_rejected_05"] = bool(rej)
        return {
            "pooling_and_pca_confound_warning": confound_flag,
            "methodological_note": confound_note,
            "n_tests": len(items),
            "n_bh_rejected_05": int(fdr.get("n_rejected", 0)),
            "items": items,
        }

    l5_l11_pairs = [(mk, "qformer_l5", "qformer_l11", tn) for mk in ("conesep", "sprc") for tn in task_names]
    l5_post_pairs = [(mk, "qformer_l5", "post_fusion_out", tn) for mk in ("conesep", "sprc") for tn in task_names]
    clip_pre_post_pairs = [("clip4cir", "pre_txt_rn50x4", "post_fusion_comb", tn) for tn in task_names]

    # Lexical control comparison BH-FDR across all 102 probes
    lex_all_items: List[Dict[str, Any]] = []
    lex_pvals: List[float] = []
    for mk, layers_d in probes_out.items():
        for lname, tasks_d in layers_d.items():
            for tn, p_obj in tasks_d.items():
                lc = p_obj["model_minus_lexical_ci"]
                lex_all_items.append({"model": mk, "layer": lname, "task": tn, "delta": lc["delta"], "ci_low": lc["ci_low"], "ci_high": lc["ci_high"], "p_value_two_sided": lc["p_value_two_sided"]})
                lex_pvals.append(float(lc["p_value_two_sided"]))
    lex_fdr = bh_fdr(lex_pvals, alpha=0.05)
    for it, qv, rej in zip(lex_all_items, lex_fdr["q_values"], lex_fdr["rejected"]):
        it["bh_fdr_q"] = float(qv)
        it["bh_fdr_rejected_05"] = bool(rej)

    # Shuffled permutation BH-FDR across all probes (noting discrete B=20 resolution -> min p=1/21=0.0476)
    shuf_pvals = [probes_out[r["model"]][r["layer"]][r["task"]]["shuffled_perm_p_min1_over_21"] for r in table_rows]
    shuf_fdr = bh_fdr(shuf_pvals, alpha=0.05)
    for r, qv, rej in zip(table_rows, shuf_fdr["q_values"], shuf_fdr["rejected"]):
        probes_out[r["model"]][r["layer"]][r["task"]]["selectivity_q_bh"] = float(qv)
        probes_out[r["model"]][r["layer"]][r["task"]]["selectivity_bh_rejected_05"] = bool(rej)
        r["selectivity_q_bh"] = round(float(qv), 6)

    contrasts_bh_fdr = {
        "l5_minus_l11": _build_contrast_family(
            l5_l11_pairs,
            confound_flag=False,
            confound_note="Clean within-Q-Former comparison: identical pooling (mean_32_query_tokens_768d) and identical PCA-256 compression.",
        ),
        "l5_minus_post_fusion_out": _build_contrast_family(
            l5_post_pairs,
            confound_flag=True,
            confound_note="CONFOUNDED across pooling (mean of 32 query tokens vs projected CLS token) and PCA (768d->PCA256 vs uncompressed 256d); descriptive only, NOT proof of LayerNorm causality.",
        ),
        "clip4cir_pre_txt_minus_post_fusion_comb": _build_contrast_family(
            clip_pre_post_pairs,
            confound_flag=False,
            confound_note="Both layers 640d->PCA256; compares single-tower CLIP text embedding vs Combiner multimodal output.",
        ),
        "model_minus_lexical_all102": {
            "n_tests": len(lex_all_items),
            "n_bh_rejected_05": int(lex_fdr["n_rejected"]),
            "items": lex_all_items,
        },
        "selectivity_vs_shuffled_all102": {
            "n_draws_per_probe": n_shuf_draws,
            "min_achievable_perm_p": 1.0 / (n_shuf_draws + 1),
            "n_tests": len(shuf_pvals),
            "n_bh_rejected_05": int(shuf_fdr["n_rejected"]),
        },
    }

    blocked_visual = [
        {"task": "visual_gaze_direction", "status": "blocked_labels", "reason": "No direct visual image-truth gaze labels beyond 5 filtered EDIR test items; edit_category is NOT visual gaze truth."},
        {"task": "visual_limb_pose_truth", "status": "blocked_labels", "reason": "No human-verified visual limb-pose labels on EDIR images; regex proxy (45 test items, 11/45 FPs) is excluded as GT."},
        {"task": "visual_object_count_truth", "status": "blocked_labels", "reason": "No dense visual object-count ground truth per image across splits."},
    ]

    csv_cols = [
        "model", "layer", "task", "label_nature", "test_score", "shuffled_ctrl", "lexical_ctrl", "test_auroc",
        "bal_acc_ci_low", "bal_acc_ci_high", "auroc_ci_low", "auroc_ci_high", "shuf_sd", "selectivity_q_bh",
        "raw_dim", "probe_dim", "pooling",
    ]
    with (out_dir / "j07_probes_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(table_rows)

    lex_summary = {tn: {k: v for k, v in d.items() if k != "test_probs"} for tn, d in lex_by_task.items()}
    atomic_write_json(out_dir / "j07_probes_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "provenance": "CPU_recomputed_from_existing_j07_npz",
        "layer_metadata": {f"{mk}:{ln}": meta for (mk, ln), meta in LAYER_METADATA.items()},
        "probes": probes_out,
        "lexical_baselines": lex_summary,
        "contrasts_bh_fdr": contrasts_bh_fdr,
        "blocked_visual_truth_probes": blocked_visual,
        "causal_limitation_note": (
            "J07 is purely observational linear probing of dataset_edit_category_tag (where TF-IDF text baseline already achieves 0.809-0.958 balanced accuracy). "
            "Because J07 performs NO LayerNorm ablation/intervention, and because qformer_l5..l11 (mean of 32 query tokens, 768d->PCA256) differ in pooling and dimensionality from post_fusion_out (projected CLS token, 256d), "
            "J07 CANNOT establish that LayerNorm flattening causes edit-category decodability loss. "
            "Competing explanation: task-aligned multimodal projection aligns queries to specific target images rather than preserving abstract edit-category tags linearly."
        ),
        "fdr_family": {"note": "BH-FDR q-values computed across L5-L11, L5-post_fusion_out, CLIP4Cir pre-post, model-vs-lexical, and stem-bucket selectivity families; edit-tag probes remain strictly separated from missing direct visual truth probes."},
    })
    print(f"[J07-FIT] Fitted {len(table_rows)} scene-grouped linear probes with cluster CIs, exact-balance stem permutations (B={n_shuf_draws}), and BH-FDR contrasts.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J07 Linear Probes")
    ap.add_argument("--mode", choices=["capture", "fit"], required=True)
    ap.add_argument("--model", choices=["clip4cir", "conesep", "sprc"], default="clip4cir")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "capture":
        run_capture(args.model, Path(args.run_root), batch_size=args.batch_size, hb_path=hb)
    else:
        run_fit(Path(args.run_root))


if __name__ == "__main__":
    main()
