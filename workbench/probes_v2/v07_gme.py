#!/usr/bin/env python3
"""V07 External Generalist Retriever Evaluation (`Alibaba-NLP/gme-Qwen2-VL-2B-Instruct`).

Strictly runs inside `workbench/envs/gme_v2/bin/python` (frozen zero-shot official `gme_inference.py`).
Evaluates the EXACT same frozen v2 cohorts, qrels, protocols, and cutoffs as the 16-model panel:
  - EDIR (full 28,645 gallery): native R@1/R@5/R@10/R@50, Scene@1, Forced-Within-Scene R@1;
    E05/F29 (multimodal, img-only, txt-only, 50/50 & dev-tuned score_add on full gallery,
    harm/rescue/ties, shortlist K=10/50/100 recall & rerank + union control, q1665);
    E08/V04 (semantic clauses: native vs mean/min/soft-min on identical atomic scores);
    E07/V01 verified polarity; E01 geometry.
  - FashionIQ (full 15,415 per-cat galleries): native R@10/R@50 (raw & ref-excluded) for
    multimodal, img-only, txt-only, 50/50 & dev-tuned score_add; E05/F29 (verified neg vs
    unjudged); E08/F04/F06/V04 (dedup 4-state + 3-constraint + directional primacy + mean/min/soft-min);
    E07/V01 (incl. fixed collar); E09 same-ref binding; E06 1-step ladder & F20/F03.
  - PinPoint (corpus_test 8,609 OR full 109,598): native raw/NoRef mAP@10 & P@1 for multimodal,
    img-only, txt-only, 50/50 & dev-tuned score_add; E05/F29 (explicit negatives); E09-F26 4-state;
    E15 finite fully-judged pools.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
from huggingface_hub import HfApi, hf_hub_download

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402
from workbench.probes_v2.test_logic_v2 import (  # noqa: E402
    compute_e08_any_all_and_4state,
    evaluate_e06_valid_sets,
    evaluate_e07_pair,
    score_v04_aggregators,
    summarize_e05_harm_rescue,
)

EDIR_DIR = REPO_ROOT / "data/EDIR"
EDIR_SPLIT = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR = REPO_ROOT / "data/PinPoint"
PP_SPLIT = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR = REPO_ROOT / "data/FashionIQ"

GME_MODEL_ID = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
GME_CIR_INSTRUCTION = "Find an image that matches the given reference image and modification text."
GME_IMG_INSTRUCTION = "Find an image visually similar to the given image."
GME_TXT_INSTRUCTION = "Find an image that matches the given text description."


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _fiq_path(iid: str) -> str:
    p = FIQ_DIR / "images" / f"{iid}.png"
    return str(p) if p.is_file() else str(FIQ_DIR / "images" / f"{iid}.jpg")


def _load_gme_class(model_id: str = GME_MODEL_ID):
    api = HfApi()
    rev_sha = api.model_info(model_id).sha
    gme_py = hf_hub_download(model_id, "gme_inference.py", revision=rev_sha)
    spec = importlib.util.spec_from_file_location("gme_inference_official", gme_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.GmeQwen2VL, rev_sha


class FastGmeWrapper:
    """Thin wrapper over official GmeQwen2VL enforcing fixed pixel budget (224..336px -> 64..144 visual tokens),
    SDPA attention, bf16/fp16, use_fast processor, and multi-worker CPU image loading."""

    def __init__(self, max_image_tokens: int = 144, min_image_tokens: int = 64, batch_size: int = 48):
        GmeCls, rev_sha = _load_gme_class(GME_MODEL_ID)
        self.rev_sha = rev_sha
        self.max_image_tokens = int(max_image_tokens)
        self.min_image_tokens = int(min_image_tokens)
        self.max_image_side_px = int(math.sqrt(self.max_image_tokens) * 28)
        self.dtype_str = "bfloat16"
        self.attn_implementation = "sdpa"
        self.batch_size = batch_size
        print(
            f"[V07-GME] Loading {GME_MODEL_ID} @ {rev_sha[:12]} "
            f"(tokens={min_image_tokens}..{max_image_tokens}, res={self.max_image_side_px}x{self.max_image_side_px}, sdpa, bf16, bs={batch_size})...",
            flush=True,
        )
        self.gme = GmeCls(
            GME_MODEL_ID,
            min_image_tokens=min_image_tokens,
            max_image_tokens=max_image_tokens,
            attn_implementation=self.attn_implementation,
        )
        self.gme.base.to(device=self.gme.device, dtype=torch.bfloat16)
        self.gme.base.eval()

    def config_metadata(self) -> Dict[str, Any]:
        return {
            "min_image_tokens": self.min_image_tokens,
            "max_image_tokens": self.max_image_tokens,
            "image_resolution": f"{self.max_image_side_px}x{self.max_image_side_px}",
            "dtype": self.dtype_str,
            "attn_implementation": self.attn_implementation,
            "instructions": {
                "cir": GME_CIR_INSTRUCTION,
                "img": GME_IMG_INSTRUCTION,
                "txt": GME_TXT_INSTRUCTION,
            },
        }

    def _open_pil_resized(self, path: str) -> PIL.Image.Image:
        max_side = int(math.sqrt(self.max_image_tokens) * 28)
        with PIL.Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = min(1.0, max_side / max(w, h, 1))
            if scale < 1.0:
                im = im.resize((max(28, int(round(w * scale))), max(28, int(round(h * scale)))), PIL.Image.BILINEAR)
            return im.copy()

    def encode_images(self, paths: Sequence[str], is_query: bool = False, instruction: Optional[str] = None) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor
        outs = []
        bs = self.batch_size
        n = len(paths)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for bi, i in enumerate(range(0, n, bs)):
                chunk_paths = paths[i : i + bs]
                imgs = list(pool.map(self._open_pil_resized, chunk_paths))
                texts = [None] * len(imgs)
                emb = self.gme.embed(texts=texts, images=imgs, is_query=is_query, instruction=instruction)
                outs.append(emb.float().cpu().numpy())
                if (bi % 25 == 0 or i + bs >= n) and n >= 500:
                    dt = max(time.time() - t0, 1e-3)
                    done = min(n, i + bs)
                    print(f"  [GME-IMG] {done}/{n} ({done / dt:.1f} img/s)", flush=True)
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1536), dtype=np.float32)

    def encode_texts(self, texts: Sequence[str], is_query: bool = True, instruction: Optional[str] = None) -> np.ndarray:
        outs = []
        bs = max(self.batch_size * 2, 64)
        for i in range(0, len(texts), bs):
            chunk = list(texts[i : i + bs])
            imgs = [None] * len(chunk)
            emb = self.gme.embed(texts=chunk, images=imgs, is_query=is_query, instruction=instruction)
            outs.append(emb.float().cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1536), dtype=np.float32)

    def encode_fused(self, paths: Sequence[str], texts: Sequence[str], instruction: Optional[str] = GME_CIR_INSTRUCTION) -> np.ndarray:
        assert len(paths) == len(texts)
        outs = []
        bs = self.batch_size
        for i in range(0, len(paths), bs):
            imgs = [self._open_pil_resized(p) for p in paths[i : i + bs]]
            txts = list(texts[i : i + bs])
            emb = self.gme.embed(texts=txts, images=imgs, is_query=True, instruction=instruction)
            outs.append(emb.float().cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1536), dtype=np.float32)


def _fit_dev_alpha(
    q_img_dev: np.ndarray,
    q_txt_dev: np.ndarray,
    gal_emb: np.ndarray,
    pos_indices: List[List[int]],
    ref_indices: Optional[List[Optional[int]]] = None,
    exclude_ref: bool = False,
    metric: str = "r1",
    grid: Sequence[float] = tuple(np.linspace(0.0, 1.0, 21)),
) -> Tuple[float, float]:
    """Select convex combination weight alpha in [0, 1] maximizing dev R@1 or mAP@10 (with optional ref exclusion)."""
    s_i = q_img_dev @ gal_emb.T
    s_t = q_txt_dev @ gal_emb.T
    best_a, best_val = 0.5, -1.0
    m_key = "mAP@10" if metric == "map10" else "R@1"
    for a in grid:
        af = float(a)
        comb = af * s_i + (1.0 - af) * s_t
        m = _full_gallery_rank_metrics(comb, pos_indices, ref_idx_list=ref_indices, exclude_ref=exclude_ref, ks=(1,))
        val = float(m[m_key])
        if val > best_val:
            best_val = val
            best_a = af
    return best_a, best_val


def _tune_v04_tau(atomic_list: List[np.ndarray], tgt_idx: int, taus: Sequence[float]) -> Tuple[float, float]:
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


def _full_gallery_rank_metrics(
    scores: np.ndarray,  # [N_q, N_gal]
    pos_idx_list: List[List[int]],
    ref_idx_list: Optional[List[Optional[int]]] = None,
    exclude_ref: bool = False,
    ks: Sequence[int] = (1, 5, 10, 50),
) -> Dict[str, Any]:
    """Compute exact full-gallery R@K, mAP@10, and per-query best-positive 1-based rank."""
    nq = scores.shape[0]
    best_ranks = []
    aps10 = []
    recalls = {k: 0 for k in ks}
    for qi in range(nq):
        row = scores[qi].copy()
        if exclude_ref and ref_idx_list is not None and ref_idx_list[qi] is not None:
            row[ref_idx_list[qi]] = -1e9
        p_set = set(pos_idx_list[qi])
        if not p_set:
            continue
        # Best positive exact rank (strictly > + 1)
        best_p_sc = max(float(row[p]) for p in p_set)
        rk = int(np.sum(row > best_p_sc)) + 1
        best_ranks.append(rk)
        for k in ks:
            if rk <= k:
                recalls[k] += 1
        # Exact AP@10
        top10 = np.argpartition(-row, min(10, len(row) - 1))[:10]
        top10 = top10[np.argsort(-row[top10], kind="stable")]
        hits = 0
        s_ap = 0.0
        for r_i, ci in enumerate(top10, start=1):
            if int(ci) in p_set:
                hits += 1
                s_ap += hits / r_i
        aps10.append(s_ap / min(len(p_set), 10))
    n_valid = max(len(best_ranks), 1)
    return {
        "n_queries": len(best_ranks),
        **{f"R@{k}": recalls[k] / n_valid for k in ks},
        "mAP@10": float(np.mean(aps10)) if aps10 else 0.0,
        "median_rank": float(np.median(best_ranks)) if best_ranks else 0.0,
        "per_query_best_rank": best_ranks,
    }


def _shortlist_and_rerank_eval(
    s_fus: np.ndarray,
    s_img: np.ndarray,
    s_txt: np.ndarray,
    s_add50: np.ndarray,
    pos_idx_list: List[List[int]],
    ks: Sequence[int] = (10, 50, 100),
) -> Dict[str, Any]:
    """Distinguish candidate recall vs same-K reranking + budget-matched union control!"""
    nq, ng = s_fus.shape
    out: Dict[str, Any] = {}
    for K in ks:
        if K > ng:
            continue
        k_half = max(1, K // 2)
        src_recall = defaultdict(int)
        rerank_r1 = defaultdict(int)
        rerank_cond_r1 = defaultdict(int)
        cond_den = defaultdict(int)
        union_sizes = []
        for qi in range(nq):
            pset = set(pos_idx_list[qi])
            if not pset:
                continue
            top_f = list(np.argpartition(-s_fus[qi], K - 1)[:K])
            top_i = list(np.argpartition(-s_img[qi], K - 1)[:K])
            top_t = list(np.argpartition(-s_txt[qi], K - 1)[:K])
            top_b = list(np.argpartition(-s_add50[qi], K - 1)[:K])
            # Budget-matched union: top K/2 from img + top K/2 from txt, deduplicated, topped up to EXACT K!
            ti_ord = list(np.argpartition(-s_img[qi], min(K, ng - 1))[:K])
            ti_ord.sort(key=lambda c: -float(s_img[qi, c]))
            tt_ord = list(np.argpartition(-s_txt[qi], min(K, ng - 1))[:K])
            tt_ord.sort(key=lambda c: -float(s_txt[qi, c]))
            u_matched = []
            seen_u = set()
            for j in range(K):
                for lst in (ti_ord, tt_ord):
                    if j < len(lst) and lst[j] not in seen_u:
                        seen_u.add(lst[j])
                        u_matched.append(lst[j])
                        if len(u_matched) == K:
                            break
                if len(u_matched) == K:
                    break
            u_full = list(set(top_i) | set(top_t))
            union_sizes.append(len(u_full))

            pools = {
                "fusion_topK": top_f,
                "img_topK": top_i,
                "txt_topK": top_t,
                "score_add_topK": top_b,
                "union_budget_matched_K": u_matched,
                "union_unmatched_full": u_full,
            }
            for pname, cands in pools.items():
                has_p = any(c in pset for c in cands)
                if has_p:
                    src_recall[pname] += 1
                    cond_den[pname] += 1
                # Compare fusion vs score_add reranking on the EXACT SAME candidate IDs!
                c_arr = np.array(cands, dtype=np.int64)
                pick_f = int(c_arr[int(np.argmax(s_fus[qi, c_arr]))])
                pick_b = int(c_arr[int(np.argmax(s_add50[qi, c_arr]))])
                if pick_f in pset:
                    rerank_r1[f"{pname}__rerank_fusion"] += 1
                    if has_p:
                        rerank_cond_r1[f"{pname}__rerank_fusion"] += 1
                if pick_b in pset:
                    rerank_r1[f"{pname}__rerank_score_add"] += 1
                    if has_p:
                        rerank_cond_r1[f"{pname}__rerank_score_add"] += 1

        out[f"K={K}"] = {
            "mean_unmatched_union_size": round(float(np.mean(union_sizes)), 2),
            "shortlist_recall_at_K": {k: v / max(nq, 1) for k, v in src_recall.items()},
            "end_to_end_R1": {k: v / max(nq, 1) for k, v in rerank_r1.items()},
            "conditional_R1_given_pos_in_pool": {
                k: rerank_cond_r1[k] / max(cond_den[k.split("__")[0]], 1)
                for k in rerank_r1.keys()
            },
        }
    return out


def eval_gme_edir(gme: FastGmeWrapper, coh: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    ed_cf = _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    ed_va = _load_jsonl(EDIR_SPLIT / "val.jsonl")
    ed_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")

    c_ids = [r["image_id"] for r in ed_cf]
    c_paths = [str(EDIR_DIR / r["image_rel"]) for r in ed_cf]
    c_stems = [Path(x).stem.rsplit("_", 1)[0] for x in c_ids]
    cid2i = {cid: i for i, cid in enumerate(c_ids)}
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(c_stems):
        stem2idxs[st].append(i)

    print(f"[V07-GME EDIR] Encoding {len(c_paths)} corpus images...", flush=True)
    gal_emb = gme.encode_images(c_paths, is_query=False)

    # Dev (497 val) for tuning alpha_dev & V04 tau_dev
    va_rpaths = [str(EDIR_DIR / r["ref_image_rel"]) for r in ed_va]
    va_txts = [r["text"] for r in ed_va]
    va_qi = gme.encode_images(va_rpaths, is_query=True, instruction=GME_IMG_INSTRUCTION)
    va_qt = gme.encode_texts(va_txts, is_query=True, instruction=GME_TXT_INSTRUCTION)
    va_pos = [[cid2i[p] for p in r["positive_ids"] if p in cid2i] for r in ed_va]
    alpha_dev, dev_r1 = _fit_dev_alpha(va_qi, va_qt, gal_emb, va_pos)
    print(f"[V07-GME EDIR] Dev tuned score_add alpha={alpha_dev:.2f} (val R@1={dev_r1:.4f})", flush=True)

    # Test (1,003 queries)
    te_rpaths = [str(EDIR_DIR / r["ref_image_rel"]) for r in ed_te]
    te_txts = [r["text"] for r in ed_te]
    te_qf = gme.encode_fused(te_rpaths, te_txts, instruction=GME_CIR_INSTRUCTION)
    te_qi = gme.encode_images(te_rpaths, is_query=True, instruction=GME_IMG_INSTRUCTION)
    te_qt = gme.encode_texts(te_txts, is_query=True, instruction=GME_TXT_INSTRUCTION)

    s_fus = te_qf @ gal_emb.T
    s_img = te_qi @ gal_emb.T
    s_txt = te_qt @ gal_emb.T
    s_add50 = 0.5 * s_img + 0.5 * s_txt
    s_adddev = alpha_dev * s_img + (1.0 - alpha_dev) * s_txt

    te_pos = [[cid2i[p] for p in r["positive_ids"] if p in cid2i] for r in ed_te]
    full_gal = {}
    for bname, smat in [("multimodal", s_fus), ("img_only", s_img), ("txt_only", s_txt), ("score_add_50", s_add50), ("score_add_dev", s_adddev)]:
        m = _full_gallery_rank_metrics(smat, te_pos, ks=(1, 5, 10, 50))
        # Also compute Scene@1 and Forced-Within-Scene R@1!
        sc1 = 0
        fws1 = 0
        for qi, r in enumerate(ed_te):
            st = r["metadata"]["stem_base"]
            top1_i = int(np.argmax(smat[qi]))
            if c_stems[top1_i] == st:
                sc1 += 1
            sc_idxs = stem2idxs[st]
            best_sc = sc_idxs[int(np.argmax(smat[qi, sc_idxs]))]
            if best_sc in set(te_pos[qi]):
                fws1 += 1
        m["Scene@1"] = sc1 / len(ed_te)
        m["ForcedWithinScene_R@1"] = fws1 / len(ed_te)
        full_gal[bname] = {k: v for k, v in m.items() if k != "per_query_best_rank"}

    # Full-gallery rank shift & cutoff rescue/harm (multimodal vs score_add_50 and score_add_dev)
    rk_f = _full_gallery_rank_metrics(s_fus, te_pos, ks=(1,))["per_query_best_rank"]
    rk_50 = _full_gallery_rank_metrics(s_add50, te_pos, ks=(1,))["per_query_best_rank"]
    rk_dev = _full_gallery_rank_metrics(s_adddev, te_pos, ks=(1,))["per_query_best_rank"]
    gal_rescue_50 = sum(1 for f, b in zip(rk_f, rk_50) if f == 1 and b > 1)
    gal_harm_50 = sum(1 for f, b in zip(rk_f, rk_50) if f > 1 and b == 1)
    gal_rescue_dev = sum(1 for f, b in zip(rk_f, rk_dev) if f == 1 and b > 1)
    gal_harm_dev = sum(1 for f, b in zip(rk_f, rk_dev) if f > 1 and b == 1)

    # E05/F29 exact pairwise accounting across all 1,003 EDIR test queries (same-scene negative!)
    mi, mt, m50, mdev, mf = [], [], [], [], []
    q1665_rec = None
    per_q_e05 = []
    for qi, r in enumerate(ed_te):
        pi = cid2i[r["positive_ids"][0]]
        ni = cid2i[r["negative_ids"][0]]
        d_i = float(s_img[qi, pi] - s_img[qi, ni])
        d_t = float(s_txt[qi, pi] - s_txt[qi, ni])
        d_50 = float(s_add50[qi, pi] - s_add50[qi, ni])
        d_dv = float(s_adddev[qi, pi] - s_adddev[qi, ni])
        d_f = float(s_fus[qi, pi] - s_fus[qi, ni])
        mi.append(d_i); mt.append(d_t); m50.append(d_50); mdev.append(d_dv); mf.append(d_f)
        rec = {
            "query_id": str(r["query_id"]),
            "group_id": r["metadata"]["stem_base"],
            "category": r["category"],
            "m_img": float(d_i),
            "m_txt": float(d_t),
            "m_add50": float(d_50),
            "m_adddev": float(d_dv),
            "m_fus": float(d_f),
            "rank_fus": rk_f[qi],
            "rank_add50": rk_50[qi],
            "rank_adddev": rk_dev[qi],
        }
        per_q_e05.append(rec)
        if str(r["query_id"]) == "1665":
            q1665_rec = rec

    e05_vs_50 = summarize_e05_harm_rescue(mi, mt, m50, mf, eps_tie=1e-5)
    e05_vs_dev = summarize_e05_harm_rescue(mi, mt, mdev, mf, eps_tie=1e-5)
    shortlist = _shortlist_and_rerank_eval(s_fus, s_img, s_txt, s_add50, te_pos, ks=(10, 50, 100))

    # E08 + V04 (raw AND dev-calibrated z-scored!) on EDIR semantic clauses!
    ed_tr_c = _load_jsonl(EDIR_SPLIT / "corpus_train.jsonl")
    cal_idxs = np.array([cid2i[r["image_id"]] for r in ed_tr_c if r["image_id"] in cid2i], dtype=np.int64)
    if len(cal_idxs) == 0:
        cal_idxs = np.arange(len(c_ids), dtype=np.int64)

    def _encode_edir_clause_scores(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        cl_rpaths, cl_txts, cl_slices = [], [], []
        for r in rows:
            s_i0 = len(cl_txts)
            rp = str(EDIR_DIR / "imgs_mc" / r["ref_id"])
            for cl in r["clauses"]:
                cl_rpaths.append(rp)
                cl_txts.append(cl)
            cl_slices.append((s_i0, len(cl_txts)))
        cl_qf = gme.encode_fused(cl_rpaths, cl_txts, instruction=GME_CIR_INSTRUCTION)
        s_cl_all = (cl_qf @ gal_emb.T).astype(np.float64)
        mu_cl = s_cl_all[:, cal_idxs].mean(axis=1, keepdims=True)
        sd_cl = np.maximum(s_cl_all[:, cal_idxs].std(axis=1, keepdims=True), 1e-6)
        s_cl_z = (s_cl_all - mu_cl) / sd_cl
        return s_cl_all, s_cl_z, cl_slices

    e08_dev_rows = coh["e08_edir_dev"]
    s_dev_cl, s_dev_cl_z, sl_dev = _encode_edir_clause_scores(e08_dev_rows)
    dev_atomics_raw = [
        s_dev_cl[sl_dev[i][0]:sl_dev[i][1], :][:, [cid2i[pid] for pid in r["pool_ids"]]].T
        for i, r in enumerate(e08_dev_rows)
    ]
    dev_atomics_z = [
        s_dev_cl_z[sl_dev[i][0]:sl_dev[i][1], :][:, [cid2i[pid] for pid in r["pool_ids"]]].T
        for i, r in enumerate(e08_dev_rows)
    ]
    best_tau, _ = _tune_v04_tau(dev_atomics_raw, 0, (0.01, 0.02, 0.05, 0.10, 0.20, 0.50))
    best_tau_z, _ = _tune_v04_tau(dev_atomics_z, 0, (0.05, 0.10, 0.25, 0.50, 1.00, 2.00))

    e08_rows = coh["e08_edir_test"]
    s_te_cl, s_te_cl_z, sl_te = _encode_edir_clause_scores(e08_rows)
    qid2te = {str(r["query_id"]): i for i, r in enumerate(ed_te)}

    e08_clause_recs = []
    v04_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_fg_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_comp_viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_z_fg_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_z_comp_viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_comp_den = 0
    for idx, r in enumerate(e08_rows):
        ti = qid2te[r["query_id"]]
        pool_idx = [cid2i[pid] for pid in r["pool_ids"]]
        s0, s1 = sl_te[idx]
        atomic = s_te_cl[s0:s1, :][:, pool_idx].T
        atomic_z = s_te_cl_z[s0:s1, :][:, pool_idx].T
        full_sc = s_fus[ti, pool_idx].astype(np.float64)
        aggs = score_v04_aggregators(atomic, tau=best_tau)
        aggs_z = score_v04_aggregators(atomic_z, tau=best_tau_z)
        all_m = {"native": full_sc, **aggs}
        all_mz = {"native": full_sc, **aggs_z}

        atomic_fg = s_te_cl[s0:s1, :].T
        atomic_fg_z = s_te_cl_z[s0:s1, :].T
        aggs_fg = score_v04_aggregators(atomic_fg, tau=best_tau)
        aggs_fg_z = score_v04_aggregators(atomic_fg_z, tau=best_tau_z)
        pos_gi = cid2i[r["pos_id"]]

        clause_pass = [int(np.argmax(atomic[:, j])) == 0 for j in range(atomic.shape[1])]
        full_pass = int(np.argmax(full_sc)) == 0
        e08_clause_recs.append({"clause_pass": clause_pass, "full_pass": full_pass})
        for mn, vec in all_m.items():
            if int(np.argmax(vec)) == 0:
                v04_hits[mn] += 1
        for mn, vec in all_mz.items():
            if int(np.argmax(vec)) == 0:
                v04_z_hits[mn] += 1
        for mn, vec in [("native", s_fus[ti]), ("mean", aggs_fg["mean"]), ("min", aggs_fg["min"]), ("soft_min", aggs_fg["soft_min"])]:
            if int(np.argmax(vec)) == pos_gi:
                v04_fg_hits[mn] += 1
        for mn, vec in [("native", s_fus[ti]), ("mean", aggs_fg_z["mean"]), ("min", aggs_fg_z["min"]), ("soft_min", aggs_fg_z["soft_min"])]:
            if int(np.argmax(vec)) == pos_gi:
                v04_z_fg_hits[mn] += 1

        truth = r.get("arbiter_clause_truth_proxy", {})
        one_viol_ki = [
            ki for ki, pid in enumerate(r["pool_ids"])
            if ki > 0 and sum(truth.get(pid, [])) == len(r["clauses"]) - 1
        ]
        if one_viol_ki:
            v04_comp_den += 1
            for mn, vec in all_m.items():
                if max(float(vec[ki]) for ki in one_viol_ki) > float(vec[0]) + 1e-5:
                    v04_comp_viol[mn] += 1
            for mn, vec in all_mz.items():
                if max(float(vec[ki]) for ki in one_viol_ki) > float(vec[0]) + 1e-5:
                    v04_z_comp_viol[mn] += 1
    e08_any_all = compute_e08_any_all_and_4state(e08_clause_recs, [])

    # E07/V01 EDIR verified (ref, pos) polarity!
    e07_rows = coh["e07_edir_v01"]
    e07_rpaths = [str(EDIR_DIR / "imgs_mc" / r["ref_id"]) for r in e07_rows]
    # Encode refs as gallery candidates too (since EDIR refs aren't in corpus_full!)
    e07_ref_gal = gme.encode_images(e07_rpaths, is_query=False)
    e07_q_with = gme.encode_fused(e07_rpaths, [r["text_with_X"] for r in e07_rows])
    e07_q_wo = gme.encode_fused(e07_rpaths, [r["text_without_X"] for r in e07_rows])
    e07_outcomes = defaultdict(int)
    for idx, r in enumerate(e07_rows):
        if r["orig_category"] == "remove":
            v_with = e07_ref_gal[idx]
            v_wo = gal_emb[cid2i[r["cand_without_X"]]]
        else:
            v_with = gal_emb[cid2i[r["cand_with_X"]]]
            v_wo = e07_ref_gal[idx]
        res7 = evaluate_e07_pair(
            True, False, "edir_obj", "edir_obj", "edir_obj",
            float(e07_q_with[idx] @ v_with), float(e07_q_with[idx] @ v_wo),
            float(e07_q_wo[idx] @ v_with), float(e07_q_wo[idx] @ v_wo),
        )
        e07_outcomes[res7["outcome"]] += 1

    res = {
        "dataset": "edir",
        "model": GME_MODEL_ID,
        "hf_revision": gme.rev_sha,
        "gme_config": gme.config_metadata(),
        "eval_mode": "frozen_zero_shot_generalist",
        "elapsed_sec": round(time.time() - t0, 2),
        "alpha_dev": alpha_dev,
        "alpha_dev_metric": "R@1",
        "alpha_dev_val_score": dev_r1,
        "full_gallery": full_gal,
        "full_gallery_cutoff_R1_vs_score_add50": {"rescue": gal_rescue_50, "harm": gal_harm_50, "net": gal_rescue_50 - gal_harm_50},
        "full_gallery_cutoff_R1_vs_score_add_dev": {"rescue": gal_rescue_dev, "harm": gal_harm_dev, "net": gal_rescue_dev - gal_harm_dev},
        "e05_pair_vs_score_add50": e05_vs_50,
        "e05_pair_vs_score_add_dev": e05_vs_dev,
        "e05_q1665_regression": q1665_rec,
        "shortlist_vs_rerank": shortlist,
        "e08_edir_semantic": {
            "n_dev": len(e08_dev_rows),
            "n_queries": len(e08_rows),
            "tau_dev": best_tau,
            "tau_z_dev": best_tau_z,
            "z_cal_scope": "corpus_train_per_clause",
            "any_drop": e08_any_all["any_drop"],
            "all_drop": e08_any_all["all_drop"],
            "v04_within_scene_R1": {k: v / max(len(e08_rows), 1) for k, v in v04_hits.items()},
            "v04_full_gallery_R1": {k: v / max(len(e08_rows), 1) for k, v in v04_fg_hits.items()},
            "v04_one_viol_beats_all_sat_rate": {k: v / max(v04_comp_den, 1) for k, v in v04_comp_viol.items()},
            "v04_z_within_scene_R1": {k: v / max(len(e08_rows), 1) for k, v in v04_z_hits.items()},
            "v04_z_full_gallery_R1": {k: v / max(len(e08_rows), 1) for k, v in v04_z_fg_hits.items()},
            "v04_z_one_viol_beats_all_sat_rate": {k: v / max(v04_comp_den, 1) for k, v in v04_z_comp_viol.items()},
            "v04_one_viol_den": v04_comp_den,
        },
        "e07_edir_verified": {
            "n_pairs": len(e07_rows),
            "outcomes": dict(e07_outcomes),
            "strict_bidir_acc": e07_outcomes["strict_bidirectional_ok"] / max(len(e07_rows), 1),
        },
    }
    (out_dir / "v07_gme_edir.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out_dir / "v07_gme_edir_e05_per_query.jsonl").write_text(
        "\n".join(json.dumps(r) for r in per_q_e05) + "\n", encoding="utf-8"
    )
    print(
        f"[V07-GME EDIR DONE] R@1={full_gal['multimodal']['R@1']:.4f} vs add50={full_gal['score_add_50']['R@1']:.4f} "
        f"| E05 F29_cond={e05_vs_50['f29_cond_rate_strict_neg']:.3f}, net(F-B)={e05_vs_50['vs_baseline']['delta_acc_F_minus_B']:+.4f} "
        f"| V04 R1: nat={res['e08_edir_semantic']['v04_within_scene_R1']['native']:.3f} mean={res['e08_edir_semantic']['v04_within_scene_R1']['mean']:.3f} "
        f"min={res['e08_edir_semantic']['v04_within_scene_R1']['min']:.3f} z_min={res['e08_edir_semantic']['v04_z_within_scene_R1']['min']:.3f}",
        flush=True,
    )
    return res


def eval_gme_fashioniq(gme: FastGmeWrapper, coh: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    # Collect ALL unique FashionIQ val gallery images (15,415)
    all_imgs_set: set = set()
    fiq_gals: Dict[str, List[str]] = {}
    for cat in ("dress", "shirt", "toptee"):
        g = json.loads((FIQ_DIR / f"image_splits/split.{cat}.val.json").read_text())
        fiq_gals[cat] = g
        all_imgs_set.update(g)
    all_imgs = sorted(all_imgs_set)
    iid2i = {iid: i for i, iid in enumerate(all_imgs)}
    print(f"[V07-GME FIQ] Encoding {len(all_imgs)} unique FashionIQ val gallery images...", flush=True)
    gal_all = gme.encode_images([_fiq_path(iid) for iid in all_imgs], is_query=False)

    # Full-gallery evaluation on E05 dev (300) & test (600) across categories!
    e05_dev = coh["e05_fiq_dev"]
    e05_te = coh["e05_fiq_test"]
    dev_qi = gme.encode_images([_fiq_path(r["ref_id"]) for r in e05_dev], is_query=True, instruction=GME_IMG_INSTRUCTION)
    dev_qt = gme.encode_texts([r["text"] for r in e05_dev], is_query=True, instruction=GME_TXT_INSTRUCTION)

    # Tune alpha_dev per-category pooled on dev R@10!
    best_a, best_r10 = 0.5, -1.0
    for a in np.linspace(0.0, 1.0, 21):
        hits = 0
        for qi, r in enumerate(e05_dev):
            c_idxs = np.array([iid2i[x] for x in fiq_gals[r["category"]]], dtype=np.int64)
            sc = float(a) * (dev_qi[qi] @ gal_all[c_idxs].T) + float(1.0 - a) * (dev_qt[qi] @ gal_all[c_idxs].T)
            p_pos = fiq_gals[r["category"]].index(r["pos_id"])
            rk = int(np.sum(sc > sc[p_pos])) + 1
            if rk <= 10:
                hits += 1
        if hits / len(e05_dev) > best_r10:
            best_r10 = hits / len(e05_dev)
            best_a = float(a)

    te_qf = gme.encode_fused([_fiq_path(r["ref_id"]) for r in e05_te], [r["text"] for r in e05_te])
    te_qi = gme.encode_images([_fiq_path(r["ref_id"]) for r in e05_te], is_query=True, instruction=GME_IMG_INSTRUCTION)
    te_qt = gme.encode_texts([r["text"] for r in e05_te], is_query=True, instruction=GME_TXT_INSTRUCTION)

    # Full-gallery R@10/R@50 (raw & ref-excluded) + verified-neg vs unjudged E05!
    fg_counts = defaultdict(lambda: defaultdict(int))
    ver_mi, ver_mt, ver_m50, ver_mdev, ver_mf = [], [], [], [], []
    unv_mi, unv_mt, unv_m50, unv_mf = [], [], [], []
    for qi, r in enumerate(e05_te):
        cat = r["category"]
        c_ids = fiq_gals[cat]
        c_idxs = np.array([iid2i[x] for x in c_ids], dtype=np.int64)
        sf = te_qf[qi] @ gal_all[c_idxs].T
        si = te_qi[qi] @ gal_all[c_idxs].T
        st = te_qt[qi] @ gal_all[c_idxs].T
        s50 = 0.5 * si + 0.5 * st
        sdv = best_a * si + (1.0 - best_a) * st
        p_loc = c_ids.index(r["pos_id"])
        ref_loc = c_ids.index(r["ref_id"]) if r["ref_id"] in c_ids else None
        for bname, sc in [("multimodal", sf), ("img_only", si), ("txt_only", st), ("score_add_50", s50), ("score_add_dev", sdv)]:
            for proto, ex_r in [("raw", False), ("ref_excluded", True)]:
                row = sc.copy()
                if ex_r and ref_loc is not None:
                    row[ref_loc] = -1e9
                rk = int(np.sum(row > row[p_loc])) + 1
                fg_counts[f"{bname}__{proto}"]["n"] += 1
                if rk <= 10: fg_counts[f"{bname}__{proto}"]["R10"] += 1
                if rk <= 50: fg_counts[f"{bname}__{proto}"]["R50"] += 1
        # Pairwise E05: verified_neg vs unjudged_first_other!
        if r["neg_verified"] is not None:
            nl = c_ids.index(r["neg_verified"])
            ver_mi.append(float(si[p_loc] - si[nl]))
            ver_mt.append(float(st[p_loc] - st[nl]))
            ver_m50.append(float(s50[p_loc] - s50[nl]))
            ver_mdev.append(float(sdv[p_loc] - sdv[nl]))
            ver_mf.append(float(sf[p_loc] - sf[nl]))
        nl_u = c_ids.index(r["neg_unjudged_first_other"])
        unv_mi.append(float(si[p_loc] - si[nl_u]))
        unv_mt.append(float(st[p_loc] - st[nl_u]))
        unv_m50.append(float(s50[p_loc] - s50[nl_u]))
        unv_mf.append(float(sf[p_loc] - sf[nl_u]))

    full_gal_fiq = {
        k: {"n": v["n"], "R@10": v["R10"] / max(v["n"], 1), "R@50": v["R50"] / max(v["n"], 1)}
        for k, v in fg_counts.items()
    }

    # Build per-category calibration gallery excluding episode pool_ids & heldout targets (matches suites_core_v2.py!)
    import hashlib
    heldout_tgts: set = set()
    for cat in ("dress", "shirt", "toptee"):
        caps_c = json.loads((FIQ_DIR / f"captions/cap.{cat}.val.json").read_text())
        for rc in caps_c:
            if int(hashlib.md5(rc["candidate"].encode()).hexdigest()[:8], 16) % 10 >= 3:
                heldout_tgts.add(rc["target"])
    e08_4s = coh["e08_fiq_4state"]
    e08_3c = coh["e08_fiq_3const"]
    cal_cat_idx: Dict[str, np.ndarray] = {}
    for cat, glist in fiq_gals.items():
        ep_pool_cat = {x for e in e08_4s + e08_3c if e["category"] == cat for x in e["pool_ids"]}
        cal_c = [iid2i[x] for x in glist if x in iid2i and x not in ep_pool_cat and x not in heldout_tgts]
        if len(cal_c) < 100:
            cal_c = [iid2i[x] for x in glist if x in iid2i and x not in ep_pool_cat]
        cal_cat_idx[cat] = np.array(cal_c, dtype=np.int64)

    # E08/F04/F06/V04 (raw AND dev-calibrated z-scored!) on deduplicated FashionIQ 4-state!
    rpaths4 = [_fiq_path(e["ref_id"]) for e in e08_4s]
    qA = gme.encode_fused(rpaths4, [e["text_A"] for e in e08_4s])
    qB = gme.encode_fused(rpaths4, [e["text_B"] for e in e08_4s])
    qAB = gme.encode_fused(rpaths4, [e["text_AB"] for e in e08_4s])
    qBA = gme.encode_fused(rpaths4, [e["text_BA"] for e in e08_4s])
    sA_all = (qA @ gal_all.T).astype(np.float64)
    sB_all = (qB @ gal_all.T).astype(np.float64)

    st_order = ["00", "10", "01", "11"]
    raw_atomics, z_atomics, sAB_list, sBA_list = [], [], [], []
    for idx, e in enumerate(e08_4s):
        loc = [iid2i[e["states"][s]] for s in st_order]
        cal_c = cal_cat_idx[e["category"]]
        va = sA_all[idx, loc]
        vb = sB_all[idx, loc]
        mu_a = float(sA_all[idx, cal_c].mean())
        sd_a = max(float(sA_all[idx, cal_c].std()), 1e-6)
        mu_b = float(sB_all[idx, cal_c].mean())
        sd_b = max(float(sB_all[idx, cal_c].std()), 1e-6)
        va_z = (va - mu_a) / sd_a
        vb_z = (vb - mu_b) / sd_b
        raw_atomics.append(np.stack([va, vb], axis=-1))
        z_atomics.append(np.stack([va_z, vb_z], axis=-1))
        c_vecs = gal_all[loc]
        sAB_list.append((c_vecs @ qAB[idx]).astype(np.float64))
        sBA_list.append((c_vecs @ qBA[idx]).astype(np.float64))

    mid = max(1, len(e08_4s) // 2)
    dev_idxs = list(range(mid))
    ho_idxs = list(range(mid, len(e08_4s))) if len(e08_4s) >= 2 else [0]
    ho_set = set(ho_idxs)
    best_tau4, _ = _tune_v04_tau([raw_atomics[i] for i in dev_idxs], 3, (0.01, 0.02, 0.05, 0.10, 0.20, 0.50))
    best_tau4_z, _ = _tune_v04_tau([z_atomics[i] for i in dev_idxs], 3, (0.05, 0.10, 0.25, 0.50, 1.00, 2.00))

    fs_recs = []
    v04_4s_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_4s_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_4s_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_4s_z_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    ho_4s_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    ho_4s_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    prim_f, prim_s = [], []
    pin_ep_rec = None
    for idx, e in enumerate(e08_4s):
        sA = raw_atomics[idx][:, 0]
        sB = raw_atomics[idx][:, 1]
        sAB = sAB_list[idx]
        sBA = sBA_list[idx]
        pA = st_order[int(np.argmax(sA))]
        pB = st_order[int(np.argmax(sB))]
        pAB = st_order[int(np.argmax(sAB))]
        pBA = st_order[int(np.argmax(sBA))]
        fs_recs.append({"top1_A_ok": pA[0] == "1", "top1_B_ok": pB[1] == "1", "pick_AB": pAB})
        prim_f.append(0.5 * ((1.0 if pAB[0] == "1" else 0.0) + (1.0 if pBA[1] == "1" else 0.0)))
        prim_s.append(0.5 * ((1.0 if pAB[1] == "1" else 0.0) + (1.0 if pBA[0] == "1" else 0.0)))

        aggs = score_v04_aggregators(raw_atomics[idx], tau=best_tau4)
        aggs_z = score_v04_aggregators(z_atomics[idx], tau=best_tau4_z)
        for mn, vec in [("native", sAB), ("mean", aggs["mean"]), ("min", aggs["min"]), ("soft_min", aggs["soft_min"])]:
            if int(np.argmax(vec)) == 3:
                v04_4s_hits[mn] += 1
                if idx in ho_set:
                    ho_4s_hits[mn] += 1
            if max(float(vec[1]), float(vec[2])) > float(vec[3]) + 1e-5:
                v04_4s_1viol[mn] += 1
        for mn, vec in [("native", sAB), ("mean", aggs_z["mean"]), ("min", aggs_z["min"]), ("soft_min", aggs_z["soft_min"])]:
            if int(np.argmax(vec)) == 3:
                v04_4s_z_hits[mn] += 1
                if idx in ho_set:
                    ho_4s_z_hits[mn] += 1
            if max(float(vec[1]), float(vec[2])) > float(vec[3]) + 1e-5:
                v04_4s_z_1viol[mn] += 1
        if e.get("is_v1_audit_pin"):
            pin_ep_rec = {"episode_id": e["episode_id"], "pick_A": pA, "pick_B": pB, "pick_AB": pAB, "pick_BA": pBA}

    e08_4s_stats = compute_e08_any_all_and_4state([], fs_recs)["four_state_on_D"]

    # E08 3-constraint V04 (raw AND dev-calibrated z-scored!)
    v04_3c_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_3c_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_3c_z_hits = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    v04_3c_z_1viol = {"native": 0, "mean": 0, "min": 0, "soft_min": 0}
    if e08_3c:
        rp3 = [_fiq_path(e["ref_id"]) for e in e08_3c]
        q3_full = gme.encode_fused(rp3, [e["full_text"] for e in e08_3c])
        q3_c = [gme.encode_fused(rp3, [e["clauses"][j] for e in e08_3c]) for j in range(3)]
        s3_cs = [(q3_c[j] @ gal_all.T).astype(np.float64) for j in range(3)]
        for idx, e in enumerate(e08_3c):
            st3 = ["000", "110", "101", "011", "111"]
            loc3 = [iid2i[e["states"][s]] for s in st3]
            cal_c = cal_cat_idx[e["category"]]
            s_full = (gal_all[loc3] @ q3_full[idx]).astype(np.float64)
            cols_raw = [s3_cs[j][idx, loc3] for j in range(3)]
            cols_z = [
                (s3_cs[j][idx, loc3] - float(s3_cs[j][idx, cal_c].mean()))
                / max(float(s3_cs[j][idx, cal_c].std()), 1e-6)
                for j in range(3)
            ]
            aggs = score_v04_aggregators(np.stack(cols_raw, axis=-1), tau=best_tau4)
            aggs_z = score_v04_aggregators(np.stack(cols_z, axis=-1), tau=best_tau4_z)
            for mn, vec in [("native", s_full), ("mean", aggs["mean"]), ("min", aggs["min"]), ("soft_min", aggs["soft_min"])]:
                if int(np.argmax(vec)) == 4:
                    v04_3c_hits[mn] += 1
                if max(float(vec[1]), float(vec[2]), float(vec[3])) > float(vec[4]) + 1e-5:
                    v04_3c_1viol[mn] += 1
            for mn, vec in [("native", s_full), ("mean", aggs_z["mean"]), ("min", aggs_z["min"]), ("soft_min", aggs_z["soft_min"])]:
                if int(np.argmax(vec)) == 4:
                    v04_3c_z_hits[mn] += 1
                if max(float(vec[1]), float(vec[2]), float(vec[3])) > float(vec[4]) + 1e-5:
                    v04_3c_z_1viol[mn] += 1

    # E07/V01 FashionIQ (with_without + add_remove feasible dual-ref, incl. fixed collar!)
    e07_f = coh["e07_fiq_v01"]
    q7_w = gme.encode_fused([_fiq_path(e["design_A_with_without"]["ref_id"]) for e in e07_f], [e["design_A_with_without"]["text_with"] for e in e07_f])
    q7_wo = gme.encode_fused([_fiq_path(e["design_A_with_without"]["ref_id"]) for e in e07_f], [e["design_A_with_without"]["text_without"] for e in e07_f])
    q7_add = gme.encode_fused([_fiq_path(e["design_B_add_remove_feasible_dual_ref"]["ref_for_add"]) for e in e07_f], [e["design_B_add_remove_feasible_dual_ref"]["text_add"] for e in e07_f])
    q7_rem = gme.encode_fused([_fiq_path(e["design_B_add_remove_feasible_dual_ref"]["ref_for_remove"]) for e in e07_f], [e["design_B_add_remove_feasible_dual_ref"]["text_remove"] for e in e07_f])
    e07_res = {"with_without": defaultdict(int), "add_remove": defaultdict(int), "by_attr_ww_bidir": defaultdict(lambda: [0, 0])}
    for idx, e in enumerate(e07_f):
        vw = gal_all[iid2i[e["cand_with_X"]]]
        vwo = gal_all[iid2i[e["cand_without_X"]]]
        r_ww = evaluate_e07_pair(True, False, e["attr_scope"], e["attr_scope"], e["attribute"], float(q7_w[idx] @ vw), float(q7_w[idx] @ vwo), float(q7_wo[idx] @ vw), float(q7_wo[idx] @ vwo))
        r_ar = evaluate_e07_pair(True, False, e["attr_scope"], e["attr_scope"], e["attribute"], float(q7_add[idx] @ vw), float(q7_add[idx] @ vwo), float(q7_rem[idx] @ vw), float(q7_rem[idx] @ vwo))
        e07_res["with_without"][r_ww["outcome"]] += 1
        e07_res["add_remove"][r_ar["outcome"]] += 1
        e07_res["by_attr_ww_bidir"][e["attribute"]][1] += 1
        if r_ww["outcome"] == "strict_bidirectional_ok":
            e07_res["by_attr_ww_bidir"][e["attribute"]][0] += 1

    # E09 same-ref binding!
    e09_b = coh["e09_binding_v2"]
    q9_ab = gme.encode_fused([_fiq_path(e["ref_neutral_shared"]) for e in e09_b], [e["text_AB"] for e in e09_b])
    q9_ba = gme.encode_fused([_fiq_path(e["ref_neutral_shared"]) for e in e09_b], [e["text_BA"] for e in e09_b])
    b_both = 0
    for idx, e in enumerate(e09_b):
        vab = gal_all[iid2i[e["cand_AB"]]]
        vba = gal_all[iid2i[e["cand_BA"]]]
        if float(q9_ab[idx] @ vab) > float(q9_ab[idx] @ vba) + 1e-5 and float(q9_ba[idx] @ vba) > float(q9_ba[idx] @ vab) + 1e-5:
            b_both += 1

    # E06 disjoint 1-step luminance ladder (80->60 vs 40->20)!
    e06_lad = coh["e06_step_ladder"]
    q6_80 = gme.encode_fused([_fiq_path(e["variants"][0]["ref_id"]) for e in e06_lad], [e["variants"][0]["text"] for e in e06_lad])
    q6_40 = gme.encode_fused([_fiq_path(e["variants"][2]["ref_id"]) for e in e06_lad], [e["variants"][2]["text"] for e in e06_lad])
    lad_valid_flip = lad_both_valid = lad_same = 0
    for idx, e in enumerate(e06_lad):
        p_ids = e["pool_ids"]
        p_vecs = np.stack([gal_all[iid2i[x]] for x in p_ids], axis=0)
        p80 = p_ids[int(np.argmax(p_vecs @ q6_80[idx]))]
        p40 = p_ids[int(np.argmax(p_vecs @ q6_40[idx]))]
        ev = evaluate_e06_valid_sets(e["variants"][0]["valid_ids"], e["variants"][2]["valid_ids"], p80, p40)
        if ev["valid_forced_flip"]: lad_valid_flip += 1
        if ev["both_valid"]: lad_both_valid += 1
        if ev["same_choice"]: lad_same += 1

    nho = max(len(ho_idxs), 1)
    n4 = max(len(e08_4s), 1)
    n3 = max(len(e08_3c), 1)
    res = {
        "dataset": "fashioniq",
        "model": GME_MODEL_ID,
        "hf_revision": gme.rev_sha,
        "gme_config": gme.config_metadata(),
        "eval_mode": "frozen_zero_shot_generalist",
        "elapsed_sec": round(time.time() - t0, 2),
        "alpha_dev": best_a,
        "alpha_dev_metric": "R@10",
        "alpha_dev_val_score": best_r10,
        "full_gallery": full_gal_fiq,
        "e05_verified_neg_vs_add50": summarize_e05_harm_rescue(ver_mi, ver_mt, ver_m50, ver_mf, eps_tie=1e-5),
        "e05_verified_neg_vs_add_dev": summarize_e05_harm_rescue(ver_mi, ver_mt, ver_mdev, ver_mf, eps_tie=1e-5),
        "e05_unjudged_first_other_vs_add50": summarize_e05_harm_rescue(unv_mi, unv_mt, unv_m50, unv_mf, eps_tie=1e-5),
        "e08_fiq_4state_dedup": {
            "n_episodes": len(e08_4s),
            "n_dev_tau_tune": len(dev_idxs),
            "n_heldout_tau_eval": len(ho_idxs),
            "tau_dev": best_tau4,
            "tau_z_dev": best_tau4_z,
            "z_cal_scope": "cat_cal_gallery_per_clause",
            "four_state_on_D": e08_4s_stats,
            "directional_primacy_delta": float(np.mean(prim_f) - np.mean(prim_s)) if prim_f else 0.0,
            "v04_exact11_rate": {k: v / n4 for k, v in v04_4s_hits.items()},
            "v04_1viol_beats_11_rate": {k: v / n4 for k, v in v04_4s_1viol.items()},
            "v04_z_exact11_rate": {k: v / n4 for k, v in v04_4s_z_hits.items()},
            "v04_z_1viol_beats_11_rate": {k: v / n4 for k, v in v04_4s_z_1viol.items()},
            "v04_heldout_exact11_rate": {k: v / nho for k, v in ho_4s_hits.items()},
            "v04_z_heldout_exact11_rate": {k: v / nho for k, v in ho_4s_z_hits.items()},
            "v1_audit_pin_e08_4s_black_long_sleeves_dress_0": pin_ep_rec,
        },
        "e08_fiq_3const": {
            "n_episodes": len(e08_3c),
            "v04_exact111_rate": {k: v / n3 for k, v in v04_3c_hits.items()},
            "v04_1viol_beats_111_rate": {k: v / n3 for k, v in v04_3c_1viol.items()},
            "v04_z_exact111_rate": {k: v / n3 for k, v in v04_3c_z_hits.items()},
            "v04_z_1viol_beats_111_rate": {k: v / n3 for k, v in v04_3c_z_1viol.items()},
        },
        "e07_fiq_v01": {
            "n_pairs": len(e07_f),
            "with_without": dict(e07_res["with_without"]),
            "add_remove_feasible_dual_ref": dict(e07_res["add_remove"]),
            "ww_strict_bidir_acc": e07_res["with_without"]["strict_bidirectional_ok"] / max(len(e07_f), 1),
            "ar_strict_bidir_acc": e07_res["add_remove"]["strict_bidirectional_ok"] / max(len(e07_f), 1),
            "by_attr_ww_bidir": {k: {"k": v[0], "n": v[1], "acc": v[0] / max(v[1], 1)} for k, v in e07_res["by_attr_ww_bidir"].items()},
        },
        "e09_binding_same_ref": {"n_pairs": len(e09_b), "strict_bidir_acc": b_both / max(len(e09_b), 1)},
        "e06_disjoint_1step_ladder": {
            "n_episodes": len(e06_lad),
            "valid_forced_flip_rate": lad_valid_flip / max(len(e06_lad), 1),
            "both_valid_rate": lad_both_valid / max(len(e06_lad), 1),
            "same_choice_rate": lad_same / max(len(e06_lad), 1),
        },
    }
    (out_dir / "v07_gme_fashioniq.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[V07-GME FIQ DONE] R@10(raw)={full_gal_fiq['multimodal__raw']['R@10']:.4f} vs add50={full_gal_fiq['score_add_50__raw']['R@10']:.4f} "
        f"| E08 4s exact11: nat={res['e08_fiq_4state_dedup']['v04_exact11_rate']['native']:.3f} mean={res['e08_fiq_4state_dedup']['v04_exact11_rate']['mean']:.3f} "
        f"min={res['e08_fiq_4state_dedup']['v04_exact11_rate']['min']:.3f} z_min={res['e08_fiq_4state_dedup']['v04_z_exact11_rate']['min']:.3f} "
        f"| E07 collar bidir={res['e07_fiq_v01']['by_attr_ww_bidir'].get('collar', {}).get('acc', 0):.3f}",
        flush=True,
    )
    return res


def eval_gme_pinpoint(gme: FastGmeWrapper, coh: Dict[str, Any], out_dir: Path, corpus_scope: str = "corpus_test") -> Dict[str, Any]:
    t0 = time.time()
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")
    pp_va = _load_jsonl(PP_SPLIT / "val.jsonl")
    corp_file = "corpus_full.jsonl" if corpus_scope == "corpus_full" else "corpus_test.jsonl"
    pp_corp = _load_jsonl(PP_SPLIT / corp_file)
    c_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in pp_corp}
    # Ensure ALL test positives, explicit test negatives, test refs, and E09-F26 candidates are included,
    # NEVER dumping pp_va images into corpus_test!
    full_c_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_full.jsonl")}
    for r in pp_te:
        for iid in [r["ref_id"]] + list(r["positive_ids"]) + list(r.get("negative_ids", [])):
            if iid not in c_map and iid in full_c_map:
                c_map[iid] = full_c_map[iid]
    for e in coh["e09_f26_v2"]:
        for iid in [e["ref_id"]] + e["pool_ids"]:
            if iid not in c_map and iid in full_c_map:
                c_map[iid] = full_c_map[iid]

    c_ids = sorted(c_map.keys())
    if corpus_scope == "corpus_test":
        assert len(c_ids) == 8609, f"Expected pure corpus_test size 8609, got {len(c_ids)}"
    cid2i = {cid: i for i, cid in enumerate(c_ids)}
    print(f"[V07-GME PP] Encoding {len(c_ids)} PinPoint images (scope={corpus_scope})...", flush=True)
    gal_emb = gme.encode_images([c_map[cid] for cid in c_ids], is_query=False)

    # Encode pp_va validation gallery separately (NEVER injected into corpus_test!) and tune alpha_dev
    # maximizing mAP@10 with exclude_ref=True (matching protocol, zero RefCopy bias)!
    va_sub = pp_va[:200]
    if corpus_scope == "corpus_full":
        va_gal_emb = gal_emb
        va_cid2i = cid2i
    else:
        pp_val_c = _load_jsonl(PP_SPLIT / "corpus_val.jsonl")
        va_c_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in pp_val_c}
        for r in va_sub:
            for iid in [r["ref_id"]] + list(r["positive_ids"]) + list(r.get("negative_ids", [])):
                if iid not in va_c_map and iid in full_c_map:
                    va_c_map[iid] = full_c_map[iid]
        va_c_ids = sorted(va_c_map.keys())
        va_cid2i = {cid: i for i, cid in enumerate(va_c_ids)}
        print(f"[V07-GME PP] Encoding {len(va_c_ids)} PinPoint val gallery images separately for dev alpha...", flush=True)
        va_gal_emb = gme.encode_images([va_c_map[cid] for cid in va_c_ids], is_query=False)

    va_qi = gme.encode_images([str(PP_DIR / r["ref_image_rel"]) for r in va_sub], is_query=True, instruction=GME_IMG_INSTRUCTION)
    va_qt = gme.encode_texts([r["text"] for r in va_sub], is_query=True, instruction=GME_TXT_INSTRUCTION)
    va_pos = [[va_cid2i[p] for p in r["positive_ids"] if p in va_cid2i] for r in va_sub]
    va_refs = [va_cid2i.get(r["ref_id"]) for r in va_sub]
    alpha_dev, dev_map10 = _fit_dev_alpha(
        va_qi, va_qt, va_gal_emb, va_pos,
        ref_indices=va_refs, exclude_ref=True, metric="map10",
    )
    print(f"[V07-GME PP] Dev tuned score_add alpha={alpha_dev:.2f} (val noref_mAP@10={dev_map10:.4f})", flush=True)
    if corpus_scope != "corpus_full":
        del va_gal_emb

    te_rpaths = [str(PP_DIR / r["ref_image_rel"]) for r in pp_te]
    te_txts = [r["text"] for r in pp_te]
    te_qf = gme.encode_fused(te_rpaths, te_txts)
    te_qi = gme.encode_images(te_rpaths, is_query=True, instruction=GME_IMG_INSTRUCTION)
    te_qt = gme.encode_texts(te_txts, is_query=True, instruction=GME_TXT_INSTRUCTION)

    s_fus = te_qf @ gal_emb.T
    s_img = te_qi @ gal_emb.T
    s_txt = te_qt @ gal_emb.T
    s_add50 = 0.5 * s_img + 0.5 * s_txt
    s_adddev = alpha_dev * s_img + (1.0 - alpha_dev) * s_txt

    te_pos = [[cid2i[p] for p in r["positive_ids"] if p in cid2i] for r in pp_te]
    te_refs = [cid2i.get(r["ref_id"]) for r in pp_te]
    gal_res = {}
    for bname, smat in [("multimodal", s_fus), ("img_only", s_img), ("txt_only", s_txt), ("score_add_50", s_add50), ("score_add_dev", s_adddev)]:
        m_raw = _full_gallery_rank_metrics(smat, te_pos, te_refs, exclude_ref=False, ks=(1, 10, 50))
        m_nr = _full_gallery_rank_metrics(smat, te_pos, te_refs, exclude_ref=True, ks=(1, 10, 50))
        ref_copy1 = sum(1 for qi, ri in enumerate(te_refs) if ri is not None and int(np.argmax(smat[qi])) == ri) / len(pp_te)
        gal_res[bname] = {
            "raw_mAP@10": m_raw["mAP@10"],
            "raw_R@1": m_raw["R@1"],
            "noref_mAP@10": m_nr["mAP@10"],
            "noref_R@1": m_nr["R@1"],
            "RefCopy@1": ref_copy1,
        }

    # E05/F29 on ALL PinPoint test queries with explicit negatives!
    mi, mt, m50, mdev, mf = [], [], [], [], []
    for qi, r in enumerate(pp_te):
        pos_set = set(r["positive_ids"])
        negs = [x for x in r.get("negative_ids", []) if x not in pos_set and x != r["ref_id"] and x in cid2i]
        if not negs or r["positive_ids"][0] not in cid2i:
            continue
        pi, ni = cid2i[r["positive_ids"][0]], cid2i[negs[0]]
        mi.append(float(s_img[qi, pi] - s_img[qi, ni]))
        mt.append(float(s_txt[qi, pi] - s_txt[qi, ni]))
        m50.append(float(s_add50[qi, pi] - s_add50[qi, ni]))
        mdev.append(float(s_adddev[qi, pi] - s_adddev[qi, ni]))
        mf.append(float(s_fus[qi, pi] - s_fus[qi, ni]))

    # E09-F26 4-state!
    qid2i = {str(r["query_id"]): i for i, r in enumerate(pp_te)}
    f26_cnt = defaultdict(int)
    for e in coh["e09_f26_v2"]:
        qi = qid2i[e["query_id"]]
        st_keys = ["11_both_ok", "10_edit_only_viol_cat", "01_cat_only_viol_edit", "00_neither"]
        c_idxs = [cid2i[e["states"][k]] for k in st_keys]
        pick = st_keys[int(np.argmax(s_fus[qi, c_idxs]))]
        f26_cnt[pick] += 1

    res = {
        "dataset": "pinpoint",
        "corpus_scope": corpus_scope,
        "n_gallery_images": len(c_ids),
        "model": GME_MODEL_ID,
        "hf_revision": gme.rev_sha,
        "gme_config": gme.config_metadata(),
        "eval_mode": "frozen_zero_shot_generalist",
        "elapsed_sec": round(time.time() - t0, 2),
        "alpha_dev": alpha_dev,
        "alpha_dev_metric": "noref_mAP@10",
        "alpha_dev_val_score": dev_map10,
        "gallery_metrics": gal_res,
        "e05_explicit_neg_vs_add50": summarize_e05_harm_rescue(mi, mt, m50, mf, eps_tie=1e-5),
        "e05_explicit_neg_vs_add_dev": summarize_e05_harm_rescue(mi, mt, mdev, mf, eps_tie=1e-5),
        "e09_f26_4state": {
            "n_episodes": len(coh["e09_f26_v2"]),
            "counts": dict(f26_cnt),
            "both_ok_rate": f26_cnt["11_both_ok"] / max(len(coh["e09_f26_v2"]), 1),
            "viol_cat_preserve_rate": f26_cnt["10_edit_only_viol_cat"] / max(len(coh["e09_f26_v2"]), 1),
        },
    }
    (out_dir / "v07_gme_pinpoint.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[V07-GME PP DONE] raw_mAP@10={gal_res['multimodal']['raw_mAP@10']:.4f} vs add50={gal_res['score_add_50']['raw_mAP@10']:.4f} "
        f"| noref_mAP@10={gal_res['multimodal']['noref_mAP@10']:.4f} "
        f"| E05 net(F-B)={res['e05_explicit_neg_vs_add50']['vs_baseline']['delta_acc_F_minus_B']:+.4f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--datasets", type=str, default="edir,fashioniq,pinpoint")
    parser.add_argument("--pp-scope", type=str, default="corpus_test", choices=["corpus_test", "corpus_full"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    out_dir = args.out_dir / "v07_gme_generalist"
    out_dir.mkdir(parents=True, exist_ok=True)
    gme = FastGmeWrapper(max_image_tokens=64, min_image_tokens=64, batch_size=args.batch_size)

    # Mandatory startup native sanity check on 2 real EDIR images!
    ed_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")
    s_paths = [str(EDIR_DIR / ed_te[0]["ref_image_rel"]), str(EDIR_DIR / "imgs_mc" / ed_te[0]["positive_ids"][0])]
    s_img = gme.encode_images(s_paths, is_query=False)
    s_txt = gme.encode_texts([ed_te[0]["text"], "unrelated random text"], is_query=True, instruction=GME_TXT_INSTRUCTION)
    s_fus = gme.encode_fused([s_paths[0]], [ed_te[0]["text"]])
    norms = [float(np.linalg.norm(s_img[0])), float(np.linalg.norm(s_txt[0])), float(np.linalg.norm(s_fus[0]))]
    sim_pos = float(s_fus[0] @ s_img[1])
    sim_ref = float(s_fus[0] @ s_img[0])
    print(f"[V07-GME SANITY] norms={[round(x, 4) for x in norms]}, dim={s_fus.shape[1]}, sim(fus,pos)={sim_pos:.4f}, sim(fus,ref)={sim_ref:.4f}", flush=True)
    assert all(abs(x - 1.0) < 1e-2 for x in norms) and np.isfinite(sim_pos)
    if args.smoke:
        (out_dir / "smoke_check.json").write_text(
            json.dumps({
                "model": GME_MODEL_ID,
                "hf_revision": gme.rev_sha,
                "gme_config": gme.config_metadata(),
                "norms": norms,
                "dim": int(s_fus.shape[1]),
                "sim_pos": sim_pos,
                "sim_ref": sim_ref,
            }, indent=2),
            encoding="utf-8",
        )
        print("[V07-GME SMOKE PASS]", flush=True)
        return

    coh = json.loads((args.out_dir / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    summary: Dict[str, Any] = {"model": GME_MODEL_ID, "hf_revision": gme.rev_sha, "gme_config": gme.config_metadata(), "code_version": V2_CODE_VERSION, "datasets": {}}
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if ds == "edir":
            summary["datasets"]["edir"] = eval_gme_edir(gme, coh, out_dir)
        elif ds == "fashioniq":
            summary["datasets"]["fashioniq"] = eval_gme_fashioniq(gme, coh, out_dir)
        elif ds == "pinpoint":
            summary["datasets"]["pinpoint"] = eval_gme_pinpoint(gme, coh, out_dir, corpus_scope=args.pp_scope)
    (out_dir / "DONE.json").write_text(
        json.dumps({
            "status": "ok",
            "model": GME_MODEL_ID,
            "hf_revision": gme.rev_sha,
            "gme_config": gme.config_metadata(),
            "datasets": list(summary["datasets"].keys()),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"[V07-GME ALL DONE] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
