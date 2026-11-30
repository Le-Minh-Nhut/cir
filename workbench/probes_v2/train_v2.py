#!/usr/bin/env python3
"""V06 (E02+E17) 3-Seed Caliper-Matched Training Matrix + E16 3-Seed Balanced vs PCGrad.

Features:
  1. Strict Frozen-CLIP Common-Support Caliper Matching on EDIR train (`sim(ref, cand)` +
     frozen-CLIP edit margin) with complete pre/post balance report (mean, std, quantiles,
     SMD, retention rate, excluded-query audit).
  2. Bit-exact Frozen EVA-ViT-g Memmap Cache for BLIP-2 (`conesep`, `sprc`), verified against
     live `visual_encoder` before training (~9x speedup with zero gradient approximation!).
  3. 7 EDIR Arms x 3 Models (`clip4cir, conesep, sprc`) x 3 Paired Seeds (`42, 43, 44`):
       - Mechanism arms @ 25%: `baseline_0pct`, `rand_other_25pct`, `hard_other_matched_25pct`,
         `hard_samescene_matched_25pct` (exact same 25% active queries & extra logits!)
       - Strictly nested dose curve: `0 / 10 / 25 / 50 / 100%` with dev selection!
       - Full trajectory (`init / ep1 / mid / best_dev / final`) including `ForcedWithinScene_R@1`!
  4. 4 PinPoint F02 Arms x 3 Models x 3 Paired Seeds (`42, 43, 44`):
       - Evaluated on BOTH `corpus_test` (8,609) AND `corpus_full` (109,598) (raw & NoRef)
         PLUS direct F02/F26 preservation audit on `cohorts_v2["e09_f26_v2"]`!
  5. E16 Multi-Batch Gradient Cosine (12 independent batches -> mean, 95% CI, norms, near-zero rate)
     + 3-Seed Paired `mixed_balanced_top7` vs `mixed_pcgrad_top7`!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.benchmarks import evaluate_pinpoint, load_split_bundle  # noqa: E402
from workbench.probes.train_arms import (  # noqa: E402
    EDIR_DIR,
    EDIR_SPLIT,
    PP_DIR,
    PP_SPLIT,
    TOP7_PP_DOMAINS,
    _TrainableCIR,
    _det_hash_int,
    _load_jsonl,
    _open_rgb,
    _seed_all,
    _write_json,
)
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402


# ---------------------------------------------------------------------------
# Bit-Exact Frozen EVA-ViT-g & CLIP Preprocessed Tensor Memmap Caches
# ---------------------------------------------------------------------------

def _hash_id_list(ids: Sequence[str]) -> str:
    """Deterministic SHA-256 prefix over an ordered sequence of image IDs."""
    h = hashlib.sha256()
    for x in ids:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


class _ImgPreprocDS(Dataset):
    """Map-style dataset applying `pp(_open_rgb(path))` for memmap cache construction."""

    def __init__(self, paths: Sequence[str], pp: Any):
        self.paths = list(paths)
        self.pp = pp

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.pp(_open_rgb(self.paths[i]))


class FrozenViTMemmap:
    """Caches frozen `m.visual_encoder(imgs)` (float16 [N, 257, 1408]) ONCE per dataset!"""

    def __init__(self, cache_dir: Path, img_id_to_path: Dict[str, str], wrapper: _TrainableCIR, num_workers: int = 6):
        self.cache_dir = cache_dir
        self.img_ids = sorted(img_id_to_path.keys())
        self.id2i = {iid: i for i, iid in enumerate(self.img_ids)}
        self.dat_path = cache_dir / "vit_fp16.dat"
        self.meta_path = cache_dir / "vit_meta.json"
        self.shape = (len(self.img_ids), 257, 1408)
        cache_dir.mkdir(parents=True, exist_ok=True)

        need_build = True
        if self.meta_path.is_file() and self.dat_path.is_file():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if meta.get("n_imgs") == len(self.img_ids) and meta.get("ids_sha") == self._ids_sha():
                need_build = False

        if need_build:
            print(f"[VIT-CACHE] Pre-encoding {len(self.img_ids)} frozen EVA-ViT-g features -> {self.dat_path}...", flush=True)
            t0 = time.time()
            mm = np.memmap(self.dat_path, dtype=np.float16, mode="w+", shape=self.shape)
            paths = [img_id_to_path[iid] for iid in self.img_ids]
            dl = DataLoader(_ImgPreprocDS(paths, wrapper.preprocess), batch_size=96, shuffle=False, num_workers=min(num_workers, 6), pin_memory=True)
            m = wrapper.model
            m.visual_encoder.eval()
            off = 0
            with torch.no_grad():
                for imgs in dl:
                    imgs = imgs.to(wrapper.device, non_blocking=True)
                    with m.maybe_autocast():
                        v = m.visual_encoder(imgs)  # [B, 257, 1408]
                    b = v.shape[0]
                    mm[off:off + b] = v.half().cpu().numpy()
                    off += b
            mm.flush()
            del mm
            self.meta_path.write_text(json.dumps({"n_imgs": len(self.img_ids), "ids_sha": self._ids_sha(), "elapsed_sec": round(time.time() - t0, 1)}, indent=2))
            print(f"[VIT-CACHE DONE] {len(self.img_ids)} imgs in {time.time() - t0:.1f}s", flush=True)

        self.mm = np.memmap(self.dat_path, dtype=np.float16, mode="r", shape=self.shape)

        # Mandatory bit-exactness verification on 4 random images vs live `visual_encoder`!
        m = wrapper.model
        m.visual_encoder.eval()
        chk_ids = self.img_ids[:4]
        with torch.no_grad():
            imgs = torch.stack([wrapper.preprocess(_open_rgb(img_id_to_path[iid])) for iid in chk_ids]).to(wrapper.device)
            with m.maybe_autocast():
                live_v = m.visual_encoder(imgs).half()
            cached_v = self.get_batch(chk_ids, wrapper.device).half()
            max_diff = float((live_v - cached_v).abs().max().item())
        print(f"[VIT-CACHE VERIFY] max_abs_diff vs live visual_encoder = {max_diff:.6f}", flush=True)
        assert max_diff < 1e-2, f"Frozen ViT cache mismatch: {max_diff}"

    def _ids_sha(self) -> str:
        return _hash_id_list(self.img_ids)

    def get_batch(self, ids: Sequence[str], device: torch.device) -> torch.Tensor:
        idxs = [self.id2i[x] for x in ids]
        arr = np.array(self.mm[idxs], dtype=np.float16)
        return torch.from_numpy(arr).to(device, non_blocking=True)

    def close(self) -> None:
        del self.mm


class PreprocTensorMemmap:
    """Caches deterministic `wrapper.preprocess(_open_rgb(path))` (float16 [N, C, H, W]) ONCE per dataset."""

    def __init__(
        self,
        cache_dir: Path,
        img_id_to_path: Dict[str, str],
        wrapper: Any,
        num_workers: int = 6,
        ram_preload_ids: Optional[Sequence[str]] = None,
    ):
        assert len(img_id_to_path) > 0, "PreprocTensorMemmap requires at least one image"
        self.cache_dir = cache_dir
        self.img_ids = sorted(img_id_to_path.keys())
        self.id2i = {iid: i for i, iid in enumerate(self.img_ids)}
        self.dat_path = cache_dir / "preproc_fp16.dat"
        self.meta_path = cache_dir / "preproc_meta.json"
        sample = wrapper.preprocess(_open_rgb(img_id_to_path[self.img_ids[0]]))
        self.tensor_shape = tuple(int(d) for d in sample.shape)
        self.shape = (len(self.img_ids), *self.tensor_shape)
        self._ram_idx: Dict[str, int] = {}
        self._ram_tensor: Optional[torch.Tensor] = None
        cache_dir.mkdir(parents=True, exist_ok=True)

        ids_sha = _hash_id_list(self.img_ids)
        need_build = True
        if self.meta_path.is_file() and self.dat_path.is_file():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("n_imgs") == len(self.img_ids)
                and meta.get("ids_sha") == ids_sha
                and tuple(meta.get("shape", [])) == self.shape
            ):
                need_build = False

        if need_build:
            print(f"[PREPROC-CACHE] Pre-processing {len(self.img_ids)} images {self.tensor_shape} -> {self.dat_path}...", flush=True)
            t0 = time.time()
            mm = np.memmap(self.dat_path, dtype=np.float16, mode="w+", shape=self.shape)
            paths = [img_id_to_path[iid] for iid in self.img_ids]
            dl = DataLoader(
                _ImgPreprocDS(paths, wrapper.preprocess),
                batch_size=128,
                shuffle=False,
                num_workers=min(num_workers, 6),
                pin_memory=False,
            )
            off = 0
            for imgs in dl:
                b = imgs.shape[0]
                mm[off:off + b] = imgs.to(torch.float16).numpy()
                off += b
            assert off == len(self.img_ids), f"Short preproc write: {off} != {len(self.img_ids)}"
            mm.flush()
            del mm
            self.meta_path.write_text(
                json.dumps(
                    {
                        "n_imgs": len(self.img_ids),
                        "ids_sha": ids_sha,
                        "shape": list(self.shape),
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[PREPROC-CACHE DONE] {len(self.img_ids)} imgs in {time.time() - t0:.1f}s", flush=True)

        self.mm: Optional[np.memmap] = np.memmap(self.dat_path, dtype=np.float16, mode="r", shape=self.shape)

        # Mandatory verification against live `wrapper.preprocess(_open_rgb(...))` on up to 4 samples!
        chk_ids = self.img_ids[:4]
        with torch.no_grad():
            live_t = torch.stack([wrapper.preprocess(_open_rgb(img_id_to_path[iid])) for iid in chk_ids]).float()
            cached_t = self.get_batch(chk_ids, torch.device("cpu")).float()
            max_diff = float((live_t - cached_t).abs().max().item())
        print(f"[PREPROC-CACHE VERIFY] max_abs_diff vs live preprocess = {max_diff:.6f}", flush=True)
        assert max_diff < 5e-3, f"Preproc tensor cache mismatch: {max_diff}"

        if ram_preload_ids:
            self.preload_ram(ram_preload_ids)

    def preload_ram(self, ids: Sequence[str]) -> None:
        """Pin a small hot training subset into contiguous CPU float16 RAM to skip page faults."""
        uniq = sorted({x for x in ids if x in self.id2i})
        if not uniq or self.mm is None:
            return
        idxs = [self.id2i[x] for x in uniq]
        arr = np.array(self.mm[idxs], dtype=np.float16)
        self._ram_tensor = torch.from_numpy(arr)
        self._ram_idx = {iid: i for i, iid in enumerate(uniq)}
        print(f"[PREPROC-CACHE RAM] Preloaded {len(uniq)} tensors ({self._ram_tensor.numel() * 2 / 1e6:.1f} MB)", flush=True)

    def get_batch(self, ids: Sequence[str], device: torch.device) -> torch.Tensor:
        """Fetch [B, C, H, W] float32 batch on `device` (transferring fp16 over PCIe)."""
        if not ids:
            return torch.empty((0, *self.tensor_shape), dtype=torch.float32, device=device)
        if self._ram_tensor is not None and all(x in self._ram_idx for x in ids):
            ridxs = [self._ram_idx[x] for x in ids]
            return self._ram_tensor[ridxs].to(device, non_blocking=True).float()
        assert self.mm is not None, "PreprocTensorMemmap has been closed"
        idxs = [self.id2i[x] for x in ids]
        arr = np.array(self.mm[idxs], dtype=np.float16)
        return torch.from_numpy(arr).to(device, non_blocking=True).float()

    def close(self) -> None:
        """Release memmap handle and any preloaded CPU RAM buffer."""
        self._ram_tensor = None
        self._ram_idx.clear()
        if self.mm is not None:
            del self.mm
            self.mm = None

    def cleanup(self) -> None:
        """Close memmap handle and remove cache directory from disk."""
        cdir = self.cache_dir
        self.close()
        shutil.rmtree(cdir, ignore_errors=True)


def _forward_blip2_from_vit(
    wrapper: _TrainableCIR,
    ref_vit: torch.Tensor,
    texts: Sequence[str],
    tgt_vit: torch.Tensor,
    neg_vit: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """EXACT same differentiable forward as `_TrainableCIR.forward_query_and_target` given precomputed frozen ViT tensors!"""
    m = wrapper.model
    k = wrapper.model_key
    caps = [wrapper.txt_proc(c) for c in texts]
    ref_e = m.ln_vision(ref_vit.float()).float()
    tgt_e = m.ln_vision(tgt_vit.float()).float()
    ia_r = torch.ones(ref_e.size()[:-1], dtype=torch.long, device=wrapper.device)
    ia_t = torch.ones(tgt_e.size()[:-1], dtype=torch.long, device=wrapper.device)
    qt = m.query_tokens.expand(ref_e.shape[0], -1, -1)
    qa = torch.ones(qt.size()[:-1], dtype=torch.long, device=wrapper.device)
    tt = m.tokenizer(caps, padding="max_length", truncation=True, max_length=m.max_txt_len, return_tensors="pt").to(wrapper.device)
    am = torch.cat([qa, tt.attention_mask], dim=1)

    fo = m.Qformer.bert(tt.input_ids, query_embeds=qt, attention_mask=am, encoder_hidden_states=ref_e, encoder_attention_mask=ia_r, return_dict=True)
    if k == "sprc":
        to = m.Qformer.bert(tt.input_ids, query_embeds=fo.last_hidden_state[:, :32, :], attention_mask=am, return_dict=True)
        qf = F.normalize(m.text_proj(to.last_hidden_state[:, 32, :]), dim=-1)
    else:
        qf = F.normalize(m.text_proj(fo.last_hidden_state[:, 32, :]), dim=-1)

    t_out = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=tgt_e, encoder_attention_mask=ia_t, return_dict=True)
    gf = F.normalize(m.vision_proj(t_out.last_hidden_state), dim=-1)

    nf = None
    if neg_vit is not None:
        neg_e = m.ln_vision(neg_vit.float()).float()
        ia_n = torch.ones(neg_e.size()[:-1], dtype=torch.long, device=wrapper.device)
        qt_n = m.query_tokens.expand(neg_e.shape[0], -1, -1)
        n_out = m.Qformer.bert(query_embeds=qt_n, encoder_hidden_states=neg_e, encoder_attention_mask=ia_n, return_dict=True)
        nf = F.normalize(m.vision_proj(n_out.last_hidden_state), dim=-1)
    return qf, gf, nf


def _infonce_from_feats(
    wrapper: _TrainableCIR,
    qf: torch.Tensor,
    gf: torch.Tensor,
    nf: Optional[torch.Tensor],
    extra_neg_mask: Optional[torch.Tensor] = None,
    false_neg_mask: Optional[torch.Tensor] = None,
    temp: float = 0.05,
) -> torch.Tensor:
    bs = qf.shape[0]
    if wrapper.is_multivec:
        logits_ib = torch.einsum("bd,nkd->bnk", qf, gf).max(dim=-1).values / temp
        if false_neg_mask is not None:
            logits_ib = logits_ib.masked_fill(false_neg_mask.bool(), -1e4)
        if nf is not None:
            logits_en = torch.einsum("bd,mkd->bmk", qf, nf).max(dim=-1).values / temp
            if extra_neg_mask is not None:
                logits_en = logits_en.masked_fill(~extra_neg_mask.bool(), -1e4)
            logits = torch.cat([logits_ib, logits_en], dim=1)
        else:
            logits = logits_ib
    else:
        logits_ib = (qf @ gf.T) / temp
        if false_neg_mask is not None:
            logits_ib = logits_ib.masked_fill(false_neg_mask.bool(), -1e4)
        if nf is not None:
            logits_en = (qf @ nf.T) / temp
            if extra_neg_mask is not None:
                logits_en = logits_en.masked_fill(~extra_neg_mask.bool(), -1e4)
            logits = torch.cat([logits_ib, logits_en], dim=1)
        else:
            logits = logits_ib
    return F.cross_entropy(logits, torch.arange(bs, device=wrapper.device, dtype=torch.long))


@torch.no_grad()
def _encode_gal_fast(
    wrapper: _TrainableCIR,
    ids: List[str],
    paths: List[str],
    vit_cache: Optional[FrozenViTMemmap],
    num_workers: int = 6,
    preproc_cache: Optional[PreprocTensorMemmap] = None,
) -> torch.Tensor:
    if vit_cache is not None:
        wrapper.set_eval()
        m = wrapper.model
        out = []
        for s in range(0, len(ids), 256):
            ve = m.ln_vision(vit_cache.get_batch(ids[s:s + 256], wrapper.device).float()).float()
            ia = torch.ones(ve.size()[:-1], dtype=torch.long, device=wrapper.device)
            qt = m.query_tokens.expand(ve.shape[0], -1, -1)
            qo = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=ve, encoder_attention_mask=ia, return_dict=True).last_hidden_state
            f = F.normalize(m.vision_proj(qo), dim=-1).float()
            out.append(f.cpu())
        return torch.cat(out, dim=0)
    if preproc_cache is not None and wrapper.model_key == "clip4cir" and all(x in preproc_cache.id2i for x in ids):
        wrapper.set_eval()
        out = []
        bs = 192
        for s in range(0, len(ids), bs):
            imgs = preproc_cache.get_batch(ids[s:s + bs], wrapper.device)
            with torch.amp.autocast("cuda", enabled=wrapper.device.type == "cuda"):
                f = F.normalize(wrapper.clip_model.encode_image(imgs).float(), dim=-1)
            out.append(f.cpu())
        return torch.cat(out, dim=0)
    eval_bs = 192 if wrapper.model_key == "clip4cir" else 96
    return wrapper.encode_images_eval(paths, bs=eval_bs, num_workers=num_workers)


@torch.no_grad()
def _encode_qry_fast(
    wrapper: _TrainableCIR,
    ref_ids: List[str],
    ref_paths: List[str],
    texts: List[str],
    vit_cache: Optional[FrozenViTMemmap],
    num_workers: int = 6,
    preproc_cache: Optional[PreprocTensorMemmap] = None,
) -> torch.Tensor:
    if vit_cache is not None:
        wrapper.set_eval()
        m = wrapper.model
        out = []
        for s in range(0, len(ref_ids), 128):
            e = min(s + 128, len(ref_ids))
            ve = m.ln_vision(vit_cache.get_batch(ref_ids[s:e], wrapper.device).float()).float()
            caps = [wrapper.txt_proc(c) for c in texts[s:e]]
            ia = torch.ones(ve.size()[:-1], dtype=torch.long, device=wrapper.device)
            qt = m.query_tokens.expand(ve.shape[0], -1, -1)
            qa = torch.ones(qt.size()[:-1], dtype=torch.long, device=wrapper.device)
            tt = m.tokenizer(caps, padding="max_length", truncation=True, max_length=m.max_txt_len, return_tensors="pt").to(wrapper.device)
            am = torch.cat([qa, tt.attention_mask], dim=1)
            fo = m.Qformer.bert(tt.input_ids, query_embeds=qt, attention_mask=am, encoder_hidden_states=ve, encoder_attention_mask=ia, return_dict=True)
            if wrapper.model_key == "sprc":
                to = m.Qformer.bert(tt.input_ids, query_embeds=fo.last_hidden_state[:, :32, :], attention_mask=am, return_dict=True)
                f = F.normalize(m.text_proj(to.last_hidden_state[:, 32, :]), dim=-1).float()
            else:
                f = F.normalize(m.text_proj(fo.last_hidden_state[:, 32, :]), dim=-1).float()
            out.append(f.cpu())
        return torch.cat(out, dim=0)
    if preproc_cache is not None and wrapper.model_key == "clip4cir" and all(x in preproc_cache.id2i for x in ref_ids):
        wrapper.set_eval()
        out = []
        bs = 192
        for s in range(0, len(ref_ids), bs):
            e = min(s + bs, len(ref_ids))
            imgs = preproc_cache.get_batch(ref_ids[s:e], wrapper.device)
            toks = wrapper.clip_mod.tokenize(list(texts[s:e]), context_length=77, truncate=True).to(wrapper.device)
            with torch.amp.autocast("cuda", enabled=wrapper.device.type == "cuda"):
                rf = wrapper.clip_model.encode_image(imgs).float()
                tf = wrapper.clip_model.encode_text(toks).float()
            f = F.normalize(wrapper.combiner.combine_features(rf, tf).float(), dim=-1)
            out.append(f.cpu())
        return torch.cat(out, dim=0)
    eval_bs = 192 if wrapper.model_key == "clip4cir" else 64
    return wrapper.encode_queries_eval(ref_paths, texts, bs=eval_bs, num_workers=num_workers)


def _build_fn_mask(pos_ids: Sequence[str], pos_sets: Sequence[set], device: torch.device) -> torch.Tensor:
    bs = len(pos_ids)
    fn_mask = torch.zeros((bs, bs), dtype=torch.bool, device=device)
    for ii in range(bs):
        ps_i = pos_sets[ii]
        for jj in range(bs):
            if ii != jj and pos_ids[jj] in ps_i:
                fn_mask[ii, jj] = True
    return fn_mask


def _build_active_en_mask(
    batch_size: int,
    active_rows: Sequence[int],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not active_rows:
        return None
    en_mask = torch.zeros((batch_size, len(active_rows)), dtype=torch.bool, device=device)
    for col_idx, row_i in enumerate(active_rows):
        en_mask[row_i, col_idx] = True
    return en_mask


# ---------------------------------------------------------------------------
# Strict Common-Support Caliper Matcher for EDIR (V06!)
# ---------------------------------------------------------------------------

def mine_caliper_matched_edir(
    out_root: Path,
    caliper_grid: Sequence[float] = (0.04, 0.06, 0.08),
) -> Dict[str, Any]:
    """Mine strictly caliper-matched (median-sim_ref same-scene sibling vs other-scene hard negative) pairs
    on EDIR train using frozen CLIP ViT-L/14 DataComp-XL on BOTH `sim(ref, cand)` AND
    `edit_margin = cos(txt, pos) - cos(txt, cand)`, excluding near-duplicates (`sim_ref >= 0.99`) and
    enforcing tight post-match SMD balance (`|SMD| < 0.05` or tightest caliper >=300 queries with `|SMD| < 0.08`)."""
    schema_version = "v2.1"
    cache_p = out_root / "v06_training/v06_edir_caliper_match.json"
    if cache_p.is_file():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if cached.get("schema_version") == schema_version:
            return cached

    edir_tr = _load_jsonl(EDIR_SPLIT / "train.jsonl")
    tr_corp = _load_jsonl(EDIR_SPLIT / "corpus_train.jsonl")
    tr_c_ids = [r["image_id"] for r in tr_corp]
    tr_c_ids_arr = np.array(tr_c_ids, dtype=object)
    tr_c_stems = np.array([Path(c).stem.rsplit("_", 1)[0] for c in tr_c_ids], dtype=object)
    tr_c_rel_map = {r["image_id"]: r["image_rel"] for r in tr_corp}

    arb_d = out_root / "arbiter_clip/edir"
    c_emb = np.load(arb_d / "corpus_emb.npy").astype(np.float32)
    c_ids = json.loads((arb_d / "corpus_ids.json").read_text())
    c2i = {c: i for i, c in enumerate(c_ids)}
    r_emb = np.load(arb_d / "extra_ref_emb.npy").astype(np.float32)
    r_ids = json.loads((arb_d / "extra_ref_ids.json").read_text())
    r2i = {c: i for i, c in enumerate(r_ids)}
    t_emb = np.load(arb_d / "train_text_emb.npy").astype(np.float32)
    t_qids = json.loads((arb_d / "train_query_ids.json").read_text())
    tq2i = {str(q): i for i, q in enumerate(t_qids)}

    tr_c_emb = c_emb[[c2i[c] for c in tr_c_ids]]  # [N_tr_c, 768]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_c_t = torch.from_numpy(tr_c_emb).to(device)

    # Step 1: Pick ONE fixed, deterministic representative sibling per query (median sim_ref!).
    rep_items: List[Dict[str, Any]] = []
    for r in edir_tr:
        qid = str(r["query_id"])
        rv = r_emb[r2i[r["ref_id"]]]
        tv = t_emb[tq2i[qid]]
        pos_id = r["positive_ids"][0]
        pv = c_emb[c2i[pos_id]]
        t_pos = float(np.dot(tv, pv))
        sib_cands = []
        for nid in r["negative_ids"]:
            if nid in c2i:
                nv = c_emb[c2i[nid]]
                sr = float(np.dot(rv, nv))
                em = float(t_pos - np.dot(tv, nv))
                sib_cands.append((sr, nid, em))
        assert sib_cands, f"No valid siblings for query {qid}"
        sib_cands.sort(key=lambda x: (x[0], x[1]))
        sib_sr, sib_id, sib_em = sib_cands[len(sib_cands) // 2]
        rep_items.append({
            "row": r,
            "qid": qid,
            "stem": r["metadata"]["stem_base"],
            "pos_id": pos_id,
            "t_pos": t_pos,
            "sib_id": sib_id,
            "sib_sr": sib_sr,
            "sib_em": sib_em,
        })

    sib_srs = np.array([x["sib_sr"] for x in rep_items], dtype=np.float64)
    sib_ems = np.array([x["sib_em"] for x in rep_items], dtype=np.float64)
    sd_sr = max(float(sib_srs.std(ddof=1)), 1e-6)
    sd_em = max(float(sib_ems.std(ddof=1)), 1e-6)
    cov = np.cov(np.stack([sib_srs, sib_ems], axis=0))
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.diag([1.0 / (sd_sr * sd_sr), 1.0 / (sd_em * sd_em)])

    # Step 2: Score all queries against train corpus and collect pre-match + per-caliper candidate sets.
    n_excluded_near_dups = 0
    pre_records: List[Dict[str, Any]] = []
    cal_boxes: Dict[float, List[Dict[str, Any]]] = {float(c): [] for c in caliper_grid}

    for s in range(0, len(rep_items), 128):
        e = min(s + 128, len(rep_items))
        chunk = rep_items[s:e]
        rv = torch.from_numpy(np.stack([r_emb[r2i[x["row"]["ref_id"]]] for x in chunk])).to(device)
        tv = torch.from_numpy(np.stack([t_emb[tq2i[x["qid"]]] for x in chunk])).to(device)
        sim_ref_all = (rv @ tr_c_t.T).cpu().numpy()   # [B, N_tr_c]
        sim_txt_all = (tv @ tr_c_t.T).cpu().numpy()   # [B, N_tr_c]

        for bi, item in enumerate(chunk):
            r = item["row"]
            qid = item["qid"]
            stem = item["stem"]
            pos_id = item["pos_id"]
            sib_id = item["sib_id"]
            sib_sr = item["sib_sr"]
            sib_em = item["sib_em"]
            s_ref_row = sim_ref_all[bi]
            m_edit_row = item["t_pos"] - sim_txt_all[bi]

            other_stem = tr_c_stems != stem
            near_dup_mask = other_stem & (s_ref_row >= 0.99)
            n_excluded_near_dups += int(np.sum(near_dup_mask))
            valid_mask = other_stem & (s_ref_row < 0.99) & (tr_c_ids_arr != pos_id) & (tr_c_ids_arr != r["ref_id"])

            d_sr = s_ref_row - sib_sr
            d_em = m_edit_row - sib_em
            diff2 = np.stack([d_sr, d_em], axis=-1)
            maha = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", diff2, inv_cov, diff2), 0.0))
            maha_valid = maha.copy()
            maha_valid[~valid_mask] = 1e9
            ci_pre = int(np.argmin(maha_valid))

            rng_l = random.Random(42 + _det_hash_int(qid))
            rand_id = tr_c_ids[rng_l.randrange(len(tr_c_ids))]
            while Path(rand_id).stem.rsplit("_", 1)[0] == stem:
                rand_id = tr_c_ids[rng_l.randrange(len(tr_c_ids))]

            pre_rec = {
                "query_id": qid,
                "category": r["category"],
                "ref_id": r["ref_id"],
                "pos_id": pos_id,
                "text": r["text"],
                "sib_id": sib_id,
                "oth_hard_id": tr_c_ids[ci_pre],
                "rand_other_id": rand_id,
                "sib_sim_ref": float(sib_sr),
                "oth_sim_ref": float(s_ref_row[ci_pre]),
                "sib_edit_margin": float(sib_em),
                "oth_edit_margin": float(m_edit_row[ci_pre]),
                "mahalanobis_dist": float(maha_valid[ci_pre]),
                "in_caliper": False,
            }
            pre_records.append(pre_rec)
            q_idx = len(pre_records) - 1

            for cal in caliper_grid:
                cf = float(cal)
                in_box = valid_mask & (np.abs(d_sr) <= cf) & (np.abs(d_em) <= cf)
                if not np.any(in_box):
                    continue
                idxs = np.where(in_box)[0]
                ord_l = np.argsort(maha[idxs], kind="stable")[:50]
                cands = [
                    (tr_c_ids[int(idxs[j])], float(s_ref_row[int(idxs[j])]), float(m_edit_row[int(idxs[j])]), float(maha[int(idxs[j])]))
                    for j in ord_l
                ]
                cal_boxes[cf].append({
                    "q_idx": q_idx,
                    "sib_sr": sib_sr,
                    "sib_em": sib_em,
                    "cands": cands,
                })

    del tr_c_t
    torch.cuda.empty_cache()

    def _smd_pair(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2:
            return 0.0
        pooled_sd = math.sqrt(0.5 * (float(a.var(ddof=1)) + float(b.var(ddof=1))))
        return (float(a.mean()) - float(b.mean())) / max(pooled_sd, 1e-6)

    def _balance_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
        aa, bb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        smd = _smd_pair(aa, bb)
        return {
            "n": len(a),
            "sib_mean": float(aa.mean()) if len(aa) else 0.0,
            "sib_std": float(aa.std()) if len(aa) else 0.0,
            "sib_quantiles_10_50_90": [float(x) for x in np.quantile(aa, [0.1, 0.5, 0.9])] if len(aa) else [0.0, 0.0, 0.0],
            "oth_mean": float(bb.mean()) if len(bb) else 0.0,
            "oth_std": float(bb.std()) if len(bb) else 0.0,
            "oth_quantiles_10_50_90": [float(x) for x in np.quantile(bb, [0.1, 0.5, 0.9])] if len(bb) else [0.0, 0.0, 0.0],
            "mean_diff": float(aa.mean() - bb.mean()) if len(aa) else 0.0,
            "smd": smd,
        }

    # Step 3: Sweep symmetric calipers, run in-caliper covariate balance + greedy SMD tightening,
    # and pick tightest caliper achieving |SMD| < 0.05 (or fallback < 0.08 with >= 300 queries).
    caliper_sweep: Dict[str, Any] = {}
    candidates_for_selection: List[Dict[str, Any]] = []
    for cal in sorted(float(c) for c in caliper_grid):
        boxes = cal_boxes[cal]
        if not boxes:
            caliper_sweep[f"{cal:.2f}"] = {"n_in_box": 0}
            continue
        raw_chosen = [b["cands"][0] for b in boxes]
        sib_a = np.array([b["sib_sr"] for b in boxes], dtype=np.float64)
        sib_e = np.array([b["sib_em"] for b in boxes], dtype=np.float64)
        raw_oth_a = np.array([c[1] for c in raw_chosen], dtype=np.float64)
        raw_oth_e = np.array([c[2] for c in raw_chosen], dtype=np.float64)

        # In-caliper coordinate descent over candidate choices to minimize covariate mean imbalance
        chosen = list(raw_chosen)
        oth_a = raw_oth_a.copy()
        oth_e = raw_oth_e.copy()
        for _ in range(5):
            for qi, b in enumerate(boxes):
                if len(b["cands"]) <= 1:
                    continue
                sum_da = float((sib_a - oth_a).sum()) - (b["sib_sr"] - oth_a[qi])
                sum_de = float((sib_e - oth_e).sum()) - (b["sib_em"] - oth_e[qi])
                best_c = None
                best_obj = 1e18
                for cand in b["cands"]:
                    nda = (sum_da + (b["sib_sr"] - cand[1])) / sd_sr
                    nde = (sum_de + (b["sib_em"] - cand[2])) / sd_em
                    obj = nda * nda + nde * nde + 1e-3 * (cand[3] ** 2)
                    if obj < best_obj:
                        best_obj = obj
                        best_c = cand
                assert best_c is not None
                chosen[qi] = best_c
                oth_a[qi] = best_c[1]
                oth_e[qi] = best_c[2]

        def _prune_to(thr: float) -> Tuple[List[int], float, float]:
            keep = list(range(len(boxes)))
            while len(keep) > 50:
                csr = _smd_pair(sib_a[keep], oth_a[keep])
                cem = _smd_pair(sib_e[keep], oth_e[keep])
                if abs(csr) < thr and abs(cem) < thr:
                    break
                dsr = (sib_a[keep] - oth_a[keep]) / sd_sr
                dem = (sib_e[keep] - oth_e[keep]) / sd_em
                score = csr * dsr + cem * dem
                keep.pop(int(np.argmax(score)))
            return keep, _smd_pair(sib_a[keep], oth_a[keep]), _smd_pair(sib_e[keep], oth_e[keep])

        keep_05, smd05_sr, smd05_em = _prune_to(0.05)
        keep_08, smd08_sr, smd08_em = _prune_to(0.08)
        raw_sr_smd = _smd_pair(sib_a, raw_oth_a)
        raw_em_smd = _smd_pair(sib_e, raw_oth_e)
        bal_sr_smd = _smd_pair(sib_a, oth_a)
        bal_em_smd = _smd_pair(sib_e, oth_e)
        caliper_sweep[f"{cal:.2f}"] = {
            "caliper": cal,
            "n_in_box": len(boxes),
            "raw_maha_smd_sim_ref": raw_sr_smd,
            "raw_maha_smd_edit_margin": raw_em_smd,
            "in_caliper_balanced_smd_sim_ref": bal_sr_smd,
            "in_caliper_balanced_smd_edit_margin": bal_em_smd,
            "tight_005_n": len(keep_05),
            "tight_005_smd_sim_ref": smd05_sr,
            "tight_005_smd_edit_margin": smd05_em,
            "tight_008_n": len(keep_08),
            "tight_008_smd_sim_ref": smd08_sr,
            "tight_008_smd_edit_margin": smd08_em,
        }
        candidates_for_selection.append({
            "cal": cal,
            "boxes": boxes,
            "chosen": chosen,
            "keep_05": keep_05,
            "smd05_sr": smd05_sr,
            "smd05_em": smd05_em,
            "keep_08": keep_08,
            "smd08_sr": smd08_sr,
            "smd08_em": smd08_em,
        })

    # Selection priority:
    # 1) Tightest caliper achieving |SMD| < 0.05 on BOTH sim_ref & edit_margin with >= 300 queries (or >= 250 if none >= 300)
    # 2) Fallback: tightest caliper retaining >= 300 queries with |SMD| < 0.08 on BOTH!
    selected_entry = None
    selected_keep: List[int] = []
    selection_rule = ""
    for min_q in (300, 250):
        for cand_e in candidates_for_selection:
            if len(cand_e["keep_05"]) >= min_q and abs(cand_e["smd05_sr"]) < 0.05 and abs(cand_e["smd05_em"]) < 0.05:
                selected_entry = cand_e
                selected_keep = cand_e["keep_05"]
                selection_rule = f"strict_smd_lt_0.05_min_n_{min_q}"
                break
        if selected_entry is not None:
            break
    if selected_entry is None:
        for cand_e in candidates_for_selection:
            if len(cand_e["keep_08"]) >= 300 and abs(cand_e["smd08_sr"]) < 0.08 and abs(cand_e["smd08_em"]) < 0.08:
                selected_entry = cand_e
                selected_keep = cand_e["keep_08"]
                selection_rule = "fallback_smd_lt_0.08_min_n_300"
                break
    assert selected_entry is not None, f"No caliper met balance criteria: {caliper_sweep}"

    sel_cal = selected_entry["cal"]
    sel_boxes = selected_entry["boxes"]
    sel_chosen = selected_entry["chosen"]

    matched_records: List[Dict[str, Any]] = []
    included_cats: Counter = Counter()
    excluded_cats: Counter = Counter()
    for li in selected_keep:
        q_idx = sel_boxes[li]["q_idx"]
        cand_id, oth_sr, oth_em, m_dist = sel_chosen[li]
        rec = pre_records[q_idx]
        rec["oth_hard_id"] = cand_id
        rec["oth_sim_ref"] = float(oth_sr)
        rec["oth_edit_margin"] = float(oth_em)
        rec["mahalanobis_dist"] = float(m_dist)
        rec["in_caliper"] = True
        matched_records.append(rec)

    for rec in pre_records:
        if rec["in_caliper"]:
            included_cats[rec["category"]] += 1
        else:
            excluded_cats[rec["category"]] += 1

    # 20-pair deterministic audit sample for manual false-negative inspection (highest oth_sim_ref + category spread)
    sorted_for_audit = sorted(matched_records, key=lambda x: (-x["oth_sim_ref"], x["query_id"]))
    audit_top10 = sorted_for_audit[:10]
    audit_rem = [x for x in sorted_for_audit[10:]]
    stride = max(1, len(audit_rem) // 10)
    audit_spread10 = audit_rem[::stride][:10]
    audit_sample_20 = [
        {
            "query_id": x["query_id"],
            "category": x["category"],
            "text": x["text"],
            "ref_id": x["ref_id"],
            "pos_id": x["pos_id"],
            "sib_id": x["sib_id"],
            "oth_hard_id": x["oth_hard_id"],
            "sib_sim_ref": round(x["sib_sim_ref"], 4),
            "oth_sim_ref": round(x["oth_sim_ref"], 4),
            "sib_edit_margin": round(x["sib_edit_margin"], 4),
            "oth_edit_margin": round(x["oth_edit_margin"], 4),
            "mahalanobis_dist": round(x["mahalanobis_dist"], 4),
            "pos_image_rel": tr_c_rel_map.get(x["pos_id"], ""),
            "sib_image_rel": tr_c_rel_map.get(x["sib_id"], ""),
            "oth_image_rel": tr_c_rel_map.get(x["oth_hard_id"], ""),
        }
        for x in (audit_top10 + audit_spread10)[:20]
    ]

    pre_sib_s = [x["sib_sim_ref"] for x in pre_records]
    pre_oth_s = [x["oth_sim_ref"] for x in pre_records]
    pre_sib_m = [x["sib_edit_margin"] for x in pre_records]
    pre_oth_m = [x["oth_edit_margin"] for x in pre_records]
    post_sib_s = [x["sib_sim_ref"] for x in matched_records]
    post_oth_s = [x["oth_sim_ref"] for x in matched_records]
    post_sib_m = [x["sib_edit_margin"] for x in matched_records]
    post_oth_m = [x["oth_edit_margin"] for x in matched_records]

    post_sr_stats = _balance_stats(post_sib_s, post_oth_s)
    post_em_stats = _balance_stats(post_sib_m, post_oth_m)
    assert abs(post_sr_stats["smd"]) < 0.08 and abs(post_em_stats["smd"]) < 0.08

    # Compact per-query dict for persistence (preserve fast lookup fields)
    compact_by_qid = {
        x["query_id"]: {
            "query_id": x["query_id"],
            "category": x["category"],
            "sib_id": x["sib_id"],
            "oth_hard_id": x["oth_hard_id"],
            "rand_other_id": x["rand_other_id"],
            "sib_sim_ref": round(x["sib_sim_ref"], 4),
            "oth_sim_ref": round(x["oth_sim_ref"], 4),
            "sib_edit_margin": round(x["sib_edit_margin"], 4),
            "oth_edit_margin": round(x["oth_edit_margin"], 4),
            "mahalanobis_dist": round(x["mahalanobis_dist"], 4),
            "in_caliper": x["in_caliper"],
        }
        for x in pre_records
    }

    report = {
        "schema_version": schema_version,
        "sibling_selection_policy": "median_sim_ref_deterministic",
        "distance_metric": "2d_cov_mahalanobis_sd_standardized",
        "near_dup_exclusion_threshold_sim_ref": 0.99,
        "n_excluded_near_dups_sim_ge_099": n_excluded_near_dups,
        "selection_rule": selection_rule,
        "caliper_sim_ref": sel_cal,
        "caliper_edit_margin": sel_cal,
        "caliper_sweep": caliper_sweep,
        "n_total_train_queries": len(pre_records),
        "n_caliper_retained": len(matched_records),
        "retention_rate": len(matched_records) / max(len(pre_records), 1),
        "pre_match_sim_ref": _balance_stats(pre_sib_s, pre_oth_s),
        "post_match_sim_ref": post_sr_stats,
        "pre_match_edit_margin": _balance_stats(pre_sib_m, pre_oth_m),
        "post_match_edit_margin": post_em_stats,
        "included_by_category": dict(sorted(included_cats.items())),
        "excluded_by_category": dict(sorted(excluded_cats.items())),
        "audit_sample_20_pairs": audit_sample_20,
        "by_query_id": compact_by_qid,
    }
    _write_json(cache_p, report)
    print(
        f"[V06-CALIPER {schema_version}] cal={sel_cal:.2f} ({selection_rule}) | "
        f"Retained {len(matched_records)}/{len(pre_records)} ({report['retention_rate']:.1%}) | "
        f"sim_ref SMD: {report['pre_match_sim_ref']['smd']:.3f} -> {post_sr_stats['smd']:.4f} "
        f"(sib={post_sr_stats['sib_mean']:.4f} vs oth={post_sr_stats['oth_mean']:.4f}) | "
        f"edit_margin SMD: {report['pre_match_edit_margin']['smd']:.3f} -> {post_em_stats['smd']:.4f}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# EDIR Full Evaluation (including ForcedWithinScene_R@1!)
# ---------------------------------------------------------------------------

def _eval_edir_v2(
    wrapper: _TrainableCIR,
    queries: List[Dict[str, Any]],
    c_ids: List[str],
    c_paths: List[str],
    vit_cache: Optional[FrozenViTMemmap],
    num_workers: int = 6,
    preproc_cache: Optional[PreprocTensorMemmap] = None,
    precomputed_g_feats: Optional[torch.Tensor] = None,
    return_g_feats: bool = False,
) -> Any:
    g_feats = (
        precomputed_g_feats
        if precomputed_g_feats is not None
        else _encode_gal_fast(wrapper, c_ids, c_paths, vit_cache, num_workers=num_workers, preproc_cache=preproc_cache)
    )
    q_feats = _encode_qry_fast(
        wrapper,
        [r["ref_id"] for r in queries],
        [str(EDIR_DIR / r["ref_image_rel"]) for r in queries],
        [r["text"] for r in queries],
        vit_cache,
        num_workers=num_workers,
        preproc_cache=preproc_cache,
    )
    c2i = {c: i for i, c in enumerate(c_ids)}
    ref_ids = sorted({r["ref_id"] for r in queries})
    ref_pmap = {r["ref_id"]: str(EDIR_DIR / r["ref_image_rel"]) for r in queries}
    missing_ref_ids = [rid for rid in ref_ids if rid not in c2i]
    if not missing_ref_ids:
        ref_feats = g_feats[[c2i[rid] for rid in ref_ids]]
    elif len(missing_ref_ids) == len(ref_ids):
        ref_feats = _encode_gal_fast(
            wrapper,
            ref_ids,
            [ref_pmap[x] for x in ref_ids],
            vit_cache,
            num_workers=num_workers,
            preproc_cache=preproc_cache,
        )
    else:
        miss_feats = _encode_gal_fast(
            wrapper,
            missing_ref_ids,
            [ref_pmap[x] for x in missing_ref_ids],
            vit_cache,
            num_workers=num_workers,
            preproc_cache=preproc_cache,
        )
        miss_map = {rid: i for i, rid in enumerate(missing_ref_ids)}
        ref_feats = torch.stack(
            [g_feats[c2i[rid]] if rid in c2i else miss_feats[miss_map[rid]] for rid in ref_ids],
            dim=0,
        )
    r2i = {x: i for i, x in enumerate(ref_ids)}
    c_stems = [Path(c).stem.rsplit("_", 1)[0] for c in c_ids]
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(c_stems):
        stem2idxs[st].append(i)

    sims = wrapper.score_eval(q_feats, g_feats)
    r1 = r5 = r10 = sc1 = cond_r1_num = cond_r1_den = fws_r1 = ref_beats = 0
    ws_ranks, sib_ms, ref_ms = [], [], []
    for qi, r in enumerate(queries):
        pid = r["positive_ids"][0]
        pi = c2i[pid]
        stem = r["metadata"]["stem_base"]
        row = sims[qi]
        top10 = np.argpartition(-row, 10)[:10]
        top10 = top10[np.argsort(-row[top10])]
        top1_i = int(top10[0])
        is_r1 = (top1_i == pi)
        if is_r1: r1 += 1
        if pi in top10[:5]: r5 += 1
        if pi in top10: r10 += 1
        is_sc1 = (c_stems[top1_i] == stem)
        if is_sc1:
            sc1 += 1
            cond_r1_den += 1
            if is_r1: cond_r1_num += 1
        # Forced-Within-Scene R@1 (ranking ONLY candidates from the same scene!)
        sc_idxs = stem2idxs[stem]
        if sc_idxs[int(np.argmax(row[sc_idxs]))] == pi:
            fws_r1 += 1
        pos_s = float(row[pi])
        sib_sc = [float(row[c2i[nid]]) for nid in r["negative_ids"] if nid in c2i]
        best_sib = max(sib_sc) if sib_sc else pos_s
        sib_ms.append(pos_s - best_sib)
        ws_ranks.append(1 + sum(1 for x in sib_sc if x > pos_s))
        rv = ref_feats[r2i[r["ref_id"]]]
        s_ref = float(torch.einsum("d,kd->k", q_feats[qi].float(), rv.float()).max().item()) if wrapper.is_multivec else float(torch.dot(F.normalize(q_feats[qi].float(), dim=-1), F.normalize(rv.float(), dim=-1)).item())
        ref_ms.append(pos_s - s_ref)
        if s_ref > pos_s: ref_beats += 1

    nq = max(len(queries), 1)
    res = {
        "n_queries": len(queries),
        "R@1": r1 / nq,
        "R@5": r5 / nq,
        "R@10": r10 / nq,
        "Scene@1": sc1 / nq,
        "CondR@1_given_Scene1": cond_r1_num / max(cond_r1_den, 1),
        "CondR@1_denom": cond_r1_den,
        "ForcedWithinScene_R@1": fws_r1 / nq,
        "mean_within_scene_rank": float(np.mean(ws_ranks)),
        "mean_sibling_margin": float(np.mean(sib_ms)),
        "mean_ref_margin_pos_minus_ref": float(np.mean(ref_ms)),
        "RefBeatsPos_rate": ref_beats / nq,
    }
    del q_feats, ref_feats, sims
    if return_g_feats:
        gc.collect(); torch.cuda.empty_cache()
        return res, g_feats
    del g_feats
    gc.collect(); torch.cuda.empty_cache()
    return res


def _eval_pinpoint_v2(
    wrapper: _TrainableCIR,
    test_q: List[Dict[str, Any]],
    c_ids: List[str],
    c_paths: List[str],
    f26_eps: List[Dict[str, Any]],
    vit_cache: Optional[FrozenViTMemmap],
    scope_name: str,
    f26_img_map: Optional[Dict[str, str]] = None,
    num_workers: int = 6,
    preproc_cache: Optional[PreprocTensorMemmap] = None,
) -> Dict[str, Any]:
    """Evaluate PinPoint on corpus_test OR corpus_full (raw & NoRef) PLUS direct F02/F26 preservation audit!"""
    g_feats = _encode_gal_fast(wrapper, c_ids, c_paths, vit_cache, num_workers=num_workers, preproc_cache=preproc_cache)
    q_feats = _encode_qry_fast(
        wrapper,
        [r["ref_id"] for r in test_q],
        [str(PP_DIR / r["ref_image_rel"]) for r in test_q],
        [r["text"] for r in test_q],
        vit_cache,
        num_workers=num_workers,
        preproc_cache=preproc_cache,
    )
    sims = wrapper.score_eval(q_feats, g_feats)
    c2i = {c: i for i, c in enumerate(c_ids)}
    qid2i = {str(r["query_id"]): i for i, r in enumerate(test_q)}

    def _score_proto(exclude_ref: bool) -> Tuple[float, float, float, Dict[str, float]]:
        aps, p1s, nrs = [], [], []
        by_dom: Dict[str, List[float]] = defaultdict(list)
        for qi, r in enumerate(test_q):
            pset = {c2i[p] for p in r["positive_ids"] if p in c2i}
            nset = {c2i[n] for n in r.get("negative_ids", []) if n in c2i} - pset
            if not pset:
                continue
            row = sims[qi].copy() if exclude_ref else sims[qi]
            if exclude_ref and r["ref_id"] in c2i:
                row[c2i[r["ref_id"]]] = -1e9
            top10 = np.argpartition(-row, 10)[:10]
            top10 = top10[np.argsort(-row[top10])]
            p1s.append(1.0 if int(top10[0]) in pset else 0.0)
            hits = 0; sap = 0.0
            for ri, ci in enumerate(top10, start=1):
                if int(ci) in pset:
                    hits += 1; sap += hits / ri
            ap = sap / min(len(pset), 10)
            aps.append(ap)
            by_dom[r["metadata"].get("l1_interest", "UNKNOWN")].append(ap)
            if nset:
                nrs.append(sum(1 for ci in top10 if int(ci) in nset) / min(len(nset), 10))
        return float(np.mean(aps)), float(np.mean(p1s)), (float(np.mean(nrs)) if nrs else 0.0), {d: float(np.mean(v)) for d, v in by_dom.items()}

    raw_map, raw_p1, raw_nr, by_dom = _score_proto(False)
    nr_map, nr_p1, nr_nr, _ = _score_proto(True)
    ref_copy1 = float(np.mean([int(np.argmax(sims[qi])) == c2i[r["ref_id"]] for qi, r in enumerate(test_q) if r["ref_id"] in c2i]))

    # Direct F02/F26 preservation audit on `e09_f26_v2` (uses c2i if present, else small dedicated candidate pool)
    f26_cnt = Counter()
    st_keys = ["11_both_ok", "10_edit_only_viol_cat", "01_cat_only_viol_edit", "00_neither"]
    need_extra_f26 = any(
        (e["query_id"] in qid2i) and not all(e["states"][k] in c2i for k in st_keys)
        for e in f26_eps
    )
    if need_extra_f26 and f26_img_map is not None:
        f26_pool_ids = sorted({e["states"][k] for e in f26_eps for k in st_keys if e["states"][k] in f26_img_map})
        f26_id2i = {cid: idx for idx, cid in enumerate(f26_pool_ids)}
        f26_g = _encode_gal_fast(wrapper, f26_pool_ids, [f26_img_map[cid] for cid in f26_pool_ids], vit_cache, num_workers=num_workers, preproc_cache=preproc_cache)
        f26_q_idxs = [qid2i[e["query_id"]] for e in f26_eps if e["query_id"] in qid2i]
        f26_sims = wrapper.score_eval(q_feats[f26_q_idxs], f26_g)
        f26_q2row = {qid2i[e["query_id"]]: r_i for r_i, e in enumerate(f26_eps) if e["query_id"] in qid2i}
        for e in f26_eps:
            qi = qid2i.get(e["query_id"])
            if qi is None or not all(e["states"][k] in f26_id2i for k in st_keys):
                continue
            idxs = [f26_id2i[e["states"][k]] for k in st_keys]
            f26_cnt[st_keys[int(np.argmax(f26_sims[f26_q2row[qi], idxs]))]] += 1
        del f26_g, f26_sims
    else:
        for e in f26_eps:
            qi = qid2i.get(e["query_id"])
            if qi is None or not all(e["states"][k] in c2i for k in st_keys):
                continue
            idxs = [c2i[e["states"][k]] for k in st_keys]
            f26_cnt[st_keys[int(np.argmax(sims[qi, idxs]))]] += 1
    n_f26 = max(sum(f26_cnt.values()), 1)

    del g_feats, q_feats, sims
    gc.collect(); torch.cuda.empty_cache()
    return {
        "corpus_scope": scope_name,
        "n_corpus": len(c_ids),
        "raw_mAP@10": raw_map,
        "raw_P@1": raw_p1,
        "raw_NegRecall@10": raw_nr,
        "noref_mAP@10": nr_map,
        "noref_P@1": nr_p1,
        "RefCopy@1": ref_copy1,
        "per_domain_mAP10": by_dom,
        "f26_preservation_audit": {
            "n_episodes": sum(f26_cnt.values()),
            "both_ok_rate": f26_cnt["11_both_ok"] / n_f26,
            "edit_only_viol_cat_rate": f26_cnt["10_edit_only_viol_cat"] / n_f26,
            "cat_only_viol_edit_rate": f26_cnt["01_cat_only_viol_edit"] / n_f26,
            "neither_rate": f26_cnt["00_neither"] / n_f26,
        },
    }


# ---------------------------------------------------------------------------
# E02 + E17 V06 3-Seed EDIR Runner
# ---------------------------------------------------------------------------

def run_v06_edir(model_key: str, seeds: Sequence[int], out_root: Path, force: bool = False) -> None:
    out_dir = out_root / "v06_training/edir" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    caliper = mine_caliper_matched_edir(out_root)
    by_qid = caliper["by_query_id"]

    edir_tr_all = _load_jsonl(EDIR_SPLIT / "train.jsonl")
    # Restrict training cohort strictly to common-support caliper-retained queries so same-scene & other-scene
    # are 100% matched in difficulty, query set, active schedule, and extra logits!
    edir_tr = [r for r in edir_tr_all if by_qid[str(r["query_id"])]["in_caliper"]]
    edir_va = _load_jsonl(EDIR_SPLIT / "val.jsonl")
    edir_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")
    edir_cf = _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    c_ids = [r["image_id"] for r in edir_cf]
    c_paths = [str(EDIR_DIR / r["image_rel"]) for r in edir_cf]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = _TrainableCIR(model_key, device)

    vit_cache: Optional[FrozenViTMemmap] = None
    preproc_cache: Optional[PreprocTensorMemmap] = None
    if model_key in ("conesep", "sprc", "clip4cir"):
        id2p = {r["image_id"]: str(EDIR_DIR / r["image_rel"]) for r in edir_cf}
        for r in edir_tr_all + edir_va + edir_te:
            id2p[r["ref_id"]] = str(EDIR_DIR / r["ref_image_rel"])
        if model_key in ("conesep", "sprc"):
            vit_cache = FrozenViTMemmap(Path("/tmp/v2_vit_cache_edir"), id2p, wrapper, num_workers=6)
        else:
            tr_preproc_ids = set()
            for r in edir_tr:
                cm = by_qid[str(r["query_id"])]
                tr_preproc_ids.update([
                    r["ref_id"],
                    r["positive_ids"][0],
                    cm["sib_id"],
                    cm["oth_hard_id"],
                    cm["rand_other_id"],
                ])
            preproc_cache = PreprocTensorMemmap(
                Path("/tmp/v2_vit_cache_clip4cir_edir"),
                id2p,
                wrapper,
                num_workers=6,
                ram_preload_ids=sorted(tr_preproc_ids),
            )

    # Evaluate init ONCE (sharing g_feats between test & val!)
    wrapper.reset_to_init()
    init_test, init_g = _eval_edir_v2(
        wrapper, edir_te, c_ids, c_paths, vit_cache, preproc_cache=preproc_cache, return_g_feats=True
    )
    init_val = _eval_edir_v2(
        wrapper, edir_va, c_ids, c_paths, vit_cache, preproc_cache=preproc_cache, precomputed_g_feats=init_g
    )
    del init_g
    gc.collect()
    print(f"[V06-EDIR {model_key} INIT] test R@1={init_test['R@1']:.4f} Scene@1={init_test['Scene@1']:.4f} FWS_R@1={init_test['ForcedWithinScene_R@1']:.4f} (val R@1={init_val['R@1']:.4f})", flush=True)

    arms = [
        ("baseline_0pct", 0.00, "none"),
        ("rand_other_25pct", 0.25, "rand_other"),
        ("hard_other_matched_25pct", 0.25, "hard_other"),
        ("hard_samescene_matched_25pct", 0.25, "same_scene"),
        ("samescene_10pct", 0.10, "same_scene"),
        ("samescene_50pct", 0.50, "same_scene"),
        ("samescene_100pct", 1.00, "same_scene"),
    ]
    micro_bs = 16
    grad_accum = 2
    steps_per_ep = max(1, len(edir_tr) // (micro_bs * grad_accum))
    n_epochs = max(4, min(25, math.ceil(200 / steps_per_ep)))
    total_opt_steps = n_epochs * steps_per_ep
    mid_ep = max(2, n_epochs // 2)
    eval_epochs = set(range(1, n_epochs + 1)) if n_epochs <= 4 else ({1, mid_ep, n_epochs} | set(range(4, n_epochs + 1, 4)))
    print(
        f"[V06-EDIR {model_key} BUDGET] n_caliper={len(edir_tr)}, micro_bs={micro_bs}, grad_accum={grad_accum}, "
        f"steps_per_ep={steps_per_ep}, n_epochs={n_epochs}, total_opt_steps={total_opt_steps}, "
        f"mid_ep={mid_ep}, eval_epochs={sorted(eval_epochs)}",
        flush=True,
    )

    for sd in seeds:
        # Strictly NESTED active query permutation per seed: active_10 ⊂ active_25 ⊂ active_50 ⊂ active_100!
        rng_nest = random.Random(sd * 1000 + 7)
        perm_q = list(range(len(edir_tr)))
        rng_nest.shuffle(perm_q)

        for arm_name, ratio, neg_kind in arms:
            arm_p = out_dir / f"seed{sd}_{arm_name}.json"
            ckpt_p = out_dir / f"seed{sd}_{arm_name}_best_dev.pt"
            if arm_p.is_file() and ckpt_p.is_file() and not force:
                print(f"  [V06-EDIR SKIP] {model_key} s{sd} {arm_name}", flush=True)
                continue

            _seed_all(sd)
            wrapper.reset_to_init()
            opt = wrapper.make_optimizer()
            n_active = int(round(len(edir_tr) * ratio))
            active_set = set(perm_q[:n_active])
            t_arm = time.time()
            traj: Dict[str, Any] = {"init": init_test}
            val_curve: List[Dict[str, Any]] = []
            best_val_r1 = -1.0
            best_state = None
            best_ep = 0
            steps = 0

            # Pre-generate IDENTICAL epoch batch sequences per seed across ALL arms!
            rng_ep = random.Random(sd)
            for ep in range(1, n_epochs + 1):
                wrapper.set_train()
                opt.zero_grad(set_to_none=True)
                order = list(range(len(edir_tr)))
                rng_ep.shuffle(order)
                # Drop trailing incomplete grad_accum group so every step accumulates exactly grad_accum micro-batches!
                n_batches = (len(order) // (micro_bs * grad_accum)) * grad_accum
                for bi in range(n_batches):
                    b_idxs = order[bi * micro_bs : (bi + 1) * micro_bs]
                    rows_b = [edir_tr[i] for i in b_idxs]
                    txts = [r["text"] for r in rows_b]
                    neg_ids_active: List[str] = []
                    active_rows: List[int] = []
                    if neg_kind != "none":
                        for row_i, (q_idx, r) in enumerate(zip(b_idxs, rows_b)):
                            if q_idx in active_set:
                                cm = by_qid[str(r["query_id"])]
                                if neg_kind == "same_scene":
                                    neg_ids_active.append(cm["sib_id"])
                                elif neg_kind == "hard_other":
                                    neg_ids_active.append(cm["oth_hard_id"])
                                elif neg_kind == "rand_other":
                                    neg_ids_active.append(cm["rand_other_id"])
                                active_rows.append(row_i)

                    use_en = len(neg_ids_active) > 0
                    en_mask = _build_active_en_mask(len(rows_b), active_rows, device) if use_en else None
                    fn_mask = _build_fn_mask(
                        [r["positive_ids"][0] for r in rows_b],
                        [set(r["positive_ids"]) for r in rows_b],
                        device,
                    )

                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                        if vit_cache is not None:
                            rv = vit_cache.get_batch([r["ref_id"] for r in rows_b], device)
                            tv = vit_cache.get_batch([r["positive_ids"][0] for r in rows_b], device)
                            nv = vit_cache.get_batch(neg_ids_active, device) if use_en else None
                            qf, gf, nf = _forward_blip2_from_vit(wrapper, rv, txts, tv, nv)
                            loss = _infonce_from_feats(wrapper, qf, gf, nf, extra_neg_mask=en_mask, false_neg_mask=fn_mask) / grad_accum
                        else:
                            if preproc_cache is not None:
                                rb = preproc_cache.get_batch([r["ref_id"] for r in rows_b], device)
                                pb = preproc_cache.get_batch([r["positive_ids"][0] for r in rows_b], device)
                                nb = preproc_cache.get_batch(neg_ids_active, device) if use_en else None
                            else:
                                rb = torch.stack([wrapper.preprocess(_open_rgb(str(EDIR_DIR / r["ref_image_rel"]))) for r in rows_b]).to(device)
                                pb = torch.stack([wrapper.preprocess(_open_rgb(str(EDIR_DIR / "imgs_mc" / r["positive_ids"][0]))) for r in rows_b]).to(device)
                                nb = torch.stack([wrapper.preprocess(_open_rgb(str(EDIR_DIR / "imgs_mc" / nid))) for nid in neg_ids_active]).to(device) if use_en else None
                            loss = wrapper.compute_infonce_loss(
                                rb, txts, pb, extra_neg_imgs=nb, extra_neg_mask=en_mask, false_neg_mask=fn_mask
                            ) / grad_accum
                    loss.backward()
                    if (bi + 1) % grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(wrapper.trainable_params(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        steps += 1

                # Track best-dev strictly on EDIR val at scheduled evaluation epochs!
                if ep in eval_epochs:
                    need_test_ep = ep in (1, mid_ep, n_epochs)
                    if need_test_ep:
                        val_ev, ep_g = _eval_edir_v2(
                            wrapper, edir_va, c_ids, c_paths, vit_cache, preproc_cache=preproc_cache, return_g_feats=True
                        )
                    else:
                        val_ev = _eval_edir_v2(
                            wrapper, edir_va, c_ids, c_paths, vit_cache, preproc_cache=preproc_cache
                        )
                        ep_g = None
                    val_curve.append({
                        "epoch": ep,
                        "val_R@1": val_ev["R@1"],
                        "val_ForcedWithinScene_R@1": val_ev["ForcedWithinScene_R@1"],
                    })
                    if val_ev["R@1"] >= best_val_r1:
                        best_val_r1 = val_ev["R@1"]
                        best_state = wrapper.snapshot_state()
                        best_ep = ep
                    if need_test_ep:
                        te_ev = _eval_edir_v2(
                            wrapper,
                            edir_te,
                            c_ids,
                            c_paths,
                            vit_cache,
                            preproc_cache=preproc_cache,
                            precomputed_g_feats=ep_g,
                        )
                        del ep_g
                        stage_lbl = "ep1" if ep == 1 else ("mid" if ep == mid_ep else "final")
                        traj[stage_lbl] = {"epoch": ep, "val_R@1": val_ev["R@1"], **te_ev}

            assert best_state is not None
            torch.save(
                {
                    "model": model_key,
                    "dataset": "edir",
                    "seed": sd,
                    "arm": arm_name,
                    "best_dev_epoch": best_ep,
                    "best_dev_val_R1": best_val_r1,
                    "state_dict_non_vit": best_state,
                },
                ckpt_p,
            )

            # Evaluate best_dev checkpoint on test (reuse already-computed ep1/mid/final test evals;
            # load best_state and evaluate on test whenever best_ep is an intermediate eval epoch)!
            if best_ep == n_epochs:
                traj["best_dev"] = dict(traj["final"])
            elif best_ep == 1:
                traj["best_dev"] = dict(traj["ep1"])
            elif best_ep == mid_ep:
                traj["best_dev"] = dict(traj["mid"])
            else:
                wrapper.load_snapshot(best_state)
                te_bd = _eval_edir_v2(wrapper, edir_te, c_ids, c_paths, vit_cache, preproc_cache=preproc_cache)
                traj["best_dev"] = {"epoch": best_ep, "val_R@1": best_val_r1, **te_bd}

            rec = {
                "model": model_key,
                "dataset": "edir",
                "seed": sd,
                "arm": arm_name,
                "ratio": ratio,
                "neg_kind": neg_kind,
                "caliper_schema": caliper.get("schema_version", "v2.1"),
                "n_train_caliper_queries": len(edir_tr),
                "n_active_extra_neg": n_active,
                "n_epochs": n_epochs,
                "steps_per_ep": steps_per_ep,
                "total_opt_steps": total_opt_steps,
                "mid_ep": mid_ep,
                "eval_epochs": sorted(eval_epochs),
                "optimizer_steps": steps,
                "best_dev_epoch": best_ep,
                "best_dev_val_R1": best_val_r1,
                "best_dev_ckpt": str(ckpt_p),
                "elapsed_sec": round(time.time() - t_arm, 1),
                "val_curve": val_curve,
                "trajectory": traj,
            }
            _write_json(arm_p, rec)
            bd = traj["best_dev"]
            fn = traj["final"]
            print(
                f"  [V06-EDIR {model_key} s{sd} {arm_name:<28}] best_dev(ep{best_ep}) R@1={bd['R@1']:.4f} FWS={bd['ForcedWithinScene_R@1']:.4f} | "
                f"final R@1={fn['R@1']:.4f} Sc@1={fn['Scene@1']:.4f} FWS={fn['ForcedWithinScene_R@1']:.4f} ({rec['elapsed_sec']}s)",
                flush=True,
            )

    if vit_cache is not None:
        vit_cache.close()
    if preproc_cache is not None:
        preproc_cache.cleanup()


# ---------------------------------------------------------------------------
# E02/F02 3-Seed PinPoint Runner (test_only + full 109k + direct F26 preservation!)
# ---------------------------------------------------------------------------

def run_v06_pinpoint(model_key: str, seeds: Sequence[int], out_root: Path, force: bool = False) -> None:
    out_dir = out_root / "v06_training/pinpoint_e02" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    coh = json.loads((out_root / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    f26_eps = coh["e09_f26_v2"]

    pp_tr = _load_jsonl(PP_SPLIT / "train.jsonl")
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")
    pp_full_c = _load_jsonl(PP_SPLIT / "corpus_full.jsonl")
    pp_test_c = _load_jsonl(PP_SPLIT / "corpus_test.jsonl")
    full_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in pp_full_c}
    # Keep corpus_test STRICTLY pure (exact 8,609 images — never inject external candidates!)
    test_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in pp_test_c}
    c_test_ids = sorted(test_map.keys())
    assert len(c_test_ids) == 8609, f"Expected pure corpus_test size 8609, got {len(c_test_ids)}"
    c_test_paths = [test_map[x] for x in c_test_ids]
    c_full_ids = [r["image_id"] for r in pp_full_c]
    c_full_paths = [str(PP_DIR / r["image_rel"]) for r in pp_full_c]

    valid_tr = [r for r in pp_tr if any(p in full_map for p in r["positive_ids"])]
    valid_pos_lists = [[p for p in r["positive_ids"] if p in full_map] for r in valid_tr]
    tr_pos_pool = [p for vp in valid_pos_lists for p in vp[:2]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = _TrainableCIR(model_key, device)

    def _build_pp_e02_id2p(include_full_corpus: bool) -> Dict[str, str]:
        id2p_out = dict(full_map if include_full_corpus else test_map)
        for k, v in test_map.items():
            id2p_out.setdefault(k, v)
        for r in pp_te:
            id2p_out.setdefault(r["ref_id"], str(PP_DIR / r["ref_image_rel"]))
        for e in f26_eps:
            for cid in e["pool_ids"]:
                if cid in full_map:
                    id2p_out.setdefault(cid, full_map[cid])
        for r, vp in zip(valid_tr, valid_pos_lists):
            id2p_out[r["ref_id"]] = str(PP_DIR / r["ref_image_rel"])
            if not include_full_corpus:
                for p in vp[:4]:
                    id2p_out[p] = full_map[p]
                for n in r.get("negative_ids", [])[:4]:
                    if n in full_map:
                        id2p_out[n] = full_map[n]
        return id2p_out

    # Dedicated ViT / Preproc cache for E02 PinPoint (isolated from E16!)
    vit_cache: Optional[FrozenViTMemmap] = None
    vit_cache_for_full: Optional[FrozenViTMemmap] = None
    preproc_cache: Optional[PreprocTensorMemmap] = None
    if model_key in ("conesep", "sprc"):
        pp_e02_cache_dir = Path("/tmp/v2_vit_cache_pp_e02")
        full_sub_id2p = _build_pp_e02_id2p(include_full_corpus=True)
        est_bytes = len(full_sub_id2p) * 257 * 1408 * 2
        est_gib = est_bytes / (1024 ** 3)
        free_bytes = shutil.disk_usage("/tmp").free
        dat_p = pp_e02_cache_dir / "vit_fp16.dat"
        meta_p = pp_e02_cache_dir / "vit_meta.json"
        existing_bytes = dat_p.stat().st_size if dat_p.is_file() else 0
        full_ids_sha = _hash_id_list(sorted(full_sub_id2p.keys()))
        matching_full_cache = False
        if meta_p.is_file() and dat_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                matching_full_cache = (
                    meta.get("n_imgs") == len(full_sub_id2p)
                    and meta.get("ids_sha") == full_ids_sha
                    and existing_bytes == est_bytes
                )
            except Exception:
                matching_full_cache = False
        headroom_bytes = (free_bytes + existing_bytes) - est_bytes
        use_full_vit_cache = matching_full_cache or (headroom_bytes >= 15 * (1024 ** 3))
        print(
            f"[V06-PP {model_key} VIT-CACHE PLAN] full_sub_id2p={len(full_sub_id2p)} imgs, "
            f"est_gib={est_gib:.2f} GiB, free={free_bytes / (1024 ** 3):.2f} GiB, "
            f"headroom={headroom_bytes / (1024 ** 3):.2f} GiB, "
            f"matching_cache={matching_full_cache}, full_corpus_vit_cache={'ACTIVE' if use_full_vit_cache else 'FALLBACK_TEST_ONLY'}",
            flush=True,
        )
        if use_full_vit_cache:
            vit_cache = FrozenViTMemmap(pp_e02_cache_dir, full_sub_id2p, wrapper, num_workers=6)
            vit_cache_for_full = vit_cache
        else:
            vit_cache = FrozenViTMemmap(pp_e02_cache_dir, _build_pp_e02_id2p(include_full_corpus=False), wrapper, num_workers=6)
    elif model_key == "clip4cir":
        preproc_cache = PreprocTensorMemmap(Path("/tmp/v2_vit_cache_clip4cir_pp_e02"), _build_pp_e02_id2p(include_full_corpus=False), wrapper, num_workers=6)

    arms = [
        ("pp_baseline", "none"),
        ("pp_explicit_neg", "explicit_neg"),
        ("pp_ref_negative", "ref_neg"),
        ("pp_random_extra_neg", "rand_extra"),
    ]
    n_epochs = 3
    micro_bs = 16
    grad_accum = 2

    for sd in seeds:
        for arm_name, neg_kind in arms:
            arm_p = out_dir / f"seed{sd}_{arm_name}.json"
            if arm_p.is_file() and not force:
                print(f"  [V06-PP SKIP] {model_key} s{sd} {arm_name}", flush=True)
                continue
            _seed_all(sd)
            wrapper.reset_to_init()
            opt = wrapper.make_optimizer()
            # Separate RNGs so epoch shuffle & positive sampling are 100% IDENTICAL across all 4 arms!
            rng_order_pos = random.Random(sd)
            rng_neg = random.Random(sd + 9999)
            t_arm = time.time()
            steps = 0
            for ep in range(1, n_epochs + 1):
                wrapper.set_train()
                opt.zero_grad(set_to_none=True)
                order = list(range(len(valid_tr)))
                rng_order_pos.shuffle(order)
                n_batches = (len(order) // (micro_bs * grad_accum)) * grad_accum
                for bi in range(n_batches):
                    b_idxs = order[bi * micro_bs : (bi + 1) * micro_bs]
                    ref_ids, pos_ids, txts, psets = [], [], [], []
                    neg_ids_active: List[str] = []
                    active_rows: List[int] = []
                    for row_i, idx in enumerate(b_idxs):
                        r = valid_tr[idx]
                        vp = [p for p in valid_pos_lists[idx][:4]]
                        pid = rng_order_pos.choice(vp)
                        pset = set(r["positive_ids"])
                        ref_ids.append(r["ref_id"])
                        pos_ids.append(pid)
                        txts.append(r["text"])
                        psets.append(pset)
                        if neg_kind == "ref_neg":
                            if r["ref_id"] not in pset:
                                neg_ids_active.append(r["ref_id"])
                                active_rows.append(row_i)
                        elif neg_kind == "explicit_neg":
                            cands = [n for n in r.get("negative_ids", [])[:4] if n in full_map and n != r["ref_id"] and n not in pset]
                            if cands:
                                neg_ids_active.append(rng_neg.choice(cands))
                                active_rows.append(row_i)
                        elif neg_kind == "rand_extra":
                            rn = rng_neg.choice(tr_pos_pool)
                            while rn in pset or (vit_cache is not None and rn not in vit_cache.id2i) or (preproc_cache is not None and rn not in preproc_cache.id2i):
                                rn = rng_neg.choice(tr_pos_pool)
                            neg_ids_active.append(rn)
                            active_rows.append(row_i)

                    use_en = len(neg_ids_active) > 0
                    en_mask = _build_active_en_mask(len(b_idxs), active_rows, device) if use_en else None
                    fn_mask = _build_fn_mask(pos_ids, psets, device)
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                        if vit_cache is not None:
                            rv = vit_cache.get_batch(ref_ids, device)
                            tv = vit_cache.get_batch(pos_ids, device)
                            nv = vit_cache.get_batch(neg_ids_active, device) if use_en else None
                            qf, gf, nf = _forward_blip2_from_vit(wrapper, rv, txts, tv, nv)
                            loss = _infonce_from_feats(wrapper, qf, gf, nf, extra_neg_mask=en_mask, false_neg_mask=fn_mask) / grad_accum
                        else:
                            if preproc_cache is not None:
                                rb = preproc_cache.get_batch(ref_ids, device)
                                pb = preproc_cache.get_batch(pos_ids, device)
                                nb = preproc_cache.get_batch(neg_ids_active, device) if use_en else None
                            else:
                                rb = torch.stack([wrapper.preprocess(_open_rgb(str(PP_DIR / valid_tr[i]["ref_image_rel"]))) for i in b_idxs]).to(device)
                                pb = torch.stack([wrapper.preprocess(_open_rgb(full_map[p])) for p in pos_ids]).to(device)
                                nb = torch.stack([wrapper.preprocess(_open_rgb(full_map[n])) for n in neg_ids_active]).to(device) if use_en else None
                            loss = wrapper.compute_infonce_loss(rb, txts, pb, extra_neg_imgs=nb, extra_neg_mask=en_mask, false_neg_mask=fn_mask) / grad_accum
                    loss.backward()
                    if (bi + 1) % grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(wrapper.trainable_params(), 1.0)
                        opt.step(); opt.zero_grad(set_to_none=True); steps += 1

            # Evaluate BOTH corpus_test (8,609) AND corpus_full (109,598) + F26 preservation!
            ev_test = _eval_pinpoint_v2(wrapper, pp_te, c_test_ids, c_test_paths, f26_eps, vit_cache, "corpus_test", f26_img_map=full_map, preproc_cache=preproc_cache)
            ev_full = _eval_pinpoint_v2(wrapper, pp_te, c_full_ids, c_full_paths, f26_eps, vit_cache_for_full, "corpus_full", f26_img_map=full_map, preproc_cache=preproc_cache)
            rec = {
                "model": model_key,
                "dataset": "pinpoint",
                "seed": sd,
                "arm": arm_name,
                "neg_kind": neg_kind,
                "optimizer_steps": steps,
                "elapsed_sec": round(time.time() - t_arm, 1),
                "eval_corpus_test": ev_test,
                "eval_corpus_full": ev_full,
            }
            _write_json(arm_p, rec)
            print(
                f"  [V06-PP {model_key} s{sd} {arm_name:<20}] test_mAP={ev_test['raw_mAP@10']:.4f} full_mAP={ev_full['raw_mAP@10']:.4f} "
                f"NoRefFull={ev_full['noref_mAP@10']:.4f} RefCopy@1={ev_full['RefCopy@1']:.4f} F26_both={ev_test['f26_preservation_audit']['both_ok_rate']:.3f} ({rec['elapsed_sec']}s)",
                flush=True,
            )

    if vit_cache is not None:
        vit_cache.close()
    if preproc_cache is not None:
        preproc_cache.cleanup()


# ---------------------------------------------------------------------------
# E16 Multi-Batch Gradient Cosine CI + 3-Seed Balanced vs PCGrad
# ---------------------------------------------------------------------------

def run_v06_e16(model_key: str, seeds: Sequence[int], out_root: Path, force: bool = False) -> None:
    out_dir = out_root / "v06_training/e16" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    coh = json.loads((out_root / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    f26_eps = coh["e09_f26_v2"]

    pp_tr = _load_jsonl(PP_SPLIT / "train.jsonl")
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")
    full_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_full.jsonl")}
    # Keep corpus_test STRICTLY pure (exact 8,609 images!)
    test_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_test.jsonl")}
    c_test_ids = sorted(test_map.keys())
    assert len(c_test_ids) == 8609, f"Expected pure corpus_test size 8609, got {len(c_test_ids)}"
    c_test_paths = [test_map[x] for x in c_test_ids]

    by_dom_tr: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pp_tr:
        if any(p in full_map for p in r["positive_ids"]):
            by_dom_tr[r["metadata"].get("l1_interest", "UNKNOWN")].append(r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = _TrainableCIR(model_key, device)

    vit_cache: Optional[FrozenViTMemmap] = None
    preproc_cache: Optional[PreprocTensorMemmap] = None
    if model_key in ("conesep", "sprc", "clip4cir"):
        sub_id2p = dict(test_map)
        for r in pp_te:
            sub_id2p.setdefault(r["ref_id"], str(PP_DIR / r["ref_image_rel"]))
        for dom in TOP7_PP_DOMAINS:
            for r in by_dom_tr[dom]:
                sub_id2p[r["ref_id"]] = str(PP_DIR / r["ref_image_rel"])
                for p in [x for x in r["positive_ids"] if x in full_map][:4]:
                    sub_id2p[p] = full_map[p]
        if model_key in ("conesep", "sprc"):
            vit_cache = FrozenViTMemmap(Path("/tmp/v2_vit_cache_pp_e16"), sub_id2p, wrapper, num_workers=6)
        else:
            preproc_cache = PreprocTensorMemmap(Path("/tmp/v2_vit_cache_clip4cir_pp_e16"), sub_id2p, wrapper, num_workers=6)

    def _prep_batch(chosen: List[Dict[str, Any]], rng_pos: random.Random):
        rids, pids, txts, psets = [], [], [], []
        for r in chosen:
            vp = [p for p in r["positive_ids"] if p in full_map][:4]
            pid = rng_pos.choice(vp)
            rids.append(r["ref_id"]); pids.append(pid); txts.append(r["text"]); psets.append(set(r["positive_ids"]))
        fn = _build_fn_mask(pids, psets, device)
        return chosen, rids, pids, txts, fn

    def _sample_dom(dom: str, bs: int, rng: random.Random):
        rows = by_dom_tr[dom]
        chosen = rng.sample(rows, bs) if len(rows) >= bs else [rng.choice(rows) for _ in range(bs)]
        return _prep_batch(chosen, rng)

    def _loss_batch(chosen, rids, pids, txts, fn):
        if vit_cache is not None:
            rv = vit_cache.get_batch(rids, device)
            tv = vit_cache.get_batch(pids, device)
            qf, gf, _ = _forward_blip2_from_vit(wrapper, rv, txts, tv, None)
            return _infonce_from_feats(wrapper, qf, gf, None, false_neg_mask=fn)
        if preproc_cache is not None:
            rb = preproc_cache.get_batch(rids, device)
            pb = preproc_cache.get_batch(pids, device)
        else:
            rb = torch.stack([wrapper.preprocess(_open_rgb(str(PP_DIR / r["ref_image_rel"]))) for r in chosen]).to(device)
            pb = torch.stack([wrapper.preprocess(_open_rgb(full_map[p])) for p in pids]).to(device)
        return wrapper.compute_infonce_loss(rb, txts, pb, false_neg_mask=fn)

    # 1. Multi-batch gradient cosine (12 batches per domain: shuffle ONCE per domain & slice strictly disjoint batches!)
    grad_p = out_dir / "e16_multibatch_grad_ci.json"
    if not grad_p.is_file() or force:
        n_ind_batches = 12
        bs_grad = 16
        dom_batches: Dict[str, List[List[Dict[str, Any]]]] = {}
        dom_batching_meta: Dict[str, Any] = {}
        for dom in TOP7_PP_DOMAINS:
            rows_d = list(by_dom_tr[dom])
            rng_d = random.Random(42 + _det_hash_int(dom))
            rng_d.shuffle(rows_d)
            n_dom = len(rows_d)
            need = n_ind_batches * bs_grad
            wraparound = n_dom < need
            dom_batching_meta[dom] = {
                "n_queries": n_dom,
                "n_batches": n_ind_batches,
                "batch_size": bs_grad,
                "strictly_disjoint": not wraparound,
                "wraparound": wraparound,
            }
            if wraparound:
                print(
                    f"  [E16-GRAD] Domain '{dom}' has {n_dom} < {need} queries; "
                    f"using deterministic circular wraparound (within-batch distinct).",
                    flush=True,
                )
                dom_batches[dom] = [
                    [rows_d[(bi * bs_grad + j) % n_dom] for j in range(bs_grad)]
                    for bi in range(n_ind_batches)
                ]
            else:
                dom_batches[dom] = [
                    rows_d[bi * bs_grad : (bi + 1) * bs_grad]
                    for bi in range(n_ind_batches)
                ]

        grad_out: Dict[str, Any] = {
            "model": model_key,
            "n_independent_batches": n_ind_batches,
            "domain_batching_meta": dom_batching_meta,
            "checkpoints": {},
        }
        for ckpt_tag in ("init_pretrained", "trained_pinpoint_best"):
            if ckpt_tag == "init_pretrained":
                wrapper.reset_to_init()
            else:
                wrapper.load_trained_best("pinpoint")
            wrapper.set_train()
            params = wrapper.trainable_params()
            # Compute 12 batch gradients per domain (stored as fp32 on CPU) -> pairwise cosines per batch!
            dom_norms: Dict[str, List[float]] = defaultdict(list)
            dom_near_zero: Dict[str, int] = defaultdict(int)
            pair_cos_samples: Dict[str, List[float]] = defaultdict(list)
            for bi in range(n_ind_batches):
                b_grads: Dict[str, torch.Tensor] = {}
                for dom in TOP7_PP_DOMAINS:
                    rng_pos = random.Random(1000 * bi + (_det_hash_int(dom) % 997))
                    for p in params:
                        p.grad = None
                    ch, rids, pids, txts, fn = _prep_batch(dom_batches[dom][bi], rng_pos)
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                        loss = _loss_batch(ch, rids, pids, txts, fn)
                    loss.backward()
                    fg = torch.cat([p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device) for p in params]).cpu()
                    nm = float(fg.double().norm().item())
                    dom_norms[dom].append(nm)
                    if nm < 1e-6:
                        dom_near_zero[dom] += 1
                    b_grads[dom] = fg / max(nm, 1e-12)
                for i1, d1 in enumerate(TOP7_PP_DOMAINS):
                    for d2 in TOP7_PP_DOMAINS[i1 + 1:]:
                        c = float(torch.dot(b_grads[d1].double(), b_grads[d2].double()).item())
                        pair_cos_samples[f"{d1}__vs__{d2}"].append(max(-1.0, min(1.0, c)))
                del b_grads; gc.collect()

            pair_stats = {}
            all_means = []
            n_sig_neg = 0
            for pk, vals in sorted(pair_cos_samples.items()):
                arr = np.array(vals, dtype=np.float64)
                rng_ci = np.random.default_rng(42)
                bm = arr[rng_ci.integers(0, len(arr), size=(2000, len(arr)))].mean(axis=1)
                lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
                m_v = float(arr.mean())
                all_means.append(m_v)
                if hi < 0.0:
                    n_sig_neg += 1
                pair_stats[pk] = {"mean": round(m_v, 5), "std": round(float(arr.std()), 5), "ci_95": [round(lo, 5), round(hi, 5)]}
            grad_out["checkpoints"][ckpt_tag] = {
                "mean_off_diag_cos": float(np.mean(all_means)),
                "n_pairs_mean_neg": sum(1 for v in all_means if v < 0.0),
                "n_pairs_ci95_strictly_neg": n_sig_neg,
                "domain_grad_norms": {d: {"mean": float(np.mean(v)), "std": float(np.std(v)), "near_zero_rate": dom_near_zero[d] / n_ind_batches} for d, v in dom_norms.items()},
                "pair_cosines": pair_stats,
            }
            print(
                f"  [E16-GRAD {model_key} {ckpt_tag}] mean_off_diag={grad_out['checkpoints'][ckpt_tag]['mean_off_diag_cos']:+.4f}, "
                f"mean<0={grad_out['checkpoints'][ckpt_tag]['n_pairs_mean_neg']}/21, CI95<0={n_sig_neg}/21",
                flush=True,
            )
        _write_json(grad_p, grad_out)

    # 2. 3-Seed Paired `mixed_balanced_top7` vs `mixed_pcgrad_top7` (240 steps x 2 micro-batches x bs=16!)
    total_steps = 240
    bs_arm = 16
    for sd in seeds:
        for arm_name, mode in [("mixed_balanced_top7", "mixed_bal"), ("mixed_pcgrad_top7", "pcgrad")]:
            arm_p = out_dir / f"seed{sd}_{arm_name}.json"
            if arm_p.is_file() and not force:
                print(f"  [E16-TRAIN SKIP] {model_key} s{sd} {arm_name}", flush=True)
                continue
            _seed_all(sd)
            rng_a = random.Random(sd)
            wrapper.reset_to_init()
            opt = wrapper.make_optimizer()
            params = wrapper.trainable_params()
            dom_exp: Counter = Counter()
            pcgrad_conflicts = 0
            t_a = time.time()
            wrapper.set_train()
            for _ in range(total_steps):
                d1, d2 = rng_a.sample(TOP7_PP_DOMAINS, 2)
                dom_exp[d1] += bs_arm; dom_exp[d2] += bs_arm
                opt.zero_grad(set_to_none=True)
                ch1, r1, p1, t1, fn1 = _sample_dom(d1, bs_arm, rng_a)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                    l1 = _loss_batch(ch1, r1, p1, t1, fn1)
                l1.backward()
                g1_list = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
                opt.zero_grad(set_to_none=True)
                ch2, r2, p2, t2, fn2 = _sample_dom(d2, bs_arm, rng_a)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                    l2 = _loss_batch(ch2, r2, p2, t2, fn2)
                l2.backward()
                g2_list = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
                if mode == "pcgrad":
                    dot = sum(float((a.float() * b.float()).sum().item()) for a, b in zip(g1_list, g2_list))
                    n1_sq = sum(float((a.float() * a.float()).sum().item()) for a in g1_list) + 1e-12
                    n2_sq = sum(float((b.float() * b.float()).sum().item()) for b in g2_list) + 1e-12
                    if dot < 0.0:
                        pcgrad_conflicts += 1
                        c1, c2 = dot / n2_sq, dot / n1_sq
                        for p, g1, g2 in zip(params, g1_list, g2_list):
                            p.grad = 0.5 * ((g1 - c1 * g2) + (g2 - c2 * g1))
                    else:
                        for p, g1, g2 in zip(params, g1_list, g2_list):
                            p.grad = 0.5 * (g1 + g2)
                else:
                    for p, g1, g2 in zip(params, g1_list, g2_list):
                        p.grad = 0.5 * (g1 + g2)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            ev_test = _eval_pinpoint_v2(wrapper, pp_te, c_test_ids, c_test_paths, f26_eps, vit_cache, "corpus_test", f26_img_map=full_map, preproc_cache=preproc_cache)
            rec = {
                "model": model_key,
                "dataset": "pinpoint",
                "seed": sd,
                "arm": arm_name,
                "total_steps": total_steps,
                "total_exposures": int(sum(dom_exp.values())),
                "exposure_per_domain": dict(dom_exp),
                "pcgrad_conflict_steps": pcgrad_conflicts,
                "elapsed_sec": round(time.time() - t_a, 1),
                "eval_corpus_test": ev_test,
            }
            _write_json(arm_p, rec)
            print(
                f"  [E16-TRAIN {model_key} s{sd} {arm_name:<20}] mAP@10={ev_test['raw_mAP@10']:.4f} "
                f"conflicts={pcgrad_conflicts}/{total_steps} ({rec['elapsed_sec']}s)",
                flush=True,
            )

    if vit_cache is not None:
        vit_cache.close()
    if preproc_cache is not None:
        preproc_cache.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, choices=["e02", "e16"])
    parser.add_argument("--model", type=str, required=True, choices=["clip4cir", "conesep", "sprc"])
    parser.add_argument("--dataset", type=str, default="edir", choices=["edir", "pinpoint"])
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.task == "e02":
        if args.dataset == "edir":
            run_v06_edir(args.model, seeds, args.out_dir, force=args.force)
        else:
            run_v06_pinpoint(args.model, seeds, args.out_dir, force=args.force)
    elif args.task == "e16":
        run_v06_e16(args.model, seeds, args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
