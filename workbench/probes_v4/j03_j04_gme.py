"""J03 (GME-2B baseline behavior completion) & J04 (EDIR 64 vs max256 2x2 resolution matrix).

Strictly runs inside `workbench/envs/gme_v2/bin/python` using local offline HF snapshot.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3 import (  # noqa: E402
    V3_ARTIFACT_ROOT,
    compute_query_retrieval_metrics,
    soft_min_stable,
)
from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    EDIR_DIR,
    GME_LOCAL_SNAPSHOT,
    GME_MODEL_ID,
    GME_REVISION,
    PP_DIR,
    PROTOCOL_VERSION,
    RUN_ROOT,
    atomic_save_npy,
    atomic_write_json,
    atomic_write_jsonl,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.cache_validator import GmeCacheKey  # noqa: E402
from workbench.probes_v4.datasets import fiq_image_path, load_cohorts_v2, load_edir_bundle, load_pinpoint_bundle  # noqa: E402

GME_CIR_INST = "Find an image that matches the given reference image and modification text."
GME_IMG_INST = "Find an image visually similar to the given image."
GME_TXT_INST = "Find an image that matches the given text description."


def _open_pil_policy(path: str, max_side_cap: Optional[int]) -> PIL.Image.Image:
    with PIL.Image.open(path) as im:
        rgb = im.convert("RGB")
        if max_side_cap is not None:
            w, h = rgb.size
            m = max(w, h)
            if m > max_side_cap:
                sc = float(max_side_cap) / float(m)
                rgb = rgb.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), PIL.Image.BILINEAR)
        return rgb


def _load_gme_model(min_tokens: int, max_tokens: int):
    spec = importlib.util.spec_from_file_location("gme_inf_v4", str(GME_LOCAL_SNAPSHOT / "gme_inference.py"))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gme_inference.py from {GME_LOCAL_SNAPSHOT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gme = mod.GmeQwen2VL(
        str(GME_LOCAL_SNAPSHOT),
        device="cuda" if torch.cuda.is_available() else "cpu",
        min_image_tokens=int(min_tokens),
        max_image_tokens=int(max_tokens),
        attn_implementation="sdpa",
        local_files_only=True,
    )
    gme.base.to(device=gme.device, dtype=torch.bfloat16)
    return gme


def _submit_batch_images(
    pool: Optional[ThreadPoolExecutor],
    items: Sequence[Optional[Any]],
    max_side_cap: Optional[int],
) -> List[Any]:
    if pool is None:
        return [
            (_open_pil_policy(str(it), max_side_cap=max_side_cap), True)
            if isinstance(it, (str, Path))
            else (it, False)
            for it in items
        ]
    return [
        (pool.submit(_open_pil_policy, str(it), max_side_cap), True)
        if isinstance(it, (str, Path))
        else (it, False)
        for it in items
    ]


def _resolve_batch_images(
    pending: List[Any],
    pool: Optional[ThreadPoolExecutor],
) -> Tuple[List[Optional[PIL.Image.Image]], List[PIL.Image.Image]]:
    batch_imgs: List[Optional[PIL.Image.Image]] = []
    opened: List[PIL.Image.Image] = []
    for item, is_opened in pending:
        val = item.result() if (pool is not None and is_opened) else item
        batch_imgs.append(val)
        if is_opened and isinstance(val, PIL.Image.Image):
            opened.append(val)
    return batch_imgs, opened


def _embed_gme_batched(
    gme: Any,
    texts: Sequence[Optional[str]],
    images: Sequence[Optional[Any]],
    is_query: bool,
    instruction: Optional[str],
    batch_size: int,
    hb_path: Optional[str] = None,
    job_id: str = "j03_j04_gme",
    stage: str = "embed",
    max_side_cap: Optional[int] = None,
    prefetch_workers: int = 4,
) -> torch.Tensor:
    outs: List[torch.Tensor] = []
    n = len(texts)
    bs = max(1, int(batch_size))
    last_hb = time.monotonic()
    has_paths = any(isinstance(x, (str, Path)) for x in images)
    pool = ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers))) if (has_paths and int(prefetch_workers) > 1) else None
    try:
        next_pending = _submit_batch_images(pool, images[0:min(bs, n)], max_side_cap) if n > 0 else []
        for s in range(0, n, bs):
            e = min(s + bs, n)
            batch_imgs, opened_to_close = _resolve_batch_images(next_pending, pool)
            if e < n:
                next_pending = _submit_batch_images(pool, images[e:min(e + bs, n)], max_side_cap)
            else:
                next_pending = []
            try:
                with torch.no_grad():
                    emb = gme.embed(
                        texts=list(texts[s:e]),
                        images=batch_imgs,
                        is_query=is_query,
                        instruction=instruction,
                    )
                    outs.append(F.normalize(emb.float(), dim=-1).cpu())
            finally:
                for im in opened_to_close:
                    try:
                        im.close()
                    except Exception:
                        pass
            now = time.monotonic()
            if hb_path is not None and (now - last_hb) >= 30.0:
                write_heartbeat(hb_path, job_id, stage, e, n)
                last_hb = now
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return torch.cat(outs, dim=0) if outs else torch.empty((0, 1536), dtype=torch.float32)


def _encode_image_cache(
    cache_dir: Path,
    img_ids: Sequence[str],
    img_paths: Sequence[str],
    min_tokens: int,
    max_tokens: int,
    preprocess_policy: str,
    max_side_cap: Optional[int],
    batch_size: int,
    chunk_size: int,
    hb_path: Optional[str],
    job_id: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resumable chunked encoding of gallery images with full GmeCacheKey config lock."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    code_sha = sha256_file(Path(__file__))[0]
    expected_cfg = {
        "model_id": GME_MODEL_ID,
        "hf_revision": GME_REVISION,
        "code_sha256": code_sha,
        "min_image_tokens": int(min_tokens),
        "max_image_tokens": int(max_tokens),
        "preprocess_policy": preprocess_policy,
        "actual_compute_dtype": "bfloat16",
        "storage_dtype": "float16",
        "normalization": "l2",
        "scorer": "cosine_dot_fp32",
        "instructions": {"cir": GME_CIR_INST, "img": GME_IMG_INST, "txt": GME_TXT_INST},
    }
    manifest_p = cache_dir / "embedding_cache_manifest.json"
    emb_p = cache_dir / "gallery_embs_fp16.npy"
    ids_p = cache_dir / "gallery_ids.json"

    valid, reason = GmeCacheKey.validate_manifest(manifest_p, expected_cfg, expected_ids=img_ids, emb_npy_path=emb_p)
    if valid:
        print(f"[GME-CACHE REUSE] {cache_dir} verified ({len(img_ids)} imgs, {preprocess_policy})", flush=True)
        return np.load(emb_p, mmap_mode="r"), read_json(manifest_p)

    print(f"[GME-CACHE BUILD] {cache_dir} reason={reason}, n={len(img_ids)}, min/max_tok={min_tokens}/{max_tokens}, bs={batch_size}", flush=True)
    gme = _load_gme_model(min_tokens, max_tokens)
    chunks_dir = cache_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    token_counts_sample: List[int] = []
    chunk_arrays: List[np.ndarray] = []
    n_total = len(img_ids)
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        c_npy = chunks_dir / f"gal_{start:06d}_{end:06d}.npy"
        c_meta = chunks_dir / f"gal_{start:06d}_{end:06d}.json"
        sub_ids = list(img_ids[start:end])
        sub_ids_sha = sha256_json(sub_ids)
        reused_chunk = False
        if c_npy.is_file() and c_meta.is_file():
            try:
                cm = read_json(c_meta)
                if cm.get("ids_sha256") == sub_ids_sha and cm.get("encoder_config") == expected_cfg:
                    csha, _ = sha256_file(c_npy)
                    if cm.get("sha256") == csha:
                        arr = np.load(c_npy)
                        if arr.shape[0] == len(sub_ids):
                            chunk_arrays.append(arr)
                            token_counts_sample.extend(cm.get("sample_vis_tokens", []))
                            reused_chunk = True
            except Exception:
                reused_chunk = False

        if not reused_chunk:
            write_heartbeat(hb_path, job_id, f"encode_{cache_dir.name}", start, n_total)
            sub_paths = list(img_paths[start:end])
            # Log actual visual tokens on first 8 images of chunk without retaining full chunk PILs in RAM
            sample_toks: List[int] = []
            for p_smp in sub_paths[:8]:
                im = _open_pil_policy(p_smp, max_side_cap=max_side_cap)
                try:
                    inp = gme.processor(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=[im], return_tensors="pt")
                    thw = inp["image_grid_thw"][0].tolist()
                    sample_toks.append(int((thw[0] * thw[1] * thw[2]) // 4))
                finally:
                    im.close()
            token_counts_sample.extend(sample_toks)
            emb = _embed_gme_batched(
                gme,
                texts=[None] * len(sub_paths),
                images=sub_paths,
                is_query=False,
                instruction=None,
                batch_size=batch_size,
                hb_path=hb_path,
                job_id=job_id,
                stage=f"encode_{cache_dir.name}_chunk_{start}",
                max_side_cap=max_side_cap,
                prefetch_workers=4,
            )
            arr = emb.to(dtype=torch.float16).numpy()
            atomic_save_npy(c_npy, arr)
            csha, cbytes = sha256_file(c_npy)
            atomic_write_json(c_meta, {
                "start": start,
                "end": end,
                "ids_sha256": sub_ids_sha,
                "encoder_config": expected_cfg,
                "sha256": csha,
                "bytes": cbytes,
                "sample_vis_tokens": sample_toks,
            })
            chunk_arrays.append(arr)
            gc.collect()

    full_arr = np.concatenate(chunk_arrays, axis=0)
    atomic_save_npy(emb_p, full_arr)
    atomic_write_json(ids_p, list(img_ids))
    e_sha, e_bytes = sha256_file(emb_p)
    manifest = {
        "encoder_config": expected_cfg,
        "n_items": len(img_ids),
        "ids_sha256": sha256_json(list(img_ids)),
        "emb_sha256": e_sha,
        "emb_bytes": e_bytes,
        "shape": list(full_arr.shape),
        "token_budget_audit": {
            "n_sampled": len(token_counts_sample),
            "min_tokens": int(min(token_counts_sample)) if token_counts_sample else int(min_tokens),
            "max_tokens": int(max(token_counts_sample)) if token_counts_sample else int(max_tokens),
            "mean_tokens": float(np.mean(token_counts_sample)) if token_counts_sample else float(max_tokens),
            "pct_gt_64": float(np.mean(np.asarray(token_counts_sample) > 64)) if token_counts_sample else 0.0,
        },
        "created_utc": utc_now_iso(),
    }
    atomic_write_json(manifest_p, manifest)
    del gme
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return full_arr, manifest


def _encode_queries_cached(
    cache_dir: Path,
    tag: str,
    q_ids: Sequence[str],
    q_imgs: Sequence[str],
    q_txts: Sequence[str],
    min_tokens: int,
    max_tokens: int,
    preprocess_policy: str,
    max_side_cap: Optional[int],
    batch_size: int,
    include_unimodal: bool = True,
    hb_path: Optional[str] = None,
    job_id: str = "j03_j04_gme",
) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    code_sha = sha256_file(Path(__file__))[0]
    expected_cfg = {
        "model_id": GME_MODEL_ID,
        "hf_revision": GME_REVISION,
        "code_sha256": code_sha,
        "min_image_tokens": int(min_tokens),
        "max_image_tokens": int(max_tokens),
        "preprocess_policy": preprocess_policy,
        "actual_compute_dtype": "bfloat16",
        "storage_dtype": "float16",
        "normalization": "l2",
        "scorer": "cosine_dot_fp32",
        "instructions": {"cir": GME_CIR_INST, "img": GME_IMG_INST, "txt": GME_TXT_INST},
    }
    man_p = cache_dir / f"{tag}_queries_manifest.json"
    fus_p = cache_dir / f"{tag}_query_fusion_fp16.npy"
    img_p = cache_dir / f"{tag}_query_img_fp16.npy"
    txt_p = cache_dir / f"{tag}_query_txt_fp16.npy"

    ok, _ = GmeCacheKey.validate_manifest(man_p, expected_cfg, expected_ids=q_ids, emb_npy_path=fus_p)
    if ok and (not include_unimodal or (img_p.is_file() and txt_p.is_file())):
        out = {"fusion": np.load(fus_p, mmap_mode="r")}
        if include_unimodal:
            out["img"] = np.load(img_p, mmap_mode="r")
            out["txt"] = np.load(txt_p, mmap_mode="r")
        return out

    gme = _load_gme_model(min_tokens, max_tokens)
    q_paths = list(q_imgs)
    # Audit query image tokens on first 32 without caching all PIL images in RAM
    q_toks = []
    for qp in q_paths[:32]:
        im = _open_pil_policy(qp, max_side_cap=max_side_cap)
        try:
            inp = gme.processor(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=[im], return_tensors="pt")
            thw = inp["image_grid_thw"][0].tolist()
            q_toks.append(int((thw[0] * thw[1] * thw[2]) // 4))
        finally:
            im.close()

    ef = _embed_gme_batched(gme, texts=list(q_txts), images=q_paths, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id=job_id, stage=f"{tag}_fus", max_side_cap=max_side_cap, prefetch_workers=4).to(dtype=torch.float16).numpy()
    atomic_save_npy(fus_p, ef)
    out = {"fusion": ef}
    if include_unimodal:
        ei = _embed_gme_batched(gme, texts=[None] * len(q_paths), images=q_paths, is_query=True, instruction=GME_IMG_INST, batch_size=batch_size, hb_path=hb_path, job_id=job_id, stage=f"{tag}_img", max_side_cap=max_side_cap, prefetch_workers=4).to(dtype=torch.float16).numpy()
        et = _embed_gme_batched(gme, texts=list(q_txts), images=[None] * len(q_paths), is_query=True, instruction=GME_TXT_INST, batch_size=max(batch_size * 2, 32), hb_path=hb_path, job_id=job_id, stage=f"{tag}_txt").to(dtype=torch.float16).numpy()
        atomic_save_npy(img_p, ei)
        atomic_save_npy(txt_p, et)
        out["img"] = ei
        out["txt"] = et

    f_sha, f_bytes = sha256_file(fus_p)
    atomic_write_json(man_p, {
        "encoder_config": expected_cfg,
        "n_items": len(q_ids),
        "ids_sha256": sha256_json(list(q_ids)),
        "emb_sha256": f_sha,
        "emb_bytes": f_bytes,
        "query_sample_vis_tokens": q_toks,
    })
    del gme
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_j03(run_root: Path, batch_size: int, chunk_size: int, hb_path: Optional[str]) -> None:
    out_dir = run_root / "j03_gme"
    banks_dir = run_root / "banks"
    cache_dir = run_root / "gme_cache/edir_low64"
    out_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    edir = load_edir_bundle()
    pp = load_pinpoint_bundle()
    cohorts = load_cohorts_v2()

    # 1. Encode EDIR corpus_full (28,645) and full EDIR test queries (1,003) at low=64
    ed_gal_emb, ed_gal_man = _encode_image_cache(
        cache_dir=cache_dir,
        img_ids=edir["corpus_ids"],
        img_paths=edir["corpus_paths"],
        min_tokens=64,
        max_tokens=64,
        preprocess_policy="native_smart_resize_tok64",
        max_side_cap=None,
        batch_size=batch_size,
        chunk_size=chunk_size,
        hb_path=hb_path,
        job_id="j03_gme_behavior",
    )
    ed_test_q_emb = _encode_queries_cached(
        cache_dir=cache_dir,
        tag="edir_test_1003",
        q_ids=[str(r["query_id"]) for r in edir["test"]],
        q_imgs=[str(EDIR_DIR / r["ref_image_rel"]) for r in edir["test"]],
        q_txts=[str(r["text"]) for r in edir["test"]],
        min_tokens=64,
        max_tokens=64,
        preprocess_policy="native_smart_resize_tok64",
        max_side_cap=None,
        batch_size=batch_size,
        include_unimodal=True,
        hb_path=hb_path,
        job_id="j03_gme_behavior",
    )
    _encode_queries_cached(
        cache_dir=cache_dir,
        tag="edir_val_497",
        q_ids=[str(r["query_id"]) for r in edir["val"]],
        q_imgs=[str(EDIR_DIR / r["ref_image_rel"]) for r in edir["val"]],
        q_txts=[str(r["text"]) for r in edir["val"]],
        min_tokens=64,
        max_tokens=64,
        preprocess_policy="native_smart_resize_tok64",
        max_side_cap=None,
        batch_size=batch_size,
        include_unimodal=False,
        hb_path=hb_path,
        job_id="j03_gme_behavior",
    )

    # Compute full EDIR 1,003 x 28,645 scores once for E11 & EDIR slices
    write_heartbeat(hb_path, "j03_gme_behavior", "e11_eval", 1, 5)
    ed_c_ids = edir["corpus_ids"]
    ed_c_idx = {cid: i for i, cid in enumerate(ed_c_ids)}
    ed_te_by_id = {str(r["query_id"]): (i, r) for i, r in enumerate(edir["test"])}
    scores_ed_te = np.asarray(ed_test_q_emb["fusion"], dtype=np.float32) @ np.asarray(ed_gal_emb, dtype=np.float32).T

    # 2. E11 (157 items)
    e11_rows: List[Dict[str, Any]] = []
    by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in cohorts["e11_items_v2"]:
        qid = str(it["query_id"])
        qi, qr = ed_te_by_id[qid]
        row_sc = scores_ed_te[qi]
        m = compute_query_retrieval_metrics(row_sc, ed_c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=False)
        pool = [str(it["pos_id"])] + [str(x) for x in it.get("neg_ids", [])]
        pool_sc = [float(row_sc[ed_c_idx[cid]]) for cid in pool if cid in ed_c_idx]
        pool_ids = [cid for cid in pool if cid in ed_c_idx]
        fws_top = pool_ids[int(np.argmax(pool_sc))] if pool_sc else ""
        rec = {
            "query_id": qid,
            "group_id": str(it["group_id"]),
            "tags": list(it["tags"]),
            "full_rank": int(m["best_pos_rank"]),
            "r1": float(m["r_at_k"][1]),
            "r10": float(m["r_at_k"][10]),
            "fws_r1": 1.0 if fws_top == str(it["pos_id"]) else 0.0,
        }
        e11_rows.append(rec)
        for tg in it["tags"]:
            by_tag[str(tg)].append(rec)
    atomic_write_jsonl(out_dir / "e11_gme_low64_per_query.jsonl", e11_rows)
    e11_summary = {
        tag: {
            "n": len(recs),
            "R@1": float(np.mean([x["r1"] for x in recs])),
            "R@10": float(np.mean([x["r10"] for x in recs])),
            "ForcedWithinScene_R@1": float(np.mean([x["fws_r1"] for x in recs])),
        }
        for tag, recs in sorted(by_tag.items())
    }
    e11_summary["ocr_caveat"] = "E11 retrieval scores measure fine-detail candidate discrimination, NOT character transcription OCR accuracy."

    # 3. E12 266 Official PinPoint Paraphrase Groups (reusing J01-verified v3 PinPoint 109,598 cache)
    write_heartbeat(hb_path, "j03_gme_behavior", "e12_paraphrase_266", 2, 5)
    pp_v3_dir = V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full"
    pp_per_q = {str(r["query_id"]): r for r in read_jsonl(pp_v3_dir / "pinpoint_corpus_full_per_query.jsonl")}
    pp_groups = cohorts["e12_pp_official_groups"]
    e12_grp_rows: List[Dict[str, Any]] = []
    flip_decomp = {"both_correct_diff_top1": 0, "correct_to_wrong": 0, "wrong_to_correct": 0, "both_wrong_diff_top1": 0, "identical_top1": 0, "total_pairs": 0}
    for grp in pp_groups:
        qids = [str(q) for q in grp["query_ids"]]
        recs = [pp_per_q[q] for q in qids if q in pp_per_q]
        if not recs:
            continue
        raw_aps = [float(r["raw_ap10"]) for r in recs]
        nr_aps = [float(r["noref_ap10"]) for r in recs]
        raw_p1s = [float(r["raw_r1"]) for r in recs]
        top1s = [str(r["top50_ids_raw"][0]) for r in recs]
        pair_flips = 0
        pair_total = 0
        grp_decomp = defaultdict(int)
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                pair_total += 1
                flip_decomp["total_pairs"] += 1
                if top1s[i] == top1s[j]:
                    flip_decomp["identical_top1"] += 1
                    grp_decomp["identical_top1"] += 1
                else:
                    pair_flips += 1
                    ci = int(raw_p1s[i] > 0.5)
                    cj = int(raw_p1s[j] > 0.5)
                    if ci == 1 and cj == 1:
                        k_d = "both_correct_diff_top1"
                    elif ci == 1 and cj == 0:
                        k_d = "correct_to_wrong"
                    elif ci == 0 and cj == 1:
                        k_d = "wrong_to_correct"
                    else:
                        k_d = "both_wrong_diff_top1"
                    flip_decomp[k_d] += 1
                    grp_decomp[k_d] += 1
        e12_grp_rows.append({
            "group_id": str(grp["para_group_id"]),
            "ref_id": str(grp["ref_id"]),
            "n_paraphrases": len(recs),
            "raw_ap10_mean": float(np.mean(raw_aps)),
            "raw_ap10_worst": float(np.min(raw_aps)),
            "noref_ap10_mean": float(np.mean(nr_aps)),
            "noref_ap10_worst": float(np.min(nr_aps)),
            "flip_rate": float(pair_flips / max(pair_total, 1)),
            "flip_decomposition": dict(grp_decomp),
        })
    atomic_write_jsonl(out_dir / "e12_gme_paraphrase_266.jsonl", e12_grp_rows)

    # 4. Load GME once for F20, F25, and E08/V04 FIQ+EDIR score banks
    write_heartbeat(hb_path, "j03_gme_behavior", "f20_f25_and_banks", 3, 5)
    gme = _load_gme_model(64, 64)
    tok = gme.processor.tokenizer

    # Collect unique FIQ images needed across F20, F25, E08-FIQ, plus EDIR F25 images
    needed_imgs: Dict[str, str] = {}
    for ep in cohorts["e06_f20"]:
        needed_imgs[f"fiq:{ep['ref_id']}"] = fiq_image_path(str(ep["ref_id"]))
        for cid in ep["pool_ids"]:
            needed_imgs[f"fiq:{cid}"] = fiq_image_path(str(cid))
    for it in cohorts["e12_f25_v2"]:
        ds = str(it["dataset"])
        if ds == "fashioniq":
            needed_imgs[f"fiq:{it['ref_id']}"] = fiq_image_path(str(it["ref_id"]))
            needed_imgs[f"fiq:{it['target_id']}"] = fiq_image_path(str(it["target_id"]))
        else:
            r_map = {str(r["query_id"]): r for r in edir["test"]}
            qr = r_map.get(str(it["query_id"]))
            if qr:
                needed_imgs[f"ed:{it['ref_id']}"] = str(EDIR_DIR / qr["ref_image_rel"])
                needed_imgs[f"ed:{it['target_id']}"] = edir["img_path_map"][str(it["target_id"])]
    for ep in cohorts["e08_fiq_4state"]:
        needed_imgs[f"fiq:{ep['ref_id']}"] = fiq_image_path(str(ep["ref_id"]))
        for cid in ep["pool_ids"]:
            needed_imgs[f"fiq:{cid}"] = fiq_image_path(str(cid))

    img_keys = sorted(needed_imgs.keys())
    img_paths_small = [needed_imgs[k] for k in img_keys]
    img_emb_t = _embed_gme_batched(gme, texts=[None] * len(img_paths_small), images=img_paths_small, is_query=False, instruction=None, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="f20_f25_bank_imgs", max_side_cap=None, prefetch_workers=4)
    img_emb_map = {k: img_emb_t[i].numpy() for i, k in enumerate(img_keys)}

    # 4a. E06 F20 (105 episodes x 3 variants)
    f20_q_imgs, f20_q_txts, f20_meta = [], [], []
    for ep in cohorts["e06_f20"]:
        rp_f20 = fiq_image_path(str(ep["ref_id"]))
        for var in ep["variants"]:
            f20_q_imgs.append(rp_f20)
            f20_q_txts.append(str(var["text"]))
            f20_meta.append((ep, var))
    f20_q_emb = _embed_gme_batched(gme, texts=f20_q_txts, images=f20_q_imgs, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="f20_queries", max_side_cap=None, prefetch_workers=4).numpy()

    f20_ep_acc: Dict[str, Dict[str, Any]] = {}
    for qi, (ep, var) in enumerate(f20_meta):
        pool = [str(x) for x in ep["pool_ids"]]
        p_vecs = np.stack([img_emb_map[f"fiq:{cid}"] for cid in pool], axis=0)
        sc = f20_q_emb[qi] @ p_vecs.T
        top_id = pool[int(np.argmax(sc))]
        valid_hit = 1.0 if top_id in set(str(x) for x in var["valid_ids"]) else 0.0
        same_color_trap1 = 1.0 if top_id == pool[0] else 0.0
        # Genuine RefCopy test inserting ref_id alongside the 4 candidate targets
        r_vec = img_emb_map[f"fiq:{ep['ref_id']}"]
        sc_ref = float(np.dot(f20_q_emb[qi], r_vec))
        ref_cp = 1.0 if sc_ref > float(np.max(sc)) else 0.0
        rec = f20_ep_acc.setdefault(str(ep["episode_id"]), {"episode_id": str(ep["episode_id"]), "category": ep["category"], "variants": {}})
        rec["variants"][str(var["name"])] = {"valid_hit1": valid_hit, "same_color_trap1": same_color_trap1, "ref_copy1": ref_cp, "random_baseline": float(var["random_baseline"])}

    f20_rows = []
    f20_stats: Dict[str, List[float]] = defaultdict(list)
    for epid, rec in sorted(f20_ep_acc.items()):
        v_another = rec["variants"].get("open_another_color_3of4", {})
        f20_rows.append({
            "episode_id": epid,
            "subtype": "multi_variant_f20",
            "valid_hit1": float(v_another.get("valid_hit1", 0.0)),
            "same_color_trap1": float(v_another.get("same_color_trap1", 0.0)),
            "ref_copy1": float(v_another.get("ref_copy1", 0.0)),
            "variants": rec["variants"],
        })
        for vname, vd in rec["variants"].items():
            f20_stats[vname].append(vd["valid_hit1"])
    atomic_write_jsonl(out_dir / "e06_gme_f20_another_color.jsonl", f20_rows)

    # 4b. E12 F25 (165 homophones)
    f25_pairs = []
    f25_imgs = []
    f25_txts = []
    for it in cohorts["e12_f25_v2"]:
        ds = str(it["dataset"])
        ref_key = f"fiq:{it['ref_id']}" if ds == "fashioniq" else f"ed:{it['ref_id']}"
        tgt_key = f"fiq:{it['target_id']}" if ds == "fashioniq" else f"ed:{it['target_id']}"
        r_path = needed_imgs[ref_key]
        for vname in ("original", "homophone", "typo", "synonym"):
            f25_imgs.append(r_path)
            f25_txts.append(str(it["variants"][vname]))
            f25_pairs.append((it, vname, tgt_key))
    f25_q_emb = _embed_gme_batched(gme, texts=f25_txts, images=f25_imgs, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="f25_queries", max_side_cap=None, prefetch_workers=4).numpy()

    f25_by_item: Dict[str, Dict[str, Any]] = {}
    for qi, (it, vname, tgt_key) in enumerate(f25_pairs):
        iid = str(it["item_id"])
        rec = f25_by_item.setdefault(iid, {"item_id": iid, "kind": str(it["homophone_class"]), "dataset": str(it["dataset"]), "scores": {}, "token_counts": {}})
        rec["scores"][vname] = float(np.dot(f25_q_emb[qi], img_emb_map[tgt_key]))
        rec["token_counts"][vname] = len(tok.encode(str(it["variants"][vname]), add_special_tokens=False))
    f25_rows = []
    for iid, rec in sorted(f25_by_item.items()):
        rec["delta_homophone"] = float(rec["scores"]["homophone"] - rec["scores"]["original"])
        rec["delta_typo"] = float(rec["scores"]["typo"] - rec["scores"]["original"])
        rec["delta_synonym"] = float(rec["scores"]["synonym"] - rec["scores"]["original"])
        f25_rows.append(rec)
    atomic_write_jsonl(out_dir / "e12_gme_f25_homophone.jsonl", f25_rows)

    # 4c. E08/V04 Float Score Banks (EDIR 75 dev + 139 test; FIQ 88 4-state)
    write_heartbeat(hb_path, "j03_gme_behavior", "e08_score_banks", 4, 5)
    # EDIR calibration stats from cosine scores over corpus_train
    ed_tr_c_idx = [ed_c_idx[cid] for cid in edir["corpus_train_ids"] if cid in ed_c_idx]
    ed_tr_c_emb = np.asarray(ed_gal_emb[ed_tr_c_idx], dtype=np.float32)
    ed_all_raw_map = {str(r["query_id"]): r for r in (edir["val"] + edir["test"])}

    edir_bank_rows: List[Dict[str, Any]] = []
    for split_name, ep_list in (("dev", cohorts["e08_edir_dev"]), ("test", cohorts["e08_edir_test"])):
        joint_imgs, joint_txts, clause_imgs, clause_txts = [], [], [], []
        clause_slices: List[Tuple[int, int]] = []
        for ep in ep_list:
            qr = ed_all_raw_map[str(ep["query_id"])]
            r_path = str(EDIR_DIR / qr["ref_image_rel"])
            joint_imgs.append(r_path)
            joint_txts.append(str(ep["full_text"]))
            s_i = len(clause_txts)
            for cl in ep["clauses"]:
                clause_imgs.append(r_path)
                clause_txts.append(str(cl))
            clause_slices.append((s_i, len(clause_txts)))

        j_emb = _embed_gme_batched(gme, texts=joint_txts, images=joint_imgs, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage=f"e08_{split_name}_joint", max_side_cap=None, prefetch_workers=4).numpy()
        c_emb = _embed_gme_batched(gme, texts=clause_txts, images=clause_imgs, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage=f"e08_{split_name}_clause", max_side_cap=None, prefetch_workers=4).numpy()

        for ei, ep in enumerate(ep_list):
            pool = [str(x) for x in ep["pool_ids"]]
            p_vecs = np.asarray(ed_gal_emb[[ed_c_idx[cid] for cid in pool]], dtype=np.float32)
            joint_sc = (j_emb[ei] @ p_vecs.T).tolist()
            s_i, e_i = clause_slices[ei]
            atom_mat = []
            atom_z_mat = []
            for ci in range(s_i, e_i):
                cv = c_emb[ci]
                sc_p = (cv @ p_vecs.T).tolist()
                tr_sc = cv @ ed_tr_c_emb.T
                mu = float(np.mean(tr_sc))
                sd = max(float(np.std(tr_sc)), 1e-6)
                atom_mat.append(sc_p)
                atom_z_mat.append([float((v - mu) / sd) for v in sc_p])
            az = np.asarray(atom_z_mat, dtype=np.float64)  # [M_clauses, K_cands]
            sc_mean = np.mean(az, axis=0).tolist()
            sc_min = np.min(az, axis=0).tolist()
            sc_smin = soft_min_stable(az.T, tau=0.5).tolist()
            edir_bank_rows.append({
                "bank": "e08_edir",
                "dataset": "edir",
                "split": split_name,
                "model": "v07_gme_2b",
                "arm": "frozen_zero_shot_tok64",
                "episode_id": str(ep["query_id"]),
                "query_id": str(ep["query_id"]),
                "ref_id": str(ep["ref_id"]),
                "pos_id": str(ep["pos_id"]),
                "source_group_id": str(ep["group_id"]),
                "combination_id": "unknown",
                "in_v2_one_viol_den": True,
                "candidate_ids": pool,
                "clause_texts": list(ep["clauses"]),
                "atomic_scores": atom_mat,
                "atomic_scores_z": atom_z_mat,
                "joint_scores": joint_sc,
                "scores": {"joint": joint_sc, "mean_z": sc_mean, "min_z": sc_min, "soft_min_z_05": sc_smin},
            })
    atomic_write_jsonl(banks_dir / "edir__v07_gme_2b__e08_edir_scores.jsonl", edir_bank_rows)

    # FIQ E08 88 4-state bank
    strat_p = V3_ARTIFACT_ROOT / "locked_banks/e08_fiq_4state_stratified_split.json"
    strat_map = read_json(strat_p).get("split_by_episode_id", {}) if strat_p.is_file() else {}
    fiq_eps = cohorts["e08_fiq_4state"]
    fiq_j_ab_i, fiq_j_ab_t, fiq_j_ba_t, fiq_ca_t, fiq_cb_t = [], [], [], [], []
    for ep in fiq_eps:
        r_path = fiq_image_path(str(ep["ref_id"]))
        fiq_j_ab_i.append(r_path)
        fiq_j_ab_t.append(str(ep["text_AB"]))
        fiq_j_ba_t.append(str(ep["text_BA"]))
        fiq_ca_t.append(str(ep["text_A"]))
        fiq_cb_t.append(str(ep["text_B"]))
    fj_ab = _embed_gme_batched(gme, texts=fiq_j_ab_t, images=fiq_j_ab_i, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="e08_fiq_ab", max_side_cap=None, prefetch_workers=4).numpy()
    fj_ba = _embed_gme_batched(gme, texts=fiq_j_ba_t, images=fiq_j_ab_i, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="e08_fiq_ba", max_side_cap=None, prefetch_workers=4).numpy()
    fc_a = _embed_gme_batched(gme, texts=fiq_ca_t, images=fiq_j_ab_i, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="e08_fiq_ca", max_side_cap=None, prefetch_workers=4).numpy()
    fc_b = _embed_gme_batched(gme, texts=fiq_cb_t, images=fiq_j_ab_i, is_query=True, instruction=GME_CIR_INST, batch_size=batch_size, hb_path=hb_path, job_id="j03_gme_behavior", stage="e08_fiq_cb", max_side_cap=None, prefetch_workers=4).numpy()

    fiq_bank_rows: List[Dict[str, Any]] = []
    for ei, ep in enumerate(fiq_eps):
        pool = [str(x) for x in ep["pool_ids"]]
        p_vecs = np.stack([img_emb_map[f"fiq:{cid}"] for cid in pool], axis=0)
        j_ab_sc = (fj_ab[ei] @ p_vecs.T).tolist()
        j_ba_sc = (fj_ba[ei] @ p_vecs.T).tolist()
        a_sc = (fc_a[ei] @ p_vecs.T).tolist()
        b_sc = (fc_b[ei] @ p_vecs.T).tolist()
        # Z-normalize within reference pool for atomic aggregation parity
        def _zn(v):
            arr = np.asarray(v, dtype=np.float64)
            return ((arr - arr.mean()) / max(float(arr.std()), 1e-6)).tolist()
        az = np.asarray([_zn(a_sc), _zn(b_sc)], dtype=np.float64)
        epid = str(ep["episode_id"])
        fiq_bank_rows.append({
            "bank": "e08_fiq_4state",
            "dataset": "fashioniq",
            "model": "v07_gme_2b",
            "arm": "frozen_zero_shot_tok64",
            "category": str(ep["category"]),
            "episode_id": epid,
            "query_id": epid,
            "ref_id": str(ep["ref_id"]),
            "source_group_id": str(ep["group_id"]),
            "combination_id": f"{ep['attr_A']}+{ep['attr_B']}",
            "stratified_split": strat_map.get(epid, "unassigned"),
            "state_keys": dict(ep["states"]),
            "candidate_ids": pool,
            "clause_texts": [str(ep["text_A"]), str(ep["text_B"])],
            "atomic_scores": [a_sc, b_sc],
            "atomic_scores_z": az.tolist(),
            "joint_scores": j_ab_sc,
            "joint_scores_BA": j_ba_sc,
            "scores": {
                "joint_AB": j_ab_sc,
                "joint_BA": j_ba_sc,
                "mean_z": np.mean(az, axis=0).tolist(),
                "min_z": np.min(az, axis=0).tolist(),
                "soft_min_z_05": soft_min_stable(az.T, tau=0.5).tolist(),
            },
        })
    atomic_write_jsonl(banks_dir / "fashioniq__v07_gme_2b__e08_fiq_scores.jsonl", fiq_bank_rows)

    del gme
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    f25_summary = {}
    for cls in ("true_homophone", "near_homophone"):
        sub = [x for x in f25_rows if x["kind"] == cls]
        if sub:
            f25_summary[cls] = {
                "n": len(sub),
                "mean_delta_homophone": float(np.mean([x["delta_homophone"] for x in sub])),
                "mean_delta_typo": float(np.mean([x["delta_typo"] for x in sub])),
                "mean_delta_synonym": float(np.mean([x["delta_synonym"] for x in sub])),
                "mean_tok_orig": float(np.mean([x["token_counts"]["original"] for x in sub])),
                "mean_tok_homophone": float(np.mean([x["token_counts"]["homophone"] for x in sub])),
            }

    summary = {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "gme_config": ed_gal_man["encoder_config"],
        "e11": e11_summary,
        "e12_paraphrase_266": {
            "n_groups": len(e12_grp_rows),
            "raw_ap10_mean_across_groups": float(np.mean([r["raw_ap10_mean"] for r in e12_grp_rows])),
            "raw_ap10_worst_across_groups": float(np.mean([r["raw_ap10_worst"] for r in e12_grp_rows])),
            "mean_pair_flip_rate": float(np.mean([r["flip_rate"] for r in e12_grp_rows])),
            "flip_decomposition": flip_decomp,
        },
        "e06_f20": {
            "n_episodes": len(f20_rows),
            "by_variant": {k: {"n": len(v), "valid_hit1": float(np.mean(v))} for k, v in sorted(f20_stats.items())},
        },
        "e12_f25_homophone": f25_summary,
        "e08_banks": {
            "edir_rows": len(edir_bank_rows),
            "fiq_rows": len(fiq_bank_rows),
            "semantic_verdict": "pending_human_labels",
        },
    }
    atomic_write_json(out_dir / "j03_gme_summary.json", summary)
    write_heartbeat(hb_path, "j03_gme_behavior", "done", 5, 5)
    print("[J03] Completed GME-2B baseline behaviors and float score banks.", flush=True)


def run_j04(run_root: Path, batch_size: int, chunk_size: int, hb_path: Optional[str]) -> None:
    out_dir = run_root / "j04_gme_resolution"
    out_dir.mkdir(parents=True, exist_ok=True)
    low_dir = run_root / "gme_cache/edir_low64"
    high_dir = run_root / "gme_cache/edir_high256"

    edir = load_edir_bundle()
    cohorts = load_cohorts_v2()
    e11_tags_by_q = {str(it["query_id"]): list(it["tags"]) for it in cohorts["e11_items_v2"]}

    # 1. Verify Low-64 gallery & query caches strictly
    ed_c_ids = edir["corpus_ids"]
    low_gal, low_gal_man = _encode_image_cache(
        cache_dir=low_dir,
        img_ids=ed_c_ids,
        img_paths=edir["corpus_paths"],
        min_tokens=64,
        max_tokens=64,
        preprocess_policy="native_smart_resize_tok64",
        max_side_cap=None,
        batch_size=batch_size,
        chunk_size=chunk_size,
        hb_path=hb_path,
        job_id="j04_gme_resolution",
    )
    low_q = _encode_queries_cached(
        cache_dir=low_dir,
        tag="edir_test_1003",
        q_ids=[str(r["query_id"]) for r in edir["test"]],
        q_imgs=[str(EDIR_DIR / r["ref_image_rel"]) for r in edir["test"]],
        q_txts=[str(r["text"]) for r in edir["test"]],
        min_tokens=64,
        max_tokens=64,
        preprocess_policy="native_smart_resize_tok64",
        max_side_cap=None,
        batch_size=batch_size,
        include_unimodal=False,
        hb_path=hb_path,
        job_id="j04_gme_resolution",
    )["fusion"]

    # 2. Encode High-256 (min=64, max=256, NO 224 pre-reduction!) in isolated namespace
    high_gal, high_gal_man = _encode_image_cache(
        cache_dir=high_dir,
        img_ids=ed_c_ids,
        img_paths=edir["corpus_paths"],
        min_tokens=64,
        max_tokens=256,
        preprocess_policy="native_aspect_no_224_prereduction",
        max_side_cap=None,
        batch_size=batch_size,
        chunk_size=chunk_size,
        hb_path=hb_path,
        job_id="j04_gme_resolution",
    )
    high_q = _encode_queries_cached(
        cache_dir=high_dir,
        tag="edir_test_1003",
        q_ids=[str(r["query_id"]) for r in edir["test"]],
        q_imgs=[str(EDIR_DIR / r["ref_image_rel"]) for r in edir["test"]],
        q_txts=[str(r["text"]) for r in edir["test"]],
        min_tokens=64,
        max_tokens=256,
        preprocess_policy="native_aspect_no_224_prereduction",
        max_side_cap=None,
        batch_size=batch_size,
        include_unimodal=False,
        hb_path=hb_path,
        job_id="j04_gme_resolution",
    )["fusion"]

    assert low_gal_man["encoder_config"]["max_image_tokens"] == 64
    assert high_gal_man["encoder_config"]["max_image_tokens"] == 256

    c_idx_map = {cid: i for i, cid in enumerate(ed_c_ids)}
    c_stems = np.array([Path(cid).stem.rsplit("_", 1)[0] for cid in ed_c_ids], dtype=object)

    cells = [
        ("Low_Low", low_q, low_gal),
        ("High_Low", high_q, low_gal),
        ("Low_High", low_q, high_gal),
        ("High_High", high_q, high_gal),
    ]

    per_query_rows: List[Dict[str, Any]] = []
    cell_summaries: Dict[str, Any] = {}
    by_cell_q: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for ci, (cname, q_emb, g_emb) in enumerate(cells):
        write_heartbeat(hb_path, "j04_gme_resolution", f"eval_{cname}", ci, len(cells))
        sims = np.asarray(q_emb, dtype=np.float32) @ np.asarray(g_emb, dtype=np.float32).T
        r1s, r10s, sc1s, fws_s, gids = [], [], [], [], []
        sub_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"r1": [], "r10": [], "fws": []})
        for qi, qr in enumerate(edir["test"]):
            qid = str(qr["query_id"])
            stem = str(qr["metadata"]["stem_base"])
            row = sims[qi]
            m = compute_query_retrieval_metrics(row, ed_c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=False)
            top1_stem = str(c_stems[int(np.argmax(row))])
            sc1 = 1.0 if top1_stem == stem else 0.0
            scene_pool = [str(qr["positive_ids"][0])] + [str(n) for n in qr.get("negative_ids", [])]
            p_sc = [float(row[c_idx_map[cid]]) for cid in scene_pool if cid in c_idx_map]
            p_ids = [cid for cid in scene_pool if cid in c_idx_map]
            fws = 1.0 if (p_ids and p_ids[int(np.argmax(p_sc))] == str(qr["positive_ids"][0])) else 0.0
            rec = {
                "query_id": qid,
                "group_id": stem,
                "cell": cname,
                "full_rank": int(m["best_pos_rank"]),
                "r1": float(m["r_at_k"][1]),
                "r10": float(m["r_at_k"][10]),
                "scene_at_1": sc1,
                "fws_r1": fws,
                "e11_tags": e11_tags_by_q.get(qid, []),
            }
            per_query_rows.append(rec)
            by_cell_q[cname][qid] = rec
            r1s.append(rec["r1"])
            r10s.append(rec["r10"])
            sc1s.append(sc1)
            fws_s.append(fws)
            gids.append(stem)
            for tg in rec["e11_tags"]:
                sub_metrics[tg]["r1"].append(rec["r1"])
                sub_metrics[tg]["r10"].append(rec["r10"])
                sub_metrics[tg]["fws"].append(fws)

        cell_summaries[cname] = {
            "n_test": len(r1s),
            "R@1": float(np.mean(r1s)),
            "R@10": float(np.mean(r10s)),
            "Scene@1": float(np.mean(sc1s)),
            "ForcedWithinScene_R@1": float(np.mean(fws_s)),
            "e11_subgroups": {
                tg: {
                    "n": len(d["r1"]),
                    "R@1": float(np.mean(d["r1"])),
                    "R@10": float(np.mean(d["r10"])),
                    "ForcedWithinScene_R@1": float(np.mean(d["fws"])),
                }
                for tg, d in sorted(sub_metrics.items())
            },
        }

    atomic_write_jsonl(out_dir / "j04_resolution_2x2_per_query.jsonl", per_query_rows)

    qids_ord = [str(qr["query_id"]) for qr in edir["test"]]
    gids_ord = [str(qr["metadata"]["stem_base"]) for qr in edir["test"]]
    contrasts = {}
    for cmp_cell in ("High_Low", "Low_High", "High_High"):
        c_dict: Dict[str, Any] = {}
        for metric_k in ("r1", "r10", "scene_at_1", "fws_r1"):
            va = [by_cell_q[cmp_cell][qid][metric_k] for qid in qids_ord]
            vb = [by_cell_q["Low_Low"][qid][metric_k] for qid in qids_ord]
            c_dict[metric_k] = paired_cluster_bootstrap_ci(va, vb, gids_ord, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED)
        contrasts[f"{cmp_cell}_minus_Low_Low"] = c_dict

    atomic_write_json(out_dir / "j04_resolution_2x2_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "low_config": low_gal_man["encoder_config"],
        "high_config": high_gal_man["encoder_config"],
        "token_budget_stats": {
            "low64_gallery": low_gal_man.get("token_budget_audit"),
            "high256_gallery": high_gal_man.get("token_budget_audit"),
        },
        "cells": cell_summaries,
        "paired_contrasts": contrasts,
        "system_level_caveat": "GME-2B resolution contrast compares 64 vs max=256 visual tokens on the frozen GME system.",
    })
    write_heartbeat(hb_path, "j04_gme_resolution", "done", len(cells), len(cells))
    print("[J04] Completed EDIR 2x2 GME resolution matrix.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J03/J04 GME-2B Behavior & Resolution Runner")
    ap.add_argument("--mode", choices=["j03", "j04"], required=True)
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=2000)
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "j03":
        run_j03(Path(args.run_root), batch_size=args.batch_size, chunk_size=args.chunk_size, hb_path=hb)
    else:
        run_j04(Path(args.run_root), batch_size=args.batch_size, chunk_size=args.chunk_size, hb_path=hb)


if __name__ == "__main__":
    main()
