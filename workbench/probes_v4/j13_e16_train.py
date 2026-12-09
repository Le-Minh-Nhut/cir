"""J13: Controlled minimal E16 2-domain negative transfer suite (3 models x 3 seeds x 4 arms = 36 runs)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.train_arms import (  # noqa: E402
    PP_DIR,
    _TrainableCIR,
    _open_rgb,
    _seed_all,
)
from workbench.probes_v2.train_v2 import (  # noqa: E402
    FrozenViTMemmap,
    _ImgPreprocDS,
    _build_fn_mask,
    _forward_blip2_from_vit,
    _infonce_from_feats,
)
from workbench.probes_v3 import compute_query_retrieval_metrics  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    PROTOCOL_VERSION,
    RUN_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    compute_two_way_paired_stats,
    paired_cluster_bootstrap_ci,
    read_json,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_pinpoint_bundle  # noqa: E402
from workbench.probes_v4.j12_v06_train import (  # noqa: E402
    INIT_PROVENANCE,
    LEGACY_HASH_NOTE,
    _iter_jsonl_any,
    _load_ckpt_state,
    _load_trainable_state_dict,
    _make_opt_and_sched,
    _rng_rest,
    _rng_snap,
    _state_hash,
    _trainable_state_dict,
)

J13_INIT_PROVENANCE: Dict[str, str] = {
    mk: v.replace("EDIR", "PinPoint") for mk, v in INIT_PROVENANCE.items()
}

E16_ARMS = ("single_A", "single_B", "mixed_AB", "pcgrad_AB")
E16_SEEDS = (42, 43, 44)
SINGLE_STEPS = 120
MIXED_STEPS = 240
BATCH_SIZE = 32
DEFAULT_MICRO_BS = 16


def _sample_distinct_batch(indices: List[int], cursor: int, k: int, rng: random.Random) -> Tuple[List[int], List[int], int]:
    """Sample k distinct indices without intra-batch wraparound; reshuffle between epochs."""
    if len(indices) < k:
        raise ValueError(f"Domain pool size {len(indices)} < batch {k}: cannot avoid wraparound")
    if cursor + k > len(indices):
        indices = list(indices)
        rng.shuffle(indices)
        cursor = 0
    return indices[cursor:cursor + k], indices, cursor + k


def _pcgrad_step(
    params: List[torch.nn.Parameter],
    grads_a: List[torch.Tensor],
    grads_b: List[torch.Tensor],
    rng: random.Random,
) -> float:
    """Apply symmetric PCGrad projection between two domain gradients and return cosine similarity."""
    flat_a = torch.cat([g.reshape(-1) for g in grads_a])
    flat_b = torch.cat([g.reshape(-1) for g in grads_b])
    norm_a = float(torch.linalg.norm(flat_a).item())
    norm_b = float(torch.linalg.norm(flat_b).item())
    dot_ab = float(torch.dot(flat_a, flat_b).item())
    cos_ab = dot_ab / max(norm_a * norm_b, 1e-12)

    proj_a = flat_a.clone()
    proj_b = flat_b.clone()
    if dot_ab < 0.0:
        proj_a = flat_a - (dot_ab / max(norm_b * norm_b, 1e-12)) * flat_b
        proj_b = flat_b - (dot_ab / max(norm_a * norm_a, 1e-12)) * flat_a

    # Keep random tie-break flag unused cleanly for API symmetry
    _ = rng.random()
    combined = 0.5 * (proj_a + proj_b)
    off = 0
    for p in params:
        numel = p.numel()
        p.grad = combined[off:off + numel].view_as(p).clone()
        off += numel
    return float(cos_ab)


@torch.no_grad()
def _score_pp_queries(
    sims: np.ndarray,
    queries: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    domain_a: str,
    domain_b: str,
    arm: str,
    seed: int,
    model_key: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    pq_rows: List[Dict[str, Any]] = []
    by_dom: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"raw_ap10": [], "noref_ap10": [], "raw_r1": [], "noref_r1": [], "ref_c1": []})
    for qi, qr in enumerate(queries):
        dom = str(qr.get("metadata", {}).get("l1_interest") or "UNKNOWN")
        m_raw = compute_query_retrieval_metrics(sims[qi], c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=False)
        m_nr = compute_query_retrieval_metrics(sims[qi], c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=True)
        row_d = {
            "model": model_key,
            "arm": arm,
            "seed": seed,
            "query_id": str(qr["query_id"]),
            "group_id": str(qr["ref_id"]),
            "domain": dom,
            "raw_ap10": float(m_raw["ap_at_k"]),
            "noref_ap10": float(m_nr["ap_at_k"]),
            "raw_r1": float(m_raw["r_at_k"][1]),
            "noref_r1": float(m_nr["r_at_k"][1]),
            "ref_copy1": 1.0 if m_raw["ref_copy_at1"] else 0.0,
        }
        pq_rows.append(row_d)
        by_dom[dom]["raw_ap10"].append(row_d["raw_ap10"])
        by_dom[dom]["noref_ap10"].append(row_d["noref_ap10"])
        by_dom[dom]["raw_r1"].append(row_d["raw_r1"])
        by_dom[dom]["noref_r1"].append(row_d["noref_r1"])
        by_dom[dom]["ref_c1"].append(row_d["ref_copy1"])

    def _agg(d: Dict[str, List[float]]) -> Dict[str, Any]:
        return {
            "n": len(d["raw_ap10"]),
            "raw_mAP@10": float(np.mean(d["raw_ap10"])) if d["raw_ap10"] else 0.0,
            "noref_mAP@10": float(np.mean(d["noref_ap10"])) if d["noref_ap10"] else 0.0,
            "P@1_raw": float(np.mean(d["raw_r1"])) if d["raw_r1"] else 0.0,
            "P@1_noref": float(np.mean(d["noref_r1"])) if d["noref_r1"] else 0.0,
            "RefCopy@1": float(np.mean(d["ref_c1"])) if d["ref_c1"] else 0.0,
        }

    overall = _agg({
        "raw_ap10": [r["raw_ap10"] for r in pq_rows],
        "noref_ap10": [r["noref_ap10"] for r in pq_rows],
        "raw_r1": [r["raw_r1"] for r in pq_rows],
        "noref_r1": [r["noref_r1"] for r in pq_rows],
        "ref_c1": [r["ref_copy1"] for r in pq_rows],
    })
    return {
        "overall": overall,
        "domain_A": _agg(by_dom[domain_a]),
        "domain_B": _agg(by_dom[domain_b]),
    }, pq_rows


def _stream_pp_full_eval_blip2(
    wrapper: _TrainableCIR,
    ckpts: Sequence[Tuple[str, int, Path]],
    test_q: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    c_paths: Sequence[str],
    domain_a: str,
    domain_b: str,
    model_key: str,
    hb_path: Optional[str],
) -> Dict[Tuple[str, int], Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Streamed single-pass EVA-ViT-g over PinPoint 109,598 scoring disk-backed checkpoints on the fly."""
    m = wrapper.model
    dev = wrapper.device
    q_imgs = [str(PP_DIR / r["ref_image_rel"]) for r in test_q]
    q_txts = [str(r["text"]) for r in test_q]
    n_q = len(test_q)
    n_c = len(c_ids)

    # Pre-encode query features (tiny [n_q, 256]) on GPU one checkpoint at a time
    q_feats_by_ci: List[torch.Tensor] = []
    score_mats: List[np.ndarray] = [np.empty((n_q, n_c), dtype=np.float32) for _ in ckpts]
    for arm, sd, ckpt_p in ckpts:
        sd_state = _load_ckpt_state(ckpt_p)
        _load_trainable_state_dict(wrapper, sd_state)
        del sd_state
        wrapper.set_eval()
        qf = wrapper.encode_queries_eval(q_imgs, q_txts, bs=64, num_workers=2).to(dev)
        q_feats_by_ci.append(qf)
    gc.collect()

    dl = DataLoader(_ImgPreprocDS(list(c_paths), wrapper.preprocess), batch_size=128, shuffle=False, num_workers=6, pin_memory=True, prefetch_factor=2)
    total_batches = max(1, len(dl))
    ve_chunks: List[torch.Tensor] = []
    chunk_start_off = 0
    cur_off = 0
    chunk_batches = 32

    def _flush_ve_chunk(ve_list: List[torch.Tensor], start_col: int, b_idx: int) -> None:
        if not ve_list:
            return
        for ci, (_arm, _sd, ckpt_p) in enumerate(ckpts):
            if ci % 4 == 0:
                write_heartbeat(hb_path, f"j13_e16_{model_key}", f"stream_pp_109k_b{b_idx}_c{ci}", b_idx, total_batches)
            sd_state = _load_ckpt_state(ckpt_p)
            _load_trainable_state_dict(wrapper, sd_state)
            del sd_state
            wrapper.set_eval()
            col = start_col
            for ve_cpu in ve_list:
                b = int(ve_cpu.shape[0])
                ve_gpu = ve_cpu.to(dev, non_blocking=True)
                ln_v = m.ln_vision(ve_gpu.float()).float()
                ia = torch.ones(ln_v.size()[:-1], dtype=torch.long, device=dev)
                qt = m.query_tokens.expand(ln_v.shape[0], -1, -1)
                qo = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=ln_v, encoder_attention_mask=ia, return_dict=True).last_hidden_state
                gf = F.normalize(m.vision_proj(qo), dim=-1).float()
                sim_blk = torch.einsum("qd,nkd->qnk", q_feats_by_ci[ci], gf).max(dim=-1).values
                score_mats[ci][:, col:col + b] = sim_blk.cpu().numpy()
                col += b
        del ve_list[:]
        gc.collect()

    with torch.no_grad():
        for bi, imgs in enumerate(dl):
            if bi % 16 == 0:
                write_heartbeat(hb_path, f"j13_e16_{model_key}", "stream_pp_109k", bi, total_batches)
            imgs = imgs.to(dev, non_blocking=True)
            with m.maybe_autocast():
                ve = m.visual_encoder(imgs)
            ve_chunks.append(ve.half().cpu())
            cur_off += int(imgs.shape[0])
            if len(ve_chunks) >= chunk_batches:
                _flush_ve_chunk(ve_chunks, chunk_start_off, bi + 1)
                chunk_start_off = cur_off
                write_heartbeat(hb_path, f"j13_e16_{model_key}", "stream_pp_109k", bi + 1, total_batches)
        if ve_chunks:
            _flush_ve_chunk(ve_chunks, chunk_start_off, total_batches)

    out: Dict[Tuple[str, int], Tuple[Dict[str, Any], List[Dict[str, Any]]]] = {}
    for ci, (arm, sd, _) in enumerate(ckpts):
        out[(arm, sd)] = _score_pp_queries(score_mats[ci], test_q, c_ids, domain_a, domain_b, arm, sd, model_key)
    return out


def _eval_pp_clip4cir(
    wrapper: _TrainableCIR,
    ckpts: Sequence[Tuple[str, int, Path]],
    test_q: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    c_paths: Sequence[str],
    domain_a: str,
    domain_b: str,
    hb_path: Optional[str],
) -> Dict[Tuple[str, int], Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    q_imgs = [str(PP_DIR / r["ref_image_rel"]) for r in test_q]
    q_txts = [str(r["text"]) for r in test_q]
    out: Dict[Tuple[str, int], Tuple[Dict[str, Any], List[Dict[str, Any]]]] = {}
    for ci, (arm, sd, ckpt_p) in enumerate(ckpts):
        write_heartbeat(hb_path, "j13_e16_clip4cir", f"eval_109k_{arm}_s{sd}", ci, len(ckpts))
        sd_state = _load_ckpt_state(ckpt_p)
        _load_trainable_state_dict(wrapper, sd_state)
        del sd_state
        wrapper.set_eval()
        gf_chunks = []
        n_c = len(c_paths)
        for cs in range(0, n_c, 20000):
            ce = min(cs + 20000, n_c)
            write_heartbeat(hb_path, "j13_e16_clip4cir", f"eval_109k_{arm}_s{sd}_c{cs}", ci, len(ckpts))
            gf_chunks.append(wrapper.encode_images_eval(list(c_paths[cs:ce]), bs=256, num_workers=6))
        gf = torch.cat(gf_chunks, dim=0)
        del gf_chunks
        qf = wrapper.encode_queries_eval(q_imgs, q_txts, bs=128, num_workers=2)
        sims = wrapper.score_eval(qf, gf)
        out[(arm, sd)] = _score_pp_queries(sims, test_q, c_ids, domain_a, domain_b, arm, sd, "clip4cir")
        del gf, qf, sims
        gc.collect()
    return out


def run_train_model(model_key: str, run_root: Path, micro_bs: int, hb_path: Optional[str]) -> None:
    from workbench.probes.cohort import MODEL_BY_KEY
    for p in MODEL_BY_KEY[model_key].pythonpath.split(os.pathsep):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    if micro_bs != DEFAULT_MICRO_BS:
        raise RuntimeError(f"J13 semantic guardrail: micro_bs={micro_bs} != 16 changes in-batch negative count.")

    out_dir = run_root / "j13_e16"
    ckpt_root = out_dir / "checkpoints" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    dom_lock = read_json(run_root / "manifest/j13_domain_lock.json")
    dom_a = str(dom_lock["domain_a"])
    dom_b = str(dom_lock["domain_b"])

    pp = load_pinpoint_bundle()
    img_map = pp["img_path_map"]

    def _filter_dom(rows: Sequence[Dict[str, Any]], dom: str) -> List[Dict[str, Any]]:
        return [r for r in rows if str(r.get("metadata", {}).get("l1_interest") or "UNKNOWN") == dom and r.get("positive_ids") and str(r["positive_ids"][0]) in img_map]

    tr_a = _filter_dom(pp["train"], dom_a)
    tr_b = _filter_dom(pp["train"], dom_b)
    val_ab = _filter_dom(pp["val"], dom_a) + _filter_dom(pp["val"], dom_b)
    test_ab = _filter_dom(pp["test"], dom_a) + _filter_dom(pp["test"], dom_b)
    val_c_ids = pp["corpus_val_ids"]
    val_c_paths = [img_map[i] for i in val_c_ids]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = _TrainableCIR(model_key, dev)
    wrapper.reset_to_init()
    init_state = _trainable_state_dict(wrapper)
    init_hash = _state_hash(init_state)
    init_p = ckpt_root / "init_trainable.pt"
    torch.save({"model": model_key, "arm": "init", "seed": -1, "init_hash": init_hash, "best_state": init_state}, init_p)
    del init_state
    gc.collect()

    tv_cache_dir = out_dir / f"tmp_vit_cache_{model_key}"
    vit_cache: Optional[FrozenViTMemmap] = None
    if wrapper.is_multivec:
        needed: Dict[str, str] = {}
        for cid in val_c_ids:
            needed[cid] = img_map[cid]
        for r in (tr_a + tr_b + val_ab):
            needed[str(r["ref_id"])] = str(PP_DIR / r["ref_image_rel"])
            needed[str(r["positive_ids"][0])] = img_map[str(r["positive_ids"][0])]
        vit_cache = FrozenViTMemmap(tv_cache_dir, needed, wrapper, num_workers=4)

    img_pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=6) if not wrapper.is_multivec else None
    try:
        ckpts_to_eval: List[Tuple[str, int, Path]] = [("init", -1, init_p)]
        run_meta: Dict[Tuple[str, int], Dict[str, Any]] = {}
        grad_cosine_logs: Dict[str, List[float]] = defaultdict(list)

        idx_a_base = list(range(len(tr_a)))
        idx_b_base = list(range(len(tr_b)))
        pos_sets_a = [{str(x) for x in r["positive_ids"]} for r in tr_a]
        pos_sets_b = [{str(x) for x in r["positive_ids"]} for r in tr_b]

        total_runs = len(E16_SEEDS) * len(E16_ARMS)
        run_i = 0

        for sd in E16_SEEDS:
            for arm in E16_ARMS:
                run_i += 1
                run_dir = ckpt_root / f"seed{sd}_{arm}"
                run_dir.mkdir(parents=True, exist_ok=True)
                best_p = run_dir / "best_dev_trainable.pt"
                res_p = run_dir / "resume_state.pt"
                done_p = run_dir / "run_done.json"

                if done_p.is_file() and best_p.is_file():
                    rm = read_json(done_p)
                    run_meta[(arm, sd)] = rm
                    grad_cosine_logs[arm].extend(rm.get("grad_cosines", []))
                    ckpts_to_eval.append((arm, sd, best_p))
                    continue

                write_heartbeat(hb_path, f"j13_e16_{model_key}", f"train_{arm}_s{sd}", run_i, total_runs)
                _seed_all(sd)
                wrapper.reset_to_init()
                opt, sched = _make_opt_and_sched(wrapper)
                train_params = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]

                n_steps = SINGLE_STEPS if arm in ("single_A", "single_B") else MIXED_STEPS
                start_step = 0
                exp_a = exp_b = 0
                best_dev_score = -1.0
                if not best_p.is_file():
                    torch.save({"model": model_key, "arm": arm, "seed": sd, "init_hash": init_hash, "best_state": _trainable_state_dict(wrapper)}, best_p)
                cos_hist: List[float] = []
                rng_samp = random.Random(sd)
                ord_a = list(idx_a_base)
                ord_b = list(idx_b_base)
                rng_samp.shuffle(ord_a)
                rng_samp.shuffle(ord_b)
                cur_a = cur_b = 0

                if res_p.is_file():
                    rk = torch.load(res_p, map_location="cpu", weights_only=False)
                    if rk.get("init_hash") == init_hash:
                        _load_trainable_state_dict(wrapper, rk["trainable_state"])
                        opt.load_state_dict(rk["optimizer_state"])
                        sched.load_state_dict(rk["scheduler_state"])
                        _rng_rest(rk["rng_state"])
                        start_step = int(rk["next_step"])
                        exp_a = int(rk["exp_a"])
                        exp_b = int(rk["exp_b"])
                        best_dev_score = float(rk["best_dev_score"])
                        cos_hist = list(rk.get("cos_hist", []))
                        if "ord_a" in rk:
                            ord_a = list(rk["ord_a"])
                        if "ord_b" in rk:
                            ord_b = list(rk["ord_b"])
                        if "cur_a" in rk:
                            cur_a = int(rk["cur_a"])
                        if "cur_b" in rk:
                            cur_b = int(rk["cur_b"])
                        if "rng_samp_state" in rk:
                            rng_samp.setstate(rk["rng_samp_state"])
                    del rk
                    gc.collect()

                def _batch_loss(pool_rows, psets, b_idxs):
                    b_recs = [pool_rows[i] for i in b_idxs]
                    fn = _build_fn_mask([str(r["positive_ids"][0]) for r in b_recs], [psets[i] for i in b_idxs], dev)
                    if vit_cache is not None:
                        rv = vit_cache.get_batch([str(r["ref_id"]) for r in b_recs], dev)
                        tv = vit_cache.get_batch([str(r["positive_ids"][0]) for r in b_recs], dev)
                        qf, gf, _ = _forward_blip2_from_vit(wrapper, rv, [str(r["text"]) for r in b_recs], tv, None)
                    else:
                        r_paths = [str(PP_DIR / r["ref_image_rel"]) for r in b_recs]
                        p_paths = [img_map[str(r["positive_ids"][0])] for r in b_recs]
                        if img_pool is not None:
                            all_tensors = list(img_pool.map(lambda p: wrapper.preprocess(_open_rgb(p)), r_paths + p_paths))
                            r_t = torch.stack(all_tensors[:len(r_paths)])
                            p_t = torch.stack(all_tensors[len(r_paths):])
                            if dev.type == "cuda":
                                r_t = r_t.pin_memory().to(dev, non_blocking=True)
                                p_t = p_t.pin_memory().to(dev, non_blocking=True)
                            else:
                                r_t = r_t.to(dev)
                                p_t = p_t.to(dev)
                        else:
                            r_t = torch.stack([wrapper.preprocess(_open_rgb(p)) for p in r_paths]).to(dev)
                            p_t = torch.stack([wrapper.preprocess(_open_rgb(p)) for p in p_paths]).to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda" and model_key == "clip4cir")):
                            qf, gf, _ = wrapper.forward_query_and_target(r_t, [str(r["text"]) for r in b_recs], p_t, None)
                    return _infonce_from_feats(wrapper, qf, gf, None, false_neg_mask=fn, temp=0.05)

                for step_i in range(start_step, n_steps):
                    if (step_i + 1) % 20 == 0:
                        write_heartbeat(hb_path, f"j13_e16_{model_key}", f"train_{arm}_s{sd}_step{step_i+1}", run_i, total_runs)
                    wrapper.set_train()
                    opt.zero_grad()

                    if arm == "single_A":
                        for _ in range(2):
                            ba, ord_a, cur_a = _sample_distinct_batch(ord_a, cur_a, micro_bs, rng_samp)
                            la = _batch_loss(tr_a, pos_sets_a, ba) * 0.5
                            la.backward()
                            exp_a += len(ba)
                    elif arm == "single_B":
                        for _ in range(2):
                            bb, ord_b, cur_b = _sample_distinct_batch(ord_b, cur_b, micro_bs, rng_samp)
                            lb = _batch_loss(tr_b, pos_sets_b, bb) * 0.5
                            lb.backward()
                            exp_b += len(bb)
                    elif arm == "mixed_AB":
                        ba, ord_a, cur_a = _sample_distinct_batch(ord_a, cur_a, micro_bs, rng_samp)
                        bb, ord_b, cur_b = _sample_distinct_batch(ord_b, cur_b, micro_bs, rng_samp)
                        la = _batch_loss(tr_a, pos_sets_a, ba) * 0.5
                        la.backward()
                        lb = _batch_loss(tr_b, pos_sets_b, bb) * 0.5
                        lb.backward()
                        exp_a += len(ba)
                        exp_b += len(bb)
                    elif arm == "pcgrad_AB":
                        ba, ord_a, cur_a = _sample_distinct_batch(ord_a, cur_a, micro_bs, rng_samp)
                        bb, ord_b, cur_b = _sample_distinct_batch(ord_b, cur_b, micro_bs, rng_samp)
                        la = _batch_loss(tr_a, pos_sets_a, ba)
                        raw_ga = torch.autograd.grad(la, train_params, allow_unused=True)
                        ga = [g if g is not None else torch.zeros_like(p) for g, p in zip(raw_ga, train_params)]
                        lb = _batch_loss(tr_b, pos_sets_b, bb)
                        raw_gb = torch.autograd.grad(lb, train_params, allow_unused=True)
                        gb = [g if g is not None else torch.zeros_like(p) for g, p in zip(raw_gb, train_params)]
                        cos_v = _pcgrad_step(train_params, ga, gb, rng_samp)
                        cos_hist.append(cos_v)
                        exp_a += len(ba)
                        exp_b += len(bb)

                    torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                    opt.step()
                    sched.step()

                    if (step_i + 1) % 60 == 0 or (step_i + 1) == n_steps:
                        # Dev eval on corpus_val (4,579)
                        wrapper.set_eval()
                        with torch.no_grad():
                            if vit_cache is not None:
                                m = wrapper.model
                                g_acc = []
                                for s_v in range(0, len(val_c_ids), 256):
                                    ve = m.ln_vision(vit_cache.get_batch(val_c_ids[s_v:s_v + 256], dev).float()).float()
                                    ia = torch.ones(ve.size()[:-1], dtype=torch.long, device=dev)
                                    qt = m.query_tokens.expand(ve.shape[0], -1, -1)
                                    qo = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=ve, encoder_attention_mask=ia, return_dict=True).last_hidden_state
                                    g_acc.append(F.normalize(m.vision_proj(qo), dim=-1).float().cpu())
                                gf_val = torch.cat(g_acc, dim=0)
                            else:
                                gf_val = wrapper.encode_images_eval(val_c_paths, bs=192, num_workers=2)
                            from workbench.probes_v2.train_v2 import _encode_qry_fast
                            qf_val = _encode_qry_fast(
                                wrapper,
                                [str(r["ref_id"]) for r in val_ab],
                                [str(PP_DIR / r["ref_image_rel"]) for r in val_ab],
                                [str(r["text"]) for r in val_ab],
                                vit_cache,
                                num_workers=2,
                            )
                            s_val = wrapper.score_eval(qf_val, gf_val)
                        val_aps_a: List[float] = []
                        val_aps_b: List[float] = []
                        for qi, qr in enumerate(val_ab):
                            ap = float(compute_query_retrieval_metrics(s_val[qi], val_c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=True)["ap_at_k"])
                            qdom = str(qr.get("metadata", {}).get("l1_interest") or "UNKNOWN")
                            if qdom == dom_a:
                                val_aps_a.append(ap)
                            elif qdom == dom_b:
                                val_aps_b.append(ap)
                        mean_a = float(np.mean(val_aps_a)) if val_aps_a else 0.0
                        mean_b = float(np.mean(val_aps_b)) if val_aps_b else 0.0
                        if arm == "single_A":
                            dev_sc = mean_a
                        elif arm == "single_B":
                            dev_sc = mean_b
                        else:
                            dev_sc = 0.5 * (mean_a + mean_b)
                        if dev_sc >= best_dev_score:
                            best_dev_score = dev_sc
                            torch.save({"model": model_key, "arm": arm, "seed": sd, "init_hash": init_hash, "best_state": _trainable_state_dict(wrapper)}, best_p)
                        torch.save({
                            "init_hash": init_hash,
                            "next_step": step_i + 1,
                            "exp_a": exp_a,
                            "exp_b": exp_b,
                            "best_dev_score": best_dev_score,
                            "cos_hist": cos_hist,
                            "ord_a": ord_a,
                            "ord_b": ord_b,
                            "cur_a": cur_a,
                            "cur_b": cur_b,
                            "rng_samp_state": rng_samp.getstate(),
                            "trainable_state": _trainable_state_dict(wrapper),
                            "optimizer_state": opt.state_dict(),
                            "scheduler_state": sched.state_dict(),
                            "rng_state": _rng_snap(),
                        }, res_p)

                if res_p.exists():
                    res_p.unlink()
                rm = {
                    "model": model_key,
                    "arm": arm,
                    "seed": sd,
                    "init_hash": init_hash,
                    "n_steps": n_steps,
                    "exposures_A": exp_a,
                    "exposures_B": exp_b,
                    "unique_train_A": len(tr_a),
                    "unique_train_B": len(tr_b),
                    "best_dev_val_noref_map10": best_dev_score,
                    "grad_cosines": cos_hist,
                }
                atomic_write_json(done_p, rm)
                run_meta[(arm, sd)] = rm
                grad_cosine_logs[arm].extend(cos_hist)
                ckpts_to_eval.append((arm, sd, best_p))
                del opt, sched, train_params
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Full PinPoint corpus_full=109,598 eval across init + all 12 best_dev checkpoints
        if wrapper.is_multivec:
            eval_map = _stream_pp_full_eval_blip2(wrapper, ckpts_to_eval, test_ab, pp["corpus_ids"], pp["corpus_paths"], dom_a, dom_b, model_key, hb_path)
        else:
            eval_map = _eval_pp_clip4cir(wrapper, ckpts_to_eval, test_ab, pp["corpus_ids"], pp["corpus_paths"], dom_a, dom_b, hb_path)

        all_pq_rows: List[Dict[str, Any]] = []
        runs_report = []
        for (arm, sd), (summ, pq) in sorted(eval_map.items()):
            all_pq_rows.extend(pq)
            if arm != "init":
                runs_report.append({**run_meta[(arm, sd)], "test_metrics": summ})

        paired_deltas = []
        for sd in E16_SEEDS:
            m_sa = eval_map[("single_A", sd)][0]["domain_A"]["noref_mAP@10"]
            m_sb = eval_map[("single_B", sd)][0]["domain_B"]["noref_mAP@10"]
            m_mx_a = eval_map[("mixed_AB", sd)][0]["domain_A"]["noref_mAP@10"]
            m_mx_b = eval_map[("mixed_AB", sd)][0]["domain_B"]["noref_mAP@10"]
            m_pc_a = eval_map[("pcgrad_AB", sd)][0]["domain_A"]["noref_mAP@10"]
            m_pc_b = eval_map[("pcgrad_AB", sd)][0]["domain_B"]["noref_mAP@10"]
            paired_deltas.append({
                "seed": sd,
                "mixed_minus_singleA_on_A": m_mx_a - m_sa,
                "mixed_minus_singleB_on_B": m_mx_b - m_sb,
                "pcgrad_minus_mixed_on_A": m_pc_a - m_mx_a,
                "pcgrad_minus_mixed_on_B": m_pc_b - m_mx_b,
            })

        pc_cos = grad_cosine_logs.get("pcgrad_AB", [])
        atomic_write_jsonl(out_dir / f"j13_{model_key}_per_query.jsonl", all_pq_rows)
        atomic_write_json(out_dir / f"j13_{model_key}_summary.json", {
            "protocol": PROTOCOL_VERSION,
            "timestamp_utc": utc_now_iso(),
            "model": model_key,
            "init_description": J13_INIT_PROVENANCE.get(model_key, model_key),
            "domains": {"domain_a": dom_a, "domain_b": dom_b, "unique_train_a": len(tr_a), "unique_train_b": len(tr_b)},
            "init_hash": init_hash,
            "hash_scope": "full_tensor_key_shape_dtype_bytes",
            "init_test_metrics": eval_map[("init", -1)][0],
            "runs": runs_report,
            "grad_cosine_stats": {
                "n_batches": len(pc_cos),
                "mean": float(np.mean(pc_cos)) if pc_cos else None,
                "std": float(np.std(pc_cos)) if pc_cos else None,
                "pct_negative": float(np.mean(np.asarray(pc_cos) < 0.0)) if pc_cos else None,
            },
            "transfer_contrasts": {
                "per_seed": paired_deltas,
                "mean_mixed_minus_singleA_on_A": float(np.mean([x["mixed_minus_singleA_on_A"] for x in paired_deltas])),
                "mean_mixed_minus_singleB_on_B": float(np.mean([x["mixed_minus_singleB_on_B"] for x in paired_deltas])),
                "mean_pcgrad_minus_mixed_on_A": float(np.mean([x["pcgrad_minus_mixed_on_A"] for x in paired_deltas])),
                "mean_pcgrad_minus_mixed_on_B": float(np.mean([x["pcgrad_minus_mixed_on_B"] for x in paired_deltas])),
            },
            "exposure_note": "Per-domain exposure matched (3,840 A and 3,840 B), NOT total compute matched (mixed takes 240 steps vs single 120).",
        })
        write_heartbeat(hb_path, f"j13_e16_{model_key}", "done", total_runs, total_runs)
        print(f"[J13-{model_key}] Completed 12 E16 runs + full 109,598 PinPoint eval.", flush=True)
    finally:
        if img_pool is not None:
            img_pool.shutdown(wait=True)
        if vit_cache is not None:
            try:
                vit_cache.close()
            finally:
                shutil.rmtree(tv_cache_dir, ignore_errors=True)


def recompute_j13_contrasts_from_per_query(
    pq_paths: Dict[str, Path],
    domain_a: str,
    domain_b: str,
    n_boot: int = DEFAULT_BOOT_N,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Recompute PinPoint 2-domain paired query-cluster CIs and seed variance purely on CPU."""
    contrasts_out: Dict[str, Any] = {}
    neg_transfer_hits: List[Dict[str, Any]] = []

    for mk in ("clip4cir", "conesep", "sprc"):
        pq_p = pq_paths.get(mk)
        if pq_p is None or not pq_p.is_file():
            continue
        rows = _iter_jsonl_any(pq_p)
        by_dom_arm_seed: Dict[Tuple[str, str, int], Dict[str, Tuple[Dict[str, float], str]]] = defaultdict(dict)
        for r in rows:
            dom = str(r["domain"])
            arm = str(r["arm"])
            sd = int(r["seed"])
            qid = str(r["query_id"])
            gid = str(r["group_id"])
            by_dom_arm_seed[(dom, arm, sd)][qid] = ({
                "noref_ap10": float(r["noref_ap10"]),
                "raw_ap10": float(r["raw_ap10"]),
                "ref_copy1": float(r["ref_copy1"]),
            }, gid)

        def _extract(dom: str, arm: str, metric: str) -> Dict[int, Dict[str, Tuple[float, str]]]:
            return {
                sd: {qid: (vals[0][metric], vals[1]) for qid, vals in by_dom_arm_seed[(dom, arm, sd)].items()}
                for sd in E16_SEEDS
            }

        mx_sa_a = compute_two_way_paired_stats(_extract(domain_a, "mixed_AB", "noref_ap10"), _extract(domain_a, "single_A", "noref_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        mx_sb_b = compute_two_way_paired_stats(_extract(domain_b, "mixed_AB", "noref_ap10"), _extract(domain_b, "single_B", "noref_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        pc_mx_a = compute_two_way_paired_stats(_extract(domain_a, "pcgrad_AB", "noref_ap10"), _extract(domain_a, "mixed_AB", "noref_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        pc_mx_b = compute_two_way_paired_stats(_extract(domain_b, "pcgrad_AB", "noref_ap10"), _extract(domain_b, "mixed_AB", "noref_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        mx_sa_raw_a = compute_two_way_paired_stats(_extract(domain_a, "mixed_AB", "raw_ap10"), _extract(domain_a, "single_A", "raw_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        mx_sb_raw_b = compute_two_way_paired_stats(_extract(domain_b, "mixed_AB", "raw_ap10"), _extract(domain_b, "single_B", "raw_ap10"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        mx_sa_ref_a = compute_two_way_paired_stats(_extract(domain_a, "mixed_AB", "ref_copy1"), _extract(domain_a, "single_A", "ref_copy1"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)
        mx_sb_ref_b = compute_two_way_paired_stats(_extract(domain_b, "mixed_AB", "ref_copy1"), _extract(domain_b, "single_B", "ref_copy1"), E16_SEEDS, n_boot=n_boot, boot_seed=boot_seed)

        for label_c, st_obj in [("mixed_minus_singleA_on_A", mx_sa_a), ("mixed_minus_singleB_on_B", mx_sb_b)]:
            if (
                float(st_obj["seed_avg_query_cluster"]["delta"]) < -0.01
                and float(st_obj["seed_avg_query_cluster"]["ci_high"]) < 0.0
                and float(st_obj["training_seed"]["seed_t95_ci_high"]) < 0.0
            ):
                neg_transfer_hits.append({"model": mk, "contrast": label_c, "delta": st_obj["seed_avg_query_cluster"]["delta"]})

        per_seed_legacy = []
        for sd in E16_SEEDS:
            sk = str(sd)
            per_seed_legacy.append({
                "seed": sd,
                "mixed_minus_singleA_on_A": mx_sa_a["per_seed"][sk]["delta"],
                "mixed_minus_singleB_on_B": mx_sb_b["per_seed"][sk]["delta"],
                "pcgrad_minus_mixed_on_A": pc_mx_a["per_seed"][sk]["delta"],
                "pcgrad_minus_mixed_on_B": pc_mx_b["per_seed"][sk]["delta"],
            })

        contrasts_out[mk] = {
            "init_description": J13_INIT_PROVENANCE[mk],
            "per_seed": per_seed_legacy,
            "mean_mixed_minus_singleA_on_A": mx_sa_a["training_seed"]["mean"],
            "mean_mixed_minus_singleB_on_B": mx_sb_b["training_seed"]["mean"],
            "mean_pcgrad_minus_mixed_on_A": pc_mx_a["training_seed"]["mean"],
            "mean_pcgrad_minus_mixed_on_B": pc_mx_b["training_seed"]["mean"],
            "mixed_minus_singleA_on_A_stats": mx_sa_a,
            "mixed_minus_singleB_on_B_stats": mx_sb_b,
            "pcgrad_minus_mixed_on_A_stats": pc_mx_a,
            "pcgrad_minus_mixed_on_B_stats": pc_mx_b,
            "raw_ap10_mixed_minus_singleA_on_A_stats": mx_sa_raw_a,
            "raw_ap10_mixed_minus_singleB_on_B_stats": mx_sb_raw_b,
            "ref_copy1_mixed_minus_singleA_on_A_stats": mx_sa_ref_a,
            "ref_copy1_mixed_minus_singleB_on_B_stats": mx_sb_ref_b,
        }

    return {
        "contrasts": contrasts_out,
        "strict_negative_transfer_gate": {
            "rule": "Requires >= 1 (model, domain) with noref_mAP@10 delta < -0.01 AND query_cluster ci_high < 0 AND seed_t95_ci_high < 0",
            "hits": neg_transfer_hits,
            "passes": len(neg_transfer_hits) > 0,
        },
    }


def run_aggregate(run_root: Path) -> None:
    out_dir = run_root / "j13_e16"
    dom_lock = read_json(run_root / "manifest/j13_domain_lock.json")
    dom_a = str(dom_lock["domain_a"])
    dom_b = str(dom_lock["domain_b"])
    models_out: Dict[str, Any] = {}
    pq_paths: Dict[str, Path] = {}
    for mk in ("clip4cir", "conesep", "sprc"):
        sp = out_dir / f"j13_{mk}_summary.json"
        if sp.is_file():
            d = read_json(sp)
            d["init_description"] = J13_INIT_PROVENANCE[mk]
            if d.get("hash_scope") != "full_tensor_key_shape_dtype_bytes":
                d["init_hash_scope"] = LEGACY_HASH_NOTE
            models_out[mk] = d
        pq_p = out_dir / f"j13_{mk}_per_query.jsonl"
        if pq_p.is_file():
            pq_paths[mk] = pq_p

    recomp = recompute_j13_contrasts_from_per_query(pq_paths, dom_a, dom_b, n_boot=DEFAULT_BOOT_N, boot_seed=DEFAULT_BOOT_SEED)
    atomic_write_json(out_dir / "j13_e16_aggregate_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "provenance": "CPU_recomputed_from_j13_per_query_jsonl",
        "init_provenance": J13_INIT_PROVENANCE,
        "legacy_init_hash_scope": LEGACY_HASH_NOTE,
        "domains": {"domain_a": dom_a, "domain_b": dom_b},
        "models": models_out,
        "contrasts": recomp["contrasts"],
        "strict_negative_transfer_gate": recomp["strict_negative_transfer_gate"],
        "scope_note": "Diagnostic applies strictly to locked domain pair under InfoNCE (Domain B has n_groups=10 ref clusters -> wide cluster CIs); does not generalize to demographic fairness (skin-tone missingness not VLM-imputed).",
    })
    print(f"[J13-AGG] Recomputed E16 paired cluster CIs & seed variance on CPU: neg_transfer={recomp['strict_negative_transfer_gate']['passes']}.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J13 E16 Controlled Transfer")
    ap.add_argument("--mode", choices=["train_model", "aggregate"], required=True)
    ap.add_argument("--model", choices=["clip4cir", "conesep", "sprc"], default="clip4cir")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--micro-bs", type=int, default=DEFAULT_MICRO_BS)
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "train_model":
        run_train_model(args.model, Path(args.run_root), micro_bs=args.micro_bs, hb_path=hb)
    else:
        run_aggregate(Path(args.run_root))


if __name__ == "__main__":
    main()
