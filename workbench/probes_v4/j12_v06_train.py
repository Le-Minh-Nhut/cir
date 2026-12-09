"""J12: Controlled V06 training (3 models x 3 seeds x 3 arms = 27 runs) on locked all-sibling caliper-0.06 support."""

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
    EDIR_DIR,
    _TrainableCIR,
    _det_hash_int,
    _open_rgb,
    _seed_all,
)
from workbench.probes_v2.train_v2 import (  # noqa: E402
    FrozenViTMemmap,
    _ImgPreprocDS,
    _build_active_en_mask,
    _build_fn_mask,
    _encode_gal_fast,
    _encode_qry_fast,
    _forward_blip2_from_vit,
    _infonce_from_feats,
)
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
    sha256_json,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_edir_bundle  # noqa: E402

V06_ARMS = ("rand_other_25pct", "hard_other_matched_25pct", "hard_samescene_matched_25pct")
V06_SEEDS = (42, 43, 44)
TOTAL_OPT_STEPS = 200
EFFECTIVE_BATCH = 32
DEFAULT_MICRO_BS = 16

INIT_PROVENANCE: Dict[str, str] = {
    "clip4cir": "pretrained_openai_clip_rn50x4_plus_fresh_random_combiner (NOT fine-tuned CIR checkpoint; dynamic_scalar~0.5 zero-shot-like additive init)",
    "conesep": "blip2_pretrain_conesep_prompt_load (BLIP-2 pretrain weights + ConeSep prompt_load; NOT fine-tuned on EDIR)",
    "sprc": "blip2_cir_align_prompt_pretrain (BLIP-2 pretrain weights; NOT fine-tuned on EDIR)",
}
LEGACY_HASH_NOTE = "legacy_first_4096_bytes_only_from_commit_18735b7_checkpoints_deleted_not_retroactively_rehashed"


def _rng_snap() -> Dict[str, Any]:
    d = {"py": random.getstate(), "np": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        d["torch_cuda"] = torch.cuda.get_rng_state_all()
    return d


def _rng_rest(d: Dict[str, Any]) -> None:
    random.setstate(d["py"])
    np.random.set_state(d["np"])
    torch.set_rng_state(d["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in d:
        torch.cuda.set_rng_state_all(d["torch_cuda"])


def _trainable_state_dict(wrapper: _TrainableCIR) -> Dict[str, Any]:
    return wrapper.snapshot_state()


def _load_trainable_state_dict(wrapper: _TrainableCIR, sd: Dict[str, Any]) -> None:
    if wrapper.model_key == "clip4cir":
        wrapper.clip_model.load_state_dict(sd["clip"], strict=True)
        wrapper.combiner.load_state_dict(sd["comb"], strict=True)
    else:
        wrapper.model.load_state_dict(sd, strict=False)


def _hash_tensor_dict(h: Any, prefix: str, td: Dict[str, Any]) -> None:
    for k, v in sorted(td.items()):
        t = v.detach().cpu().contiguous() if isinstance(v, torch.Tensor) else torch.as_tensor(v).cpu().contiguous()
        h.update(f"{prefix}{k}".encode("utf-8") + b"\0")
        h.update(repr(tuple(t.shape)).encode("utf-8") + b"\0" + str(t.dtype).encode("utf-8") + b"\0")
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b""
        h.update(len(raw).to_bytes(8, "little") + raw)


def _state_hash(sd: Dict[str, Any]) -> str:
    """Hash full parameter state (key, shape, dtype, all tensor bytes; safe for 0-D scalars/bf16/fp16/empty)."""
    import hashlib
    h = hashlib.sha256()
    if "clip" in sd and "comb" in sd:
        for grp in ("clip", "comb"):
            _hash_tensor_dict(h, f"{grp}.", sd[grp])
    else:
        _hash_tensor_dict(h, "", sd)
    return h.hexdigest()


def _make_opt_and_sched(wrapper: _TrainableCIR) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    if wrapper.model_key == "clip4cir":
        params = [
            {"params": wrapper.clip_model.parameters(), "lr": wrapper.clip_lr},
            {"params": wrapper.combiner.parameters(), "lr": wrapper.lr},
        ]
    else:
        params = [p for p in wrapper.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=wrapper.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _step: 1.0)
    return opt, sched


@torch.no_grad()
def _eval_edir_detailed(
    wrapper: _TrainableCIR,
    queries: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    c_paths: Sequence[str],
    vit_cache: Optional[FrozenViTMemmap],
    precomputed_g_feats: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    g_feats = precomputed_g_feats if precomputed_g_feats is not None else _encode_gal_fast(wrapper, list(c_ids), list(c_paths), vit_cache, num_workers=4)
    q_feats = _encode_qry_fast(
        wrapper,
        [str(r["ref_id"]) for r in queries],
        [str(EDIR_DIR / r["ref_image_rel"]) for r in queries],
        [str(r["text"]) for r in queries],
        vit_cache,
        num_workers=4,
    )
    sims = wrapper.score_eval(q_feats, g_feats)
    c2i = {str(c): i for i, c in enumerate(c_ids)}
    c_stems = [Path(str(c)).stem.rsplit("_", 1)[0] for c in c_ids]
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for idx_c, st in enumerate(c_stems):
        stem2idxs[st].append(idx_c)

    pq_rows: List[Dict[str, Any]] = []
    lex_order = sorted(range(len(c_ids)), key=lambda i: c_ids[i])
    cid_lex_rank = np.empty(len(c_ids), dtype=np.int64)
    for lr_i, orig_i in enumerate(lex_order):
        cid_lex_rank[orig_i] = lr_i

    r1 = r10 = sc1 = fws = 0
    for qi, qr in enumerate(queries):
        pid = str(qr["positive_ids"][0])
        pi = c2i[pid]
        stem = str(qr["metadata"]["stem_base"])
        row = sims[qi]
        p_sc = float(row[pi])
        rank = 1 + int(np.sum(row > p_sc)) + int(np.sum((row == p_sc) & (cid_lex_rank < cid_lex_rank[pi])))
        max_sc = float(np.max(row))
        top_cands = np.flatnonzero(row == max_sc)
        top1_i = int(min(top_cands.tolist(), key=lambda i: int(cid_lex_rank[i])))
        is_r1 = 1 if rank == 1 else 0
        is_r10 = 1 if rank <= 10 else 0
        is_sc1 = 1 if c_stems[top1_i] == stem else 0
        sc_idxs = stem2idxs[stem]
        sc_vals = row[sc_idxs]
        sc_max = float(np.max(sc_vals))
        best_ws = min((i for i in sc_idxs if float(row[i]) == sc_max), key=lambda i: int(cid_lex_rank[i]))
        is_fws = 1 if best_ws == pi else 0
        r1 += is_r1
        r10 += is_r10
        sc1 += is_sc1
        fws += is_fws
        pq_rows.append({
            "query_id": str(qr["query_id"]),
            "group_id": stem,
            "category": str(qr["category"]),
            "best_pos_rank": rank,
            "r1": float(is_r1),
            "r10": float(is_r10),
            "scene_at_1": float(is_sc1),
            "fws_r1": float(is_fws),
        })
    nq = max(len(queries), 1)
    summary = {"n_queries": len(queries), "R@1": r1 / nq, "R@10": r10 / nq, "Scene@1": sc1 / nq, "ForcedWithinScene_R@1": fws / nq}
    return summary, pq_rows


def _load_ckpt_state(path: Path) -> Dict[str, Any]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(d, dict):
        if "best_state" in d:
            return d["best_state"]
        if "state" in d:
            return d["state"]
    return d


def _stream_edir_eval_multi(
    wrapper: _TrainableCIR,
    ckpts: Sequence[Tuple[str, int, str, Path]],
    test_q: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    c_paths: Sequence[str],
    hb_path: Optional[str] = None,
    job_name: str = "j12_v06",
) -> Dict[Tuple[str, int, str], Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Single streamed EVA-ViT-g pass over 28,645 EDIR gallery images per group, disk-backed ckpts."""
    m = wrapper.model
    wrapper.set_eval()
    out: Dict[Tuple[str, int, str], Tuple[Dict[str, Any], List[Dict[str, Any]]]] = {}
    grp_size = 4
    n_groups = max(1, (len(ckpts) + grp_size - 1) // grp_size)
    for g_idx, s_idx in enumerate(range(0, len(ckpts), grp_size)):
        grp = ckpts[s_idx:s_idx + grp_size]
        grp_states = [_load_ckpt_state(p) for _, _, _, p in grp]
        gal_acc: Dict[int, List[torch.Tensor]] = {gi: [] for gi in range(len(grp))}
        dl = DataLoader(_ImgPreprocDS(c_paths, wrapper.preprocess), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
        n_batches = max(1, len(dl))
        with torch.no_grad():
            for bi, imgs in enumerate(dl):
                if bi % 25 == 0:
                    write_heartbeat(hb_path, job_name, f"stream_gal_g{g_idx+1}_{n_groups}_b{bi}", bi, n_batches)
                imgs = imgs.to(wrapper.device, non_blocking=True)
                with m.maybe_autocast():
                    ve = m.visual_encoder(imgs)
                for gi, sd_state in enumerate(grp_states):
                    _load_trainable_state_dict(wrapper, sd_state)
                    wrapper.set_eval()
                    ln_v = m.ln_vision(ve.float()).float()
                    ia = torch.ones(ln_v.size()[:-1], dtype=torch.long, device=wrapper.device)
                    qt = m.query_tokens.expand(ln_v.shape[0], -1, -1)
                    qo = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=ln_v, encoder_attention_mask=ia, return_dict=True).last_hidden_state
                    f = F.normalize(m.vision_proj(qo), dim=-1).half().cpu()
                    gal_acc[gi].append(f)
        for gi, (arm, sd, st_name, _) in enumerate(grp):
            write_heartbeat(hb_path, job_name, f"stream_qry_{arm}_s{sd}_{st_name}", s_idx + gi, max(1, len(ckpts)))
            _load_trainable_state_dict(wrapper, grp_states[gi])
            g_feats = torch.cat(gal_acc[gi], dim=0).float()
            summ, pq = _eval_edir_detailed(wrapper, test_q, c_ids, c_paths, vit_cache=None, precomputed_g_feats=g_feats)
            out[(arm, sd, st_name)] = (summ, pq)
            del g_feats
        del grp_states, gal_acc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def run_train_model(model_key: str, run_root: Path, micro_bs: int, hb_path: Optional[str]) -> None:
    from workbench.probes.cohort import MODEL_BY_KEY
    for p in MODEL_BY_KEY[model_key].pythonpath.split(os.pathsep):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    if micro_bs != DEFAULT_MICRO_BS:
        raise RuntimeError(f"J12 semantic guardrail: micro_bs={micro_bs} changes in-batch negative count vs 16; blocked instead of silently changing objective.")

    out_dir = run_root / "j12_v06"
    ckpt_root = out_dir / "checkpoints" / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sup = read_json(run_root / "manifest/v06_edir_all_sibling_support.json")
    records = sup["retained_records"]
    edir = load_edir_bundle()
    img_map = edir["img_path_map"]
    val_q = edir["val"]
    test_q = edir["test"]
    val_c_ids = edir["corpus_val_ids"]
    val_c_paths = [img_map[i] for i in val_c_ids]
    full_c_ids = edir["corpus_ids"]
    full_c_paths = edir["corpus_paths"]

    # Map query negatives by arm
    pos_sets = [{str(r["pos_id"])} for r in records]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = _TrainableCIR(model_key, dev)
    wrapper.reset_to_init()
    init_state = _trainable_state_dict(wrapper)
    init_hash = _state_hash(init_state)
    del init_state
    gc.collect()

    # Train+val-only frozen ViT cache for BLIP-2 models (~2.5 GiB, cleaned when model completes!)
    tv_cache_dir = out_dir / f"tmp_vit_cache_{model_key}"
    vit_cache: Optional[FrozenViTMemmap] = None
    if wrapper.is_multivec:
        needed_ids = set(val_c_ids)
        for r in val_q:
            needed_ids.add(str(r["ref_id"]))
        for r in records:
            for k in ("ref_id", "pos_id", "sib_id", "oth_hard_id", "rand_other_id"):
                needed_ids.add(str(r[k]))
        needed_map = {
            iid: (img_map[iid] if iid in img_map else str(EDIR_DIR / f"imgs_mc/{iid}"))
            for iid in needed_ids
            if (iid in img_map or (EDIR_DIR / f"imgs_mc/{iid}").is_file())
        }
        # Also include val ref paths directly
        for r in val_q:
            needed_map[str(r["ref_id"])] = str(EDIR_DIR / r["ref_image_rel"])
        for r in records:
            needed_map[str(r["ref_id"])] = str(EDIR_DIR / f"imgs_mc/{r['ref_id']}")
        vit_cache = FrozenViTMemmap(tv_cache_dir, needed_map, wrapper, num_workers=4)

    try:
        # Evaluate init baseline once
        write_heartbeat(hb_path, f"j12_v06_{model_key}", "init_eval", 0, 10)
        wrapper.reset_to_init()
        init_val_sum, _ = _eval_edir_detailed(wrapper, val_q, val_c_ids, val_c_paths, vit_cache)
        init_test_sum, init_test_pq = _eval_edir_detailed(wrapper, test_q, full_c_ids, full_c_paths, vit_cache=None)

        ckpt_to_eval: List[Tuple[str, int, str, Path]] = []
        run_meta: Dict[Tuple[str, int], Dict[str, Any]] = {}
        run_idx = 0
        total_runs = len(V06_ARMS) * len(V06_SEEDS)

        for sd in V06_SEEDS:
            # Paired 25% active-negative query mask per seed across all 3 arms!
            rng_m = random.Random(sd)
            active_mask = [rng_m.random() < 0.25 for _ in records]

            for arm in V06_ARMS:
                run_idx += 1
                run_dir = ckpt_root / f"seed{sd}_{arm}"
                run_dir.mkdir(parents=True, exist_ok=True)
                best_ckpt_p = run_dir / "best_dev_trainable.pt"
                ep1_p = run_dir / "ep1_trainable.pt"
                mid_p = run_dir / "mid_trainable.pt"
                resume_ckpt_p = run_dir / "resume_state.pt"
                done_meta_p = run_dir / "run_done.json"

                if done_meta_p.is_file() and best_ckpt_p.is_file():
                    rm = read_json(done_meta_p)
                    run_meta[(arm, sd)] = rm
                    ckpt_to_eval.append((arm, sd, "best_dev", best_ckpt_p))
                    if ep1_p.is_file():
                        ckpt_to_eval.append((arm, sd, "ep1", ep1_p))
                    if mid_p.is_file():
                        ckpt_to_eval.append((arm, sd, "mid", mid_p))
                    continue

                write_heartbeat(hb_path, f"j12_v06_{model_key}", f"train_{arm}_s{sd}", run_idx, total_runs)
                _seed_all(sd)
                wrapper.reset_to_init()
                opt, sched = _make_opt_and_sched(wrapper)

                start_step = 0
                actual_exposures = 0
                best_dev_r1 = -1.0
                dev_hist: List[Dict[str, Any]] = []
                if not best_ckpt_p.is_file():
                    torch.save({"model": model_key, "arm": arm, "seed": sd, "init_hash": init_hash, "best_state": _trainable_state_dict(wrapper)}, best_ckpt_p)

                order: List[int] = []
                cursor = 0
                if resume_ckpt_p.is_file():
                    rk = torch.load(resume_ckpt_p, map_location="cpu", weights_only=False)
                    if rk.get("init_hash") == init_hash:
                        _load_trainable_state_dict(wrapper, rk["trainable_state"])
                        opt.load_state_dict(rk["optimizer_state"])
                        sched.load_state_dict(rk["scheduler_state"])
                        _rng_rest(rk["rng_state"])
                        start_step = int(rk["next_step"])
                        actual_exposures = int(rk["actual_exposures"])
                        best_dev_r1 = float(rk["best_dev_r1"])
                        dev_hist = list(rk.get("dev_hist", []))
                        order = list(rk.get("order", []))
                        cursor = int(rk.get("cursor", 0))
                    del rk
                    gc.collect()

                grad_accum = EFFECTIVE_BATCH // micro_bs  # 2
                n_rec = len(records)
                neg_key = {"rand_other_25pct": "rand_other_id", "hard_other_matched_25pct": "oth_hard_id", "hard_samescene_matched_25pct": "sib_id"}[arm]

                for step_i in range(start_step, TOTAL_OPT_STEPS):
                    if (step_i + 1) % 20 == 0:
                        write_heartbeat(hb_path, f"j12_v06_{model_key}", f"train_{arm}_s{sd}_step{step_i+1}", run_idx, total_runs)
                    wrapper.set_train()
                    opt.zero_grad()
                    step_loss = 0.0
                    for _ga in range(grad_accum):
                        if cursor + micro_bs > len(order):
                            order = list(range(n_rec))
                            random.shuffle(order)
                            cursor = 0
                        b_idx = order[cursor:cursor + micro_bs]
                        cursor += micro_bs
                        batch_recs = [records[i] for i in b_idx]
                        act_rows = [bi for bi, ri in enumerate(b_idx) if active_mask[ri]]
                        en_ids = [str(records[b_idx[bi]][neg_key]) for bi in act_rows]
                        fn_mask = _build_fn_mask([str(r["pos_id"]) for r in batch_recs], [pos_sets[i] for i in b_idx], dev)
                        en_mask = _build_active_en_mask(len(batch_recs), act_rows, dev)

                        if vit_cache is not None:
                            rv = vit_cache.get_batch([str(r["ref_id"]) for r in batch_recs], dev)
                            tv = vit_cache.get_batch([str(r["pos_id"]) for r in batch_recs], dev)
                            nv = vit_cache.get_batch(en_ids, dev) if en_ids else None
                            qf, gf, nf = _forward_blip2_from_vit(wrapper, rv, [str(r["text"]) for r in batch_recs], tv, nv)
                        else:
                            r_t = torch.stack([wrapper.preprocess(_open_rgb(str(EDIR_DIR / f"imgs_mc/{r['ref_id']}"))) for r in batch_recs]).to(dev)
                            p_t = torch.stack([wrapper.preprocess(_open_rgb(img_map[str(r["pos_id"])])) for r in batch_recs]).to(dev)
                            n_t = torch.stack([wrapper.preprocess(_open_rgb(img_map[nid])) for nid in en_ids]).to(dev) if en_ids else None
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda" and model_key == "clip4cir")):
                                qf, gf, nf = wrapper.forward_query_and_target(r_t, [str(r["text"]) for r in batch_recs], p_t, n_t)

                        loss = _infonce_from_feats(wrapper, qf, gf, nf, extra_neg_mask=en_mask, false_neg_mask=fn_mask, temp=0.05) / float(grad_accum)
                        loss.backward()
                        step_loss += float(loss.item())
                        actual_exposures += len(batch_recs)

                    torch.nn.utils.clip_grad_norm_(wrapper.trainable_parameters() if hasattr(wrapper, "trainable_parameters") else [p for g in opt.param_groups for p in g["params"]], 1.0)
                    opt.step()
                    sched.step()

                    if step_i + 1 == 20 and not ep1_p.is_file():
                        torch.save({"state": _trainable_state_dict(wrapper)}, ep1_p)
                    if step_i + 1 == 100 and not mid_p.is_file():
                        torch.save({"state": _trainable_state_dict(wrapper)}, mid_p)

                    if (step_i + 1) % 40 == 0 or step_i + 1 == TOTAL_OPT_STEPS:
                        val_sum, _ = _eval_edir_detailed(wrapper, val_q, val_c_ids, val_c_paths, vit_cache)
                        dev_hist.append({"step": step_i + 1, "loss": step_loss, "val_R@1": val_sum["R@1"], "val_FWS_R@1": val_sum["ForcedWithinScene_R@1"]})
                        if val_sum["R@1"] >= best_dev_r1:
                            best_dev_r1 = float(val_sum["R@1"])
                            torch.save({"model": model_key, "arm": arm, "seed": sd, "init_hash": init_hash, "best_state": _trainable_state_dict(wrapper)}, best_ckpt_p)
                        torch.save({
                            "init_hash": init_hash,
                            "next_step": step_i + 1,
                            "actual_exposures": actual_exposures,
                            "best_dev_r1": best_dev_r1,
                            "dev_hist": dev_hist,
                            "order": order,
                            "cursor": cursor,
                            "trainable_state": _trainable_state_dict(wrapper),
                            "optimizer_state": opt.state_dict(),
                            "scheduler_state": sched.state_dict(),
                            "rng_state": _rng_snap(),
                        }, resume_ckpt_p)

                if resume_ckpt_p.exists():
                    resume_ckpt_p.unlink()
                rm = {
                    "model": model_key,
                    "arm": arm,
                    "seed": sd,
                    "init_hash": init_hash,
                    "steps": TOTAL_OPT_STEPS,
                    "actual_exposures": actual_exposures,
                    "best_dev_val_r1": best_dev_r1,
                    "dev_history": dev_hist,
                }
                atomic_write_json(done_meta_p, rm)
                run_meta[(arm, sd)] = rm
                ckpt_to_eval.append((arm, sd, "best_dev", best_ckpt_p))
                if ep1_p.is_file():
                    ckpt_to_eval.append((arm, sd, "ep1", ep1_p))
                if mid_p.is_file():
                    ckpt_to_eval.append((arm, sd, "mid", mid_p))
                del opt, sched
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Final full-gallery EDIR test evaluation across all collected checkpoints
        write_heartbeat(hb_path, f"j12_v06_{model_key}", "full_gallery_eval", 9, 10)
        all_pq_rows: List[Dict[str, Any]] = []
        for r in init_test_pq:
            all_pq_rows.append({"model": model_key, "arm": "init", "seed": -1, "checkpoint_stage": "init", **r})

        if wrapper.is_multivec:
            eval_map = _stream_edir_eval_multi(wrapper, ckpt_to_eval, test_q, full_c_ids, full_c_paths, hb_path=hb_path, job_name=f"j12_v06_{model_key}")
        else:
            eval_map = {}
            for ci, (arm, sd, st_name, ckpt_p) in enumerate(ckpt_to_eval):
                write_heartbeat(hb_path, f"j12_v06_{model_key}", f"eval_{arm}_s{sd}_{st_name}", ci, max(1, len(ckpt_to_eval)))
                sd_state = _load_ckpt_state(ckpt_p)
                _load_trainable_state_dict(wrapper, sd_state)
                del sd_state
                eval_map[(arm, sd, st_name)] = _eval_edir_detailed(wrapper, test_q, full_c_ids, full_c_paths, vit_cache=None)
                gc.collect()

        runs_report = []
        by_arm_best: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for (arm, sd, st_name), (summ, pq) in sorted(eval_map.items()):
            for r in pq:
                all_pq_rows.append({"model": model_key, "arm": arm, "seed": sd, "checkpoint_stage": st_name, **r})
            if st_name == "best_dev":
                rec = {**run_meta[(arm, sd)], "test_metrics": summ}
                runs_report.append(rec)
                by_arm_best[arm].append(rec)

        # Paired seed-level and query-level contrast: hard_samescene_matched_25pct - hard_other_matched_25pct
        paired_seeds = []
        for sd in V06_SEEDS:
            hs = eval_map[("hard_samescene_matched_25pct", sd, "best_dev")][0]
            ho = eval_map[("hard_other_matched_25pct", sd, "best_dev")][0]
            paired_seeds.append({
                "seed": sd,
                "Scene@1_delta": hs["Scene@1"] - ho["Scene@1"],
                "FWS_R@1_delta": hs["ForcedWithinScene_R@1"] - ho["ForcedWithinScene_R@1"],
                "R@1_delta": hs["R@1"] - ho["R@1"],
                "R@10_delta": hs["R@10"] - ho["R@10"],
            })

        atomic_write_jsonl(out_dir / f"j12_{model_key}_per_query.jsonl", all_pq_rows)
        atomic_write_json(out_dir / f"j12_{model_key}_summary.json", {
            "protocol": PROTOCOL_VERSION,
            "timestamp_utc": utc_now_iso(),
            "model": model_key,
            "init_description": INIT_PROVENANCE.get(model_key, model_key),
            "init_hash": init_hash,
            "hash_scope": "full_tensor_key_shape_dtype_bytes",
            "support_n": len(records),
            "init_val_metrics": init_val_sum,
            "init_test_metrics": init_test_sum,
            "runs": runs_report,
            "paired_contrast_hard_same_minus_hard_other": {
                "per_seed": paired_seeds,
                "mean_Scene@1_delta": float(np.mean([x["Scene@1_delta"] for x in paired_seeds])),
                "mean_FWS_R@1_delta": float(np.mean([x["FWS_R@1_delta"] for x in paired_seeds])),
                "mean_R@1_delta": float(np.mean([x["R@1_delta"] for x in paired_seeds])),
                "mean_R@10_delta": float(np.mean([x["R@10_delta"] for x in paired_seeds])),
            },
            "negative_validity_scope": "Non-designated candidates matched via CLIP covariates in corpus_train; not human semantic negatives.",
        })
        write_heartbeat(hb_path, f"j12_v06_{model_key}", "done", 10, 10)
        for _arm, _sd, _st, _p in ckpt_to_eval:
            if _st in ("ep1", "mid") and _p.exists():
                _p.unlink()
        print(f"[J12-{model_key}] Completed 9 training runs + full EDIR test eval.", flush=True)
    finally:
        if vit_cache is not None:
            try:
                vit_cache.close()
            finally:
                shutil.rmtree(tv_cache_dir, ignore_errors=True)


def _iter_jsonl_any(path: Path) -> List[Dict[str, Any]]:
    import gzip
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def recompute_j12_contrasts_from_per_query(
    pq_paths: Dict[str, Path],
    n_boot: int = DEFAULT_BOOT_N,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Recompute paired query-cluster CIs, seed variance, and stage trajectories purely on CPU."""
    contrasts_out: Dict[str, Any] = {}
    trajectories_out: Dict[str, Any] = {}
    strict_pass_models: List[str] = []

    for mk in ("clip4cir", "conesep", "sprc"):
        pq_p = pq_paths.get(mk)
        if pq_p is None or not pq_p.is_file():
            continue
        rows = _iter_jsonl_any(pq_p)
        by_stage_arm_seed: Dict[Tuple[str, str, int], Dict[str, Tuple[Dict[str, float], str]]] = defaultdict(dict)
        for r in rows:
            st = str(r["checkpoint_stage"])
            arm = str(r["arm"])
            sd = int(r["seed"])
            qid = str(r["query_id"])
            gid = str(r["group_id"])
            metrics = {
                "FWS_R@1": float(r["fws_r1"]),
                "Scene@1": float(r["scene_at_1"]),
                "R@1": 1.0 if float(r.get("r1", 1.0 if int(r["best_pos_rank"]) == 1 else 0.0)) > 0.5 else 0.0,
                "R@10": 1.0 if float(r.get("r10", 1.0 if int(r["best_pos_rank"]) <= 10 else 0.0)) > 0.5 else 0.0,
            }
            by_stage_arm_seed[(st, arm, sd)][qid] = (metrics, gid)

        def _extract_metric_map(arm_name: str, metric_key: str) -> Dict[int, Dict[str, Tuple[float, str]]]:
            return {
                sd: {qid: (vals[0][metric_key], vals[1]) for qid, vals in by_stage_arm_seed[("best_dev", arm_name, sd)].items()}
                for sd in V06_SEEDS
            }

        fws_stats = compute_two_way_paired_stats(
            _extract_metric_map("hard_samescene_matched_25pct", "FWS_R@1"),
            _extract_metric_map("hard_other_matched_25pct", "FWS_R@1"),
            V06_SEEDS, n_boot=n_boot, boot_seed=boot_seed,
        )
        scene_stats = compute_two_way_paired_stats(
            _extract_metric_map("hard_samescene_matched_25pct", "Scene@1"),
            _extract_metric_map("hard_other_matched_25pct", "Scene@1"),
            V06_SEEDS, n_boot=n_boot, boot_seed=boot_seed,
        )
        r1_stats = compute_two_way_paired_stats(
            _extract_metric_map("hard_samescene_matched_25pct", "R@1"),
            _extract_metric_map("hard_other_matched_25pct", "R@1"),
            V06_SEEDS, n_boot=n_boot, boot_seed=boot_seed,
        )
        r10_stats = compute_two_way_paired_stats(
            _extract_metric_map("hard_samescene_matched_25pct", "R@10"),
            _extract_metric_map("hard_other_matched_25pct", "R@10"),
            V06_SEEDS, n_boot=n_boot, boot_seed=boot_seed,
        )
        vs_rand_fws = compute_two_way_paired_stats(
            _extract_metric_map("hard_samescene_matched_25pct", "FWS_R@1"),
            _extract_metric_map("rand_other_25pct", "FWS_R@1"),
            V06_SEEDS, n_boot=n_boot, boot_seed=boot_seed,
        )

        # Strict F14 promotion check: mean >= +2pp AND query-cluster CI > 0 AND all seeds > 0 AND seed t_95% CI > 0
        q_ok = float(fws_stats["seed_avg_query_cluster"]["delta"]) >= 0.02 and float(fws_stats["seed_avg_query_cluster"]["ci_low"]) > 0.0
        t_seed = fws_stats["training_seed"]
        s_ok = (int(t_seed["n_seeds_positive"]) == int(t_seed["n_seeds"])) and (float(t_seed["seed_t95_ci_low"]) > 0.0)
        strict_pass = bool(q_ok and s_ok)
        if strict_pass:
            strict_pass_models.append(mk)

        per_seed_legacy = []
        for sd in V06_SEEDS:
            sk = str(sd)
            per_seed_legacy.append({
                "seed": sd,
                "Scene@1_delta": scene_stats["per_seed"][sk]["delta"],
                "FWS_R@1_delta": fws_stats["per_seed"][sk]["delta"],
                "R@1_delta": r1_stats["per_seed"][sk]["delta"],
                "R@10_delta": r10_stats["per_seed"][sk]["delta"],
            })

        contrasts_out[mk] = {
            "init_description": INIT_PROVENANCE[mk],
            "per_seed": per_seed_legacy,
            "mean_Scene@1_delta": scene_stats["training_seed"]["mean"],
            "mean_FWS_R@1_delta": fws_stats["training_seed"]["mean"],
            "mean_R@1_delta": r1_stats["training_seed"]["mean"],
            "mean_R@10_delta": r10_stats["training_seed"]["mean"],
            "fws_r1_stats": fws_stats,
            "scene_at_1_stats": scene_stats,
            "r_at_1_stats": r1_stats,
            "r_at_10_stats": r10_stats,
            "vs_rand_other_fws_r1_stats": vs_rand_fws,
            "f14_strict_gate_pass": strict_pass,
            "f14_strict_gate_detail": {"query_cluster_pass": q_ok, "training_seed_pass": s_ok},
        }

        # Stage trajectories across init, ep1, mid, best_dev
        traj: Dict[str, Any] = {}
        init_rows = by_stage_arm_seed.get(("init", "init", -1), {})
        if init_rows:
            traj["init"] = {
                m_k: float(np.mean([v[0][m_k] for v in init_rows.values()]))
                for m_k in ("FWS_R@1", "Scene@1", "R@1", "R@10")
            }
        for arm in V06_ARMS:
            traj[arm] = {}
            for st_name in ("ep1", "mid", "best_dev"):
                seed_vals: Dict[str, List[float]] = defaultdict(list)
                for sd in V06_SEEDS:
                    cell = by_stage_arm_seed.get((st_name, arm, sd), {})
                    if not cell:
                        continue
                    for m_k in ("FWS_R@1", "Scene@1", "R@1", "R@10"):
                        seed_vals[m_k].append(float(np.mean([v[0][m_k] for v in cell.values()])))
                if seed_vals:
                    traj[arm][st_name] = {
                        m_k: {
                            "mean": float(np.mean(vs)),
                            "sd": float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0,
                            "per_seed": vs,
                        }
                        for m_k, vs in seed_vals.items()
                    }
        trajectories_out[mk] = traj

    return {
        "paired_contrasts": contrasts_out,
        "stage_trajectories": trajectories_out,
        "f14_strict_gate_summary": {
            "rule": "Requires >= 2 models with FWS_R@1_delta >= +0.02 AND seed_avg_query_cluster ci_low > 0 AND 3/3 seeds > 0 AND training_seed t95_ci_low > 0",
            "passing_models": strict_pass_models,
            "n_passing_models": len(strict_pass_models),
            "passes": len(strict_pass_models) >= 2,
        },
    }


def run_aggregate(run_root: Path) -> None:
    out_dir = run_root / "j12_v06"
    models_out: Dict[str, Any] = {}
    pq_paths: Dict[str, Path] = {}
    for mk in ("clip4cir", "conesep", "sprc"):
        sp = out_dir / f"j12_{mk}_summary.json"
        if sp.is_file():
            d = read_json(sp)
            d["init_description"] = INIT_PROVENANCE[mk]
            if d.get("hash_scope") != "full_tensor_key_shape_dtype_bytes":
                d["init_hash_scope"] = LEGACY_HASH_NOTE
            models_out[mk] = d
        pq_p = out_dir / f"j12_{mk}_per_query.jsonl"
        if pq_p.is_file():
            pq_paths[mk] = pq_p

    recomp = recompute_j12_contrasts_from_per_query(pq_paths, n_boot=DEFAULT_BOOT_N, boot_seed=DEFAULT_BOOT_SEED)
    atomic_write_json(out_dir / "j12_v06_aggregate_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "provenance": "CPU_recomputed_from_j12_per_query_jsonl",
        "init_provenance": INIT_PROVENANCE,
        "legacy_init_hash_scope": LEGACY_HASH_NOTE,
        "models": models_out,
        "paired_contrasts": recomp["paired_contrasts"],
        "stage_trajectories": recomp["stage_trajectories"],
        "f14_strict_gate_summary": recomp["f14_strict_gate_summary"],
        "negative_validity_scope": "V06 compares matched non-designated training candidates on locked EDIR support; paired across seeds with shared init checkpoint per model.",
    })
    print(
        f"[J12-AGG] Recomputed V06 paired cluster CIs & seed variance on CPU: strict_F14_pass={recomp['f14_strict_gate_summary']['passes']} ({recomp['f14_strict_gate_summary']['passing_models']})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="J12 V06 Controlled Training")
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
