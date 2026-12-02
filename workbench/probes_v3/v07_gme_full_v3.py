#!/usr/bin/env python3
"""V07 Generalist Retriever (GME-Qwen2-VL-2B-Instruct) Full PinPoint 109,598 Protocol Runner (GPU Job 1).

Strictly runs inside `workbench/envs/gme_v2/bin/python`.
Reuses frozen `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` @ `9cfa6413f704a7c1cf5064d240748e10c876b286`
from the local HF cache (`local_files_only=True`) with exact v2 preprocessing/instructions:
  - min_image_tokens=64, max_image_tokens=64 (224x224 budget), bfloat16, sdpa
  - chunked resumable gallery encoding every 10,000 images
  - full SHA-256 verification on cached embeddings (`--resume` / `--skip-encode-if-cached`)

Produces all 7 required outputs under `--output-dir` (default `20261201_repair_v3/v07_gme_pinpoint_full/`):
  1. pinpoint_corpus_full_per_query.jsonl
  2. pinpoint_corpus_test_parity.json
  3. v07_gme_pinpoint_full_e05_per_query.jsonl
  4. v07_gme_pinpoint_full_shortlist_k50.json
  5. v07_gme_pinpoint_full_e13_per_query.jsonl (+ summary contrasts & 5-seed random control)
  6. v07_gme_pinpoint_f26_bank_scores.jsonl
  7. v07_gme_pinpoint_full_summary.json (with full SHA-256 digests of every output file)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3 import (  # noqa: E402
    PROTOCOL_VERSION,
    RUN_ID,
    TIE_TOLERANCE_PRIMARY,
    TIE_TOLERANCE_SENSITIVITY,
    V2_ARTIFACT_ROOT,
    V3_ARTIFACT_ROOT,
    V3_CODE_VERSION,
    cluster_bootstrap_ci,
    compute_query_retrieval_metrics,
    paired_cluster_bootstrap_ci,
    rank_candidates_deterministic,
    read_json,
    read_jsonl,
    record_file_digest,
    write_json_atomic,
    write_jsonl_atomic,
)

PP_DIR: Path = REPO_ROOT / "data/PinPoint"
PP_SPLIT: Path = PP_DIR / "splits/70_10_20_seed42"

GME_MODEL_ID: str = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
GME_REVISION: str = "9cfa6413f704a7c1cf5064d240748e10c876b286"
GME_LOCAL_SNAPSHOT: Path = Path(
    f"/home/heheboiz/.cache/huggingface/hub/models--Alibaba-NLP--gme-Qwen2-VL-2B-Instruct/snapshots/{GME_REVISION}"
)

GME_CIR_INSTRUCTION: str = "Find an image that matches the given reference image and modification text."
GME_IMG_INSTRUCTION: str = "Find an image visually similar to the given image."
GME_TXT_INSTRUCTION: str = "Find an image that matches the given text description."

GALLERY_CHUNK_SIZE: int = 10000
E13_RANDOM_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
SHORTLIST_K: int = 50


def _save_npy_atomic(path: Path, arr: np.ndarray) -> Path:
    """Atomically write an `.npy` array using an explicit file descriptor so numpy appends no extra suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return path


def _hash_id_list(ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _resolve_local_gme_snapshot() -> Path:
    """Locate the pinned GME HF snapshot strictly from local disk without network calls."""
    if (GME_LOCAL_SNAPSHOT / "gme_inference.py").is_file():
        return GME_LOCAL_SNAPSHOT
    from huggingface_hub import snapshot_download

    local_dir = Path(
        snapshot_download(
            GME_MODEL_ID,
            revision=GME_REVISION,
            local_files_only=True,
        )
    )
    if not (local_dir / "gme_inference.py").is_file():
        raise FileNotFoundError(f"Missing gme_inference.py inside local HF snapshot: {local_dir}")
    return local_dir


class FrozenGmePinpointEncoder:
    """Offline loader & batched encoder for frozen GME-Qwen2-VL-2B matching v2 config."""

    def __init__(
        self,
        batch_size: int = 64,
        min_image_tokens: int = 64,
        max_image_tokens: int = 64,
        num_workers: int = 6,
    ):
        snap_dir = _resolve_local_gme_snapshot()
        gme_py = snap_dir / "gme_inference.py"
        spec = importlib.util.spec_from_file_location("gme_inference_official_v3", str(gme_py))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load GME inference module from {gme_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.snap_dir = snap_dir
        self.rev_sha = GME_REVISION
        self.batch_size = int(batch_size)
        self.min_image_tokens = int(min_image_tokens)
        self.max_image_tokens = int(max_image_tokens)
        self.max_image_side_px = int(math.sqrt(self.max_image_tokens) * 28)
        self.dtype_str = "bfloat16"
        self.attn_implementation = "sdpa"
        self.num_workers = max(1, min(int(num_workers), 8))

        print(
            f"[V07-GME-V3] Loading local snapshot {snap_dir} @ {self.rev_sha[:12]} "
            f"(tokens={self.min_image_tokens}..{self.max_image_tokens}, res={self.max_image_side_px}x{self.max_image_side_px}, "
            f"sdpa, bf16, bs={self.batch_size}, local_files_only=True)...",
            flush=True,
        )
        self.gme = mod.GmeQwen2VL(
            model_name=str(snap_dir),
            model_path=str(snap_dir),
            min_image_tokens=self.min_image_tokens,
            max_image_tokens=self.max_image_tokens,
            attn_implementation=self.attn_implementation,
            local_files_only=True,
        )
        self.gme.base.to(device=self.gme.device, dtype=torch.bfloat16)
        self.gme.base.eval()

    def config_metadata(self) -> Dict[str, Any]:
        return {
            "model_id": GME_MODEL_ID,
            "hf_revision": self.rev_sha,
            "local_snapshot_dir": str(self.snap_dir),
            "local_files_only": True,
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
        with PIL.Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = min(1.0, self.max_image_side_px / max(w, h, 1))
            if scale < 1.0:
                im = im.resize(
                    (max(28, int(round(w * scale))), max(28, int(round(h * scale)))),
                    PIL.Image.BILINEAR,
                )
            return im.copy()

    def encode_images(
        self,
        paths: Sequence[str],
        is_query: bool = False,
        instruction: Optional[str] = None,
    ) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        outs: List[np.ndarray] = []
        bs = self.batch_size
        n = len(paths)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            for bi, i in enumerate(range(0, n, bs)):
                chunk_paths = paths[i : i + bs]
                imgs = list(pool.map(self._open_pil_resized, chunk_paths))
                texts = [None] * len(imgs)
                emb = self.gme.embed(texts=texts, images=imgs, is_query=is_query, instruction=instruction)
                outs.append(emb.to(dtype=torch.float16).cpu().numpy())
                if (bi % 25 == 0 or i + bs >= n) and n >= 500:
                    dt = max(time.time() - t0, 1e-3)
                    done = min(n, i + bs)
                    print(f"  [GME-V3 IMG] {done}/{n} ({done / dt:.1f} img/s)", flush=True)
        if not outs:
            return np.zeros((0, 1536), dtype=np.float16)
        return np.concatenate(outs, axis=0)

    def encode_texts(
        self,
        texts: Sequence[str],
        is_query: bool = True,
        instruction: Optional[str] = None,
    ) -> np.ndarray:
        outs: List[np.ndarray] = []
        bs = max(self.batch_size * 2, 64)
        for i in range(0, len(texts), bs):
            chunk = list(texts[i : i + bs])
            imgs = [None] * len(chunk)
            emb = self.gme.embed(texts=chunk, images=imgs, is_query=is_query, instruction=instruction)
            outs.append(emb.to(dtype=torch.float16).cpu().numpy())
        if not outs:
            return np.zeros((0, 1536), dtype=np.float16)
        return np.concatenate(outs, axis=0)

    def encode_fused(
        self,
        paths: Sequence[str],
        texts: Sequence[str],
        instruction: Optional[str] = GME_CIR_INSTRUCTION,
    ) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        if len(paths) != len(texts):
            raise ValueError(f"Length mismatch paths={len(paths)} vs texts={len(texts)}")
        outs: List[np.ndarray] = []
        bs = self.batch_size
        n = len(paths)
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            for bi, i in enumerate(range(0, n, bs)):
                imgs = list(pool.map(self._open_pil_resized, paths[i : i + bs]))
                txts = list(texts[i : i + bs])
                emb = self.gme.embed(texts=txts, images=imgs, is_query=True, instruction=instruction)
                outs.append(emb.to(dtype=torch.float16).cpu().numpy())
                if (bi % 10 == 0 or i + bs >= n) and n >= 500:
                    print(f"  [GME-V3 FUS] {min(n, i + bs)}/{n}", flush=True)
        if not outs:
            return np.zeros((0, 1536), dtype=np.float16)
        return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Pure Array / Retrieval Helpers (also reusable cleanly in tests without GPU!)
# ---------------------------------------------------------------------------

def _batched_cosine_scores(
    q_embs: np.ndarray,
    g_embs: np.ndarray,
    q_chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact float32 cosine similarity matrix `[Nq, Ng]` in memory-lean chunks (uses GPU if free)."""
    nq = int(q_embs.shape[0])
    ng = int(g_embs.shape[0])
    out = np.empty((nq, ng), dtype=np.float32)
    q32 = np.asarray(q_embs, dtype=np.float32)
    g32 = np.asarray(g_embs, dtype=np.float32)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        try:
            g_t = torch.from_numpy(g32).cuda()
            for s in range(0, nq, q_chunk_size):
                e = min(s + q_chunk_size, nq)
                q_t = torch.from_numpy(q32[s:e]).cuda()
                out[s:e] = (q_t @ g_t.T).cpu().numpy()
            del g_t
            torch.cuda.empty_cache()
            return out
        except RuntimeError:
            torch.cuda.empty_cache()
    for s in range(0, nq, q_chunk_size):
        e = min(s + q_chunk_size, nq)
        out[s:e] = q32[s:e] @ g32.T
    return out


def _tune_score_add_alpha_on_dev(
    s_img_dev: np.ndarray,
    s_txt_dev: np.ndarray,
    dev_queries: Sequence[Dict[str, Any]],
    gallery_ids: Sequence[str],
    exclude_ref: bool = True,
    metric: str = "map10",
    alpha_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Tune convex weight alpha on dev queries maximizing NoRef mAP@10 or R@1."""
    grid = [round(float(x), 4) for x in (alpha_grid if alpha_grid is not None else np.linspace(0.0, 1.0, 21))]
    best_a = 0.5
    best_score = -1.0
    curve: List[Dict[str, float]] = []
    for a in grid:
        comb = a * s_img_dev + (1.0 - a) * s_txt_dev
        vals: List[float] = []
        for qi, r in enumerate(dev_queries):
            m = compute_query_retrieval_metrics(
                scores=comb[qi],
                candidate_ids=gallery_ids,
                pos_ids=r["positive_ids"],
                ref_id=r["ref_id"],
                exclude_ref=exclude_ref,
                k_list=(1, 10),
                map_k=10,
            )
            vals.append(float(m["ap_at_k"] if metric == "map10" else m["r_at_k"][1]))
        mean_v = float(np.mean(vals)) if vals else 0.0
        curve.append({"alpha": a, "score": mean_v})
        if mean_v > best_score + 1e-12:
            best_score = mean_v
            best_a = a
    return {
        "alpha_dev": float(best_a),
        "dev_metric": ("noref_mAP@10" if exclude_ref and metric == "map10" else metric),
        "dev_best_score": float(best_score),
        "n_dev_queries": len(dev_queries),
        "curve": curve,
    }


def _summarize_e05_sign_and_rescue(
    records: Sequence[Dict[str, Any]],
    eps_tie: float = TIE_TOLERANCE_PRIMARY,
    baseline_field: str = "m_add50",
) -> Dict[str, Any]:
    """Compute E05/F29 sign cube, tie accounting, rescue/harm, exact identity & source-group CIs."""
    def _sgn(v: float) -> str:
        if v > eps_tie:
            return "+"
        if v < -eps_tie:
            return "-"
        return "0"

    sign_cube: Counter = Counter()
    n_it_pos = n_ppp_neg = n_ppp_tie = n_synergy = 0
    rescue = harm = both_ok = both_bad = n_any_tie = 0
    net_items: List[float] = []
    net_groups: List[str] = []
    f_vals: List[float] = []
    b_vals: List[float] = []

    for r in records:
        mi = float(r["m_img"])
        mt = float(r["m_txt"])
        mb = float(r[baseline_field])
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
            n_any_tie += 1
        else:
            f_ok = sf == "+"
            b_ok = sb == "+"
            if f_ok and not b_ok:
                rescue += 1
                net_items.append(1.0)
                f_vals.append(1.0)
                b_vals.append(0.0)
            elif b_ok and not f_ok:
                harm += 1
                net_items.append(-1.0)
                f_vals.append(0.0)
                b_vals.append(1.0)
            elif f_ok and b_ok:
                both_ok += 1
                net_items.append(0.0)
                f_vals.append(1.0)
                b_vals.append(1.0)
            else:
                both_bad += 1
                net_items.append(0.0)
                f_vals.append(0.0)
                b_vals.append(0.0)
            net_groups.append(str(r["source_group_id"]))

    n_tot = len(records)
    n_nt = rescue + harm + both_ok + both_bad
    acc_f = (both_ok + rescue) / max(n_nt, 1)
    acc_b = (both_ok + harm) / max(n_nt, 1)
    delta_acc = acc_f - acc_b
    rh_diff = (rescue - harm) / max(n_nt, 1)
    identity_gap = abs(delta_acc - rh_diff)
    assert identity_gap < 1e-12, f"E05 rescue/harm identity broken: {delta_acc} vs {rh_diff}"

    ci = paired_cluster_bootstrap_ci(f_vals, b_vals, net_groups, n_boot=2000, seed=42)
    margin_ci = paired_cluster_bootstrap_ci(
        [float(r["m_fus"]) for r in records],
        [float(r[baseline_field]) for r in records],
        [str(r["source_group_id"]) for r in records],
        n_boot=2000,
        seed=42,
    )
    return {
        "n_total": n_tot,
        "eps_tie": float(eps_tie),
        "baseline_field": baseline_field,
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
            "n_any_tie": n_any_tie,
            "rescue": rescue,
            "harm": harm,
            "both_right": both_ok,
            "both_wrong": both_bad,
            "acc_F_non_tie": acc_f,
            "acc_B_non_tie": acc_b,
            "delta_acc_F_minus_B": delta_acc,
            "rescue_minus_harm_over_N": rh_diff,
            "identity_abs_gap": identity_gap,
            "paired_cluster_ci_acc_delta": ci,
            "paired_cluster_ci_pair_margin_delta": margin_ci,
        },
    }


def compute_shortlist_k50_diagnostic(
    s_fus: np.ndarray,
    s_img: np.ndarray,
    s_txt: np.ndarray,
    s_add50: np.ndarray,
    s_adddev: np.ndarray,
    test_queries: Sequence[Dict[str, Any]],
    gallery_ids: Sequence[str],
    e05_acc_vs_add50: float,
    e05_acc_vs_adddev: float,
    k: int = SHORTLIST_K,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate minimal shortlist-vs-scorer diagnostic at K=50 without positive injection or dropping misses."""
    nq = len(test_queries)
    cid2i = {c: i for i, c in enumerate(gallery_ids)}
    per_q_rows: List[Dict[str, Any]] = []

    scorers = {
        "fusion_native": s_fus,
        "score_add_50": s_add50,
        "score_add_dev": s_adddev,
        "same_score_control": s_fus,
    }
    retrievers = {
        "fusion_native": s_fus,
        "image_only": s_img,
    }

    for qi, r in enumerate(test_queries):
        qid = str(r["query_id"])
        ref_id = str(r["ref_id"])
        grp = str(r["ref_id"])
        pos_ids = list(r["positive_ids"])
        row_out: Dict[str, Any] = {
            "query_id": qid,
            "ref_id": ref_id,
            "source_group_id": grp,
            "n_pos": len(set(pos_ids)),
            "protocols": {},
        }
        for proto_name, excl_ref in (("noref", True), ("raw", False)):
            protocol_pos = {str(p) for p in pos_ids} - ({ref_id} if excl_ref else set())
            ref_raw_idx = cid2i.get(ref_id)
            valid_mask = np.ones(len(gallery_ids), dtype=bool)
            if excl_ref and ref_raw_idx is not None:
                valid_mask[ref_raw_idx] = False
            eff_indices = np.flatnonzero(valid_mask)
            eff_ids = [gallery_ids[int(i)] for i in eff_indices]

            # Full-gallery reference metrics for comparison
            full_fusion_m = compute_query_retrieval_metrics(
                s_fus[qi], gallery_ids, pos_ids, ref_id=ref_id, exclude_ref=excl_ref, k_list=(1, 10, 50), map_k=10
            )
            full_adddev_m = compute_query_retrieval_metrics(
                s_adddev[qi], gallery_ids, pos_ids, ref_id=ref_id, exclude_ref=excl_ref, k_list=(1, 10, 50), map_k=10
            )
            proto_entry: Dict[str, Any] = {
                "full_gallery": {
                    "fusion_native": {
                        "ap10": full_fusion_m["ap_at_k"],
                        "r1": full_fusion_m["r_at_k"][1],
                        "r10": full_fusion_m["r_at_k"][10],
                    },
                    "score_add_dev": {
                        "ap10": full_adddev_m["ap_at_k"],
                        "r1": full_adddev_m["r_at_k"][1],
                        "r10": full_adddev_m["r_at_k"][10],
                    },
                },
                "retrievers": {},
            }

            for ret_name, ret_mat in retrievers.items():
                ret_scores_eff = ret_mat[qi, eff_indices].astype(np.float64)
                # Top-K shortlist determined STRICTLY by retriever without positive injection!
                ret_ranked = rank_candidates_deterministic(
                    ret_scores_eff, eff_ids, tie_tol=TIE_TOLERANCE_PRIMARY
                )
                top_local = ret_ranked["ranked_indices"][: min(int(k), len(eff_ids))]
                short_global_idx = eff_indices[top_local]
                short_ids = [gallery_ids[int(gi)] for gi in short_global_idx]
                short_set = set(short_ids)
                n_pos_in_short = len(protocol_pos & short_set)
                has_pos = n_pos_in_short > 0

                rerank_res: Dict[str, Any] = {}
                for sc_name, sc_mat in scorers.items():
                    if sc_name == "same_score_control" and ret_name != "fusion_native":
                        continue
                    sc_sub = sc_mat[qi, short_global_idx].astype(np.float64)
                    # Evaluate directly on the fixed 50-item shortlist, preserving global AP denominator
                    # and NEVER dropping queries with 0 positives in the shortlist!
                    sub_ranked = rank_candidates_deterministic(sc_sub, short_ids, tie_tol=TIE_TOLERANCE_PRIMARY)
                    top_sub_ids = sub_ranked["ranked_ids"]
                    ap_denom = float(min(len(protocol_pos), 10))
                    hits = 0
                    s_ap = 0.0
                    for rk_1based, cid in enumerate(top_sub_ids[:10], start=1):
                        if cid in protocol_pos:
                            hits += 1
                            s_ap += hits / rk_1based
                    ap10 = (s_ap / ap_denom) if ap_denom > 0 else 0.0
                    r1 = 1.0 if (top_sub_ids and top_sub_ids[0] in protocol_pos) else 0.0
                    r10 = 1.0 if any(cid in protocol_pos for cid in top_sub_ids[:10]) else 0.0
                    rerank_res[sc_name] = {"ap10": ap10, "r1": r1, "r10": r10}

                if ret_name == "fusion_native":
                    ctrl = rerank_res["same_score_control"]
                    fnat = rerank_res["fusion_native"]
                    assert abs(ctrl["r1"] - fnat["r1"]) < 1e-12
                    assert abs(ctrl["r10"] - fnat["r10"]) < 1e-12
                    assert abs(ctrl["ap10"] - fnat["ap10"]) < 1e-12
                    # Also verify parity against top-50 of full fusion ranking!
                    assert abs(fnat["r1"] - full_fusion_m["r_at_k"][1]) < 1e-12
                    assert abs(fnat["r10"] - full_fusion_m["r_at_k"][10]) < 1e-12
                    assert abs(fnat["ap10"] - full_fusion_m["ap_at_k"]) < 1e-12

                proto_entry["retrievers"][ret_name] = {
                    "k": int(k),
                    "shortlist_hit": bool(has_pos),
                    "n_pos_in_shortlist": int(n_pos_in_short),
                    "rerank": rerank_res,
                }
            row_out["protocols"][proto_name] = proto_entry
        per_q_rows.append(row_out)

    # Aggregate summary with paired cluster CIs
    gids = [r["source_group_id"] for r in per_q_rows]
    summary: Dict[str, Any] = {
        "suite": "E05_minimal_shortlist_k50",
        "k": int(k),
        "n_queries": nq,
        "positive_injection": False,
        "drop_shortlist_misses": False,
        "primary_protocol": "noref",
        "protocols": {},
    }
    for proto_name in ("noref", "raw"):
        p_out: Dict[str, Any] = {
            "full_gallery": {
                "fusion_native": {
                    "mAP@10": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["fusion_native"]["ap10"] for r in per_q_rows], gids
                    ),
                    "R@1": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["fusion_native"]["r1"] for r in per_q_rows], gids
                    ),
                    "R@10": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["fusion_native"]["r10"] for r in per_q_rows], gids
                    ),
                },
                "score_add_dev": {
                    "mAP@10": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["score_add_dev"]["ap10"] for r in per_q_rows], gids
                    ),
                    "R@1": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["score_add_dev"]["r1"] for r in per_q_rows], gids
                    ),
                    "R@10": cluster_bootstrap_ci(
                        [r["protocols"][proto_name]["full_gallery"]["score_add_dev"]["r10"] for r in per_q_rows], gids
                    ),
                },
            },
            "retrievers": {},
        }
        for ret_name in ("fusion_native", "image_only"):
            hits = [1.0 if r["protocols"][proto_name]["retrievers"][ret_name]["shortlist_hit"] else 0.0 for r in per_q_rows]
            r50_ci = cluster_bootstrap_ci(hits, gids)
            n_misses = int(sum(1 for h in hits if h == 0.0))
            sc_keys = ("fusion_native", "score_add_50", "score_add_dev", "same_score_control") if ret_name == "fusion_native" else ("fusion_native", "score_add_50", "score_add_dev")
            rerank_agg: Dict[str, Any] = {}
            for sc_name in sc_keys:
                aps = [r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["ap10"] for r in per_q_rows]
                r1s = [r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["r1"] for r in per_q_rows]
                r10s = [r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["r10"] for r in per_q_rows]
                rerank_agg[sc_name] = {
                    "mAP@10": cluster_bootstrap_ci(aps, gids),
                    "R@1": cluster_bootstrap_ci(r1s, gids),
                    "R@10": cluster_bootstrap_ci(r10s, gids),
                    "paired_delta_vs_fusion_native_shortlist_mAP@10": paired_cluster_bootstrap_ci(
                        aps,
                        [r["protocols"][proto_name]["retrievers"][ret_name]["rerank"]["fusion_native"]["ap10"] for r in per_q_rows],
                        gids,
                    ),
                    "paired_delta_vs_fusion_native_shortlist_R@1": paired_cluster_bootstrap_ci(
                        r1s,
                        [r["protocols"][proto_name]["retrievers"][ret_name]["rerank"]["fusion_native"]["r1"] for r in per_q_rows],
                        gids,
                    ),
                }
            # Assert exact same_score_control parity against fusion_native
            if ret_name == "fusion_native":
                ctrl_r1 = rerank_agg["same_score_control"]["R@1"]["mean"]
                fnat_r1 = rerank_agg["fusion_native"]["R@1"]["mean"]
                ctrl_ap = rerank_agg["same_score_control"]["mAP@10"]["mean"]
                fnat_ap = rerank_agg["fusion_native"]["mAP@10"]["mean"]
                assert abs(ctrl_r1 - fnat_r1) < 1e-12
                assert abs(ctrl_ap - fnat_ap) < 1e-12

            # Explicitly contrast direct shortlist endpoint against INVALID marginal product!
            direct_add50_r1 = rerank_agg["score_add_50"]["R@1"]["mean"]
            direct_adddev_r1 = rerank_agg["score_add_dev"]["R@1"]["mean"]
            invalid_prod_add50 = float(r50_ci["mean"] * e05_acc_vs_add50)
            invalid_prod_adddev = float(r50_ci["mean"] * e05_acc_vs_adddev)

            p_out["retrievers"][ret_name] = {
                "shortlist_recall_at50": r50_ci,
                "n_shortlist_miss_queries": n_misses,
                "n_shortlist_hit_queries": nq - n_misses,
                "rerank_direct_endpoint": rerank_agg,
                "same_score_control_max_r1_diff": (
                    abs(rerank_agg["same_score_control"]["R@1"]["mean"] - rerank_agg["fusion_native"]["R@1"]["mean"])
                    if ret_name == "fusion_native"
                    else None
                ),
                "invalid_marginal_product_contrast": {
                    "note": "Multiplying shortlist_R@50 * pairwise_B_acc is statistically invalid; shown strictly as counterfactual against direct per-query shortlist endpoint.",
                    "shortlist_R50": r50_ci["mean"],
                    "e05_add50_pairwise_acc": e05_acc_vs_add50,
                    "invalid_product_add50": invalid_prod_add50,
                    "direct_shortlist_add50_R1": direct_add50_r1,
                    "gap_direct_minus_invalid_product_add50": direct_add50_r1 - invalid_prod_add50,
                    "e05_adddev_pairwise_acc": e05_acc_vs_adddev,
                    "invalid_product_adddev": invalid_prod_adddev,
                    "direct_shortlist_adddev_R1": direct_adddev_r1,
                    "gap_direct_minus_invalid_product_adddev": direct_adddev_r1 - invalid_prod_adddev,
                },
            }
        summary["protocols"][proto_name] = p_out
    return summary, per_q_rows


def compute_e13_corpus_full(
    s_fus: np.ndarray,
    test_queries: Sequence[Dict[str, Any]],
    gallery_ids: Sequence[str],
    coh: Dict[str, Any],
    clip_gal_pred_path: Path,
    seeds: Sequence[int] = E13_RANDOM_SEEDS,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute E13 3-contrast evaluation on PinPoint corpus_full (109,598) with 5-seed random control."""
    meta = coh["e13_pp_meta"]
    img_l1_or = meta["img_to_l1_oracle"]
    pred_l1 = meta.get("non_oracle_text_pred_l1", {})

    cid2i = {str(c): i for i, c in enumerate(gallery_ids)}
    ng = len(gallery_ids)

    l1_to_cidxs_or: Dict[str, List[int]] = defaultdict(list)
    for ci, cid in enumerate(gallery_ids):
        for l1 in img_l1_or.get(cid, []):
            l1_to_cidxs_or[l1].append(ci)

    # Load frozen zero-shot CLIP gallery predictions (`non_oracle_gallery_pred_l1.json`)
    if not clip_gal_pred_path.is_file():
        raise FileNotFoundError(f"Missing E13 CLIP gallery prediction file: {clip_gal_pred_path}")
    gp = read_json(clip_gal_pred_path)
    lbls: List[str] = gp["l1_labels"]
    top1_idxs: List[int] = gp["top1_idx"]
    arb_cids_p = clip_gal_pred_path.parent / "corpus_ids.json"
    if arb_cids_p.is_file():
        arb_cids = read_json(arb_cids_p)
    else:
        arb_cids = list(gallery_ids)
    l1_to_cidxs_clip_top1: Dict[str, List[int]] = defaultdict(list)
    for cid_a, li in zip(arb_cids, top1_idxs):
        ci = cid2i.get(str(cid_a))
        if ci is not None:
            l1_to_cidxs_clip_top1[lbls[int(li)]].append(ci)
    for k in l1_to_cidxs_clip_top1:
        l1_to_cidxs_clip_top1[k].sort()

    per_q_rows: List[Dict[str, Any]] = []
    rng_by_seed = {int(sd): np.random.default_rng(int(sd)) for sd in seeds}

    def _subset_ap10(
        row_scores: np.ndarray,
        subset_indices: np.ndarray,
        pos_ids_all: Sequence[str],
        ref_id: str,
        exclude_ref: bool,
    ) -> float:
        if subset_indices.size == 0:
            return 0.0
        sub_ids = [gallery_ids[int(ci)] for ci in subset_indices]
        sub_sc = row_scores[subset_indices].astype(np.float64)
        # Keep official protocol_pos fixed across subsets so pool shrinkage never artificially shrinks denominator!
        protocol_pos = {str(p) for p in pos_ids_all} - ({str(ref_id)} if exclude_ref else set())
        if exclude_ref and str(ref_id) in sub_ids:
            keep = [idx for idx, cid in enumerate(sub_ids) if cid != str(ref_id)]
            if not keep:
                return 0.0
            sub_ids = [sub_ids[idx] for idx in keep]
            sub_sc = sub_sc[keep]
        if not protocol_pos:
            return 0.0
        ranked = rank_candidates_deterministic(sub_sc, sub_ids)
        ap_denom = float(min(len(protocol_pos), 10))
        hits = 0
        sum_prec = 0.0
        for rk_1based, cid in enumerate(ranked["ranked_ids"][:10], start=1):
            if cid in protocol_pos:
                hits += 1
                sum_prec += hits / rk_1based
        return float(sum_prec / ap_denom)

    for qi, r in enumerate(test_queries):
        qid = str(r["query_id"])
        ref_id = str(r["ref_id"])
        grp = str(r["ref_id"])
        l1 = r["metadata"].get("l1_interest")
        pos_ids_raw = list(r["positive_ids"])
        pos_set_all = {str(p) for p in pos_ids_raw}
        pos_cidxs = sorted({cid2i[p] for p in pos_set_all if p in cid2i})
        pos_cidx_set = set(pos_cidxs)
        row = s_fus[qi]

        # 1. Full corpus metrics (raw & noref)
        m_full_nr = compute_query_retrieval_metrics(row, gallery_ids, pos_ids_raw, ref_id=ref_id, exclude_ref=True, k_list=(1, 10), map_k=10)
        m_full_raw = compute_query_retrieval_metrics(row, gallery_ids, pos_ids_raw, ref_id=ref_id, exclude_ref=False, k_list=(1, 10), map_k=10)

        # 2. Oracle positive-preserving pool (`oracle_l1_pool U pos_set`)
        or_pool = np.asarray(sorted(set(l1_to_cidxs_or.get(l1, [])) | pos_cidx_set), dtype=np.int64)
        or_ap10_nr = _subset_ap10(row, or_pool, pos_ids_raw, ref_id, exclude_ref=True)
        or_ap10_raw = _subset_ap10(row, or_pool, pos_ids_raw, ref_id, exclude_ref=False)

        # 3. Size-matched random positive-preserving pool across 5 fixed seeds!
        n_neg_need = max(0, int(or_pool.size) - len(pos_cidx_set))
        non_pos_mask = np.ones(ng, dtype=bool)
        if pos_cidxs:
            non_pos_mask[pos_cidxs] = False
        non_pos_candidates = np.flatnonzero(non_pos_mask)

        rand_nr_by_seed: List[float] = []
        rand_raw_by_seed: List[float] = []
        pos_arr = np.asarray(pos_cidxs, dtype=np.int64)
        for sd in seeds:
            rng_s = rng_by_seed[int(sd)]
            if n_neg_need > 0 and non_pos_candidates.size > 0:
                draw = rng_s.choice(non_pos_candidates, size=min(n_neg_need, non_pos_candidates.size), replace=False)
                sz_pool = np.sort(np.concatenate([pos_arr, draw.astype(np.int64)]))
            else:
                sz_pool = pos_arr
            rand_nr_by_seed.append(_subset_ap10(row, sz_pool, pos_ids_raw, ref_id, exclude_ref=True))
            rand_raw_by_seed.append(_subset_ap10(row, sz_pool, pos_ids_raw, ref_id, exclude_ref=False))

        # 4. CLIP predicted routing (`clip_gal_top1` filtered to CLIP predicted text top-1 L1, NO test positive injection!)
        pred_top1_l1 = pred_l1.get(qid, {}).get("top1")
        clip_pool_list = l1_to_cidxs_clip_top1.get(pred_top1_l1, []) if pred_top1_l1 else []
        clip_pool = np.asarray(clip_pool_list, dtype=np.int64)
        clip_pool_set = set(clip_pool_list)

        pos_noref_cidx_set = {cid2i[p] for p in (pos_set_all - {ref_id}) if p in cid2i}
        retained_nr = sorted(pos_noref_cidx_set & clip_pool_set)
        retained_raw = sorted(pos_cidx_set & clip_pool_set)
        any_pos_retained_nr = len(retained_nr) > 0
        any_pos_retained_raw = len(retained_raw) > 0
        frac_pos_retained_nr = len(retained_nr) / max(len(pos_noref_cidx_set), 1)
        frac_pos_retained_raw = len(retained_raw) / max(len(pos_cidx_set), 1)

        clip_ap10_nr = _subset_ap10(row, clip_pool, pos_ids_raw, ref_id, exclude_ref=True)
        clip_ap10_raw = _subset_ap10(row, clip_pool, pos_ids_raw, ref_id, exclude_ref=False)

        per_q_rows.append({
            "query_id": qid,
            "ref_id": ref_id,
            "source_group_id": grp,
            "l1_interest": l1,
            "clip_pred_top1_l1": pred_top1_l1,
            "n_pos_raw": len(pos_cidx_set),
            "n_pos_noref": len(pos_noref_cidx_set),
            "oracle_pool_size": int(or_pool.size),
            "clip_pred_pool_size": int(clip_pool.size),
            "any_pos_retained_noref": bool(any_pos_retained_nr),
            "any_pos_retained_raw": bool(any_pos_retained_raw),
            "frac_pos_retained_noref": float(frac_pos_retained_nr),
            "frac_pos_retained_raw": float(frac_pos_retained_raw),
            "full_noref_ap10": float(m_full_nr["ap_at_k"]),
            "full_raw_ap10": float(m_full_raw["ap_at_k"]),
            "oracle_noref_ap10": float(or_ap10_nr),
            "oracle_raw_ap10": float(or_ap10_raw),
            "random_same_size_5seed_mean_noref_ap10": float(np.mean(rand_nr_by_seed)),
            "random_same_size_5seed_mean_raw_ap10": float(np.mean(rand_raw_by_seed)),
            "random_same_size_by_seed_noref_ap10": {str(sd): v for sd, v in zip(seeds, rand_nr_by_seed)},
            "clip_pred_uncond_noref_ap10": float(clip_ap10_nr),
            "clip_pred_uncond_raw_ap10": float(clip_ap10_raw),
            "clip_pred_cond_noref_ap10": float(clip_ap10_nr) if any_pos_retained_nr else None,
            "clip_pred_cond_raw_ap10": float(clip_ap10_raw) if any_pos_retained_raw else None,
        })

    # Compute structured summary & 3 contrasts with paired cluster CIs
    gids = [r["source_group_id"] for r in per_q_rows]
    ret_idx_nr = [i for i, r in enumerate(per_q_rows) if r["any_pos_retained_noref"]]
    ret_idx_raw = [i for i, r in enumerate(per_q_rows) if r["any_pos_retained_raw"]]

    def _proto_summary(sfx: str, ret_idxs: Sequence[int]) -> Dict[str, Any]:
        full_v = [r[f"full_{sfx}_ap10"] for r in per_q_rows]
        orac_v = [r[f"oracle_{sfx}_ap10"] for r in per_q_rows]
        rand_v = [r[f"random_same_size_5seed_mean_{sfx}_ap10"] for r in per_q_rows]
        clip_u = [r[f"clip_pred_uncond_{sfx}_ap10"] for r in per_q_rows]
        clip_c = [per_q_rows[i][f"clip_pred_uncond_{sfx}_ap10"] for i in ret_idxs]
        full_c = [per_q_rows[i][f"full_{sfx}_ap10"] for i in ret_idxs]
        gids_c = [gids[i] for i in ret_idxs]

        # Monotonicity assert across all queries (oracle_pos_preserving is superset-safe -> oracle >= full up to numerical 0)
        min_or_minus_full = min(o - f for o, f in zip(orac_v, full_v))
        return {
            "n_queries": len(per_q_rows),
            "full_mAP@10": cluster_bootstrap_ci(full_v, gids),
            "oracle_pos_preserving_mAP@10": cluster_bootstrap_ci(orac_v, gids),
            "random_pos_preserving_same_size_5seed_mAP@10": cluster_bootstrap_ci(rand_v, gids),
            "clip_pred_routing_uncond_mAP@10": cluster_bootstrap_ci(clip_u, gids),
            "clip_pred_routing_cond_mAP@10": cluster_bootstrap_ci(clip_c, gids_c),
            "contrast_1_oracle_pos_preserving_minus_full": paired_cluster_bootstrap_ci(orac_v, full_v, gids),
            "contrast_2_oracle_pos_preserving_minus_random_same_size": paired_cluster_bootstrap_ci(orac_v, rand_v, gids),
            "contrast_3_clip_pred_routing_uncond_minus_full": paired_cluster_bootstrap_ci(clip_u, full_v, gids),
            "contrast_3_clip_pred_routing_cond_minus_full": paired_cluster_bootstrap_ci(clip_c, full_c, gids_c),
            "min_per_query_oracle_minus_full": float(min_or_minus_full),
            "oracle_ge_full_all_queries": bool(min_or_minus_full >= -1e-12),
            "n_zero_pos_pools": len(per_q_rows) - len(ret_idxs),
            "n_pos_retained_queries": len(ret_idxs),
            "any_pos_retained_rate": len(ret_idxs) / max(len(per_q_rows), 1),
            "mean_frac_pos_retained": float(np.mean([r[f"frac_pos_retained_{sfx}"] for r in per_q_rows])),
        }

    summary = {
        "suite": "E13_v3_corpus_full",
        "dataset": "pinpoint",
        "n_corpus_full": ng,
        "n_queries": len(per_q_rows),
        "random_seeds": list(seeds),
        "mean_oracle_pool_size": float(np.mean([r["oracle_pool_size"] for r in per_q_rows])),
        "mean_clip_pred_pool_size": float(np.mean([r["clip_pred_pool_size"] for r in per_q_rows])),
        "primary_protocol": "noref",
        "protocols": {
            "noref": _proto_summary("noref", ret_idx_nr),
            "raw": _proto_summary("raw", ret_idx_raw),
        },
    }
    return summary, per_q_rows


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def _load_or_encode_embeddings(
    output_dir: Path,
    c_ids: List[str],
    c_paths: List[str],
    pp_te: List[Dict[str, Any]],
    pp_va: List[Dict[str, Any]],
    batch_size: int,
    num_workers: int,
    resume: bool,
    skip_encode_if_cached: bool,
) -> Dict[str, Any]:
    gal_npy = output_dir / "gallery_embs_fp16.npy"
    gal_ids_p = output_dir / "gallery_ids.json"
    q_ids_p = output_dir / "query_ids.json"
    qf_npy = output_dir / "query_fusion_embs_fp16.npy"
    qi_npy = output_dir / "query_img_embs_fp16.npy"
    qt_npy = output_dir / "query_txt_embs_fp16.npy"
    cache_man_p = output_dir / "embedding_cache_manifest.json"
    chunks_dir = output_dir / "chunks"

    expected_gal_sha = _hash_id_list(c_ids)
    te_qids = [str(r["query_id"]) for r in pp_te]
    va_qids = [str(r["query_id"]) for r in pp_va]
    all_qids = te_qids + va_qids
    expected_q_sha = _hash_id_list(all_qids)

    def _cache_valid_gallery() -> bool:
        if not (gal_npy.is_file() and gal_ids_p.is_file() and cache_man_p.is_file()):
            return False
        man = read_json(cache_man_p)
        g_meta = man.get("gallery", {})
        if g_meta.get("ids_sha256") != expected_gal_sha:
            return False
        g_dig = g_meta.get("emb_digest", {})
        cur_dig = record_file_digest(gal_npy)
        if cur_dig["full_sha256"] != g_dig.get("full_sha256") or cur_dig["file_size_bytes"] != g_dig.get("file_size_bytes"):
            return False
        stored_ids = read_json(gal_ids_p)
        if stored_ids != c_ids:
            return False
        arr = np.load(gal_npy, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[0] == len(c_ids)

    def _cache_valid_queries() -> bool:
        if not (q_ids_p.is_file() and qf_npy.is_file() and qi_npy.is_file() and qt_npy.is_file() and cache_man_p.is_file()):
            return False
        man = read_json(cache_man_p)
        q_meta = man.get("queries", {})
        if q_meta.get("ids_sha256") != expected_q_sha:
            return False
        q_obj = read_json(q_ids_p)
        if q_obj.get("all_query_ids") != all_qids:
            return False
        for key, p in (("fusion", qf_npy), ("img", qi_npy), ("txt", qt_npy)):
            cur = record_file_digest(p)
            exp = q_meta.get(f"{key}_digest", {})
            if cur["full_sha256"] != exp.get("full_sha256"):
                return False
            arr = np.load(p, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[0] != len(all_qids):
                return False
        return True

    need_gal = not ((resume or skip_encode_if_cached) and _cache_valid_gallery())
    need_qry = not ((resume or skip_encode_if_cached) and _cache_valid_queries())

    if skip_encode_if_cached and (need_gal or need_qry):
        if not need_gal and need_qry:
            print("[V07-GME-V3] Gallery cache valid; only encoding missing queries.", flush=True)
        elif need_gal and not need_qry:
            print("[V07-GME-V3] Query cache valid; encoding missing gallery chunks.", flush=True)

    gme: Optional[FrozenGmePinpointEncoder] = None
    gme_cfg: Dict[str, Any] = {
        "model_id": GME_MODEL_ID,
        "hf_revision": GME_REVISION,
        "local_files_only": True,
        "min_image_tokens": 64,
        "max_image_tokens": 64,
        "image_resolution": "224x224",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "instructions": {
            "cir": GME_CIR_INSTRUCTION,
            "img": GME_IMG_INSTRUCTION,
            "txt": GME_TXT_INSTRUCTION,
        },
    }

    manifest_data: Dict[str, Any] = read_json(cache_man_p) if cache_man_p.is_file() else {}

    if need_gal:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        n_total = len(c_ids)
        chunk_arrays: List[np.ndarray] = []
        for start in range(0, n_total, GALLERY_CHUNK_SIZE):
            end = min(start + GALLERY_CHUNK_SIZE, n_total)
            chunk_tag = f"gal_chunk_{start:06d}_{end:06d}"
            c_npy = chunks_dir / f"{chunk_tag}.npy"
            c_meta_p = chunks_dir / f"{chunk_tag}.json"
            chunk_ids_sha = _hash_id_list(c_ids[start:end])

            reused_chunk = False
            if resume and c_npy.is_file() and c_meta_p.is_file():
                cm = read_json(c_meta_p)
                cur_c = record_file_digest(c_npy)
                if (
                    cm.get("ids_sha256") == chunk_ids_sha
                    and cm.get("n_rows") == (end - start)
                    and cur_c["full_sha256"] == cm.get("emb_digest", {}).get("full_sha256")
                ):
                    arr_c = np.load(c_npy)
                    if arr_c.shape[0] == (end - start):
                        chunk_arrays.append(arr_c)
                        reused_chunk = True
                        print(f"[V07-GME-V3] Reused cached chunk {chunk_tag} ({end - start} imgs)", flush=True)

            if not reused_chunk:
                if gme is None:
                    gme = FrozenGmePinpointEncoder(batch_size=batch_size, num_workers=num_workers)
                    gme_cfg = gme.config_metadata()
                print(f"[V07-GME-V3] Encoding gallery chunk {chunk_tag} ({start}..{end} / {n_total})...", flush=True)
                emb_c = gme.encode_images(c_paths[start:end], is_query=False)
                _save_npy_atomic(c_npy, emb_c)
                write_json_atomic(
                    c_meta_p,
                    {
                        "chunk_tag": chunk_tag,
                        "start": start,
                        "end": end,
                        "n_rows": end - start,
                        "ids_sha256": chunk_ids_sha,
                        "emb_digest": record_file_digest(c_npy),
                    },
                )
                chunk_arrays.append(emb_c)

        gal_embs = np.concatenate(chunk_arrays, axis=0).astype(np.float16)
        write_json_atomic(gal_ids_p, c_ids)
        _save_npy_atomic(gal_npy, gal_embs)
        manifest_data["gallery"] = {
            "n_images": len(c_ids),
            "ids_sha256": expected_gal_sha,
            "ids_digest": record_file_digest(gal_ids_p),
            "emb_digest": record_file_digest(gal_npy),
            "shape": list(gal_embs.shape),
            "dtype": str(gal_embs.dtype),
        }
        write_json_atomic(cache_man_p, manifest_data)
    else:
        print(f"[V07-GME-V3] Loaded cached gallery embeddings from {gal_npy}", flush=True)
        gal_embs = np.load(gal_npy)

    if need_qry:
        if gme is None:
            gme = FrozenGmePinpointEncoder(batch_size=batch_size, num_workers=num_workers)
            gme_cfg = gme.config_metadata()
        all_rows = list(pp_te) + list(pp_va)
        rpaths = [str(PP_DIR / r["ref_image_rel"]) for r in all_rows]
        txts = [r["text"] for r in all_rows]
        print(f"[V07-GME-V3] Encoding {len(all_rows)} queries (1,337 test + 679 dev) across fusion/img/txt...", flush=True)
        q_fus = gme.encode_fused(rpaths, txts, instruction=GME_CIR_INSTRUCTION)
        q_img = gme.encode_images(rpaths, is_query=True, instruction=GME_IMG_INSTRUCTION)
        q_txt = gme.encode_texts(txts, is_query=True, instruction=GME_TXT_INSTRUCTION)

        write_json_atomic(
            q_ids_p,
            {
                "test_query_ids": te_qids,
                "dev_query_ids": va_qids,
                "all_query_ids": all_qids,
                "n_test": len(te_qids),
                "n_dev": len(va_qids),
            },
        )
        _save_npy_atomic(qf_npy, q_fus)
        _save_npy_atomic(qi_npy, q_img)
        _save_npy_atomic(qt_npy, q_txt)
        manifest_data["queries"] = {
            "n_test": len(te_qids),
            "n_dev": len(va_qids),
            "ids_sha256": expected_q_sha,
            "ids_digest": record_file_digest(q_ids_p),
            "fusion_digest": record_file_digest(qf_npy),
            "img_digest": record_file_digest(qi_npy),
            "txt_digest": record_file_digest(qt_npy),
        }
        write_json_atomic(cache_man_p, manifest_data)
    else:
        print(f"[V07-GME-V3] Loaded cached query embeddings from {output_dir}", flush=True)
        q_fus = np.load(qf_npy)
        q_img = np.load(qi_npy)
        q_txt = np.load(qt_npy)

    if gme is not None:
        gme_cfg = gme.config_metadata()
        del gme
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "gal_embs": gal_embs,
        "q_fus": q_fus,
        "q_img": q_img,
        "q_txt": q_txt,
        "gme_config": gme_cfg,
        "used_cached_gallery": not need_gal,
        "used_cached_queries": not need_qry,
    }


def run_v07_gme_pinpoint_full(
    output_dir: Path,
    batch_size: int = 64,
    num_workers: int = 6,
    resume: bool = False,
    skip_encode_if_cached: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute or dry-run full PinPoint corpus_full (109,598) GME evaluation & artifacts."""
    t0 = time.time()
    pp_cf = read_jsonl(PP_SPLIT / "corpus_full.jsonl")
    pp_ct = read_jsonl(PP_SPLIT / "corpus_test.jsonl")
    pp_te = read_jsonl(PP_SPLIT / "test.jsonl")
    pp_va = read_jsonl(PP_SPLIT / "val.jsonl")

    c_map = {str(r["image_id"]): str(PP_DIR / r["image_rel"]) for r in pp_cf}
    c_ids = sorted(c_map.keys())
    c_paths = [c_map[cid] for cid in c_ids]
    ct_id_set = {str(r["image_id"]) for r in pp_ct}
    assert len(c_ids) == 109598, f"Expected 109,598 corpus_full images, got {len(c_ids)}"
    assert len(ct_id_set) == 8609, f"Expected 8,609 corpus_test images, got {len(ct_id_set)}"
    assert len(pp_te) == 1337, f"Expected 1,337 test queries, got {len(pp_te)}"
    assert len(pp_va) == 679, f"Expected 679 val queries, got {len(pp_va)}"

    # Verify cohorts & routing files on disk
    coh_path = V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json"
    coh = read_json(coh_path)
    f26_eps = coh["e09_f26_v2"]
    assert len(f26_eps) == 88, f"Expected 88 e09_f26_v2 episodes, got {len(f26_eps)}"
    for e in f26_eps:
        for iid in [e["ref_id"]] + list(e["pool_ids"]):
            if str(iid) not in c_map:
                raise KeyError(f"Missing F26 image in corpus_full: {iid}")

    clip_gal_pred_path = V2_ARTIFACT_ROOT / "arbiter_clip/pinpoint/non_oracle_gallery_pred_l1.json"
    if not clip_gal_pred_path.is_file():
        raise FileNotFoundError(f"Missing E13 CLIP routing predictions: {clip_gal_pred_path}")

    v2_pp_path = V2_ARTIFACT_ROOT / "v07_gme_generalist/v07_gme_pinpoint.json"
    v2_pp = read_json(v2_pp_path) if v2_pp_path.is_file() else {}
    snap_dir = _resolve_local_gme_snapshot()

    if dry_run:
        return {
            "status": "dry_run_ok",
            "run_id": RUN_ID,
            "protocol_version": PROTOCOL_VERSION,
            "output_dir": str(output_dir),
            "gme_model_id": GME_MODEL_ID,
            "gme_revision": GME_REVISION,
            "local_snapshot_dir": str(snap_dir),
            "n_corpus_full": len(c_ids),
            "n_corpus_test": len(ct_id_set),
            "n_test_queries": len(pp_te),
            "n_dev_queries": len(pp_va),
            "n_f26_episodes": len(f26_eps),
            "v2_pinpoint_parity_source": str(v2_pp_path),
            "clip_gal_pred_path": str(clip_gal_pred_path),
            "batch_size": int(batch_size),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    enc = _load_or_encode_embeddings(
        output_dir=output_dir,
        c_ids=c_ids,
        c_paths=c_paths,
        pp_te=pp_te,
        pp_va=pp_va,
        batch_size=batch_size,
        num_workers=num_workers,
        resume=resume,
        skip_encode_if_cached=skip_encode_if_cached,
    )
    gal_embs = enc["gal_embs"]
    q_fus = enc["q_fus"]
    q_img = enc["q_img"]
    q_txt = enc["q_txt"]
    n_te = len(pp_te)

    qf_te, qf_dv = q_fus[:n_te], q_fus[n_te:]
    qi_te, qi_dv = q_img[:n_te], q_img[n_te:]
    qt_te, qt_dv = q_txt[:n_te], q_txt[n_te:]
    del q_fus, q_img, q_txt

    cid2i = {cid: i for i, cid in enumerate(c_ids)}

    # ------------------------------------------------------------------
    # Dev alpha tuning against corpus_full (109,598) using all 679 dev queries
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Scoring dev queries (679 x 109,598) to tune score_add_dev alpha...", flush=True)
    s_img_dev = _batched_cosine_scores(qi_dv, gal_embs)
    s_txt_dev = _batched_cosine_scores(qt_dv, gal_embs)
    dev_alpha_full = _tune_score_add_alpha_on_dev(
        s_img_dev, s_txt_dev, pp_va, c_ids, exclude_ref=True, metric="map10"
    )
    alpha_dev_full = float(dev_alpha_full["alpha_dev"])
    print(
        f"[V07-GME-V3] corpus_full score_add_dev alpha={alpha_dev_full:.2f} "
        f"(val noref_mAP@10={dev_alpha_full['dev_best_score']:.4f})",
        flush=True,
    )
    del s_img_dev, s_txt_dev, qf_dv, qi_dv, qt_dv

    # ------------------------------------------------------------------
    # Score test queries (1,337 x 109,598)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Scoring test queries (1,337 x 109,598)...", flush=True)
    s_fus = _batched_cosine_scores(qf_te, gal_embs)
    s_img = _batched_cosine_scores(qi_te, gal_embs)
    s_txt = _batched_cosine_scores(qt_te, gal_embs)
    s_add50 = (0.5 * s_img + 0.5 * s_txt).astype(np.float32)
    s_adddev = (alpha_dev_full * s_img + (1.0 - alpha_dev_full) * s_txt).astype(np.float32)

    # ------------------------------------------------------------------
    # Output 1: pinpoint_corpus_full_per_query.jsonl (ALL 1,337 x 109,598)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 1: pinpoint_corpus_full_per_query.jsonl...", flush=True)
    pp_full_rows: List[Dict[str, Any]] = []
    mode_mats = {
        "multimodal": s_fus,
        "score_add_50": s_add50,
        "score_add_dev": s_adddev,
        "img_only": s_img,
        "txt_only": s_txt,
    }
    mode_agg_raw: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in mode_mats}
    mode_agg_nr: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in mode_mats}
    group_ids_te = [str(r["ref_id"]) for r in pp_te]

    for qi, r in enumerate(pp_te):
        qid = str(r["query_id"])
        ref_id = str(r["ref_id"])
        pos_ids = sorted({str(p) for p in r["positive_ids"]})
        md = r.get("metadata") or {}

        m_raw_fus = compute_query_retrieval_metrics(
            s_fus[qi], c_ids, pos_ids, ref_id=ref_id, exclude_ref=False, k_list=(1, 5, 10, 50), map_k=10
        )
        m_nr_fus = compute_query_retrieval_metrics(
            s_fus[qi], c_ids, pos_ids, ref_id=ref_id, exclude_ref=True, k_list=(1, 5, 10, 50), map_k=10
        )
        top50_idx_raw = _topk_indices_from_scores(s_fus[qi], c_ids, 50)
        top50_ids_raw = [c_ids[int(ci)] for ci in top50_idx_raw]
        top50_scores_raw = [float(s_fus[qi, int(ci)]) for ci in top50_idx_raw]

        baselines_summary: Dict[str, Any] = {}
        for mname, smat in mode_mats.items():
            mr = m_raw_fus if mname == "multimodal" else compute_query_retrieval_metrics(
                smat[qi], c_ids, pos_ids, ref_id=ref_id, exclude_ref=False, k_list=(1, 5, 10, 50), map_k=10
            )
            mn = m_nr_fus if mname == "multimodal" else compute_query_retrieval_metrics(
                smat[qi], c_ids, pos_ids, ref_id=ref_id, exclude_ref=True, k_list=(1, 5, 10, 50), map_k=10
            )
            mode_agg_raw[mname]["ap10"].append(mr["ap_at_k"])
            mode_agg_raw[mname]["r1"].append(mr["r_at_k"][1])
            mode_agg_raw[mname]["r10"].append(mr["r_at_k"][10])
            mode_agg_raw[mname]["r50"].append(mr["r_at_k"][50])
            mode_agg_raw[mname]["ref_copy_at1"].append(1.0 if mr["ref_copy_at1"] else 0.0)
            mode_agg_nr[mname]["ap10"].append(mn["ap_at_k"])
            mode_agg_nr[mname]["r1"].append(mn["r_at_k"][1])
            mode_agg_nr[mname]["r10"].append(mn["r_at_k"][10])
            mode_agg_nr[mname]["r50"].append(mn["r_at_k"][50])
            baselines_summary[mname] = {
                "raw_ap10": mr["ap_at_k"],
                "noref_ap10": mn["ap_at_k"],
                "raw_r1": mr["r_at_k"][1],
                "noref_r1": mn["r_at_k"][1],
                "raw_r10": mr["r_at_k"][10],
                "noref_r10": mn["r_at_k"][10],
                "ref_copy_at1": mr["ref_copy_at1"],
                "best_pos_rank_raw": mr["best_pos_rank"],
                "best_pos_rank_noref": mn["best_pos_rank"],
            }

        pp_full_rows.append({
            "query_id": qid,
            "ref_id": ref_id,
            "source_group_id": ref_id,
            "category": r.get("category"),
            "l1_interest": md.get("l1_interest"),
            "pos_ids": pos_ids,
            "ref_is_positive": m_raw_fus["ref_is_positive"],
            "positive_ranks_raw": m_raw_fus["positive_ranks"],
            "positive_ranks_noref": m_nr_fus["positive_ranks"],
            "top50_ids_raw": top50_ids_raw,
            "top50_scores_raw": top50_scores_raw,
            "ref_rank_raw": m_raw_fus["ref_rank_raw"],
            "raw_ap10": m_raw_fus["ap_at_k"],
            "noref_ap10": m_nr_fus["ap_at_k"],
            "raw_r1": m_raw_fus["r_at_k"][1],
            "raw_r10": m_raw_fus["r_at_k"][10],
            "raw_r50": m_raw_fus["r_at_k"][50],
            "noref_r1": m_nr_fus["r_at_k"][1],
            "noref_r10": m_nr_fus["r_at_k"][10],
            "noref_r50": m_nr_fus["r_at_k"][50],
            "ref_copy_at1": m_raw_fus["ref_copy_at1"],
            "n_ties_at_top1_raw": m_raw_fus["n_ties_at_top1"],
            "n_ties_at_top1_noref": m_nr_fus["n_ties_at_top1"],
            "baselines": baselines_summary,
        })

    p_full_pq = output_dir / "pinpoint_corpus_full_per_query.jsonl"
    write_jsonl_atomic(p_full_pq, pp_full_rows)

    gallery_summary_109k: Dict[str, Any] = {}
    for mname in mode_mats:
        gallery_summary_109k[mname] = {
            "raw_mAP@10": cluster_bootstrap_ci(mode_agg_raw[mname]["ap10"], group_ids_te),
            "raw_R@1": cluster_bootstrap_ci(mode_agg_raw[mname]["r1"], group_ids_te),
            "raw_R@10": cluster_bootstrap_ci(mode_agg_raw[mname]["r10"], group_ids_te),
            "raw_R@50": cluster_bootstrap_ci(mode_agg_raw[mname]["r50"], group_ids_te),
            "noref_mAP@10": cluster_bootstrap_ci(mode_agg_nr[mname]["ap10"], group_ids_te),
            "noref_R@1": cluster_bootstrap_ci(mode_agg_nr[mname]["r1"], group_ids_te),
            "noref_R@10": cluster_bootstrap_ci(mode_agg_nr[mname]["r10"], group_ids_te),
            "noref_R@50": cluster_bootstrap_ci(mode_agg_nr[mname]["r50"], group_ids_te),
            "RefCopy@1": cluster_bootstrap_ci(mode_agg_raw[mname]["ref_copy_at1"], group_ids_te),
        }
    gallery_summary_109k["paired_multimodal_minus_score_add_dev"] = {
        "noref_mAP@10": paired_cluster_bootstrap_ci(
            mode_agg_nr["multimodal"]["ap10"], mode_agg_nr["score_add_dev"]["ap10"], group_ids_te
        ),
        "raw_mAP@10": paired_cluster_bootstrap_ci(
            mode_agg_raw["multimodal"]["ap10"], mode_agg_raw["score_add_dev"]["ap10"], group_ids_te
        ),
        "noref_R@1": paired_cluster_bootstrap_ci(
            mode_agg_nr["multimodal"]["r1"], mode_agg_nr["score_add_dev"]["r1"], group_ids_te
        ),
    }

    # ------------------------------------------------------------------
    # Output 2: pinpoint_corpus_test_parity.json (slice exact 8,609 corpus_test)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 2: pinpoint_corpus_test_parity.json (8,609 slice)...", flush=True)
    ct_ids = sorted(ct_id_set)
    ct_cols = np.asarray([cid2i[c] for c in ct_ids], dtype=np.int64)
    v2_alpha_ct = float(v2_pp.get("alpha_dev", 0.4))
    ct_mats = {
        "multimodal": s_fus[:, ct_cols],
        "img_only": s_img[:, ct_cols],
        "txt_only": s_txt[:, ct_cols],
        "score_add_50": s_add50[:, ct_cols],
        "score_add_dev": (v2_alpha_ct * s_img[:, ct_cols] + (1.0 - v2_alpha_ct) * s_txt[:, ct_cols]),
    }
    ct_metrics_v3: Dict[str, Any] = {}
    parity_diffs: Dict[str, Any] = {}
    v2_gal = v2_pp.get("gallery_metrics", {})
    for mname, smat in ct_mats.items():
        r_aps, r_r1s, nr_aps, nr_r1s, rc1s = [], [], [], [], []
        for qi, r in enumerate(pp_te):
            pos_ids = sorted({str(p) for p in r["positive_ids"]})
            mr = compute_query_retrieval_metrics(smat[qi], ct_ids, pos_ids, ref_id=r["ref_id"], exclude_ref=False, k_list=(1,), map_k=10)
            mn = compute_query_retrieval_metrics(smat[qi], ct_ids, pos_ids, ref_id=r["ref_id"], exclude_ref=True, k_list=(1,), map_k=10)
            r_aps.append(mr["ap_at_k"])
            r_r1s.append(mr["r_at_k"][1])
            nr_aps.append(mn["ap_at_k"])
            nr_r1s.append(mn["r_at_k"][1])
            rc1s.append(1.0 if mr["ref_copy_at1"] else 0.0)
        v3_m = {
            "raw_mAP@10": float(np.mean(r_aps)),
            "raw_R@1": float(np.mean(r_r1s)),
            "noref_mAP@10": float(np.mean(nr_aps)),
            "noref_R@1": float(np.mean(nr_r1s)),
            "RefCopy@1": float(np.mean(rc1s)),
        }
        ct_metrics_v3[mname] = v3_m
        if mname in v2_gal:
            parity_diffs[mname] = {
                mk_m: {
                    "v2": float(v2_gal[mname][mk_m]),
                    "v3": float(v3_m[mk_m]),
                    "abs_diff": abs(float(v3_m[mk_m]) - float(v2_gal[mname][mk_m])),
                }
                for mk_m in ("raw_mAP@10", "raw_R@1", "noref_mAP@10", "noref_R@1", "RefCopy@1")
                if mk_m in v2_gal[mname]
            }

    max_parity_diff = max(
        (d["abs_diff"] for m_dict in parity_diffs.values() for d in m_dict.values()),
        default=0.0,
    )
    parity_payload = {
        "suite": "pinpoint_corpus_test_parity",
        "corpus_scope": "corpus_test_subset_from_corpus_full_embeddings",
        "n_gallery_images": len(ct_ids),
        "n_queries": len(pp_te),
        "v2_source": str(v2_pp_path),
        "v2_alpha_dev": v2_alpha_ct,
        "v3_metrics": ct_metrics_v3,
        "v2_vs_v3_diff": parity_diffs,
        "max_abs_diff": float(max_parity_diff),
        "parity_ok_tol_5e_3": bool(max_parity_diff < 5e-3),
    }
    p_parity = output_dir / "pinpoint_corpus_test_parity.json"
    write_json_atomic(p_parity, parity_payload)

    # ------------------------------------------------------------------
    # Output 3: v07_gme_pinpoint_full_e05_per_query.jsonl (E05 / F29 on 109k)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 3: v07_gme_pinpoint_full_e05_per_query.jsonl...", flush=True)
    e05_rows: List[Dict[str, Any]] = []
    pq_by_qid = {r["query_id"]: r for r in pp_full_rows}

    def _sgn_1e5(x: float) -> str:
        if x > TIE_TOLERANCE_PRIMARY:
            return "+"
        if x < -TIE_TOLERANCE_PRIMARY:
            return "-"
        return "0"

    for qi, r in enumerate(pp_te):
        qid = str(r["query_id"])
        ref_id = str(r["ref_id"])
        pos_set = set(str(p) for p in r["positive_ids"])
        negs = [str(x) for x in r.get("negative_ids", []) if str(x) not in pos_set and str(x) != ref_id and str(x) in cid2i]
        if not negs or str(r["positive_ids"][0]) not in cid2i:
            continue
        pos_id = str(r["positive_ids"][0])
        neg_id = negs[0]
        pi, ni = cid2i[pos_id], cid2i[neg_id]

        d_img = float(s_img[qi, pi] - s_img[qi, ni])
        d_txt = float(s_txt[qi, pi] - s_txt[qi, ni])
        d_fus = float(s_fus[qi, pi] - s_fus[qi, ni])
        d_50 = float(s_add50[qi, pi] - s_add50[qi, ni])
        d_dev = float(s_adddev[qi, pi] - s_adddev[qi, ni])

        b_info = pq_by_qid[qid]["baselines"]
        e05_rows.append({
            "query_id": qid,
            "group_id": ref_id,
            "source_group_id": ref_id,
            "category": r.get("category"),
            "pos_id": pos_id,
            "neg_id": neg_id,
            "neg_type": "verified_explicit_neg",
            "m_img": d_img,
            "m_txt": d_txt,
            "m_fus": d_fus,
            "m_add50": d_50,
            "m_adddev": d_dev,
            "alpha_dev": alpha_dev_full,
            "signs_tol1e5": {"I": _sgn_1e5(d_img), "T": _sgn_1e5(d_txt), "F": _sgn_1e5(d_fus)},
            "n_ties_tol1e5": int(sum(1 for x in (d_img, d_txt, d_fus, d_50, d_dev) if abs(x) <= TIE_TOLERANCE_PRIMARY)),
            "rank_fus": b_info["multimodal"]["best_pos_rank_noref"],
            "rank_add50": b_info["score_add_50"]["best_pos_rank_noref"],
            "rank_adddev": b_info["score_add_dev"]["best_pos_rank_noref"],
            "rank_img": b_info["img_only"]["best_pos_rank_noref"],
            "rank_txt": b_info["txt_only"]["best_pos_rank_noref"],
            "rank_fus_raw": b_info["multimodal"]["best_pos_rank_raw"],
            "rank_add50_raw": b_info["score_add_50"]["best_pos_rank_raw"],
            "rank_adddev_raw": b_info["score_add_dev"]["best_pos_rank_raw"],
        })

    p_e05_pq = output_dir / "v07_gme_pinpoint_full_e05_per_query.jsonl"
    write_jsonl_atomic(p_e05_pq, e05_rows)

    e05_summary = {
        "n_queries": len(e05_rows),
        "alpha_dev": alpha_dev_full,
        "vs_score_add_50_by_tol": {
            str(tol): _summarize_e05_sign_and_rescue(e05_rows, eps_tie=tol, baseline_field="m_add50")
            for tol in TIE_TOLERANCE_SENSITIVITY
        },
        "vs_score_add_dev_by_tol": {
            str(tol): _summarize_e05_sign_and_rescue(e05_rows, eps_tie=tol, baseline_field="m_adddev")
            for tol in TIE_TOLERANCE_SENSITIVITY
        },
        "pair_margin_means_ci": {
            k: cluster_bootstrap_ci([r[k] for r in e05_rows], [r["source_group_id"] for r in e05_rows])
            for k in ("m_img", "m_txt", "m_fus", "m_add50", "m_adddev")
        },
    }

    # ------------------------------------------------------------------
    # Output 4: v07_gme_pinpoint_full_shortlist_k50.json (Minimal K=50)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 4: v07_gme_pinpoint_full_shortlist_k50.json...", flush=True)
    e05_acc50 = e05_summary["vs_score_add_50_by_tol"][str(TIE_TOLERANCE_PRIMARY)]["vs_baseline"]["acc_B_non_tie"]
    e05_accdev = e05_summary["vs_score_add_dev_by_tol"][str(TIE_TOLERANCE_PRIMARY)]["vs_baseline"]["acc_B_non_tie"]
    shortlist_sum, shortlist_pq = compute_shortlist_k50_diagnostic(
        s_fus=s_fus,
        s_img=s_img,
        s_txt=s_txt,
        s_add50=s_add50,
        s_adddev=s_adddev,
        test_queries=pp_te,
        gallery_ids=c_ids,
        e05_acc_vs_add50=e05_acc50,
        e05_acc_vs_adddev=e05_accdev,
        k=SHORTLIST_K,
    )
    p_short_pq = output_dir / "v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl"
    write_jsonl_atomic(p_short_pq, shortlist_pq)
    p_short = output_dir / "v07_gme_pinpoint_full_shortlist_k50.json"
    write_json_atomic(p_short, shortlist_sum)

    # ------------------------------------------------------------------
    # Output 5: v07_gme_pinpoint_full_e13_per_query.jsonl (3 contrasts)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 5: v07_gme_pinpoint_full_e13_per_query.jsonl...", flush=True)
    e13_sum, e13_pq = compute_e13_corpus_full(
        s_fus=s_fus,
        test_queries=pp_te,
        gallery_ids=c_ids,
        coh=coh,
        clip_gal_pred_path=clip_gal_pred_path,
        seeds=E13_RANDOM_SEEDS,
    )
    p_e13_pq = output_dir / "v07_gme_pinpoint_full_e13_per_query.jsonl"
    write_jsonl_atomic(p_e13_pq, e13_pq)

    # ------------------------------------------------------------------
    # Output 6: v07_gme_pinpoint_f26_bank_scores.jsonl (88 episodes floats)
    # ------------------------------------------------------------------
    print("[V07-GME-V3] Computing Output 6: v07_gme_pinpoint_f26_bank_scores.jsonl...", flush=True)
    te_qid2i = {str(r["query_id"]): i for i, r in enumerate(pp_te)}
    st_keys = ("11_both_ok", "10_edit_only_viol_cat", "01_cat_only_viol_edit", "00_neither")
    f26_rows: List[Dict[str, Any]] = []
    f26_counts = Counter()
    for e in f26_eps:
        qid = str(e["query_id"])
        qi = te_qid2i[qid]
        cand_ids = [str(e["states"][k]) for k in st_keys]
        c_idxs = [cid2i[cid] for cid in cand_ids]
        joint_sc = [float(s_fus[qi, ci]) for ci in c_idxs]
        img_sc = [float(s_img[qi, ci]) for ci in c_idxs]
        txt_sc = [float(s_txt[qi, ci]) for ci in c_idxs]
        # [4 candidates, 2 clauses]: [preserve_img_tower, edit_txt_tower]
        atomic_sc = [[si, st] for si, st in zip(img_sc, txt_sc)]
        assert np.all(np.isfinite(joint_sc)) and np.all(np.isfinite(atomic_sc))
        ranked_joint = rank_candidates_deterministic(joint_sc, cand_ids)
        top1_state = st_keys[cand_ids.index(ranked_joint["top1_id"])]
        f26_counts[top1_state] += 1
        f26_rows.append({
            "episode_id": str(e["episode_id"]),
            "query_id": qid,
            "ref_id": str(e["ref_id"]),
            "source_group_id": str(e["ref_id"]),
            "dataset": "pinpoint",
            "model": "v07_gme_2b",
            "arm": "baseline",
            "candidate_ids": cand_ids,
            "state_keys": list(st_keys),
            "clause_texts": ["visual_preservation_img_tower", str(e["text"])],
            "atomic_scores": atomic_sc,
            "joint_scores": joint_sc,
            "preserve_img_scores": img_sc,
            "edit_txt_scores": txt_sc,
            "proxy_top1_state": top1_state,
            "preserve_scope": e.get("preserve_scope"),
            "query_requested_preserve_status": e.get("query_requested_preserve_status"),
            "label_source": "proxy_awaiting_human",
        })
    p_f26_pq = output_dir / "v07_gme_pinpoint_f26_bank_scores.jsonl"
    write_jsonl_atomic(p_f26_pq, f26_rows)
    if output_dir.name == "v07_gme_pinpoint_full":
        mirror_p = output_dir.parent / "locked_candidate_banks/pinpoint__v07_gme_2b__e09_f26_scores.jsonl"
        write_jsonl_atomic(mirror_p, f26_rows)

    # ------------------------------------------------------------------
    # Output 7: v07_gme_pinpoint_full_summary.json (+ full SHA-256 digests)
    # ------------------------------------------------------------------
    elapsed = round(time.time() - t0, 2)
    output_files = [
        output_dir / "gallery_embs_fp16.npy",
        output_dir / "gallery_ids.json",
        output_dir / "query_fusion_embs_fp16.npy",
        output_dir / "query_img_embs_fp16.npy",
        output_dir / "query_txt_embs_fp16.npy",
        output_dir / "query_ids.json",
        p_full_pq,
        p_parity,
        p_e05_pq,
        p_short_pq,
        p_short,
        p_e13_pq,
        p_f26_pq,
    ]
    summary_payload: Dict[str, Any] = {
        "suite": "V07_gme_pinpoint_full_v3",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "code_version": V3_CODE_VERSION,
        "evidence_tier": "independent_confirmation",
        "eval_mode": "frozen_zero_shot_generalist",
        "dataset": "pinpoint",
        "corpus_scope": "corpus_full",
        "n_gallery_images": len(c_ids),
        "n_test_queries": len(pp_te),
        "n_dev_queries": len(pp_va),
        "model": GME_MODEL_ID,
        "hf_revision": GME_REVISION,
        "gme_config": enc["gme_config"],
        "cache_status": {
            "used_cached_gallery": enc["used_cached_gallery"],
            "used_cached_queries": enc["used_cached_queries"],
        },
        "dev_alpha_tuning": dev_alpha_full,
        "gallery_metrics_corpus_full": gallery_summary_109k,
        "corpus_test_parity": parity_payload,
        "e05_corpus_full": e05_summary,
        "shortlist_k50": shortlist_sum,
        "e13_corpus_full": e13_sum,
        "f26_proxy_summary_awaiting_human": {
            "label_source": "proxy_awaiting_human",
            "n_episodes": len(f26_rows),
            "counts": dict(f26_counts),
        },
        "elapsed_sec": elapsed,
        "file_digests": {p.name: record_file_digest(p) for p in output_files if p.is_file()},
    }
    p_summary = output_dir / "v07_gme_pinpoint_full_summary.json"
    write_json_atomic(p_summary, summary_payload)
    print(
        f"[V07-GME-V3 DONE] corpus_full (109,598): "
        f"noref_mAP@10={gallery_summary_109k['multimodal']['noref_mAP@10']['mean']:.4f} "
        f"vs add_dev={gallery_summary_109k['score_add_dev']['noref_mAP@10']['mean']:.4f} "
        f"| parity max_diff={max_parity_diff:.6f} | {elapsed:.1f}s -> {p_summary}",
        flush=True,
    )
    return summary_payload


def _topk_indices_from_scores(scores_1d: np.ndarray, ids_list: Sequence[str], k: int) -> np.ndarray:
    n = int(scores_1d.shape[0])
    k_use = min(int(k), n)
    s64 = np.asarray(scores_1d, dtype=np.float64)
    if k_use == n:
        return np.asarray(sorted(range(n), key=lambda i: (-float(s64[i]), str(ids_list[i]))), dtype=np.int64)
    thr = float(np.partition(s64, n - k_use)[n - k_use])
    cands = np.flatnonzero(s64 >= thr)
    ord_c = sorted(cands.tolist(), key=lambda i: (-float(s64[i]), str(ids_list[i])))
    return np.asarray(ord_c[:k_use], dtype=np.int64)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V07 GME-2B PinPoint corpus_full (109,598) evaluator (v3).")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        default=V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full",
        help="Target output directory under 20261201_repair_v3/.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="GPU batch size (safe default 64 for 16 GB VRAM).")
    parser.add_argument("--num-workers", type=int, default=6, help="ThreadPool image decode workers (<= 8).")
    parser.add_argument("--resume", action="store_true", help="Resume chunked encoding or reuse verified cached embeddings.")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached outputs exist.")
    parser.add_argument(
        "--skip-encode-if-cached",
        action="store_true",
        help="Skip GPU encoding whenever cached .npy/.json files match expected IDs & SHA-256 digests.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs, local HF cache, and exit with 0 GPU calls.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_d = Path(args.output_dir)
    if out_d.name == "20261201_repair_v3":
        out_d = out_d / "v07_gme_pinpoint_full"
    res = run_v07_gme_pinpoint_full(
        output_dir=out_d,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        resume=bool(args.resume and not args.force),
        skip_encode_if_cached=bool(args.skip_encode_if_cached and not args.force),
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
