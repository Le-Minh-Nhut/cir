#!/usr/bin/env python3
"""V03 Mechanism & Disjoint Holdout + E05 Minimal K=50 Shortlist + Locked Candidate Banks (GPU Jobs 2 & 3).

Strict design & compatibility:
  - Python 3.9+ compatible, zero hard scipy dependency inside worker paths (imports cleanly in all 16 model envs).
  - Read-only with respect to `workbench/probes/`, `workbench/probes_v2/`, and `20261129_rerun_v2/`.
  - Runs as orchestrator in `ctl312h` (locking holdout/splits purely on CPU first, then spawning ONE isolated GPU
    subprocess at a time inside each model's pinned virtualenv + PYTHONPATH).
  - Supports `--stage` (`v03_mechanism_and_holdout`, `e05_minimal_shortlist`, `locked_candidate_banks`, `all`),
    `--models`, `--datasets`, `--dry-run`, `--resume`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY, MODEL_SPECS, resolve_checkpoint_for  # noqa: E402
from workbench.probes_v3 import (  # noqa: E402
    PROTOCOL_VERSION,
    RUN_ID,
    TIE_TOLERANCE_PRIMARY,
    V1_ARTIFACT_ROOT,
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

EDIR_DIR: Path = REPO_ROOT / "data/EDIR"
EDIR_SPLIT: Path = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR: Path = REPO_ROOT / "data/PinPoint"
FIQ_DIR: Path = REPO_ROOT / "data/FashionIQ"

HOLDOUT_SEED: int = 20261201
HOLDOUT_N: int = 120

DEFAULT_V03_MODELS: Tuple[str, ...] = ("sprc", "conesep", "clip4cir")
DEFAULT_E05_SHORTLIST_MODELS: Tuple[str, ...] = ("clip4cir", "conesep", "sprc")
DEFAULT_BANK_MODELS: Tuple[str, ...] = tuple(spec.key for spec in MODEL_SPECS)

GALLERY_SCORE_ORDER_K_DROP: int = 4
INTERNAL_QFORMER_MASK_K: int = 4
TARGET_QFORMER_LAYER_IDX: int = 5  # Layer 6 of 12: midpoint after initial cross-attn, propagates to [CLS] & pass-2


# ---------------------------------------------------------------------------
# Pure-CPU Pre-Execution Locks (Run BEFORE loading any model weights!)
# ---------------------------------------------------------------------------

def _compute_edir_diff_roi_and_sham_fallback(ref_path: str, pos_path: str, box_frac: float = 0.38) -> Dict[str, Any]:
    """Pure PIL/NumPy fallback for aligned EDIR diff ROI + lowest-energy sham when cv2 is unavailable."""
    try:
        with PIL.Image.open(ref_path) as im1, PIL.Image.open(pos_path) as im2:
            a = np.asarray(im1.convert("RGB").resize((224, 224), PIL.Image.BILINEAR), dtype=np.float32)
            b = np.asarray(im2.convert("RGB").resize((224, 224), PIL.Image.BILINEAR), dtype=np.float32)
    except Exception:
        return {"roi_box": [0.31, 0.31, 0.69, 0.69], "sham_box": [0.02, 0.02, 0.40, 0.40], "diff_energy_ratio": 1.0}

    diff = np.mean(np.abs(a - b), axis=2).astype(np.float64)
    # Pure NumPy separable 15x15 Gaussian blur (cv2 sigma default for k=15 is 2.6)
    xs_k = np.arange(-7, 8, dtype=np.float64)
    kern = np.exp(-0.5 * (xs_k / 2.6) ** 2)
    kern /= kern.sum()
    p0 = np.pad(diff, ((7, 7), (0, 0)), mode="reflect")
    blur_v = sum(kern[i] * p0[i : i + 224, :] for i in range(15))
    p1 = np.pad(blur_v, ((0, 0), (7, 7)), mode="reflect")
    diff_smooth = sum(kern[i] * p1[:, i : i + 224] for i in range(15))
    bh = max(32, int(round(224 * box_frac)))
    bw = bh
    integ = np.pad(np.cumsum(np.cumsum(diff_smooth, axis=0), axis=1), ((1, 0), (1, 0)), mode="constant")
    ys = np.arange(0, 224 - bh + 1, 4)
    xs = np.arange(0, 224 - bw + 1, 4)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    sums = integ[yy + bh, xx + bw] - integ[yy, xx + bw] - integ[yy + bh, xx] + integ[yy, xx]
    max_idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
    ry, rx = int(ys[max_idx[0]]), int(xs[max_idx[1]])
    roi_energy = float(sums[max_idx])

    best_sham = (0, 0)
    best_sham_energy = float("inf")
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ix1, iy1 = max(rx, int(x)), max(ry, int(y))
            ix2, iy2 = min(rx + bw, int(x) + bw), min(ry + bh, int(y) + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            iou = inter / float(2 * bw * bh - inter + 1e-6)
            if iou < 0.05:
                en = float(sums[iy, ix])
                if en < best_sham_energy:
                    best_sham_energy = en
                    best_sham = (int(x), int(y))
    sx, sy = best_sham
    return {
        "roi_box": [round(rx / 224.0, 4), round(ry / 224.0, 4), round((rx + bw) / 224.0, 4), round((ry + bh) / 224.0, 4)],
        "sham_box": [round(sx / 224.0, 4), round(sy / 224.0, 4), round((sx + bw) / 224.0, 4), round((sy + bh) / 224.0, 4)],
        "diff_energy_ratio": round(roi_energy / max(best_sham_energy, 1e-3), 3),
        "box_area_frac": round((bw * bh) / float(224 * 224), 4),
    }


def _compute_edir_roi_and_shams_cpu(
    ref_path: str,
    pos_path: str,
    query_id: str,
    box_frac: float = 0.38,
) -> Dict[str, Any]:
    """Deterministic EDIR diff ROI + low-energy sham + Sobel saliency sham + random sham (CPU-only)."""
    try:
        import cv2
        from workbench.probes.build_cohorts import _compute_edir_diff_roi_and_sham
    except ImportError:
        cv2 = None  # type: ignore[assignment]
        _compute_edir_diff_roi_and_sham = _compute_edir_diff_roi_and_sham_fallback

    boxes = _compute_edir_diff_roi_and_sham(ref_path, pos_path, box_frac=box_frac)
    roi_box = boxes["roi_box"]
    rx1, ry1, rx2, ry2 = [float(v) for v in roi_box]
    bw_f = max(0.15, rx2 - rx1)
    bh_f = max(0.15, ry2 - ry1)
    try:
        with PIL.Image.open(ref_path) as im:
            gray = np.asarray(im.convert("L").resize((224, 224), PIL.Image.BILINEAR), dtype=np.float32)
        if cv2 is not None:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        else:
            p = np.pad(gray, 1, mode="edge")
            gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
            gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
        sal = np.hypot(gx, gy)
    except Exception:
        sal = np.ones((224, 224), dtype=np.float32)

    bw = max(24, int(round(bw_f * 224)))
    bh = max(24, int(round(bh_f * 224)))
    rx = int(round(rx1 * 224))
    ry = int(round(ry1 * 224))
    roi_sal = float(sal[max(0, ry):min(224, ry + bh), max(0, rx):min(224, rx + bw)].mean())

    cands: List[Tuple[float, float, List[float]]] = []
    for y in range(0, 224 - bh + 1, 8):
        for x in range(0, 224 - bw + 1, 8):
            ix1, iy1 = max(rx, x), max(ry, y)
            ix2, iy2 = min(rx + bw, x + bw), min(ry + bh, y + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            iou = inter / float(2 * bw * bh - inter + 1e-6)
            if iou < 0.05:
                s_val = float(sal[y:y + bh, x:x + bw].mean())
                box = [
                    round(x / 224.0, 4),
                    round(y / 224.0, 4),
                    round((x + bw) / 224.0, 4),
                    round((y + bh) / 224.0, 4),
                ]
                cands.append((abs(s_val - roi_sal), s_val, box))

    if not cands:
        fallback = [0.02, 0.02, round(0.02 + bw_f, 4), round(0.02 + bh_f, 4)]
        sal_sham = fallback
        rand_sham = fallback
    else:
        cands.sort(key=lambda t: (t[0], t[2]))
        sal_sham = cands[0][2]
        seed_q = int(query_id) if str(query_id).isdigit() else HOLDOUT_SEED
        rng_l = random.Random(seed_q)
        cands_rand = list(cands)
        rng_l.shuffle(cands_rand)
        rand_sham = cands_rand[0][2]

    return {
        "oracle_roi_box": roi_box,
        "oracle_sham_box": boxes["sham_box"],
        "saliency_sham_box": sal_sham,
        "random_sham_box": rand_sham,
    }


def lock_edir_v03_holdout(
    output_path: Optional[Path] = None,
    seed: int = HOLDOUT_SEED,
    n_queries: int = HOLDOUT_N,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Deterministically lock n=120 EDIR test queries (1/scene) disjoint from ALL v1 e04_f28 & v2 test_v03 scenes."""
    out_p = Path(output_path) if output_path is not None else (V3_ARTIFACT_ROOT / "v03_mechanism/edir_v03_holdout_manifest.json")
    if out_p.is_file():
        existing = read_json(out_p)
        chk = existing.get("exclusion_check", {})
        if (
            existing.get("seed") == int(seed)
            and existing.get("n_queries") == int(n_queries)
            and existing.get("scope") == "independent_confirmation"
            and chk.get("overlap_any_scene") == 0
            and chk.get("overlap_any_qid") == 0
            and len(existing.get("rows", [])) == int(n_queries)
        ):
            return existing

    edir_te = read_jsonl(EDIR_SPLIT / "test.jsonl")
    te_scene_by_qid = {str(r["query_id"]): str(r["metadata"]["stem_base"]) for r in edir_te}

    v1_diag = read_json(V1_ARTIFACT_ROOT / "manifest/diagnostic_cohorts.json")
    coh_v2 = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")

    v1_qids: set = set()
    v1_scenes: set = set()
    for _, stratum_rows in (v1_diag.get("e04_f28", {}).get("edir", {}) or {}).items():
        for rec in stratum_rows:
            qid = str(rec["query_id"])
            v1_qids.add(qid)
            if "group_id" in rec:
                v1_scenes.add(str(rec["group_id"]))
            if qid in te_scene_by_qid:
                v1_scenes.add(te_scene_by_qid[qid])

    v2_v03_test = coh_v2.get("v03_test", [])
    v2_qids = {str(r["query_id"]) for r in v2_v03_test}
    v2_scenes = {str(r["group_id"]) for r in v2_v03_test}
    for qid in v2_qids:
        if qid in te_scene_by_qid:
            v2_scenes.add(te_scene_by_qid[qid])

    excl_scenes = v1_scenes | v2_scenes
    excl_qids = v1_qids | v2_qids

    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_elig_queries = 0
    for r in edir_te:
        qid = str(r["query_id"])
        scene = str(r["metadata"]["stem_base"])
        if scene in excl_scenes or qid in excl_qids:
            continue
        by_scene[scene].append(r)
        n_elig_queries += 1

    sorted_scenes = sorted(by_scene.keys())
    if len(sorted_scenes) < int(n_queries):
        raise RuntimeError(f"Not enough untouched EDIR scenes ({len(sorted_scenes)} < {n_queries})")

    rng = random.Random(int(seed))
    shuffled_scenes = list(sorted_scenes)
    rng.shuffle(shuffled_scenes)
    picked_scenes = shuffled_scenes[: int(n_queries)]

    rows_out: List[Dict[str, Any]] = []
    for sc in picked_scenes:
        cands = sorted(by_scene[sc], key=lambda x: (int(x["query_id"]) if str(x["query_id"]).isdigit() else 0, str(x["query_id"])))
        chosen = rng.choice(cands)
        rp = str(EDIR_DIR / chosen["ref_image_rel"])
        pp = str(EDIR_DIR / "imgs_mc" / chosen["positive_ids"][0])
        qid = str(chosen["query_id"])
        box_info = _compute_edir_roi_and_shams_cpu(rp, pp, qid, box_frac=0.38)
        rows_out.append({
            "query_id": qid,
            "group_id": sc,
            "scene_id": sc,
            "stratum": "untouched_holdout",
            "category": str(chosen["category"]),
            "ref_id": str(chosen["ref_id"]),
            "ref_path": rp,
            "pos_id": str(chosen["positive_ids"][0]),
            "neg_id": str(chosen["negative_ids"][0]),
            "text": str(chosen["text"]),
            **box_info,
            "non_oracle_roi_box": [0.31, 0.31, 0.69, 0.69],
        })

    sel_qids = [r["query_id"] for r in rows_out]
    sel_scenes = [r["scene_id"] for r in rows_out]
    assert len(set(sel_scenes)) == int(n_queries), "Holdout must contain exactly 1 query per scene"
    assert len(set(sel_qids)) == int(n_queries), "Holdout query_ids must be unique"

    v1_scene_ov = len(set(sel_scenes) & v1_scenes)
    v2_scene_ov = len(set(sel_scenes) & v2_scenes)
    v1_qid_ov = len(set(sel_qids) & v1_qids)
    v2_qid_ov = len(set(sel_qids) & v2_qids)
    assert v1_scene_ov == 0 and v2_scene_ov == 0, f"Scene overlap detected: v1={v1_scene_ov}, v2={v2_scene_ov}"
    assert v1_qid_ov == 0 and v2_qid_ov == 0, f"Query overlap detected: v1={v1_qid_ov}, v2={v2_qid_ov}"

    manifest = {
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "scope": "independent_confirmation",
        "seed": int(seed),
        "n_queries": len(rows_out),
        "query_ids": sel_qids,
        "scene_ids": sel_scenes,
        "non_oracle_roi_box_status": "pending_clip_localizer",
        "exclusion_check": {
            "n_v1_e04_f28_qids": len(v1_qids),
            "n_v1_e04_f28_scenes": len(v1_scenes),
            "n_v2_test_v03_qids": len(v2_qids),
            "n_v2_test_v03_scenes": len(v2_scenes),
            "n_eligible_untouched_scenes": len(sorted_scenes),
            "n_eligible_untouched_queries": n_elig_queries,
            "v1_f28_scene_overlap": v1_scene_ov,
            "v2_test_v03_scene_overlap": v2_scene_ov,
            "v1_f28_qid_overlap": v1_qid_ov,
            "v2_test_v03_qid_overlap": v2_qid_ov,
            "overlap_any_scene": v1_scene_ov + v2_scene_ov,
            "overlap_any_qid": v1_qid_ov + v2_qid_ov,
        },
        "rows": rows_out,
    }
    if not dry_run:
        write_json_atomic(out_p, manifest)
    return manifest


def lock_e08_fiq_stratified_split(
    output_path: Optional[Path] = None,
    coh_v2: Optional[Dict[str, Any]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Create & lock balanced stratified 44/44 dev/test split of `e08_fiq_4state (88)` fixing A02c_fiq."""
    out_p = Path(output_path) if output_path is not None else (V3_ARTIFACT_ROOT / "locked_banks/e08_fiq_4state_stratified_split.json")
    if out_p.is_file():
        existing = read_json(out_p)
        if existing.get("n_total") == 88 and len(existing.get("dev_episode_ids", [])) == 44 and len(existing.get("test_episode_ids", [])) == 44:
            return existing

    coh = coh_v2 if coh_v2 is not None else read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    e4s = list(coh["e08_fiq_4state"])
    assert len(e4s) == 88, f"Expected 88 e08_fiq_4state episodes, got {len(e4s)}"

    by_stratum: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for e in e4s:
        key = (str(e["category"]), str(e["attr_A"]), str(e["attr_B"]))
        by_stratum[key].append(e)

    dev_eps: List[Dict[str, Any]] = []
    test_eps: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    for key in sorted(by_stratum.keys()):
        grp = sorted(by_stratum[key], key=lambda x: str(x["episode_id"]))
        n_pairs = len(grp) // 2
        for idx in range(n_pairs):
            dev_eps.append(grp[2 * idx])
            test_eps.append(grp[2 * idx + 1])
        if len(grp) % 2 == 1:
            leftovers.append(grp[-1])

    # Distribute odd-count leftovers balanced across (attr_A, attr_B, category)
    leftovers.sort(key=lambda x: (str(x["attr_A"]), str(x["attr_B"]), str(x["category"]), str(x["episode_id"])))
    for idx, ep in enumerate(leftovers):
        if idx % 2 == 0:
            dev_eps.append(ep)
        else:
            test_eps.append(ep)

    assert len(dev_eps) == 44 and len(test_eps) == 44
    dev_ids = [str(e["episode_id"]) for e in dev_eps]
    test_ids = [str(e["episode_id"]) for e in test_eps]
    assert len(set(dev_ids) & set(test_ids)) == 0
    dev_imgs = {str(x) for e in dev_eps for x in [e["ref_id"]] + list(e["pool_ids"])}
    test_imgs = {str(x) for e in test_eps for x in [e["ref_id"]] + list(e["pool_ids"])}

    def _dist(eps: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
        return {
            "by_category": dict(sorted(Counter(str(e["category"]) for e in eps).items())),
            "by_attr_pair": dict(sorted(Counter(f"{e['attr_A']}__{e['attr_B']}" for e in eps).items())),
        }

    payload = {
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "split_method": "stratified_category_attrA_attrB_paired_alternating",
        "n_total": len(e4s),
        "n_dev": len(dev_eps),
        "n_test": len(test_eps),
        "image_overlap_dev_test": len(dev_imgs & test_imgs),
        "dev_episode_ids": dev_ids,
        "test_episode_ids": test_ids,
        "split_by_episode_id": {
            **{eid: "dev" for eid in dev_ids},
            **{eid: "test" for eid in test_ids},
        },
        "dev_distribution": _dist(dev_eps),
        "test_distribution": _dist(test_eps),
    }
    if not dry_run:
        write_json_atomic(out_p, payload)
    return payload


def _run_clip_roi_enrichment_for_holdout(holdout_path: Path) -> Dict[str, Any]:
    """Run exact 4x4 CLIP localizer in `limn310-adapted` once to fill `non_oracle_roi_box` on holdout."""
    limn_spec = MODEL_BY_KEY["limn"]
    env = os.environ.copy()
    env["PYTHONPATH"] = limn_spec.pythonpath
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[_k] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    cmd = [
        limn_spec.python,
        str(Path(__file__).resolve()),
        "--clip-roi-worker",
        "--holdout-manifest",
        str(holdout_path),
    ]
    print(f"[V03-V3] Running 4x4 CLIP localizer in limn310-adapted -> {holdout_path}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)
    assert proc.returncode == 0
    return read_json(holdout_path)


def _clip_roi_worker_main(holdout_path: Path) -> None:
    """Inside `limn310-adapted`: exact same 4x4 0.38x0.38 CLIP localizer as `arbiter_enrich_v2.py`."""
    import open_clip
    import torch
    import torch.nn.functional as F

    manifest = read_json(holdout_path)
    rows = manifest["rows"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="datacomp_xl_s13b_b90k")
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model = model.to(device).eval()

    grid_boxes: List[List[float]] = []
    bw = 0.38
    for gy in np.linspace(0.0, 1.0 - bw, 4):
        for gx in np.linspace(0.0, 1.0 - bw, 4):
            grid_boxes.append([round(float(gx), 4), round(float(gy), 4), round(float(gx + bw), 4), round(float(gy + bw), 4)])

    texts = [r["text"] for r in rows]
    with torch.no_grad():
        toks = tokenizer(texts).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            tf = F.normalize(model.encode_text(toks).float(), dim=-1)

    ious: List[float] = []
    for idx, r in enumerate(rows):
        with PIL.Image.open(r["ref_path"]) as im:
            im_rgb = im.convert("RGB")
            crops = []
            w_im, h_im = im_rgb.size
            for x1, y1, x2, y2 in grid_boxes:
                c = im_rgb.crop((
                    int(x1 * w_im),
                    int(y1 * h_im),
                    max(int(x1 * w_im) + 4, int(x2 * w_im)),
                    max(int(y1 * h_im) + 4, int(y2 * h_im)),
                ))
                crops.append(preprocess(c))
        batch = torch.stack(crops).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            cf = F.normalize(model.encode_image(batch).float(), dim=-1)
        sims = (cf @ tf[idx]).cpu().numpy()
        best_i = int(np.argmax(sims))
        box = grid_boxes[best_i]
        r["non_oracle_roi_box"] = box
        r["non_oracle_roi_clip_sim"] = round(float(sims[best_i]), 4)
        ox1, oy1, ox2, oy2 = r["oracle_roi_box"]
        ix1, iy1 = max(ox1, box[0]), max(oy1, box[1])
        ix2, iy2 = min(ox2, box[2]), min(oy2, box[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_o = (ox2 - ox1) * (oy2 - oy1)
        area_n = (box[2] - box[0]) * (box[3] - box[1])
        iou = inter / max(area_o + area_n - inter, 1e-6)
        r["non_oracle_vs_oracle_iou"] = round(float(iou), 4)
        ious.append(iou)

    manifest["non_oracle_roi_box_status"] = "clip_vitl14_datacomp_4x4"
    manifest["mean_non_oracle_vs_oracle_iou"] = float(np.mean(ious)) if ious else 0.0
    write_json_atomic(holdout_path, manifest)
    print(f"[CLIP-ROI-V3] Populated non_oracle_roi_box for {len(rows)} holdout queries (mean IoU={manifest['mean_non_oracle_vs_oracle_iou']:.4f})", flush=True)


# ---------------------------------------------------------------------------
# Stage 1 Worker: V03 Mechanism & Disjoint Holdout (in isolated model env)
# ---------------------------------------------------------------------------

def _map_box_targetpad(
    box_norm: Sequence[float],
    orig_w: int,
    orig_h: int,
    target_ratio: float = 1.25,
) -> Tuple[float, float, float, float]:
    w = float(max(orig_w, 1))
    h = float(max(orig_h, 1))
    actual_ratio = max(w, h) / min(w, h)
    if actual_ratio < target_ratio:
        hp = vp = 0.0
    else:
        scaled_max_wh = max(w, h) / target_ratio
        hp = float(max(int((scaled_max_wh - w) / 2.0), 0))
        vp = float(max(int((scaled_max_wh - h) / 2.0), 0))
    w_pad = w + 2.0 * hp
    h_pad = h + 2.0 * vp
    s_short = min(w_pad, h_pad)
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    return (
        0.5 + (x1 - 0.5) * (w / s_short),
        0.5 + (y1 - 0.5) * (h / s_short),
        0.5 + (x2 - 0.5) * (w / s_short),
        0.5 + (y2 - 0.5) * (h / s_short),
    )


def _rank_patches_for_box(
    box_norm: Sequence[float],
    orig_w: int,
    orig_h: int,
    grid: int,
) -> Tuple[List[int], List[int]]:
    nx1, ny1, nx2, ny2 = _map_box_targetpad(box_norm, orig_w, orig_h)
    bx = 0.5 * (nx1 + nx2)
    by = 0.5 * (ny1 + ny2)
    cx1, cy1, cx2, cy2 = max(0.0, nx1), max(0.0, ny1), min(1.0, nx2), min(1.0, ny2)
    in_box: List[Tuple[float, int, int, int]] = []
    all_p: List[Tuple[float, int, int, int]] = []
    for gy in range(grid):
        cy = (gy + 0.5) / grid
        for gx in range(grid):
            cx = (gx + 0.5) / grid
            pidx = 1 + gy * grid + gx
            dist2 = (cx - bx) ** 2 + (cy - by) ** 2
            item = (dist2, gy, gx, pidx)
            all_p.append(item)
            if cx1 <= cx <= cx2 and cy1 <= cy <= cy2:
                in_box.append(item)
    in_box.sort()
    all_p.sort()
    return [t[3] for t in in_box], [t[3] for t in all_p]


def validate_v03_intervention_metadata(
    intervention_id: str,
    mechanism_label: str,
    is_internal_qformer_ablation: bool,
) -> None:
    """Reject mislabeling gallery 5th-order score ablation as an internal Q-Former ablation."""
    is_gallery_5th = (
        intervention_id.startswith("gallery_token_score_order")
        or "gallery_maxsim_5th_order" in mechanism_label
        or "gallery_score_topk5" in mechanism_label
    )
    if is_gallery_5th and (is_internal_qformer_ablation or "internal_qformer" in intervention_id or "internal_qformer" in mechanism_label):
        raise ValueError(
            f"Gallery 5th-order score ablation MUST NOT be labeled internal Q-Former ablation "
            f"(intervention_id={intervention_id!r}, mechanism_label={mechanism_label!r})"
        )


@contextmanager
def _blip2_qformer_query_hook(
    handle: Any,
    mode: str,
    seed: int = 42,
    k_mask: int = INTERNAL_QFORMER_MASK_K,
    layer_idx: int = TARGET_QFORMER_LAYER_IDX,
) -> Iterator[Dict[str, Any]]:
    """Native PyTorch forward hook on Q-Former query tokens `(B, 32, D)` inside encoder.layer[layer_idx].

    Strictly hooks ONLY the multimodal image+text pass (`args[3]` encoder_hidden_states is not None AND seq_len > q_len),
    modifies ONLY indices `0:q_len` (never touching index `q_len` `[CLS]` or text/padding tokens `q_len:`),
    and verifies zero modification on `[CLS]` + padding tokens!
    """
    m = handle.model
    q_len = int(m.query_tokens.shape[1]) if hasattr(m, "query_tokens") else 32
    layers = m.Qformer.bert.encoder.layer
    target_layer = layers[layer_idx]
    diag: Dict[str, Any] = {
        "mode": mode,
        "hook_module_path": f"model.Qformer.bert.encoder.layer.{layer_idx}",
        "layer_index": int(layer_idx),
        "n_qformer_layers_total": len(layers),
        "n_query_tokens": q_len,
        "query_tokens_slice": f"0:{q_len}",
        "cls_padding_note": f"Only Q-Former query tokens 0:{q_len} touched; [CLS] idx {q_len} and text/padding {q_len+1}: remain unmodified.",
        "hook_calls": 0,
        "tensor_shape": None,
        "dtype": None,
        "l2_norm_samples": [],
        "cls_padding_max_abs_diff": 0.0,
        "masked_indices_sample": [],
    }
    batch_cursor = {"offset": 0}

    def _hook(_mod: Any, args: Tuple[Any, ...], output: Any) -> Any:
        import torch

        # Gate strictly to visual+text cross-attention pass so pass-2 or gallery pass is untouched
        enc_hidden = args[3] if len(args) >= 4 else None
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if enc_hidden is None or hidden.dim() != 3 or hidden.shape[1] <= q_len:
            return output

        bs = int(hidden.shape[0])
        diag["hook_calls"] += 1
        diag["tensor_shape"] = [int(d) for d in hidden.shape]
        diag["dtype"] = str(hidden.dtype)

        q_tok = hidden[:, :q_len, :]
        norms = torch.linalg.norm(q_tok.float(), dim=-1)  # [B, q_len]
        diag["l2_norm_samples"].append(float(norms.mean().item()))

        if mode == "noop":
            h_mod = hidden.clone()
            cls_diff = float((h_mod[:, q_len:, :] - hidden[:, q_len:, :]).abs().max().item())
            diag["cls_padding_max_abs_diff"] = max(diag["cls_padding_max_abs_diff"], cls_diff)
            return (h_mod,) + tuple(output[1:]) if isinstance(output, tuple) else ([h_mod] + list(output[1:]) if isinstance(output, list) else h_mod)

        h_mod = hidden.clone()
        k_use = min(int(k_mask), q_len)
        if mode == "top4_norm_mask":
            top_idx = torch.topk(norms, k=k_use, dim=-1).indices  # [B, k_use]
            for bi in range(bs):
                h_mod[bi, top_idx[bi], :] = 0.0
            if len(diag["masked_indices_sample"]) < 3:
                diag["masked_indices_sample"].append(top_idx[0].cpu().tolist())
        elif mode == "sham_rand4_mask":
            base_off = batch_cursor["offset"]
            for bi in range(bs):
                rng_b = np.random.default_rng(int(seed) + base_off + bi)
                r_idx = rng_b.choice(q_len, size=k_use, replace=False).tolist()
                h_mod[bi, r_idx, :] = 0.0
                if len(diag["masked_indices_sample"]) < 3 and bi == 0:
                    diag["masked_indices_sample"].append(sorted(int(x) for x in r_idx))
        else:
            raise ValueError(f"Unknown internal Q-Former hook mode: {mode}")

        batch_cursor["offset"] += bs
        cls_diff = float((h_mod[:, q_len:, :] - hidden[:, q_len:, :]).abs().max().item())
        assert cls_diff == 0.0, f"Internal Q-Former hook altered [CLS]/padding: diff={cls_diff}"
        diag["cls_padding_max_abs_diff"] = max(diag["cls_padding_max_abs_diff"], cls_diff)
        if isinstance(output, tuple):
            return (h_mod,) + output[1:]
        if isinstance(output, list):
            return [h_mod] + output[1:]
        return h_mod

    handle_hook = target_layer.register_forward_hook(_hook)
    try:
        yield diag
    finally:
        handle_hook.remove()
        if diag["l2_norm_samples"]:
            diag["mean_query_l2_norm"] = float(np.mean(diag["l2_norm_samples"]))
        else:
            diag["mean_query_l2_norm"] = None
        diag.pop("l2_norm_samples", None)


def _eval_v03_model_worker(
    model_key: str,
    output_dir: Path,
    holdout_path: Path,
    seed: int = 42,
    resume: bool = False,
) -> Dict[str, Any]:
    import torch
    from workbench.probes.model_adapter import ModelHandle, _open_pil
    from workbench.probes.worker_eval import _load_dataset_spec, _mask_pil_boxes

    v03_dir = output_dir / "v03_mechanism"
    v03_dir.mkdir(parents=True, exist_ok=True)
    sum_p = v03_dir / f"v03_{model_key}_summary.json"
    if resume and sum_p.is_file():
        prev = read_json(sum_p)
        if prev.get("status") == "ok" and prev.get("code_version") == V3_CODE_VERSION:
            print(f"[V03-V3 SKIP] {model_key} already complete at {sum_p}", flush=True)
            return prev

    t0 = time.time()
    coh_v2 = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    holdout_man = read_json(holdout_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_spec = _load_dataset_spec("edir")
    handle = ModelHandle(model_key, "edir", device)
    bs = 32 if handle.is_blip2 else 64

    c_ids = [str(c) for c in ds_spec["corpus_ids"]]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    c_stems = [Path(c).stem.rsplit("_", 1)[0] for c in c_ids]
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(c_stems):
        stem2idxs[st].append(i)

    g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=6)

    cohorts_to_eval: List[Tuple[str, str, List[Dict[str, Any]]]] = [
        ("test_v03", "reanalysis_of_seen_test", list(coh_v2["v03_test"])),
        ("edir_v03_holdout", "independent_confirmation", list(holdout_man["rows"])),
    ]

    cohort_summaries: Dict[str, Any] = {}
    for cohort_name, scope_lbl, rows in cohorts_to_eval:
        n = len(rows)
        rpaths = [str(r["ref_path"]) for r in rows]
        txts = [str(r["text"]) for r in rows]
        pos_ids = [str(r["pos_id"]) for r in rows]
        neg_ids = [str(r["neg_id"]) for r in rows]
        scene_ids = [str(r.get("scene_id", r.get("group_id"))) for r in rows]

        q_base = handle.encode_queries(rpaths, txts, mode="multimodal", bs=min(bs, 32), num_workers=4)
        q_variants: Dict[str, Any] = {"baseline": q_base}
        score_variants: Dict[str, np.ndarray] = {}
        unsupported: Dict[str, Dict[str, Any]] = {}
        hook_diags: Dict[str, Any] = {}
        roi_stats: Dict[str, Any] = {}

        if handle.is_blip2:
            m = handle.model
            k = handle.model_key
            has_qformer = hasattr(m, "Qformer") and hasattr(m.Qformer, "bert") and hasattr(m.Qformer.bert, "encoder") and hasattr(m.Qformer.bert.encoder, "layer")
            if has_qformer and len(m.Qformer.bert.encoder.layer) > TARGET_QFORMER_LAYER_IDX:
                # 1. Native internal Q-Former hooks (`noop`, `top4_norm_mask`, `sham_rand4_mask`)
                for h_name, h_mode in (
                    ("internal_qformer_hook_noop", "noop"),
                    ("internal_qformer_top4_norm_mask", "top4_norm_mask"),
                    ("internal_qformer_sham_rand4_mask", "sham_rand4_mask"),
                ):
                    with _blip2_qformer_query_hook(handle, mode=h_mode, seed=seed) as diag:
                        q_h = handle.encode_queries(rpaths, txts, mode="multimodal", bs=min(bs, 32), num_workers=4)
                    if h_mode == "noop":
                        diff_np = float((q_h.float() - q_base.float()).abs().max().item())
                        diag["max_abs_diff_vs_baseline"] = diff_np
                        assert diag["hook_calls"] > 0, f"Q-Former noop hook was never triggered for {model_key}!"
                        assert diff_np < 1e-5, f"Q-Former hook_noop parity failed for {model_key}: diff={diff_np}"
                    else:
                        diag["max_abs_diff_vs_baseline"] = float((q_h.float() - q_base.float()).abs().max().item())
                    hook_diags[h_name] = diag
                    q_variants[h_name] = q_h
            else:
                for h_name in ("internal_qformer_hook_noop", "internal_qformer_top4_norm_mask", "internal_qformer_sham_rand4_mask"):
                    unsupported[h_name] = {"status": "unsupported", "reason": "no_hookable_qformer_bert_encoder"}

            # 2. Spatial ViT ROI patch masking (`roi_oracle`, `roi_oracle_sham`, `roi_clip`, `roi_clip_sham`) + `vis_zero`
            buckets: Dict[str, List[Any]] = defaultdict(list)
            k_sym_all: List[int] = []
            with torch.no_grad():
                for s in range(0, n, 16):
                    e = min(s + 16, n)
                    pil_batch = [_open_pil(p) for p in rpaths[s:e]]
                    orig_sizes = [im.size for im in pil_batch]
                    imgs = torch.stack([handle.preprocess(im) for im in pil_batch]).to(device)
                    caps = [handle.txt_proc(c) for c in txts[s:e]]
                    with (torch.cuda.amp.autocast(enabled=device.type == "cuda") if k == "tme" else m.maybe_autocast()):
                        ve = m.ln_vision(m.vit_encode(imgs) if k == "tme" else m.visual_encoder(imgs)).float()
                    tt = m.tokenizer(caps, padding="max_length", truncation=True, max_length=m.max_txt_len, return_tensors="pt").to(device)
                    ia = torch.ones(ve.size()[:-1], dtype=torch.long, device=device)
                    qt = m.query_tokens.expand(ve.shape[0], -1, -1)
                    qa = torch.ones(qt.size()[:-1], dtype=torch.long, device=device)
                    am = torch.cat([qa, tt.attention_mask], dim=1)

                    def _qf(ve_in: Optional[Any], ia_in: Optional[Any]) -> Any:
                        has_vis = (ve_in is not None) and (ia_in is not None) and bool(ia_in.any().item())
                        enc_h = ve_in if has_vis else None
                        enc_m = ia_in if has_vis else None
                        if k == "tme":
                            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                                qo = m.Qformer.bert(query_embeds=qt, encoder_hidden_states=enc_h, encoder_attention_mask=enc_m, return_dict=True).last_hidden_state
                                return m.encode_fusion(qo, tt).float()
                        saved_xattn: Optional[List[bool]] = None
                        if k == "qure" and enc_h is None:
                            saved_xattn = [bool(getattr(ly, "has_cross_attention", False)) for ly in m.Qformer.bert.encoder.layer]
                            for ly in m.Qformer.bert.encoder.layer:
                                ly.has_cross_attention = False
                        try:
                            fo = m.Qformer.bert(tt.input_ids, query_embeds=qt, attention_mask=am, encoder_hidden_states=enc_h, encoder_attention_mask=enc_m, return_dict=True)
                        finally:
                            if saved_xattn is not None:
                                for ly, flag in zip(m.Qformer.bert.encoder.layer, saved_xattn):
                                    ly.has_cross_attention = flag
                        if k == "qure":
                            return torch.nn.functional.normalize(m.text_proj(fo.last_hidden_state[:, :32, :]).mean(dim=1), dim=-1).float()
                        if k in ("sprc", "mtst_ptha"):
                            to = m.Qformer.bert(tt.input_ids, query_embeds=fo.last_hidden_state[:, :32, :], attention_mask=am, return_dict=True)
                            if k == "sprc":
                                return torch.nn.functional.normalize(m.text_proj(to.last_hidden_state[:, 32, :]), dim=-1).float()
                            return torch.nn.functional.normalize(m.text_proj(to.last_hidden_state[:, :33, :].mean(dim=1)), dim=-1).float()
                        return torch.nn.functional.normalize(m.text_proj(fo.last_hidden_state[:, 32, :]), dim=-1).float()

                    buckets["vis_zero"].append(_qf(None, None).cpu())

                    n_patches = ve.shape[1] - 1
                    grid = int(round(math.sqrt(n_patches)))
                    if grid * grid == n_patches:
                        ia_or, ia_orsh, ia_cl, ia_clsh = ia.clone(), ia.clone(), ia.clone(), ia.clone()
                        for bi in range(e - s):
                            w_o, h_o = orig_sizes[bi]
                            rm = rows[s + bi]
                            or_in, or_all = _rank_patches_for_box(rm["oracle_roi_box"], w_o, h_o, grid)
                            orsh_in, orsh_all = _rank_patches_for_box(rm["oracle_sham_box"], w_o, h_o, grid)
                            cl_in, cl_all = _rank_patches_for_box(rm["non_oracle_roi_box"], w_o, h_o, grid)
                            clsh_in, clsh_all = _rank_patches_for_box(rm["saliency_sham_box"], w_o, h_o, grid)
                            k_sym = min(len(or_in), len(orsh_in), len(cl_in), len(clsh_in))
                            if k_sym > 0:
                                p_or, p_orsh, p_cl, p_clsh = or_in[:k_sym], orsh_in[:k_sym], cl_in[:k_sym], clsh_in[:k_sym]
                            else:
                                k_sym = max(1, min(max(len(or_in), len(orsh_in), len(cl_in), len(clsh_in)), n_patches))
                                p_or, p_orsh, p_cl, p_clsh = or_all[:k_sym], orsh_all[:k_sym], cl_all[:k_sym], clsh_all[:k_sym]
                            k_sym_all.append(k_sym)
                            ia_or[bi, p_or] = 0
                            ia_orsh[bi, p_orsh] = 0
                            ia_cl[bi, p_cl] = 0
                            ia_clsh[bi, p_clsh] = 0
                        assert (ia_or.sum(dim=1) == ia_orsh.sum(dim=1)).all()
                        assert (ia_or.sum(dim=1) == ia_cl.sum(dim=1)).all()
                        assert (ia_or.sum(dim=1) == ia_clsh.sum(dim=1)).all()
                        buckets["roi_oracle"].append(_qf(ve, ia_or).cpu())
                        buckets["roi_oracle_sham"].append(_qf(ve, ia_orsh).cpu())
                        buckets["roi_clip"].append(_qf(ve, ia_cl).cpu())
                        buckets["roi_clip_sham"].append(_qf(ve, ia_clsh).cpu())
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for bname, blist in buckets.items():
                q_variants[bname] = torch.cat(blist, dim=0)
            if k_sym_all:
                roi_stats = {
                    "mechanism": "vit_targetpad_patch_masking",
                    "symmetric_patch_count_verified": True,
                    "mean_tokens_dropped": float(np.mean(k_sym_all)),
                    "min_tokens_dropped": int(min(k_sym_all)),
                    "max_tokens_dropped": int(max(k_sym_all)),
                }

            # 3. Renamed gallery token score-order ablation vs sham (explicitly NOT internal Q-Former!)
            n_c, n_tok = int(g_feats.shape[0]), int(g_feats.shape[1])
            k_drop = min(GALLERY_SCORE_ORDER_K_DROP, max(1, n_tok - 1))
            rng_tok = np.random.default_rng(seed)
            rand4_np = np.array([rng_tok.choice(n_tok, size=k_drop, replace=False) for _ in range(n)], dtype=np.int64)
            rand4_t = torch.from_numpy(rand4_np).to(device)
            sc_top5th = np.empty((n, n_c), dtype=np.float32)
            sc_gsham4 = np.empty((n, n_c), dtype=np.float32)
            q_chk, c_chk = 64, 4096
            with torch.no_grad():
                for qs in range(0, n, q_chk):
                    qe = min(qs + q_chk, n)
                    qf_b = q_base[qs:qe].to(device, non_blocking=True)
                    r4 = rand4_t[qs:qe]
                    for cs in range(0, n_c, c_chk):
                        ce = min(cs + c_chk, n_c)
                        tf = g_feats[cs:ce].to(device, non_blocking=True)
                        all_tok = torch.einsum("bd,nkd->bnk", qf_b, tf)
                        # Exact k-th+1 order statistic (5th largest gallery token cosine per pair)
                        sc_top5th[qs:qe, cs:ce] = all_tok.topk(k_drop + 1, dim=-1).values[..., -1].cpu().numpy()
                        idx_exp = r4.unsqueeze(1).expand(-1, ce - cs, -1)
                        sc_gsham4[qs:qe, cs:ce] = all_tok.scatter(-1, idx_exp, -1e9).max(dim=-1).values.cpu().numpy()
            score_variants["gallery_token_score_order_ablation"] = sc_top5th
            score_variants["gallery_token_score_order_sham"] = sc_gsham4

        else:
            # Non-BLIP2 reference model (e.g., clip4cir): explicit `status = "unsupported"` for Q-Former & gallery-tok
            for uname, reason in (
                ("internal_qformer_hook_noop", "clip4cir_has_no_qformer"),
                ("internal_qformer_top4_norm_mask", "clip4cir_has_no_qformer"),
                ("internal_qformer_sham_rand4_mask", "clip4cir_has_no_qformer"),
                ("gallery_token_score_order_ablation", "clip4cir_is_single_vector_not_32token_maxsim"),
                ("gallery_token_score_order_sham", "clip4cir_is_single_vector_not_32token_maxsim"),
            ):
                unsupported[uname] = {"status": "unsupported", "reason": reason}

            # Spatial RGB box masking for ROI interventions on CLIP4Cir (matched area!)
            r_or = [_mask_pil_boxes(_open_pil(p), [r["oracle_roi_box"]]) for p, r in zip(rpaths, rows)]
            r_orsh = [_mask_pil_boxes(_open_pil(p), [r["oracle_sham_box"]]) for p, r in zip(rpaths, rows)]
            r_cl = [_mask_pil_boxes(_open_pil(p), [r["non_oracle_roi_box"]]) for p, r in zip(rpaths, rows)]
            r_clsh = [_mask_pil_boxes(_open_pil(p), [r["saliency_sham_box"]]) for p, r in zip(rpaths, rows)]
            q_variants["roi_oracle"] = handle.encode_queries(r_or, txts, mode="multimodal", bs=bs, num_workers=0)
            q_variants["roi_oracle_sham"] = handle.encode_queries(r_orsh, txts, mode="multimodal", bs=bs, num_workers=0)
            q_variants["roi_clip"] = handle.encode_queries(r_cl, txts, mode="multimodal", bs=bs, num_workers=0)
            q_variants["roi_clip_sham"] = handle.encode_queries(r_clsh, txts, mode="multimodal", bs=bs, num_workers=0)
            q_variants["vis_zero"] = handle.encode_queries(rpaths, txts, mode="native_txt_tower", bs=bs, num_workers=4)
            roi_stats = {"mechanism": "rgb_box_gray_fill_masking", "symmetric_patch_count_verified": False}

            if model_key == "clip4cir":
                comb = handle.extra["combiner"]
                clip_mod = handle.extra["clip_mod"]
                q_nmlp, q_ncvx = [], []
                with torch.no_grad():
                    for s in range(0, n, 32):
                        e = min(s + 32, n)
                        imgs = torch.stack([handle.preprocess(_open_pil(p)) for p in rpaths[s:e]]).to(device)
                        toks = clip_mod.tokenize(txts[s:e], context_length=77, truncate=True).to(device)
                        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                            iv = handle.model.encode_image(imgs).float()
                            tv = handle.model.encode_text(toks).float()
                        tp = comb.dropout1(torch.nn.functional.relu(comb.text_projection_layer(tv)))
                        ip = comb.dropout2(torch.nn.functional.relu(comb.image_projection_layer(iv)))
                        raw_c = torch.cat((tp, ip), dim=-1)
                        hid = comb.dropout3(torch.nn.functional.relu(comb.combiner_layer(raw_c)))
                        mlp_res = comb.output_layer(hid)
                        dyn = comb.dynamic_scalar(raw_c)
                        conv_part = dyn * tv + (1.0 - dyn) * iv
                        q_nmlp.append(torch.nn.functional.normalize(conv_part, dim=-1).cpu())
                        q_ncvx.append(torch.nn.functional.normalize(mlp_res, dim=-1).cpu())
                q_variants["combiner_mlp_zero"] = torch.cat(q_nmlp, dim=0)
                q_variants["combiner_convex_zero"] = torch.cat(q_ncvx, dim=0)

        # Score ALL variants against full 28,645 EDIR gallery and collect exact per-query JSONL rows!
        base_sc = handle.score_matrix(q_variants["baseline"], g_feats)
        all_eval: List[Tuple[str, np.ndarray]] = [
            (vname, base_sc if vname == "baseline" else handle.score_matrix(qv, g_feats))
            for vname, qv in q_variants.items()
        ]
        for vname, smat in score_variants.items():
            all_eval.append((vname, smat))

        per_q_records: List[Dict[str, Any]] = []
        by_interv: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for vname, sc_mat in all_eval:
            is_qformer_ab = vname.startswith("internal_qformer_")
            mech_lbl = (
                "gallery_maxsim_5th_order_score"
                if vname == "gallery_token_score_order_ablation"
                else ("gallery_maxsim_4rand_drop" if vname == "gallery_token_score_order_sham" else vname)
            )
            validate_v03_intervention_metadata(vname, mech_lbl, is_qformer_ab)
            for qi, r in enumerate(rows):
                sc_row = sc_mat[qi]
                m = compute_query_retrieval_metrics(
                    scores=sc_row,
                    candidate_ids=c_ids,
                    pos_ids=[pos_ids[qi]],
                    ref_id=None,
                    exclude_ref=False,
                    k_list=(1, 5, 10),
                    map_k=10,
                )
                # ForcedWithinScene R@1 and margin vs best competing same-scene sibling
                sc_idxs = stem2idxs[scene_ids[qi]]
                sc_ids = [c_ids[ci] for ci in sc_idxs]
                sc_scores = [float(sc_row[ci]) for ci in sc_idxs]
                sc_ranked = rank_candidates_deterministic(sc_scores, sc_ids)
                fws_r1 = 1.0 if sc_ranked["top1_id"] == pos_ids[qi] else 0.0

                pos_sc = float(sc_row[cid2i[pos_ids[qi]]])
                neg0_sc = float(sc_row[cid2i[neg_ids[qi]]])
                sib_scores = [float(sc_row[ci]) for ci in sc_idxs if c_ids[ci] != pos_ids[qi]]
                best_sib_sc = max(sib_scores) if sib_scores else neg0_sc
                margin_best_sib = pos_sc - best_sib_sc
                margin_neg0 = pos_sc - neg0_sc

                rec = {
                    "query_id": str(r["query_id"]),
                    "ref_id": str(r["ref_id"]),
                    "scene_id": scene_ids[qi],
                    "source_group_id": scene_ids[qi],
                    "stratum": str(r.get("stratum", "unknown")),
                    "category": str(r.get("category", "unknown")),
                    "cohort": cohort_name,
                    "scope": scope_lbl,
                    "model": model_key,
                    "intervention_id": vname,
                    "is_internal_qformer_ablation": is_qformer_ab,
                    "mechanism_label": mech_lbl,
                    "rank": int(m["best_pos_rank"]),
                    "r1": float(m["r_at_k"][1]),
                    "r5": float(m["r_at_k"][5]),
                    "r10": float(m["r_at_k"][10]),
                    "fws_r1": float(fws_r1),
                    "margin_pos_vs_best_sib": float(margin_best_sib),
                    "margin_pos_vs_neg0": float(margin_neg0),
                    "top1_id": str(m["top1_id"]),
                    "n_ties_at_top1": int(m["n_ties_at_top1"]),
                }
                per_q_records.append(rec)
                by_interv[vname].append(rec)

        pq_path = v03_dir / f"v03_{model_key}_{cohort_name}_per_query.jsonl"
        write_jsonl_atomic(pq_path, per_q_records)

        sham_pairs = {
            "internal_qformer_top4_norm_mask": "internal_qformer_sham_rand4_mask",
            "gallery_token_score_order_ablation": "gallery_token_score_order_sham",
            "roi_oracle": "roi_oracle_sham",
            "roi_clip": "roi_clip_sham",
        }
        base_recs = by_interv["baseline"]

        def _contrast_block(recs_a: Sequence[Dict[str, Any]], recs_b: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            gids = [x["source_group_id"] for x in recs_a]
            r1_a = [x["r1"] for x in recs_a]
            r1_b = [x["r1"] for x in recs_b]
            r10_a = [x["r10"] for x in recs_a]
            r10_b = [x["r10"] for x in recs_b]
            fw_a = [x["fws_r1"] for x in recs_a]
            fw_b = [x["fws_r1"] for x in recs_b]
            mg_a = [x["margin_pos_vs_best_sib"] for x in recs_a]
            mg_b = [x["margin_pos_vs_best_sib"] for x in recs_b]
            rescue_r1 = sum(1 for a, b in zip(r1_a, r1_b) if a > 0.5 and b < 0.5)
            harm_r1 = sum(1 for a, b in zip(r1_a, r1_b) if a < 0.5 and b > 0.5)
            return {
                "delta_R@1": paired_cluster_bootstrap_ci(r1_a, r1_b, gids),
                "delta_R@10": paired_cluster_bootstrap_ci(r10_a, r10_b, gids),
                "delta_FWS_R@1": paired_cluster_bootstrap_ci(fw_a, fw_b, gids),
                "delta_margin_pos_vs_best_sib": paired_cluster_bootstrap_ci(mg_a, mg_b, gids),
                "rescue_r1": rescue_r1,
                "harm_r1": harm_r1,
                "net_r1": rescue_r1 - harm_r1,
            }

        interv_summary: Dict[str, Any] = {}
        strata_names = sorted({r["stratum"] for r in base_recs})
        for vname, recs in by_interv.items():
            gids = [x["source_group_id"] for x in recs]
            entry: Dict[str, Any] = {
                "status": "ok",
                "n": len(recs),
                "R@1": cluster_bootstrap_ci([x["r1"] for x in recs], gids),
                "R@10": cluster_bootstrap_ci([x["r10"] for x in recs], gids),
                "FWS_R@1": cluster_bootstrap_ci([x["fws_r1"] for x in recs], gids),
                "margin_pos_vs_best_sib": cluster_bootstrap_ci([x["margin_pos_vs_best_sib"] for x in recs], gids),
                "vs_baseline": _contrast_block(recs, base_recs),
            }
            sham_key = sham_pairs.get(vname)
            if sham_key and sham_key in by_interv:
                entry["paired_sham_id"] = sham_key
                entry["vs_paired_sham"] = _contrast_block(recs, by_interv[sham_key])
            by_st: Dict[str, Any] = {}
            for st_name in strata_names:
                sub_a = [x for x in recs if x["stratum"] == st_name]
                sub_b = [x for x in base_recs if x["stratum"] == st_name]
                sub_g = [x["source_group_id"] for x in sub_a]
                st_obj: Dict[str, Any] = {
                    "n": len(sub_a),
                    "R@1": float(np.mean([x["r1"] for x in sub_a])),
                    "FWS_R@1": float(np.mean([x["fws_r1"] for x in sub_a])),
                    "vs_baseline": _contrast_block(sub_a, sub_b),
                }
                if sham_key and sham_key in by_interv:
                    sub_s = [x for x in by_interv[sham_key] if x["stratum"] == st_name]
                    st_obj["vs_paired_sham"] = _contrast_block(sub_a, sub_s)
                by_st[st_name] = st_obj
            entry["by_stratum"] = by_st
            interv_summary[vname] = entry

        for uname, umeta in unsupported.items():
            interv_summary[uname] = dict(umeta)

        cohort_summaries[cohort_name] = {
            "scope": scope_lbl,
            "n_queries": n,
            "n_gallery_images": len(c_ids),
            "per_query_jsonl": str(pq_path),
            "per_query_digest": record_file_digest(pq_path),
            "internal_qformer_hook_diagnostics": hook_diags,
            "roi_masking_diagnostics": roi_stats,
            "unsupported_interventions": unsupported,
            "interventions": interv_summary,
        }

    del handle, g_feats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "suite": "V03_mechanism_and_holdout_v3",
        "status": "ok",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "code_version": V3_CODE_VERSION,
        "model": model_key,
        "dataset": "edir",
        "cohorts": cohort_summaries,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json_atomic(sum_p, payload)
    print(f"[V03-V3 DONE] {model_key} in {payload['elapsed_sec']}s -> {sum_p}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 2 Worker: E05 Minimal Shortlist K=50 (in isolated model env)
# ---------------------------------------------------------------------------

def _eval_e05_shortlist_worker(
    model_key: str,
    dataset: str,
    output_dir: Path,
    k: int = 50,
    resume: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from workbench.probes.model_adapter import ModelHandle
    from workbench.probes.worker_eval import _load_dataset_spec

    if dataset != "edir":
        raise ValueError(f"e05_minimal_shortlist supports EDIR (got {dataset})")

    sh_dir = output_dir / "e05_shortlist_k50"
    sh_dir.mkdir(parents=True, exist_ok=True)
    sum_p = sh_dir / f"e05_shortlist_k50_{model_key}_{dataset}_summary.json"
    if resume and sum_p.is_file():
        prev = read_json(sum_p)
        if prev.get("status") == "ok" and prev.get("code_version") == V3_CODE_VERSION:
            print(f"[E05-SHORT-V3 SKIP] {model_key}/{dataset} already complete at {sum_p}", flush=True)
            return prev

    t0 = time.time()
    coh = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    dev_rows = coh["e05_edir_dev"]
    te_rows = coh["e05_edir_test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_spec = _load_dataset_spec("edir")
    handle = ModelHandle(model_key, "edir", device)
    bs = 32 if handle.is_blip2 else 64

    c_ids = [str(c) for c in ds_spec["corpus_ids"]]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=6)

    def _rpath_edir(ref_id: str) -> str:
        return str(EDIR_DIR / "imgs_mc" / ref_id)

    dev_rp = [_rpath_edir(r["ref_id"]) for r in dev_rows]
    dev_tx = [str(r["text"]) for r in dev_rows]
    te_rp = [_rpath_edir(r["ref_id"]) for r in te_rows]
    te_tx = [str(r["text"]) for r in te_rows]

    q_dv_i = handle.encode_queries(dev_rp, dev_tx, mode="native_img_tower", bs=bs, num_workers=4)
    q_dv_t = handle.encode_queries(dev_rp, dev_tx, mode="native_txt_tower", bs=bs, num_workers=4)
    s_dv_i = handle.score_matrix(q_dv_i, g_feats)
    s_dv_t = handle.score_matrix(q_dv_t, g_feats)

    has_compat = bool(handle.is_blip2 and isinstance(q_dv_i, torch.Tensor) and q_dv_i.dim() == 3)
    s_dv_ic = None
    if has_compat:
        q_dv_ic = F.normalize(q_dv_i.float().mean(dim=1), dim=-1)
        s_dv_ic = handle.score_matrix(q_dv_ic, g_feats)

    def _tune_r1_alpha(sa: np.ndarray, sb: np.ndarray) -> Tuple[float, float]:
        best_a, best_r1 = 0.5, -1.0
        dev_pos_ids = [cid2i[str(r["pos_id"])] for r in dev_rows]
        for a in np.linspace(0.0, 1.0, 21):
            af = float(a)
            comb = af * sa + (1.0 - af) * sb
            hits = 0
            for qi, pi in enumerate(dev_pos_ids):
                m = compute_query_retrieval_metrics(comb[qi], c_ids, [c_ids[pi]], k_list=(1,), map_k=10)
                if m["r_at_k"][1] > 0.5:
                    hits += 1
            r1_v = hits / max(len(dev_rows), 1)
            if r1_v > best_r1 + 1e-12:
                best_r1 = r1_v
                best_a = af
        return best_a, best_r1

    alpha_dev, dev_r1 = _tune_r1_alpha(s_dv_i, s_dv_t)
    alpha_compat_dev = None
    dev_compat_r1 = None
    if has_compat and s_dv_ic is not None:
        alpha_compat_dev, dev_compat_r1 = _tune_r1_alpha(s_dv_ic, s_dv_t)

    # Encode test queries cleanly
    q_te_f = handle.encode_queries(te_rp, te_tx, mode="multimodal", bs=bs, num_workers=4)
    q_te_i = handle.encode_queries(te_rp, te_tx, mode="native_img_tower", bs=bs, num_workers=4)
    q_te_t = handle.encode_queries(te_rp, te_tx, mode="native_txt_tower", bs=bs, num_workers=4)

    s_fus = handle.score_matrix(q_te_f, g_feats)
    s_img = handle.score_matrix(q_te_i, g_feats)
    s_txt = handle.score_matrix(q_te_t, g_feats)
    s_add50 = 0.5 * s_img + 0.5 * s_txt
    s_adddev = alpha_dev * s_img + (1.0 - alpha_dev) * s_txt

    scorers: Dict[str, np.ndarray] = {
        "fusion_native": s_fus,
        "score_add_50": s_add50,
        "score_add_dev": s_adddev,
        "same_score_control": s_fus,
    }
    if has_compat and alpha_compat_dev is not None:
        q_te_ic = F.normalize(q_te_i.float().mean(dim=1), dim=-1)
        s_ic = handle.score_matrix(q_te_ic, g_feats)
        s_compat_dev = float(alpha_compat_dev) * s_ic + (1.0 - float(alpha_compat_dev)) * s_txt
        scorers["score_add_compat_dev"] = s_compat_dev

    retrievers = {
        "fusion_top50": s_fus,
        "score_add_dev_top50": s_adddev,
        "image_only_top50": s_img,
    }

    te_q_orig = ds_spec["test_queries"]
    all_pos_by_qid = {str(r["query_id"]): [str(p) for p in r["positive_ids"]] for r in te_q_orig}

    pq_rows: List[Dict[str, Any]] = []
    pair_acc_add50_hits = 0
    pair_acc_add50_nt = 0
    pair_acc_adddev_hits = 0
    pair_acc_adddev_nt = 0

    for qi, r in enumerate(te_rows):
        qid = str(r["query_id"])
        grp = str(r["group_id"])
        pos_ids = all_pos_by_qid.get(qid, [str(r["pos_id"])])
        pos_set = set(pos_ids)

        # Track E05 same-scene pairwise non-tie accuracy strictly for invalid-product contrast reporting
        pi0 = cid2i[str(r["pos_id"])]
        ni0 = cid2i[str(r["neg_same_scene"])]
        m50_pair = float(s_add50[qi, pi0] - s_add50[qi, ni0])
        mdev_pair = float(s_adddev[qi, pi0] - s_adddev[qi, ni0])
        if abs(m50_pair) > TIE_TOLERANCE_PRIMARY:
            pair_acc_add50_nt += 1
            if m50_pair > 0:
                pair_acc_add50_hits += 1
        if abs(mdev_pair) > TIE_TOLERANCE_PRIMARY:
            pair_acc_adddev_nt += 1
            if mdev_pair > 0:
                pair_acc_adddev_hits += 1

        full_fus = compute_query_retrieval_metrics(s_fus[qi], c_ids, pos_ids, k_list=(1, 10, 50), map_k=10)
        full_adddev = compute_query_retrieval_metrics(s_adddev[qi], c_ids, pos_ids, k_list=(1, 10, 50), map_k=10)

        ret_block: Dict[str, Any] = {}
        for ret_name, ret_mat in retrievers.items():
            ranked_ret = rank_candidates_deterministic(ret_mat[qi], c_ids)
            short_idx = ranked_ret["ranked_indices"][: min(int(k), len(c_ids))]
            short_ids = [c_ids[int(ci)] for ci in short_idx]
            has_pos = any(cid in pos_set for cid in short_ids)

            rerank_out: Dict[str, Any] = {}
            for sc_name, sc_mat in scorers.items():
                if sc_name == "same_score_control" and ret_name != "fusion_top50":
                    continue
                sub_scores = sc_mat[qi, short_idx].astype(np.float64)
                sub_ranked = rank_candidates_deterministic(sub_scores, short_ids)
                sub_ids_ord = sub_ranked["ranked_ids"]
                r1 = 1.0 if (sub_ids_ord and sub_ids_ord[0] in pos_set) else 0.0
                r10 = 1.0 if any(cid in pos_set for cid in sub_ids_ord[:10]) else 0.0
                ap_den = float(min(len(pos_set), 10))
                hits = 0
                s_ap = 0.0
                for rk1, cid in enumerate(sub_ids_ord[:10], start=1):
                    if cid in pos_set:
                        hits += 1
                        s_ap += hits / rk1
                rerank_out[sc_name] = {
                    "r1": r1,
                    "r10": r10,
                    "ap10": (s_ap / ap_den) if ap_den > 0 else 0.0,
                    "top1_id": sub_ids_ord[0],
                }
            if ret_name == "fusion_top50":
                assert abs(rerank_out["same_score_control"]["r1"] - rerank_out["fusion_native"]["r1"]) < 1e-12
                assert abs(rerank_out["same_score_control"]["r10"] - rerank_out["fusion_native"]["r10"]) < 1e-12
                assert abs(rerank_out["fusion_native"]["r1"] - full_fus["r_at_k"][1]) < 1e-12
                assert abs(rerank_out["fusion_native"]["r10"] - full_fus["r_at_k"][10]) < 1e-12

            ret_block[ret_name] = {
                "k": int(k),
                "shortlist_hit": bool(has_pos),
                "shortlist_ids_top10": short_ids[:10],
                "rerank": rerank_out,
            }

        pq_rows.append({
            "query_id": qid,
            "ref_id": str(r["ref_id"]),
            "source_group_id": grp,
            "category": str(r.get("category", "unknown")),
            "pos_ids": pos_ids,
            "full_gallery_fusion_r1": full_fus["r_at_k"][1],
            "full_gallery_fusion_r10": full_fus["r_at_k"][10],
            "full_gallery_adddev_r1": full_adddev["r_at_k"][1],
            "full_gallery_adddev_r10": full_adddev["r_at_k"][10],
            "retrievers": ret_block,
        })

    pq_path = sh_dir / f"e05_shortlist_k50_{model_key}_{dataset}_per_query.jsonl"
    write_jsonl_atomic(pq_path, pq_rows)

    gids = [r["source_group_id"] for r in pq_rows]
    pair_acc_add50 = pair_acc_add50_hits / max(pair_acc_add50_nt, 1)
    pair_acc_adddev = pair_acc_adddev_hits / max(pair_acc_adddev_nt, 1)

    ret_summaries: Dict[str, Any] = {}
    for ret_name in retrievers:
        hits_f = [1.0 if r["retrievers"][ret_name]["shortlist_hit"] else 0.0 for r in pq_rows]
        r50_ci = cluster_bootstrap_ci(hits_f, gids)
        n_miss = int(sum(1 for h in hits_f if h == 0.0))
        rerank_sum: Dict[str, Any] = {}
        for sc_name in scorers:
            if sc_name == "same_score_control" and ret_name != "fusion_top50":
                continue
            r1s = [r["retrievers"][ret_name]["rerank"][sc_name]["r1"] for r in pq_rows]
            r10s = [r["retrievers"][ret_name]["rerank"][sc_name]["r10"] for r in pq_rows]
            aps = [r["retrievers"][ret_name]["rerank"][sc_name]["ap10"] for r in pq_rows]
            rerank_sum[sc_name] = {
                "R@1": cluster_bootstrap_ci(r1s, gids),
                "R@10": cluster_bootstrap_ci(r10s, gids),
                "mAP@10": cluster_bootstrap_ci(aps, gids),
                "paired_delta_R@1_vs_full_gallery_fusion": paired_cluster_bootstrap_ci(
                    r1s, [r["full_gallery_fusion_r1"] for r in pq_rows], gids
                ),
                "paired_delta_R@10_vs_full_gallery_fusion": paired_cluster_bootstrap_ci(
                    r10s, [r["full_gallery_fusion_r10"] for r in pq_rows], gids
                ),
            }
        ctrl_diff = (
            abs(rerank_sum["same_score_control"]["R@1"]["mean"] - rerank_sum["fusion_native"]["R@1"]["mean"])
            if ret_name == "fusion_top50"
            else None
        )
        if ctrl_diff is not None:
            assert ctrl_diff == 0.0, f"same_score_control R@1 mismatch: {ctrl_diff}"

        direct_adddev_r1 = rerank_sum["score_add_dev"]["R@1"]["mean"]
        invalid_prod_adddev = r50_ci["mean"] * pair_acc_adddev
        ret_summaries[ret_name] = {
            "shortlist_recall_at50": r50_ci,
            "n_shortlist_miss_queries": n_miss,
            "rerank": rerank_sum,
            "same_score_control_r1_diff": ctrl_diff,
            "invalid_marginal_product_contrast": {
                "shortlist_R50": r50_ci["mean"],
                "e05_pairwise_adddev_acc": pair_acc_adddev,
                "invalid_marginal_product": invalid_prod_adddev,
                "direct_shortlist_adddev_R1": direct_adddev_r1,
                "gap_direct_minus_invalid_product": direct_adddev_r1 - invalid_prod_adddev,
            },
        }

    del handle, g_feats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "suite": "E05_minimal_shortlist_k50_v3",
        "status": "ok",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "code_version": V3_CODE_VERSION,
        "model": model_key,
        "dataset": dataset,
        "k": int(k),
        "positive_injection": False,
        "drop_shortlist_misses": False,
        "n_queries": len(pq_rows),
        "alpha_dev": float(alpha_dev),
        "dev_r1_score_add_dev": float(dev_r1),
        "alpha_compat_dev": alpha_compat_dev,
        "dev_r1_score_add_compat_dev": dev_compat_r1,
        "full_gallery": {
            "fusion_native_R@1": cluster_bootstrap_ci([r["full_gallery_fusion_r1"] for r in pq_rows], gids),
            "fusion_native_R@10": cluster_bootstrap_ci([r["full_gallery_fusion_r10"] for r in pq_rows], gids),
            "score_add_dev_R@1": cluster_bootstrap_ci([r["full_gallery_adddev_r1"] for r in pq_rows], gids),
            "score_add_dev_R@10": cluster_bootstrap_ci([r["full_gallery_adddev_r10"] for r in pq_rows], gids),
        },
        "retrievers": ret_summaries,
        "per_query_jsonl": str(pq_path),
        "per_query_digest": record_file_digest(pq_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json_atomic(sum_p, payload)
    print(f"[E05-SHORT-V3 DONE] {model_key}/{dataset} K={k} in {payload['elapsed_sec']}s", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 3 Worker: Locked Candidate Banks (E08 EDIR, E08 FIQ 4-state, E09 F26)
# ---------------------------------------------------------------------------

def _assert_all_finite(name: str, vals: Any) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {name}")


def _extract_bank_edir_worker(
    model_key: str,
    output_dir: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    import torch
    from workbench.probes.model_adapter import ModelHandle
    from workbench.probes.worker_eval import _load_dataset_spec

    banks_dir = output_dir / "locked_banks/edir"
    banks_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = banks_dir / f"{model_key}_e08_edir_scores.jsonl"
    meta_p = banks_dir / f"{model_key}_e08_edir_meta.json"
    if resume and out_jsonl.is_file() and meta_p.is_file():
        meta = read_json(meta_p)
        if (
            meta.get("status") == "ok"
            and meta.get("code_version") == V3_CODE_VERSION
            and record_file_digest(out_jsonl)["full_sha256"] == meta.get("jsonl_digest", {}).get("full_sha256")
        ):
            print(f"[BANKS-EDIR SKIP] {model_key} already complete & verified", flush=True)
            return meta

    t0 = time.time()
    coh = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    dev_rows = coh["e08_edir_dev"]
    te_rows = coh["e08_edir_test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_spec = _load_dataset_spec("edir")
    handle = ModelHandle(model_key, "edir", device)
    bs = 32 if handle.is_blip2 else 64

    c_ids = [str(c) for c in ds_spec["corpus_ids"]]
    cid2i = {c: i for i, c in enumerate(c_ids)}
    g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=6)

    cal_ids = ds_spec.get("cal_corpus_ids", [])
    cal_idxs = np.array([cid2i[str(c)] for c in cal_ids if str(c) in cid2i], dtype=np.int64)
    if cal_idxs.size == 0:
        cal_idxs = np.arange(len(c_ids), dtype=np.int64)

    def _score_rows(rows: List[Dict[str, Any]], split_lbl: str) -> List[Dict[str, Any]]:
        full_rp = [str(EDIR_DIR / "imgs_mc" / r["ref_id"]) for r in rows]
        full_tx = [str(r["full_text"]) for r in rows]
        q_full = handle.encode_queries(full_rp, full_tx, mode="multimodal", bs=bs, num_workers=4)
        s_full_all = handle.score_matrix(q_full, g_feats)

        cl_rp: List[str] = []
        cl_tx: List[str] = []
        slices: List[Tuple[int, int]] = []
        for r in rows:
            s0 = len(cl_tx)
            rp = str(EDIR_DIR / "imgs_mc" / r["ref_id"])
            for cl in r["clauses"]:
                cl_rp.append(rp)
                cl_tx.append(str(cl))
            slices.append((s0, len(cl_tx)))

        q_cl = handle.encode_queries(cl_rp, cl_tx, mode="multimodal", bs=bs, num_workers=4)
        # Always score full gallery so DCNet log_softmax & per-clause z-cal share exact scale!
        s_cl_all = handle.score_matrix(q_cl, g_feats).astype(np.float64)
        mu_cl = s_cl_all[:, cal_idxs].mean(axis=1, keepdims=True)
        sd_cl = np.maximum(s_cl_all[:, cal_idxs].std(axis=1, keepdims=True), 1e-6)
        s_cl_z = (s_cl_all - mu_cl) / sd_cl

        records: List[Dict[str, Any]] = []
        for i, r in enumerate(rows):
            pool_ids = [str(pid) for pid in r["pool_ids"]]
            p_idxs = [cid2i[pid] for pid in pool_ids]
            s0, s1 = slices[i]
            atomic_raw = s_cl_all[s0:s1, :][:, p_idxs].T.tolist()  # [n_cands, n_clauses]
            atomic_z = s_cl_z[s0:s1, :][:, p_idxs].T.tolist()
            joint = s_full_all[i, p_idxs].astype(np.float64).tolist()
            _assert_all_finite(f"edir/{model_key}/{r['query_id']}/atomic", atomic_raw)
            _assert_all_finite(f"edir/{model_key}/{r['query_id']}/atomic_z", atomic_z)
            _assert_all_finite(f"edir/{model_key}/{r['query_id']}/joint", joint)

            truth = r.get("arbiter_clause_truth_proxy", {})
            n_cl = len(r["clauses"])
            in_1viol_den = any(
                ki > 0 and sum(truth.get(pid, [])) == n_cl - 1
                for ki, pid in enumerate(pool_ids)
            )
            records.append({
                "bank": "e08_edir",
                "dataset": "edir",
                "split": split_lbl,
                "model": model_key,
                "arm": "baseline",
                "episode_id": f"e08_edir_{split_lbl}_{r['query_id']}",
                "query_id": str(r["query_id"]),
                "ref_id": str(r["ref_id"]),
                "pos_id": str(r["pos_id"]),
                "source_group_id": str(r["group_id"]),
                "combination_id": f"n_clauses={n_cl}",
                "in_v2_one_viol_den": bool(in_1viol_den),
                "candidate_ids": pool_ids,
                "clause_texts": [str(c) for c in r["clauses"]],
                "atomic_scores": atomic_raw,
                "atomic_scores_z": atomic_z,
                "joint_scores": joint,
            })
        return records

    all_recs = _score_rows(dev_rows, "dev") + _score_rows(te_rows, "test")
    write_jsonl_atomic(out_jsonl, all_recs)
    mirror_p = output_dir / "locked_candidate_banks" / f"edir__{model_key}__e08_edir_scores.jsonl"
    write_jsonl_atomic(mirror_p, all_recs)

    del handle, g_feats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "status": "ok",
        "code_version": V3_CODE_VERSION,
        "bank": "e08_edir",
        "model": model_key,
        "n_dev": len(dev_rows),
        "n_test": len(te_rows),
        "n_total": len(all_recs),
        "jsonl_path": str(out_jsonl),
        "jsonl_digest": record_file_digest(out_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json_atomic(meta_p, meta)
    print(f"[BANKS-EDIR DONE] {model_key}: {len(all_recs)} rows in {meta['elapsed_sec']}s", flush=True)
    return meta


def _extract_bank_fiq_worker(
    model_key: str,
    output_dir: Path,
    split_path: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    import torch
    from workbench.probes.model_adapter import ModelHandle
    from workbench.probes.worker_eval import _load_dataset_spec

    banks_dir = output_dir / "locked_banks/fashioniq"
    banks_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = banks_dir / f"{model_key}_e08_fiq_scores.jsonl"
    meta_p = banks_dir / f"{model_key}_e08_fiq_meta.json"
    if resume and out_jsonl.is_file() and meta_p.is_file():
        meta = read_json(meta_p)
        if (
            meta.get("status") == "ok"
            and meta.get("code_version") == V3_CODE_VERSION
            and record_file_digest(out_jsonl)["full_sha256"] == meta.get("jsonl_digest", {}).get("full_sha256")
        ):
            print(f"[BANKS-FIQ SKIP] {model_key} already complete & verified", flush=True)
            return meta

    t0 = time.time()
    coh = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    split_man = read_json(split_path)
    split_by_ep = split_man["split_by_episode_id"]
    e4s = list(coh["e08_fiq_4state"])
    e3c = list(coh.get("e08_fiq_3const", []))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st_ord = ("00", "10", "01", "11")
    is_percat = model_key in ("limn", "clvcnet")
    bs = 128 if model_key == "clvcnet" else (32 if MODEL_BY_KEY[model_key].family.startswith("blip2") else 64)

    all_recs: List[Dict[str, Any]] = []
    cats_iter: Sequence[Optional[str]] = ("dress", "shirt", "toptee") if is_percat else (None,)

    for cat_scope in cats_iter:
        ds_spec = _load_dataset_spec("fashioniq", fiq_category=cat_scope)
        handle = ModelHandle(model_key, "fashioniq", device, fiq_category=cat_scope)
        c_ids = [str(c) for c in ds_spec["corpus_ids"]]
        cid2i = {c: i for i, c in enumerate(c_ids)}
        fiq_map = ds_spec["img_path_map"]
        g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=6)

        eps = [e for e in e4s if (cat_scope is None or e["category"] == cat_scope)]
        cal_ids_set = {str(x) for x in ds_spec.get("cal_corpus_ids", [])}
        cal_cat_idx: Dict[str, np.ndarray] = {}
        for cat, glist in ds_spec["cat_galleries"].items():
            ep_pool = {str(x) for e in (e4s + e3c) if e["category"] == cat for x in e["pool_ids"]}
            cal_c = [cid2i[str(x)] for x in glist if str(x) in cid2i and str(x) not in ep_pool and (not cal_ids_set or str(x) in cal_ids_set)]
            if len(cal_c) < 100:
                cal_c = [cid2i[str(x)] for x in glist if str(x) in cid2i and str(x) not in ep_pool]
            cal_cat_idx[cat] = np.asarray(cal_c, dtype=np.int64)

        rp = [fiq_map[e["ref_id"]] for e in eps]
        qA = handle.encode_queries(rp, [e["text_A"] for e in eps], mode="multimodal", bs=bs, num_workers=4)
        qB = handle.encode_queries(rp, [e["text_B"] for e in eps], mode="multimodal", bs=bs, num_workers=4)
        qAB = handle.encode_queries(rp, [e["text_AB"] for e in eps], mode="multimodal", bs=bs, num_workers=4)
        qBA = handle.encode_queries(rp, [e["text_BA"] for e in eps], mode="multimodal", bs=bs, num_workers=4)

        # Full-gallery score_matrix guarantees exact DCNet denominator & z-cal scale!
        sA = handle.score_matrix(qA, g_feats).astype(np.float64)
        sB = handle.score_matrix(qB, g_feats).astype(np.float64)
        sAB = handle.score_matrix(qAB, g_feats).astype(np.float64)
        sBA = handle.score_matrix(qBA, g_feats).astype(np.float64)

        for idx, e in enumerate(eps):
            ep_id = str(e["episode_id"])
            cand_ids = [str(e["states"][st]) for st in st_ord]
            loc = [cid2i[cid] for cid in cand_ids]
            cal_c = cal_cat_idx[str(e["category"])]

            va = sA[idx, loc]
            vb = sB[idx, loc]
            mu_a = float(sA[idx, cal_c].mean())
            sd_a = max(float(sA[idx, cal_c].std()), 1e-6)
            mu_b = float(sB[idx, cal_c].mean())
            sd_b = max(float(sB[idx, cal_c].std()), 1e-6)
            va_z = (va - mu_a) / sd_a
            vb_z = (vb - mu_b) / sd_b

            atomic_raw = np.stack([va, vb], axis=-1).tolist()
            atomic_z = np.stack([va_z, vb_z], axis=-1).tolist()
            joint_ab = sAB[idx, loc].tolist()
            joint_ba = sBA[idx, loc].tolist()
            _assert_all_finite(f"fiq/{model_key}/{ep_id}/atomic", atomic_raw)
            _assert_all_finite(f"fiq/{model_key}/{ep_id}/atomic_z", atomic_z)
            _assert_all_finite(f"fiq/{model_key}/{ep_id}/joint_ab", joint_ab)
            _assert_all_finite(f"fiq/{model_key}/{ep_id}/joint_ba", joint_ba)

            comb_id = f"{e['category']}__{e['attr_A']}__{e['attr_B']}"
            all_recs.append({
                "bank": "e08_fiq_4state",
                "dataset": "fashioniq",
                "model": model_key,
                "arm": "baseline",
                "category": str(e["category"]),
                "episode_id": ep_id,
                "query_id": ep_id,
                "ref_id": str(e["ref_id"]),
                "source_group_id": str(e["group_id"]),
                "combination_id": comb_id,
                "stratified_split": str(split_by_ep[ep_id]),
                "state_keys": list(st_ord),
                "candidate_ids": cand_ids,
                "clause_texts": [str(e["text_A"]), str(e["text_B"])],
                "atomic_scores": atomic_raw,
                "atomic_scores_z": atomic_z,
                "joint_scores": joint_ab,
                "joint_scores_BA": joint_ba,
            })

        del handle, g_feats
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_jsonl_atomic(out_jsonl, all_recs)
    mirror_p = output_dir / "locked_candidate_banks" / f"fashioniq__{model_key}__e08_fiq_scores.jsonl"
    write_jsonl_atomic(mirror_p, all_recs)
    meta = {
        "status": "ok",
        "code_version": V3_CODE_VERSION,
        "bank": "e08_fiq_4state",
        "model": model_key,
        "per_category_3ckpt": is_percat,
        "n_episodes": len(all_recs),
        "jsonl_path": str(out_jsonl),
        "jsonl_digest": record_file_digest(out_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json_atomic(meta_p, meta)
    print(f"[BANKS-FIQ DONE] {model_key}: {len(all_recs)} rows in {meta['elapsed_sec']}s", flush=True)
    return meta


def _extract_bank_pinpoint_worker(
    model_key: str,
    output_dir: Path,
    resume: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from workbench.probes.model_adapter import ModelHandle
    from workbench.probes.worker_eval import _load_dataset_spec

    banks_dir = output_dir / "locked_banks/pinpoint"
    banks_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = banks_dir / f"{model_key}_e09_f26_scores.jsonl"
    meta_p = banks_dir / f"{model_key}_e09_f26_meta.json"
    if resume and out_jsonl.is_file() and meta_p.is_file():
        meta = read_json(meta_p)
        if (
            meta.get("status") == "ok"
            and meta.get("code_version") == V3_CODE_VERSION
            and record_file_digest(out_jsonl)["full_sha256"] == meta.get("jsonl_digest", {}).get("full_sha256")
        ):
            print(f"[BANKS-PP SKIP] {model_key} already complete & verified", flush=True)
            return meta

    t0 = time.time()
    coh = read_json(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json")
    eps = list(coh["e09_f26_v2"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_spec = _load_dataset_spec("pinpoint")
    handle = ModelHandle(model_key, "pinpoint", device)
    bs = 32 if handle.is_blip2 else 64

    c_ids_all = [str(c) for c in ds_spec["corpus_ids"]]
    c_paths_all = [str(p) for p in ds_spec["corpus_paths"]]
    st_keys = ("11_both_ok", "10_edit_only_viol_cat", "01_cat_only_viol_edit", "00_neither")

    if handle.spec.scorer_type == "dcnet_7expert_logsoftmax":
        # DCNet log_softmax denominator depends on full 109,598 gallery!
        c_ids = c_ids_all
        cid2i = {c: i for i, c in enumerate(c_ids)}
        g_feats = handle.encode_gallery(c_paths_all, bs=bs, num_workers=6)
    else:
        # All cosine / MaxSim models score each candidate independently -> encode ONLY unique bank pool IDs (~324 imgs)!
        all_cid2path = dict(zip(c_ids_all, c_paths_all))
        uniq_pool_ids = sorted({str(e["states"][k]) for e in eps for k in st_keys})
        c_ids = uniq_pool_ids
        cid2i = {c: i for i, c in enumerate(c_ids)}
        g_feats = handle.encode_gallery([all_cid2path[c] for c in c_ids], bs=bs, num_workers=6)

    q_by_qid = {str(r["query_id"]): r for r in ds_spec["test_queries"]}
    rpaths = [ds_spec["ref_path_fn"](q_by_qid[str(e["query_id"])]) for e in eps]
    txts = [str(e["text"]) for e in eps]

    q_fus = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=4)
    q_img = handle.encode_queries(rpaths, txts, mode="native_img_tower", bs=bs, num_workers=4)
    q_txt = handle.encode_queries(rpaths, txts, mode="native_txt_tower", bs=bs, num_workers=4)

    s_fus = handle.score_matrix(q_fus, g_feats).astype(np.float64)
    s_img = handle.score_matrix(q_img, g_feats).astype(np.float64)
    s_txt = handle.score_matrix(q_txt, g_feats).astype(np.float64)

    has_compat = bool(handle.is_blip2 and isinstance(q_img, torch.Tensor) and q_img.dim() == 3)
    s_img_c = None
    if has_compat:
        q_img_c = F.normalize(q_img.float().mean(dim=1), dim=-1)
        s_img_c = handle.score_matrix(q_img_c, g_feats).astype(np.float64)

    all_recs: List[Dict[str, Any]] = []
    for idx, e in enumerate(eps):
        ep_id = str(e["episode_id"])
        cand_ids = [str(e["states"][k]) for k in st_keys]
        loc = [cid2i[cid] for cid in cand_ids]
        joint = s_fus[idx, loc].tolist()
        img_v = s_img[idx, loc].tolist()
        txt_v = s_txt[idx, loc].tolist()
        atomic = [[si, st] for si, st in zip(img_v, txt_v)]
        _assert_all_finite(f"pp/{model_key}/{ep_id}/joint", joint)
        _assert_all_finite(f"pp/{model_key}/{ep_id}/atomic", atomic)

        rec: Dict[str, Any] = {
            "bank": "e09_f26_pinpoint",
            "dataset": "pinpoint",
            "model": model_key,
            "arm": "baseline",
            "episode_id": ep_id,
            "query_id": str(e["query_id"]),
            "ref_id": str(e["ref_id"]),
            "source_group_id": str(e["ref_id"]),
            "combination_id": str(e.get("preserve_l1_interest", "unknown")),
            "state_keys": list(st_keys),
            "candidate_ids": cand_ids,
            "clause_texts": ["visual_preservation_img_tower", str(e["text"])],
            "atomic_scores": atomic,
            "joint_scores": joint,
            "preserve_scope": e.get("preserve_scope"),
            "query_requested_preserve_status": e.get("query_requested_preserve_status"),
        }
        if s_img_c is not None:
            ic_v = s_img_c[idx, loc].tolist()
            rec["atomic_scores_compat"] = [[si, st] for si, st in zip(ic_v, txt_v)]
        all_recs.append(rec)

    del handle, g_feats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    write_jsonl_atomic(out_jsonl, all_recs)
    mirror_p = output_dir / "locked_candidate_banks" / f"pinpoint__{model_key}__e09_f26_scores.jsonl"
    write_jsonl_atomic(mirror_p, all_recs)
    meta = {
        "status": "ok",
        "code_version": V3_CODE_VERSION,
        "bank": "e09_f26_pinpoint",
        "model": model_key,
        "n_episodes": len(all_recs),
        "jsonl_path": str(out_jsonl),
        "jsonl_digest": record_file_digest(out_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json_atomic(meta_p, meta)
    print(f"[BANKS-PP DONE] {model_key}: {len(all_recs)} rows in {meta['elapsed_sec']}s", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Orchestrator (Runs sequentially 1 GPU model at a time from `ctl312h`)
# ---------------------------------------------------------------------------

def _parse_csv(raw: Optional[str], default_vals: Sequence[str]) -> List[str]:
    if raw is None or not raw.strip() or raw.strip().lower() == "all":
        return list(default_vals)
    return [x.strip().lower() for x in raw.split(",") if x.strip()]


def _same_python_exe(py_path: str) -> bool:
    try:
        return Path(sys.executable).resolve() == Path(py_path).resolve()
    except OSError:
        return os.path.abspath(sys.executable) == os.path.abspath(py_path)


def _spawn_model_worker(
    stage: str,
    model_key: str,
    dataset: str,
    output_dir: Path,
    holdout_path: Path,
    fiq_split_path: Path,
    resume: bool,
) -> None:
    if _same_python_exe(MODEL_BY_KEY[model_key].python):
        if stage == "v03_mechanism_and_holdout":
            _eval_v03_model_worker(model_key, output_dir, holdout_path, resume=resume)
        elif stage == "e05_minimal_shortlist":
            _eval_e05_shortlist_worker(model_key, dataset, output_dir, k=50, resume=resume)
        elif stage == "locked_candidate_banks":
            if dataset == "edir":
                _extract_bank_edir_worker(model_key, output_dir, resume=resume)
            elif dataset == "fashioniq":
                _extract_bank_fiq_worker(model_key, output_dir, fiq_split_path, resume=resume)
            elif dataset == "pinpoint":
                _extract_bank_pinpoint_worker(model_key, output_dir, resume=resume)
            else:
                raise ValueError(f"Unsupported dataset for locked_candidate_banks: {dataset}")
        return

    spec = MODEL_BY_KEY[model_key]
    env = os.environ.copy()
    env["PYTHONPATH"] = spec.pythonpath
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[_k] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    cmd = [
        spec.python,
        str(Path(__file__).resolve()),
        "--worker",
        "--stage",
        stage,
        "--models",
        model_key,
        "--datasets",
        dataset,
        "--output-dir",
        str(output_dir),
        "--holdout-manifest",
        str(holdout_path),
        "--fiq-split-manifest",
        str(fiq_split_path),
    ]
    if resume:
        cmd.append("--resume")
    print(f"[ORCH-V3] Spawning isolated worker stage={stage} model={model_key} dataset={dataset} env={spec.env_group}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)


def run_v03_and_banks_orchestrator(
    stage: str,
    models_arg: Optional[str] = None,
    datasets_arg: Optional[str] = None,
    output_dir: Path = V3_ARTIFACT_ROOT,
    holdout_manifest: Optional[Path] = None,
    fiq_split_manifest: Optional[Path] = None,
    dry_run: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    stages = (
        ["v03_mechanism_and_holdout", "e05_minimal_shortlist", "locked_candidate_banks"]
        if stage == "all"
        else [stage]
    )
    holdout_p = Path(holdout_manifest) if holdout_manifest is not None else (output_dir / "v03_mechanism/edir_v03_holdout_manifest.json")
    fiq_split_p = Path(fiq_split_manifest) if fiq_split_manifest is not None else (output_dir / "locked_banks/e08_fiq_4state_stratified_split.json")

    plan: Dict[str, Any] = {
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "output_dir": str(output_dir),
        "stages": {},
        "dry_run": bool(dry_run),
    }

    for st in stages:
        if st == "v03_mechanism_and_holdout":
            models = _parse_csv(models_arg, DEFAULT_V03_MODELS)
            raw_ds = _parse_csv(datasets_arg, ("edir",))
            datasets = [d for d in raw_ds if d == "edir"] or ["edir"]
            for mk in models:
                if mk not in MODEL_BY_KEY:
                    raise KeyError(f"Unknown model key: {mk}")
                assert Path(MODEL_BY_KEY[mk].python).is_file(), f"Missing python for {mk}"
                assert resolve_checkpoint_for(mk, "edir")["all_exist"], f"Missing EDIR ckpt for {mk}"
            holdout_man = lock_edir_v03_holdout(holdout_p, dry_run=dry_run)
            if not dry_run and holdout_man.get("non_oracle_roi_box_status") != "clip_vitl14_datacomp_4x4":
                holdout_man = _run_clip_roi_enrichment_for_holdout(holdout_p)
            if not dry_run:
                v03_dir = output_dir / "v03_mechanism"
                for mk in models:
                    _spawn_model_worker(st, mk, "edir", output_dir, holdout_p, fiq_split_p, resume)
                per_model = {
                    p.stem.replace("v03_", "").replace("_summary", ""): read_json(p)
                    for p in sorted(v03_dir.glob("v03_*_summary.json"))
                    if p.name != "v03_mechanism_and_holdout_summary.json"
                }
                agg_p = v03_dir / "v03_mechanism_and_holdout_summary.json"
                write_json_atomic(
                    agg_p,
                    {
                        "suite": "V03_mechanism_and_holdout_v3",
                        "run_id": RUN_ID,
                        "protocol_version": PROTOCOL_VERSION,
                        "holdout_manifest_digest": record_file_digest(holdout_p),
                        "models": sorted(per_model.keys()),
                        "by_model": per_model,
                    },
                )
            plan["stages"][st] = {
                "models": models,
                "datasets": datasets,
                "holdout_manifest": str(holdout_p),
                "holdout_n": holdout_man["n_queries"],
                "holdout_exclusion_check": holdout_man["exclusion_check"],
            }

        elif st == "e05_minimal_shortlist":
            models = _parse_csv(models_arg, DEFAULT_E05_SHORTLIST_MODELS)
            raw_ds = _parse_csv(datasets_arg, ("edir",))
            datasets = [d for d in raw_ds if d == "edir"] or ["edir"]
            for mk in models:
                if mk not in MODEL_BY_KEY:
                    raise KeyError(f"Unknown model key: {mk}")
                assert Path(MODEL_BY_KEY[mk].python).is_file(), f"Missing python for {mk}"
                assert resolve_checkpoint_for(mk, "edir")["all_exist"], f"Missing EDIR ckpt for {mk}"
            if not dry_run:
                sh_dir = output_dir / "e05_shortlist_k50"
                for mk in models:
                    for ds in datasets:
                        _spawn_model_worker(st, mk, ds, output_dir, holdout_p, fiq_split_p, resume)
                per_model = {}
                for p in sorted(sh_dir.glob("e05_shortlist_k50_*_summary.json")):
                    d_p = read_json(p)
                    if "model" in d_p and "dataset" in d_p:
                        per_model[f"{d_p['dataset']}/{d_p['model']}"] = d_p
                agg_p = sh_dir / "e05_minimal_shortlist_k50_summary.json"
                write_json_atomic(
                    agg_p,
                    {
                        "suite": "E05_minimal_shortlist_k50_v3",
                        "run_id": RUN_ID,
                        "protocol_version": PROTOCOL_VERSION,
                        "k": 50,
                        "results": per_model,
                    },
                )
            plan["stages"][st] = {"models": models, "datasets": datasets, "k": 50}

        elif st == "locked_candidate_banks":
            models = _parse_csv(models_arg, DEFAULT_BANK_MODELS)
            datasets = _parse_csv(datasets_arg, ("edir", "fashioniq", "pinpoint"))
            for mk in models:
                if mk not in MODEL_BY_KEY:
                    raise KeyError(f"Unknown model key: {mk}")
                assert Path(MODEL_BY_KEY[mk].python).is_file(), f"Missing python for {mk}"
                for ds in datasets:
                    assert resolve_checkpoint_for(mk, ds)["all_exist"], f"Missing ckpt for {mk}/{ds}"
            fiq_split = lock_e08_fiq_stratified_split(fiq_split_p, dry_run=dry_run)
            if not dry_run:
                for ds in datasets:
                    for mk in models:
                        _spawn_model_worker(st, mk, ds, output_dir, holdout_p, fiq_split_p, resume)
                results_bank: Dict[str, Any] = defaultdict(dict)
                for ds_k, glob_pat in (
                    ("edir", "edir/*_e08_edir_meta.json"),
                    ("fashioniq", "fashioniq/*_e08_fiq_meta.json"),
                    ("pinpoint", "pinpoint/*_e09_f26_meta.json"),
                ):
                    for mp in sorted((output_dir / "locked_banks").glob(glob_pat)):
                        md = read_json(mp)
                        if "model" in md:
                            results_bank[ds_k][md["model"]] = md
                agg_p = output_dir / "locked_banks/locked_candidate_banks_summary.json"
                write_json_atomic(
                    agg_p,
                    {
                        "suite": "Locked_Candidate_Banks_v3",
                        "run_id": RUN_ID,
                        "protocol_version": PROTOCOL_VERSION,
                        "fiq_stratified_split_digest": record_file_digest(fiq_split_p),
                        "by_dataset": dict(results_bank),
                    },
                )
            plan["stages"][st] = {
                "models": models,
                "datasets": datasets,
                "fiq_stratified_split": str(fiq_split_p),
                "fiq_dev_n": fiq_split["n_dev"],
                "fiq_test_n": fiq_split["n_test"],
            }
        else:
            raise ValueError(f"Unsupported stage: {st}")

    return plan


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V03 Mechanism/Holdout, E05 Minimal K=50 Shortlist & Locked Candidate Banks (v3).")
    parser.add_argument(
        "--stage",
        type=str,
        default="v03_mechanism_and_holdout",
        choices=["v03_mechanism_and_holdout", "e05_minimal_shortlist", "locked_candidate_banks", "all"],
    )
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model keys override (or 'all').")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset keys override.")
    parser.add_argument("--arm", type=str, default="all", help="Optional filter forwarded by orchestrator.")
    parser.add_argument("--seed", type=str, default="42", help="Optional filter forwarded by orchestrator.")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, default=V3_ARTIFACT_ROOT)
    parser.add_argument("--v2-dir", "--v2-root", dest="v2_dir", type=Path, default=V2_ARTIFACT_ROOT)
    parser.add_argument("--holdout-manifest", type=Path, default=None)
    parser.add_argument("--fiq-split-manifest", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--worker", action="store_true", help="Internal flag: execute inside single model virtualenv.")
    parser.add_argument("--clip-roi-worker", action="store_true", help="Internal flag: run 4x4 CLIP localizer inside limn310-adapted.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    holdout_p = args.holdout_manifest or (args.output_dir / "v03_mechanism/edir_v03_holdout_manifest.json")
    fiq_split_p = args.fiq_split_manifest or (args.output_dir / "locked_banks/e08_fiq_4state_stratified_split.json")
    resume_flag = bool(args.resume and not args.force)

    if args.clip_roi_worker:
        _clip_roi_worker_main(holdout_p)
        return

    if args.worker:
        models = _parse_csv(args.models, ())
        datasets = _parse_csv(args.datasets, ())
        if len(models) != 1 or len(datasets) != 1:
            raise ValueError(f"--worker expects exactly 1 model & 1 dataset, got models={models}, datasets={datasets}")
        mk, ds = models[0], datasets[0]
        if args.stage == "v03_mechanism_and_holdout":
            _eval_v03_model_worker(mk, args.output_dir, holdout_p, resume=resume_flag)
        elif args.stage == "e05_minimal_shortlist":
            _eval_e05_shortlist_worker(mk, ds, args.output_dir, k=50, resume=resume_flag)
        elif args.stage == "locked_candidate_banks":
            if ds == "edir":
                _extract_bank_edir_worker(mk, args.output_dir, resume=resume_flag)
            elif ds == "fashioniq":
                _extract_bank_fiq_worker(mk, args.output_dir, fiq_split_p, resume=resume_flag)
            elif ds == "pinpoint":
                _extract_bank_pinpoint_worker(mk, args.output_dir, resume=resume_flag)
            else:
                raise ValueError(f"Unsupported dataset for locked_candidate_banks: {ds}")
        else:
            raise ValueError(f"Unsupported worker stage: {args.stage}")
        return

    plan = run_v03_and_banks_orchestrator(
        stage=args.stage,
        models_arg=args.models,
        datasets_arg=args.datasets,
        output_dir=args.output_dir,
        holdout_manifest=holdout_p,
        fiq_split_manifest=fiq_split_p,
        dry_run=args.dry_run,
        resume=resume_flag,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    main()
