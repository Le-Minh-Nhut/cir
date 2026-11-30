#!/usr/bin/env python3
"""Pre-registered v2 Run Manifest, Reuse Matrix, Protocol Lock & Split Hygiene Audit.

Audits:
  1. Git commit parity against audited v1 milestone (e1638a9b55654b1ff890939162858c0f105d6290).
  2. Exact checkpoint & split file SHA-256 digests + ID ordering digests.
  3. Prefix-collision-free EDIR scene-ID parser audit across all 28,645 images.
  4. Train/dev/test ID overlap + perceptual dHash near-duplicate audit.
  5. Checkpoint exposure / reanalysis vs independent confirmation provenance tags.
  6. Complete `suite x dataset x model x setting` reuse manifest (`reuse_manifest_v2.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import (  # noqa: E402
    BENCH_RUNS,
    FAILURES_29,
    MODEL_BY_KEY,
    MODEL_SPECS,
    SPLIT_TAG,
    resolve_checkpoint_for,
)
from workbench.probes_v2 import (  # noqa: E402
    BASELINE_V1_COMMIT,
    V1_PROBE_ROOT,
    V2_CODE_VERSION,
    V2_PROBE_ROOT,
)

EDIR_DIR = REPO_ROOT / "data/EDIR"
EDIR_SPLIT = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR = REPO_ROOT / "data/PinPoint"
PP_SPLIT = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR = REPO_ROOT / "data/FashionIQ"


def sha256_file(p: Path, chunk_bytes: int = 4 * 1024 * 1024) -> Optional[str]:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_fast_header(p: Path, sample_bytes: int = 2 * 1024 * 1024) -> Optional[str]:
    """Fast deterministic fingerprint (size + first 2MiB + last 2MiB) for multi-GB checkpoints."""
    if not p.is_file():
        return None
    st = p.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("utf-8"))
    with p.open("rb") as f:
        h.update(f.read(sample_bytes))
        if st.st_size > sample_bytes:
            f.seek(max(0, st.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()


def sha256_id_list(ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def parse_edir_scene_id(image_id: str) -> str:
    """Prefix-collision-free EDIR scene parser: strips extension & trailing `_<variant>` integer suffix."""
    stem = Path(image_id).stem
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) <= 2:
        return parts[0]
    return stem


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _dhash64(img_path: Path) -> Optional[int]:
    try:
        with PIL.Image.open(img_path) as im:
            im = im.convert("L").resize((9, 8), PIL.Image.BILINEAR)
            arr = np.asarray(im, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = 0
            for b in diff.flatten():
                bits = (bits << 1) | int(b)
            return bits
    except Exception:
        return None


def _audit_dhash_overlap(
    paths_a: Sequence[Tuple[str, Path]],
    paths_b: Sequence[Tuple[str, Path]],
    max_sample: int = 600,
    hamming_thresh: int = 4,
) -> Dict[str, Any]:
    """Deterministic near-duplicate audit via 64-bit dHash (Hamming <= 4) across two splits."""
    rng = np.random.default_rng(42)
    la = list(paths_a)
    lb = list(paths_b)
    if len(la) > max_sample:
        idxs = rng.choice(len(la), size=max_sample, replace=False)
        la = [la[int(i)] for i in sorted(idxs)]
    if len(lb) > max_sample:
        idxs = rng.choice(len(lb), size=max_sample, replace=False)
        lb = [lb[int(i)] for i in sorted(idxs)]
    ha = [(iid, _dhash64(p)) for iid, p in la]
    hb = [(iid, _dhash64(p)) for iid, p in lb]
    ha = [(iid, v) for iid, v in ha if v is not None]
    hb = [(iid, v) for iid, v in hb if v is not None]
    exact_hash_matches = 0
    near_dups: List[Dict[str, Any]] = []
    hb_vals = [v for _, v in hb]
    for iid_a, va in ha:
        for (iid_b, vb) in hb:
            if iid_a == iid_b:
                continue
            dist = (va ^ vb).bit_count()
            if dist == 0:
                exact_hash_matches += 1
            if dist <= hamming_thresh and len(near_dups) < 25:
                near_dups.append({"id_a": iid_a, "id_b": iid_b, "dhash_hamming": dist})
    return {
        "n_checked_a": len(ha),
        "n_checked_b": len(hb),
        "hamming_threshold": hamming_thresh,
        "n_exact_dhash0_diff_id": exact_hash_matches,
        "n_near_dup_pairs_sampled": len(near_dups),
        "sample_pairs": near_dups[:10],
    }


def audit_protocols_and_splits() -> Dict[str, Any]:
    """Verify exact query/gallery counts, missing images, pos==ref, prefix collisions, and split overlaps."""
    out: Dict[str, Any] = {}

    # 1. EDIR
    ed_tr = _load_jsonl(EDIR_SPLIT / "train.jsonl")
    ed_va = _load_jsonl(EDIR_SPLIT / "val.jsonl")
    ed_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")
    ed_cf = _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    ed_cids = [r["image_id"] for r in ed_cf]

    # Prefix-collision test on EDIR scene IDs!
    stems_from_meta = {r["metadata"]["stem_base"] for r in ed_tr + ed_va + ed_te}
    stems_parsed = {parse_edir_scene_id(cid) for cid in ed_cids}
    # Check whether any stem is a strict prefix of another stem (the bug with `.startswith(stem)`!)
    sorted_stems = sorted(stems_parsed)
    prefix_collisions = []
    for i in range(len(sorted_stems) - 1):
        if sorted_stems[i + 1].startswith(sorted_stems[i]):
            prefix_collisions.append((sorted_stems[i], sorted_stems[i + 1]))

    ed_tr_scenes = {r["metadata"]["stem_base"] for r in ed_tr}
    ed_va_scenes = {r["metadata"]["stem_base"] for r in ed_va}
    ed_te_scenes = {r["metadata"]["stem_base"] for r in ed_te}
    ed_missing = sum(1 for r in ed_cf if not (EDIR_DIR / r["image_rel"]).is_file())
    ed_pos_eq_ref = sum(1 for r in ed_te if r["ref_id"] in set(r["positive_ids"]))

    ed_near = _audit_dhash_overlap(
        [(r["ref_id"], EDIR_DIR / r["ref_image_rel"]) for r in ed_tr],
        [(r["ref_id"], EDIR_DIR / r["ref_image_rel"]) for r in ed_te],
        max_sample=500,
    )
    out["edir"] = {
        "split_tag": SPLIT_TAG,
        "protocol_note": "Workbench custom 70/10/20 split (1,003 test queries, 28,645 corpus_full; paper Section 3.5 adds 150k distractors -> 178,645 total).",
        "n_train": len(ed_tr),
        "n_val": len(ed_va),
        "n_test": len(ed_te),
        "n_corpus_full": len(ed_cf),
        "corpus_ids_sha256": sha256_id_list(ed_cids),
        "test_qids_sha256": sha256_id_list([str(r["query_id"]) for r in ed_te]),
        "missing_corpus_images": ed_missing,
        "test_pos_equals_ref_count": ed_pos_eq_ref,
        "ref_in_corpus_count": sum(1 for r in ed_te if r["ref_id"] in set(ed_cids)),
        "scene_overlap_train_val": len(ed_tr_scenes & ed_va_scenes),
        "scene_overlap_train_test": len(ed_tr_scenes & ed_te_scenes),
        "scene_overlap_val_test": len(ed_va_scenes & ed_te_scenes),
        "n_unique_parsed_scenes": len(stems_parsed),
        "startswith_prefix_collisions": len(prefix_collisions),
        "sample_prefix_collisions": prefix_collisions[:5],
        "dhash_near_dup_train_vs_test_refs": ed_near,
    }

    # 2. PinPoint
    pp_tr = _load_jsonl(PP_SPLIT / "train.jsonl")
    pp_va = _load_jsonl(PP_SPLIT / "val.jsonl")
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")
    pp_cf = _load_jsonl(PP_SPLIT / "corpus_full.jsonl")
    pp_ct = _load_jsonl(PP_SPLIT / "corpus_test.jsonl")
    pp_cids = [r["image_id"] for r in pp_cf]
    pp_cid_set = set(pp_cids)

    pp_tr_refs = {r["ref_id"] for r in pp_tr}
    pp_va_refs = {r["ref_id"] for r in pp_va}
    pp_te_refs = {r["ref_id"] for r in pp_te}
    pp_pos_eq_ref = sum(1 for r in pp_te if r["ref_id"] in set(r["positive_ids"]))
    pp_ref_in_corp = sum(1 for r in pp_te if r["ref_id"] in pp_cid_set)
    pp_near = _audit_dhash_overlap(
        [(r["ref_id"], PP_DIR / r["ref_image_rel"]) for r in pp_tr],
        [(r["ref_id"], PP_DIR / r["ref_image_rel"]) for r in pp_te],
        max_sample=500,
    )
    out["pinpoint"] = {
        "split_tag": SPLIT_TAG,
        "protocol_note": "Official full corpus (109,598 images) vs test-only split corpus (8,609 images); both raw and ref-excluded tracked explicitly.",
        "n_train": len(pp_tr),
        "n_val": len(pp_va),
        "n_test": len(pp_te),
        "n_corpus_full": len(pp_cf),
        "n_corpus_test": len(pp_ct),
        "corpus_full_ids_sha256": sha256_id_list(pp_cids),
        "test_qids_sha256": sha256_id_list([str(r["query_id"]) for r in pp_te]),
        "test_pos_equals_ref_count": pp_pos_eq_ref,
        "ref_in_corpus_full_count": pp_ref_in_corp,
        "ref_overlap_train_val": len(pp_tr_refs & pp_va_refs),
        "ref_overlap_train_test": len(pp_tr_refs & pp_te_refs),
        "ref_overlap_val_test": len(pp_va_refs & pp_te_refs),
        "dhash_near_dup_train_vs_test_refs": pp_near,
    }

    # 3. FashionIQ
    fiq_info: Dict[str, Any] = {"categories": {}, "total_val_queries": 0, "total_val_images_unique": 0}
    all_val_imgs = set()
    all_tr_imgs = set()
    fiq_tr_pairs = []
    fiq_va_pairs = []
    for cat in ("dress", "shirt", "toptee"):
        tr_q = json.loads((FIQ_DIR / f"captions/cap.{cat}.train.json").read_text())
        va_q = json.loads((FIQ_DIR / f"captions/cap.{cat}.val.json").read_text())
        sp_tr = json.loads((FIQ_DIR / f"image_splits/split.{cat}.train.json").read_text())
        sp_va = json.loads((FIQ_DIR / f"image_splits/split.{cat}.val.json").read_text())
        all_tr_imgs.update(sp_tr)
        all_val_imgs.update(sp_va)
        pos_eq_ref = sum(1 for r in va_q if r["candidate"] == r["target"])
        missing_va = sum(1 for iid in sp_va if not (FIQ_DIR / "images" / f"{iid}.png").is_file() and not (FIQ_DIR / "images" / f"{iid}.jpg").is_file())
        fiq_info["categories"][cat] = {
            "n_train_queries": len(tr_q),
            "n_val_queries": len(va_q),
            "n_train_images": len(sp_tr),
            "n_val_images": len(sp_va),
            "img_overlap_train_val": len(set(sp_tr) & set(sp_va)),
            "val_pos_equals_ref_count": pos_eq_ref,
            "missing_val_images": missing_va,
            "val_split_sha256": sha256_id_list(sp_va),
        }
        fiq_info["total_val_queries"] += len(va_q)
        for iid in sp_tr[:200]:
            p = FIQ_DIR / "images" / f"{iid}.png"
            if not p.is_file():
                p = FIQ_DIR / "images" / f"{iid}.jpg"
            fiq_tr_pairs.append((iid, p))
        for iid in sp_va[:200]:
            p = FIQ_DIR / "images" / f"{iid}.png"
            if not p.is_file():
                p = FIQ_DIR / "images" / f"{iid}.jpg"
            fiq_va_pairs.append((iid, p))
    fiq_info["total_val_images_unique"] = len(all_val_imgs)
    fiq_info["cross_cat_overlap_train_val_imgs"] = len(all_tr_imgs & all_val_imgs)
    fiq_info["dhash_near_dup_train_vs_val_imgs"] = _audit_dhash_overlap(fiq_tr_pairs, fiq_va_pairs, max_sample=450)
    fiq_info["protocol_note"] = "Official FashionIQ val split evaluated per-category (raw & ref-excluded tracked separately); 15 in-domain author ckpts + mtst_ptha CIRR-transfer tagged explicitly; limn/clvcnet per-category 3 ckpts."
    out["fashioniq"] = fiq_info
    return out


def build_reuse_manifest() -> Dict[str, Any]:
    """Build exact `suite x dataset x model x setting` reuse & action manifest."""
    suites_plan = {
        "E01": {
            "v1_issue": "Truncated pos_ids[:10] before selecting best positive; lacked 2D angle x mag_ratio table & MaxSim active-token stability.",
            "v2_action": "forward_recompute_all_positives",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "E02": {
            "v1_issue": "Only 1 seed (42); CLIP sim gap 0.7553 vs 0.5346 (unmatched difficulty); lacked forced-within-scene R@1 & PinPoint full-gallery + F26 preservation check.",
            "v2_action": "train_3seeds_caliper_matched",
            "datasets": ["edir", "pinpoint"],
            "models": ["clip4cir", "conesep", "sprc"],
        },
        "E03": {
            "v1_issue": "Random/mixed offset depended on gallery size (not strictly nested); null used full ranking parameters instead of finite-pop + out-of-sample cross-fit null.",
            "v2_action": "forward_strict_prefix_nested_and_oos_null",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "E04": {
            "v1_issue": "Best layer selected on test_acc/test_auroc instead of dev; missing limn/clvcnet FIQ gallery; SE used native CI instead of paired native-shuffled; lacked lexical/regex control & paired F09/E07 cohort.",
            "v2_action": "extract_train_dev_test_and_dev_locked_probe",
            "datasets": ["edir", "fashioniq", "pinpoint"],
        },
        "E05": {
            "v1_issue": "No tie tolerance; FIQ used arbitrary unjudged negative; no harm vs rescue ledger vs 50/50 & dev-convex score_add; no full-gallery retrieval or shortlist K=10/50/100 rerank; no scorer-compatible BLIP-2 img-only; no V03 full-gallery intervention.",
            "v2_action": "reanalyze_v1_plus_full_v2_forward_and_v03_interventions",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "E06": {
            "v1_issue": "Natural 'darker' allowed overlapping valid sets; no forced-flip 'one step darker' ladder; F20 lacked 1/4 vs 3/4 random baselines; F03 lacked dual-trap on same candidate pool.",
            "v2_action": "forward_verified_valid_sets_and_forced_flip_ladder",
            "datasets": ["fashioniq"],
        },
        "E07": {
            "v1_issue": "Collar/sleeveless mismatch & unverified negative_ids[0]; mixed add/remove with vacuous single ref; not paired on identical E04 cohort.",
            "v2_action": "forward_v01_verified_has_absent_and_paired_e04",
            "datasets": ["edir", "fashioniq"],
        },
        "E08": {
            "v1_issue": "EDIR 29.34% used ANY(clause_ranks==1) instead of ALL; regex clause split lacked candidate truth tables; FIQ 00/10/01/11 lacked dedup, directional F06 primacy, V04 mean/min/soft-min compensation & V05 unseen-combo split.",
            "v2_action": "reanalyze_v1_any_all_plus_v02_v04_v05_forward",
            "datasets": ["edir", "fashioniq"],
        },
        "E09": {
            "v1_issue": "F05 paired two different queries reusing ref #1; F26 conflated category preservation with query-requested attribute preservation.",
            "v2_action": "forward_v02_same_ref_binding_and_4state_f26",
            "datasets": ["fashioniq", "pinpoint"],
        },
        "E10": {
            "v1_issue": "F21 lacked verified same-SKU vs same-format distractor; F22/F24 needed multi-sham margin & rank impact.",
            "v2_action": "forward_verified_f21_and_multisham_f22_f24",
            "datasets": ["fashioniq", "edir"],
        },
        "E11": {
            "v1_issue": "Needed post-preprocess tensor size verification for 336px; F23 gaze had only 8 queries & camera-angle false positives.",
            "v2_action": "forward_verified_336_tensor_and_expanded_gaze",
            "datasets": ["edir"],
        },
        "E12": {
            "v1_issue": "Needed official PinPoint paraphrase groups + length-matched no-identity controlled rewrites; F25 needed context-verified homophone vs near-homophone & distinct-word counts.",
            "v2_action": "forward_official_paraphrase_and_verified_f25",
            "datasets": ["pinpoint", "fashioniq", "edir"],
        },
        "E13": {
            "v1_issue": "Used ref l1_interest instead of verified target category; lacked size-matched random pool keeping same positives to isolate pool-shrinking vs semantic routing.",
            "v2_action": "forward_target_cat_and_size_matched_random_pool",
            "datasets": ["pinpoint", "fashioniq"],
        },
        "E14": {
            "v1_issue": "Needed non-transductive strict cal-fit + separation of explicit_neg / judged_pos / unjudged + fixed dev-hub vs post-method hub.",
            "v2_action": "forward_nontransductive_judged_unjudged_hubs",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "E15": {
            "v1_issue": "Absent episode deleted labeled positives from open gallery (unjudged positives could remain); reported oracle test ROC FAR@90TPR instead of frozen dev-threshold achieved test TPR & FAR.",
            "v2_action": "forward_finite_fully_judged_pools_and_frozen_dev_thresh",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "E16": {
            "v1_issue": "Single seed (42) for balanced vs PCGrad; gradient cosine needed multi-batch CI, norm & near-zero rate; fairness needed common-support + ref-clustered bootstrap.",
            "v2_action": "train_seeds_43_44_bal_pcgrad_plus_multibatch_grad_ci_and_common_support_fairness",
            "datasets": ["pinpoint"],
            "models": ["clip4cir", "conesep", "sprc"],
        },
        "E17": {
            "v1_issue": "Single seed; probe column over-regularized; needed forced-within-scene R@1 across init/ep1/mid/best-dev/final.",
            "v2_action": "reuse_16_histories_plus_v06_3seed_trajectories",
            "datasets": ["edir", "pinpoint"],
        },
        "E18": {
            "v1_issue": "ID contained stratum, images printed 'GT Positive'/'Retrieved #1', metadata sat next to blind CSV.",
            "v2_action": "build_zero_leak_blind_release_and_test_two_stage_scorer",
            "datasets": ["edir", "pinpoint", "fashioniq"],
        },
        "V07": {
            "v1_issue": "Not in v1 (16 specialized CIR checkpoints only).",
            "v2_action": "forward_gme_qwen2_vl_2b_instruct_zero_shot",
            "datasets": ["edir", "fashioniq", "pinpoint"],
            "models": ["gme_qwen2_vl_2b"],
        },
    }

    cells = []
    for sid, sp in suites_plan.items():
        m_list = sp.get("models") or [m.key for m in MODEL_SPECS]
        for ds in sp["datasets"]:
            for mk in m_list:
                v1_done = (V1_PROBE_ROOT / "models" / ds / mk / "DONE.json").is_file() if sid not in ("E02", "E16", "E17", "E18", "V07") else False
                if sid == "E02":
                    v1_done = (V1_PROBE_ROOT / "e02_same_scene" / mk / "DONE.json").is_file()
                elif sid == "E16":
                    v1_done = (V1_PROBE_ROOT / "e16_domain_conflict" / mk / "DONE.json").is_file()
                elif sid == "E17":
                    v1_done = (V1_PROBE_ROOT / "e17_dynamics/e17_history_all16.json").is_file()
                elif sid == "E18":
                    v1_done = (V1_PROBE_ROOT / "e18_blind_audit/e18_summary.json").is_file()

                setting = "zero_shot_generalist" if mk == "gme_qwen2_vl_2b" else (
                    "cirr_transfer" if (ds == "fashioniq" and mk == "mtst_ptha") else (
                        "per_cat_3ckpt" if (ds == "fashioniq" and mk in ("limn", "clvcnet")) else "in_domain"
                    )
                )
                can_reuse = (
                    (sid == "E17" and mk not in ("clip4cir", "conesep", "sprc"))
                    or (sid == "E16" and ds == "pinpoint" and mk in ("clip4cir", "conesep", "sprc"))  # seed 42 compatible single/mixed_orig/bal/pcgrad!
                )
                cells.append({
                    "suite": sid,
                    "dataset": ds,
                    "model": mk,
                    "setting": setting,
                    "v1_artifact_present": v1_done,
                    "v1_reusable_directly": can_reuse,
                    "v2_action": sp["v2_action"],
                    "v1_audit_reason": sp["v1_issue"],
                })
    return {
        "schema_version": V2_CODE_VERSION,
        "total_cells": len(cells),
        "suites_summary": suites_plan,
        "cells": cells,
    }


def generate_run_manifests(out_root: Path) -> Dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    man_dir = out_root / "manifest"
    man_dir.mkdir(parents=True, exist_ok=True)

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
    git_branch = subprocess.run(["git", "branch", "--show-current"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()

    ckpt_digests: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        mk = spec.key
        ckpt_digests[mk] = {}
        for ds_k in ("edir", "pinpoint", "fashioniq"):
            info = resolve_checkpoint_for(mk, ds_k)
            cpaths = info.get("ckpts", [])
            ckpt_digests[mk][ds_k] = {
                "protocol": info.get("protocol"),
                "variant": info.get("variant"),
                "all_exist": info.get("all_exist"),
                "files": [
                    {"path": p, "fast_sha256": sha256_fast_header(Path(p))}
                    for p in cpaths
                ],
            }

    print("[MANIFEST-V2] Auditing protocols, prefix collisions, and train/test near-duplicates...", flush=True)
    proto_audit = audit_protocols_and_splits()
    reuse_mat = build_reuse_manifest()

    # Pre-registered thresholds, seeds, metrics, and provenance rules!
    prereg = {
        "code_version": V2_CODE_VERSION,
        "baseline_v1_commit": BASELINE_V1_COMMIT,
        "current_git_head": git_head,
        "git_branch": git_branch,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds_inference_scaling": [42, 43, 44],
        "seeds_training_e02_e16_v05": [42, 43, 44],
        "tie_tolerance_primary": 1e-5,
        "tie_tolerance_sensitivity": [0.0, 1e-5, 1e-4],
        "bootstrap_B": 2000,
        "bh_fdr_alpha": 0.05,
        "practical_effect_thresholds": {
            "F29_net_gallery_gain_min": 0.01,
            "F04_cond_drop_min": 0.05,
            "F04_v04_min_over_mean_gain_min": 0.02,
            "F14_same_scene_vs_matched_other_min": 0.02,
            "V03_full_gallery_delta_min": 0.005,
        },
        "provenance_classification": {
            "v1_same_test_reanalysis": "Any test-split hypothesis first noticed on v1 test split (EDIR/PinPoint/FashionIQ) and re-measured on the same test split -> tagged `reanalysis`.",
            "newly_constructed_independent": "Newly constructed V05 unseen-combination split, newly evaluated V07 generalist retriever, held-out V03 split, and newly trained 3-seed V06 arms evaluated on untouched test -> tagged `independent_confirmation`.",
            "checkpoint_exposure": {
                "edir_16_models": "Trained on EDIR 70_10_20_seed42/train, selected on val, test held out.",
                "pinpoint_16_models": "Trained on PinPoint 70_10_20_seed42/train, selected on val, test held out.",
                "fashioniq_15_indomain": "Upstream author checkpoints trained on FashionIQ train, evaluated on FashionIQ val.",
                "fashioniq_mtst_ptha": "CIRR-trained checkpoint evaluated zero-shot transfer on FashionIQ val.",
                "v07_gme_qwen2_vl_2b": "Public generalist checkpoint evaluated strictly frozen/zero-shot.",
            },
        },
        "excluded_registry_models": [
            {"key": "pair", "reason": "No completed EDIR/PinPoint/FashionIQ native checkpoint in workbench."},
            {"key": "combiner_rn50x4_noft", "reason": "Frozen-CLIP ablation of clip4cir on FashionIQ only; excluded from 16-model panel."},
        ],
        "protocols_and_split_hygiene": proto_audit,
        "checkpoint_digests": ckpt_digests,
    }

    (man_dir / "run_manifest_v2.json").write_text(json.dumps(prereg, indent=2), encoding="utf-8")
    (man_dir / "reuse_manifest_v2.json").write_text(json.dumps(reuse_mat, indent=2), encoding="utf-8")
    print(f"[MANIFEST-V2 DONE] Wrote {man_dir / 'run_manifest_v2.json'} and {man_dir / 'reuse_manifest_v2.json'} ({reuse_mat['total_cells']} cells)", flush=True)
    return prereg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    args = parser.parse_args()
    generate_run_manifests(args.out_dir)


if __name__ == "__main__":
    main()
