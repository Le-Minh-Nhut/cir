"""J11: V05 frozen feature bank extraction + real multi-positive masked training loop (human-label gated)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY  # noqa: E402
from workbench.probes_v3.semantic_labels_v3 import ALLOWED_PRODUCTION_LABEL_SOURCES  # noqa: E402
from workbench.probes_v3.v05_repaired_v3 import (  # noqa: E402
    PATTERN_VALUES,
    ResidualCombinerHead,
    SLEEVE_VALUES,
    audit_v05_split_leakage,
    build_atomic_relevance_matrix,
    build_verified_truth_by_img,
    compute_state_dict_hash,
    compute_v05_combo_stats,
    load_v05_head_bundle,
    multi_positive_masked_infonce,
    normalize_combination_id,
    run_v05_official_unseen_train,
    save_v05_head_bundle,
)
from workbench.probes_v4 import (  # noqa: E402
    PROTOCOL_VERSION,
    RUN_ROOT,
    V3_ROOT,
    atomic_write_json,
    read_json,
    sha256_file,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import fiq_image_path, load_cohorts_v2  # noqa: E402


def _extract_worker_code() -> str:
    return r"""
import json, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, "/home/heheboiz/data/cir")
from workbench.probes.model_adapter import ModelHandle
from workbench.probes_v4.datasets import fiq_image_path

p = json.loads(sys.stdin.read())
mk = p["model"]
out_npz = Path(p["out_npz"])
out_npz.parent.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mh = ModelHandle(mk, "fashioniq", dev, fiq_category="dress")

img_ids = p["img_ids"]
img_paths = [fiq_image_path(i) for i in img_ids]
gal = mh.encode_gallery(img_paths, bs=48, num_workers=2)  # [N, D] or [N, 32, D]
gal_vec = F.normalize(gal.float().mean(dim=1), dim=-1) if gal.dim() == 3 else F.normalize(gal.float(), dim=-1)

# Encode unique (ref_id, text) query pairs once
q_pairs = p["query_pairs"]  # list of [ref_id, text]
q_imgs = [fiq_image_path(r) for r, _ in q_pairs]
q_txts = [t for _, t in q_pairs]
# Encode both image-tower & text-tower & native fusion for V05 head
q_fus = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=48, num_workers=2).float().cpu().numpy().astype(np.float16)
q_txt = mh.encode_queries(q_imgs, q_txts, mode="native_txt_tower", bs=48, num_workers=2).float().cpu().numpy().astype(np.float16)
img_vec_np = gal_vec.cpu().numpy().astype(np.float16)

np.savez(
    out_npz,
    img_ids=np.asarray(img_ids, dtype=object),
    img_emb=img_vec_np,
    q_ref_ids=np.asarray([r for r, _ in q_pairs], dtype=object),
    q_texts=np.asarray(q_txts, dtype=object),
    q_fusion_emb=q_fus,
    q_text_emb=q_txt,
)
print(json.dumps({"ok": True, "n_images": len(img_ids), "n_queries": len(q_pairs), "dim": int(img_vec_np.shape[1])}))
"""


def extract_features(run_root: Path, hb_path: Optional[str]) -> None:
    """Extract and hash frozen image/text/fusion features across V05 splits for clip4cir and conesep."""
    out_dir = run_root / "j11_v05"
    bank_dir = out_dir / "feature_banks"
    bank_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_cohorts_v2()
    v05 = cohorts["v05_split"]

    img_set: set = set()
    pair_set: set = set()
    for split_name in ("train_combo", "dev_seen", "dev_unseen", "test_seen", "test_unseen"):
        for ep in v05.get(split_name, []):
            for rk in ("ref_id", "pos_id", "neg_10", "neg_01", "neg_00"):
                if ep.get(rk):
                    img_set.add(str(ep[rk]))
            for pid in ep.get("pool_ids", []) or []:
                img_set.add(str(pid))
            for st_id in (ep.get("states") or {}).values():
                img_set.add(str(st_id))
            if ep.get("ref_id"):
                for tk in ("text_AB", "text_A", "text_B"):
                    if ep.get(tk):
                        pair_set.add((str(ep["ref_id"]), str(ep[tk])))
    for ep in v05.get("train_single", []):
        for rk in ("ref_id", "pos_id", "neg_id"):
            if ep.get(rk):
                img_set.add(str(ep[rk]))
        if ep.get("ref_id") and ep.get("text"):
            pair_set.add((str(ep["ref_id"]), str(ep["text"])))

    img_ids = sorted(img_set)
    query_pairs = sorted(pair_set)

    code = _extract_worker_code()
    sha256_map: Dict[str, str] = {}
    models = ("clip4cir", "conesep")
    env_base = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env_base[k] = "1"

    for mi, mk in enumerate(models):
        write_heartbeat(hb_path, "j11_v05_feature_banks", f"extract_{mk}", mi, len(models))
        spec = MODEL_BY_KEY[mk]
        out_npz = bank_dir / f"{mk}_v05_features.npz"
        e2 = dict(env_base)
        e2["PYTHONPATH"] = spec.pythonpath
        payload = {"model": mk, "img_ids": img_ids, "query_pairs": query_pairs, "out_npz": str(out_npz)}
        r = subprocess.run([spec.python, "-c", code], input=json.dumps(payload), cwd=str(REPO_ROOT), env=e2, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"J11 feature extraction {mk} failed: {r.stderr[-600:]}")
        sha, _ = sha256_file(out_npz)
        sha256_map[mk] = sha

    atomic_write_json(out_dir / "v05_feature_banks_manifest.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "models": list(models),
        "n_images": len(img_ids),
        "n_query_pairs": len(query_pairs),
        "sha256_map": sha256_map,
    })
    print(f"[J11-FEAT] Extracted V05 feature banks ({len(img_ids)} images, {len(query_pairs)} query pairs).", flush=True)


# ---------------------------------------------------------------------------
# Real Multi-Positive Masked V05 LOO Training Loop (Testable & Resumable!)
# ---------------------------------------------------------------------------

def _rng_snapshot() -> Dict[str, Any]:
    snap = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        snap["torch_cuda"] = torch.cuda.get_rng_state_all()
    return snap


def _rng_restore(snap: Dict[str, Any]) -> None:
    random.setstate(snap["python"])
    np.random.set_state(snap["numpy"])
    torch.set_rng_state(snap["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in snap:
        torch.cuda.set_rng_state_all(snap["torch_cuda"])


def train_v05_head_loop(
    *,
    img_emb_by_id: Dict[str, np.ndarray],
    text_emb_by_text: Dict[str, np.ndarray],
    train_samples: Sequence[Dict[str, Any]],
    dev_episodes: Sequence[Dict[str, Any]],
    test_episodes: Sequence[Dict[str, Any]],
    truth_by_img: Dict[str, Dict[str, Any]],
    out_dir: Path,
    model_name: str,
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    tau: float = 0.07,
    stop_after_epoch: Optional[int] = None,
    resume_checkpoint: Optional[Path] = None,
    device_str: str = "cpu",
    test_seen_episodes: Optional[Sequence[Dict[str, Any]]] = None,
    test_other_unseen_episodes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Train ResidualCombinerHead with v05_repaired_v3.multi_positive_masked_infonce + full optimizer/RNG/sampler resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dim = int(next(iter(img_emb_by_id.values())).shape[0])
    head = ResidualCombinerHead(dim=dim, hidden=min(512, max(64, dim))).to(device)
    init_hash = compute_state_dict_hash(head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    config = {
        "model_name": model_name,
        "dim": dim,
        "hidden": min(512, max(64, dim)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "tau": float(tau),
        "seed": int(seed),
    }

    start_epoch = 0
    total_steps = 0
    total_exposures = 0
    skipped_uninformative = 0
    best_dev_score = -1.0
    best_state_dict = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    dev_curve: List[Dict[str, Any]] = []
    resume_path = out_dir / f"{model_name}_seed{seed}_resume.pt"

    resumed_used = False
    if resume_checkpoint is not None and resume_checkpoint.is_file():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        if ckpt.get("config") != config:
            raise ValueError("V05 resume config mismatch")
        head.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        _rng_restore(ckpt["rng_state"])
        init_hash = str(ckpt["init_hash"])
        start_epoch = int(ckpt["next_epoch"])
        total_steps = int(ckpt["total_steps"])
        total_exposures = int(ckpt["total_exposures"])
        skipped_uninformative = int(ckpt["skipped_uninformative"])
        best_dev_score = float(ckpt["best_dev_score"])
        best_state_dict = ckpt["best_state_dict"]
        dev_curve = list(ckpt["dev_curve"])
        resumed_used = True

    def _eval_split(episodes: Sequence[Dict[str, Any]], use_head: bool = True, fixed_mode: str = "mean") -> List[Dict[str, Any]]:
        head.eval()
        recs: List[Dict[str, Any]] = []
        with torch.no_grad():
            for ep in episodes:
                pool = [str(x) for x in ep["pool_ids"]]
                p_mat = torch.from_numpy(np.stack([img_emb_by_id[cid] for cid in pool], axis=0)).float().to(device)
                rv = torch.from_numpy(img_emb_by_id[str(ep["ref_id"])]).float().unsqueeze(0).to(device)
                if use_head:
                    tv = torch.from_numpy(text_emb_by_text[str(ep["text_AB"])]).float().unsqueeze(0).to(device)
                    qv = head(rv, tv)  # [1, D]
                    sc = (qv @ p_mat.T).squeeze(0).cpu().numpy()
                else:
                    tv_a = torch.from_numpy(text_emb_by_text[str(ep["text_A"])]).float().unsqueeze(0).to(device)
                    tv_b = torch.from_numpy(text_emb_by_text[str(ep["text_B"])]).float().unsqueeze(0).to(device)
                    sa = (F.normalize(rv + tv_a, dim=-1) @ p_mat.T).squeeze(0)
                    sb = (F.normalize(rv + tv_b, dim=-1) @ p_mat.T).squeeze(0)
                    if fixed_mode == "mean":
                        sc = (0.5 * (sa + sb)).cpu().numpy()
                    elif fixed_mode == "min":
                        sc = torch.minimum(sa, sb).cpu().numpy()
                    else:
                        sc = (-0.5 * (torch.logsumexp(torch.stack([-sa / 0.5, -sb / 0.5], dim=0), dim=0) - np.log(2.0))).cpu().numpy()
                top_cid = pool[int(np.argmax(sc))]
                exact_11 = 1.0 if top_cid == str(ep["states"]["11"]) else 0.0
                recs.append({
                    "episode_id": str(ep["episode_id"]),
                    "combination_id": str(ep.get("combination_id") or normalize_combination_id(ep.get("combination_key", ""))),
                    "source_group_id": str(ep["group_id"]),
                    "exact_11": exact_11,
                })
        return recs

    n_tr = len(train_samples)
    for ep_idx in range(start_epoch, epochs):
        if stop_after_epoch is not None and ep_idx >= stop_after_epoch:
            break
        # Deterministic epoch sampler order driven by restored RNG state
        perm = torch.randperm(n_tr).tolist()
        head.train()
        ep_losses: List[float] = []
        did_opt_step = False
        for s in range(0, n_tr, batch_size):
            b_idx = perm[s:s + batch_size]
            if len(b_idx) < 2:
                continue
            batch = [train_samples[i] for i in b_idx]
            rv_t = torch.from_numpy(np.stack([img_emb_by_id[str(x["ref_id"])] for x in batch], axis=0)).float().to(device)
            tv_t = torch.from_numpy(np.stack([text_emb_by_text[str(x["text"])] for x in batch], axis=0)).float().to(device)
            cand_ids = [str(x["pos_id"]) for x in batch]
            c_t = torch.from_numpy(np.stack([img_emb_by_id[cid] for cid in cand_ids], axis=0)).float().to(device)

            q_specs = [{"axis": x["axis"], "value": x["value"]} for x in batch]
            c_specs = [truth_by_img[cid] for cid in cand_ids]
            rel_mat = build_atomic_relevance_matrix(q_specs, c_specs, task_mode="attribute_only").to(device)

            optimizer.zero_grad()
            qf = head(rv_t, tv_t)
            logits = (qf @ c_t.T) / tau
            loss, info = multi_positive_masked_infonce(logits, rel_mat, tau=1.0)
            skipped_uninformative += int(info.get("n_skipped_no_supervision", 0))
            if int(info.get("n_active", 0)) > 0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                did_opt_step = True
                ep_losses.append(float(loss.item()))
            total_steps += 1
            total_exposures += len(batch)

        if did_opt_step:
            scheduler.step()
        dev_recs = _eval_split(dev_episodes, use_head=True)
        dev_acc = float(np.mean([r["exact_11"] for r in dev_recs])) if dev_recs else 0.0
        dev_curve.append({"epoch": ep_idx + 1, "train_loss": float(np.mean(ep_losses)) if ep_losses else 0.0, "dev_exact_11": dev_acc})
        if dev_acc >= best_dev_score:
            best_dev_score = dev_acc
            best_state_dict = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        torch.save({
            "config": config,
            "model_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": _rng_snapshot(),
            "init_hash": init_hash,
            "next_epoch": ep_idx + 1,
            "total_steps": total_steps,
            "total_exposures": total_exposures,
            "skipped_uninformative": skipped_uninformative,
            "best_dev_score": best_dev_score,
            "best_state_dict": best_state_dict,
            "dev_curve": dev_curve,
        }, resume_path)

    # Restore best_dev weights for final test evaluation & save verified bundle
    head.load_state_dict(best_state_dict)
    test_recs = _eval_split(test_episodes, use_head=True)
    bundle_path = out_dir / f"{model_name}_seed{seed}_best_bundle.pt"
    save_v05_head_bundle(
        bundle_path,
        best_state_dict,
        config=config,
        init_hash=init_hash,
        seed=seed,
        dev_curve=dev_curve,
        per_episode_records=test_recs,
        extra={"total_steps": total_steps, "total_exposures": total_exposures, "skipped_uninformative": skipped_uninformative},
    )

    fixed_baselines = {}
    for fm in ("mean", "min", "soft_min"):
        brecs = _eval_split(test_episodes, use_head=False, fixed_mode=fm)
        fixed_baselines[fm] = float(np.mean([r["exact_11"] for r in brecs])) if brecs else 0.0

    stats = compute_v05_combo_stats(test_recs, score_key="exact_11", n_boot=500, seed=seed) if test_recs else {}
    seen_recs = _eval_split(test_seen_episodes, use_head=True) if test_seen_episodes else []
    other_unseen_recs = _eval_split(test_other_unseen_episodes, use_head=True) if test_other_unseen_episodes else []
    seen_acc = float(np.mean([r["exact_11"] for r in seen_recs])) if seen_recs else None
    other_unseen_acc = float(np.mean([r["exact_11"] for r in other_unseen_recs])) if other_unseen_recs else None
    unseen_acc = float(np.mean([r["exact_11"] for r in test_recs])) if test_recs else 0.0
    return {
        "model_name": model_name,
        "seed": seed,
        "epochs_target": int(epochs),
        "completed_epochs": len(dev_curve),
        "completed": len(dev_curve) >= int(epochs),
        "resumed_from_checkpoint": resumed_used,
        "init_hash": init_hash,
        "final_hash": compute_state_dict_hash(head),
        "best_dev_score": best_dev_score,
        "total_steps": total_steps,
        "total_exposures": total_exposures,
        "skipped_uninformative": skipped_uninformative,
        "dev_curve": dev_curve,
        "n_test_unseen": len(test_recs),
        "n_test_seen": len(seen_recs),
        "n_test_other_unseen": len(other_unseen_recs),
        "test_exact_11": unseen_acc,
        "test_seen_exact_11": seen_acc,
        "test_other_unseen_exact_11": other_unseen_acc,
        "seen_minus_unseen": (None if seen_acc is None else float(seen_acc - unseen_acc)),
        "fixed_baselines": fixed_baselines,
        "combo_stats": stats,
        "bundle_path": str(bundle_path),
        "resume_checkpoint_path": str(resume_path),
    }


def _extract_combo_id(ep: Dict[str, Any]) -> str:
    return str(ep.get("combination_id") or normalize_combination_id(ep.get("combination_key", "")))


def _episode_imgs(ep: Dict[str, Any]) -> set:
    out: set = set()
    for k in ("ref_id", "pos_id", "neg_id", "neg_10", "neg_01", "neg_00"):
        if ep.get(k):
            out.add(str(ep[k]))
    for pid in ep.get("pool_ids") or []:
        if pid:
            out.add(str(pid))
    for st_id in (ep.get("states") or {}).values():
        if st_id:
            out.add(str(st_id))
    return out


def _episode_group(ep: Dict[str, Any]) -> Optional[str]:
    g = ep.get("group_id") or ep.get("source_group_id")
    if g is None:
        return None
    gs = str(g).strip()
    return gs if gs else None


def _style_axis_and_val(raw_style: str) -> Tuple[Optional[str], str]:
    norm_s = normalize_combination_id(f"x+{raw_style}").split("+", 1)[1] if "+" not in str(raw_style) else str(raw_style).strip().lower()
    if norm_s in SLEEVE_VALUES:
        return "sleeve_length", norm_s
    if norm_s in PATTERN_VALUES:
        return "pattern", norm_s
    return None, norm_s


def run_train_official(
    run_root: Path,
    human_labels_path: Path,
    *,
    v05_split_override: Optional[Dict[str, Any]] = None,
    feature_bank_dir: Optional[Path] = None,
    models: Sequence[str] = ("clip4cir", "conesep"),
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-4,
    tau: float = 0.07,
    stop_after_epoch: Optional[int] = None,
    loo_folds: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out_dir = run_root / "j11_v05"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_dir = run_root / "heartbeats"
    hb_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    v05_split = v05_split_override if v05_split_override is not None else load_cohorts_v2()["v05_split"]

    verified_labels = None
    refused_non_human = False
    detected_src = None
    if human_labels_path.is_file():
        cand = read_json(human_labels_path)
        detected_src = str(cand.get("label_source", ""))
        if detected_src in ALLOWED_PRODUCTION_LABEL_SOURCES:
            verified_labels = cand
        else:
            refused_non_human = True

    gate_res = run_v05_official_unseen_train(v05_split, verified_labels=verified_labels, out_dir=out_dir)
    if refused_non_human or gate_res.get("status") != "ready_for_official_train":
        reason_str = (
            f"refused_non_human_label_source={detected_src}"
            if refused_non_human
            else str(gate_res.get("reason", gate_res.get("status")))
        )
        status_doc = {
            "protocol": PROTOCOL_VERSION,
            "timestamp_utc": utc_now_iso(),
            "status": "blocked_labels",
            "zero_leakage_certified": False,
            "refused_non_human_label_source": refused_non_human,
            "gate_result": gate_res,
            "feature_banks_ready": (out_dir / "v05_feature_banks_manifest.json").is_file(),
        }
        atomic_write_json(out_dir / "v05_official_train_status.json", status_doc)
        atomic_write_json(hb_dir / "j11_v05_train.terminal.json", {"status": "blocked_labels", "reason": reason_str})
        print(f"[J11-TRAIN] blocked_labels: {reason_str}", flush=True)
        return status_doc

    # Verified human-labeled LOO combination training + automatic resume across models x seeds x folds
    truth_by_img = build_verified_truth_by_img(v05_split, verified_labels)
    raw_train_single = list(v05_split.get("train_single", []))
    raw_train_combo = list(v05_split.get("train_combo", []))
    all_dev = list(v05_split.get("dev_seen", [])) + list(v05_split.get("dev_unseen", []))
    all_test = list(v05_split.get("test_seen", [])) + list(v05_split.get("test_unseen", []))

    default_folds = [normalize_combination_id(k) for k in v05_split.get("unseen_test_keys", [])]
    folds_use = [normalize_combination_id(k) for k in loo_folds] if loo_folds else (default_folds or ["canonical_unseen"])
    unseen_test_set = {normalize_combination_id(k) for k in v05_split.get("unseen_test_keys", [])}
    unseen_dev_set = {normalize_combination_id(k) for k in v05_split.get("unseen_dev_keys", [])}

    fb_dir = feature_bank_dir if feature_bank_dir is not None else (out_dir / "feature_banks")
    run_logs: List[Dict[str, Any]] = []
    n_total_jobs = max(1, len(models) * len(seeds) * len(folds_use))
    job_i = 0

    for mk in models:
        z = np.load(fb_dir / f"{mk}_v05_features.npz", allow_pickle=True)
        img_ids = [str(x) for x in z["img_ids"].tolist()]
        img_embs = z["img_emb"].astype(np.float32)
        img_map = {iid: img_embs[i] for i, iid in enumerate(img_ids)}
        q_texts = [str(x) for x in z["q_texts"].tolist()]
        q_tx_embs = z["q_text_emb"].astype(np.float32)
        txt_map = {t: q_tx_embs[i] for i, t in enumerate(q_texts)}

        for fold_key in folds_use:
            fold_excluded_combos = {fold_key} | unseen_test_set | unseen_dev_set
            fold_unseen = [e for e in all_test if _extract_combo_id(e) == fold_key]
            if not fold_unseen and fold_key == "canonical_unseen":
                fold_unseen = list(v05_split.get("test_unseen", []))
            fold_dev = [e for e in all_dev if _extract_combo_id(e) != fold_key]

            eval_eps_all = all_test + fold_dev
            eval_imgs = {img for ep in eval_eps_all for img in _episode_imgs(ep)}
            eval_groups = {g for ep in eval_eps_all for g in [_episode_group(ep)] if g}

            kept_train_combo: List[Dict[str, Any]] = []
            for ep in raw_train_combo:
                cid = _extract_combo_id(ep)
                if cid in fold_excluded_combos:
                    continue
                if _episode_imgs(ep) & eval_imgs:
                    continue
                eg = _episode_group(ep)
                if eg is not None and eg in eval_groups:
                    continue
                kept_train_combo.append(ep)

            fold_train: List[Dict[str, Any]] = []
            for s in raw_train_single:
                s_imgs = _episode_imgs(s)
                sg = _episode_group(s)
                if s_imgs & eval_imgs:
                    continue
                if sg is not None and sg in eval_groups:
                    continue
                raw_ax = str(s.get("axis") or s.get("attr_type") or "color")
                val = str(s.get("value") or s.get("attr_val") or "")
                if raw_ax == "style":
                    ax = "sleeve_length" if val in SLEEVE_VALUES else ("pattern" if val in PATTERN_VALUES else "sleeve_length")
                else:
                    ax = raw_ax
                if str(s["text"]) in txt_map:
                    fold_train.append({"ref_id": s["ref_id"], "pos_id": s["pos_id"], "text": s["text"], "axis": ax, "value": val, "group_id": sg})

            # Expose combo-supervised samples strictly from non-held-out train_combo & compute ACTUAL combo exposure
            exposed_train_combos_set: set = set()
            for ep in kept_train_combo:
                added_for_ep = False
                cid = _extract_combo_id(ep)
                eg = _episode_group(ep)
                if ep.get("text_A") and str(ep["text_A"]) in txt_map and ep.get("color"):
                    fold_train.append({"ref_id": ep["ref_id"], "pos_id": ep["pos_id"], "text": ep["text_A"], "axis": "color", "value": str(ep["color"]).strip().lower(), "group_id": eg})
                    added_for_ep = True
                if ep.get("text_B") and str(ep["text_B"]) in txt_map and ep.get("style"):
                    st_ax, st_val = _style_axis_and_val(str(ep["style"]))
                    if st_ax is not None:
                        fold_train.append({"ref_id": ep["ref_id"], "pos_id": ep["pos_id"], "text": ep["text_B"], "axis": st_ax, "value": st_val, "group_id": eg})
                        added_for_ep = True
                if added_for_ep and cid:
                    exposed_train_combos_set.add(cid)

            exposed_train_combos = sorted(exposed_train_combos_set)
            fold_seen = [e for e in all_test if _extract_combo_id(e) in exposed_train_combos_set and _extract_combo_id(e) != fold_key]
            fold_other_unseen = [e for e in all_test if _extract_combo_id(e) != fold_key and _extract_combo_id(e) not in exposed_train_combos_set]

            seen_combos = sorted({_extract_combo_id(e) for e in fold_seen})
            other_unseen_combos = sorted({_extract_combo_id(e) for e in fold_other_unseen})
            train_imgs_used = {str(x[k]) for x in fold_train for k in ("ref_id", "pos_id") if x.get(k)} | {
                img for ep in kept_train_combo for img in _episode_imgs(ep)
            }
            train_groups_used = {str(x["group_id"]) for x in fold_train if x.get("group_id")} | {
                g for ep in kept_train_combo for g in [_episode_group(ep)] if g
            }
            unseen_groups = {g for ep in fold_unseen for g in [_episode_group(ep)] if g}
            seen_groups = {g for ep in fold_seen for g in [_episode_group(ep)] if g}
            other_unseen_groups = {g for ep in fold_other_unseen for g in [_episode_group(ep)] if g}
            unseen_imgs = {img for ep in fold_unseen for img in _episode_imgs(ep)}
            seen_imgs = {img for ep in fold_seen for img in _episode_imgs(ep)}
            other_unseen_imgs = {img for ep in fold_other_unseen for img in _episode_imgs(ep)}

            disjointness_audit = {
                "heldout_not_in_train_exposure": fold_key not in exposed_train_combos_set,
                "seen_subset_of_train_exposure": set(seen_combos) <= exposed_train_combos_set,
                "other_unseen_disjoint_from_train_exposure": set(other_unseen_combos).isdisjoint(exposed_train_combos_set),
                "train_eval_img_overlap": len(train_imgs_used & eval_imgs),
                "train_eval_group_overlap": len(train_groups_used & eval_groups),
                "unseen_vs_seen_group_overlap": len(unseen_groups & seen_groups),
                "unseen_vs_other_unseen_group_overlap": len(unseen_groups & other_unseen_groups),
                "unseen_vs_seen_img_overlap": len(unseen_imgs & seen_imgs),
                "unseen_vs_other_unseen_img_overlap": len(unseen_imgs & other_unseen_imgs),
            }
            if not (
                disjointness_audit["heldout_not_in_train_exposure"]
                and disjointness_audit["seen_subset_of_train_exposure"]
                and disjointness_audit["other_unseen_disjoint_from_train_exposure"]
                and disjointness_audit["train_eval_img_overlap"] == 0
                and disjointness_audit["train_eval_group_overlap"] == 0
                and disjointness_audit["unseen_vs_seen_group_overlap"] == 0
                and disjointness_audit["unseen_vs_other_unseen_group_overlap"] == 0
            ):
                raise ValueError(f"V05 LOO fold={fold_key} disjointness violation: {disjointness_audit}")

            for sd in seeds:
                job_i += 1
                write_heartbeat(hb, "j11_v05_train", f"{mk}_{fold_key}_s{sd}", job_i, n_total_jobs)
                fold_dir = out_dir / "official_runs" / mk / f"seed_{sd}" / f"fold_{fold_key}"
                fold_done_p = fold_dir / "fold_result.json"
                resume_pt = fold_dir / f"{mk}_seed{sd}_resume.pt"

                if fold_done_p.is_file():
                    prev = read_json(fold_done_p)
                    if prev.get("completed") and int(prev.get("epochs_target", -1)) == int(epochs):
                        run_logs.append(prev)
                        continue

                res = train_v05_head_loop(
                    img_emb_by_id=img_map,
                    text_emb_by_text=txt_map,
                    train_samples=fold_train,
                    dev_episodes=fold_dev,
                    test_episodes=fold_unseen,
                    test_seen_episodes=fold_seen,
                    test_other_unseen_episodes=fold_other_unseen,
                    truth_by_img=truth_by_img,
                    out_dir=fold_dir,
                    model_name=mk,
                    seed=int(sd),
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    lr=float(lr),
                    tau=float(tau),
                    stop_after_epoch=stop_after_epoch,
                    resume_checkpoint=(resume_pt if resume_pt.is_file() else None),
                )
                res["fold_key"] = fold_key
                res["exposed_train_combos"] = exposed_train_combos
                res["seen_combos"] = seen_combos
                res["other_unseen_combos"] = other_unseen_combos
                res["disjointness_audit"] = disjointness_audit
                atomic_write_json(fold_done_p, res)
                run_logs.append(res)

    all_completed = bool(run_logs) and all(bool(r.get("completed")) for r in run_logs)
    per_model_agg: Dict[str, Any] = {}
    for mk in models:
        sub = [r for r in run_logs if r["model_name"] == mk and r.get("completed")]
        if sub:
            seen_vals = [float(r["test_seen_exact_11"]) for r in sub if r.get("test_seen_exact_11") is not None]
            other_unseen_vals = [float(r["test_other_unseen_exact_11"]) for r in sub if r.get("test_other_unseen_exact_11") is not None]
            unseen_vals = [float(r["test_exact_11"]) for r in sub]
            smu_vals = [float(r["seen_minus_unseen"]) for r in sub if r.get("seen_minus_unseen") is not None]
            per_model_agg[mk] = {
                "n_completed_runs": len(sub),
                "mean_test_unseen_exact_11": float(np.mean(unseen_vals)),
                "mean_test_seen_exact_11": (float(np.mean(seen_vals)) if seen_vals else None),
                "mean_test_other_unseen_exact_11": (float(np.mean(other_unseen_vals)) if other_unseen_vals else None),
                "mean_seen_minus_unseen": (float(np.mean(smu_vals)) if smu_vals else None),
            }

    overall_status = "completed" if all_completed else "in_progress_resumable"
    status_doc = {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "status": overall_status,
        "zero_leakage_certified": True,
        "loo_folds": folds_use,
        "per_model_summary": per_model_agg,
        "runs": run_logs,
    }
    atomic_write_json(out_dir / "v05_official_train_status.json", status_doc)
    term_p = hb_dir / "j11_v05_train.terminal.json"
    if all_completed and term_p.exists():
        term_p.unlink()
    print(f"[J11-TRAIN] status={overall_status}: {len(run_logs)} LOO runs across folds={folds_use}.", flush=True)
    return status_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="J11 V05 Feature Banks & Clean LOO Training")
    ap.add_argument("--mode", choices=["extract_features", "train_official"], required=True)
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--human-labels-path", type=Path, default=V3_ROOT / "labels/validated_labels_v3.json")
    ap.add_argument("--models", type=str, default="clip4cir,conesep")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    ap.add_argument("--loo-folds", type=str, default="")
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "extract_features":
        extract_features(Path(args.run_root), hb)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        folds = [f.strip() for f in args.loo_folds.split(",") if f.strip()] or None
        run_train_official(
            Path(args.run_root),
            Path(args.human_labels_path),
            models=models,
            seeds=seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            tau=args.tau,
            stop_after_epoch=args.stop_after_epoch,
            loo_folds=folds,
        )


if __name__ == "__main__":
    main()
