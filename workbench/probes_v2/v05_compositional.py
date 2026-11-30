#!/usr/bin/env python3
"""V05 Strict Seen-vs-Unseen Compositional Generalization + V04 Lightweight Learned Combiner.

Evaluates on the pre-registered Latin-square canonical FashionIQ split (`cohorts_v2.json["v05_split"]`):
  - ZERO image overlap across train / dev / test.
  - ZERO combination or sub-combination leakage between train and held-out unseen combinations.
  - 4 unseen test combinations matched in marginal color & style counts to 4 seen test combinations.

Runs with `--backbone clip4cir` (frozen pretrained OpenAI CLIP RN50x4) OR `--backbone conesep`
(frozen pretrained BLIP-2 EVA-ViT-g + pretrained Q-Former, strictly BEFORE FashionIQ fine-tuning!),
plus diagnostic zero-shot evaluation of the existing FashionIQ-finetuned checkpoint.

Fits 3 paired seeds (42, 43, 44) strictly on `train_single + train_combo` and compares:
  1. `pretrained_zero_shot`: frozen pretrained backbone (zero CIR training)
  2. `fiq_ckpt_zero_shot_diag`: existing FashionIQ-trained checkpoint (tagged exposed-to-FIQ-train!)
  3. `joint_mlp_combiner`: CLIP4Cir-style residual combiner trained on `train_single + train_combo`
  4. `atomic_mean`: same trained head queried atomically (ref, A) & (ref, B) combined via mean
  5. `atomic_min`: exact same atomic scores combined via min
  6. `atomic_softmin`: exact same atomic scores combined via normalized soft-min (tau selected on dev!)
  7. `v04_learned_score_combiner`: lightweight learned MLP combiner fit on exact same atomic scores
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.model_adapter import ModelHandle, _open_pil  # noqa: E402
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402
from workbench.probes_v2.test_logic_v2 import (  # noqa: E402
    compute_e08_any_all_and_4state,
    score_v04_aggregators,
)

FIQ_IMG_DIR = REPO_ROOT / "data/FashionIQ/images"


def _fiq_path(iid: str) -> str:
    p = FIQ_IMG_DIR / f"{iid}.png"
    return str(p) if p.is_file() else str(FIQ_IMG_DIR / f"{iid}.jpg")


def _cluster_boot_ci(vals: Sequence[float], groups: Sequence[str], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "n_groups": 0}
    by_g: Dict[str, List[float]] = defaultdict(list)
    for v, g in zip(vals, groups):
        by_g[str(g)].append(float(v))
    gkeys = sorted(by_g.keys())
    pt = float(np.mean(vals))
    if len(gkeys) < 2:
        return {"mean": pt, "ci_low": pt, "ci_high": pt, "n": len(vals), "n_groups": len(gkeys)}
    rng = np.random.default_rng(seed)
    gs = np.array([sum(by_g[k]) for k in gkeys], dtype=np.float64)
    gc = np.array([len(by_g[k]) for k in gkeys], dtype=np.float64)
    idx = rng.integers(0, len(gkeys), size=(n_boot, len(gkeys)))
    bm = gs[idx].sum(axis=1) / np.maximum(gc[idx].sum(axis=1), 1.0)
    return {"mean": pt, "ci_low": float(np.quantile(bm, 0.025)), "ci_high": float(np.quantile(bm, 0.975)), "n": len(vals), "n_groups": len(gkeys)}


class ResidualCombinerHead(nn.Module):
    """Exact CLIP4Cir-style residual combiner mapping (ref_emb, txt_emb) -> unit target_emb."""

    def __init__(self, dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.img_proj = nn.Linear(dim, hidden)
        self.txt_proj = nn.Linear(dim, hidden)
        self.comb = nn.Linear(hidden * 2, hidden)
        self.out = nn.Linear(hidden, dim)
        self.dyn = nn.Sequential(nn.Linear(hidden * 2, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)

    def forward(self, iv: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        ip = self.drop(F.relu(self.img_proj(iv)))
        tp = self.drop(F.relu(self.txt_proj(tv)))
        cat = torch.cat([ip, tp], dim=-1)
        res = self.out(self.drop(F.relu(self.comb(cat))))
        alpha = self.dyn(cat)
        comb = res + alpha * tv + (1.0 - alpha) * iv
        return F.normalize(comb, dim=-1)


class LightweightScoreCombiner(nn.Module):
    """V04 lightweight learned combiner operating ONLY on atomic clause scores [s_A, s_B] + symmetric stats."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, s_ab: torch.Tensor) -> torch.Tensor:
        # s_ab: [..., 2] -> features [s_A, s_B, min, max, |s_A - s_B|]
        sa = s_ab[..., 0:1]
        sb = s_ab[..., 1:2]
        mn = torch.minimum(sa, sb)
        mx = torch.maximum(sa, sb)
        df = torch.abs(sa - sb)
        feats = torch.cat([sa, sb, mn, mx, df], dim=-1)
        return self.net(feats).squeeze(-1)


@torch.no_grad()
def _extract_pretrained_features(
    backbone_key: str,
    unique_imgs: List[str],
    unique_texts: List[str],
    device: torch.device,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], str]:
    """Encode all V05 images and texts using strictly PRETRAINED (zero FashionIQ fine-tuning!) backbones."""
    if backbone_key == "clip4cir":
        import clip
        model, preprocess = clip.load("RN50x4", device=device, jit=False)
        model.eval()
        img_vecs = {}
        bs = 64
        for s in range(0, len(unique_imgs), bs):
            chunk = unique_imgs[s:s + bs]
            imgs = torch.stack([preprocess(_open_pil(_fiq_path(iid))) for iid in chunk]).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                f = F.normalize(model.encode_image(imgs).float(), dim=-1).cpu().numpy()
            for iid, v in zip(chunk, f):
                img_vecs[iid] = v
        txt_vecs = {}
        for s in range(0, len(unique_texts), 128):
            chunk = unique_texts[s:s + 128]
            toks = clip.tokenize(chunk, context_length=77, truncate=True).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                f = F.normalize(model.encode_text(toks).float(), dim=-1).cpu().numpy()
            for t, v in zip(chunk, f):
                txt_vecs[t] = v
        del model
        torch.cuda.empty_cache()
        return img_vecs, txt_vecs, "openai_clip_RN50x4_pretrained_zero_fiq_ft"

    elif backbone_key == "conesep":
        # Frozen pretrained BLIP-2 (EVA-ViT-g + pretrained Q-Former, ZERO FashionIQ fine-tuning!)
        tp_dir = str(REPO_ROOT / "workbench/third_party/ConeSep")
        if tp_dir not in sys.path:
            sys.path.insert(0, tp_dir)
        from workbench.benchmarks.trainers.train_ilearn import _patch_bert_root_path

        _patch_bert_root_path()
        from lavis.models import load_model_and_preprocess
        model, vis_proc, txt_proc = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device
        )
        img_vecs = {}
        bs = 32
        for s in range(0, len(unique_imgs), bs):
            chunk = unique_imgs[s:s + bs]
            imgs = torch.stack([vis_proc["eval"](_open_pil(_fiq_path(iid))) for iid in chunk]).to(device)
            out = model.extract_features({"image": imgs}, mode="image")
            # Mean-pool 32 Q-Former projected image tokens -> [B, 256] L2-normalized!
            f = F.normalize(out.image_embeds_proj.float().mean(dim=1), dim=-1).cpu().numpy()
            for iid, v in zip(chunk, f):
                img_vecs[iid] = v
        txt_vecs = {}
        for s in range(0, len(unique_texts), 64):
            chunk = unique_texts[s:s + 64]
            caps = [txt_proc["eval"](t) for t in chunk]
            out = model.extract_features({"text_input": caps}, mode="text")
            f = F.normalize(out.text_embeds_proj[:, 0, :].float(), dim=-1).cpu().numpy()
            for t, v in zip(chunk, f):
                txt_vecs[t] = v
        del model
        torch.cuda.empty_cache()
        return img_vecs, txt_vecs, "lavis_blip2_pretrain_evavitg_zero_fiq_ft"
    raise ValueError(backbone_key)


def _build_neg_slots(
    pos_id: str,
    cand_ids: Sequence[str],
    img_vecs: Dict[str, np.ndarray],
) -> Tuple[List[np.ndarray], List[bool]]:
    """Build 3 hard-negative vectors with a boolean mask masking duplicate/invalid slots."""
    seen = {pos_id}
    vecs: List[np.ndarray] = []
    mask: List[bool] = []
    for nid in cand_ids:
        if nid not in seen:
            seen.add(nid)
            vecs.append(img_vecs[nid])
            mask.append(True)
    while len(vecs) < 3:
        vecs.append(vecs[0] if vecs else img_vecs[pos_id])
        mask.append(False)
    return vecs[:3], mask[:3]


def _split_combo_head_cal(
    tr_combo: List[Dict[str, Any]],
    seed: int,
    cal_frac: float = 0.20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified split of train_combo into head-train (80%) and strictly held-out combiner-cal (20%)."""
    by_combo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in tr_combo:
        by_combo[e["combination_key"]].append(e)
    rng = random.Random(seed + 1000)
    head_eps: List[Dict[str, Any]] = []
    cal_eps: List[Dict[str, Any]] = []
    for ckey in sorted(by_combo.keys()):
        eps = list(by_combo[ckey])
        rng.shuffle(eps)
        n_cal = max(1, int(round(len(eps) * cal_frac))) if len(eps) >= 2 else 0
        if len(eps) - n_cal < 1:
            n_cal = max(0, len(eps) - 1)
        cal_eps.extend(eps[:n_cal])
        head_eps.extend(eps[n_cal:])
    head_pos = {e["pos_id"] for e in head_eps}
    cal_eps = [e for e in cal_eps if e["pos_id"] not in head_pos]
    assert len(cal_eps) > 0 and len(head_eps) > 0
    assert len({e["pos_id"] for e in head_eps} & {e["pos_id"] for e in cal_eps}) == 0
    return head_eps, cal_eps


def _fit_score_combiner(
    X_cal: torch.Tensor,
    X_dev_seen: torch.Tensor,
    device: torch.device,
    n_epochs: int = 200,
) -> Tuple[LightweightScoreCombiner, Dict[str, Any]]:
    """Train V04 LightweightScoreCombiner strictly on held-out calibration scores with dev_seen early stopping."""
    Y_cal = torch.full((X_cal.shape[0],), 3, dtype=torch.long, device=device)
    Y_dev = torch.full((X_dev_seen.shape[0],), 3, dtype=torch.long, device=device)
    lcomb = LightweightScoreCombiner().to(device)
    opt_c = torch.optim.AdamW(lcomb.parameters(), lr=1e-2, weight_decay=1e-3)
    best_score: Optional[Tuple[float, float]] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_ep = 0
    for ep_c in range(1, n_epochs + 1):
        lcomb.train()
        logits_c = lcomb(X_cal) / 0.1
        loss_c = F.cross_entropy(logits_c, Y_cal)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

        lcomb.eval()
        with torch.no_grad():
            dev_logits = lcomb(X_dev_seen) / 0.1
            dev_loss = float(F.cross_entropy(dev_logits, Y_dev).item())
            dev_acc = float((dev_logits.argmax(dim=-1) == 3).float().mean().item())
        sc_t = (dev_acc, -dev_loss)
        if best_score is None or sc_t > best_score:
            best_score = sc_t
            best_ep = ep_c
            best_state = {k: v.detach().cpu().clone() for k, v in lcomb.state_dict().items()}
    assert best_state is not None and best_score is not None
    lcomb.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    lcomb.eval()
    return lcomb, {
        "best_epoch": best_ep,
        "best_dev_seen_acc": best_score[0],
        "best_dev_seen_loss": -best_score[1],
        "n_cal_episodes": int(X_cal.shape[0]),
    }


def _eval_4state_episodes(
    episodes: List[Dict[str, Any]],
    score_fn,  # (episode) -> dict(sA, sB, sAB, sBA, optional sA_z, sB_z) each [4] for ["00", "10", "01", "11"]
    tau: float = 0.05,
    tau_z: float = 0.50,
    learned_comb: Optional[LightweightScoreCombiner] = None,
    learned_comb_z: Optional[LightweightScoreCombiner] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    st_ord = ["00", "10", "01", "11"]
    fs_recs_by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    hits_by_method: Dict[str, List[float]] = defaultdict(list)
    one_viol_by_method: Dict[str, List[float]] = defaultdict(list)
    by_combo: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    groups = []
    prim_first: List[float] = []
    prim_second: List[float] = []
    order_pick_agree: List[float] = []
    order_11_agree: List[float] = []

    for e in episodes:
        sc = score_fn(e)
        sA = np.asarray(sc["sA"], dtype=np.float64)
        sB = np.asarray(sc["sB"], dtype=np.float64)
        sAB = np.asarray(sc["sAB"], dtype=np.float64)
        sBA = np.asarray(sc["sBA"], dtype=np.float64)
        atomic = np.stack([sA, sB], axis=-1)
        aggs = score_v04_aggregators(atomic, tau=tau)

        pA_ok = st_ord[int(np.argmax(sA))][0] == "1"
        pB_ok = st_ord[int(np.argmax(sB))][1] == "1"
        pick_ab = st_ord[int(np.argmax(sAB))]
        pick_ba = st_ord[int(np.argmax(sBA))]
        prim_first.append(0.5 * ((1.0 if pick_ab[0] == "1" else 0.0) + (1.0 if pick_ba[1] == "1" else 0.0)))
        prim_second.append(0.5 * ((1.0 if pick_ab[1] == "1" else 0.0) + (1.0 if pick_ba[0] == "1" else 0.0)))
        order_pick_agree.append(1.0 if pick_ab == pick_ba else 0.0)
        order_11_agree.append(1.0 if (pick_ab == "11") == (pick_ba == "11") else 0.0)

        m_vecs: Dict[str, np.ndarray] = {
            "joint": sAB,
            "joint_BA": sBA,
            "atomic_mean": aggs["mean"],
            "atomic_min": aggs["min"],
            "atomic_softmin": aggs["soft_min"],
        }
        if learned_comb is not None and device is not None:
            with torch.no_grad():
                t_in = torch.from_numpy(atomic.astype(np.float32)).to(device)
                m_vecs["v04_learned_combiner"] = learned_comb(t_in).cpu().numpy().astype(np.float64)

        if "sA_z" in sc and "sB_z" in sc:
            atomic_z = np.stack([np.asarray(sc["sA_z"], dtype=np.float64), np.asarray(sc["sB_z"], dtype=np.float64)], axis=-1)
            aggs_z = score_v04_aggregators(atomic_z, tau=tau_z)
            m_vecs["atomic_z_mean"] = aggs_z["mean"]
            m_vecs["atomic_z_min"] = aggs_z["min"]
            m_vecs["atomic_z_softmin"] = aggs_z["soft_min"]
            if learned_comb_z is not None and device is not None:
                with torch.no_grad():
                    tz_in = torch.from_numpy(atomic_z.astype(np.float32)).to(device)
                    m_vecs["v04_z_learned_combiner"] = learned_comb_z(tz_in).cpu().numpy().astype(np.float64)

        ckey = e["combination_key"]
        groups.append(e["group_id"])
        for mn, vec in m_vecs.items():
            pick = st_ord[int(np.argmax(vec))]
            is11 = 1.0 if pick == "11" else 0.0
            is_1v = 1.0 if max(float(vec[1]), float(vec[2])) > float(vec[3]) + 1e-5 else 0.0
            hits_by_method[mn].append(is11)
            one_viol_by_method[mn].append(is_1v)
            by_combo[ckey][mn].append(is11)
            fs_recs_by_method[mn].append({"top1_A_ok": pA_ok, "top1_B_ok": pB_ok, "pick_AB": pick})

    out: Dict[str, Any] = {
        "n_episodes": len(episodes),
        "n_combinations": len(by_combo),
        "order_symmetry": {
            "p_sat_when_first": float(np.mean(prim_first)) if prim_first else 0.0,
            "p_sat_when_second": float(np.mean(prim_second)) if prim_second else 0.0,
            "directional_primacy_delta": (float(np.mean(prim_first)) - float(np.mean(prim_second))) if prim_first else 0.0,
            "order_pick_agreement_rate": float(np.mean(order_pick_agree)) if order_pick_agree else 0.0,
            "order_exact11_agreement_rate": float(np.mean(order_11_agree)) if order_11_agree else 0.0,
        },
        "methods": {},
    }
    for mn in hits_by_method.keys():
        st4 = compute_e08_any_all_and_4state([], fs_recs_by_method[mn])["four_state_on_D"]
        combo_means = {ck: float(np.mean(v[mn])) for ck, v in sorted(by_combo.items())}
        c_vals = list(combo_means.values())
        combo_spread = {
            "mean": float(np.mean(c_vals)) if c_vals else 0.0,
            "std": float(np.std(c_vals)) if c_vals else 0.0,
            "min": float(np.min(c_vals)) if c_vals else 0.0,
            "max": float(np.max(c_vals)) if c_vals else 0.0,
            "n_combinations": len(c_vals),
        }
        out["methods"][mn] = {
            "exact_11_macro_query": _cluster_boot_ci(hits_by_method[mn], groups),
            "exact_11_macro_combination": combo_spread["mean"],
            "exact_11_combo_spread": combo_spread,
            "by_combination_exact_11": combo_means,
            "one_viol_beats_11_rate": float(np.mean(one_viol_by_method[mn])),
            "four_state_on_D": st4,
            "per_episode_exact_11": hits_by_method[mn],
        }
    return out


def _tau_sensitivity_report(
    score_fn,
    dev_seen: List[Dict[str, Any]],
    dev_unseen: List[Dict[str, Any]],
    test_seen: List[Dict[str, Any]],
    test_unseen: List[Dict[str, Any]],
    taus_raw: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50),
    taus_z: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 1.00, 2.00),
) -> Dict[str, Any]:
    """Compare soft-min tau selected on dev_seen alone vs dev_seen + dev_unseen."""
    splits = {
        "dev_seen": dev_seen,
        "dev_unseen": dev_unseen,
        "dev_all": dev_seen + dev_unseen,
        "test_seen": test_seen,
        "test_unseen": test_unseen,
    }
    cached = {
        sp: [score_fn(e) for e in eps]
        for sp, eps in splits.items()
    }

    def _sweep(taus: Sequence[float], use_z: bool) -> Tuple[float, float, Dict[str, Any]]:
        ka, kb = ("sA_z", "sB_z") if use_z else ("sA", "sB")
        grid: Dict[str, Dict[str, float]] = {}
        best_seen_tau, best_seen_acc = float(taus[0]), -1.0
        best_all_tau, best_all_acc = float(taus[0]), -1.0
        for tau in taus:
            row: Dict[str, float] = {}
            for sp, sc_list in cached.items():
                hits = [
                    1.0 if int(np.argmax(score_v04_aggregators(np.stack([sc[ka], sc[kb]], axis=-1), tau=float(tau))["soft_min"])) == 3 else 0.0
                    for sc in sc_list
                ]
                row[f"{sp}_acc"] = float(np.mean(hits)) if hits else 0.0
            grid[str(tau)] = row
            if row["dev_seen_acc"] > best_seen_acc:
                best_seen_acc = row["dev_seen_acc"]
                best_seen_tau = float(tau)
            if row["dev_all_acc"] > best_all_acc:
                best_all_acc = row["dev_all_acc"]
                best_all_tau = float(tau)
        return best_seen_tau, best_all_tau, grid

    tau_seen, tau_all, raw_grid = _sweep(taus_raw, use_z=False)
    tau_z_seen, tau_z_all, z_grid = _sweep(taus_z, use_z=True)
    return {
        "tau_selected_dev_seen": tau_seen,
        "tau_selected_dev_seen_plus_unseen": tau_all,
        "tau_z_selected_dev_seen": tau_z_seen,
        "tau_z_selected_dev_seen_plus_unseen": tau_z_all,
        "diff_test_unseen_seen_only_vs_all": (
            raw_grid[str(tau_seen)]["test_unseen_acc"] - raw_grid[str(tau_all)]["test_unseen_acc"]
        ),
        "diff_z_test_unseen_seen_only_vs_all": (
            z_grid[str(tau_z_seen)]["test_unseen_acc"] - z_grid[str(tau_z_all)]["test_unseen_acc"]
        ),
        "raw_grid": raw_grid,
        "z_grid": z_grid,
    }


def run_v05_for_backbone(backbone_key: str, out_root: Path, seeds: Sequence[int] = (42, 43, 44)) -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = json.loads((out_root / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    v05 = coh["v05_split"]

    # Hard split-integrity assertions (zero seen omission, zero unseen combo leakage)
    assert set(v05["seen_test_keys"]).issubset(set(v05["train_combo_keys"])), (
        f"V05 seen_test_keys not subset of train_combo_keys: {set(v05['seen_test_keys']) - set(v05['train_combo_keys'])}"
    )
    assert len(set(v05["unseen_test_keys"]) & set(v05["train_combo_keys"])) == 0, (
        f"V05 unseen_test_keys leaked into train_combo_keys: {set(v05['unseen_test_keys']) & set(v05['train_combo_keys'])}"
    )

    # Collect ALL unique image IDs & texts across V05 splits
    img_set: set = set()
    txt_set: set = set()
    for e in v05["train_combo"]:
        img_set.update([e["ref_id"], e["pos_id"], e["neg_10"], e["neg_01"], e["neg_00"]])
        txt_set.update([e["text_A"], e["text_B"], e["text_AB"]])
    for e in v05["train_single"]:
        img_set.update([e["ref_id"], e["pos_id"], e["neg_id"]])
        txt_set.add(e["text"])
    for sk in ("dev_seen", "dev_unseen", "test_seen", "test_unseen"):
        for e in v05[sk]:
            img_set.add(e["ref_id"])
            img_set.update(e["pool_ids"])
            txt_set.update([e["text_A"], e["text_B"], e["text_AB"], e["text_BA"]])

    uniq_imgs = sorted(img_set)
    uniq_txts = sorted(txt_set)
    print(f"[V05-{backbone_key}] Encoding {len(uniq_imgs)} images & {len(uniq_txts)} texts with PRETRAINED frozen backbone...", flush=True)
    img_vecs, txt_vecs, backbone_provenance = _extract_pretrained_features(backbone_key, uniq_imgs, uniq_txts, device)
    dim = len(next(iter(img_vecs.values())))

    # Dev calibration gallery (strictly disjoint from train & test; per-episode pool_ids excluded when scoring dev)
    dev_cal_ids = sorted({x for e in v05["dev_seen"] + v05["dev_unseen"] for x in [e["ref_id"]] + e["pool_ids"]})
    dev_cal_id2i = {x: i for i, x in enumerate(dev_cal_ids)}
    dev_cal_vecs_np = np.stack([img_vecs[x] for x in dev_cal_ids], axis=0)
    dev_cal_vecs_t = torch.tensor(dev_cal_vecs_np, dtype=torch.float32, device=device)

    def _zscore_from_cal_np(q_vec: np.ndarray, cand_sc: np.ndarray, cal_mat: np.ndarray, excl_ids: Sequence[str]) -> np.ndarray:
        all_cal = cal_mat @ q_vec
        if excl_ids:
            excl_set = {dev_cal_id2i[x] for x in excl_ids if x in dev_cal_id2i}
            keep_mask = np.ones(len(dev_cal_ids), dtype=bool)
            for ei in excl_set:
                keep_mask[ei] = False
            cal_sc = all_cal[keep_mask]
        else:
            cal_sc = all_cal
        mu = float(cal_sc.mean())
        cal_std = max(float(cal_sc.std()), 1e-6)
        return (cand_sc - mu) / cal_std

    # 1. Pretrained frozen zero-shot baseline (0.5*ref + 0.5*txt cosine — ZERO CIR training!)
    def _pre_zs_score(e: Dict[str, Any]) -> Dict[str, np.ndarray]:
        rv = img_vecs[e["ref_id"]]
        pvecs = np.stack([img_vecs[e["states"][s]] for s in ("00", "10", "01", "11")], axis=0)
        res: Dict[str, np.ndarray] = {}
        excl = e["pool_ids"] if e.get("split", "").startswith("dev_") else ()
        for k, tk in [("sA", "text_A"), ("sB", "text_B"), ("sAB", "text_AB"), ("sBA", "text_BA")]:
            qv = 0.5 * rv + 0.5 * txt_vecs[e[tk]]
            qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
            res[k] = pvecs @ qv
            if k in ("sA", "sB"):
                res[f"{k}_z"] = _zscore_from_cal_np(qv, res[k], dev_cal_vecs_np, excl)
        return res

    pre_zs_seen = _eval_4state_episodes(v05["test_seen"], _pre_zs_score, tau=0.05, tau_z=0.50)
    pre_zs_unseen = _eval_4state_episodes(v05["test_unseen"], _pre_zs_score, tau=0.05, tau_z=0.50)

    # 2. Diagnostic zero-shot of existing FashionIQ-finetuned checkpoint (explicitly tagged exposed-to-FIQ-train!)
    print(f"[V05-{backbone_key}] Evaluating existing FashionIQ-trained `{backbone_key}` checkpoint (diagnostic only)...", flush=True)
    handle_ft = ModelHandle(backbone_key, "fashioniq", device)
    ft_test_eps = v05["test_seen"] + v05["test_unseen"]
    ft_uniq_p = sorted({x for e in ft_test_eps for x in e["pool_ids"]} | set(dev_cal_ids))
    ft_u2i = {x: i for i, x in enumerate(ft_uniq_p)}
    ft_g = handle_ft.encode_gallery([_fiq_path(x) for x in ft_uniq_p], bs=48, num_workers=6)
    ft_dev_cal_idx = np.array([ft_u2i[x] for x in dev_cal_ids], dtype=np.int64)
    ft_rp = [_fiq_path(e["ref_id"]) for e in ft_test_eps]
    ft_sA = handle_ft.score_matrix(handle_ft.encode_queries(ft_rp, [e["text_A"] for e in ft_test_eps], bs=48, num_workers=6), ft_g)
    ft_sB = handle_ft.score_matrix(handle_ft.encode_queries(ft_rp, [e["text_B"] for e in ft_test_eps], bs=48, num_workers=6), ft_g)
    ft_sAB = handle_ft.score_matrix(handle_ft.encode_queries(ft_rp, [e["text_AB"] for e in ft_test_eps], bs=48, num_workers=6), ft_g)
    ft_sBA = handle_ft.score_matrix(handle_ft.encode_queries(ft_rp, [e["text_BA"] for e in ft_test_eps], bs=48, num_workers=6), ft_g)
    ep2ft = {e["episode_id"]: i for i, e in enumerate(ft_test_eps)}

    def _ft_score(e: Dict[str, Any]) -> Dict[str, np.ndarray]:
        i = ep2ft[e["episode_id"]]
        loc = [ft_u2i[e["states"][s]] for s in ("00", "10", "01", "11")]
        sA_loc = ft_sA[i, loc].astype(np.float64)
        sB_loc = ft_sB[i, loc].astype(np.float64)
        mu_a = float(ft_sA[i, ft_dev_cal_idx].mean())
        sd_a = max(float(ft_sA[i, ft_dev_cal_idx].std()), 1e-6)
        mu_b = float(ft_sB[i, ft_dev_cal_idx].mean())
        sd_b = max(float(ft_sB[i, ft_dev_cal_idx].std()), 1e-6)
        return {
            "sA": sA_loc,
            "sB": sB_loc,
            "sAB": ft_sAB[i, loc],
            "sBA": ft_sBA[i, loc],
            "sA_z": (sA_loc - mu_a) / sd_a,
            "sB_z": (sB_loc - mu_b) / sd_b,
        }

    ft_zs_seen = _eval_4state_episodes(v05["test_seen"], _ft_score, tau=0.05, tau_z=0.50)
    ft_zs_unseen = _eval_4state_episodes(v05["test_unseen"], _ft_score, tau=0.05, tau_z=0.50)
    del handle_ft, ft_g
    torch.cuda.empty_cache()

    # 3. Train ResidualCombinerHead + V04 LightweightScoreCombiner across 3 paired seeds strictly on V05 train!
    tr_combo = v05["train_combo"]
    tr_single = v05["train_single"]

    seed_results: Dict[str, Any] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # Hold out 20% of train_combo episodes strictly from head training as combiner calibration fold!
        tr_combo_head, tr_combo_cal = _split_combo_head_cal(tr_combo, seed=seed, cal_frac=0.20)

        # Training tuples: (ref_v, txt_v, pos_v, pos_id, hard_negs [3, D], hard_neg_mask [3])
        tr_rows = []
        for e in tr_combo_head:
            n_ab, m_ab = _build_neg_slots(e["pos_id"], [e["neg_10"], e["neg_01"], e["neg_00"]], img_vecs)
            tr_rows.append((img_vecs[e["ref_id"]], txt_vecs[e["text_AB"]], img_vecs[e["pos_id"]], e["pos_id"], n_ab, m_ab))
            # Atomic single clauses from seen combos (only 2 distinct hard negatives -> slot 2 masked!)
            n_a, m_a = _build_neg_slots(e["pos_id"], [e["neg_01"], e["neg_00"]], img_vecs)
            tr_rows.append((img_vecs[e["ref_id"]], txt_vecs[e["text_A"]], img_vecs[e["pos_id"]], e["pos_id"], n_a, m_a))
            n_b, m_b = _build_neg_slots(e["pos_id"], [e["neg_10"], e["neg_00"]], img_vecs)
            tr_rows.append((img_vecs[e["ref_id"]], txt_vecs[e["text_B"]], img_vecs[e["pos_id"]], e["pos_id"], n_b, m_b))
        for e in tr_single:
            n_s, m_s = _build_neg_slots(e["pos_id"], [e["neg_id"], e["ref_id"]], img_vecs)
            tr_rows.append((img_vecs[e["ref_id"]], txt_vecs[e["text"]], img_vecs[e["pos_id"]], e["pos_id"], n_s, m_s))

        uniq_pids = sorted({x[3] for x in tr_rows})
        pid_to_int = {p: i for i, p in enumerate(uniq_pids)}
        R_tr = torch.tensor(np.stack([x[0] for x in tr_rows]), dtype=torch.float32, device=device)
        T_tr = torch.tensor(np.stack([x[1] for x in tr_rows]), dtype=torch.float32, device=device)
        P_tr = torch.tensor(np.stack([x[2] for x in tr_rows]), dtype=torch.float32, device=device)
        P_id_tr = torch.tensor([pid_to_int[x[3]] for x in tr_rows], dtype=torch.long, device=device)
        N_tr = torch.tensor(np.stack([np.stack(x[4]) for x in tr_rows]), dtype=torch.float32, device=device)  # [M, 3, D]
        N_mask_tr = torch.tensor(np.stack([np.array(x[5], dtype=bool) for x in tr_rows]), dtype=torch.bool, device=device)  # [M, 3]

        head = ResidualCombinerHead(dim=dim, hidden=512, dropout=0.2).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
        temp = 0.07
        bs_tr = 128
        best_dev = -1.0
        best_state = None

        @torch.no_grad()
        def _head_score(e: Dict[str, Any], mod: ResidualCombinerHead) -> Dict[str, np.ndarray]:
            mod.eval()
            rv = torch.tensor(img_vecs[e["ref_id"]], dtype=torch.float32, device=device).unsqueeze(0).expand(4, -1)
            tvs = torch.tensor(np.stack([txt_vecs[e[k]] for k in ("text_A", "text_B", "text_AB", "text_BA")]), dtype=torch.float32, device=device)
            qvs = mod(rv, tvs)  # [4, D]
            pvs = torch.tensor(np.stack([img_vecs[e["states"][s]] for s in ("00", "10", "01", "11")]), dtype=torch.float32, device=device)
            sm = (qvs @ pvs.T).cpu().numpy()
            # Dev-calibrated z-score for atomic queries sA (idx 0) and sB (idx 1)
            cal_sc = (qvs[:2] @ dev_cal_vecs_t.T).cpu().numpy()  # [2, N_dev_cal]
            if e.get("split", "").startswith("dev_"):
                excl_set = {dev_cal_id2i[x] for x in e["pool_ids"] if x in dev_cal_id2i}
                keep_mask = np.ones(len(dev_cal_ids), dtype=bool)
                for ei in excl_set:
                    keep_mask[ei] = False
                cal_sub = cal_sc[:, keep_mask]
            else:
                cal_sub = cal_sc
            mu = cal_sub.mean(axis=1, keepdims=True)
            cal_std = np.maximum(cal_sub.std(axis=1, keepdims=True), 1e-6)
            sA_z = (sm[0] - mu[0, 0]) / cal_std[0, 0]
            sB_z = (sm[1] - mu[1, 0]) / cal_std[1, 0]
            return {"sA": sm[0], "sB": sm[1], "sAB": sm[2], "sBA": sm[3], "sA_z": sA_z, "sB_z": sB_z}

        n_tr = len(tr_rows)
        for ep in range(25):
            head.train()
            perm = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, bs_tr):
                idx = perm[s:s + bs_tr]
                q = head(R_tr[idx], T_tr[idx])  # [B, D]
                p = P_tr[idx]
                negs = N_tr[idx]  # [B, 3, D]
                n_mask = N_mask_tr[idx]  # [B, 3]
                pid_b = P_id_tr[idx]  # [B]
                eye = torch.eye(len(idx), dtype=torch.bool, device=device)
                fn_mask = (pid_b.unsqueeze(1) == pid_b.unsqueeze(0)) & (~eye)
                # In-batch logits (false negatives masked to -1e9) + explicit hard-negative logits (duplicate slots masked to -1e9)
                l_ib = ((q @ p.T) / temp).masked_fill(fn_mask, -1e9)
                l_hn = (torch.einsum("bd,bkd->bk", q, negs) / temp).masked_fill(~n_mask, -1e9)
                logits = torch.cat([l_ib, l_hn], dim=1)
                loss = F.cross_entropy(logits, torch.arange(len(idx), device=device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            # Model selection strictly on dev_seen (NEVER touching test_unseen!)
            dev_ev = _eval_4state_episodes(v05["dev_seen"], lambda e: _head_score(e, head), tau=0.05, tau_z=0.50)
            d_acc = dev_ev["methods"]["joint"]["exact_11_macro_query"]["mean"]
            if d_acc >= best_dev:
                best_dev = d_acc
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        assert best_state is not None
        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        head.eval()

        # Select soft-min tau strictly on dev_seen alone AND log tau sensitivity vs dev_seen + dev_unseen!
        tau_sens = _tau_sensitivity_report(
            lambda e: _head_score(e, head),
            v05["dev_seen"],
            v05["dev_unseen"],
            v05["test_seen"],
            v05["test_unseen"],
        )
        best_tau = tau_sens["tau_selected_dev_seen"]
        best_tau_z = tau_sens["tau_z_selected_dev_seen"]

        # Train V04 LightweightScoreCombiner strictly on held-out-from-head calibration fold (tr_combo_cal)
        # with early stopping validated strictly on dev_seen!
        with torch.no_grad():
            sc_cal_raw, sc_cal_z = [], []
            for e in tr_combo_cal:
                rv = torch.tensor(img_vecs[e["ref_id"]], dtype=torch.float32, device=device).unsqueeze(0).expand(2, -1)
                tvs = torch.tensor(np.stack([txt_vecs[e["text_A"]], txt_vecs[e["text_B"]]]), dtype=torch.float32, device=device)
                qab = head(rv, tvs)  # [2, D]
                p4 = torch.tensor(np.stack([img_vecs[e["neg_00"]], img_vecs[e["neg_10"]], img_vecs[e["neg_01"]], img_vecs[e["pos_id"]]]), dtype=torch.float32, device=device)
                sc42 = (p4 @ qab.T)  # [4, 2]
                sc_cal_raw.append(sc42)
                cal_sc = (qab @ dev_cal_vecs_t.T)  # [2, N_dev_cal]
                mu = cal_sc.mean(dim=1, keepdim=True).T  # [1, 2]
                cal_std = cal_sc.std(dim=1, keepdim=True).T.clamp_min(1e-6)  # [1, 2]
                sc_cal_z.append((sc42 - mu) / cal_std)
            X_cal_raw = torch.stack(sc_cal_raw, dim=0)  # [N_cal, 4, 2]
            X_cal_z = torch.stack(sc_cal_z, dim=0)  # [N_cal, 4, 2]

            dev_raw_list, dev_z_list = [], []
            for e in v05["dev_seen"]:
                sc_d = _head_score(e, head)
                dev_raw_list.append(np.stack([sc_d["sA"], sc_d["sB"]], axis=-1))
                dev_z_list.append(np.stack([sc_d["sA_z"], sc_d["sB_z"]], axis=-1))
            X_dev_raw = torch.tensor(np.stack(dev_raw_list, axis=0), dtype=torch.float32, device=device)
            X_dev_z = torch.tensor(np.stack(dev_z_list, axis=0), dtype=torch.float32, device=device)

        lcomb, lcomb_info = _fit_score_combiner(X_cal_raw, X_dev_raw, device=device, n_epochs=200)
        lcomb_z, lcomb_z_info = _fit_score_combiner(X_cal_z, X_dev_z, device=device, n_epochs=200)

        # Evaluate on test_seen & test_unseen!
        ev_seen = _eval_4state_episodes(
            v05["test_seen"], lambda e: _head_score(e, head),
            tau=best_tau, tau_z=best_tau_z, learned_comb=lcomb, learned_comb_z=lcomb_z, device=device,
        )
        ev_unseen = _eval_4state_episodes(
            v05["test_unseen"], lambda e: _head_score(e, head),
            tau=best_tau, tau_z=best_tau_z, learned_comb=lcomb, learned_comb_z=lcomb_z, device=device,
        )

        # Compute within-method (seen - unseen) gaps AND paired method deltas on test_unseen!
        gaps = {}
        for mn in ev_seen["methods"].keys():
            s_m = ev_seen["methods"][mn]["exact_11_macro_query"]["mean"]
            u_m = ev_unseen["methods"][mn]["exact_11_macro_query"]["mean"]
            s_c = ev_seen["methods"][mn]["exact_11_macro_combination"]
            u_c = ev_unseen["methods"][mn]["exact_11_macro_combination"]
            gaps[mn] = {
                "seen_macro_query": s_m,
                "unseen_macro_query": u_m,
                "seen_minus_unseen_query": s_m - u_m,
                "seen_macro_combo": s_c,
                "unseen_macro_combo": u_c,
                "seen_minus_unseen_combo": s_c - u_c,
            }

        u_groups = [e["group_id"] for e in v05["test_unseen"]]
        paired_on_unseen = {}
        for m_a, m_b in [
            ("atomic_min", "atomic_mean"),
            ("atomic_softmin", "atomic_mean"),
            ("atomic_min", "joint"),
            ("v04_learned_combiner", "joint"),
            ("v04_learned_combiner", "atomic_mean"),
            ("atomic_z_min", "atomic_z_mean"),
            ("atomic_z_softmin", "atomic_z_mean"),
            ("atomic_z_min", "joint"),
            ("v04_z_learned_combiner", "joint"),
            ("v04_z_learned_combiner", "atomic_z_mean"),
        ]:
            diffs = [
                a - b
                for a, b in zip(
                    ev_unseen["methods"][m_a]["per_episode_exact_11"],
                    ev_unseen["methods"][m_b]["per_episode_exact_11"],
                )
            ]
            paired_on_unseen[f"{m_a}_minus_{m_b}"] = _cluster_boot_ci(diffs, u_groups)

        # Strip verbose per-episode arrays before persisting
        for ev_d in (ev_seen, ev_unseen):
            for mn in ev_d["methods"]:
                ev_d["methods"][mn].pop("per_episode_exact_11", None)

        seed_results[str(seed)] = {
            "seed": int(seed),
            "n_train_combo_head": len(tr_combo_head),
            "n_train_combo_cal_heldout": len(tr_combo_cal),
            "n_head_train_rows": len(tr_rows),
            "best_dev_seen_acc": best_dev,
            "tau_dev": best_tau,
            "tau_z_dev": best_tau_z,
            "tau_sensitivity": tau_sens,
            "v04_combiner_fit": lcomb_info,
            "v04_z_combiner_fit": lcomb_z_info,
            "test_seen": ev_seen,
            "test_unseen": ev_unseen,
            "seen_minus_unseen_gaps": gaps,
            "paired_method_deltas_on_unseen": paired_on_unseen,
        }
        print(
            f"  [V05-{backbone_key} seed={seed}] "
            f"joint seen={gaps['joint']['seen_macro_query']:.3f}/unseen={gaps['joint']['unseen_macro_query']:.3f} | "
            f"jointBA unseen={gaps['joint_BA']['unseen_macro_query']:.3f} | "
            f"mean unseen={gaps['atomic_mean']['unseen_macro_query']:.3f} | "
            f"min unseen={gaps['atomic_min']['unseen_macro_query']:.3f} | "
            f"z_min unseen={gaps['atomic_z_min']['unseen_macro_query']:.3f} | "
            f"v04_comb unseen={gaps['v04_learned_combiner']['unseen_macro_query']:.3f}",
            flush=True,
        )

    # Multi-seed aggregate summary (mean +- std across 3 seeds!)
    agg_3seed: Dict[str, Any] = {}
    agg_methods = (
        "joint", "joint_BA",
        "atomic_mean", "atomic_min", "atomic_softmin", "v04_learned_combiner",
        "atomic_z_mean", "atomic_z_min", "atomic_z_softmin", "v04_z_learned_combiner",
    )
    for mn in agg_methods:
        s_vals = [seed_results[str(seed)]["seen_minus_unseen_gaps"][mn]["seen_macro_query"] for seed in seeds]
        u_vals = [seed_results[str(seed)]["seen_minus_unseen_gaps"][mn]["unseen_macro_query"] for seed in seeds]
        g_vals = [seed_results[str(seed)]["seen_minus_unseen_gaps"][mn]["seen_minus_unseen_query"] for seed in seeds]
        ov_vals = [seed_results[str(seed)]["test_unseen"]["methods"][mn]["one_viol_beats_11_rate"] for seed in seeds]
        agg_3seed[mn] = {
            "seen_mean": float(np.mean(s_vals)),
            "seen_std": float(np.std(s_vals)),
            "unseen_mean": float(np.mean(u_vals)),
            "unseen_std": float(np.std(u_vals)),
            "seen_minus_unseen_mean": float(np.mean(g_vals)),
            "seen_minus_unseen_std": float(np.std(g_vals)),
            "unseen_one_viol_beats_11_mean": float(np.mean(ov_vals)),
        }

    # Strip verbose arrays from zero-shot dicts too
    for ev_d in (pre_zs_seen, pre_zs_unseen, ft_zs_seen, ft_zs_unseen):
        for mn in ev_d["methods"]:
            ev_d["methods"][mn].pop("per_episode_exact_11", None)

    out_dir = out_root / "v05_compositional"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "suite": "V05_compositional_and_V04_learned_combiner",
        "code_version": V2_CODE_VERSION,
        "backbone_key": backbone_key,
        "backbone_provenance": backbone_provenance,
        "unseen_scope_disclosure": "Unseen means strictly zero supervised CIR exposure (0% image overlap, 0% canonical combo or sub-combo overlap in V05 train); web pretraining exposure of CLIP/BLIP-2 is unknown.",
        "split_leakage_audit": v05["leakage_audit"],
        "atomic_train_support": v05["atomic_train_support"],
        "seeds": list(seeds),
        "pretrained_zero_shot": {"test_seen": pre_zs_seen, "test_unseen": pre_zs_unseen},
        "fiq_finetuned_ckpt_zero_shot_diagnostic": {"test_seen": ft_zs_seen, "test_unseen": ft_zs_unseen},
        "trained_3seed_aggregate": agg_3seed,
        "by_seed": seed_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = out_dir / f"v05_{backbone_key}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[V05-{backbone_key} DONE] Wrote {out_p} in {res['elapsed_sec']}s", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, required=True, choices=["clip4cir", "conesep"])
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    args = parser.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_v05_for_backbone(args.backbone, args.out_dir, seeds=seeds)


if __name__ == "__main__":
    main()
