#!/usr/bin/env python3
"""E18 / V08 Zero-Leakage Blind Human Audit Pack + Two-Stage Multi-Rater Scorer.

STRICT ANTI-LEAKAGE GUARANTEE:
  - `blind_release/` contains ONLY:
      - `blind_release/README_ANNOTATOR.md` (rubric & instructions, zero GT/model mention)
      - `blind_release/rating_sheet_template.csv` (opaque `item_id` AUD-0001.., `cand_labels` A/B/C.., blank rater columns)
      - `blind_release/sheets/AUD-XXXX.jpg` (Reference + Instruction + permuted Candidate A/B/C..;
        ZERO 'GT Positive', ZERO 'Retrieved #1', ZERO model name, ZERO stratum/hit/miss strings!)
      - Duplicate images appearing in both GT and model top-k appear AT MOST ONCE per sheet!
  - `sealed_admin/` is strictly separated and contains:
      - `sealed_admin/unblind_key.json` (opaque ID -> true query_id, dataset, stratum,
        is_probability_sample, sampling_weight, cluster_id, candidate letter -> image_id & provenance)
      - `sealed_admin/v08_status.json` (starts strictly as `awaiting_human` — NEVER fabricates human ratings!)

TWO-STAGE SCORER (`score` subcommand):
  - Stage 1 (Blind): validates rater_id, blocks duplicate (item_id, rater_id), computes pre-adjudication
    inter-rater agreement (raw % + symmetric pairwise mean Cohen's kappa across all unique rater pairs),
    resolves order-invariant consensus across `primary_judgment_label`, `best_valid_letter`,
    `all_valid_letters`, and `instruction_ambiguous_or_unanswerable`, leaving ties strictly `unresolved`.
  - Stage 2 (Unblind): joins locked labels & candidate letters with `sealed_admin/unblind_key.json`
    (checking `gt_letters`), computes separate per-dataset (`edir`, `pinpoint`, `fashioniq`) stratified
    Horvitz-Thompson weighted prevalence with dynamic nonresponse adjustment (`w_adj = N_st / n_rated_in_st`)
    and stratified-cluster bootstrap 95% CI, keeping probability sample strictly separate from case-study items!
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import BENCH_RUNS, SPLIT_TAG  # noqa: E402
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402

EDIR_DIR = REPO_ROOT / "data/EDIR"
EDIR_SPLIT = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR = REPO_ROOT / "data/PinPoint"
PP_SPLIT = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR = REPO_ROOT / "data/FashionIQ"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _fiq_path(iid: str) -> str:
    p = FIQ_DIR / "images" / f"{iid}.png"
    return str(p) if p.is_file() else str(FIQ_DIR / "images" / f"{iid}.jpg")


def _load_fiq_clip_top2_distractors(
    out_root: Path,
    fiq_pool: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Return top-2 frozen CLIP nearest-neighbor distractors per FashionIQ query (within category val gallery)."""
    arb_dir = out_root / "arbiter_clip/fashioniq"
    if not (arb_dir / "corpus_emb.npy").is_file():
        arb_dir = V2_PROBE_ROOT / "arbiter_clip/fashioniq"
    if not (
        (arb_dir / "corpus_emb.npy").is_file()
        and (arb_dir / "corpus_ids.json").is_file()
        and (arb_dir / "val_text_emb.npy").is_file()
        and (arb_dir / "val_query_ids.json").is_file()
    ):
        return {}

    c_emb = np.load(arb_dir / "corpus_emb.npy").astype(np.float32)
    c_ids = json.loads((arb_dir / "corpus_ids.json").read_text(encoding="utf-8"))
    c2i = {c: i for i, c in enumerate(c_ids)}
    t_emb = np.load(arb_dir / "val_text_emb.npy").astype(np.float32)
    vq_ids = json.loads((arb_dir / "val_query_ids.json").read_text(encoding="utf-8"))
    vq2i = {str(q): i for i, q in enumerate(vq_ids)}

    cat_gal_ids: Dict[str, List[str]] = {}
    cat_gal_emb: Dict[str, np.ndarray] = {}
    for cat in ("dress", "shirt", "toptee"):
        sp_p = FIQ_DIR / f"image_splits/split.{cat}.val.json"
        if sp_p.is_file():
            ids_c = [cid for cid in json.loads(sp_p.read_text(encoding="utf-8")) if cid in c2i]
        else:
            ids_c = list(c_ids)
        cat_gal_ids[cat] = ids_c
        cat_gal_emb[cat] = c_emb[[c2i[cid] for cid in ids_c]]

    top2_by_qid: Dict[str, List[str]] = {}
    for r in fiq_pool:
        qid = str(r["query_id"])
        cat = r["category"]
        ref_id = r["ref_id"]
        if ref_id not in c2i or qid not in vq2i or cat not in cat_gal_ids:
            continue
        q_vec = 0.5 * c_emb[c2i[ref_id]] + 0.5 * t_emb[vq2i[qid]]
        norm = float(np.linalg.norm(q_vec))
        if norm > 1e-8:
            q_vec = q_vec / norm
        sims = cat_gal_emb[cat] @ q_vec
        ord_idx = np.argsort(-sims, kind="stable")
        excl = {ref_id, r.get("pos_id"), r.get("neg_verified")}
        picks: List[str] = []
        ids_c = cat_gal_ids[cat]
        for idx in ord_idx:
            cid = ids_c[int(idx)]
            if cid not in excl:
                picks.append(cid)
                if len(picks) >= 2:
                    break
        top2_by_qid[qid] = picks
    return top2_by_qid


def _render_blind_sheet(
    out_jpg: Path,
    item_id: str,
    ref_path: str,
    instruction: str,
    cand_letter_paths: List[Tuple[str, str]],
) -> None:
    """Render a completely blind contact sheet: Reference + Instruction + Candidate A/B/C... ONLY."""
    tile = 256
    pad = 14
    header_h = 84
    n_tiles = 1 + len(cand_letter_paths)
    cols = 4 if len(cand_letter_paths) > 4 else n_tiles
    rows = (n_tiles + cols - 1) // cols
    W = cols * tile + (cols + 1) * pad
    H = header_h + rows * (tile + 28) + pad
    canvas = PIL.Image.new("RGB", (W, H), (248, 248, 248))
    draw = PIL.ImageDraw.Draw(canvas)

    # Wrap instruction cleanly (NO GT / model / stratum text anywhere!)
    txt_clean = f"Item {item_id} | Instruction: {instruction}"
    lines = []
    cur = ""
    for w in txt_clean.split():
        if len(cur) + len(w) + 1 > max(60, W // 7):
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    for li, ln in enumerate(lines[:3]):
        draw.text((pad, 10 + li * 22), ln, fill=(20, 20, 20))

    tiles_spec = [("Reference", ref_path)] + [(f"Candidate {ltr}", p) for ltr, p in cand_letter_paths]
    for idx, (label, path) in enumerate(tiles_spec):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile + pad)
        y0 = header_h + r * (tile + 28)
        draw.text((x0 + 4, y0), label, fill=(30, 30, 120) if idx == 0 else (30, 30, 30))
        try:
            with PIL.Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((tile, tile))
                bg = PIL.Image.new("RGB", (tile, tile), (235, 235, 235))
                bg.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
                canvas.paste(bg, (x0, y0 + 20))
        except Exception:
            draw.rectangle([x0, y0 + 20, x0 + tile, y0 + 20 + tile], outline=(180, 50, 50))
            draw.text((x0 + 10, y0 + 110), "Image unavailable", fill=(180, 50, 50))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=88)


def build_e18_v2_pack(out_root: Path, seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.time()
    coh = json.loads((out_root / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))

    e18_root = out_root / "e18_v2_blind_audit"
    blind_dir = e18_root / "blind_release"
    sealed_dir = e18_root / "sealed_admin"
    sheets_dir = blind_dir / "sheets"
    blind_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    edir_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")
    pp_corp_map = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_full.jsonl")}
    ed_corp_map = {r["image_id"]: str(EDIR_DIR / r["image_rel"]) for r in _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")}

    # Load representative official top-10 predictions (conesep & clip4cir) to cover top-10 claims without leaking model/rank!
    def _load_preds(ds: str, run_id: str) -> Dict[str, List[str]]:
        p = BENCH_RUNS / ds / SPLIT_TAG / run_id / "test_predictions_top50.json"
        if not p.is_file():
            return {}
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw.get("predictions", raw) if isinstance(raw, dict) else raw
        if isinstance(rows, dict):
            return {str(k): (v.get("top_ids", v) if isinstance(v, dict) else v) for k, v in rows.items()}
        return {str(x["query_id"]): x.get("top_ids", x.get("ranked_ids", [])) for x in rows}

    ed_pred_b = _load_preds("edir", "conesep_blip2")
    ed_pred_c = _load_preds("edir", "clip4cir_rn50x4")
    pp_pred_b = _load_preds("pinpoint", "conesep_blip2")
    pp_pred_c = _load_preds("pinpoint", "clip4cir_rn50x4")

    raw_items: List[Dict[str, Any]] = []

    # --- PART 1: Stratified Probability Sample (for unbiased Horvitz-Thompson benchmark noise prevalence!) ---
    # Stratum 1a & 1b: EDIR hits & misses (random sample from ALL 1,003 test queries!)
    ed_hits = [r for r in edir_te if ed_pred_b.get(str(r["query_id"]), [""])[0] in set(r["positive_ids"])]
    ed_miss = [r for r in edir_te if ed_pred_b.get(str(r["query_id"]), [""])[0] not in set(r["positive_ids"])]
    rng.shuffle(ed_hits); rng.shuffle(ed_miss)
    for st_lbl, pool, n_take in [("edir_prob_hit", ed_hits, 20), ("edir_prob_miss", ed_miss, 30)]:
        N_st = len(pool)
        w_ht = N_st / max(n_take, 1)
        for r in pool[:n_take]:
            qid = str(r["query_id"])
            # Deduplicated candidate union: GT pos + conesep top-3 + clip4cir top-2 + explicit neg[0]
            cands = []
            for cid in list(r["positive_ids"][:1]) + list(ed_pred_b.get(qid, [])[:3]) + list(ed_pred_c.get(qid, [])[:2]) + list(r["negative_ids"][:1]):
                if cid in ed_corp_map and cid not in cands:
                    cands.append(cid)
            raw_items.append({
                "source_dataset": "edir",
                "source_query_id": qid,
                "stratum": st_lbl,
                "is_probability_sample": True,
                "stratum_population_N": N_st,
                "sampling_weight": round(w_ht, 4),
                "cluster_id": r["metadata"]["stem_base"],
                "ref_id": r["ref_id"],
                "ref_path": str(EDIR_DIR / r["ref_image_rel"]),
                "instruction": r["text"],
                "cand_ids": cands[:6],
                "cand_paths": [ed_corp_map[c] for c in cands[:6]],
                "gt_pos_ids": list(r["positive_ids"]),
                "task_type": "general_relevance_and_alt_valid",
            })

    # Stratum 2a & 2b: PinPoint hits & misses (covering ALL conesep[:10] + GT up to 12 deduplicated!)
    pp_hits = [r for r in pp_te if any(x in set(r["positive_ids"]) for x in pp_pred_b.get(str(r["query_id"]), [])[:10])]
    pp_miss = [r for r in pp_te if not any(x in set(r["positive_ids"]) for x in pp_pred_b.get(str(r["query_id"]), [])[:10])]
    rng.shuffle(pp_hits); rng.shuffle(pp_miss)
    for st_lbl, pool, n_take in [("pp_prob_hit10", pp_hits, 20), ("pp_prob_miss10", pp_miss, 30)]:
        N_st = len(pool)
        w_ht = N_st / max(n_take, 1)
        for r in pool[:n_take]:
            qid = str(r["query_id"])
            cands = []
            for cid in (
                list(r["positive_ids"][:1])
                + list(pp_pred_b.get(qid, [])[:10])
                + list(r["positive_ids"][1:2])
                + list(pp_pred_c.get(qid, [])[:2])
            ):
                if cid in pp_corp_map and cid not in cands:
                    cands.append(cid)
            raw_items.append({
                "source_dataset": "pinpoint",
                "source_query_id": qid,
                "stratum": st_lbl,
                "is_probability_sample": True,
                "stratum_population_N": N_st,
                "sampling_weight": round(w_ht, 4),
                "cluster_id": r["ref_id"],
                "ref_id": r["ref_id"],
                "ref_path": str(PP_DIR / r["ref_image_rel"]),
                "instruction": r["text"],
                "cand_ids": cands[:12],
                "cand_paths": [pp_corp_map[c] for c in cands[:12]],
                "gt_pos_ids": list(r["positive_ids"]),
                "task_type": "general_relevance_and_alt_valid",
            })

    # Stratum 3: FashionIQ probability sample (from E05 test verified-neg pool + top-2 model/CLIP distractors!)
    fiq_pool = [r for r in coh["e05_fiq_test"] if r["neg_verified"] is not None]
    rng.shuffle(fiq_pool)
    n_fiq_prob = min(30, len(fiq_pool))
    N_fiq = len(fiq_pool)
    w_fiq = N_fiq / max(n_fiq_prob, 1)
    fiq_pred_b = _load_preds("fashioniq", "conesep_blip2")
    fiq_clip_top2 = {} if fiq_pred_b else _load_fiq_clip_top2_distractors(out_root, fiq_pool[:n_fiq_prob])
    for r in fiq_pool[:n_fiq_prob]:
        qid = str(r["query_id"])
        if fiq_pred_b.get(qid):
            ret_dist = [
                cid for cid in fiq_pred_b[qid]
                if cid not in {r["ref_id"], r["pos_id"], r["neg_verified"]}
            ][:2]
        else:
            ret_dist = fiq_clip_top2.get(qid, [])
        cands = []
        for cid in [r["pos_id"], r["neg_verified"]] + ret_dist + [r["neg_unjudged_first_other"]]:
            if cid and cid not in cands:
                cands.append(cid)
        raw_items.append({
            "source_dataset": "fashioniq",
            "source_query_id": r["query_id"],
            "stratum": "fiq_prob_sample",
            "is_probability_sample": True,
            "stratum_population_N": N_fiq,
            "sampling_weight": round(w_fiq, 4),
            "cluster_id": r["group_id"],
            "ref_id": r["ref_id"],
            "ref_path": _fiq_path(r["ref_id"]),
            "instruction": r["text"],
            "cand_ids": cands[:5],
            "cand_paths": [_fiq_path(c) for c in cands[:5]],
            "gt_pos_ids": [r["pos_id"]],
            "task_type": "general_relevance_and_alt_valid",
        })

    # --- PART 2: Case-Study Verification Items (EXPLICITLY separated from probability sample!) ---
    # (a) Pinned E08 episode `e08_4s_black_long_sleeves_dress_0` + 14 random deduplicated E08 4-state episodes!
    e08_pin = [e for e in coh["e08_fiq_4state"] if e.get("is_v1_audit_pin")]
    e08_rest = [e for e in coh["e08_fiq_4state"] if not e.get("is_v1_audit_pin")]
    rng.shuffle(e08_rest)
    for e in e08_pin + e08_rest[:14]:
        cands = list(dict.fromkeys(e["pool_ids"]))
        raw_items.append({
            "source_dataset": "fashioniq",
            "source_query_id": e["episode_id"],
            "stratum": "case_study_e08_4state_pin" if e.get("is_v1_audit_pin") else "case_study_e08_4state",
            "is_probability_sample": False,
            "stratum_population_N": None,
            "sampling_weight": 1.0,
            "cluster_id": e["group_id"],
            "ref_id": e["ref_id"],
            "ref_path": _fiq_path(e["ref_id"]),
            "instruction": e["text_AB"],
            "cand_ids": cands,
            "cand_paths": [_fiq_path(c) for c in cands],
            "gt_pos_ids": [e["states"]["11"]],
            "expected_truth_table": e["truth_table"],
            "task_type": "constraint_truth_table_verification",
        })

    # (b) ConeSep/EDIR query 1665 regression!
    ed_by_q = {str(r["query_id"]): r for r in edir_te}
    if "1665" in ed_by_q:
        r = ed_by_q["1665"]
        cands = list(dict.fromkeys(list(r["positive_ids"][:1]) + list(r["negative_ids"][:3])))
        raw_items.append({
            "source_dataset": "edir",
            "source_query_id": "1665",
            "stratum": "case_study_e05_q1665_regression",
            "is_probability_sample": False,
            "stratum_population_N": None,
            "sampling_weight": 1.0,
            "cluster_id": r["metadata"]["stem_base"],
            "ref_id": r["ref_id"],
            "ref_path": str(EDIR_DIR / r["ref_image_rel"]),
            "instruction": r["text"],
            "cand_ids": cands,
            "cand_paths": [ed_corp_map[c] for c in cands],
            "gt_pos_ids": list(r["positive_ids"]),
            "task_type": "f29_case_verification",
        })

    # (c) E07 Fixed Collar pairs (10 items) + E10 F21 verification (15 items) + E09 Binding (10 items)!
    # Neutral natural-language instructions matching README_ANNOTATOR.md so no item phrasing leaks suite/stratum!
    collar_eps = [p for p in coh["e07_fiq_v01"] if p["attribute"] == "collar"]
    rng.shuffle(collar_eps)
    for p in collar_eps[:10]:
        cands = [p["cand_with_X"], p["cand_without_X"]]
        raw_items.append({
            "source_dataset": "fashioniq",
            "source_query_id": p["pair_id"],
            "stratum": "case_study_e07_collar_fixed",
            "is_probability_sample": False,
            "stratum_population_N": None,
            "sampling_weight": 1.0,
            "cluster_id": p["group_id"],
            "ref_id": p["design_A_with_without"]["ref_id"],
            "ref_path": _fiq_path(p["design_A_with_without"]["ref_id"]),
            "instruction": p["design_A_with_without"]["text_with"],
            "cand_ids": cands,
            "cand_paths": [_fiq_path(c) for c in cands],
            "gt_pos_ids": [p["cand_with_X"]],
            "task_type": "e07_polarity_label_verification",
        })

    f21_eps = list(coh["e10_f21_v2"])
    rng.shuffle(f21_eps)
    for e in f21_eps[:15]:
        cands = [e["cand_same_item_diff_format"], e["cand_diff_item_same_format"]]
        raw_items.append({
            "source_dataset": "fashioniq",
            "source_query_id": e["episode_id"],
            "stratum": "case_study_e10_f21_sku_verify",
            "is_probability_sample": False,
            "stratum_population_N": None,
            "sampling_weight": 1.0,
            "cluster_id": e["group_id"],
            "ref_id": e["ref_id"],
            "ref_path": _fiq_path(e["ref_id"]),
            "instruction": "same garment in a different photo",
            "cand_ids": cands,
            "cand_paths": [_fiq_path(c) for c in cands],
            "gt_pos_ids": [e["cand_same_item_diff_format"]],
            "task_type": "f21_same_sku_verification",
        })

    e09_eps = list(coh["e09_binding_v2"])
    rng.shuffle(e09_eps)
    for p in e09_eps[:10]:
        cands = [p["cand_AB"], p["cand_BA"]]
        raw_items.append({
            "source_dataset": "fashioniq",
            "source_query_id": p["pair_id"],
            "stratum": "case_study_e09_binding",
            "is_probability_sample": False,
            "stratum_population_N": None,
            "sampling_weight": 1.0,
            "cluster_id": p["group_id"],
            "ref_id": p["ref_neutral_shared"],
            "ref_path": _fiq_path(p["ref_neutral_shared"]),
            "instruction": p["text_AB"],
            "cand_ids": cands,
            "cand_paths": [_fiq_path(c) for c in cands],
            "gt_pos_ids": [p["cand_AB"]],
            "task_type": "e09_binding_verification",
        })

    # Shuffle ENTIRE item list and assign opaque sequential IDs `AUD-0001`.. so even item ordering leaks NOTHING!
    rng.shuffle(raw_items)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    unblind_key: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for idx, it in enumerate(raw_items, start=1):
        opaque_id = f"AUD-{idx:04d}"
        # Permute candidate order independently per item!
        perm = list(range(len(it["cand_ids"])))
        rng.shuffle(perm)
        ltr_to_cid = {}
        cand_letter_paths = []
        for pos_i, orig_i in enumerate(perm):
            ltr = letters[pos_i]
            ltr_to_cid[ltr] = it["cand_ids"][orig_i]
            cand_letter_paths.append((ltr, it["cand_paths"][orig_i]))

        sheet_rel = f"sheets/{opaque_id}.jpg"
        _render_blind_sheet(blind_dir / sheet_rel, opaque_id, it["ref_path"], it["instruction"], cand_letter_paths)

        # Sealed unblind metadata (NEVER written into blind_release/!)
        unblind_key[opaque_id] = {
            "opaque_id": opaque_id,
            "source_dataset": it["source_dataset"],
            "source_query_id": it["source_query_id"],
            "stratum": it["stratum"],
            "is_probability_sample": it["is_probability_sample"],
            "stratum_population_N": it["stratum_population_N"],
            "sampling_weight": it["sampling_weight"],
            "cluster_id": it["cluster_id"],
            "task_type": it["task_type"],
            "ref_id": it["ref_id"],
            "gt_pos_ids": it["gt_pos_ids"],
            "letter_to_image_id": ltr_to_cid,
            "gt_letters": [ltr for ltr, cid in ltr_to_cid.items() if cid in set(it["gt_pos_ids"])],
        }

        # Blind CSV row (ZERO GT, ZERO stratum, ZERO model, ZERO dataset ID!)
        csv_rows.append({
            "item_id": opaque_id,
            "sheet_image": sheet_rel,
            "n_candidates": len(cand_letter_paths),
            "candidate_letters": ",".join(ltr for ltr, _ in cand_letter_paths),
            "rater_id": "",
            "best_valid_letter": "",
            "all_valid_letters": "",
            "instruction_ambiguous_or_unanswerable": "",
            "primary_judgment_label": "",
            "notes": "",
        })

    # Write blind_release CSV & annotator README
    csv_p = blind_dir / "rating_sheet_template.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    readme_txt = """# Blind Semantic Evaluation Pack (v2)

## Instructions for Independent Human Evaluators
1. Each row in `rating_sheet_template.csv` links to one contact sheet under `sheets/AUD-XXXX.jpg`.
2. Each sheet displays **Reference**, **Instruction**, and **Candidate A, B, C, ...** in randomized order.
3. Fill your unique `rater_id` (e.g. `R1`, `R2`) on every row you rate. Do NOT rate the same `item_id` twice.
4. For each item:
   - `best_valid_letter`: Candidate letter (e.g. `B`) that best satisfies ALL requirements of the instruction, or `NONE`.
   - `all_valid_letters`: Semicolon-separated list of ALL candidates that validly satisfy the instruction (e.g. `B;D` or `NONE`).
   - `instruction_ambiguous_or_unanswerable`: `YES` or `NO`.
   - `primary_judgment_label`: One of:
       - `SINGLE_CLEAR_VALID` (exactly one candidate clearly satisfies all requirements)
       - `MULTI_VALID_ALTERNATIVE` (2+ candidates validly satisfy the instruction)
       - `NO_VALID_CANDIDATE` (none of the shown candidates satisfies the instruction)
       - `AMBIGUOUS_OR_BROKEN_ITEM` (instruction is ambiguous, contradictory, or unjudgeable)
5. Save your completed CSV as `ratings_<your_rater_id>.csv` and return it for Stage-1 blind consensus + Stage-2 unblinding.
"""
    (blind_dir / "README_ANNOTATOR.md").write_text(readme_txt, encoding="utf-8")

    # Write sealed_admin files (strictly outside blind_release/)
    (sealed_dir / "unblind_key.json").write_text(json.dumps(unblind_key, indent=2), encoding="utf-8")
    v08_status = {
        "suite": "E18_V08_v2",
        "code_version": V2_CODE_VERSION,
        "status": "awaiting_human",
        "human_ratings_received": 0,
        "n_total_blind_items": len(raw_items),
        "n_probability_sample_items": sum(1 for x in raw_items if x["is_probability_sample"]),
        "n_probability_sample_by_dataset": dict(
            Counter(x["source_dataset"] for x in raw_items if x["is_probability_sample"])
        ),
        "n_case_study_items": sum(1 for x in raw_items if not x["is_probability_sample"]),
        "strata_counts": dict(Counter(x["stratum"] for x in raw_items)),
        "pinned_e08_4s_black_long_sleeves_dress_0_opaque_id": next(
            (oid for oid, m in unblind_key.items() if m["source_query_id"] == "e08_4s_black_long_sleeves_dress_0"), None
        ),
        "pinned_e05_q1665_opaque_id": next(
            (oid for oid, m in unblind_key.items() if m["source_query_id"] == "1665" and m["source_dataset"] == "edir"), None
        ),
        "blind_release_dir": str(blind_dir),
        "sealed_admin_dir": str(sealed_dir),
        "score_command": f"workbench/envs/ctl312h/bin/python -m workbench.probes_v2.e18_v2 score --out-dir {out_root} --ratings <rater1.csv> <rater2.csv>",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (sealed_dir / "v08_status.json").write_text(json.dumps(v08_status, indent=2), encoding="utf-8")
    print(f"[E18-V2 BUILD DONE] {len(raw_items)} zero-leak blind items -> {blind_dir} (sealed key -> {sealed_dir})", flush=True)
    return v08_status


def _normalize_best_letter(raw_val: str) -> str:
    return raw_val.strip().upper()


def _normalize_all_valid(raw_val: str) -> str:
    toks = [t for t in re.split(r"[;,\s]+", raw_val.strip().upper()) if t]
    if not toks:
        return ""
    if "NONE" in toks and len(set(toks) - {"NONE"}) == 0:
        return "NONE"
    letters_only = sorted(set(toks) - {"NONE"})
    return ";".join(letters_only) if letters_only else "NONE"


def _normalize_ambig(raw_val: str) -> str:
    v = raw_val.strip().upper()
    if v in ("YES", "Y", "TRUE", "1"):
        return "YES"
    if v in ("NO", "N", "FALSE", "0"):
        return "NO"
    return ""


def _resolve_mode(vals: Sequence[str]) -> str:
    """Order-invariant majority vote; ties or empty return 'unresolved' / ''."""
    clean = [v for v in vals if v]
    if not clean:
        return ""
    cnts = Counter(clean)
    max_c = max(cnts.values())
    winners = sorted(k for k, c in cnts.items() if c == max_c)
    return winners[0] if len(winners) == 1 else "unresolved"


def _pairwise_cohens_kappa(
    by_item: Dict[str, Dict[str, str]],
) -> Tuple[float, Optional[float], int, Dict[str, Dict[str, Any]]]:
    """Symmetric pairwise Cohen's kappa averaged over all unique rater pairs (r_a, r_b)."""
    pair_lists: Dict[Tuple[str, str], Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    item_pair_agree = item_pair_tot = 0
    for rmap in by_item.values():
        raters = sorted(rmap.keys())
        if len(raters) < 2:
            continue
        for i in range(len(raters)):
            for j in range(i + 1, len(raters)):
                ra, rb = raters[i], raters[j]
                la, lb = rmap[ra], rmap[rb]
                pair_lists[(ra, rb)][0].append(la)
                pair_lists[(ra, rb)][1].append(lb)
                item_pair_tot += 1
                if la == lb:
                    item_pair_agree += 1

    raw_agree_item_pairs = item_pair_agree / max(item_pair_tot, 1)
    if not pair_lists:
        return raw_agree_item_pairs, None, 0, {}

    pair_stats: Dict[str, Dict[str, Any]] = {}
    kappas: List[float] = []
    for (ra, rb), (las, lbs) in sorted(pair_lists.items()):
        n = len(las)
        p_o = sum(1 for a, b in zip(las, lbs) if a == b) / n
        cats = sorted(set(las) | set(lbs))
        p_e = sum((las.count(c) / n) * (lbs.count(c) / n) for c in cats)
        if 1.0 - p_e <= 1e-12:
            k_ab = 1.0 if p_o >= 1.0 - 1e-12 else 0.0
        else:
            k_ab = (p_o - p_e) / (1.0 - p_e)
        kappas.append(float(k_ab))
        pair_stats[f"{ra}__vs__{rb}"] = {
            "n_shared": n,
            "raw_agreement": float(p_o),
            "cohens_kappa": float(k_ab),
        }
    return raw_agree_item_pairs, float(np.mean(kappas)), item_pair_tot, pair_stats


def _ht_dataset_estimate(
    ds_prob_meta: Dict[str, Dict[str, Any]],
    item_records: Dict[str, Dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified Horvitz-Thompson weighted prevalence & cluster-bootstrap CI for one dataset."""
    by_stratum_meta: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for iid, meta in sorted(ds_prob_meta.items()):
        by_stratum_meta[meta["stratum"]].append((iid, meta))

    stratum_coverage: Dict[str, Any] = {}
    by_stratum_clusters: Dict[str, Dict[str, List[Tuple[str, Dict[str, Any], float]]]] = {}
    rated_rows_flat: List[Tuple[str, Dict[str, Any], float]] = []
    tot_pop_n = 0.0
    covered_pop_n = 0.0

    for st, items_st in sorted(by_stratum_meta.items()):
        n_sampled = len(items_st)
        pop_vals = [m.get("stratum_population_N") for _, m in items_st if m.get("stratum_population_N") is not None]
        if pop_vals:
            n_pop = float(pop_vals[0])
        else:
            n_pop = sum(float(m["sampling_weight"]) for _, m in items_st)
        tot_pop_n += n_pop

        rated_st = [(iid, m) for iid, m in items_st if iid in item_records]
        n_rated = len(rated_st)
        cov = n_rated / max(n_sampled, 1)
        w_adj = (n_pop / float(n_rated)) if n_rated > 0 else None
        stratum_coverage[st] = {
            "stratum_population_N": n_pop,
            "n_sampled": n_sampled,
            "n_rated": n_rated,
            "coverage_rate": cov,
            "nonresponse_rate": 1.0 - cov,
            "effective_weight_per_rated_item": w_adj,
        }
        if n_rated > 0 and w_adj is not None:
            covered_pop_n += n_pop
            cl_map: Dict[str, List[Tuple[str, Dict[str, Any], float]]] = defaultdict(list)
            for iid, m in rated_st:
                rec = item_records[iid]
                cl_map[str(m["cluster_id"])].append((iid, rec, w_adj))
                rated_rows_flat.append((iid, rec, w_adj))
            by_stratum_clusters[st] = cl_map

    if not rated_rows_flat:
        return {
            "n_sampled": len(ds_prob_meta),
            "n_rated": 0,
            "total_population_N": tot_pop_n,
            "covered_population_N": 0.0,
            "stratum_coverage": stratum_coverage,
            "primary_judgment_ht_ci": {},
            "candidate_level_ht_rates": {},
        }

    all_labels = sorted({rec["primary_judgment_label"] for _, rec, _ in rated_rows_flat})
    tot_w = sum(wt for _, _, wt in rated_rows_flat)
    prim_pt = {
        lbl: sum(wt for _, rec, wt in rated_rows_flat if rec["primary_judgment_label"] == lbl) / max(tot_w, 1e-12)
        for lbl in all_labels
    }

    ind_fields = [
        ("human_best_agrees_with_gt_rate", "human_best_agrees_with_gt"),
        ("alt_valid_exists_rate", "alt_valid_exists"),
        ("unanswerable_or_ambiguous_rate", "unanswerable_or_ambiguous"),
    ]
    ind_pt: Dict[str, Optional[float]] = {}
    ind_counts: Dict[str, Dict[str, int]] = {}
    for out_k, rec_k in ind_fields:
        res_rows = [(rec[rec_k], wt) for _, rec, wt in rated_rows_flat if rec[rec_k] is not None]
        n_res = len(res_rows)
        n_unres = len(rated_rows_flat) - n_res
        n_true = sum(1 for v, _ in res_rows if v)
        ind_counts[out_k] = {"n_resolved": n_res, "n_unresolved": n_unres, "n_true": n_true}
        if n_res == 0:
            ind_pt[out_k] = None
        else:
            den_i = sum(wt for _, wt in res_rows)
            ind_pt[out_k] = sum(wt for v, wt in res_rows if v) / max(den_i, 1e-12)

    rng = np.random.default_rng(seed)
    boot_prim: Dict[str, List[float]] = {lbl: [] for lbl in all_labels}
    boot_ind: Dict[str, List[float]] = {out_k: [] for out_k, _ in ind_fields}
    sorted_strata = [(st, sorted(cl_map.keys()), cl_map) for st, cl_map in sorted(by_stratum_clusters.items())]

    for _ in range(n_boot):
        num_p = {lbl: 0.0 for lbl in all_labels}
        den_p = 0.0
        num_i = {out_k: 0.0 for out_k, _ in ind_fields}
        den_i = {out_k: 0.0 for out_k, _ in ind_fields}
        for _, cls, cl_map in sorted_strata:
            picks = rng.integers(0, len(cls), size=len(cls))
            for pi in picks:
                for _, rec, wt in cl_map[cls[int(pi)]]:
                    lbl = rec["primary_judgment_label"]
                    num_p[lbl] += wt
                    den_p += wt
                    for out_k, rec_k in ind_fields:
                        val = rec[rec_k]
                        if val is not None:
                            den_i[out_k] += wt
                            if val:
                                num_i[out_k] += wt
        for lbl in all_labels:
            boot_prim[lbl].append(num_p[lbl] / max(den_p, 1e-12))
        for out_k, _ in ind_fields:
            if den_i[out_k] > 0.0:
                boot_ind[out_k].append(num_i[out_k] / den_i[out_k])

    prim_ci = {
        lbl: {
            "point": prim_pt[lbl],
            "ci_low": float(np.quantile(boot_prim[lbl], 0.025)),
            "ci_high": float(np.quantile(boot_prim[lbl], 0.975)),
        }
        for lbl in all_labels
    }
    cand_ci: Dict[str, Any] = {}
    for out_k, _ in ind_fields:
        pt_v = ind_pt[out_k]
        b_arr = boot_ind[out_k]
        if pt_v is None or not b_arr:
            cand_ci[out_k] = {
                "point": None,
                "ci_low": None,
                "ci_high": None,
                **ind_counts[out_k],
            }
        else:
            cand_ci[out_k] = {
                "point": pt_v,
                "ci_low": float(np.quantile(b_arr, 0.025)),
                "ci_high": float(np.quantile(b_arr, 0.975)),
                **ind_counts[out_k],
            }

    return {
        "n_sampled": len(ds_prob_meta),
        "n_rated": len(rated_rows_flat),
        "total_population_N": tot_pop_n,
        "covered_population_N": covered_pop_n,
        "stratum_coverage": stratum_coverage,
        "primary_judgment_ht_ci": prim_ci,
        "candidate_level_ht_rates": cand_ci,
    }


def score_e18_v2_files(out_root: Path, rating_csvs: Sequence[Path], write_output: bool = True) -> Dict[str, Any]:
    """Two-stage multi-rater scorer: Stage 1 blind consensus -> Stage 2 unblinded per-dataset HT CI."""
    sealed_dir = out_root / "e18_v2_blind_audit/sealed_admin"
    unblind_key = json.loads((sealed_dir / "unblind_key.json").read_text(encoding="utf-8"))

    # Stage 1: Parse blind submissions, block duplicate (item_id, rater_id), compute symmetric agreement!
    by_item_primary: Dict[str, Dict[str, str]] = defaultdict(dict)
    by_item_best: Dict[str, Dict[str, str]] = defaultdict(dict)
    by_item_all_valid: Dict[str, Dict[str, str]] = defaultdict(dict)
    by_item_ambig: Dict[str, Dict[str, str]] = defaultdict(dict)
    seen_pairs: set = set()
    dup_blocked = 0

    for p in rating_csvs:
        with Path(p).open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lbl = (r.get("primary_judgment_label") or "").strip()
                rid = (r.get("rater_id") or "").strip()
                iid = (r.get("item_id") or "").strip()
                if not (iid and rid and lbl):
                    continue
                if (iid, rid) in seen_pairs:
                    dup_blocked += 1
                    continue
                seen_pairs.add((iid, rid))
                by_item_primary[iid][rid] = lbl
                best_l = _normalize_best_letter(r.get("best_valid_letter") or "")
                all_l = _normalize_all_valid(r.get("all_valid_letters") or "")
                amb_l = _normalize_ambig(r.get("instruction_ambiguous_or_unanswerable") or "")
                if best_l:
                    by_item_best[iid][rid] = best_l
                if all_l:
                    by_item_all_valid[iid][rid] = all_l
                if amb_l:
                    by_item_ambig[iid][rid] = amb_l

    raw_agree, kappa_mean, pair_tot, pair_stats = _pairwise_cohens_kappa(by_item_primary)
    _, kappa_best_mean, _, _ = _pairwise_cohens_kappa(by_item_best)
    _, kappa_ambig_mean, _, _ = _pairwise_cohens_kappa(by_item_ambig)

    # Order-invariant Stage-1 resolution across ALL rated items
    resolved_primary: Dict[str, str] = {}
    resolved_best: Dict[str, str] = {}
    resolved_all_valid: Dict[str, str] = {}
    resolved_ambig: Dict[str, str] = {}
    n_unresolved_primary = 0
    for iid in sorted(by_item_primary.keys()):
        prim = _resolve_mode(list(by_item_primary[iid].values()))
        resolved_primary[iid] = prim
        if prim == "unresolved":
            n_unresolved_primary += 1
        resolved_best[iid] = _resolve_mode(list(by_item_best.get(iid, {}).values()))
        resolved_all_valid[iid] = _resolve_mode(list(by_item_all_valid.get(iid, {}).values()))
        resolved_ambig[iid] = _resolve_mode(list(by_item_ambig.get(iid, {}).values()))

    # Stage 2: Candidate-level unblinding against gt_letters!
    item_records: Dict[str, Dict[str, Any]] = {}
    for iid in sorted(resolved_primary.keys()):
        if iid not in unblind_key:
            continue
        meta = unblind_key[iid]
        gt_set = set(meta.get("gt_letters", []))
        best_l = resolved_best[iid]
        all_l = resolved_all_valid[iid]
        amb_l = resolved_ambig[iid]
        prim = resolved_primary[iid]

        best_agrees: Optional[bool]
        if best_l and best_l != "unresolved":
            best_agrees = best_l in gt_set
        else:
            best_agrees = None

        alt_exists: Optional[bool]
        if all_l and all_l != "unresolved":
            valid_set = set() if all_l == "NONE" else {x for x in all_l.split(";") if x and x != "NONE"}
            alt_exists = len(valid_set - gt_set) > 0
        else:
            alt_exists = None

        is_ambig: Optional[bool]
        if amb_l and amb_l != "unresolved":
            is_ambig = amb_l == "YES"
        elif prim != "unresolved":
            is_ambig = prim == "AMBIGUOUS_OR_BROKEN_ITEM"
        else:
            is_ambig = None

        item_records[iid] = {
            "primary_judgment_label": prim,
            "best_valid_letter": best_l,
            "all_valid_letters": all_l,
            "instruction_ambiguous_or_unanswerable": amb_l,
            "human_best_agrees_with_gt": best_agrees,
            "alt_valid_exists": alt_exists,
            "unanswerable_or_ambiguous": is_ambig,
        }

    # Separate per-dataset Horvitz-Thompson estimators (NEVER pool EDIR + PinPoint + FashionIQ!)
    prob_by_ds: Dict[str, Any] = {}
    for ds in ("edir", "pinpoint", "fashioniq"):
        ds_meta = {
            k: v for k, v in unblind_key.items()
            if v.get("is_probability_sample") and v.get("source_dataset") == ds
        }
        prob_by_ds[ds] = _ht_dataset_estimate(ds_meta, item_records, n_boot=1000, seed=42)

    # Case-study unweighted summary (strictly separated from probability sample)
    case_meta = {k: v for k, v in unblind_key.items() if not v.get("is_probability_sample")}
    case_rated = [(iid, item_records[iid], case_meta[iid]) for iid in sorted(case_meta.keys()) if iid in item_records]
    case_prim_counts = dict(Counter(rec["primary_judgment_label"] for _, rec, _ in case_rated))
    case_by_stratum: Dict[str, Any] = {}
    for st in sorted({m["stratum"] for _, _, m in case_rated}):
        sub = [rec for _, rec, m in case_rated if m["stratum"] == st]
        b_res = [rec["human_best_agrees_with_gt"] for rec in sub if rec["human_best_agrees_with_gt"] is not None]
        a_res = [rec["alt_valid_exists"] for rec in sub if rec["alt_valid_exists"] is not None]
        u_res = [rec["unanswerable_or_ambiguous"] for rec in sub if rec["unanswerable_or_ambiguous"] is not None]
        case_by_stratum[st] = {
            "n_rated": len(sub),
            "primary_judgment_counts": dict(Counter(rec["primary_judgment_label"] for rec in sub)),
            "human_best_agrees_with_gt_rate": (sum(1 for x in b_res if x) / len(b_res)) if b_res else None,
            "alt_valid_exists_rate": (sum(1 for x in a_res if x) / len(a_res)) if a_res else None,
            "unanswerable_or_ambiguous_rate": (sum(1 for x in u_res if x) / len(u_res)) if u_res else None,
        }

    out = {
        "stage1_blind": {
            "n_items_rated": len(resolved_primary),
            "duplicate_rater_blocked": dup_blocked,
            "n_unresolved_ties": n_unresolved_primary,
            "n_rater_pairs": pair_tot,
            "raw_agreement_rate": raw_agree,
            "cohens_kappa_mean_pairwise": kappa_mean,
            "cohens_kappa_2rater": kappa_mean,
            "cohens_kappa_best_letter_mean_pairwise": kappa_best_mean,
            "cohens_kappa_ambig_mean_pairwise": kappa_ambig_mean,
            "pairwise_rater_kappas": pair_stats,
        },
        "stage2_probability_sample_by_dataset": prob_by_ds,
        "stage2_case_study_unweighted": {
            "n_rated": len(case_rated),
            "primary_judgment_counts": case_prim_counts,
            "by_stratum": case_by_stratum,
        },
    }
    if write_output:
        (sealed_dir / "v08_human_scored_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[E18-V2 SCORED] Wrote {sealed_dir / 'v08_human_scored_results.json'}", flush=True)
    return out


def audit_zero_leak_and_test_scorer(out_root: Path) -> Dict[str, Any]:
    """Verify ZERO leakage in blind_release/ AND test two-stage multi-rater scorer on synthetic temp CSVs!"""
    e18_root = out_root / "e18_v2_blind_audit"
    blind_dir = e18_root / "blind_release"
    sealed_dir = e18_root / "sealed_admin"

    forbidden = re.compile(
        r"\b(gt positive|retrieved #1|conesep|clip4cir|sprc|stratum|sampling_weight|prob_hit|prob_miss|case_study|unblind)\b"
        r"|\[Compare\s+A\s+vs\s+B\]|EXACT SAME garment product|\bSKU\b",
        re.I,
    )
    leaks = []
    for p in blind_dir.rglob("*"):
        if forbidden.search(p.name):
            leaks.append(f"filename_leak:{p.name}")
        if p.suffix.lower() in (".csv", ".md", ".txt", ".json"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = forbidden.search(txt)
            if m:
                leaks.append(f"content_leak:{p.name}:{m.group(0)}")
    assert not leaks, f"E18 blind_release leak detected: {leaks}"

    # Synthetic 3-rater dry-run test covering ALL 3 probability datasets + partial response + candidate unblinding!
    # Saved ONLY in /tmp — NEVER alters v08_status.json!
    csv_p = blind_dir / "rating_sheet_template.csv"
    rows = list(csv.DictReader(csv_p.open("r", encoding="utf-8")))
    tmp_d = Path("/tmp/e18_v2_scorer_selftest")
    tmp_d.mkdir(parents=True, exist_ok=True)
    labels_pool = ["SINGLE_CLEAR_VALID", "MULTI_VALID_ALTERNATIVE", "NO_VALID_CANDIDATE"]
    n_test_items = min(115, len(rows))
    r1_p, r2_p, r3_p = tmp_d / "synth_r1.csv", tmp_d / "synth_r2.csv", tmp_d / "synth_r3.csv"

    for rater, outp in [("SYNTH_R1", r1_p), ("SYNTH_R2", r2_p), ("SYNTH_R3", r3_p)]:
        with outp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for i, r in enumerate(rows[:n_test_items]):
                c_ltrs = [x.strip() for x in r["candidate_letters"].split(",") if x.strip()]
                rr = dict(r)
                rr["rater_id"] = rater
                if i < 12:
                    # Exact 1-1-1 tie across 3 raters -> MUST resolve to `unresolved`!
                    lbl_idx = {"SYNTH_R1": 0, "SYNTH_R2": 1, "SYNTH_R3": 2}[rater]
                    rr["primary_judgment_label"] = labels_pool[lbl_idx]
                    rr["best_valid_letter"] = c_ltrs[lbl_idx % len(c_ltrs)] if len(c_ltrs) >= 3 else "NONE"
                    rr["all_valid_letters"] = rr["best_valid_letter"]
                else:
                    base_lbl = labels_pool[i % 3]
                    if rater == "SYNTH_R2" and i in (12, 13, 14):
                        rr["primary_judgment_label"] = labels_pool[(i + 1) % 3]
                    else:
                        rr["primary_judgment_label"] = base_lbl
                    rr["best_valid_letter"] = c_ltrs[0] if i % 5 != 0 else "NONE"
                    if i % 3 == 1 and len(c_ltrs) >= 2:
                        rr["all_valid_letters"] = f"{c_ltrs[0]};{c_ltrs[1]}"
                    else:
                        rr["all_valid_letters"] = rr["best_valid_letter"]
                rr["instruction_ambiguous_or_unanswerable"] = "YES" if i % 9 == 0 else "NO"
                w.writerow(rr)
                if rater == "SYNTH_R1" and i == 0:
                    # Deliberate duplicate (item_id, rater_id) row -> MUST be blocked!
                    dup_r = dict(rr)
                    dup_r["primary_judgment_label"] = "AMBIGUOUS_OR_BROKEN_ITEM"
                    w.writerow(dup_r)

    dry_res = score_e18_v2_files(out_root, [r1_p, r2_p, r3_p], write_output=False)
    dry_rev = score_e18_v2_files(out_root, [r3_p, r2_p, r1_p], write_output=False)

    assert dry_res["stage1_blind"]["n_items_rated"] == n_test_items
    assert dry_res["stage1_blind"]["duplicate_rater_blocked"] == 1
    assert dry_res["stage1_blind"]["n_unresolved_ties"] == 12
    assert len(dry_res["stage1_blind"]["pairwise_rater_kappas"]) == 3
    assert dry_res["stage1_blind"]["cohens_kappa_mean_pairwise"] is not None
    assert abs(
        dry_res["stage1_blind"]["cohens_kappa_mean_pairwise"]
        - dry_rev["stage1_blind"]["cohens_kappa_mean_pairwise"]
    ) < 1e-12

    ds_ht = dry_res["stage2_probability_sample_by_dataset"]
    assert set(ds_ht.keys()) == {"edir", "pinpoint", "fashioniq"}
    for ds in ("edir", "pinpoint", "fashioniq"):
        assert ds_ht[ds]["n_rated"] > 0, f"Dry run missed probability items for {ds}"
        for st, cov_info in ds_ht[ds]["stratum_coverage"].items():
            if cov_info["n_rated"] > 0:
                exp_w = cov_info["stratum_population_N"] / cov_info["n_rated"]
                assert abs(cov_info["effective_weight_per_rated_item"] - exp_w) < 1e-9
        cand_rates = ds_ht[ds]["candidate_level_ht_rates"]
        for rk in ("human_best_agrees_with_gt_rate", "alt_valid_exists_rate", "unanswerable_or_ambiguous_rate"):
            assert rk in cand_rates and cand_rates[rk]["point"] is not None

    v08_curr = json.loads((sealed_dir / "v08_status.json").read_text(encoding="utf-8"))
    assert v08_curr["status"] == "awaiting_human" and v08_curr["human_ratings_received"] == 0

    res = {
        "zero_leak_scan_passed": True,
        "n_files_scanned": len(list(blind_dir.rglob("*"))),
        "scorer_dry_run_passed": True,
        "scorer_dry_run_summary": {
            "n_items": dry_res["stage1_blind"]["n_items_rated"],
            "duplicate_rater_blocked": dry_res["stage1_blind"]["duplicate_rater_blocked"],
            "n_unresolved_ties": dry_res["stage1_blind"]["n_unresolved_ties"],
            "raw_agreement_rate": dry_res["stage1_blind"]["raw_agreement_rate"],
            "cohens_kappa_mean_pairwise": dry_res["stage1_blind"]["cohens_kappa_mean_pairwise"],
            "per_dataset_n_rated": {ds: ds_ht[ds]["n_rated"] for ds in ("edir", "pinpoint", "fashioniq")},
            "per_dataset_candidate_rates_verified": True,
        },
        "v08_real_status_unchanged": v08_curr["status"],
    }
    (sealed_dir / "self_test_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[E18-V2 SELF-TEST PASS] Zero leaks ({res['n_files_scanned']} files), 3-rater + per-dataset HT + candidate unblinding verified -> V08 remains `awaiting_human`", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("build")
    p_b.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    p_b.add_argument("--seed", type=int, default=42)

    p_s = sub.add_parser("score")
    p_s.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    p_s.add_argument("--ratings", type=Path, nargs="+", required=True)

    args = parser.parse_args()
    if args.cmd == "build":
        build_e18_v2_pack(args.out_dir, seed=args.seed)
        audit_zero_leak_and_test_scorer(args.out_dir)
    elif args.cmd == "score":
        score_e18_v2_files(args.out_dir, args.ratings, write_output=True)


if __name__ == "__main__":
    main()
