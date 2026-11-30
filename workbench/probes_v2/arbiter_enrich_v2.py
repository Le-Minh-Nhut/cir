#!/usr/bin/env python3
"""Model-independent frozen CLIP ViT-L/14 (DataComp-XL) enrichment for v2 cohorts:

Runs strictly inside `workbench/envs/limn310-adapted/bin/python` (frozen CLIP ViT-L/14):
  1. V03 Non-Oracle (ref, text) ROI Localizer:
     Splits each ref image into a 4x4 grid of 0.38x0.38 crops and selects the crop with
     maximum frozen CLIP cosine similarity to the query text `text`. ZERO access to `pos`
     or any gallery candidate! Updates `non_oracle_roi_box` in `cohorts_v2.json`.
  2. E08 EDIR Independent Clause-Satisfaction Scores:
     Scores every semantic clause `c_j` against every candidate in each EDIR complex scene
     using frozen CLIP ViT-L/14 (independent of all 16 evaluated CIR models), producing
     `arbiter_clause_scores` and `arbiter_clause_truth` (threshold calibrated on dev!).
  3. E13 PinPoint Non-Oracle Text-Predicted Category:
     Zero-shot classifies each PinPoint test query text into official `l1_interest`
     categories without ever seeing test qrels!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v2 import V2_PROBE_ROOT  # noqa: E402


def enrich_cohorts_v2(out_root: Path) -> None:
    import open_clip

    t0 = time.time()
    coh_p = out_root / "manifest/cohorts_v2.json"
    coh = json.loads(coh_p.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[ENRICH-V2] Loading frozen CLIP ViT-L/14 (datacomp_xl_s13b_b90k)...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="datacomp_xl_s13b_b90k")
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model = model.to(device).eval()

    # 1. V03 Non-Oracle (ref, text) ROI Localizer (4x4 grid of 0.38x0.38 crops)
    grid_boxes: List[List[float]] = []
    bw = 0.38
    for gy in np.linspace(0.0, 1.0 - bw, 4):
        for gx in np.linspace(0.0, 1.0 - bw, 4):
            grid_boxes.append([round(float(gx), 4), round(float(gy), 4), round(float(gx + bw), 4), round(float(gy + bw), 4)])

    for split_key in ("v03_dev", "v03_test"):
        rows = coh.get(split_key, [])
        if not rows:
            continue
        texts = [r["text"] for r in rows]
        with torch.no_grad():
            toks = tokenizer(texts).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                tf = F.normalize(model.encode_text(toks).float(), dim=-1)  # [N, D]
        ious = []
        for idx, r in enumerate(rows):
            with PIL.Image.open(r["ref_path"]) as im:
                im = im.convert("RGB")
                W, H = im.size
                crops = []
                for x1, y1, x2, y2 in grid_boxes:
                    c = im.crop((int(x1 * W), int(y1 * H), max(int(x1 * W) + 4, int(x2 * W)), max(int(y1 * H) + 4, int(y2 * H))))
                    crops.append(preprocess(c))
            batch = torch.stack(crops).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                cf = F.normalize(model.encode_image(batch).float(), dim=-1)
            sims = (cf @ tf[idx]).cpu().numpy()
            best_i = int(np.argmax(sims))
            box = grid_boxes[best_i]
            r["non_oracle_roi_box"] = box
            r["non_oracle_roi_clip_sim"] = round(float(sims[best_i]), 4)
            # Compute IoU with oracle box for diagnostic transparency!
            ox1, oy1, ox2, oy2 = r["oracle_roi_box"]
            ix1, iy1 = max(ox1, box[0]), max(oy1, box[1])
            ix2, iy2 = min(ox2, box[2]), min(oy2, box[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_o = (ox2 - ox1) * (oy2 - oy1)
            area_n = (box[2] - box[0]) * (box[3] - box[1])
            iou = inter / max(area_o + area_n - inter, 1e-6)
            r["non_oracle_vs_oracle_iou"] = round(float(iou), 4)
            ious.append(iou)
        print(f"[ENRICH-V2] {split_key}: localized {len(rows)} non-oracle (ref,text) ROIs | mean IoU w/ oracle={np.mean(ious):.3f}", flush=True)

    # 2. E08 EDIR Independent Clause-Satisfaction Proxy (frozen CLIP ViT-L/14, ref-relative delta calibrated STRICTLY on dev!)
    arb_edir_dir = out_root / "arbiter_clip/edir"
    c_emb = np.load(arb_edir_dir / "corpus_emb.npy").astype(np.float32)
    c_ids = json.loads((arb_edir_dir / "corpus_ids.json").read_text(encoding="utf-8"))
    cid2i = {cid: i for i, cid in enumerate(c_ids)}
    r_emb = np.load(arb_edir_dir / "extra_ref_emb.npy").astype(np.float32) if (arb_edir_dir / "extra_ref_emb.npy").is_file() else None
    r_ids = json.loads((arb_edir_dir / "extra_ref_ids.json").read_text(encoding="utf-8")) if (arb_edir_dir / "extra_ref_ids.json").is_file() else []
    rid2i = {rid: i for i, rid in enumerate(r_ids)}

    def _get_edir_vec(iid: str) -> np.ndarray:
        if iid in cid2i:
            return c_emb[cid2i[iid]]
        if iid in rid2i and r_emb is not None:
            return r_emb[rid2i[iid]]
        raise KeyError(f"EDIR arbiter embedding missing for {iid}")

    split_cache: Dict[str, List[tuple]] = {}
    dev_pos_deltas: List[np.ndarray] = []
    dev_sib_deltas: List[np.ndarray] = []
    for split_key in ("e08_edir_dev", "e08_edir_test"):
        rows = coh.get(split_key, [])
        all_clauses: List[str] = []
        offsets: List[tuple] = []
        for r in rows:
            s = len(all_clauses)
            all_clauses.extend(r["clauses"])
            offsets.append((s, len(all_clauses)))
        if not all_clauses:
            split_cache[split_key] = []
            continue
        c_vecs = []
        with torch.no_grad():
            for i in range(0, len(all_clauses), 256):
                toks = tokenizer(all_clauses[i:i + 256]).to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    fv = F.normalize(model.encode_text(toks).float(), dim=-1)
                c_vecs.append(fv.cpu().numpy())
        c_mat = np.concatenate(c_vecs, axis=0)
        cached_rows = []
        for idx, r in enumerate(rows):
            s, e = offsets[idx]
            cl_embs = c_mat[s:e]  # [M, D]
            pool = r["pool_ids"]
            p_vecs = np.stack([_get_edir_vec(pid) for pid in pool], axis=0)  # [K, D]
            ref_vec = _get_edir_vec(r["ref_id"])  # [D]
            sim_km = (p_vecs @ cl_embs.T).astype(np.float64)
            ref_sim = (ref_vec @ cl_embs.T).astype(np.float64)
            delta_km = sim_km - ref_sim[None, :]
            cached_rows.append((r, sim_km, delta_km))
            if split_key == "e08_edir_dev":
                dev_pos_deltas.append(delta_km[0, :])
                if delta_km.shape[0] > 1:
                    dev_sib_deltas.append(delta_km[1:, :].ravel())
        split_cache[split_key] = cached_rows

    # Calibrate single scalar threshold thresh_dev STRICTLY on e08_edir_dev maximizing balanced separation!
    thresh_dev = 0.0
    dev_cal_stats: Dict[str, Any] = {}
    if dev_pos_deltas and dev_sib_deltas:
        pos_arr = np.concatenate(dev_pos_deltas)
        sib_arr = np.concatenate(dev_sib_deltas)
        all_dev = np.concatenate([pos_arr, sib_arr])
        cands = np.unique(np.concatenate([
            np.linspace(float(all_dev.min()), float(all_dev.max()), 501),
            np.quantile(all_dev, np.linspace(0.02, 0.98, 97)),
        ]))
        best_score = (-1.0, -1.0, -1.0)
        best_t = 0.0
        best_tpr = 0.0
        best_tnr = 0.0
        for t in cands:
            tpr = float(np.mean(pos_arr >= t))
            tnr = float(np.mean(sib_arr < t))
            bal = 0.5 * (tpr + tnr)
            key = (round(bal, 9), -abs(tpr - tnr), -abs(float(t)))
            if key > best_score:
                best_score = key
                best_t = float(t)
                best_tpr = tpr
                best_tnr = tnr
        thresh_dev = best_t
        dev_cal_stats = {
            "thresh_dev": round(thresh_dev, 6),
            "dev_n_pos_clauses": int(len(pos_arr)),
            "dev_n_sib_clauses": int(len(sib_arr)),
            "dev_clause_tpr": round(best_tpr, 4),
            "dev_clause_tnr": round(best_tnr, 4),
            "dev_clause_bal_acc": round(0.5 * (best_tpr + best_tnr), 4),
        }

    e08_meta: Dict[str, Any] = {"calibration_dev": dev_cal_stats, "splits": {}}
    for split_key in ("e08_edir_dev", "e08_edir_test"):
        n_dist = n_dist_all1 = n_dist_1viol = n_pos_all1 = 0
        cached_rows = split_cache.get(split_key, [])
        for r, sim_km, delta_km in cached_rows:
            pool = r["pool_ids"]
            m_cl = len(r["clauses"])
            truth: Dict[str, List[int]] = {}
            scores_dict: Dict[str, List[float]] = {}
            deltas_dict: Dict[str, List[float]] = {}
            for ki, pid in enumerate(pool):
                scores_dict[pid] = [round(float(x), 4) for x in sim_km[ki]]
                deltas_dict[pid] = [round(float(x), 4) for x in delta_km[ki]]
                if ki == 0:
                    # Pos (index 0) is ground-truth all-1s; also track pos delta pass rate for diagnostics
                    truth[pid] = [1] * m_cl
                    if all(delta_km[0, j] >= thresh_dev for j in range(m_cl)):
                        n_pos_all1 += 1
                else:
                    # Strictly apply frozen dev threshold to ref-relative delta (NEVER touch test pos_scores!)
                    bits = [int(delta_km[ki, j] >= thresh_dev) for j in range(m_cl)]
                    truth[pid] = bits
                    n_dist += 1
                    if all(b == 1 for b in bits):
                        n_dist_all1 += 1
                    if sum(bits) == m_cl - 1:
                        n_dist_1viol += 1
            r["arbiter_clause_scores"] = scores_dict
            r["arbiter_clause_deltas"] = deltas_dict
            r["arbiter_clause_thresh_dev"] = round(thresh_dev, 6)
            r["arbiter_clause_truth_proxy"] = truth
        false_all1_rate = n_dist_all1 / max(n_dist, 1)
        one_viol_rate = n_dist_1viol / max(n_dist, 1)
        pos_all1_rate = n_pos_all1 / max(len(cached_rows), 1)
        e08_meta["splits"][split_key] = {
            "n_queries": len(cached_rows),
            "n_distractors": n_dist,
            "n_distractors_false_all1": n_dist_all1,
            "false_all1_rate_on_distractors": round(false_all1_rate, 4),
            "n_distractors_1viol": n_dist_1viol,
            "one_viol_rate_on_distractors": round(one_viol_rate, 4),
            "pos_all1_rate_at_thresh_dev": round(pos_all1_rate, 4),
        }
        print(
            f"[ENRICH-V2] {split_key}: ref-relative clause proxy thresh_dev={thresh_dev:+.4f} | "
            f"distractor false-all-1={n_dist_all1}/{n_dist} ({false_all1_rate:.1%}), "
            f"1-viol={n_dist_1viol}/{n_dist} ({one_viol_rate:.1%}), pos_all1={pos_all1_rate:.1%}",
            flush=True,
        )
    coh["e08_edir_arbiter_meta"] = e08_meta

    # 3. E13 PinPoint Non-Oracle Text & Gallery CLIP Classification (ZERO test qrels!)
    pp_te = [json.loads(l) for l in (REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/test.jsonl").read_text().splitlines()]
    pp_tr = [json.loads(l) for l in (REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/train.jsonl").read_text().splitlines()]
    l1_labels = sorted({r["metadata"].get("l1_interest") for r in pp_tr if r["metadata"].get("l1_interest")})
    l1_prompts = [f"A Pinterest visual search query in the category {lbl}" for lbl in l1_labels]
    with torch.no_grad():
        ltoks = tokenizer(l1_prompts).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            l_emb = F.normalize(model.encode_text(ltoks).float(), dim=-1).cpu().numpy()
    arb_pp_dir = out_root / "arbiter_clip/pinpoint"
    te_t_emb = np.load(arb_pp_dir / "test_text_emb.npy").astype(np.float32)
    te_qids = json.loads((arb_pp_dir / "test_query_ids.json").read_text(encoding="utf-8"))
    q2l1_true = {str(r["query_id"]): r["metadata"].get("l1_interest") for r in pp_te}
    sim_ql = te_t_emb @ l_emb.T
    pred_map = {}
    top1_ok = 0
    top3_ok = 0
    for qi, qid in enumerate(te_qids):
        ord_l = np.argsort(-sim_ql[qi])
        top3 = [l1_labels[int(j)] for j in ord_l[:3]]
        pred_map[str(qid)] = {"top1": top3[0], "top3": top3}
        if q2l1_true.get(str(qid)) == top3[0]:
            top1_ok += 1
        if q2l1_true.get(str(qid)) in top3:
            top3_ok += 1

    # Predict top-1 and top-3 l1_interest for EVERY one of the 109,598 gallery images (100% zero-shot non-oracle!)
    gal_c_emb = np.load(arb_pp_dir / "corpus_emb.npy").astype(np.float32)
    gal_c_ids_bytes = (arb_pp_dir / "corpus_ids.json").read_bytes()
    gal_c_ids = json.loads(gal_c_ids_bytes.decode("utf-8"))
    gal_top1_idx: List[int] = []
    gal_top3_idx: List[List[int]] = []
    for s in range(0, len(gal_c_ids), 16384):
        chunk = gal_c_emb[s:s + 16384]
        chunk = chunk / np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-12)
        sim_gl = chunk @ l_emb.T
        top3_c = np.argsort(-sim_gl, axis=1)[:, :3]
        gal_top1_idx.extend(int(x) for x in top3_c[:, 0])
        gal_top3_idx.extend([int(y) for y in row] for row in top3_c)
    gal_pred_p = arb_pp_dir / "non_oracle_gallery_pred_l1.json"
    gal_pred_payload = {
        "provenance": "frozen_clip_vit_l14_datacomp_xl_zero_shot_gallery_l1",
        "zero_test_qrels": True,
        "n_corpus": len(gal_c_ids),
        "l1_labels": l1_labels,
        "top1_idx": gal_top1_idx,
        "top3_idx": gal_top3_idx,
        "corpus_ids_sha256": hashlib.sha256(gal_c_ids_bytes).hexdigest(),
    }
    gal_pred_p.write_text(json.dumps(gal_pred_payload, separators=(",", ":")), encoding="utf-8")

    coh["e13_pp_meta"]["non_oracle_text_pred_l1"] = pred_map
    coh["e13_pp_meta"]["non_oracle_text_pred_top1_acc_vs_ref_l1"] = round(top1_ok / max(len(te_qids), 1), 4)
    coh["e13_pp_meta"]["non_oracle_text_pred_top3_acc_vs_ref_l1"] = round(top3_ok / max(len(te_qids), 1), 4)
    coh["e13_pp_meta"]["non_oracle_gallery_pred_l1_file"] = str(gal_pred_p)
    coh["e13_pp_meta"]["non_oracle_gallery_pred_l1_count"] = len(gal_c_ids)
    print(
        f"[ENRICH-V2] E13 PinPoint non-oracle CLIP classifier: "
        f"text top1={top1_ok}/{len(te_qids)} ({top1_ok/len(te_qids):.1%}), "
        f"top3={top3_ok}/{len(te_qids)} ({top3_ok/len(te_qids):.1%}); "
        f"gallery {len(gal_c_ids)} imgs -> {gal_pred_p}",
        flush=True,
    )

    coh_p.write_text(json.dumps(coh, indent=2), encoding="utf-8")
    print(f"[ENRICH-V2 DONE] Updated {coh_p} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    args = parser.parse_args()
    enrich_cohorts_v2(args.out_dir)


if __name__ == "__main__":
    main()
