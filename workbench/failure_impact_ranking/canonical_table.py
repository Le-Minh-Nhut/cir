"""Build canonical query & query-model tables across EDIR, PinPoint, FashionIQ, 16 specialists + GME-2B."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from workbench.failure_impact_ranking import (
    ARTIFACT_ROOT,
    DOCS_ROOT,
    EDIR_DIR,
    EDIR_SPLIT,
    FIQ_DIR,
    PP_DIR,
    PP_SPLIT,
    REPO_ROOT,
    V1_ARTIFACT_ROOT,
    V2_ARTIFACT_ROOT,
    V3_ARTIFACT_ROOT,
    V4_ARTIFACT_ROOT,
)

MODEL_FAMILIES: Dict[str, str] = {
    "clvcnet": "classic",
    "dcnet": "classic",
    "clip4cir": "clip",
    "encoder": "clip",
    "tgcir": "clip",
    "limn": "clip",
    "qure": "blip2_vitl",
    "sprc": "blip2_evag",
    "mtst_ptha": "blip2_evag",
    "csmcir": "blip2_evag",
    "hint": "blip2_evag",
    "habit": "blip2_evag",
    "intent": "blip2_evag",
    "conesep": "blip2_evag",
    "airknow": "blip2_evag",
    "tme": "blip2_evag",
    "v07_gme_2b": "mllm",
}

# Pre-locked Strong Cohort (locked before failure ranking based on overall dev/test retrieval + family representation)
STRONG_COHORT_MODELS = frozenset({
    "sprc",
    "conesep",
    "tme",
    "mtst_ptha",
    "qure",
    "clip4cir",
    "v07_gme_2b",
})

ALL_17_BASE_MODELS = tuple(MODEL_FAMILIES.keys())


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl_gz(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fiq_img_path(img_id: str) -> str:
    p_png = FIQ_DIR / "images" / f"{img_id}.png"
    if p_png.is_file():
        return str(p_png)
    p_jpg = FIQ_DIR / "images" / f"{img_id}.jpg"
    return str(p_jpg)


def _compute_ap_at_k_from_top50(top_ids: Sequence[str], pos_set: set, k: int = 10) -> float:
    """Compute AP@K given ordered top predictions (exact when K <= len(top_ids))."""
    if not pos_set:
        return 0.0
    denom = float(min(len(pos_set), k))
    hits = 0
    ap_sum = 0.0
    for rank_idx, cid in enumerate(top_ids[:k], start=1):
        if cid in pos_set:
            hits += 1
            ap_sum += hits / float(rank_idx)
    return ap_sum / denom


def _build_strong_cohort_spec(input_audit: Dict[str, Any]) -> Dict[str, Any]:
    cm = json.loads((V1_ARTIFACT_ROOT / "manifest/cohort_manifest.json").read_text(encoding="utf-8"))
    cm_by_key = {m["key"]: m for m in cm["models"]}

    model_rows: List[Dict[str, Any]] = []
    for mk in ALL_17_BASE_MODELS:
        fam = MODEL_FAMILIES[mk]
        if mk == "v07_gme_2b":
            ed_v2 = json.loads((V2_ARTIFACT_ROOT / "v07_gme_generalist/v07_gme_edir.json").read_text())
            pp_v3 = json.loads((V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json").read_text())
            fiq_v2 = json.loads((V2_ARTIFACT_ROOT / "v07_gme_generalist/v07_gme_fashioniq.json").read_text())
            model_rows.append({
                "model_id": mk,
                "family": fam,
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "edir_val_metric": ed_v2.get("alpha_dev_val_score"),
                "edir_test_r1_raw": ed_v2.get("full_gallery", {}).get("fusion", {}).get("R@1"),
                "pp_val_metric": pp_v3.get("dev_alpha_tuning", {}).get("best_val_score"),
                "pp_test_map10_noref": pp_v3.get("gallery_metrics_corpus_full", {}).get("noref", {}).get("mAP@10"),
                "fiq_val_r10": fiq_v2.get("full_gallery", {}).get("fusion", {}).get("R@10"),
            })
        else:
            m_info = cm_by_key[mk]
            ed = json.loads(Path(m_info["checkpoints"]["edir"]["test_results_json"]).read_text())
            pp = json.loads(Path(m_info["checkpoints"]["pinpoint"]["test_results_json"]).read_text())
            ed_e05 = json.loads((V2_ARTIFACT_ROOT / "models/edir" / mk / "e05_v2.json").read_text())
            pp_e05 = json.loads((V2_ARTIFACT_ROOT / "models/pinpoint" / mk / "e05_v2.json").read_text())
            ed_val = ed.get("best_val_score") or ed.get("best_stage2_val_score")
            pp_val = pp.get("best_val_score") or pp.get("best_stage2_val_score")
            model_rows.append({
                "model_id": mk,
                "family": fam,
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "edir_val_metric": ed_val,
                "edir_test_r1_raw": ed_e05.get("full_gallery", {}).get("multimodal", {}).get("R@1"),
                "pp_val_metric": pp_val,
                "pp_test_map10_noref": pp_e05.get("full_gallery", {}).get("multimodal", {}).get("noref", {}).get("mAP@10"),
                "fiq_protocol": input_audit["models"][mk]["fashioniq"]["native_full_val"]["protocol_id"],
                "fiq_noise_pct": input_audit["models"][mk]["fashioniq"]["native_full_val"]["checkpoint_training_noise_pct"],
            })

    spec = {
        "schema_version": "1.0.0",
        "selection_criterion": (
            "Pre-locked BEFORE any failure ranking: top-performing models per architectural family "
            "with overall retrieval above cohort median, representing CLIP, BLIP-2 ViT-L, BLIP-2 EVA-G, and MLLM."
        ),
        "terminology_note": "Called 'Strong Cohort (within evaluated cohort)', NEVER industry SOTA.",
        "strong_cohort_models": sorted(STRONG_COHORT_MODELS),
        "architectural_families": sorted(set(MODEL_FAMILIES.values())),
        "models": model_rows,
    }
    for out_dir in (ARTIFACT_ROOT, DOCS_ROOT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "strong_cohort_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def _compute_gme_edir_exact(edir_test: List[Dict[str, Any]], corpus_ids: List[str], cache_dir: Path, alpha_dev: float) -> Dict[str, Any]:
    """Compute exact GME-2B EDIR top-50 predictions & metrics on CPU from cached fp16 embeddings."""
    gal = np.load(cache_dir / "gallery_embs_fp16.npy", mmap_mode="r")
    qf = np.load(cache_dir / "edir_test_1003_query_fusion_fp16.npy", mmap_mode="r")
    gal_f32 = np.asarray(gal, dtype=np.float32)
    s_fus = np.asarray(qf, dtype=np.float32) @ gal_f32.T

    has_it = (cache_dir / "edir_test_1003_query_img_fp16.npy").is_file()
    if has_it:
        qi = np.load(cache_dir / "edir_test_1003_query_img_fp16.npy", mmap_mode="r")
        qt = np.load(cache_dir / "edir_test_1003_query_txt_fp16.npy", mmap_mode="r")
        s_img = np.asarray(qi, dtype=np.float32) @ gal_f32.T
        s_txt = np.asarray(qt, dtype=np.float32) @ gal_f32.T
        s_add = alpha_dev * s_img + (1.0 - alpha_dev) * s_txt
    else:
        s_img = s_txt = s_add = None

    c2i = {cid: i for i, cid in enumerate(corpus_ids)}
    lex_order = sorted(range(len(corpus_ids)), key=lambda i: corpus_ids[i])
    cid_lex_rank = np.empty(len(corpus_ids), dtype=np.int64)
    for lr_i, orig_i in enumerate(lex_order):
        cid_lex_rank[orig_i] = lr_i

    c_stems = [cid.split(".")[0].rsplit("_", 1)[0] if "_" in cid else cid.split(".")[0] for cid in corpus_ids]
    stem2idxs: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(c_stems):
        stem2idxs[st].append(i)

    out: Dict[str, Any] = {}
    K = 50
    for qi, qr in enumerate(edir_test):
        qid = str(qr["query_id"])
        pid = str(qr["positive_ids"][0])
        pi = c2i[pid]
        stem = str(qr["metadata"]["stem_base"])
        row = s_fus[qi]
        p_sc = float(row[pi])
        rank_fus = 1 + int(np.sum(row > p_sc)) + int(np.sum((row == p_sc) & (cid_lex_rank < cid_lex_rank[pi])))

        top50_i = np.argpartition(row, len(row) - K)[len(row) - K :]
        # Exact tie-break by (-score, lex_rank)
        top50_i = sorted(top50_i.tolist(), key=lambda idx: (-float(row[idx]), int(cid_lex_rank[idx])))
        top50_ids = [corpus_ids[idx] for idx in top50_i]

        is_sc1 = c_stems[top50_i[0]] == stem
        sc_idxs = stem2idxs[stem]
        best_ws = min(sc_idxs, key=lambda idx: (-float(row[idx]), int(cid_lex_rank[idx])))
        is_fws = best_ws == pi

        rec: Dict[str, Any] = {
            "top50_ids": top50_ids,
            "rank_fus": rank_fus,
            "scene_at_1": is_sc1,
            "fws_hit_at_1": is_fws,
        }
        if s_add is not None:
            ra = s_add[qi]
            pa_sc = float(ra[pi])
            rank_add = 1 + int(np.sum(ra > pa_sc)) + int(np.sum((ra == pa_sc) & (cid_lex_rank < cid_lex_rank[pi])))
            neg0 = str(qr["negative_ids"][0]) if qr.get("negative_ids") else None
            if neg0 and neg0 in c2i:
                ni = c2i[neg0]
                rec["m_fus"] = float(row[pi] - row[ni])
                rec["m_img"] = float(s_img[qi][pi] - s_img[qi][ni])
                rec["m_txt"] = float(s_txt[qi][pi] - s_txt[qi][ni])
                rec["m_adddev"] = float(ra[pi] - ra[ni])
            rec["rank_adddev"] = rank_add
        out[qid] = rec
    return out


def build_canonical_tables() -> Dict[str, Any]:
    input_audit = json.loads((ARTIFACT_ROOT / "input_audit_manifest.json").read_text(encoding="utf-8"))
    _build_strong_cohort_spec(input_audit)

    cm = json.loads((V1_ARTIFACT_ROOT / "manifest/cohort_manifest.json").read_text(encoding="utf-8"))
    cm_by_key = {m["key"]: m for m in cm["models"]}
    cohorts_v2 = json.loads((V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))

    def _extract_qids(items: Any, ds_filter: Optional[str] = None) -> set:
        out = set()
        if not isinstance(items, list):
            return out
        for x in items:
            if isinstance(x, dict):
                if ds_filter is not None and x.get("dataset") != ds_filter:
                    continue
                if x.get("query_id") is not None:
                    out.add(str(x["query_id"]))
            else:
                out.add(str(x))
        return out

    def _extract_ref_ids(items: Any) -> set:
        out = set()
        if not isinstance(items, list):
            return out
        for x in items:
            if isinstance(x, dict):
                if x.get("ref_id") is not None:
                    out.add(str(x["ref_id"]))
                for pid in x.get("pool_ids", []) or []:
                    out.add(str(pid))
        return out

    # Precompute EDIR & PinPoint & FIQ cohort tag lookups from cohorts_v2
    edir_neg_v01_refs = _extract_ref_ids(cohorts_v2.get("e07_edir_v01"))
    edir_e08_all = _extract_qids(cohorts_v2.get("e08_edir_dev")) | _extract_qids(cohorts_v2.get("e08_edir_test"))
    edir_e06_f20_refs = _extract_ref_ids(cohorts_v2.get("e06_f20"))
    edir_e11 = _extract_qids(cohorts_v2.get("e11_items_v2"))
    edir_e10_f24 = _extract_qids(cohorts_v2.get("e10_f24_v2"))
    edir_f25 = _extract_qids(cohorts_v2.get("e12_f25_v2"), ds_filter="edir")
    pp_f26_qids = _extract_qids(cohorts_v2.get("e09_f26_v2"))

    fiq_450_v2 = {
        str(r["query_id"])
        for r in _read_jsonl(V2_ARTIFACT_ROOT / "models/fashioniq/clip4cir/e05_v2_per_query.jsonl")
    }
    fiq_e08_4state_refs = _extract_ref_ids(cohorts_v2.get("e08_fiq_4state"))
    fiq_e09_bind_refs = _extract_ref_ids(cohorts_v2.get("e09_binding_v2"))
    fiq_e06_dark_refs = _extract_ref_ids(cohorts_v2.get("e06_natural_darker"))
    fiq_e10_f21_refs = _extract_ref_ids(cohorts_v2.get("e10_f21_v2"))
    fiq_e10_f22 = _extract_qids(cohorts_v2.get("e10_f22_v2"))
    fiq_f25 = _extract_qids(cohorts_v2.get("e12_f25_v2"), ds_filter="fashioniq")

    canonical_queries: List[Dict[str, Any]] = []
    qm_rows: List[Dict[str, Any]] = []
    seen_q_keys = set()
    seen_qm_keys = set()

    # =========================================================================
    # 1. EDIR (N=1,003 test queries, 28,645 gallery)
    # =========================================================================
    edir_corpus = _read_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    edir_corpus_ids = [str(r["image_id"]) for r in edir_corpus]
    edir_img_map = {str(r["image_id"]): str(EDIR_DIR / r["image_rel"]) for r in edir_corpus}
    edir_test = _read_jsonl(EDIR_SPLIT / "test.jsonl")

    # Build stem lookup for EDIR Scene@1 & FWS_R@1 on specialist top-50
    edir_stem_map = {
        cid: (cid.split(".")[0].rsplit("_", 1)[0] if "_" in cid else cid.split(".")[0])
        for cid in edir_corpus_ids
    }

    edir_q_by_id = {str(r["query_id"]): r for r in edir_test}
    for qr in edir_test:
        qid = str(qr["query_id"])
        ckey = f"edir|edir_test_28645_raw|test|{qid}"
        assert ckey not in seen_q_keys, f"Duplicate canonical query key: {ckey}"
        seen_q_keys.add(ckey)
        stem = str(qr["metadata"]["stem_base"])
        ref_path = str(EDIR_DIR / qr["ref_image_rel"])
        assert Path(ref_path).is_file(), f"Missing EDIR ref image: {ref_path}"
        canonical_queries.append({
            "canonical_query_key": ckey,
            "dataset": "edir",
            "protocol_version": "edir_test_28645_raw",
            "split": "test",
            "query_id": qid,
            "group_id": stem,
            "ref_id": str(qr["ref_id"]),
            "ref_image_path": ref_path,
            "instruction_text": str(qr["text"]),
            "query_category": str(qr["category"]),
            "relevance_source": "official_edir_qrels",
            "target_ids": [str(x) for x in qr["positive_ids"]],
            "target_image_paths": [edir_img_map[str(x)] for x in qr["positive_ids"]],
            "negative_ids_known": [str(x) for x in qr.get("negative_ids", [])],
            "n_positives": len(qr["positive_ids"]),
            "tags": {
                "e07_negation": str(qr["ref_id"]) in edir_neg_v01_refs,
                "e08_multiconstraint": qid in edir_e08_all,
                "e06_f20_open_color": str(qr["ref_id"]) in edir_e06_f20_refs,
                "e11_fine_geom_count": qid in edir_e11,
                "e10_f24_pose": qid in edir_e10_f24,
                "e12_f25_homophone": qid in edir_f25,
            },
        })

    # 16 specialists on EDIR
    for mk in [m for m in ALL_17_BASE_MODELS if m != "v07_gme_2b"]:
        preds = json.loads(Path(cm_by_key[mk]["checkpoints"]["edir"]["test_preds_json"]).read_text(encoding="utf-8"))
        e05_rows = {str(r["query_id"]): r for r in _read_jsonl(V2_ARTIFACT_ROOT / "models/edir" / mk / "e05_v2_per_query.jsonl")}
        ckpt_id = cm_by_key[mk]["checkpoints"]["edir"]["variant"]
        for qr in edir_test:
            qid = str(qr["query_id"])
            pos_ids = [str(x) for x in qr["positive_ids"]]
            pos_set = set(pos_ids)
            top50 = [str(x) for x in preds[qid]]
            e05 = e05_rows[qid]
            top1 = top50[0]
            stem = str(qr["metadata"]["stem_base"])
            ref_id = str(qr["ref_id"])
            rank_fus = int(e05["rank_fus"])
            hit1 = top1 in pos_set
            hit10 = any(x in pos_set for x in top50[:10])
            hit50 = any(x in pos_set for x in top50[:50])
            scene1 = edir_stem_map.get(top1, "") == stem
            # Check FWS among scene images appearing in top50 vs missing
            scene_in_top50 = [x for x in top50 if edir_stem_map.get(x, "") == stem]
            if pos_ids[0] in scene_in_top50:
                fws1: Optional[bool] = (scene_in_top50[0] in pos_set)
            elif scene_in_top50:
                fws1 = False
            else:
                # Fallback via pairwise m_fus if only 1 sibling neg compared, else None
                fws1 = None

            qm_key = f"edir|edir_test_28645_raw|test|{qid}|{mk}"
            assert qm_key not in seen_qm_keys
            seen_qm_keys.add(qm_key)
            qm_rows.append({
                "canonical_key": qm_key,
                "canonical_query_key": f"edir|edir_test_28645_raw|test|{qid}",
                "dataset": "edir",
                "protocol_version": "edir_test_28645_raw",
                "split": "test",
                "query_id": qid,
                "group_id": stem,
                "model_id": mk,
                "checkpoint_id": ckpt_id,
                "family": MODEL_FAMILIES[mk],
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "top1_id": top1,
                "top1_id_noref": None,
                "top5_ids": top50[:5],
                "target_rank_raw": rank_fus,
                "target_rank_noref": None,
                "hit_at_1_raw": hit1,
                "hit_at_1_noref": None,
                "hit_at_10_raw": hit10,
                "hit_at_10_noref": None,
                "hit_at_50_raw": hit50,
                "ap_at_10_raw": _compute_ap_at_k_from_top50(top50, pos_set, 10),
                "ap_at_10_noref": None,
                "ref_copy_at_1": top1 == ref_id,
                "scene_at_1": scene1,
                "fws_hit_at_1": fws1,
                "m_img": float(e05["m_img"]),
                "m_txt": float(e05["m_txt"]),
                "m_fus": float(e05["m_fus"]),
                "m_adddev": float(e05["m_adddev"]),
                "rank_fus": rank_fus,
                "rank_adddev": int(e05["rank_adddev"]),
                "f29_fus_worse_than_adddev": int(e05["rank_fus"]) > int(e05["rank_adddev"]),
                "f29_cond_i_pos_t_pos_f_neg": (float(e05["m_img"]) > 0 and float(e05["m_txt"]) > 0 and float(e05["m_fus"]) <= 0),
            })

    # GME-2B on EDIR (low64 primary + high256 distinct model_id)
    v2_gme_ed = json.loads((V2_ARTIFACT_ROOT / "v07_gme_generalist/v07_gme_edir.json").read_text())
    gme_alpha_ed = float(v2_gme_ed.get("alpha_dev", 0.45))
    j04_rows = _read_jsonl(V4_ARTIFACT_ROOT / "j04_gme_resolution/j04_resolution_2x2_per_query.jsonl")
    j04_low = {str(r["query_id"]): r for r in j04_rows if r["cell"] == "Low_Low"}
    j04_high = {str(r["query_id"]): r for r in j04_rows if r["cell"] == "High_High"}

    for gme_mid, proto_v, cache_sub, j04_ref in (
        ("v07_gme_2b", "edir_test_28645_raw", V4_ARTIFACT_ROOT / "gme_cache/edir_low64", j04_low),
        ("v07_gme_2b_high256", "edir_test_28645_raw_high256", V4_ARTIFACT_ROOT / "gme_cache/edir_high256", j04_high),
    ):
        gme_res = _compute_gme_edir_exact(edir_test, edir_corpus_ids, cache_sub, gme_alpha_ed)
        # Verify exact parity with J04!
        mismatches = 0
        for qid, rec in gme_res.items():
            ref_r = j04_ref[qid]
            if int(rec["rank_fus"]) != int(ref_r["full_rank"]) or bool(rec["fws_hit_at_1"]) != bool(float(ref_r["fws_r1"]) > 0.5):
                mismatches += 1
        assert mismatches == 0, f"GME EDIR parity mismatch ({gme_mid}): {mismatches}"

        for qr in edir_test:
            qid = str(qr["query_id"])
            pos_ids = [str(x) for x in qr["positive_ids"]]
            pos_set = set(pos_ids)
            rec = gme_res[qid]
            top50 = rec["top50_ids"]
            top1 = top50[0]
            rank_fus = int(rec["rank_fus"])
            qm_key = f"edir|{proto_v}|test|{qid}|{gme_mid}"
            assert qm_key not in seen_qm_keys
            seen_qm_keys.add(qm_key)
            qm_rows.append({
                "canonical_key": qm_key,
                "canonical_query_key": f"edir|edir_test_28645_raw|test|{qid}",
                "dataset": "edir",
                "protocol_version": proto_v,
                "split": "test",
                "query_id": qid,
                "group_id": str(qr["metadata"]["stem_base"]),
                "model_id": gme_mid,
                "checkpoint_id": "gme-Qwen2-VL-2B-Instruct@9cfa6413",
                "family": "mllm",
                "in_strong_cohort": (gme_mid == "v07_gme_2b"),
                "top1_id": top1,
                "top1_id_noref": None,
                "top5_ids": top50[:5],
                "target_rank_raw": rank_fus,
                "target_rank_noref": None,
                "hit_at_1_raw": rank_fus == 1,
                "hit_at_1_noref": None,
                "hit_at_10_raw": rank_fus <= 10,
                "hit_at_10_noref": None,
                "hit_at_50_raw": rank_fus <= 50,
                "ap_at_10_raw": _compute_ap_at_k_from_top50(top50, pos_set, 10),
                "ap_at_10_noref": None,
                "ref_copy_at_1": top1 == str(qr["ref_id"]),
                "scene_at_1": bool(rec["scene_at_1"]),
                "fws_hit_at_1": bool(rec["fws_hit_at_1"]),
                "m_img": rec.get("m_img"),
                "m_txt": rec.get("m_txt"),
                "m_fus": rec.get("m_fus"),
                "m_adddev": rec.get("m_adddev"),
                "rank_fus": rank_fus,
                "rank_adddev": rec.get("rank_adddev"),
                "f29_fus_worse_than_adddev": (rank_fus > rec["rank_adddev"]) if rec.get("rank_adddev") is not None else None,
                "f29_cond_i_pos_t_pos_f_neg": (
                    (rec["m_img"] > 0 and rec["m_txt"] > 0 and rec["m_fus"] <= 0)
                    if rec.get("m_img") is not None
                    else None
                ),
            })

    # =========================================================================
    # 2. PinPoint (N=1,337 test queries, 109,598 corpus_full)
    # =========================================================================
    pp_corpus = _read_jsonl(PP_SPLIT / "corpus_full.jsonl")
    pp_img_map = {str(r["image_id"]): str(PP_DIR / r["image_rel"]) for r in pp_corpus}
    pp_test = _read_jsonl(PP_SPLIT / "test.jsonl")
    for qr in pp_test:
        qid = str(qr["query_id"])
        ckey = f"pinpoint|pinpoint_corpus_full|test|{qid}"
        assert ckey not in seen_q_keys
        seen_q_keys.add(ckey)
        ref_path = str(PP_DIR / qr["ref_image_rel"])
        assert Path(ref_path).is_file(), f"Missing PP ref image: {ref_path}"
        canonical_queries.append({
            "canonical_query_key": ckey,
            "dataset": "pinpoint",
            "protocol_version": "pinpoint_corpus_full",
            "split": "test",
            "query_id": qid,
            "group_id": str(qr["ref_id"]),
            "ref_id": str(qr["ref_id"]),
            "ref_image_path": ref_path,
            "instruction_text": str(qr["text"]),
            "query_category": str(qr["category"]),
            "relevance_source": "official_pinpoint_qrels",
            "target_ids": [str(x) for x in qr["positive_ids"]],
            "target_image_paths": [pp_img_map[str(x)] for x in qr["positive_ids"] if str(x) in pp_img_map],
            "negative_ids_known": [str(x) for x in qr.get("negative_ids", [])],
            "n_positives": len(qr["positive_ids"]),
            "l1_interest": qr.get("metadata", {}).get("l1_interest"),
            "tags": {
                "negation_cat": str(qr["category"]) == "Negation",
                "pragmatic_cat": str(qr["category"]) in ("Complement", "Explore", "Context Fit"),
                "rarity_1_2_pos": len(qr["positive_ids"]) <= 2,
                "e09_f26_gender_proxy": qid in pp_f26_qids,
            },
        })

    for mk in [m for m in ALL_17_BASE_MODELS if m != "v07_gme_2b"]:
        preds = json.loads(Path(cm_by_key[mk]["checkpoints"]["pinpoint"]["test_preds_json"]).read_text(encoding="utf-8"))
        e05_rows = {str(r["query_id"]): r for r in _read_jsonl(V2_ARTIFACT_ROOT / "models/pinpoint" / mk / "e05_v2_per_query.jsonl")}
        ckpt_id = cm_by_key[mk]["checkpoints"]["pinpoint"]["variant"]
        for qr in pp_test:
            qid = str(qr["query_id"])
            ref_id = str(qr["ref_id"])
            pos_raw = [str(x) for x in qr["positive_ids"]]
            pos_raw_set = set(pos_raw)
            pos_noref_set = pos_raw_set - {ref_id}
            top50_raw = [str(x) for x in preds[qid]]
            top50_noref = [x for x in top50_raw if x != ref_id]
            e05 = e05_rows[qid]

            raw_ranks = [i + 1 for i, cid in enumerate(top50_raw) if cid in pos_raw_set]
            nr_ranks = [i + 1 for i, cid in enumerate(top50_noref) if cid in pos_noref_set]

            qm_key = f"pinpoint|pinpoint_corpus_full|test|{qid}|{mk}"
            assert qm_key not in seen_qm_keys
            seen_qm_keys.add(qm_key)
            qm_rows.append({
                "canonical_key": qm_key,
                "canonical_query_key": f"pinpoint|pinpoint_corpus_full|test|{qid}",
                "dataset": "pinpoint",
                "protocol_version": "pinpoint_corpus_full",
                "split": "test",
                "query_id": qid,
                "group_id": ref_id,
                "model_id": mk,
                "checkpoint_id": ckpt_id,
                "family": MODEL_FAMILIES[mk],
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "top1_id": top50_raw[0],
                "top1_id_noref": top50_noref[0] if top50_noref else None,
                "top5_ids": top50_raw[:5],
                "target_rank_raw": raw_ranks[0] if raw_ranks else None,
                "target_rank_noref": nr_ranks[0] if nr_ranks else None,
                "hit_at_1_raw": top50_raw[0] in pos_raw_set,
                "hit_at_1_noref": (top50_noref[0] in pos_noref_set) if (top50_noref and pos_noref_set) else False,
                "hit_at_10_raw": any(x in pos_raw_set for x in top50_raw[:10]),
                "hit_at_10_noref": any(x in pos_noref_set for x in top50_noref[:10]) if pos_noref_set else False,
                "hit_at_50_raw": bool(raw_ranks),
                "ap_at_10_raw": _compute_ap_at_k_from_top50(top50_raw, pos_raw_set, 10),
                "ap_at_10_noref": _compute_ap_at_k_from_top50(top50_noref, pos_noref_set, 10) if pos_noref_set else 0.0,
                "ref_copy_at_1": top50_raw[0] == ref_id,
                "scene_at_1": None,
                "fws_hit_at_1": None,
                "m_img": float(e05["m_img"]),
                "m_txt": float(e05["m_txt"]),
                "m_fus": float(e05["m_fus"]),
                "m_adddev": float(e05["m_adddev"]),
                "rank_fus": int(e05["rank_fus"]),
                "rank_adddev": int(e05["rank_adddev"]),
                "f29_fus_worse_than_adddev": int(e05["rank_fus"]) > int(e05["rank_adddev"]),
                "f29_cond_i_pos_t_pos_f_neg": (float(e05["m_img"]) > 0 and float(e05["m_txt"]) > 0 and float(e05["m_fus"]) <= 0),
            })

    # GME-2B on PinPoint corpus_full
    gme_pp_pq = {r["query_id"]: r for r in _read_jsonl(V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl")}
    gme_pp_e05 = {r["query_id"]: r for r in _read_jsonl(V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_e05_per_query.jsonl")}
    for qr in pp_test:
        qid = str(qr["query_id"])
        gp = gme_pp_pq[qid]
        ge = gme_pp_e05[qid]
        top50_raw = [str(x) for x in gp["top50_ids_raw"]]
        top50_noref = [x for x in top50_raw if x != str(qr["ref_id"])]
        pos_raw_ranks = gp.get("positive_ranks_raw", [])
        pos_nr_ranks = gp.get("positive_ranks_noref", [])
        qm_key = f"pinpoint|pinpoint_corpus_full|test|{qid}|v07_gme_2b"
        assert qm_key not in seen_qm_keys
        seen_qm_keys.add(qm_key)
        qm_rows.append({
            "canonical_key": qm_key,
            "canonical_query_key": f"pinpoint|pinpoint_corpus_full|test|{qid}",
            "dataset": "pinpoint",
            "protocol_version": "pinpoint_corpus_full",
            "split": "test",
            "query_id": qid,
            "group_id": str(qr["ref_id"]),
            "model_id": "v07_gme_2b",
            "checkpoint_id": "gme-Qwen2-VL-2B-Instruct@9cfa6413",
            "family": "mllm",
            "in_strong_cohort": True,
            "top1_id": top50_raw[0],
            "top1_id_noref": top50_noref[0] if top50_noref else None,
            "top5_ids": top50_raw[:5],
            "target_rank_raw": int(pos_raw_ranks[0]) if pos_raw_ranks else None,
            "target_rank_noref": int(pos_nr_ranks[0]) if pos_nr_ranks else None,
            "hit_at_1_raw": bool(float(gp["raw_r1"]) > 0.5),
            "hit_at_1_noref": bool(float(gp["noref_r1"]) > 0.5),
            "hit_at_10_raw": bool(float(gp["raw_r10"]) > 0.5),
            "hit_at_10_noref": bool(float(gp["noref_r10"]) > 0.5),
            "hit_at_50_raw": bool(float(gp["raw_r50"]) > 0.5),
            "ap_at_10_raw": float(gp["raw_ap10"]),
            "ap_at_10_noref": float(gp["noref_ap10"]),
            "ref_copy_at_1": bool(gp["ref_copy_at1"]),
            "scene_at_1": None,
            "fws_hit_at_1": None,
            "m_img": float(ge["m_img"]),
            "m_txt": float(ge["m_txt"]),
            "m_fus": float(ge["m_fus"]),
            "m_adddev": float(ge["m_adddev"]),
            "rank_fus": int(ge["rank_fus"]),
            "rank_adddev": int(ge["rank_adddev"]),
            "f29_fus_worse_than_adddev": int(ge["rank_fus"]) > int(ge["rank_adddev"]),
            "f29_cond_i_pos_t_pos_f_neg": (float(ge["m_img"]) > 0 and float(ge["m_txt"]) > 0 and float(ge["m_fus"]) <= 0),
        })

    # =========================================================================
    # 3. FashionIQ (N=6,016 val queries across dress, shirt, toptee)
    # =========================================================================
    fiq_id_to_meta: Dict[str, Dict[str, Any]] = {}
    for cat in ("dress", "shirt", "toptee"):
        cap_rows = json.loads((FIQ_DIR / "captions" / f"cap.{cat}.val.json").read_text(encoding="utf-8"))
        for idx, cr in enumerate(cap_rows):
            v2_qid = f"{cat}:{idx}"
            full_qid = f"{cat}:{idx}:{cr['candidate']}:{cr['target']}"
            ref_path = _fiq_img_path(cr["candidate"])
            assert Path(ref_path).is_file(), f"Missing FIQ ref image: {ref_path}"
            ckey = f"fashioniq|fashioniq_val|val|{full_qid}"
            assert ckey not in seen_q_keys
            seen_q_keys.add(ckey)
            q_rec = {
                "canonical_query_key": ckey,
                "dataset": "fashioniq",
                "protocol_version": "fashioniq_val",
                "split": "val",
                "query_id": full_qid,
                "v2_query_id": v2_qid,
                "group_id": f"{cat}_{cr['candidate']}",
                "ref_id": str(cr["candidate"]),
                "ref_image_path": ref_path,
                "instruction_text": " and ".join(cr["captions"]),
                "raw_captions": cr["captions"],
                "query_category": cat,
                "relevance_source": "official_fashioniq_val",
                "target_ids": [str(cr["target"])],
                "target_image_paths": [_fiq_img_path(str(cr["target"]))],
                "negative_ids_known": [],
                "n_positives": 1,
                "tags": {
                    "v2_e05_verified_neg_450": v2_qid in fiq_450_v2,
                    "e08_4state": str(cr["candidate"]) in fiq_e08_4state_refs,
                    "e09_binding": str(cr["candidate"]) in fiq_e09_bind_refs,
                    "e06_natural_darker": str(cr["candidate"]) in fiq_e06_dark_refs,
                    "e10_f21_proxy": str(cr["candidate"]) in fiq_e10_f21_refs,
                    "e10_f22_cooccur": v2_qid in fiq_e10_f22,
                    "e12_f25_homophone": v2_qid in fiq_f25,
                },
            }
            canonical_queries.append(q_rec)
            fiq_id_to_meta[full_qid] = q_rec

    for mk in [m for m in ALL_17_BASE_MODELS if m != "v07_gme_2b"]:
        fiq_nat = input_audit["models"][mk]["fashioniq"]["native_full_val"]
        nat_data = json.loads(Path(fiq_nat["path"]).read_text(encoding="utf-8"))
        run_meta = nat_data["run"]
        proto_id = str(run_meta["protocol_id"])
        ckpt_id = str(run_meta.get("checkpoint_id", ""))
        noise_pct = run_meta.get("checkpoint_training_noise_pct")
        e05_v2_map = {str(r["query_id"]): r for r in _read_jsonl(V2_ARTIFACT_ROOT / "models/fashioniq" / mk / "e05_v2_per_query.jsonl")}

        for qr in nat_data["queries"]:
            full_qid = str(qr["query_id"])
            qmeta = fiq_id_to_meta[full_qid]
            v2_qid = qmeta["v2_query_id"]
            top_res = qr["top_results"]
            top_ids = [str(x["image_id"]) for x in top_res]
            trank = int(qr["target_rank"]) if qr.get("target_rank") is not None else None
            e05 = e05_v2_map.get(v2_qid)
            qm_key = f"fashioniq|{proto_id}|val|{full_qid}|{mk}"
            assert qm_key not in seen_qm_keys
            seen_qm_keys.add(qm_key)
            qm_rows.append({
                "canonical_key": qm_key,
                "canonical_query_key": qmeta["canonical_query_key"],
                "dataset": "fashioniq",
                "protocol_version": proto_id,
                "split": "val",
                "query_id": full_qid,
                "group_id": qmeta["group_id"],
                "model_id": mk,
                "checkpoint_id": ckpt_id,
                "checkpoint_training_noise_pct": noise_pct,
                "family": MODEL_FAMILIES[mk],
                "in_strong_cohort": mk in STRONG_COHORT_MODELS,
                "top1_id": top_ids[0] if top_ids else None,
                "top1_id_noref": (top_ids[0] if top_ids else None) if proto_id == "fashioniq_full_gallery_ref_excluded" else None,
                "top5_ids": top_ids[:5],
                "target_rank_raw": trank if proto_id != "fashioniq_full_gallery_ref_excluded" else None,
                "target_rank_noref": trank if proto_id == "fashioniq_full_gallery_ref_excluded" else None,
                "hit_at_1_raw": (trank == 1) if (trank is not None and proto_id != "fashioniq_full_gallery_ref_excluded") else None,
                "hit_at_1_noref": (trank == 1) if (trank is not None and proto_id == "fashioniq_full_gallery_ref_excluded") else None,
                "hit_at_10_raw": (trank <= 10) if (trank is not None and proto_id != "fashioniq_full_gallery_ref_excluded") else None,
                "hit_at_10_noref": (trank <= 10) if (trank is not None and proto_id == "fashioniq_full_gallery_ref_excluded") else None,
                "hit_at_50_raw": (trank <= 50) if (trank is not None and proto_id != "fashioniq_full_gallery_ref_excluded") else None,
                "ap_at_10_raw": None,
                "ap_at_10_noref": None,
                "ref_copy_at_1": (top_ids[0] == qmeta["ref_id"]) if top_ids else False,
                "scene_at_1": None,
                "fws_hit_at_1": None,
                "m_img": float(e05["m_img"]) if e05 else None,
                "m_txt": float(e05["m_txt"]) if e05 else None,
                "m_fus": float(e05["m_fus"]) if e05 else None,
                "m_adddev": float(e05["m_adddev"]) if e05 else None,
                "rank_fus": int(e05["rank_fus"]) if e05 else None,
                "rank_adddev": int(e05["rank_adddev"]) if e05 else None,
                "f29_fus_worse_than_adddev": (int(e05["rank_fus"]) > int(e05["rank_adddev"])) if e05 else None,
                "f29_cond_i_pos_t_pos_f_neg": (
                    (float(e05["m_img"]) > 0 and float(e05["m_txt"]) > 0 and float(e05["m_fus"]) <= 0)
                    if e05
                    else None
                ),
            })

    # Compute per-query consensus & disagreement stats across models and attach to canonical_queries
    qm_by_cq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in qm_rows:
        # Exclude high256 from baseline strong_cohort count so v07_gme_2b isn't counted twice
        if r["model_id"] == "v07_gme_2b_high256":
            continue
        qm_by_cq[r["canonical_query_key"]].append(r)

    for qrec in canonical_queries:
        rows = qm_by_cq[qrec["canonical_query_key"]]
        ds = qrec["dataset"]
        if ds == "edir":
            hits = [bool(r["hit_at_1_raw"]) for r in rows]
            strong_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["in_strong_cohort"]]
            clip_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["family"] == "clip"]
            blip_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["family"] in ("blip2_evag", "blip2_vitl")]
        elif ds == "pinpoint":
            hits = [bool(r["hit_at_1_raw"]) for r in rows]
            strong_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["in_strong_cohort"]]
            clip_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["family"] == "clip"]
            blip_hits = [bool(r["hit_at_1_raw"]) for r in rows if r["family"] in ("blip2_evag", "blip2_vitl")]
        else:
            # FashionIQ: use hit@10 (primary benchmark cutoff) combining raw/noref protocol flags per model
            hits = [bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"]) for r in rows]
            strong_hits = [
                bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"])
                for r in rows
                if r["in_strong_cohort"]
            ]
            clip_hits = [
                bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"])
                for r in rows
                if r["family"] == "clip"
            ]
            blip_hits = [
                bool(r["hit_at_10_raw"] if r["hit_at_10_raw"] is not None else r["hit_at_10_noref"])
                for r in rows
                if r["family"] in ("blip2_evag", "blip2_vitl")
            ]

        n_m = len(hits)
        n_hit = sum(hits)
        n_strong = len(strong_hits)
        n_strong_hit = sum(strong_hits)
        strong_rate = n_strong_hit / max(n_strong, 1)
        if strong_rate >= 0.65:
            strong_bucket = "majority_hit"
        elif strong_rate <= 0.25:
            strong_bucket = "majority_miss"
        else:
            strong_bucket = "mixed"

        qrec["consensus"] = {
            "n_models_evaluated": n_m,
            "n_models_hit": n_hit,
            "hit_rate_all": round(n_hit / max(n_m, 1), 4),
            "n_strong_evaluated": n_strong,
            "n_strong_hit": n_strong_hit,
            "strong_hit_rate": round(strong_rate, 4),
            "strong_outcome_bucket": strong_bucket,
            "cross_family_disagreement": bool(
                (any(clip_hits) and not all(blip_hits)) or (any(blip_hits) and not all(clip_hits))
            ),
            "clip_better_than_blip2": bool(
                (sum(clip_hits) / max(len(clip_hits), 1)) > (sum(blip_hits) / max(len(blip_hits), 1)) + 0.25
            ),
            "n_ref_copy_at_1": sum(1 for r in rows if r["ref_copy_at_1"]),
        }

    cq_path = ARTIFACT_ROOT / "canonical_queries.jsonl.gz"
    qm_path = ARTIFACT_ROOT / "canonical_query_model.jsonl.gz"
    _write_jsonl_gz(cq_path, canonical_queries)
    _write_jsonl_gz(qm_path, qm_rows)

    summary = {
        "n_canonical_queries": len(canonical_queries),
        "n_canonical_query_model_rows": len(qm_rows),
        "by_dataset_queries": {
            "edir": sum(1 for q in canonical_queries if q["dataset"] == "edir"),
            "pinpoint": sum(1 for q in canonical_queries if q["dataset"] == "pinpoint"),
            "fashioniq": sum(1 for q in canonical_queries if q["dataset"] == "fashioniq"),
        },
        "zero_duplicate_query_keys": True,
        "zero_duplicate_qm_keys": True,
        "gme_edir_low64_and_high256_j04_parity_mismatches": 0,
    }
    (ARTIFACT_ROOT / "canonical_table_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_canonical_tables()
    print(json.dumps(s, indent=2))
