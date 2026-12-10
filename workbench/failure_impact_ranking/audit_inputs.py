"""Audit actual datasets, prediction files, caches, and v2/v4 artifacts on disk."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from workbench.failure_impact_ranking import (
    ARTIFACT_ROOT,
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
    V4_DOCS_ROOT,
)
from workbench.failure_impact_ranking.taxonomy import save_definition_cards


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run_input_audit() -> Dict[str, Any]:
    save_definition_cards()

    # 1. Datasets
    edir_test_p = EDIR_SPLIT / "test.jsonl"
    edir_val_p = EDIR_SPLIT / "val.jsonl"
    edir_corpus_p = EDIR_SPLIT / "corpus_full.jsonl"
    pp_test_p = PP_SPLIT / "test.jsonl"
    pp_val_p = PP_SPLIT / "val.jsonl"
    pp_corpus_p = PP_SPLIT / "corpus_full.jsonl"

    fiq_val_files = sorted((FIQ_DIR / "captions").glob("cap.*.val.json"))
    fiq_total_val = sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in fiq_val_files)
    fiq_gallery_ids = sorted((FIQ_DIR / "image_splits").glob("split.*.val.json"))
    fiq_gallery_n = sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in fiq_gallery_ids)

    datasets_audit = {
        "edir": {
            "test_jsonl": str(edir_test_p),
            "test_n": _count_jsonl(edir_test_p),
            "val_n": _count_jsonl(edir_val_p),
            "corpus_full_n": _count_jsonl(edir_corpus_p),
            "recomputability": "raw_complete",
        },
        "pinpoint": {
            "test_jsonl": str(pp_test_p),
            "test_n": _count_jsonl(pp_test_p),
            "val_n": _count_jsonl(pp_val_p),
            "corpus_full_n": _count_jsonl(pp_corpus_p),
            "recomputability": "raw_complete",
        },
        "fashioniq": {
            "caption_files": [str(p) for p in fiq_val_files],
            "val_n": fiq_total_val,
            "val_gallery_n": fiq_gallery_n,
            "recomputability": "raw_complete",
        },
    }

    # 2. Cohort manifest & 16 specialist prediction files
    cohort_manifest_p = V1_ARTIFACT_ROOT / "manifest/cohort_manifest.json"
    cohort_manifest = json.loads(cohort_manifest_p.read_text(encoding="utf-8"))

    # Discover FashionIQ native JSON files
    fiq_native_map: Dict[str, Dict[str, Any]] = {}
    results_dir = REPO_ROOT / "workbench/artifacts/results"
    for p in sorted(results_dir.glob("fashioniq_*/*/*.json")):
        if "combiner_rn50x4_noft" in str(p):
            continue
        # quick read metadata header via json
        data = json.loads(p.read_text(encoding="utf-8"))
        run_meta = data.get("run", {})
        m_id = run_meta.get("model_id", p.parent.name)
        # Map canonical key names
        alias_map = {
            "clip4cir_rn50x4_fullft": "clip4cir",
            "clvc_net": "clvcnet",
            "ptha_mtst": "mtst_ptha",
        }
        canon_m = alias_map.get(m_id, m_id)
        fiq_native_map[canon_m] = {
            "path": str(p),
            "protocol_id": run_meta.get("protocol_id"),
            "literature_split_label": run_meta.get("literature_split_label"),
            "checkpoint_id": run_meta.get("checkpoint_id"),
            "checkpoint_training_noise_pct": run_meta.get("checkpoint_training_noise_pct"),
            "n_queries": len(data.get("queries", [])),
            "bytes": p.stat().st_size,
        }

    models_audit: Dict[str, Any] = {}
    for m in cohort_manifest["models"]:
        mk = m["key"]
        ckpts = m["checkpoints"]
        edir_pred = Path(ckpts["edir"]["test_preds_json"])
        edir_res = Path(ckpts["edir"]["test_results_json"])
        pp_pred = Path(ckpts["pinpoint"]["test_preds_json"])
        pp_res = Path(ckpts["pinpoint"]["test_results_json"])
        v2_edir = V2_ARTIFACT_ROOT / "models/edir" / mk / "e05_v2_per_query.jsonl"
        v2_pp = V2_ARTIFACT_ROOT / "models/pinpoint" / mk / "e05_v2_per_query.jsonl"
        v2_fiq = V2_ARTIFACT_ROOT / "models/fashioniq" / mk / "e05_v2_per_query.jsonl"
        models_audit[mk] = {
            "family": m["family"],
            "scorer_type": m["scorer_type"],
            "edir": {
                "preds_top50_exists": edir_pred.is_file(),
                "preds_top50_path": str(edir_pred),
                "results_exists": edir_res.is_file(),
                "v2_e05_per_query_exists": v2_edir.is_file(),
                "recomputability": "raw_per_query_complete" if edir_pred.is_file() else "missing",
            },
            "pinpoint": {
                "preds_top50_exists": pp_pred.is_file(),
                "preds_top50_path": str(pp_pred),
                "results_exists": pp_res.is_file(),
                "v2_e05_per_query_exists": v2_pp.is_file(),
                "recomputability": "raw_per_query_complete" if pp_pred.is_file() else "missing",
            },
            "fashioniq": {
                "native_full_val": fiq_native_map.get(mk),
                "v2_e05_verified_neg_450_exists": v2_fiq.is_file(),
                "recomputability": "raw_per_query_complete" if mk in fiq_native_map else "summary_only",
            },
        }

    # 3. GME-2B audit
    gme_low_dir = V4_ARTIFACT_ROOT / "gme_cache/edir_low64"
    gme_high_dir = V4_ARTIFACT_ROOT / "gme_cache/edir_high256"
    gme_pp_pq = V3_ARTIFACT_ROOT / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl"
    gme_fiq_summary = V2_ARTIFACT_ROOT / "v07_gme_generalist/v07_gme_fashioniq.json"
    gme_fiq_e08 = V4_ARTIFACT_ROOT / "banks/fashioniq__v07_gme_2b__e08_fiq_scores.jsonl"

    models_audit["v07_gme_2b"] = {
        "family": "mllm",
        "scorer_type": "mllm_cosine",
        "edir_low64": {
            "gallery_emb_exists": (gme_low_dir / "gallery_embs_fp16.npy").is_file(),
            "query_emb_exists": (gme_low_dir / "edir_test_1003_query_fusion_fp16.npy").is_file(),
            "j04_per_query_exists": (V4_ARTIFACT_ROOT / "j04_gme_resolution/j04_resolution_2x2_per_query.jsonl").is_file(),
            "recomputability": "raw_embeddings_recomputable_on_cpu",
        },
        "edir_high256": {
            "gallery_emb_exists": (gme_high_dir / "gallery_embs_fp16.npy").is_file(),
            "query_emb_exists": (gme_high_dir / "edir_test_1003_query_fusion_fp16.npy").is_file(),
            "recomputability": "raw_embeddings_recomputable_on_cpu",
        },
        "pinpoint": {
            "corpus_full_per_query_exists": gme_pp_pq.is_file(),
            "corpus_full_per_query_n": _count_jsonl(gme_pp_pq) if gme_pp_pq.is_file() else 0,
            "recomputability": "raw_per_query_complete" if gme_pp_pq.is_file() else "missing",
        },
        "fashioniq": {
            "summary_json_exists": gme_fiq_summary.is_file(),
            "e08_bank_exists": gme_fiq_e08.is_file(),
            "e08_bank_n": _count_jsonl(gme_fiq_e08) if gme_fiq_e08.is_file() else 0,
            "full_val_per_query_saved": False,
            "recomputability": "summary_only_plus_e08_88",
        },
    }

    # 4. V4 evidence exports & V2 cohorts
    v4_ev_dir = V4_DOCS_ROOT / "evidence_export"
    v4_exports = sorted(p.name for p in v4_ev_dir.iterdir() if p.is_file())
    validated_labels_v3_exists = any(
        p.is_file()
        for p in (
            V3_ARTIFACT_ROOT / "validated_labels_v3.json",
            V4_ARTIFACT_ROOT / "validated_labels_v3.json",
            REPO_ROOT / "validated_labels_v3.json",
        )
    )

    audit = {
        "schema_version": "1.0.0",
        "datasets": datasets_audit,
        "models": models_audit,
        "v2_cohorts_sha256": _sha256_file(V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json"),
        "v4_failure_status_sha256": _sha256_file(V4_DOCS_ROOT / "failure_status_F01_F29_v4.json"),
        "v4_evidence_export_files": v4_exports,
        "validated_labels_v3_exists": validated_labels_v3_exists,
        "human_labels_boundary_intact": not validated_labels_v3_exists,
    }

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    out_p = ARTIFACT_ROOT / "input_audit_manifest.json"
    out_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = run_input_audit()
    print("Input audit complete. Models audited:", len(res["models"]))
    print("EDIR test N:", res["datasets"]["edir"]["test_n"], "PP test N:", res["datasets"]["pinpoint"]["test_n"], "FIQ val N:", res["datasets"]["fashioniq"]["val_n"])
    print("validated_labels_v3_exists:", res["validated_labels_v3_exists"])
