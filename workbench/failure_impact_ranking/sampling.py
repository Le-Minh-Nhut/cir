"""Deterministic stratified + diagnostic sampling (n~300) and blind candidate pool builder."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from workbench.failure_impact_ranking import (
    ARTIFACT_ROOT,
    DOCS_ROOT,
    EDIR_DIR,
    EDIR_SPLIT,
    FIQ_DIR,
    PP_DIR,
    PP_SPLIT,
    SEED,
    V2_ARTIFACT_ROOT,
)
from workbench.failure_impact_ranking.canonical_table import read_jsonl_gz

REP_REPRESENTATIVE_TARGET = 180  # 60 EDIR + 60 PinPoint + 60 FashionIQ
REP_DIAGNOSTIC_TARGET = 120
POOL_REP_MODELS = ("clip4cir", "dcnet", "qure", "sprc", "conesep", "v07_gme_2b")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fiq_img_path(img_id: str) -> str:
    p_png = FIQ_DIR / "images" / f"{img_id}.png"
    if p_png.is_file():
        return str(p_png)
    return str(FIQ_DIR / "images" / f"{img_id}.jpg")


def _edir_coarse_cat(cat: str) -> str:
    c = cat.lower()
    if c in ("color", "material", "texture", "style", "time", "weather", "lighting"):
        return "attr_appear"
    if c in ("add", "addition", "remove", "replace", "swap", "attribute"):
        return "object_edit"
    if c in ("shape", "spatial", "viewpoint", "pose", "action", "count"):
        return "geom_spatial"
    return "complex_other"


def _allocate_strata_counts(strata_sizes: Dict[str, int], total_n: int, min_per_stratum: int = 2) -> Dict[str, int]:
    """Proportional allocation with Hamilton rounding and guaranteed loop termination."""
    total_pop = sum(strata_sizes.values())
    assert total_pop >= total_n
    if len(strata_sizes) * min_per_stratum > total_n:
        min_per_stratum = 1 if len(strata_sizes) <= total_n else 0
    raw = {k: (v / total_pop) * total_n for k, v in strata_sizes.items()}
    alloc = {k: max(min_per_stratum, min(strata_sizes[k], int(raw[k]))) for k in strata_sizes}
    # Adjust to hit exact total_n with bounded guard
    diff = total_n - sum(alloc.values())
    max_iters = (abs(diff) + 1) * max(len(strata_sizes), 1) * 4
    iters = 0
    if diff > 0:
        order = sorted(strata_sizes.keys(), key=lambda k: -(raw[k] - alloc[k]))
        idx = 0
        while diff > 0:
            iters += 1
            if iters > max_iters:
                raise RuntimeError("Failed to allocate strata counts upward")
            k = order[idx % len(order)]
            if alloc[k] < strata_sizes[k]:
                alloc[k] += 1
                diff -= 1
            idx += 1
    elif diff < 0:
        order = sorted(strata_sizes.keys(), key=lambda k: (raw[k] - alloc[k]))
        idx = 0
        while diff < 0:
            iters += 1
            if iters > max_iters:
                raise RuntimeError("Failed to allocate strata counts downward")
            k = order[idx % len(order)]
            if alloc[k] > min_per_stratum:
                alloc[k] -= 1
                diff += 1
            idx += 1
    assert sum(alloc.values()) == total_n
    return alloc


def _stratified_sample_dataset(
    queries: List[Dict[str, Any]],
    n_target: int,
    stratum_fn,
    rng: random.Random,
    min_cell_pop: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stratified simple random sampling without replacement with exact inclusion probabilities."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in queries:
        buckets[str(stratum_fn(q))].append(q)

    # Merge tiny cells < min_cell_pop into parent outcome bucket
    merged: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s_key, items in buckets.items():
        if len(items) < min_cell_pop:
            parent = s_key.split("|")[0] + "|_merged_other"
            merged[parent].extend(items)
        else:
            merged[s_key].extend(items)

    # Second pass merge if merged cell still < min_cell_pop
    final_strata: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s_key, items in merged.items():
        if len(items) < min_cell_pop:
            final_strata["_merged_small"].extend(items)
        else:
            final_strata[s_key].extend(items)

    sizes = {k: len(v) for k, v in sorted(final_strata.items())}
    alloc = _allocate_strata_counts(sizes, n_target, min_per_stratum=2)

    sampled: List[Dict[str, Any]] = []
    strata_meta: Dict[str, Any] = {}
    for s_key in sorted(final_strata.keys()):
        pop_list = sorted(final_strata[s_key], key=lambda x: x["canonical_query_key"])
        N_h = len(pop_list)
        n_h = alloc[s_key]
        pi_h = n_h / float(N_h)
        w_h = N_h / float(n_h)
        picks = rng.sample(pop_list, n_h)
        for q in picks:
            sampled.append({
                "query": q,
                "stratum_id": s_key,
                "N_h": N_h,
                "n_h": n_h,
                "inclusion_prob": pi_h,
                "weight": w_h,
            })
        strata_meta[s_key] = {"N_h": N_h, "n_h": n_h, "inclusion_prob": pi_h, "weight": w_h}

    return sampled, strata_meta


def build_sample_and_pools() -> Dict[str, Any]:
    rng = random.Random(SEED)
    canonical_queries = read_jsonl_gz(ARTIFACT_ROOT / "canonical_queries.jsonl.gz")
    qm_rows = read_jsonl_gz(ARTIFACT_ROOT / "canonical_query_model.jsonl.gz")

    # Index representative model predictions per canonical_query_key
    preds_by_cq: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in qm_rows:
        if r["model_id"] in POOL_REP_MODELS:
            preds_by_cq[r["canonical_query_key"]][r["model_id"]] = r

    # Build full image-path resolvers
    edir_img_map = {
        str(r["image_id"]): str(EDIR_DIR / r["image_rel"])
        for r in _read_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    }
    pp_img_map = {
        str(r["image_id"]): str(PP_DIR / r["image_rel"])
        for r in _read_jsonl(PP_SPLIT / "corpus_full.jsonl")
    }

    def resolve_img(ds: str, img_id: str) -> Optional[str]:
        if ds == "edir":
            p = edir_img_map.get(img_id)
        elif ds == "pinpoint":
            p = pp_img_map.get(img_id)
        else:
            p = _fiq_img_path(img_id)
        if p and Path(p).is_file():
            return p
        return None

    by_ds = {
        "edir": [q for q in canonical_queries if q["dataset"] == "edir"],
        "pinpoint": [q for q in canonical_queries if q["dataset"] == "pinpoint"],
        "fashioniq": [q for q in canonical_queries if q["dataset"] == "fashioniq"],
    }

    # 1. Stratified Representative Probability Sample (n = 180)
    ed_rep, ed_strata = _stratified_sample_dataset(
        by_ds["edir"], 60, lambda q: f"{q['consensus']['strong_outcome_bucket']}|{_edir_coarse_cat(q['query_category'])}", rng, min_cell_pop=15
    )
    pp_rep, pp_strata = _stratified_sample_dataset(
        by_ds["pinpoint"], 60, lambda q: f"{q['consensus']['strong_outcome_bucket']}|{q['query_category']}", rng, min_cell_pop=20
    )
    fiq_rep, fiq_strata = _stratified_sample_dataset(
        by_ds["fashioniq"], 60, lambda q: f"{q['query_category']}|{q['consensus']['strong_outcome_bucket']}", rng, min_cell_pop=20
    )

    rep_items = ed_rep + pp_rep + fiq_rep
    rep_keys = {item["query"]["canonical_query_key"] for item in rep_items}

    # 2. Diagnostic Purposive Sample (n = 120, disjoint from rep_keys, F29-neutral)
    cohorts_v2 = json.loads((V2_ARTIFACT_ROOT / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    gaze_test_qids = {
        str(x["query_id"]) if isinstance(x, dict) else str(x)
        for x in cohorts_v2.get("e04_edir_genuine_gaze_test", [])
    }

    remaining = [q for q in canonical_queries if q["canonical_query_key"] not in rep_keys]
    remaining.sort(key=lambda q: q["canonical_query_key"])

    diag_items: List[Dict[str, Any]] = []
    diag_keys = set()

    def _add_diag(q_list: List[Dict[str, Any]], reason: str, cap: int) -> int:
        added = 0
        for q in q_list:
            if added >= cap:
                break
            ck = q["canonical_query_key"]
            if ck in rep_keys or ck in diag_keys:
                continue
            diag_keys.add(ck)
            diag_items.append({"query": q, "diag_reason": reason})
            added += 1
        return added

    # Bucket A (~70): under-covered failure candidates across deterministic tags/cohorts
    tag_quotas = [
        ("f23_gaze_candidate", [q for q in remaining if q["dataset"] == "edir" and (q["query_id"] in gaze_test_qids or "gaze" in q["instruction_text"].lower() or "looking" in q["instruction_text"].lower())], 5),
        ("f01_negation_pp", [q for q in remaining if q["dataset"] == "pinpoint" and q["tags"].get("negation_cat")], 8),
        ("f01_negation_edir", [q for q in remaining if q["dataset"] == "edir" and q["tags"].get("e07_negation")], 6),
        ("f04_multiconstraint_edir", [q for q in remaining if q["dataset"] == "edir" and q["tags"].get("e08_multiconstraint")], 8),
        ("f04_f06_4state_fiq", [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("e08_4state")], 6),
        ("f05_binding_fiq", [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("e09_binding")], 6),
        ("f07_relative_fiq", [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("e06_natural_darker")], 6),
        ("f20_open_color_edir", [q for q in remaining if q["dataset"] == "edir" and q["tags"].get("e06_f20_open_color")], 6),
        ("f08_f09_f10_e11_edir", [q for q in remaining if q["dataset"] == "edir" and q["tags"].get("e11_fine_geom_count")], 8),
        ("f12_f13_pragmatic_pp", [q for q in remaining if q["dataset"] == "pinpoint" and q["tags"].get("pragmatic_cat")], 8),
        ("f21_presentation_fiq", [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("e10_f21_proxy")], 6),
        ("f22_cooccur_fiq", [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("e10_f22_cooccur")], 6),
        ("f24_pose_edir", [q for q in remaining if q["dataset"] == "edir" and q["tags"].get("e10_f24_pose")], 6),
        ("f25_homophone", [q for q in remaining if q["tags"].get("e12_f25_homophone")], 6),
        ("f26_gender_pp", [q for q in remaining if q["dataset"] == "pinpoint" and q["tags"].get("e09_f26_gender_proxy")], 6),
    ]
    for reason, cand_list, cap in tag_quotas:
        shuffled = list(cand_list)
        rng.shuffle(shuffled)
        _add_diag(shuffled, reason, cap)

    # Bucket B (~25): high cross-family disagreement (balanced across datasets)
    for ds in ("edir", "pinpoint", "fashioniq"):
        disagree_ds = [
            q for q in remaining
            if q["dataset"] == ds and q["consensus"]["cross_family_disagreement"]
        ]
        rng.shuffle(disagree_ds)
        _add_diag(disagree_ds, f"cross_family_disagreement_{ds}", 8)

    # Bucket C (fill to 120): rare-pos PinPoint, FIQ verified-neg misses, EDIR mixed/hard misses
    need = REP_DIAGNOSTIC_TARGET - len(diag_items)
    if need > 0:
        hard_pool = (
            [q for q in remaining if q["dataset"] == "pinpoint" and q["tags"].get("rarity_1_2_pos")][:20]
            + [q for q in remaining if q["dataset"] == "fashioniq" and q["tags"].get("v2_e05_verified_neg_450") and q["consensus"]["strong_hit_rate"] < 0.5][:20]
            + [q for q in remaining if q["dataset"] == "edir" and q["consensus"]["strong_outcome_bucket"] == "majority_miss"][:20]
        )
        rng.shuffle(hard_pool)
        _add_diag(hard_pool, "hard_or_rare_target", need)

    need = REP_DIAGNOSTIC_TARGET - len(diag_items)
    if need > 0:
        fallback = [q for q in remaining if q["canonical_query_key"] not in diag_keys]
        rng.shuffle(fallback)
        _add_diag(fallback, "diagnostic_fill", need)

    assert len(rep_items) == REP_REPRESENTATIVE_TARGET, f"Expected 180 rep, got {len(rep_items)}"
    assert len(diag_items) == REP_DIAGNOSTIC_TARGET, f"Expected 120 diag, got {len(diag_items)}"
    assert not (rep_keys & diag_keys), "Representative and diagnostic samples must stay disjoint"

    # Build combined 300 blind pools
    combined: List[Dict[str, Any]] = []
    for item in rep_items:
        combined.append({
            "query": item["query"],
            "sample_design": "representative_prob",
            "stratum_id": item["stratum_id"],
            "N_h": item["N_h"],
            "n_h": item["n_h"],
            "inclusion_prob": item["inclusion_prob"],
            "weight": item["weight"],
            "diag_reason": None,
        })
    for item in diag_items:
        combined.append({
            "query": item["query"],
            "sample_design": "diagnostic_purposive",
            "stratum_id": None,
            "N_h": None,
            "n_h": None,
            "inclusion_prob": None,
            "weight": None,
            "diag_reason": item["diag_reason"],
        })

    # Shuffle combined order when assigning q_0001..q_0300 blind IDs so sample_design isn't inferable from ID
    rng.shuffle(combined)

    pools_out: List[Dict[str, Any]] = []
    unblinding_key: Dict[str, Any] = {}

    for idx, entry in enumerate(combined, start=1):
        q = entry["query"]
        ds = q["dataset"]
        cq_key = q["canonical_query_key"]
        q_blind = f"q_{idx:04d}"

        # Build deduplicated candidate pool: official targets (max 2) + representative model top-1s (+ top-2/3 fill if <3)
        cand_sources: Dict[str, List[str]] = defaultdict(list)
        cand_ids_ordered: List[str] = []

        def _add_cand(img_id: str, src_tag: str) -> None:
            if not img_id or img_id == q["ref_id"]:
                # Include ref_id ONLY if a model actually predicted ref_id as top1! (So F02 ref-copy is detectable!)
                if not src_tag.startswith("model_top1:"):
                    return
            if resolve_img(ds, img_id) is None:
                return
            if img_id not in cand_sources:
                cand_ids_ordered.append(img_id)
            cand_sources[img_id].append(src_tag)

        # Official targets (1 primary target; 2nd target added only if room after rep top1s)
        if q["target_ids"]:
            _add_cand(str(q["target_ids"][0]), "official_target")

        # Model top-1 predictions in priority order across 5 architectural families
        m_preds = preds_by_cq.get(cq_key, {})
        for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"):
            if mk in m_preds and m_preds[mk].get("top1_id"):
                _add_cand(str(m_preds[mk]["top1_id"]), f"model_top1:{mk}")

        if len(q["target_ids"]) > 1 and len(cand_ids_ordered) < 5:
            _add_cand(str(q["target_ids"][1]), "official_target")

        # Ensure at least 3 candidates when possible by checking top5_ids of strong models
        if len(cand_ids_ordered) < 3:
            for mk in ("sprc", "conesep", "clip4cir", "v07_gme_2b"):
                if mk in m_preds:
                    for alt_id in m_preds[mk].get("top5_ids", [])[1:]:
                        _add_cand(str(alt_id), f"model_top5:{mk}")
                        if len(cand_ids_ordered) >= 4:
                            break
                if len(cand_ids_ordered) >= 4:
                    break

        # Freeze raw batches in exact 5e27fb9 order so batch_idx=0 (head <=5) and
        # batch_idx=1 (raw overflow) keep 100% of existing Codex judgments valid.
        raw_head_ids = list(cand_ids_ordered[:5])
        raw_overflow_ids = list(cand_ids_ordered[5:])

        # Append any missing PinPoint (or other protocol) noref top-1 predictions cleanly into tail batch(es)
        for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b"):
            if mk in m_preds and m_preds[mk].get("top1_id_noref"):
                _add_cand(str(m_preds[mk]["top1_id_noref"]), f"model_top1_noref:{mk}")

        noref_extra_ids = list(cand_ids_ordered[len(raw_head_ids) + len(raw_overflow_ids) :])
        candidate_batches: List[List[str]] = [raw_head_ids]
        if raw_overflow_ids:
            candidate_batches.append(raw_overflow_ids)
        for off_i in range(0, len(noref_extra_ids), 5):
            candidate_batches.append(noref_extra_ids[off_i : off_i + 5])

        pool_set = set(cand_ids_ordered)
        model_top1_covered = {
            mk: (str(m_preds[mk]["top1_id"]) in pool_set)
            for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b")
            if mk in m_preds and m_preds[mk].get("top1_id")
        }
        model_top1_noref_covered = {
            mk: (str(m_preds[mk]["top1_id_noref"]) in pool_set)
            for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b")
            if mk in m_preds and m_preds[mk].get("top1_id_noref")
        }
        assert all(model_top1_covered.values()), f"Truncated representative model top-1 on {cq_key}: {model_top1_covered}"
        assert all(model_top1_noref_covered.values()), f"Truncated representative model noref top-1 on {cq_key}: {model_top1_noref_covered}"
        candidates_list = [
            {"image_id": cid, "image_path": resolve_img(ds, cid)}
            for cid in cand_ids_ordered
        ]

        pools_out.append({
            "query_id_blind": q_blind,
            "canonical_query_key": cq_key,
            "dataset": ds,
            "protocol_version": q["protocol_version"],
            "split": q["split"],
            "query_id": q["query_id"],
            "group_id": q["group_id"],
            "ref_id": q["ref_id"],
            "ref_image_path": q["ref_image_path"],
            "instruction_text": q["instruction_text"],
            "query_category": q["query_category"],
            "sample_design": entry["sample_design"],
            "stratum_id": entry["stratum_id"],
            "inclusion_prob": entry["inclusion_prob"],
            "weight": entry["weight"],
            "diag_reason": entry["diag_reason"],
            "n_official_targets_total": q["n_positives"],
            "n_official_targets_in_pool": sum(1 for cid in cand_ids_ordered if cid in set(q["target_ids"])),
            "n_pool_candidates": len(candidates_list),
            "model_top1_covered": model_top1_covered,
            "model_top1_noref_covered": model_top1_noref_covered,
            "candidate_batches": candidate_batches,
            "candidates": candidates_list,
        })

        unblinding_key[q_blind] = {
            "canonical_query_key": cq_key,
            "dataset": ds,
            "query_id": q["query_id"],
            "ref_id": q["ref_id"],
            "official_target_ids": q["target_ids"],
            "sample_design": entry["sample_design"],
            "stratum_id": entry["stratum_id"],
            "inclusion_prob": entry["inclusion_prob"],
            "weight": entry["weight"],
            "diag_reason": entry["diag_reason"],
            "candidate_provenance": {cid: cand_sources[cid] for cid in cand_ids_ordered},
        }

    pools_path = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    pools_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pools_out) + "\n",
        encoding="utf-8",
    )
    (ARTIFACT_ROOT / "unblinding_key.json").write_text(
        json.dumps(unblinding_key, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "schema_version": "1.0.0",
        "seed": SEED,
        "total_unique_queries": len(pools_out),
        "representative_prob_count": len(rep_items),
        "diagnostic_purposive_count": len(diag_items),
        "overlap_rep_and_diag": 0,
        "representative_strata": {
            "edir": ed_strata,
            "pinpoint": pp_strata,
            "fashioniq": fiq_strata,
        },
        "diagnostic_reason_counts": dict(Counter(item["diag_reason"] for item in diag_items)),
        "pool_size_stats": {
            "min_candidates": min(len(p["candidates"]) for p in pools_out),
            "max_candidates": max(len(p["candidates"]) for p in pools_out),
            "mean_candidates": round(sum(len(p["candidates"]) for p in pools_out) / len(pools_out), 2),
            "n_overflow_gt5": sum(1 for p in pools_out if len(p["candidates"]) > 5),
        },
        "model_top1_coverage_summary": {
            mk: {
                "covered": sum(1 for p in pools_out if p["model_top1_covered"].get(mk) is True),
                "total_with_top1": sum(1 for p in pools_out if mk in p["model_top1_covered"]),
                "missing": sum(1 for p in pools_out if p["model_top1_covered"].get(mk) is False),
            }
            for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b")
        },
        "model_top1_noref_coverage_summary": {
            mk: {
                "covered": sum(1 for p in pools_out if p["model_top1_noref_covered"].get(mk) is True),
                "total_with_top1_noref": sum(1 for p in pools_out if mk in p["model_top1_noref_covered"]),
                "missing": sum(1 for p in pools_out if p["model_top1_noref_covered"].get(mk) is False),
            }
            for mk in ("sprc", "conesep", "qure", "clip4cir", "dcnet", "v07_gme_2b")
        },
    }
    for out_dir in (ARTIFACT_ROOT, DOCS_ROOT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sampling_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return manifest


if __name__ == "__main__":
    m = build_sample_and_pools()
    print(json.dumps(m, indent=2, ensure_ascii=False))
