#!/usr/bin/env python3
"""Unified Zero-Leak Semantic Label Package, Import/Validation & Zero-GPU Aggregation (v3).

Implements Prompt v3 Section 3 (3.1, 3.2) and Section 14 (`import-labels -> validate -> aggregate`):
  1. Unified Deduplicated Schema with stable context-specific `item_id` (NEVER shares labels
     across distinct `(dataset, query_id, ref_id, canonical_prompt, sorted(candidate_ids))`).
  2. Candidate-slot verdicts (`clause_status`, `preservation_status`, `entity_binding`, separate
     `category_field`) and deterministic `joint_status` (`joint_valid` | `joint_invalid` | `unknown`),
     preserving `unknown` without coercing to `violated`/`false`.
  3. Zero-leak unified blind labeling package (`blind_labeling_pack_v3/`) with EXIF-stripped
     <=256px JPEG copies (`ITEM_00001_REF.jpg`, `ITEM_00001_CAND_A.jpg`, ...), separate
     `private_unblind_keys_v3/unblind_key_v3.json`, bilingual Vietnamese+English `RUBRIC_V3.md`,
     and built-in `audit_blind_pack_zero_leak` scanner.
  4. Multi-rater import & validation (`import_and_validate_labels`): strict join by
     `(item_id, candidate_slot)`, hard rejection of `synthetic_test_only`/`proxy_heuristic` in
     production mode, honest single-rater handling (`inter_rater_agreement=None`), exact
     Cohen's kappa + pre-adjudication disagreement tracking, and order-invariant unresolved ties.
  5. Zero-GPU aggregation (`aggregate_with_labels`): E08 valid-set metrics, V04 aggregators
     (`mean`, `min`, `soft_min` with dev-calibrated tau), F26 preservation audit (respecting
     requested category changes), and E15 judged-pool certification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

V2_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V3_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261201_repair_v3"
V3_PROTOCOL_VERSION = "v3.0"
V3_RUN_ID = "20261201_repair_v3"

EDIR_DIR = REPO_ROOT / "data/EDIR"
EDIR_SPLIT = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR = REPO_ROOT / "data/PinPoint"
PP_SPLIT = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR = REPO_ROOT / "data/FashionIQ"

VALID_CONDITION_STATUSES = ("satisfied", "violated", "unknown", "not_applicable")
VALID_JOINT_STATUSES = ("joint_valid", "joint_invalid", "unknown")
VALID_LABEL_SOURCES = (
    "original_annotation_exact",
    "human_blind_single",
    "human_blind_dual_adjudicated",
    "proxy_heuristic",
    "synthetic_test_only",
)
ALLOWED_PRODUCTION_LABEL_SOURCES = (
    "original_annotation_exact",
    "human_blind_single",
    "human_blind_dual_adjudicated",
)

FORBIDDEN_BLIND_TOKENS = (
    "target",
    "positive",
    "negative",
    "sibling",
    "stratum",
    "clip_hit",
    "blip_miss",
    "state_11",
    "state_00",
    "rank_",
    "sprc",
    "conesep",
    "clip4cir",
    "gme",
    "q1665",
    "unseen_combo",
    "v1_e04",
    "ground_truth",
    "gt_",
)
FORBIDDEN_BLIND_REGEX = re.compile(
    "(" + "|".join(re.escape(tok) for tok in FORBIDDEN_BLIND_TOKENS) + ")",
    re.IGNORECASE,
)

CANDIDATE_SLOTS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fiq_img_path(iid: str) -> Path:
    p = FIQ_DIR / "images" / f"{iid}.png"
    return p if p.is_file() else (FIQ_DIR / "images" / f"{iid}.jpg")


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Unified Schema, Stable Item ID, & Joint Status Semantics
# ---------------------------------------------------------------------------


def compute_stable_item_id(
    dataset: str,
    query_id: str,
    ref_id: str,
    canonical_prompt: str,
    candidate_ids: Sequence[str],
) -> str:
    """Compute stable opaque context-specific item_id from (dataset, query_id, ref_id, prompt, sorted(cands)).

    NEVER deduplicates items across different ref/query contexts merely because they share an image.
    """
    payload = {
        "dataset": str(dataset).strip().lower(),
        "query_id": str(query_id).strip(),
        "ref_id": str(ref_id).strip(),
        "canonical_prompt": " ".join(str(canonical_prompt).strip().split()),
        "candidate_ids": sorted(str(c).strip() for c in candidate_ids),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    return f"it_{digest[:16]}"


def _normalize_status(status: str, field_name: str = "status") -> str:
    val = str(status or "").strip().lower()
    if val not in VALID_CONDITION_STATUSES:
        raise ValueError(f"Invalid {field_name}={status!r}; expected one of {VALID_CONDITION_STATUSES}")
    return val


def compute_joint_status(
    clause_status: Dict[str, Dict[str, Any]],
    preservation_status: Optional[Sequence[Dict[str, Any]]] = None,
    entity_binding: Optional[Dict[str, Any]] = None,
) -> str:
    """Compute deterministic joint_status per Mục 3.1 L126 without converting unknown -> violated.

    - `joint_valid`: ALL required conditions (clauses, preservation, entity_binding), ignoring
      `not_applicable`, are verified `satisfied` (and at least 1 required condition exists).
    - `joint_invalid`: AT LEAST ONE required condition is verified `violated`.
    - `unknown`: zero `violated`, and >=1 `unknown` (or zero applicable conditions).
    """
    statuses: List[str] = []
    if not isinstance(clause_status, dict):
        raise ValueError("clause_status must be a dict mapping clause_id -> {status, reason}")
    for cid, entry in sorted(clause_status.items()):
        if not isinstance(entry, dict) or "status" not in entry:
            raise ValueError(f"clause_status[{cid!r}] must be a dict with 'status'")
        st = _normalize_status(entry["status"], f"clause_status[{cid!r}].status")
        if st != "not_applicable":
            statuses.append(st)

    for idx, p_entry in enumerate(preservation_status or []):
        if not isinstance(p_entry, dict) or "status" not in p_entry:
            raise ValueError(f"preservation_status[{idx}] must be a dict with 'status'")
        st = _normalize_status(p_entry["status"], f"preservation_status[{idx}].status")
        if st != "not_applicable":
            statuses.append(st)

    if entity_binding is not None:
        if not isinstance(entity_binding, dict) or "status" not in entity_binding:
            raise ValueError("entity_binding must be a dict with 'status'")
        st = _normalize_status(entity_binding["status"], "entity_binding.status")
        if st != "not_applicable":
            statuses.append(st)

    if any(st == "violated" for st in statuses):
        return "joint_invalid"
    if statuses and all(st == "satisfied" for st in statuses):
        return "joint_valid"
    return "unknown"


def validate_candidate_label_record(
    rec: Dict[str, Any],
    production: bool = True,
) -> Dict[str, Any]:
    """Validate and normalize a single candidate label record against the unified v3 schema."""
    req_fields = ("item_id", "candidate_slot", "clause_status", "label_source")
    for rf in req_fields:
        if rf not in rec or rec[rf] in (None, ""):
            raise ValueError(f"Missing required field {rf!r} in label record")

    lbl_src = str(rec["label_source"]).strip()
    if lbl_src not in VALID_LABEL_SOURCES:
        raise ValueError(f"Invalid label_source={lbl_src!r}; valid={VALID_LABEL_SOURCES}")
    if production and lbl_src not in ALLOWED_PRODUCTION_LABEL_SOURCES:
        raise ValueError(
            f"Refusing non-production label_source={lbl_src!r} when production=True "
            f"(only {ALLOWED_PRODUCTION_LABEL_SOURCES} permitted)"
        )

    rater_id = str(rec.get("rater_id", "")).strip()
    if production and lbl_src.startswith("human_"):
        if not rater_id or re.match(r"^(SYNTH|FAKE|PROXY|LLM|AGENT)", rater_id, re.IGNORECASE):
            raise ValueError(f"Invalid or synthetic-like rater_id={rater_id!r} for production import")

    norm_clauses: Dict[str, Dict[str, str]] = {}
    for cid, entry in sorted(rec["clause_status"].items()):
        if isinstance(entry, str):
            norm_clauses[str(cid)] = {"status": _normalize_status(entry, f"clause[{cid}]"), "reason": ""}
        elif isinstance(entry, dict):
            norm_clauses[str(cid)] = {
                "status": _normalize_status(entry.get("status", ""), f"clause[{cid}]"),
                "reason": str(entry.get("reason", "")),
            }
        else:
            raise ValueError(f"Invalid clause_status entry for {cid!r}")

    raw_pres = rec.get("preservation_status") or []
    norm_pres: List[Dict[str, str]] = []
    for idx, pe in enumerate(raw_pres):
        if isinstance(pe, dict):
            norm_pres.append(
                {
                    "requirement": str(pe.get("requirement", f"preserve_req_{idx}")),
                    "status": _normalize_status(pe.get("status", ""), f"preservation_status[{idx}]"),
                    "reason": str(pe.get("reason", "")),
                }
            )
        else:
            raise ValueError(f"Invalid preservation_status[{idx}] entry: {pe!r}")

    eb_raw = rec.get("entity_binding") or {"status": "not_applicable", "notes": ""}
    if not isinstance(eb_raw, dict):
        raise ValueError("entity_binding must be a dict")
    norm_eb = {
        "status": _normalize_status(eb_raw.get("status", "not_applicable"), "entity_binding.status"),
        "notes": str(eb_raw.get("notes", "")),
    }

    cat_field = rec.get("category_field")
    if cat_field is None:
        cat_field = {"requested_category_change": False, "candidate_category": None, "notes": ""}
    elif isinstance(cat_field, str):
        cat_field = {"requested_category_change": False, "candidate_category": cat_field, "notes": ""}
    elif not isinstance(cat_field, dict):
        raise ValueError("category_field must be a dict or string")

    joint_st = compute_joint_status(norm_clauses, norm_pres, norm_eb)
    if "joint_status" in rec and rec["joint_status"] is not None:
        given_j = str(rec["joint_status"]).strip().lower()
        if given_j != joint_st:
            raise ValueError(f"Inconsistent joint_status={given_j!r} vs computed={joint_st!r}")

    return {
        "item_id": str(rec["item_id"]).strip(),
        "candidate_slot": str(rec["candidate_slot"]).strip().upper(),
        "clause_status": norm_clauses,
        "preservation_status": norm_pres,
        "entity_binding": norm_eb,
        "category_field": cat_field,
        "joint_status": joint_st,
        "label_source": lbl_src,
        "label_version": str(rec.get("label_version", "v3.0")),
        "provenance": str(rec.get("provenance", "blind_csv_import")),
        "rater_id": rater_id,
        "timestamp": str(rec.get("timestamp", "")),
        "confidence": rec.get("confidence", "unspecified"),
        "adjudication_status": str(rec.get("adjudication_status", "unadjudicated")),
        "notes": str(rec.get("notes", "")),
    }


# ---------------------------------------------------------------------------
# 2. Zero-Leak Unified Blind Pack Collectors & Builder
# ---------------------------------------------------------------------------


def _default_preservation_prompts(suite_tag: str) -> List[str]:
    if suite_tag == "E09_F26":
        return [
            "Preserves visual style, color palette, or identity of the reference image where not overridden by the edit instruction",
            "Preserves broad item domain/category unless a domain or item-type change is explicitly requested in the instruction",
        ]
    return [
        "Preserves reference attributes and identity that are not asked to be modified by the instruction"
    ]


def _add_or_merge_raw_item(
    registry: Dict[str, Dict[str, Any]],
    *,
    suite_tag: str,
    dataset: str,
    query_id: str,
    ref_id: str,
    ref_path: str,
    canonical_prompt: str,
    clauses: Sequence[str],
    preservation_prompts: Sequence[str],
    candidate_ids: Sequence[str],
    candidate_paths: Sequence[str],
    candidate_roles: Dict[str, str],
    episode_id: Optional[str] = None,
    source_group_id: Optional[str] = None,
    combination_id: Optional[str] = None,
    sampling_stratum: Optional[str] = None,
    inclusion_prob_or_scope: Any = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> str:
    dedup_cands: List[str] = []
    dedup_paths: List[str] = []
    seen_c = set()
    for cid, cpath in zip(candidate_ids, candidate_paths):
        cs = str(cid)
        if cs not in seen_c:
            seen_c.add(cs)
            dedup_cands.append(cs)
            dedup_paths.append(str(cpath))

    item_id = compute_stable_item_id(dataset, query_id, ref_id, canonical_prompt, dedup_cands)
    if item_id not in registry:
        registry[item_id] = {
            "item_id": item_id,
            "suite_tags": [suite_tag],
            "dataset": dataset,
            "query_id": str(query_id),
            "ref_id": str(ref_id),
            "ref_path": str(ref_path),
            "canonical_prompt": str(canonical_prompt),
            "clauses": [{"clause_id": f"c{i}", "text": str(cl)} for i, cl in enumerate(clauses)],
            "preservation_prompts": list(preservation_prompts),
            "candidate_ids": dedup_cands,
            "candidate_paths": dedup_paths,
            "candidate_roles": dict(candidate_roles),
            "episode_id": episode_id,
            "source_group_id": source_group_id,
            "combination_id": combination_id,
            "sampling_strata": [sampling_stratum] if sampling_stratum else [],
            "inclusion_prob_or_scope": {suite_tag: inclusion_prob_or_scope},
            "extra_meta": dict(extra_meta or {}),
        }
    else:
        entry = registry[item_id]
        if suite_tag not in entry["suite_tags"]:
            entry["suite_tags"].append(suite_tag)
        if sampling_stratum and sampling_stratum not in entry["sampling_strata"]:
            entry["sampling_strata"].append(sampling_stratum)
        entry["inclusion_prob_or_scope"][suite_tag] = inclusion_prob_or_scope
        for k, v in candidate_roles.items():
            if k not in entry["candidate_roles"]:
                entry["candidate_roles"][k] = v
        if extra_meta:
            entry["extra_meta"].update(extra_meta)
        if len(clauses) > len(entry["clauses"]):
            entry["clauses"] = [{"clause_id": f"c{i}", "text": str(cl)} for i, cl in enumerate(clauses)]
    return item_id


def _collect_unified_pack_items(
    v2_root: Path = V2_PROBE_ROOT,
    seed: int = 20261201,
    include_all_e08_edir_test: bool = False,
) -> List[Dict[str, Any]]:
    """Collect and deduplicate items from E18, E08/V04, E09/F26, V05, and E15."""
    coh = json.loads((v2_root / "manifest/cohorts_v2.json").read_text(encoding="utf-8"))
    e18_uk_path = v2_root / "e18_v2_blind_audit/sealed_admin/unblind_key.json"
    e18_uk = json.loads(e18_uk_path.read_text(encoding="utf-8")) if e18_uk_path.is_file() else {}

    ed_te = {str(r["query_id"]): r for r in _load_jsonl(EDIR_SPLIT / "test.jsonl")}
    ed_corp = {r["image_id"]: str(EDIR_DIR / r["image_rel"]) for r in _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")}
    pp_te = {str(r["query_id"]): r for r in _load_jsonl(PP_SPLIT / "test.jsonl")}
    pp_corp = {r["image_id"]: str(PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_full.jsonl")}

    e05_fiq = {str(r["query_id"]): r for r in coh["e05_fiq_test"]}
    e08_fiq_map = {e["episode_id"]: e for e in coh["e08_fiq_4state"]}
    e07_fiq_map = {p["pair_id"]: p for p in coh["e07_fiq_v01"]}
    e10_f21_map = {e["episode_id"]: e for e in coh["e10_f21_v2"]}
    e09_bnd_map = {p["pair_id"]: p for p in coh["e09_binding_v2"]}

    registry: Dict[str, Dict[str, Any]] = {}
    rng = random.Random(seed)

    # 1. E18/V08 (181 audit queries from v2)
    for oid, meta in sorted(e18_uk.items()):
        ds = meta["source_dataset"]
        qid = str(meta["source_query_id"])
        tt = meta["task_type"]
        ref_id = str(meta["ref_id"])
        cand_ids = [meta["letter_to_image_id"][ltr] for ltr in sorted(meta["letter_to_image_id"].keys())]
        gt_set = set(meta.get("gt_pos_ids", []))
        roles = {cid: ("v2_gt_pos" if cid in gt_set else "v2_retrieved_or_other") for cid in cand_ids}

        clauses: List[str]
        pres_prompts = _default_preservation_prompts("E18_V08")
        combo_id = None
        ep_id = None

        if ds == "edir":
            r = ed_te[qid]
            prompt = r["text"]
            clauses = [prompt]
            ref_path = str(EDIR_DIR / r["ref_image_rel"])
            cand_paths = [ed_corp[c] for c in cand_ids]
        elif ds == "pinpoint":
            r = pp_te[qid]
            prompt = r["text"]
            clauses = [prompt]
            ref_path = str(PP_DIR / r["ref_image_rel"])
            cand_paths = [pp_corp[c] for c in cand_ids]
        elif ds == "fashioniq":
            ref_path = str(_fiq_img_path(ref_id))
            cand_paths = [str(_fiq_img_path(c)) for c in cand_ids]
            if tt == "general_relevance_and_alt_valid":
                prompt = e05_fiq[qid]["text"]
                clauses = [prompt]
            elif tt == "constraint_truth_table_verification":
                ep = e08_fiq_map[qid]
                prompt = ep["text_AB"]
                clauses = [ep["text_A"], ep["text_B"]]
                ep_id = ep["episode_id"]
                combo_id = f"{ep['attr_A']}+{ep['attr_B']}"
                cand_ids = list(dict.fromkeys(ep["pool_ids"]))
                cand_paths = [str(_fiq_img_path(c)) for c in cand_ids]
                roles = {ep["states"][sk]: f"v2_fiq_state_{sk}" for sk in ("00", "10", "01", "11")}
            elif tt == "e07_polarity_label_verification":
                prompt = e07_fiq_map[qid]["design_A_with_without"]["text_with"]
                clauses = [prompt]
            elif tt == "f21_same_sku_verification":
                prompt = "same garment in a different photo"
                clauses = [prompt]
            elif tt == "e09_binding_verification":
                prompt = e09_bnd_map[qid]["text_AB"]
                clauses = [prompt]
                pres_prompts = ["Preserves exact color-to-part entity binding specified in the instruction"]
            else:
                raise ValueError(f"Unexpected E18 task_type={tt}")
        else:
            raise ValueError(f"Unexpected E18 dataset={ds}")

        _add_or_merge_raw_item(
            registry,
            suite_tag="E18_V08",
            dataset=ds,
            query_id=qid,
            ref_id=ref_id,
            ref_path=ref_path,
            canonical_prompt=prompt,
            clauses=clauses,
            preservation_prompts=pres_prompts,
            candidate_ids=cand_ids,
            candidate_paths=cand_paths,
            candidate_roles=roles,
            episode_id=ep_id or oid,
            source_group_id=str(meta["cluster_id"]),
            combination_id=combo_id,
            sampling_stratum=str(meta["stratum"]),
            inclusion_prob_or_scope={
                "is_probability_sample": meta["is_probability_sample"],
                "sampling_weight": meta["sampling_weight"],
                "stratum_population_N": meta.get("stratum_population_N"),
                "v2_opaque_id": oid,
            },
        )

    # 2. E08/V04: 75 EDIR dev + 85 (or 139) EDIR test + 88 FIQ 4-state
    for split_name, rows_e8 in [("dev", coh["e08_edir_dev"]), ("test", coh["e08_edir_test"])]:
        selected = list(rows_e8)
        if split_name == "test" and not include_all_e08_edir_test:
            # Select exact 85 queries from v2's `v04_one_viol_den` proxy cohort (deterministic order)
            one_viol_rows = [
                r
                for r in rows_e8
                if any(
                    ki > 0 and sum(r.get("arbiter_clause_truth_proxy", {}).get(pid, [])) == len(r["clauses"]) - 1
                    for ki, pid in enumerate(r["pool_ids"])
                )
            ]
            selected = one_viol_rows
        for r in selected:
            qid = str(r["query_id"])
            ref_id = str(r["ref_id"])
            cand_ids = list(dict.fromkeys(r["pool_ids"]))
            roles = {pid: ("v2_designated_pos" if pid == r["pos_id"] else "v2_same_scene_distractor") for pid in cand_ids}
            _add_or_merge_raw_item(
                registry,
                suite_tag="E08_V04",
                dataset="edir",
                query_id=qid,
                ref_id=ref_id,
                ref_path=str(EDIR_DIR / "imgs_mc" / ref_id),
                canonical_prompt=r["full_text"],
                clauses=r["clauses"],
                preservation_prompts=_default_preservation_prompts("E08_V04"),
                candidate_ids=cand_ids,
                candidate_paths=[ed_corp.get(c, str(EDIR_DIR / "imgs_mc" / c)) for c in cand_ids],
                candidate_roles=roles,
                episode_id=f"e08_edir_{split_name}_{qid}",
                source_group_id=str(r["group_id"]),
                sampling_stratum=f"e08_edir_{split_name}",
                inclusion_prob_or_scope={
                    "split": split_name,
                    "scope": "full_75" if split_name == "dev" else ("v04_1viol_proxy_85" if not include_all_e08_edir_test else "full_139"),
                },
            )

    for e in coh["e08_fiq_4state"]:
        cand_ids = list(dict.fromkeys(e["pool_ids"]))
        roles = {e["states"][sk]: f"v2_fiq_state_{sk}" for sk in ("00", "10", "01", "11")}
        _add_or_merge_raw_item(
            registry,
            suite_tag="E08_V04",
            dataset="fashioniq",
            query_id=e["episode_id"],
            ref_id=e["ref_id"],
            ref_path=str(_fiq_img_path(e["ref_id"])),
            canonical_prompt=e["text_AB"],
            clauses=[e["text_A"], e["text_B"]],
            preservation_prompts=_default_preservation_prompts("E08_V04"),
            candidate_ids=cand_ids,
            candidate_paths=[str(_fiq_img_path(c)) for c in cand_ids],
            candidate_roles=roles,
            episode_id=e["episode_id"],
            source_group_id=str(e["group_id"]),
            combination_id=f"{e['attr_A']}+{e['attr_B']}",
            sampling_stratum="e08_fiq_4state",
            inclusion_prob_or_scope={"split": "e08_fiq_4state_88", "category": e["category"]},
        )

    # 3. E09/F26: 88 PinPoint preservation episodes
    for e in coh["e09_f26_v2"]:
        qid = str(e["query_id"])
        pp_row = pp_te.get(qid, {})
        ref_path = str(PP_DIR / pp_row["ref_image_rel"]) if "ref_image_rel" in pp_row else pp_corp[e["ref_id"]]
        cand_ids = list(dict.fromkeys(e["pool_ids"]))
        roles = {cid: sk for sk, cid in e["states"].items()}
        _add_or_merge_raw_item(
            registry,
            suite_tag="E09_F26",
            dataset="pinpoint",
            query_id=qid,
            ref_id=e["ref_id"],
            ref_path=ref_path,
            canonical_prompt=e["text"],
            clauses=[e["text"]],
            preservation_prompts=_default_preservation_prompts("E09_F26"),
            candidate_ids=cand_ids,
            candidate_paths=[pp_corp[c] for c in cand_ids],
            candidate_roles=roles,
            episode_id=e["episode_id"],
            source_group_id=str(e["group_id"]),
            sampling_stratum="e09_f26_88",
            inclusion_prob_or_scope={
                "split": "e09_f26_88",
                "v2_preserve_scope": e.get("preserve_scope"),
                "v2_l1_interest": e.get("preserve_l1_interest"),
            },
        )

    # 4. V05: all 80 test_unseen + 60 dev (30 dev_seen + 30 dev_unseen) + stratified 60 train_single = 200
    v05 = coh["v05_split"]
    for sp_name in ("test_unseen", "dev_seen", "dev_unseen"):
        for e in v05[sp_name]:
            cand_ids = list(dict.fromkeys(e["pool_ids"]))
            roles = {e["states"][sk]: f"v2_v05_state_{sk}" for sk in ("00", "10", "01", "11")}
            combo_id = f"{e['color']}+{e['style']}"
            _add_or_merge_raw_item(
                registry,
                suite_tag="V05",
                dataset="fashioniq",
                query_id=e["episode_id"],
                ref_id=e["ref_id"],
                ref_path=str(_fiq_img_path(e["ref_id"])),
                canonical_prompt=e["text_AB"],
                clauses=[e["text_A"], e["text_B"]],
                preservation_prompts=_default_preservation_prompts("V05"),
                candidate_ids=cand_ids,
                candidate_paths=[str(_fiq_img_path(c)) for c in cand_ids],
                candidate_roles=roles,
                episode_id=e["episode_id"],
                source_group_id=str(e["group_id"]),
                combination_id=combo_id,
                sampling_stratum=f"v05_{sp_name}",
                inclusion_prob_or_scope={"split": sp_name, "sampling_prob": 1.0},
            )

    by_single_stratum: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for e in v05["train_single"]:
        by_single_stratum[(e["attr_type"], e["attr_val"])].append(e)
    for st_key in sorted(by_single_stratum.keys()):
        pool = list(by_single_stratum[st_key])
        rng.shuffle(pool)
        n_pop = len(pool)
        n_take = 6  # 10 strata * 6 = 60 train_single episodes (+ 60 dev = 120)
        for e in pool[:n_take]:
            cand_ids = [e["pos_id"], e["neg_id"]]
            roles = {e["pos_id"]: "v2_train_single_pos", e["neg_id"]: "v2_train_single_neg"}
            _add_or_merge_raw_item(
                registry,
                suite_tag="V05",
                dataset="fashioniq",
                query_id=e["episode_id"],
                ref_id=e["ref_id"],
                ref_path=str(_fiq_img_path(e["ref_id"])),
                canonical_prompt=e["text"],
                clauses=[e["text"]],
                preservation_prompts=_default_preservation_prompts("V05"),
                candidate_ids=cand_ids,
                candidate_paths=[str(_fiq_img_path(c)) for c in cand_ids],
                candidate_roles=roles,
                episode_id=e["episode_id"],
                source_group_id=f"v05_tr_single_{e['ref_id']}",
                combination_id=f"single_{e['attr_type']}={e['attr_val']}",
                sampling_stratum=f"v05_train_single_{st_key[0]}_{st_key[1]}",
                inclusion_prob_or_scope={"split": "train_single", "sampling_prob": n_take / max(n_pop, 1)},
            )

    # 5. E15 unverified negative pools: stratified 60 EDIR + 60 FIQ
    e15_ed_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in coh["e15_finite"]["edir_test"]:
        cat = ed_te.get(str(r["query_id"]), {}).get("category", "unknown")
        e15_ed_by_cat[cat].append(r)
    n_ed_tot = sum(len(v) for v in e15_ed_by_cat.values())
    ed_picks: List[Tuple[str, Dict[str, Any], float]] = []
    # Proportional allocation totaling 60 across EDIR categories
    cat_items = sorted(e15_ed_by_cat.items())
    allocs: Dict[str, int] = {}
    rem_ed = 60
    for cat, pool in cat_items:
        k = max(1, int(round(60.0 * len(pool) / max(n_ed_tot, 1))))
        k = min(k, len(pool))
        allocs[cat] = k
        rem_ed -= k
    while rem_ed != 0:
        for cat, pool in cat_items:
            if rem_ed > 0 and allocs[cat] < len(pool):
                allocs[cat] += 1
                rem_ed -= 1
            elif rem_ed < 0 and allocs[cat] > 1:
                allocs[cat] -= 1
                rem_ed += 1
            if rem_ed == 0:
                break
    for cat, pool in cat_items:
        p_copy = list(pool)
        rng.shuffle(p_copy)
        k = allocs[cat]
        prob = k / max(len(p_copy), 1)
        for r in p_copy[:k]:
            ed_picks.append((cat, r, prob))
    for cat, r, prob in ed_picks:
        qid = str(r["query_id"])
        cand_ids = list(dict.fromkeys(r["pool_present"] + r["pool_present_ctrl"] + r["pool_absent"]))
        pos_s = set(r["pos_ids"])
        abs_s = set(r["pool_absent"])
        roles = {}
        for cid in cand_ids:
            if cid in pos_s:
                roles[cid] = "e15_edir_pos"
            elif cid in abs_s:
                roles[cid] = "e15_edir_absent_cand"
            else:
                roles[cid] = "e15_edir_ctrl_reserve"
        _add_or_merge_raw_item(
            registry,
            suite_tag="E15",
            dataset="edir",
            query_id=qid,
            ref_id=r["ref_id"],
            ref_path=str(EDIR_DIR / "imgs_mc" / r["ref_id"]),
            canonical_prompt=r["text"],
            clauses=[r["text"]],
            preservation_prompts=_default_preservation_prompts("E15"),
            candidate_ids=cand_ids,
            candidate_paths=[ed_corp.get(c, str(EDIR_DIR / "imgs_mc" / c)) for c in cand_ids],
            candidate_roles=roles,
            episode_id=f"e15_edir_test_{qid}",
            source_group_id=str(r["group_id"]),
            sampling_stratum=f"e15_edir_{cat}",
            inclusion_prob_or_scope={
                "sampling_prob": round(prob, 6),
                "pool_present": r["pool_present"],
                "pool_present_ctrl": r["pool_present_ctrl"],
                "pool_absent": r["pool_absent"],
            },
        )

    e15_fq_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in coh["e15_finite"]["fashioniq_test"]:
        e15_fq_by_cat[r["category"]].append(r)
    for cat in ("dress", "shirt", "toptee"):
        pool = list(e15_fq_by_cat[cat])
        rng.shuffle(pool)
        k = min(20, len(pool))
        prob = k / max(len(pool), 1)
        for r in pool[:k]:
            qid = str(r["query_id"])
            cand_ids = list(dict.fromkeys(r["pool_present"] + r["pool_present_ctrl"] + r["pool_absent"]))
            pos_s = set(r["pos_ids"])
            abs_s = set(r["pool_absent"])
            roles = {
                cid: ("e15_fiq_pos" if cid in pos_s else ("e15_fiq_absent_cand" if cid in abs_s else "e15_fiq_ctrl_reserve"))
                for cid in cand_ids
            }
            _add_or_merge_raw_item(
                registry,
                suite_tag="E15",
                dataset="fashioniq",
                query_id=qid,
                ref_id=r["ref_id"],
                ref_path=str(_fiq_img_path(r["ref_id"])),
                canonical_prompt=r["text"],
                clauses=[r["text"]],
                preservation_prompts=_default_preservation_prompts("E15"),
                candidate_ids=cand_ids,
                candidate_paths=[str(_fiq_img_path(c)) for c in cand_ids],
                candidate_roles=roles,
                episode_id=f"e15_fiq_test_{qid}",
                source_group_id=str(r["group_id"]),
                sampling_stratum=f"e15_fiq_{cat}",
                inclusion_prob_or_scope={
                    "sampling_prob": round(prob, 6),
                    "pool_present": r["pool_present"],
                    "pool_present_ctrl": r["pool_present_ctrl"],
                    "pool_absent": r["pool_absent"],
                },
            )

    return sorted(registry.values(), key=lambda x: x["item_id"])


def _write_clean_jpeg(src: Path, dst: Path, max_dim: int = 256, quality: int = 68) -> int:
    """Create an EXIF-stripped <=256px JPEG copy of src at dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with PIL.Image.open(src) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), PIL.Image.Resampling.LANCZOS)
        clean = PIL.Image.new("RGB", rgb.size)
        clean.paste(rgb)
        clean.save(dst, format="JPEG", quality=quality, optimize=True)
    return int(dst.stat().st_size)


def _render_rubric_md() -> str:
    """Render bilingual Vietnamese + English annotator rubric with ZERO forbidden tokens."""
    return """# Rubric Cham Nhan Ngu Nghia Mu (v3.0) / Blind Semantic Annotation Rubric (v3.0)

## 1. Nguyen Tac Chung / Core Rules
- Ban chi duoc xem anh tham chieu (`REF`), cau yeu cau (`prompt_text` / `clauses`) va cac anh ung vien (`CAND_A`, `CAND_B`, ...) theo thu tu da duoc tron ngau nhien.
- You only see the reference image (`REF`), the instruction (`prompt_text` / `clauses`), and randomly ordered candidate images (`CAND_A`, `CAND_B`, ...).
- **KHONG DOAN MO / NO GUESSING:** Neu mot thuoc tinh bi che khuat, qua nho, mo, khong du thong tin de xac minh tu anh, hoac cau yeu cau mo ho, hay chon **`unknown`**. Tuyet doi khong ep `unknown` thanh `violated`.

## 2. Bon Trang Thai Dieu Kien / Four Condition Statuses
1. **`satisfied`**: Anh ung vien thoa man ro rang dieu kien duoc neu trong menh de / yeu cau bao toan.
2. **`violated`**: Anh ung vien vi pham ro rang dieu kien duoc neu.
3. **`unknown`**: Khong du bang chung hinh anh hoac cau yeu cau mo ho/bi che khuat; khong the ket luan thoa man hay vi pham.
4. **`not_applicable`**: Dieu kien khong ap dung cho item nay (vi du: yeu cau giu danh muc cu khi chinh cau lenh yeu cau doi sang danh muc khac).

## 3. Phan Biet Bao Toan vs Doi Danh Muc / Preservation vs Requested Category Change
- **`preservation_status`**: Danh gia tung yeu cau bao toan cu the (vi du: giu mau sac/phong cach/ban sac anh tham chieu o nhung phan khong bi yeu cau thay doi).
- **`category_field`**: Ghi rieng metadata danh muc (`requested_category_change`: `true`/`false`, `candidate_category`). Neu cau lenh yeu cau ro rang doi sang danh muc/do vat khac (vi du tu trang phuc sang do trang tri nha cua), viec anh ung vien thuoc danh muc moi **KHONG** bi coi la loi trong `preservation_status`.

## 4. Rang Buoc Thuc The / Entity Binding (`entity_binding`)
- Khi cau lenh gan thuoc tinh cho dung doi tuong hoac bo phan (vi du: *"ao mau X voi hoa tiet/tay ao mau Y"*), kiem tra dung cap `(doi tuong, thuoc tinh)`. Neu doi tuong va thuoc tinh bi hoan doi cho nhau, danh dau `entity_binding = violated`.

## 5. Cach Dien Bang CSV / Filling CSV Templates
- Dien `rater_id` co dinh cua ban (vi du `R1` hoac `R2`) vao moi dong da cham.
- Moi dong ung voi mot cap `(item_id, candidate_slot)`.
- `clause_status_json`: JSON dang `{"c0": {"status": "satisfied", "reason": "..."}}` (hoac viet tat `c0=satisfied;c1=violated`).
- `preservation_status_json`: JSON list `[{"requirement": "...", "status": "satisfied|violated|unknown|not_applicable", "reason": "..."}]` (hoac trang thai don le).
- `entity_binding_status`: `satisfied` | `violated` | `unknown` | `not_applicable`.
- `category_field`: JSON hoac chuoi mo ta danh muc va viec co yeu cau doi danh muc hay khong.
- `confidence`: `high` | `medium` | `low`.
"""


def build_unified_blind_pack(
    out_root: Path = V3_PROBE_ROOT,
    v2_root: Path = V2_PROBE_ROOT,
    seed: int = 20261201,
    include_all_e08_edir_test: bool = False,
    items_override: Optional[List[Dict[str, Any]]] = None,
    write_images: bool = True,
) -> Dict[str, Any]:
    """Build ONE deduplicated zero-leak blind package and separated unblind key."""
    t0 = time.time()
    pack_dir = out_root / "blind_labeling_pack_v3"
    key_dir = out_root / "private_unblind_keys_v3"
    images_dir = pack_dir / "images"
    pack_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    raw_items = list(items_override) if items_override is not None else _collect_unified_pack_items(
        v2_root=v2_root, seed=seed, include_all_e08_edir_test=include_all_e08_edir_test
    )
    rng = random.Random(seed)
    shuffled_items = list(raw_items)
    rng.shuffle(shuffled_items)

    unblind_items: Dict[str, Any] = {}
    blind_jsonl_lines: List[str] = []
    csv_rows: List[Dict[str, Any]] = []
    adj_rows: List[Dict[str, Any]] = []
    copy_tasks: List[Tuple[Path, Path]] = []
    total_cand_slots = 0

    for seq_idx, it in enumerate(shuffled_items, start=1):
        item_id = it["item_id"]
        seq_tag = f"ITEM_{seq_idx:05d}"
        cands = list(it["candidate_ids"])
        cpaths = list(it["candidate_paths"])
        perm_seed = rng.randint(1, 2**31 - 1)
        item_rng = random.Random(perm_seed)
        perm = list(range(len(cands)))
        item_rng.shuffle(perm)

        slot_to_cid: Dict[str, str] = {}
        slot_to_role: Dict[str, str] = {}
        blind_cands: List[Dict[str, str]] = []

        ref_rel = f"images/{seq_tag}_REF.jpg"
        copy_tasks.append((Path(it["ref_path"]), pack_dir / ref_rel))

        cand_roles_map = it.get("candidate_roles") or {}
        pres_prompts_list = it.get("preservation_prompts") or []

        for pos_i, orig_i in enumerate(perm):
            slot = CANDIDATE_SLOTS[pos_i]
            cid = str(cands[orig_i])
            c_rel = f"images/{seq_tag}_CAND_{slot}.jpg"
            slot_to_cid[slot] = cid
            slot_to_role[slot] = cand_roles_map.get(cid, "unknown_role")
            blind_cands.append({"slot": slot, "image_rel": c_rel})
            copy_tasks.append((Path(cpaths[orig_i]), pack_dir / c_rel))
            total_cand_slots += 1

            base_row = {
                "item_id": item_id,
                "candidate_slot": slot,
                "ref_image_rel": ref_rel,
                "candidate_image_rel": c_rel,
                "prompt_text": it["canonical_prompt"],
                "n_clauses": len(it["clauses"]),
                "clause_texts_json": json.dumps(it["clauses"], ensure_ascii=False),
                "preservation_requirements_json": json.dumps(pres_prompts_list, ensure_ascii=False),
            }
            csv_rows.append(
                {
                    **base_row,
                    "rater_id": "",
                    "clause_status_json": "",
                    "preservation_status_json": "",
                    "entity_binding_status": "",
                    "entity_binding_notes": "",
                    "category_field": "",
                    "confidence": "",
                    "timestamp": "",
                    "notes": "",
                }
            )
            adj_rows.append(
                {
                    **base_row,
                    "adjudicator_id": "",
                    "adjudication_status": "",
                    "adjudication_rationale": "",
                    "final_clause_status_json": "",
                    "final_preservation_status_json": "",
                    "final_entity_binding_status": "",
                    "final_category_field": "",
                    "timestamp": "",
                }
            )

        blind_rec = {
            "item_id": item_id,
            "prompt_text": it["canonical_prompt"],
            "clauses": it["clauses"],
            "preservation_prompts": pres_prompts_list,
            "ref_image_rel": ref_rel,
            "candidates": blind_cands,
        }
        blind_jsonl_lines.append(json.dumps(blind_rec, ensure_ascii=False))

        unblind_items[item_id] = {
            "item_id": item_id,
            "blind_seq_tag": seq_tag,
            "perm_seed": perm_seed,
            "suite_tags": list(it["suite_tags"]),
            "dataset": it["dataset"],
            "query_id": it["query_id"],
            "ref_id": it["ref_id"],
            "episode_id": it.get("episode_id"),
            "source_group_id": it.get("source_group_id"),
            "combination_id": it.get("combination_id"),
            "sampling_stratum": it.get("sampling_strata", []),
            "inclusion_prob_or_scope": it.get("inclusion_prob_or_scope", {}),
            "slot_to_candidate_id": slot_to_cid,
            "slot_to_role_in_v2": slot_to_role,
            "clauses": it["clauses"],
            "preservation_prompts": pres_prompts_list,
        }

    total_img_bytes = 0
    if write_images and copy_tasks:
        def _do_copy(pair: Tuple[Path, Path]) -> int:
            src_p, dst_p = pair
            if not src_p.is_file():
                raise FileNotFoundError(f"Source image missing for blind pack: {src_p}")
            return _write_clean_jpeg(src_p, dst_p, max_dim=256, quality=68)

        with ThreadPoolExecutor(max_workers=8) as pool:
            total_img_bytes = sum(pool.map(_do_copy, copy_tasks))

    (pack_dir / "items_blind.jsonl").write_text("\n".join(blind_jsonl_lines) + "\n", encoding="utf-8")
    (pack_dir / "RUBRIC_V3.md").write_text(_render_rubric_md(), encoding="utf-8")

    for fname, rows in [
        ("rater1_template.csv", csv_rows),
        ("rater2_template.csv", csv_rows),
        ("adjudication_template.csv", adj_rows),
    ]:
        fpath = pack_dir / fname
        if rows:
            with fpath.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    manifest_blind = {
        "schema_version": "blind_labeling_pack_v3",
        "protocol_version": V3_PROTOCOL_VERSION,
        "total_items": len(shuffled_items),
        "total_candidate_slots": total_cand_slots,
        "image_format": "jpeg_256px_exif_stripped",
        "total_image_bytes": total_img_bytes,
        "allowed_condition_statuses": list(VALID_CONDITION_STATUSES),
        "zero_leak_policy": "No suite names, dataset names, model names, ranks, strata, or answer hints inside package.",
    }
    (pack_dir / "manifest_blind.json").write_text(json.dumps(manifest_blind, indent=2), encoding="utf-8")

    unblind_key_payload = {
        "schema_version": "unblind_key_v3",
        "run_id": V3_RUN_ID,
        "protocol_version": V3_PROTOCOL_VERSION,
        "private_seed": seed,
        "n_items": len(unblind_items),
        "suite_item_counts": dict(
            Counter(st for v in unblind_items.values() for st in v["suite_tags"])
        ),
        "items": unblind_items,
    }
    key_path = key_dir / "unblind_key_v3.json"
    key_path.write_text(json.dumps(unblind_key_payload, indent=2), encoding="utf-8")

    leak_audit = audit_blind_pack_zero_leak(pack_dir, key_path)
    if not leak_audit["passed"]:
        raise RuntimeError(f"Zero-leak audit failed on newly built blind pack: {leak_audit['leaks'][:5]}")

    return {
        "status": "built_awaiting_human",
        "pack_dir": str(pack_dir),
        "unblind_key_path": str(key_path),
        "n_items": len(shuffled_items),
        "n_candidate_slots": total_cand_slots,
        "n_images": len(copy_tasks),
        "total_image_mb": round(total_img_bytes / (1024 * 1024), 2),
        "suite_item_counts": unblind_key_payload["suite_item_counts"],
        "leak_audit": leak_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def audit_blind_pack_zero_leak(pack_dir: Path, unblind_key_path: Path) -> Dict[str, Any]:
    """Verify unblind key is strictly outside pack_dir and ZERO forbidden tokens exist anywhere inside."""
    pack_resolved = pack_dir.resolve()
    key_resolved = unblind_key_path.resolve()
    leaks: List[str] = []

    if key_resolved == pack_resolved or pack_resolved in key_resolved.parents:
        leaks.append(f"unblind_key_inside_pack_dir:{key_resolved}")
    if not pack_resolved.is_dir():
        leaks.append(f"missing_pack_dir:{pack_resolved}")

    n_files = 0
    n_images_exif_checked = 0
    if pack_resolved.is_dir():
        for p in sorted(pack_resolved.rglob("*")):
            if p.is_dir():
                continue
            n_files += 1
            rel = str(p.relative_to(pack_resolved))
            if p.is_symlink():
                leaks.append(f"symlink_forbidden_in_pack:{rel}")
            m_name = FORBIDDEN_BLIND_REGEX.search(rel)
            if m_name:
                leaks.append(f"filename_leak:{rel}:{m_name.group(0)}")
            if p.suffix.lower() in (".json", ".jsonl", ".csv", ".md", ".txt"):
                txt = p.read_text(encoding="utf-8", errors="replace")
                m_txt = FORBIDDEN_BLIND_REGEX.search(txt)
                if m_txt:
                    leaks.append(f"content_leak:{rel}:{m_txt.group(0)}")
            elif p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if n_images_exif_checked < 200 or p.name.endswith("_REF.jpg"):
                    with PIL.Image.open(p) as im:
                        exif = im.getexif()
                        if len(exif) > 0:
                            leaks.append(f"exif_present:{rel}:len={len(exif)}")
                        for ik, iv in im.info.items():
                            m_iv = FORBIDDEN_BLIND_REGEX.search(f"{ik}:{iv}")
                            if m_iv:
                                leaks.append(f"image_info_leak:{rel}:{m_iv.group(0)}")
                    n_images_exif_checked += 1

    return {
        "passed": len(leaks) == 0,
        "n_files_scanned": n_files,
        "n_images_exif_checked": n_images_exif_checked,
        "unblind_key_outside_pack": not (key_resolved == pack_resolved or pack_resolved in key_resolved.parents),
        "leaks": leaks,
    }


# ---------------------------------------------------------------------------
# 3. Label Import, Validation, Rater Agreement & Unblinding
# ---------------------------------------------------------------------------


def _parse_clause_status_cell(raw_val: str, clause_ids: Sequence[str]) -> Dict[str, Dict[str, str]]:
    s = (raw_val or "").strip()
    if not s:
        raise ValueError("Empty clause_status_json")
    if s.startswith("{"):
        parsed = json.loads(s)
        return {
            str(k): (
                {"status": _normalize_status(v, f"clause[{k}]"), "reason": ""}
                if isinstance(v, str)
                else {"status": _normalize_status(v["status"], f"clause[{k}]"), "reason": str(v.get("reason", ""))}
            )
            for k, v in parsed.items()
        }
    if s.lower() in VALID_CONDITION_STATUSES:
        return {cid: {"status": s.lower(), "reason": ""} for cid in clause_ids}
    out: Dict[str, Dict[str, str]] = {}
    for part in re.split(r"[;|,]+", s):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = {"status": _normalize_status(v, f"clause[{k}]"), "reason": ""}
    if not out:
        raise ValueError(f"Unparseable clause_status cell: {raw_val!r}")
    return out


def _parse_preservation_cell(raw_val: str, prompts: Sequence[str]) -> List[Dict[str, str]]:
    s = (raw_val or "").strip()
    if not s:
        return [{"requirement": p, "status": "not_applicable", "reason": ""} for p in prompts]
    if s.startswith("["):
        arr = json.loads(s)
        return [
            {
                "requirement": str(x.get("requirement", f"preserve_{i}")),
                "status": _normalize_status(x["status"], f"pres[{i}]"),
                "reason": str(x.get("reason", "")),
            }
            for i, x in enumerate(arr)
        ]
    if s.lower() in VALID_CONDITION_STATUSES:
        req = prompts[0] if prompts else "preserve_default"
        return [{"requirement": req, "status": s.lower(), "reason": ""}]
    raise ValueError(f"Unparseable preservation_status cell: {raw_val!r}")


def _parse_category_field_cell(raw_val: str) -> Dict[str, Any]:
    s = (raw_val or "").strip()
    if not s:
        return {"requested_category_change": False, "candidate_category": None, "notes": ""}
    if s.startswith("{"):
        d = json.loads(s)
        return {
            "requested_category_change": bool(d.get("requested_category_change", False)),
            "candidate_category": d.get("candidate_category"),
            "notes": str(d.get("notes", "")),
        }
    req_chg = "requested_change=yes" in s.lower() or "requested_change=true" in s.lower()
    return {"requested_category_change": req_chg, "candidate_category": s, "notes": ""}


def _load_records_from_csv(path: Path, unblind_items: Dict[str, Any], default_label_source: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = (row.get("item_id") or "").strip()
            slot = (row.get("candidate_slot") or "").strip().upper()
            rid = (row.get("rater_id") or "").strip()
            raw_cl = (row.get("clause_status_json") or "").strip()
            if not (iid and slot and rid and raw_cl):
                continue
            meta = unblind_items.get(iid, {})
            clause_ids = [c["clause_id"] for c in meta.get("clauses", [])] or ["c0"]
            pres_prompts = meta.get("preservation_prompts", [])
            eb_st = (row.get("entity_binding_status") or "not_applicable").strip() or "not_applicable"
            records.append(
                {
                    "item_id": iid,
                    "candidate_slot": slot,
                    "rater_id": rid,
                    "label_source": (row.get("label_source") or default_label_source).strip(),
                    "clause_status": _parse_clause_status_cell(raw_cl, clause_ids),
                    "preservation_status": _parse_preservation_cell(row.get("preservation_status_json") or "", pres_prompts),
                    "entity_binding": {"status": eb_st, "notes": (row.get("entity_binding_notes") or "").strip()},
                    "category_field": _parse_category_field_cell(row.get("category_field") or ""),
                    "confidence": (row.get("confidence") or "unspecified").strip(),
                    "timestamp": (row.get("timestamp") or "").strip(),
                    "notes": (row.get("notes") or "").strip(),
                    "provenance": f"csv:{path.name}",
                }
            )
    return records


def _load_adjudications_from_csv(path: Path, unblind_items: Dict[str, Any]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = (row.get("item_id") or "").strip()
            slot = (row.get("candidate_slot") or "").strip().upper()
            aid = (row.get("adjudicator_id") or "").strip()
            raw_cl = (row.get("final_clause_status_json") or "").strip()
            if not (iid and slot and aid and raw_cl):
                continue
            meta = unblind_items.get(iid, {})
            clause_ids = [c["clause_id"] for c in meta.get("clauses", [])] or ["c0"]
            pres_prompts = meta.get("preservation_prompts", [])
            eb_st = (row.get("final_entity_binding_status") or "not_applicable").strip() or "not_applicable"
            records.append(
                {
                    "item_id": iid,
                    "candidate_slot": slot,
                    "rater_id": aid,
                    "adjudicator_id": aid,
                    "adjudication_status": (row.get("adjudication_status") or "adjudicated").strip(),
                    "adjudication_rationale": (row.get("adjudication_rationale") or "").strip(),
                    "label_source": "human_blind_dual_adjudicated",
                    "clause_status": _parse_clause_status_cell(raw_cl, clause_ids),
                    "preservation_status": _parse_preservation_cell(row.get("final_preservation_status_json") or "", pres_prompts),
                    "entity_binding": {"status": eb_st, "notes": ""},
                    "category_field": _parse_category_field_cell(row.get("final_category_field") or ""),
                    "timestamp": (row.get("timestamp") or "").strip(),
                    "provenance": f"adjudication_csv:{path.name}",
                }
            )
    return records


def _compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> Tuple[float, float]:
    n = len(labels_a)
    if n == 0:
        return 0.0, 0.0
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    cats = sorted(set(labels_a) | set(labels_b))
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if 1.0 - p_e <= 1e-12:
        kappa = 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return float(p_o), float(kappa)


def _canonical_record_signature(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    cl_sig = tuple((cid, d["status"]) for cid, d in sorted(rec["clause_status"].items()))
    pr_sig = tuple((p["requirement"], p["status"]) for p in rec["preservation_status"])
    eb_sig = rec["entity_binding"]["status"]
    cat_sig = bool(rec["category_field"].get("requested_category_change", False))
    return (rec["joint_status"], cl_sig, pr_sig, eb_sig, cat_sig)


def import_and_validate_labels(
    unblind_key_path: Path,
    *,
    label_records: Optional[Sequence[Dict[str, Any]]] = None,
    rater_files: Optional[Sequence[Path]] = None,
    labels_file: Optional[Path] = None,
    adjudication_records: Optional[Sequence[Dict[str, Any]]] = None,
    adjudication_file: Optional[Path] = None,
    production: bool = True,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import, validate, and unblind multi-rater semantic labels strictly via unblind_key_v3.json."""
    uk_raw = json.loads(unblind_key_path.read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    raw_recs: List[Dict[str, Any]] = []
    if label_records is not None:
        raw_recs.extend(label_records)
    if labels_file is not None:
        lf = Path(labels_file)
        if lf.suffix.lower() == ".csv":
            raw_recs.extend(_load_records_from_csv(lf, unblind_items, default_label_source="human_blind_single"))
        elif lf.suffix.lower() == ".jsonl":
            raw_recs.extend(_load_jsonl(lf))
        else:
            raw_recs.extend(json.loads(lf.read_text(encoding="utf-8")))
    for rf in (rater_files or []):
        rfp = Path(rf)
        if rfp.suffix.lower() == ".csv":
            raw_recs.extend(_load_records_from_csv(rfp, unblind_items, default_label_source="human_blind_single"))
        elif rfp.suffix.lower() == ".jsonl":
            raw_recs.extend(_load_jsonl(rfp))
        else:
            raw_recs.extend(json.loads(rfp.read_text(encoding="utf-8")))

    raw_adj: List[Dict[str, Any]] = []
    if adjudication_records is not None:
        raw_adj.extend(adjudication_records)
    if adjudication_file is not None:
        afp = Path(adjudication_file)
        if afp.suffix.lower() == ".csv":
            raw_adj.extend(_load_adjudications_from_csv(afp, unblind_items))
        elif afp.suffix.lower() == ".jsonl":
            raw_adj.extend(_load_jsonl(afp))
        else:
            raw_adj.extend(json.loads(afp.read_text(encoding="utf-8")))

    # Validate records, join strictly by (item_id, candidate_slot), block duplicate (item_id, slot, rater_id)
    by_slot: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    distinct_raters: set = set()
    dup_blocked = 0
    for rec in raw_recs:
        v = validate_candidate_label_record(rec, production=production)
        iid, slot, rid = v["item_id"], v["candidate_slot"], v["rater_id"]
        if iid not in unblind_items:
            raise ValueError(f"Unknown item_id={iid!r} not found in unblind_key")
        if slot not in unblind_items[iid]["slot_to_candidate_id"]:
            raise ValueError(f"Unknown candidate_slot={slot!r} for item_id={iid!r}")
        if rid in by_slot[(iid, slot)]:
            dup_blocked += 1
            continue
        by_slot[(iid, slot)][rid] = v
        if rid:
            distinct_raters.add(rid)

    adj_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for arec in raw_adj:
        va = validate_candidate_label_record(
            {**arec, "label_source": arec.get("label_source", "human_blind_dual_adjudicated")},
            production=production,
        )
        iid, slot = va["item_id"], va["candidate_slot"]
        if iid not in unblind_items or slot not in unblind_items[iid]["slot_to_candidate_id"]:
            raise ValueError(f"Adjudication references unknown ({iid}, {slot})")
        adj_map[(iid, slot)] = va

    n_raters = len(distinct_raters)
    if n_raters == 0 and len(by_slot) == 0:
        return {
            "protocol_version": V3_PROTOCOL_VERSION,
            "label_status": "awaiting_human",
            "n_raters": 0,
            "raters": [],
            "inter_rater_agreement": None,
            "cohens_kappa": None,
            "percent_agreement": None,
            "n_disagreements_pre_adjudication": 0,
            "n_unresolved_disagreements": 0,
            "duplicate_rater_blocked": dup_blocked,
            "n_items_total": len(unblind_items),
            "n_items_labeled": 0,
            "n_slots_labeled": 0,
            "items": {},
        }

    # Pre-adjudication pairwise inter-rater agreement (ONLY when >= 2 raters overlap!)
    pair_lists: Dict[Tuple[str, str], Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    n_disagree_pre = 0
    for (iid, slot), rmap in sorted(by_slot.items()):
        rids = sorted(rmap.keys())
        if len(rids) >= 2:
            sigs = {_canonical_record_signature(rmap[r]) for r in rids}
            if len(sigs) > 1:
                n_disagree_pre += 1
            for i in range(len(rids)):
                for j in range(i + 1, len(rids)):
                    ra, rb = rids[i], rids[j]
                    pair_lists[(ra, rb)][0].append(rmap[ra]["joint_status"])
                    pair_lists[(ra, rb)][1].append(rmap[rb]["joint_status"])

    if n_raters < 2 or not pair_lists:
        inter_agreement: Any = "not_applicable_single_rater" if n_raters == 1 else None
        kappa_val: Optional[float] = None
        pct_agree_val: Optional[float] = None
        pair_details: Dict[str, Any] = {}
    else:
        pair_details = {}
        kappas: List[float] = []
        agrees: List[float] = []
        for (ra, rb), (la, lb) in sorted(pair_lists.items()):
            po, kp = _compute_cohens_kappa(la, lb)
            kappas.append(kp)
            agrees.append(po)
            pair_details[f"{ra}__vs__{rb}"] = {"n_shared": len(la), "percent_agreement": po, "cohens_kappa": kp}
        kappa_val = float(np.mean(kappas))
        pct_agree_val = float(np.mean(agrees))
        inter_agreement = {
            "percent_agreement": pct_agree_val,
            "cohens_kappa": kappa_val,
            "n_disagreements_pre_adjudication": n_disagree_pre,
            "pairwise": pair_details,
        }

    # Order-invariant resolution per (item_id, candidate_slot)
    resolved_items: Dict[str, Dict[str, Any]] = {}
    n_unresolved = 0
    n_slots_resolved = 0
    n_slots_unknown_joint = 0

    for (iid, slot), rmap in sorted(by_slot.items()):
        uk_it = unblind_items[iid]
        cid = uk_it["slot_to_candidate_id"][slot]
        rids = sorted(rmap.keys())
        adj = adj_map.get((iid, slot))

        if adj is not None:
            chosen = dict(adj)
            chosen["adjudication_status"] = adj.get("adjudication_status", "adjudicated")
            adj_synth = (not production) and adj.get("label_source") == "synthetic_test_only"
            chosen["label_source"] = "synthetic_test_only" if adj_synth else "human_blind_dual_adjudicated"
            chosen["status"] = "resolved"
        elif len(rids) == 1:
            chosen = dict(rmap[rids[0]])
            chosen["adjudication_status"] = "single_rater_no_adjudication"
            chosen["status"] = "resolved"
        else:
            sigs = {_canonical_record_signature(rmap[r]): rmap[r] for r in rids}
            if len(sigs) == 1:
                chosen = dict(rmap[rids[0]])
                chosen["rater_id"] = "+".join(rids)
                all_synth = (not production) and all(
                    rmap[r].get("label_source") == "synthetic_test_only" for r in rids
                )
                chosen["label_source"] = "synthetic_test_only" if all_synth else "human_blind_dual_adjudicated"
                chosen["adjudication_status"] = "agreed"
                chosen["status"] = "resolved"
            else:
                # Disagreement WITHOUT explicit adjudication MUST stay `disagreement_unresolved`!
                n_unresolved += 1
                chosen = {
                    "item_id": iid,
                    "candidate_slot": slot,
                    "clause_status": {
                        c["clause_id"]: {"status": "unknown", "reason": "disagreement_unresolved"}
                        for c in uk_it.get("clauses", [{"clause_id": "c0"}])
                    },
                    "preservation_status": [],
                    "entity_binding": {"status": "unknown", "notes": "disagreement_unresolved"},
                    "category_field": {"requested_category_change": False, "candidate_category": None, "notes": ""},
                    "joint_status": "disagreement_unresolved",
                    "status": "disagreement_unresolved",
                    "label_source": "human_blind_dual_adjudicated",
                    "adjudication_status": "disagreement_unresolved",
                    "rater_id": "+".join(rids),
                    "rater_submissions": {r: rmap[r] for r in rids},
                }

        if chosen["status"] == "resolved":
            n_slots_resolved += 1
        if chosen["joint_status"] == "unknown":
            n_slots_unknown_joint += 1

        if iid not in resolved_items:
            resolved_items[iid] = {
                "item_id": iid,
                "suite_tags": uk_it["suite_tags"],
                "dataset": uk_it["dataset"],
                "query_id": uk_it["query_id"],
                "ref_id": uk_it["ref_id"],
                "episode_id": uk_it.get("episode_id"),
                "source_group_id": uk_it.get("source_group_id"),
                "combination_id": uk_it.get("combination_id"),
                "sampling_stratum": uk_it.get("sampling_stratum"),
                "inclusion_prob_or_scope": uk_it.get("inclusion_prob_or_scope"),
                "candidates_by_id": {},
                "candidates_by_slot": {},
            }
        cand_entry = {**chosen, "candidate_id": cid}
        resolved_items[iid]["candidates_by_slot"][slot] = cand_entry
        resolved_items[iid]["candidates_by_id"][cid] = cand_entry

    has_dual = any(len(rmap) >= 2 for rmap in by_slot.values()) or len(adj_map) > 0
    if not production and all(
        v["label_source"] == "synthetic_test_only"
        for rmap in by_slot.values()
        for v in rmap.values()
    ):
        top_status = "synthetic_test_only"
    elif has_dual:
        top_status = "human_blind_dual_adjudicated"
    else:
        top_status = "human_blind_single"

    # Per-suite coverage summary
    suite_cov: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "labeled": 0, "resolved": 0, "unresolved": 0})
    for iid, uk_it in unblind_items.items():
        r_it = resolved_items.get(iid)
        for st in uk_it["suite_tags"]:
            suite_cov[st]["total"] += 1
            if r_it is not None:
                suite_cov[st]["labeled"] += 1
                has_unres = any(c["status"] == "disagreement_unresolved" for c in r_it["candidates_by_slot"].values())
                if has_unres:
                    suite_cov[st]["unresolved"] += 1
                else:
                    suite_cov[st]["resolved"] += 1

    result = {
        "protocol_version": V3_PROTOCOL_VERSION,
        "label_status": top_status,
        "production_mode": production,
        "n_raters": n_raters,
        "raters": sorted(distinct_raters),
        "inter_rater_agreement": inter_agreement,
        "cohens_kappa": kappa_val,
        "percent_agreement": pct_agree_val,
        "n_disagreements_pre_adjudication": n_disagree_pre,
        "n_unresolved_disagreements": n_unresolved,
        "duplicate_rater_blocked": dup_blocked,
        "n_items_total": len(unblind_items),
        "n_items_labeled": len(resolved_items),
        "n_slots_labeled": len(by_slot),
        "n_slots_resolved": n_slots_resolved,
        "n_slots_unknown_joint": n_slots_unknown_joint,
        "suite_coverage": dict(sorted(suite_cov.items())),
        "items": resolved_items,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 4. Zero-GPU Aggregation Helpers (E08, V04, F26, E15)
# ---------------------------------------------------------------------------


def score_v04_aggregators_stable(atomic_scores: np.ndarray, tau: float = 0.05) -> Dict[str, np.ndarray]:
    """Numerically stable mean, min, and normalized soft-min `-tau * log(mean_j exp(-s_j / tau))`."""
    arr = np.asarray(atomic_scores, dtype=np.float64)
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    s_mean = np.mean(arr, axis=-1)
    s_min = np.min(arr, axis=-1)
    scaled = -arr / float(tau)
    m_max = np.max(scaled, axis=-1, keepdims=True)
    # Subtract m_max before exp -> max exponent <= 0.0, NEVER overflows!
    exp_terms = np.exp(scaled - m_max)
    mean_exp = np.mean(exp_terms, axis=-1)
    s_softmin = -float(tau) * (m_max.squeeze(-1) + np.log(np.maximum(mean_exp, 1e-300)))
    return {"mean": s_mean, "min": s_min, "soft_min": s_softmin}


def _det_top1_index(scores: Sequence[float], cand_ids: Sequence[str]) -> int:
    return min(range(len(scores)), key=lambda i: (-float(scores[i]), str(cand_ids[i])))


def _cluster_boot_ci(
    vals: Sequence[float],
    groups: Sequence[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    if not vals:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_groups": 0}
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
    return {
        "mean": pt,
        "ci_low": float(np.quantile(bm, 0.025)),
        "ci_high": float(np.quantile(bm, 0.975)),
        "n": len(vals),
        "n_groups": len(gkeys),
    }


def _extract_bank_scores_for_item(
    bank_rec: Dict[str, Any],
    ordered_cand_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize candidate-bank scores into `(atomic [K, M], joint [K])` aligned to ordered_cand_ids."""
    bank_cids = [str(c) for c in bank_rec.get("candidate_ids", ordered_cand_ids)]
    cid_to_bi = {c: i for i, c in enumerate(bank_cids)}
    raw_atomic = bank_rec["atomic_scores"]
    raw_joint = bank_rec["joint_scores"]

    if isinstance(raw_joint, dict):
        joint = np.array([float(raw_joint[str(c)]) for c in ordered_cand_ids], dtype=np.float64)
    else:
        joint = np.array([float(raw_joint[cid_to_bi[str(c)]]) for c in ordered_cand_ids], dtype=np.float64)

    if isinstance(raw_atomic, dict):
        first_val = next(iter(raw_atomic.values()))
        if isinstance(first_val, dict):
            cl_keys = sorted(raw_atomic.keys())
            atomic = np.array(
                [[float(raw_atomic[ck][str(c)]) for ck in cl_keys] for c in ordered_cand_ids],
                dtype=np.float64,
            )
        else:
            atomic = np.array([list(map(float, raw_atomic[str(c)])) for c in ordered_cand_ids], dtype=np.float64)
    else:
        arr = np.asarray(raw_atomic, dtype=np.float64)
        # Support either [K, M] or [M, K]
        if arr.shape[0] != len(bank_cids) and arr.shape[1] == len(bank_cids):
            arr = arr.T
        atomic = np.array([arr[cid_to_bi[str(c)]] for c in ordered_cand_ids], dtype=np.float64)
    return atomic, joint


def aggregate_e08_with_labels(
    episodes: Sequence[Dict[str, Any]],
    imported_labels: Dict[str, Any],
    bank_scores_by_item: Dict[str, Dict[str, Any]],
    eps_tie: float = 1e-5,
) -> Dict[str, Any]:
    """Compute E08 valid-set metrics (`atomic_success[j]`, `D`, `conditional_joint_drop` + bounds,
    `exact_all@1`, 2-clause `drop_any == drop_A + drop_B - drop_both`, and legacy v2 comparison).
    """
    items_lbl = imported_labels.get("items", {})
    n_total = len(episodes)
    n_suff_labeled = 0
    n_with_joint_valid = 0
    atomic_succ_counts: Dict[str, int] = defaultdict(int)
    atomic_unknown_counts: Dict[str, int] = defaultdict(int)
    atomic_den_counts: Dict[str, int] = defaultdict(int)

    D_records: List[Dict[str, Any]] = []
    exact_all_valid = 0
    exact_all_unknown = 0
    legacy_any_n = legacy_any_drop = legacy_all_n = legacy_all_drop = 0

    for ep in episodes:
        iid = ep["item_id"]
        lbl_it = items_lbl.get(iid)
        bank_rec = bank_scores_by_item.get(iid)
        if lbl_it is None or bank_rec is None:
            continue

        cands_by_id = lbl_it["candidates_by_id"]
        cand_ids = sorted(cands_by_id.keys())
        if any(cands_by_id[c].get("status") == "disagreement_unresolved" for c in cand_ids):
            continue
        if not cand_ids:
            continue

        n_suff_labeled += 1
        atomic, joint = _extract_bank_scores_for_item(bank_rec, cand_ids)
        n_clauses = atomic.shape[1]
        clause_ids = sorted({cid for c in cand_ids for cid in cands_by_id[c]["clause_status"].keys()})
        if len(clause_ids) < n_clauses:
            clause_ids = [f"c{j}" for j in range(n_clauses)]

        joint_valid_set = {c for c in cand_ids if cands_by_id[c]["joint_status"] == "joint_valid"}
        if joint_valid_set:
            n_with_joint_valid += 1

        f_idx = _det_top1_index(joint, cand_ids)
        f_cand = cand_ids[f_idx]
        f_joint_st = cands_by_id[f_cand]["joint_status"]
        if f_joint_st == "joint_valid":
            exact_all_valid += 1
        elif f_joint_st == "unknown":
            exact_all_unknown += 1

        all_atomic_ok = True
        any_atomic_ok = False
        per_clause_ok: List[bool] = []
        for j in range(n_clauses):
            cid_j = clause_ids[j] if j < len(clause_ids) else f"c{j}"
            a_idx = _det_top1_index(atomic[:, j], cand_ids)
            a_cand = cand_ids[a_idx]
            st_j = cands_by_id[a_cand]["clause_status"].get(cid_j, {}).get("status", "unknown")
            atomic_den_counts[cid_j] += 1
            if st_j == "satisfied":
                atomic_succ_counts[cid_j] += 1
                per_clause_ok.append(True)
                any_atomic_ok = True
            else:
                per_clause_ok.append(False)
                all_atomic_ok = False
                if st_j == "unknown":
                    atomic_unknown_counts[cid_j] += 1

        # Legacy v2 designated-target tracking (explicitly labeled as legacy!)
        desig = ep.get("designated_target_id")
        if desig in cands_by_id:
            d_idx = cand_ids.index(desig)
            c_desig_ok = [_det_top1_index(atomic[:, j], cand_ids) == d_idx for j in range(n_clauses)]
            f_desig_ok = (f_idx == d_idx)
            if any(c_desig_ok):
                legacy_any_n += 1
                if not f_desig_ok:
                    legacy_any_drop += 1
            if all(c_desig_ok):
                legacy_all_n += 1
                if not f_desig_ok:
                    legacy_all_drop += 1

        if joint_valid_set and all_atomic_ok:
            f_cl_statuses = [
                cands_by_id[f_cand]["clause_status"].get(clause_ids[j], {}).get("status", "unknown")
                for j in range(n_clauses)
            ]
            D_records.append(
                {
                    "item_id": iid,
                    "top1_cand": f_cand,
                    "top1_joint_status": f_joint_st,
                    "top1_clause_statuses": f_cl_statuses,
                    "n_clauses": n_clauses,
                }
            )

    nD = len(D_records)
    k_inv = sum(1 for r in D_records if r["top1_joint_status"] == "joint_invalid")
    k_unk = sum(1 for r in D_records if r["top1_joint_status"] == "unknown")
    k_val = sum(1 for r in D_records if r["top1_joint_status"] == "joint_valid")

    # 2-clause constraint retention / drop identity on resolved 2-clause subset of D
    d2_res = [
        r
        for r in D_records
        if r["n_clauses"] == 2
        and r["top1_clause_statuses"][0] in ("satisfied", "violated")
        and r["top1_clause_statuses"][1] in ("satisfied", "violated")
    ]
    n_d2 = len(d2_res)
    if n_d2 > 0:
        dA = sum(1 for r in d2_res if r["top1_clause_statuses"][0] == "violated") / n_d2
        dB = sum(1 for r in d2_res if r["top1_clause_statuses"][1] == "violated") / n_d2
        dBoth = sum(
            1
            for r in d2_res
            if r["top1_clause_statuses"][0] == "violated" and r["top1_clause_statuses"][1] == "violated"
        ) / n_d2
        dAny = sum(
            1
            for r in d2_res
            if r["top1_clause_statuses"][0] == "violated" or r["top1_clause_statuses"][1] == "violated"
        ) / n_d2
        drop_identity = {
            "n_2clause_resolved_D": n_d2,
            "drop_A": dA,
            "drop_B": dB,
            "drop_both": dBoth,
            "drop_any": dAny,
            "identity_gap": abs(dAny - (dA + dB - dBoth)),
        }
    else:
        drop_identity = {"n_2clause_resolved_D": 0, "drop_A": None, "drop_B": None, "drop_both": None, "drop_any": None, "identity_gap": None}

    return {
        "n_total": n_total,
        "n_sufficiently_labeled": n_suff_labeled,
        "n_with_joint_valid": n_with_joint_valid,
        "D": nD,
        "D_over_N_total": nD / max(n_total, 1),
        "D_over_N_labeled": nD / max(n_suff_labeled, 1) if n_suff_labeled else None,
        "atomic_success_rates": {
            ck: {
                "k_satisfied": atomic_succ_counts[ck],
                "k_unknown": atomic_unknown_counts[ck],
                "n": atomic_den_counts[ck],
                "rate": atomic_succ_counts[ck] / max(atomic_den_counts[ck], 1),
            }
            for ck in sorted(atomic_den_counts.keys())
        },
        "conditional_joint_drop": {
            "k_invalid": k_inv,
            "k_unknown": k_unk,
            "k_valid": k_val,
            "n_D": nD,
            "point_verified": (k_inv / nD) if nD else None,
            "bounds_unknown": [k_inv / nD, (k_inv + k_unk) / nD] if nD else [None, None],
        },
        "exact_all_at1": {
            "k_valid": exact_all_valid,
            "k_unknown": exact_all_unknown,
            "n_labeled": n_suff_labeled,
            "point_verified": (exact_all_valid / n_suff_labeled) if n_suff_labeled else None,
            "bounds_unknown": [exact_all_valid / n_suff_labeled, (exact_all_valid + exact_all_unknown) / n_suff_labeled]
            if n_suff_labeled
            else [None, None],
        },
        "two_clause_drop_identity": drop_identity,
        "legacy_v2_designated_target_comparison": {
            "designated_target_any_drop": {"k": legacy_any_drop, "n": legacy_any_n, "rate": legacy_any_drop / max(legacy_any_n, 1) if legacy_any_n else None},
            "designated_target_all_drop": {"k": legacy_all_drop, "n": legacy_all_n, "rate": legacy_all_drop / max(legacy_all_n, 1) if legacy_all_n else None},
        },
    }


def _count_verified_violations(cand_lbl: Dict[str, Any]) -> Optional[int]:
    """Return count of violated required conditions, or None if joint_status is unknown/unresolved."""
    jst = cand_lbl.get("joint_status")
    if jst == "joint_valid":
        return 0
    if jst != "joint_invalid":
        return None
    n_viol = 0
    for entry in cand_lbl.get("clause_status", {}).values():
        if entry.get("status") == "violated":
            n_viol += 1
    for pe in cand_lbl.get("preservation_status", []):
        if pe.get("status") == "violated":
            n_viol += 1
    eb = cand_lbl.get("entity_binding")
    if eb and eb.get("status") == "violated":
        n_viol += 1
    return n_viol


def aggregate_v04_with_labels(
    dev_episodes: Sequence[Dict[str, Any]],
    test_episodes: Sequence[Dict[str, Any]],
    imported_labels: Dict[str, Any],
    bank_scores_by_item: Dict[str, Dict[str, Any]],
    taus: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50),
    eps_tie: float = 1e-5,
) -> Dict[str, Any]:
    """Compare V04 aggregators (`native_joint`, `mean`, `min`, `soft_min`) on identical candidate bank."""
    items_lbl = imported_labels.get("items", {})

    # Calibrate soft_min tau strictly on dev_episodes with verified labels
    dev_labeled: List[Tuple[np.ndarray, List[str], Dict[str, Any]]] = []
    for ep in dev_episodes:
        iid = ep["item_id"]
        lbl = items_lbl.get(iid)
        brec = bank_scores_by_item.get(iid)
        if lbl is None or brec is None:
            continue
        cids = sorted(lbl["candidates_by_id"].keys())
        if any(lbl["candidates_by_id"][c].get("status") == "disagreement_unresolved" for c in cids):
            continue
        if not any(lbl["candidates_by_id"][c]["joint_status"] == "joint_valid" for c in cids):
            continue
        atomic, _ = _extract_bank_scores_for_item(brec, cids)
        dev_labeled.append((atomic, cids, lbl["candidates_by_id"]))

    if dev_labeled:
        best_tau = float(taus[0])
        best_dev_acc = -1.0
        for t_cand in taus:
            hits = 0
            for atomic, cids, cby in dev_labeled:
                sc = score_v04_aggregators_stable(atomic, tau=float(t_cand))["soft_min"]
                top_c = cids[_det_top1_index(sc, cids)]
                if cby[top_c]["joint_status"] == "joint_valid":
                    hits += 1
            acc = hits / len(dev_labeled)
            if acc > best_dev_acc:
                best_dev_acc = acc
                best_tau = float(t_cand)
        cal_status = "dev_calibrated"
    else:
        best_tau = 0.05
        best_dev_acc = None
        cal_status = "uncalibrated_dev_lacks_labels"

    methods = ("native_joint", "mean", "min", "soft_min")
    exact_hits: Dict[str, List[float]] = {m: [] for m in methods}
    exact_groups: List[str] = []
    n_unknown_top1: Dict[str, int] = {m: 0 for m in methods}

    micro_wins: Dict[str, int] = {m: 0 for m in methods}
    micro_ties: Dict[str, int] = {m: 0 for m in methods}
    micro_tot = 0
    macro_pair_rates: Dict[str, List[float]] = {m: [] for m in methods}
    macro_any_outrank: Dict[str, List[float]] = {m: [] for m in methods}
    macro_groups: List[str] = []

    for ep in test_episodes:
        iid = ep["item_id"]
        lbl = items_lbl.get(iid)
        brec = bank_scores_by_item.get(iid)
        if lbl is None or brec is None:
            continue
        cby = lbl["candidates_by_id"]
        cids = sorted(cby.keys())
        if any(cby[c].get("status") == "disagreement_unresolved" for c in cids):
            continue
        atomic, joint = _extract_bank_scores_for_item(brec, cids)
        aggs = score_v04_aggregators_stable(atomic, tau=best_tau)
        score_map = {
            "native_joint": joint,
            "mean": aggs["mean"],
            "min": aggs["min"],
            "soft_min": aggs["soft_min"],
        }

        grp = str(lbl.get("source_group_id") or lbl.get("ref_id") or iid)
        exact_groups.append(grp)
        for m in methods:
            top_c = cids[_det_top1_index(score_map[m], cids)]
            jst = cby[top_c]["joint_status"]
            exact_hits[m].append(1.0 if jst == "joint_valid" else 0.0)
            if jst == "unknown":
                n_unknown_top1[m] += 1

        valid_idxs = [i for i, c in enumerate(cids) if cby[c]["joint_status"] == "joint_valid"]
        one_v_idxs = [i for i, c in enumerate(cids) if _count_verified_violations(cby[c]) == 1]
        if valid_idxs and one_v_idxs:
            macro_groups.append(grp)
            ep_pairs = len(valid_idxs) * len(one_v_idxs)
            micro_tot += ep_pairs
            for m in methods:
                vec = score_map[m]
                ep_w = 0
                for vi in one_v_idxs:
                    for gi in valid_idxs:
                        diff = float(vec[vi] - vec[gi])
                        if diff > eps_tie:
                            micro_wins[m] += 1
                            ep_w += 1
                        elif abs(diff) <= eps_tie:
                            micro_ties[m] += 1
                macro_pair_rates[m].append(ep_w / ep_pairs)
                any_out = 1.0 if max(float(vec[vi]) for vi in one_v_idxs) > max(float(vec[gi]) for gi in valid_idxs) + eps_tie else 0.0
                macro_any_outrank[m].append(any_out)

    by_method: Dict[str, Any] = {}
    for m in methods:
        by_method[m] = {
            "exact_all_at1": _cluster_boot_ci(exact_hits[m], exact_groups),
            "n_unknown_top1": n_unknown_top1[m],
            "p_1viol_outranks_valid_micro": {
                "wins": micro_wins[m],
                "ties": micro_ties[m],
                "n_pairs": micro_tot,
                "win_rate": (micro_wins[m] / micro_tot) if micro_tot else None,
                "half_tie_rate": ((micro_wins[m] + 0.5 * micro_ties[m]) / micro_tot) if micro_tot else None,
            },
            "p_1viol_outranks_valid_macro_pair": _cluster_boot_ci(macro_pair_rates[m], macro_groups),
            "p_any_1viol_outranks_best_valid_macro": _cluster_boot_ci(macro_any_outrank[m], macro_groups),
        }

    # Rescue/harm vs baseline (`native_joint` AND `mean`)
    paired_contrasts: Dict[str, Any] = {}
    for ma, mb in [("min", "mean"), ("soft_min", "mean"), ("min", "native_joint"), ("soft_min", "native_joint")]:
        ha = exact_hits[ma]
        hb = exact_hits[mb]
        rescue = sum(1 for a, b in zip(ha, hb) if a == 1.0 and b == 0.0)
        harm = sum(1 for a, b in zip(ha, hb) if a == 0.0 and b == 1.0)
        diffs = [a - b for a, b in zip(ha, hb)]
        paired_contrasts[f"{ma}_minus_{mb}"] = {
            "rescue": rescue,
            "harm": harm,
            "n_episodes": len(diffs),
            "delta_exact_all_at1": _cluster_boot_ci(diffs, exact_groups),
        }

    return {
        "calibration_status": cal_status,
        "tau_selected": best_tau,
        "dev_n_labeled": len(dev_labeled),
        "dev_softmin_exact_all_at1": best_dev_acc,
        "test_n_labeled": len(exact_groups),
        "test_n_1viol_episodes": len(macro_groups),
        "by_method": by_method,
        "paired_contrasts": paired_contrasts,
    }


def aggregate_f26_with_labels(
    episodes: Sequence[Dict[str, Any]],
    imported_labels: Dict[str, Any],
    bank_scores_by_item: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute F26 preservation audit respecting requested category changes (category_field)."""
    items_lbl = imported_labels.get("items", {})
    n_total = len(episodes)
    n_labeled = 0
    edit_sat = pres_sat = pres_viol = pres_unk = pres_na = both_ok = req_cat_chg = 0
    edit_sat_flags: List[float] = []
    pres_viol_flags: List[float] = []
    both_ok_flags: List[float] = []
    groups: List[str] = []

    for ep in episodes:
        iid = ep["item_id"]
        lbl = items_lbl.get(iid)
        brec = bank_scores_by_item.get(iid)
        if lbl is None or brec is None:
            continue
        cby = lbl["candidates_by_id"]
        cids = sorted(cby.keys())
        if any(cby[c].get("status") == "disagreement_unresolved" for c in cids):
            continue
        _, joint = _extract_bank_scores_for_item(brec, cids)
        top_c = cids[_det_top1_index(joint, cids)]
        clbl = cby[top_c]
        n_labeled += 1
        groups.append(str(lbl.get("ref_id") or lbl.get("source_group_id") or iid))

        cl_statuses = [d["status"] for d in clbl["clause_status"].values() if d["status"] != "not_applicable"]
        e_ok = bool(cl_statuses) and all(s == "satisfied" for s in cl_statuses)
        e_viol = any(s == "violated" for s in cl_statuses)

        # Preservation status (excluding category_field requested category change!)
        cat_f = clbl.get("category_field", {})
        is_req_cat_chg = bool(cat_f.get("requested_category_change", False))
        if is_req_cat_chg:
            req_cat_chg += 1

        pr_statuses = [p["status"] for p in clbl.get("preservation_status", []) if p["status"] != "not_applicable"]
        if not pr_statuses:
            p_st = "not_applicable"
            pres_na += 1
        elif any(s == "violated" for s in pr_statuses):
            p_st = "violated"
            pres_viol += 1
        elif all(s == "satisfied" for s in pr_statuses):
            p_st = "satisfied"
            pres_sat += 1
        else:
            p_st = "unknown"
            pres_unk += 1

        if e_ok:
            edit_sat += 1
        is_both = e_ok and (p_st in ("satisfied", "not_applicable"))
        if is_both:
            both_ok += 1

        edit_sat_flags.append(1.0 if e_ok else 0.0)
        pres_viol_flags.append(1.0 if p_st == "violated" else 0.0)
        both_ok_flags.append(1.0 if is_both else 0.0)

    n_pres_resolved = pres_sat + pres_viol
    return {
        "n_total": n_total,
        "n_labeled": n_labeled,
        "n_requested_category_change": req_cat_chg,
        "counts": {
            "edit_satisfied": edit_sat,
            "preserve_satisfied": pres_sat,
            "preserve_violated": pres_viol,
            "preserve_unknown": pres_unk,
            "preserve_not_applicable": pres_na,
            "both_ok": both_ok,
        },
        "unknown_coverage": pres_unk / max(n_labeled, 1) if n_labeled else None,
        "unconditional_rates": {
            "edit_satisfied": _cluster_boot_ci(edit_sat_flags, groups),
            "preserve_violated": _cluster_boot_ci(pres_viol_flags, groups),
            "both_ok": _cluster_boot_ci(both_ok_flags, groups),
        },
        "conditional_preserve_violated_over_resolved": (pres_viol / n_pres_resolved) if n_pres_resolved else None,
    }


def aggregate_e15_with_labels(
    episodes: Sequence[Dict[str, Any]],
    imported_labels: Dict[str, Any],
    bank_scores_by_item: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Certify E15 present/absent finite pools ONLY when all absent candidates are verified joint_invalid (0 unknowns)."""
    items_lbl = imported_labels.get("items", {})
    n_total = len(episodes)
    n_certified_present = 0
    n_certified_absent = 0
    n_unverified_unknown = 0
    n_contaminated_absent = 0

    pres_top1: List[float] = []
    abs_top1: List[float] = []
    pres_margin: List[float] = []
    abs_margin: List[float] = []

    n_with_bank = 0
    for ep in episodes:
        iid = ep["item_id"]
        lbl = items_lbl.get(iid)
        brec = bank_scores_by_item.get(iid)
        if brec is not None:
            n_with_bank += 1
        if lbl is None or brec is None:
            continue
        cby = lbl["candidates_by_id"]
        pool_pres = [str(c) for c in ep["pool_present"] if c in cby]
        pool_abs = [str(c) for c in ep["pool_absent"] if c in cby]
        if len(pool_pres) < len(ep["pool_present"]) or len(pool_abs) < len(ep["pool_absent"]):
            n_unverified_unknown += 1
            continue
        if any(cby[c].get("status") == "disagreement_unresolved" for c in pool_pres + pool_abs):
            n_unverified_unknown += 1
            continue

        pres_ok = any(cby[c]["joint_status"] == "joint_valid" for c in pool_pres)
        abs_has_valid = any(cby[c]["joint_status"] == "joint_valid" for c in pool_abs)
        abs_has_unk = any(cby[c]["joint_status"] == "unknown" for c in pool_abs)
        abs_certified = (not abs_has_valid) and (not abs_has_unk) and all(
            cby[c]["joint_status"] == "joint_invalid" for c in pool_abs
        )

        if abs_has_valid:
            n_contaminated_absent += 1
        if abs_has_unk:
            n_unverified_unknown += 1
        if pres_ok:
            n_certified_present += 1
        if abs_certified:
            n_certified_absent += 1

        if pres_ok and abs_certified:
            all_cids = sorted(set(pool_pres + pool_abs))
            _, joint = _extract_bank_scores_for_item(brec, all_cids)
            sc_map = {c: float(joint[i]) for i, c in enumerate(all_cids)}
            sp = sorted((sc_map[c] for c in pool_pres), reverse=True)
            sa = sorted((sc_map[c] for c in pool_abs), reverse=True)
            pres_top1.append(sp[0])
            abs_top1.append(sa[0])
            pres_margin.append(sp[0] - sp[1] if len(sp) >= 2 else 0.0)
            abs_margin.append(sa[0] - sa[1] if len(sa) >= 2 else 0.0)

    def _simple_auroc(pos_vals: Sequence[float], neg_vals: Sequence[float]) -> Optional[float]:
        if not pos_vals or not neg_vals:
            return None
        wins = 0.0
        tot = len(pos_vals) * len(neg_vals)
        for p in pos_vals:
            for n in neg_vals:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / tot

    return {
        "n_total": n_total,
        "n_episodes_with_bank_scores": n_with_bank,
        "e15_bank_status": (
            "locked_e15_float_bank_loaded" if n_with_bank > 0 else "no_locked_e15_float_bank_in_v3_scope_yet"
        ),
        "n_certified_present": n_certified_present,
        "n_certified_absent": n_certified_absent,
        "n_unverified_due_to_unknown": n_unverified_unknown,
        "n_contaminated_valid_in_absent": n_contaminated_absent,
        "n_certified_pairs": len(pres_top1),
        "auroc_top1_certified": _simple_auroc(pres_top1, abs_top1),
        "auroc_margin_certified": _simple_auroc(pres_margin, abs_margin),
    }


def load_locked_candidate_banks(
    banks_path: Path,
    unblind_items: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load locked candidate-bank float scores grouped by `model__arm` -> `{item_id: record}`.

    Supports matching records by explicit `item_id`, or via `(dataset, episode_id)` / `(dataset, query_id)`
    against `unblind_items`.
    """
    ep_lookup: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    q_lookup: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    if unblind_items:
        for iid, meta in unblind_items.items():
            ds = str(meta.get("dataset", "")).lower()
            if meta.get("episode_id"):
                ep_lookup[(ds, str(meta["episode_id"]))].append(iid)
            if meta.get("query_id"):
                q_lookup[(ds, str(meta["query_id"]))].append(iid)

    files = [banks_path] if banks_path.is_file() else sorted(banks_path.glob("*.jsonl"))
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for fp in files:
        for rec in _load_jsonl(fp):
            mk = str(rec.get("model") or rec.get("model_id") or "default_model")
            arm = str(rec.get("arm") or "baseline")
            mkey = f"{mk}__{arm}"
            if rec.get("item_id") and (not unblind_items or rec["item_id"] in unblind_items):
                target_iids = [str(rec["item_id"])]
            else:
                ds = str(rec.get("dataset", "")).lower()
                target_iids = []
                if rec.get("episode_id"):
                    target_iids.extend(ep_lookup.get((ds, str(rec["episode_id"])), []))
                if not target_iids and rec.get("query_id"):
                    target_iids.extend(q_lookup.get((ds, str(rec["query_id"])), []))
            for iid in target_iids:
                grouped[mkey][iid] = rec
    return dict(grouped)


def aggregate_with_labels(
    unblind_key_path: Path,
    imported_labels: Dict[str, Any],
    bank_scores_by_item: Dict[str, Dict[str, Any]],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all zero-GPU label-dependent aggregations (E08, V04, F26, E15) from validated labels + locked scores."""
    uk_raw = json.loads(unblind_key_path.read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    fiq_split_by_ep: Dict[str, str] = {}
    root_cand = unblind_key_path.parent.parent
    split_cands = [root_cand / "locked_banks/e08_fiq_4state_stratified_split.json"]
    if root_cand.parent.name == "revisions":
        split_cands.append(root_cand.parent.parent / "locked_banks/e08_fiq_4state_stratified_split.json")
    for sp_p in split_cands:
        if sp_p.is_file():
            sp_doc = json.loads(sp_p.read_text(encoding="utf-8"))
            fiq_split_by_ep = {str(k): str(v) for k, v in (sp_doc.get("split_by_episode_id") or {}).items()}
            break

    e08_edir_dev, e08_edir_test, e08_fiq = [], [], []
    f26_eps, e15_eps = [], []

    for iid, meta in sorted(unblind_items.items()):
        tags = set(meta.get("suite_tags", []))
        ds = meta.get("dataset")
        strata = meta.get("sampling_stratum", [])
        if isinstance(strata, str):
            strata = [strata]
        scope = meta.get("inclusion_prob_or_scope", {})
        slot_to_role = meta.get("slot_to_role_in_v2", {})
        slot_to_cid = meta.get("slot_to_candidate_id", {})
        designated_tid: Optional[str] = None
        for slot, role in sorted(slot_to_role.items()):
            if role in ("v2_designated_pos", "v2_fiq_state_11"):
                designated_tid = slot_to_cid.get(slot)
                break
        rec = {
            "item_id": iid,
            "dataset": ds,
            "episode_id": meta.get("episode_id"),
            "strata": strata,
            "designated_target_id": designated_tid,
        }
        if "E08_V04" in tags:
            if ds == "edir":
                if any("dev" in s for s in strata):
                    e08_edir_dev.append(rec)
                else:
                    e08_edir_test.append(rec)
            elif ds == "fashioniq":
                e08_fiq.append(rec)
        if "E09_F26" in tags:
            f26_eps.append(rec)
        if "E15" in tags:
            e15_sc = scope.get("E15", {})
            if "pool_present" in e15_sc and "pool_absent" in e15_sc:
                e15_eps.append({**rec, "pool_present": e15_sc["pool_present"], "pool_absent": e15_sc["pool_absent"]})

    # Use stratified dev/test split from bank_scores_by_item or locked split manifest; fall back ONLY if absent
    fiq_dev_strat: List[Dict[str, Any]] = []
    fiq_test_strat: List[Dict[str, Any]] = []
    for ep in e08_fiq:
        brec = bank_scores_by_item.get(ep["item_id"], {})
        sp_lbl = brec.get("stratified_split") or fiq_split_by_ep.get(str(ep.get("episode_id") or ""))
        if sp_lbl == "dev":
            fiq_dev_strat.append(ep)
        elif sp_lbl == "test":
            fiq_test_strat.append(ep)
    if e08_fiq and (len(fiq_dev_strat) + len(fiq_test_strat) == len(e08_fiq)):
        v04_fiq_dev, v04_fiq_test = fiq_dev_strat, fiq_test_strat
        fiq_split_source = "stratified_split"
    else:
        v04_fiq_dev = e08_fiq[: len(e08_fiq) // 2]
        v04_fiq_test = e08_fiq[len(e08_fiq) // 2 :]
        fiq_split_source = "half_fallback_no_stratified_split"

    e15_res = aggregate_e15_with_labels(e15_eps, imported_labels, bank_scores_by_item)
    res = {
        "protocol_version": V3_PROTOCOL_VERSION,
        "label_status": imported_labels.get("label_status"),
        "n_raters": imported_labels.get("n_raters"),
        "gpu_calls": 0,
        "v04_fiq_split_source": fiq_split_source,
        "e15_bank_status": e15_res["e15_bank_status"],
        "e08_edir_test": aggregate_e08_with_labels(e08_edir_test, imported_labels, bank_scores_by_item),
        "e08_fiq_4state": aggregate_e08_with_labels(e08_fiq, imported_labels, bank_scores_by_item),
        "v04_edir": aggregate_v04_with_labels(e08_edir_dev, e08_edir_test, imported_labels, bank_scores_by_item),
        "v04_fiq": aggregate_v04_with_labels(v04_fiq_dev, v04_fiq_test, imported_labels, bank_scores_by_item),
        "f26_pinpoint": aggregate_f26_with_labels(f26_eps, imported_labels, bank_scores_by_item),
        "e15_judged_pools": e15_res,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# 5. Built-in Zero-GPU Import -> Validate -> Aggregate Self-Test
# ---------------------------------------------------------------------------


def run_import_recompute_selftest(real_slice_n: int = 5, v2_root: Path = V2_PROBE_ROOT) -> Dict[str, Any]:
    """Exercise import-labels -> validate -> aggregate on BOTH synthetic fixture and a real 5-item slice
    strictly inside a TemporaryDirectory (`production=False`), never touching production artifacts.
    """
    with tempfile.TemporaryDirectory(prefix="v3_label_selftest_") as tmp_s:
        tmp_dir = Path(tmp_s)
        # Part A: Synthetic fixture pack + 2-rater CSVs + adjudication + shuffled CSV check
        synth_items = []
        for idx, suite_t in enumerate(["E08_V04", "E08_V04", "E09_F26", "E15"]):
            cands = [f"c_{idx}_{k}" for k in range(4)]
            cid_roles = {c: f"role_{k}" for k, c in enumerate(cands)}
            synth_items.append(
                {
                    "item_id": compute_stable_item_id("edir", f"q_{idx}", f"r_{idx}", f"prompt {idx}", cands),
                    "suite_tags": [suite_t],
                    "dataset": "edir" if suite_t != "E09_F26" else "pinpoint",
                    "query_id": f"q_{idx}",
                    "ref_id": f"r_{idx}",
                    "ref_path": "/dev/null",
                    "canonical_prompt": f"prompt {idx}",
                    "clauses": [{"clause_id": "c0", "text": "clause 0"}, {"clause_id": "c1", "text": "clause 1"}],
                    "preservation_prompts": ["preserve ref style"],
                    "candidate_ids": cands,
                    "candidate_paths": ["/dev/null"] * 4,
                    "candidate_roles": cid_roles,
                    "episode_id": f"ep_{idx}",
                    "source_group_id": f"grp_{idx // 2}",
                    "combination_id": None,
                    "sampling_strata": ["e08_edir_dev"] if idx == 0 else (["e08_edir_test"] if idx == 1 else [suite_t.lower()]),
                    "inclusion_prob_or_scope": {
                        "E15": {"pool_present": cands[:2], "pool_absent": cands[2:4]} if suite_t == "E15" else {}
                    },
                    "extra_meta": {},
                }
            )
        pack_res = build_unified_blind_pack(
            out_root=tmp_dir, items_override=synth_items, write_images=False, seed=42
        )
        key_p = Path(pack_res["unblind_key_path"])
        uk = json.loads(key_p.read_text(encoding="utf-8"))["items"]

        r1_rows = list(csv.DictReader((Path(pack_res["pack_dir"]) / "rater1_template.csv").open()))
        r2_rows = list(csv.DictReader((Path(pack_res["pack_dir"]) / "rater2_template.csv").open()))
        adj_rows = list(csv.DictReader((Path(pack_res["pack_dir"]) / "adjudication_template.csv").open()))

        for r in r1_rows:
            r["rater_id"] = "R1"
            r["label_source"] = "synthetic_test_only"
            r["clause_status_json"] = '{"c0":{"status":"satisfied"},"c1":{"status":"satisfied"}}' if r["candidate_slot"] == "A" else '{"c0":{"status":"satisfied"},"c1":{"status":"violated"}}'
            r["preservation_status_json"] = "satisfied"
        for i, r in enumerate(r2_rows):
            r["rater_id"] = "R2"
            r["label_source"] = "synthetic_test_only"
            if i == 0:
                # Deliberate disagreement on slot A of item 0 -> adjudicated below
                r["clause_status_json"] = '{"c0":{"status":"violated"},"c1":{"status":"satisfied"}}'
            elif i == 1:
                # Deliberate disagreement WITHOUT adjudication -> MUST remain unresolved!
                r["clause_status_json"] = '{"c0":{"status":"violated"},"c1":{"status":"satisfied"}}'
            else:
                r["clause_status_json"] = r1_rows[i]["clause_status_json"]
            r["preservation_status_json"] = "satisfied"

        r1_p = tmp_dir / "r1_filled.csv"
        r2_p = tmp_dir / "r2_filled.csv"
        adj_p = tmp_dir / "adj_filled.csv"
        for fp, rows in [(r1_p, r1_rows), (r2_p, list(reversed(r2_rows)))]:
            with fp.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        adj_row = dict(adj_rows[0])
        adj_row["adjudicator_id"] = "ADJ1"
        adj_row["adjudication_status"] = "resolved"
        adj_row["final_clause_status_json"] = '{"c0":{"status":"satisfied"},"c1":{"status":"satisfied"}}'
        adj_row["final_preservation_status_json"] = "satisfied"
        with adj_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(adj_row.keys()))
            w.writeheader()
            w.writerow(adj_row)

        # Verify production=True REJECTS synthetic_test_only!
        prod_rejected = False
        try:
            import_and_validate_labels(key_p, rater_files=[r1_p, r2_p], production=True)
        except ValueError:
            prod_rejected = True

        imp_synth = import_and_validate_labels(
            key_p, rater_files=[r1_p, r2_p], adjudication_file=adj_p, production=False
        )
        bank_synth = {}
        for iid, uk_it in uk.items():
            cids = sorted(uk_it["slot_to_candidate_id"].values())
            bank_synth[iid] = {
                "candidate_ids": cids,
                "atomic_scores": [[0.9 - 0.15 * k, 0.8 - 0.1 * k] for k in range(len(cids))],
                "joint_scores": [0.85 - 0.1 * k for k in range(len(cids))],
            }
        agg_synth = aggregate_with_labels(key_p, imp_synth, bank_synth)

        # Part B: Real 5-item slice from real cohorts_v2 + real locked_candidate_banks if present, zero images copied
        real_items = _collect_unified_pack_items(v2_root=v2_root, seed=42)[:real_slice_n]
        real_root = tmp_dir / "real_slice"
        real_pack = build_unified_blind_pack(
            out_root=real_root, items_override=real_items, write_images=False, seed=42
        )
        real_key_p = Path(real_pack["unblind_key_path"])
        real_uk = json.loads(real_key_p.read_text(encoding="utf-8"))["items"]
        loaded_real_banks: Dict[str, Dict[str, Any]] = {}
        real_banks_dir = V3_PROBE_ROOT / "locked_candidate_banks"
        if real_banks_dir.is_dir():
            grouped_real = load_locked_candidate_banks(real_banks_dir, unblind_items=real_uk)
            if grouped_real:
                loaded_real_banks = next(iter(grouped_real.values()))

        real_recs = []
        real_bank = {}
        used_real_locked_scores = 0
        for iid, uk_it in sorted(real_uk.items()):
            cids = []
            for slot, cid in sorted(uk_it["slot_to_candidate_id"].items()):
                cids.append(cid)
                cl_ids = [c["clause_id"] for c in uk_it["clauses"]]
                real_recs.append(
                    {
                        "item_id": iid,
                        "candidate_slot": slot,
                        "rater_id": "R1_SELFTEST",
                        "label_source": "synthetic_test_only",
                        "clause_status": {ck: {"status": "satisfied" if slot == "A" else "violated", "reason": "selftest"} for ck in cl_ids},
                        "preservation_status": [{"requirement": "preserve", "status": "satisfied", "reason": "selftest"}],
                    }
                )
            if iid in loaded_real_banks:
                real_bank[iid] = loaded_real_banks[iid]
                used_real_locked_scores += 1
            else:
                real_bank[iid] = {
                    "candidate_ids": cids,
                    "atomic_scores": [[0.8 - 0.1 * i for _ in uk_it["clauses"]] for i in range(len(cids))],
                    "joint_scores": [0.85 - 0.1 * i for i in range(len(cids))],
                }
        imp_real = import_and_validate_labels(real_key_p, label_records=real_recs, production=False)
        agg_real = aggregate_with_labels(real_key_p, imp_real, real_bank)

        return {
            "passed": (
                prod_rejected
                and imp_synth["n_unresolved_disagreements"] == 1
                and imp_synth["cohens_kappa"] is not None
                and imp_real["n_items_labeled"] == len(real_items)
                and agg_real["gpu_calls"] == 0
            ),
            "prod_rejected_synthetic": prod_rejected,
            "synth_summary": {
                "n_items": imp_synth["n_items_labeled"],
                "cohens_kappa": imp_synth["cohens_kappa"],
                "n_disagreements_pre": imp_synth["n_disagreements_pre_adjudication"],
                "n_unresolved": imp_synth["n_unresolved_disagreements"],
                "agg_gpu_calls": agg_synth["gpu_calls"],
            },
            "real_slice_summary": {
                "n_items": imp_real["n_items_labeled"],
                "n_slots_resolved": imp_real["n_slots_resolved"],
                "used_real_locked_bank_items": used_real_locked_scores,
                "agg_gpu_calls": agg_real["gpu_calls"],
            },
        }


def aggregate_all_models_from_banks(
    unblind_key_path: Path,
    imported_labels: Dict[str, Any],
    banks_dir: Path,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run zero-GPU aggregation across ALL `(model, arm)` files in `locked_candidate_banks/`."""
    uk_raw = json.loads(unblind_key_path.read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)
    grouped = load_locked_candidate_banks(banks_dir, unblind_items=unblind_items)
    by_model_arm = {
        mkey: aggregate_with_labels(unblind_key_path, imported_labels, bank_map)
        for mkey, bank_map in sorted(grouped.items())
    }
    payload = {
        "protocol_version": V3_PROTOCOL_VERSION,
        "label_status": imported_labels.get("label_status"),
        "n_raters": imported_labels.get("n_raters"),
        "gpu_calls": 0,
        "n_model_arms": len(by_model_arm),
        "by_model_arm": by_model_arm,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Blind Labeling & Zero-GPU Aggregation CLI (v3)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--out-dir", type=Path, default=V3_PROBE_ROOT)
    p_b.add_argument("--v2-dir", type=Path, default=V2_PROBE_ROOT)
    p_b.add_argument("--seed", type=int, default=20261201)
    p_b.add_argument("--all-e08-edir-test", action="store_true")

    p_a = sub.add_parser("audit")
    p_a.add_argument("--pack-dir", type=Path, default=V3_PROBE_ROOT / "blind_labeling_pack_v3")
    p_a.add_argument("--key-path", type=Path, default=V3_PROBE_ROOT / "private_unblind_keys_v3/unblind_key_v3.json")

    p_i = sub.add_parser("import-labels")
    p_i.add_argument("--key-path", type=Path, default=V3_PROBE_ROOT / "private_unblind_keys_v3/unblind_key_v3.json")
    p_i.add_argument("--rater-files", type=Path, nargs="+", required=True)
    p_i.add_argument("--adjudication-file", type=Path, default=None)
    p_i.add_argument("--out", type=Path, default=V3_PROBE_ROOT / "labels/validated_labels_v3.json")
    p_i.add_argument("--allow-fixture", action="store_true")

    p_s = sub.add_parser("selftest")
    p_s.add_argument("--real-slice-n", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "build":
        res = build_unified_blind_pack(
            out_root=args.out_dir,
            v2_root=args.v2_dir,
            seed=args.seed,
            include_all_e08_edir_test=args.all_e08_edir_test,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "audit":
        res = audit_blind_pack_zero_leak(args.pack_dir, args.key_path)
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            sys.exit(1)
    elif args.cmd == "import-labels":
        res = import_and_validate_labels(
            args.key_path,
            rater_files=args.rater_files,
            adjudication_file=args.adjudication_file,
            production=not args.allow_fixture,
            out_path=args.out,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=2))
    elif args.cmd == "selftest":
        res = run_import_recompute_selftest(real_slice_n=args.real_slice_n)
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
