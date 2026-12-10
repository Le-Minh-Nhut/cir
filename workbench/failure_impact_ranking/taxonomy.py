"""Canonical F01-F29 definition cards separating observable phenomena from mechanism hypotheses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    V4_DOCS_ROOT,
)

# Structured per-failure metadata strictly preserving canonical F01-F29 IDs & meanings from v4.
_CARD_SPECS: Dict[str, Dict[str, Any]] = {
    "F01": {
        "observable_description": "When an edit instruction contains explicit negation, removal, or exclusion ('not', 'without', 'remove', 'no X'), the model retrieves candidates containing the forbidden/excluded object or attribute.",
        "mechanism_hypothesis_unverified": "Positive-polarity attraction in joint text-image embedding space ('Pink Elephant Inversion').",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries containing explicit negation/exclusion/removal constraints (PinPoint Negation category, EDIR/FIQ E07 negation subsets, or AI-flagged negation instructions).",
        "detection_sources": ["official_qrels_pinpoint_negation", "v2_e07_v01", "v4_j07_j14", "ai_codex_6_1_sol_high"],
    },
    "F02": {
        "observable_description": "Model ranks the unmodified reference image I_ref itself (or a near-duplicate copy) at rank 1 or above edited target images instead of the modified target.",
        "mechanism_hypothesis_unverified": "Over-weighting of visual identity features / shortcut copying of I_ref.",
        "issue_type": "retrieval_ranking",
        "measurement_unit": "query_model",
        "applicability_rule": "All retrieval queries evaluated under raw gallery protocol where I_ref (or near-duplicate) is present in the gallery.",
        "detection_sources": ["deterministic_ref_copy_at_1", "v4_j05_j12_j13", "ai_codex_6_1_sol_high"],
    },
    "F03": {
        "observable_description": "Retrieval behavior collapses toward single-modality matching (matching I_ref visually while ignoring edit text T, or matching text keywords T while ignoring visual identity of I_ref).",
        "mechanism_hypothesis_unverified": "Imbalance in modal energy/norm or fusion gating between I_ref and T.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "All composed retrieval queries requiring both visual preservation from I_ref and textual modification T.",
        "detection_sources": ["deterministic_single_modality_dominance", "v4_j05_j06_j07", "ai_codex_6_1_sol_high"],
    },
    "F04": {
        "observable_description": "When an instruction specifies >=2 independent edit constraints, retrieved top candidates satisfy a subset of constraints while dropping or violating at least one constraint.",
        "mechanism_hypothesis_unverified": "Mean/additive aggregation washing out weaker component constraints in joint space.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Multi-constraint queries (>=2 distinct edit clauses/attributes) such as EDIR E08, FIQ E08 4-state, or AI-identified multi-constraint queries.",
        "detection_sources": ["v2_e08_v04", "v4_j03_j09_banks", "ai_codex_6_1_sol_high"],
    },
    "F05": {
        "observable_description": "Requested attributes are bound to the wrong object/region in the image, or swapped attribute pairs under the same reference image cannot be separated.",
        "mechanism_hypothesis_unverified": "Bag-of-attributes pooling lacking compositional object-attribute binding.",
        "issue_type": "paired_contrast",
        "measurement_unit": "paired_contrast_episode",
        "applicability_rule": "Multi-object or dual-attribute queries where role/entity-attribute binding distinguishes valid targets (FIQ E09 n=32 same-neutral-ref pairs; AI visual check).",
        "detection_sources": ["v4_j08_dual_swap", "v2_e09_binding", "ai_codex_6_1_sol_high"],
    },
    "F06": {
        "observable_description": "In multi-clause asymmetric descriptions (clause C1 then clause C2), model prioritizes satisfying the first clause C1 over the later clause C2.",
        "mechanism_hypothesis_unverified": "Positional/primacy decay in text or multimodal encoders.",
        "issue_type": "paired_contrast",
        "measurement_unit": "paired_contrast_episode",
        "applicability_rule": "Order-swapped multi-clause pairs (AB vs BA on FIQ E08 balanced families n=44x2) or multi-clause queries in AI inspection.",
        "detection_sources": ["v4_j08_ab_vs_ba", "ai_codex_6_1_sol_high"],
    },
    "F07": {
        "observable_description": "For relative edit requests ('darker', 'shorter', 'more X'), model matches absolute attribute keywords rather than relative change direction from I_ref's current state.",
        "mechanism_hypothesis_unverified": "Shortcut lexical-visual correlation bypassing comparative state delta.",
        "issue_type": "paired_contrast",
        "measurement_unit": "paired_contrast_episode",
        "applicability_rule": "Relative comparative edit queries (FIQ E06 step ladder / natural darker, J08 relative_more_B, EDIR E06, or AI visual check).",
        "detection_sources": ["v2_e06", "v4_j03_j08", "ai_codex_6_1_sol_high"],
    },
    "F08": {
        "observable_description": "Model misses requested 3D geometric transformations, object shape, viewpoint, perspective, or spatial orientation edits.",
        "mechanism_hypothesis_unverified": "Geometric invariance induced by pre-trained ViT augmentations/objectives.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries tagged for geometry/shape/viewpoint/orientation edits (EDIR E11 geom subset, or AI-observed geometric constraint).",
        "detection_sources": ["v2_e11", "v4_j03_j04_j07", "ai_codex_6_1_sol_high"],
    },
    "F09": {
        "observable_description": "Model fails to retrieve candidates matching requested object counts or quantity changes (e.g., adding/removing instances to reach N objects).",
        "mechanism_hypothesis_unverified": "Information loss during Q-Former token compression or global pooling.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries requesting explicit count/cardinality changes (EDIR E11 count n=35, or AI-observed cardinality constraint).",
        "detection_sources": ["v4_j03_j04_e11_count", "ai_codex_6_1_sol_high"],
    },
    "F10": {
        "observable_description": "Model fails edits targeting small/fine visual details, scene text (OCR), logos, watermarks, or subtle texture/font changes.",
        "mechanism_hypothesis_unverified": "Loss of high-frequency visual detail under 224x224 or low-token visual compression.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries involving OCR/scene-text/logos/fine-grained details (EDIR E11 OCR/fine-detail, J04 2x2 resolution, or AI-observed fine-detail constraint).",
        "detection_sources": ["v2_e11", "v4_j03_j04", "ai_codex_6_1_sol_high"],
    },
    "F11": {
        "observable_description": "Top-k retrieval rankings and AP@10 fluctuate sharply across semantically equivalent paraphrases of the same edit intent.",
        "mechanism_hypothesis_unverified": "Surface-form lexical overfitting in text/fusion projections.",
        "issue_type": "paraphrase_instability",
        "measurement_unit": "paraphrase_group",
        "applicability_rule": "Controller-only (multi-query): paraphrase groups sharing the same reference & target intent (EDIR/PinPoint E12 266 official paraphrase groups).",
        "detection_sources": ["v2_e12", "v4_j03_paraphrase_266"],
    },
    "F12": {
        "observable_description": "When an instruction requires shifting to a different product/scene category (e.g., Complement/Explore), retrieved results remain trapped in the reference image's category.",
        "mechanism_hypothesis_unverified": "Category-level visual similarity bias from I_ref dominating cross-category text intent.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Cross-category / Complement / Explore queries where target category differs from I_ref category.",
        "detection_sources": ["v2_e13_category_lock", "v4_j14_j15", "ai_codex_6_1_sol_high"],
    },
    "F13": {
        "observable_description": "Model misses non-isomorphic pragmatic intent ('Complement', 'Explore', 'Context Fit') requiring contextual/functional compatibility rather than pixel modification.",
        "mechanism_hypothesis_unverified": "Lack of pragmatic/world-knowledge reasoning in pixel-edit-trained CIR models.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Pragmatic-intent queries (PinPoint Complement/Explore/Context Fit, or AI-flagged pragmatic intent).",
        "detection_sources": ["v4_j14_descriptive", "ai_codex_6_1_sol_high"],
    },
    "F14": {
        "observable_description": "Models achieve very high Scene@1 (identifying the source scene) yet low Forced-Within-Scene R@1 (ranking the right target vs same-scene siblings).",
        "mechanism_hypothesis_unverified": "Random in-batch negatives letting models shortcut scene identity at Epoch 1 instead of fine edit discrimination.",
        "issue_type": "training_contrast",
        "measurement_unit": "query_model_and_training_arm",
        "applicability_rule": "Controller-only: EDIR queries with same-scene sibling negatives (N=1,003 test / V06 support n=741).",
        "detection_sources": ["deterministic_scene_vs_fws", "v4_j02_j12_v06"],
    },
    "F15": {
        "observable_description": "Retrieval accuracy degrades substantially as gallery size scales (e.g., PinPoint 4.5k -> 109.6k corpus_full) and is lowest on rare-positive queries (1-2 official positives).",
        "mechanism_hypothesis_unverified": "Embedding crowding and distractor collision at scale.",
        "issue_type": "corpus_scale_geometry",
        "measurement_unit": "model_corpus_ranking",
        "applicability_rule": "Controller-only: multi-scale gallery evaluation (E03 rarity nesting & E13/full-corpus PinPoint 109,598 vs sub-galleries).",
        "detection_sources": ["v2_e03", "v4_j01_j02_j15_e03_e13"],
    },
    "F16": {
        "observable_description": "A small subset of gallery images repeatedly appear as false-positive nearest neighbors across many unrelated queries in dense embedding spaces.",
        "mechanism_hypothesis_unverified": "High-dimensional norm/concentration hubness in joint embedding space.",
        "issue_type": "corpus_scale_geometry",
        "measurement_unit": "model_corpus_ranking",
        "applicability_rule": "Controller-only: full-corpus nearest-neighbor hubness distributions & non-transductive CSLS evaluation (E14 / F16).",
        "detection_sources": ["v2_e14", "v4_j02_j15_f16_csls"],
    },
    "F17": {
        "observable_description": "Raw similarity scores or top-1/top-2 score margins poorly separate correct retrievals from wrong guesses or absent-target queries.",
        "mechanism_hypothesis_unverified": "Uncalibrated cosine/MaxSim scoring across queries.",
        "issue_type": "calibration_uncertainty",
        "measurement_unit": "model_corpus_ranking",
        "applicability_rule": "Controller-only: full-gallery score/margin calibration (Part A hit/miss AUROC & FAR@TPR80 across EDIR/PP/FIQ; Part B absent-target pool).",
        "detection_sources": ["v2_e15", "v4_j15_f17_detector"],
    },
    "F18": {
        "observable_description": "Multi-domain training trade-off or performance disparity across domains/subgroups (e.g. PinPoint domains or skin-tone/category buckets).",
        "mechanism_hypothesis_unverified": "Gradient conflict across heterogeneous visual/edit domains.",
        "issue_type": "domain_transfer",
        "measurement_unit": "training_contrast",
        "applicability_rule": "Controller-only: multi-domain paired contrast (PinPoint E16 Women's Fashion vs Men's Fashion) & domain/demographic subgroup metrics.",
        "detection_sources": ["v4_j13_e16_aggregate"],
    },
    "F19": {
        "observable_description": "Benchmark ground-truth targets appear invalid/ambiguous OR non-target gallery candidates clearly satisfy the instruction (false negatives in qrels).",
        "mechanism_hypothesis_unverified": "Automated or noisy benchmark annotation protocols.",
        "issue_type": "dataset_annotation",
        "measurement_unit": "query",
        "applicability_rule": "All evaluated queries with visual pool inspection (official target + top retrieved candidates) to detect GT ambiguity or unjudged valid hits.",
        "detection_sources": ["v4_j09_banks_audit", "ai_codex_6_1_sol_high"],
    },
    "F20": {
        "observable_description": "When an edit asks for an open-ended difference ('another color', 'different X') without naming a specific target value, candidates keep the reference state.",
        "mechanism_hypothesis_unverified": "Failure to model one-to-many repulsive semantic shifts.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Open-ended difference queries (EDIR E06 another-color n=105, J08 open_different_B, or AI-flagged open-ended instructions).",
        "detection_sources": ["v4_j03_j08", "ai_codex_6_1_sol_high"],
    },
    "F21": {
        "observable_description": "Candidates match the photo presentation format of I_ref (e.g., folded, mannequin, flat-lay) instead of valid targets in a different format (e.g., worn on model).",
        "mechanism_hypothesis_unverified": "Over-reliance on global studio/background layout cues.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Fashion/product queries where reference and candidates differ in presentation format (e.g. mannequin vs worn on model).",
        "detection_sources": ["v2_e10_f21_proxy_only", "ai_codex_6_1_sol_high"],
    },
    "F22": {
        "observable_description": "Secondary or co-occurring objects/garments present in I_ref (e.g., paired skirt/background prop) hijack retrieval instead of the target subject.",
        "mechanism_hypothesis_unverified": "Global visual feature entanglement of primary and secondary objects.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries whose reference image contains prominent co-occurring non-target objects/garments.",
        "detection_sources": ["v4_j02_f22_reused", "ai_codex_6_1_sol_high"],
    },
    "F23": {
        "observable_description": "Candidates fail requested changes to eye-gaze direction or head orientation ('look left', 'look toward camera').",
        "mechanism_hypothesis_unverified": "Insensitivity of global image encoders to subtle facial/eye orientation.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries explicitly requesting eye-gaze or head-facing direction changes (EDIR E11 gaze n=5, or AI-observed gaze constraint).",
        "detection_sources": ["v4_j14_weak_data", "ai_codex_6_1_sol_high"],
    },
    "F24": {
        "observable_description": "Candidates fail requested limb pose, hand gesture, or body posture changes of humans/animals.",
        "mechanism_hypothesis_unverified": "Weak fine-grained spatial/pose representation in pretrained vision backbones.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Queries explicitly requesting limb/hand/body pose edits (validated against AI inspection because v2 regex had ~11/45 false positives).",
        "detection_sources": ["v4_j14_regex_rejected", "ai_codex_6_1_sol_high"],
    },
    "F25": {
        "observable_description": "Homophone or spelling errors ('sea through' vs 'see-through') pull candidates toward the literal homophone meaning, causing larger drops than length-matched typos.",
        "mechanism_hypothesis_unverified": "Tokenizer/text-encoder literal semantic attraction to homophone tokens.",
        "issue_type": "paired_contrast",
        "measurement_unit": "paired_contrast_episode",
        "applicability_rule": "Controlled token-matched homophone vs typo perturbation pairs (EDIR E12 F25 n=165: 118 true + 47 near homophones) or noisy real instructions.",
        "detection_sources": ["v4_j02_f25_reused", "v4_j03_f25_homophone", "ai_codex_6_1_sol_high"],
    },
    "F26": {
        "observable_description": "Candidates drop or flip apparent gender/demographic category under style/attribute edits inconsistently with the instruction or reference.",
        "mechanism_hypothesis_unverified": "Spurious style-gender correlation in fashion/retrieval training data.",
        "issue_type": "query_visual_semantic",
        "measurement_unit": "query_model",
        "applicability_rule": "Human/fashion queries where gender/category preservation is relevant (PinPoint E09 F26 l1_interest proxy n=88, or AI visual inspection).",
        "detection_sources": ["v4_j09_f26_bank", "ai_codex_6_1_sol_high"],
    },
    "F27": {
        "observable_description": "Retrieval accuracy drops monotonically as visual distance between I_ref and target increases (controlled for scene density and category; correlational observation).",
        "mechanism_hypothesis_unverified": "Limited interpolation range / norm alignment in multimodal fusion.",
        "issue_type": "corpus_scale_geometry",
        "measurement_unit": "model_corpus_ranking",
        "applicability_rule": "Controller-only: full-test queries stratified by visual distance between I_ref and positive target (E01 density-controlled partial Spearman).",
        "detection_sources": ["v2_e01", "v4_j02_e01_density_controlled"],
    },
    "F28": {
        "observable_description": "BLIP-2-based CIR models systematically miss queries (e.g., fine detail or reversed direction) that simpler CLIP-based models solve correctly, alongside late-layer Q-Former edit-tag separability decline (observational).",
        "mechanism_hypothesis_unverified": "32-token Q-Former bottleneck or LayerNorm/pooling compression in late Q-Former layers.",
        "issue_type": "architecture_comparative",
        "measurement_unit": "query_model_cross_family",
        "applicability_rule": "Controller-only: cross-family query comparison (CLIP family correct AND BLIP-2 family wrong) + J06/J07 Q-Former layer diagnostics.",
        "detection_sources": ["deterministic_clip_correct_blip2_wrong", "v4_j01_j06_j07"],
    },
    "F29": {
        "observable_description": "Native multimodal fusion ranks lower than simple late score addition (score_add_dev) overall, or fails (F-) even when both single-modality image (I+) and single-modality text (T+) succeed (F- | I+&T+).",
        "mechanism_hypothesis_unverified": "Destructive interference inside learned multimodal combiners/fusion layers.",
        "issue_type": "fusion_comparison",
        "measurement_unit": "query_model",
        "applicability_rule": "Controller-only: all queries with decomposed I_only, T_only, score_add_dev, and multimodal fusion scores/ranks (E05 / J02 / J05).",
        "detection_sources": ["deterministic_e05_fusion_vs_adddev", "v4_j02_j05_j06"],
    },
}


def build_definition_cards() -> List[Dict[str, Any]]:
    """Load canonical F01-F29 metadata from v4 and return standardized definition cards."""
    v4_path = V4_DOCS_ROOT / "failure_status_F01_F29_v4.json"
    v4_data = json.loads(v4_path.read_text(encoding="utf-8"))
    v4_by_id = {row["F_id"]: row for row in v4_data["failures"]}

    cards: List[Dict[str, Any]] = []
    obs_set = set(JUDGE_OBSERVABLE_FIDS)
    for fid in ALL_29_FIDS:
        v4_row = v4_by_id[fid]
        spec = _CARD_SPECS[fid]
        cards.append(
            {
                "F_id": fid,
                "title": v4_row["title"],
                "v4_statement_vi": v4_row["statement"],
                "v4_evidence_status": v4_row["evidence_status"],
                "v4_execution_status": v4_row["execution_status"],
                "v4_label_status": v4_row["label_status"],
                "v4_denominator": v4_row["denominator"],
                "observable_description": spec["observable_description"],
                "mechanism_hypothesis_unverified": spec["mechanism_hypothesis_unverified"],
                "issue_type": spec["issue_type"],
                "measurement_unit": spec["measurement_unit"],
                "applicability_rule": spec["applicability_rule"],
                "detection_sources": spec["detection_sources"],
                "judge_observable_from_single_query": fid in obs_set,
            }
        )
    return cards


def save_definition_cards() -> Path:
    cards = build_definition_cards()
    payload = {
        "schema_version": "1.0.0",
        "n_failures": len(cards),
        "judge_observable_count": sum(1 for c in cards if c["judge_observable_from_single_query"]),
        "controller_only_count": sum(1 for c in cards if not c["judge_observable_from_single_query"]),
        "cards": cards,
    }
    for out_dir in (ARTIFACT_ROOT, DOCS_ROOT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "definition_cards_F01_F29.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return DOCS_ROOT / "definition_cards_F01_F29.json"


if __name__ == "__main__":
    p = save_definition_cards()
    print("Saved:", p)
