"""Related work & ai-home feasibility matrix for ALL 29 CIR failures (verified primary sources only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from workbench.failure_impact_ranking import ALL_29_FIDS, ARTIFACT_ROOT, DOCS_ROOT

ACCESS_DATE = "2026-12-09"

# Verified primary paper registry (URLs & titles directly checked in papers.yaml, local PDFs, third_party provenance, or arXiv API cache).
VERIFIED_PAPERS: Dict[str, Dict[str, str]] = {
    "EDIR": {
        "title": "Rethinking Composed Image Retrieval Evaluation: A Fine-Grained Benchmark from Image Editing",
        "year": "2025",
        "venue": "Local PDF (edir.pdf)",
        "url": "file:///home/heheboiz/data/cir/edir.pdf",
        "scope_read": "Title, authors, abstract, benchmark schema & local splits (28,645 gallery, 1,003 test).",
    },
    "PinPoint": {
        "title": "PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing",
        "year": "2026",
        "venue": "CVPR 2026 / arXiv:2603.04598v1",
        "url": "https://arxiv.org/abs/2603.04598",
        "scope_read": "arXiv abstract + local pinpoint.pdf pp.1-2 + local dataset splits (109,598 corpus_full, 1,337 test).",
    },
    "CLIP4Cir": {
        "title": "Composed Image Retrieval using Contrastive Learning and Task-oriented CLIP-based Features",
        "year": "2023",
        "venue": "ACM TOMM / arXiv:2308.11485v1",
        "url": "https://arxiv.org/abs/2308.11485",
        "scope_read": "arXiv abstract + papers.yaml extraction + local third_party/CLIP4Cir code.",
    },
    "SPRC": {
        "title": "Sentence-level Prompts Benefit Composed Image Retrieval",
        "year": "2024",
        "venue": "ICLR 2024 Spotlight / arXiv:2310.05473v1",
        "url": "https://arxiv.org/abs/2310.05473",
        "scope_read": "arXiv abstract + papers.yaml extraction + local third_party/SPRC code.",
    },
    "BLIP2": {
        "title": "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models",
        "year": "2023",
        "venue": "ICML 2023 / arXiv:2301.12597v3",
        "url": "https://arxiv.org/abs/2301.12597",
        "scope_read": "arXiv abstract (Q-Former bottleneck architecture).",
    },
    "GME": {
        "title": "GME: Improving Universal Multimodal Retrieval by Multimodal LLMs",
        "year": "2024",
        "venue": "arXiv:2412.16855v2",
        "url": "https://arxiv.org/abs/2412.16855",
        "scope_read": "arXiv abstract + local HF snapshot config & gme_inference.py.",
    },
    "SEARLE_CIRCO": {
        "title": "Zero-Shot Composed Image Retrieval with Textual Inversion (SEARLE / CIRCO)",
        "year": "2023",
        "venue": "ICCV 2023 / arXiv:2303.15247v2",
        "url": "https://arxiv.org/abs/2303.15247",
        "scope_read": "arXiv abstract (multi-positive CIRCO benchmark & textual inversion).",
    },
    "CSLS": {
        "title": "Word Translation Without Parallel Data (CSLS hubness scaling)",
        "year": "2018",
        "venue": "ICLR 2018 / arXiv:1710.04087v3",
        "url": "https://arxiv.org/abs/1710.04087",
        "scope_read": "arXiv abstract (Cross-domain Similarity Local Scaling).",
    },
    "ENCODER": {
        "title": "ENCODER: Entity Mining and Modification Relation Binding for Composed Image Retrieval",
        "year": "2025",
        "venue": "AAAI 2025",
        "url": "https://github.com/iLearn-Lab/AAAI25-ENCODER",
        "scope_read": "papers.yaml extraction + third_party/ENCODER provenance & README.",
    },
    "PAIR": {
        "title": "PAIR: Complementarity-guided Disentanglement for Composed Image Retrieval",
        "year": "2025",
        "venue": "IEEE ICASSP 2025",
        "url": "https://ieeexplore.ieee.org/document/10888153",
        "scope_read": "papers.yaml extraction + third_party/PAIR provenance.",
    },
    "MTST": {
        "title": "Scale Up Composed Image Retrieval Learning via Modification Text Generation",
        "year": "2025",
        "venue": "arXiv:2504.05316v1",
        "url": "https://arxiv.org/abs/2504.05316",
        "scope_read": "arXiv abstract + papers.yaml extraction.",
    },
    "TME": {
        "title": "Learning with Noisy Triplet Correspondence for Composed Image Retrieval",
        "year": "2025",
        "venue": "CVPR 2025",
        "url": "https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Learning_with_Noisy_Triplet_Correspondence_for_Composed_Image_Retrieval_CVPR_2025_paper.pdf",
        "scope_read": "third_party/TME README + papers.yaml extraction.",
    },
    "QuRe": {
        "title": "QuRe: Query-Relevant Retrieval through Hard Negative Sampling in Composed Image Retrieval",
        "year": "2025",
        "venue": "arXiv:2507.12416v1",
        "url": "https://arxiv.org/abs/2507.12416",
        "scope_read": "arXiv abstract + third_party/QuRe code.",
    },
    "HINT": {
        "title": "HINT: Composed Image Retrieval with Dual-path Compositional Contextualized Network",
        "year": "2026",
        "venue": "ICASSP 2026 / arXiv:2603.26341v1",
        "url": "https://arxiv.org/abs/2603.26341",
        "scope_read": "arXiv abstract + papers.yaml extraction.",
    },
    "ConeSep": {
        "title": "ConeSep: Cone-based Robust Noise-Unlearning Compositional Network for Composed Image Retrieval",
        "year": "2026",
        "venue": "CVPR 2026 / arXiv:2604.20358v1",
        "url": "https://arxiv.org/abs/2604.20358",
        "scope_read": "arXiv abstract + papers.yaml extraction.",
    },
    "AirKnow": {
        "title": "Air-Know: Arbiter-Calibrated Knowledge-Internalizing Robust Network for Composed Image Retrieval",
        "year": "2026",
        "venue": "CVPR 2026 / arXiv:2604.19386v2",
        "url": "https://arxiv.org/abs/2604.19386",
        "scope_read": "arXiv abstract + papers.yaml extraction.",
    },
    "INTENT": {
        "title": "INTENT: Invariance and Discrimination-aware Noise Mitigation for Robust Composed Image Retrieval",
        "year": "2026",
        "venue": "AAAI 2026",
        "url": "https://github.com/iLearn-Lab/AAAI26-INTENT",
        "scope_read": "papers.yaml extraction + third_party/INTENT provenance.",
    },
    "HABIT": {
        "title": "HABIT: Chrono-Synergia Robust Progressive Learning Framework for Composed Image Retrieval",
        "year": "2026",
        "venue": "AAAI 2026",
        "url": "https://github.com/iLearn-Lab/AAAI26-HABIT",
        "scope_read": "papers.yaml extraction + third_party/HABIT provenance.",
    },
    "CSMCIR": {
        "title": "CSMCIR: CoT-Enhanced Symmetric Alignment with Memory Bank for Composed Image Retrieval",
        "year": "2026",
        "venue": "ACL 2026",
        "url": "https://github.com/qzp2018/CSMCIR",
        "scope_read": "papers.yaml extraction + third_party/CSMCIR provenance.",
    },
    "CLVCNet": {
        "title": "Comprehensive Linguistic-Visual Composition Network for Image Retrieval",
        "year": "2021",
        "venue": "SIGIR 2021",
        "url": "https://dl.acm.org/doi/10.1145/3404835.3462967",
        "scope_read": "papers.yaml extraction + third_party/CLVCNet provenance.",
    },
    "TGCIR": {
        "title": "TG-CIR: Target-Guided Composed Image Retrieval",
        "year": "2023",
        "venue": "ACM MM 2023",
        "url": "https://dl.acm.org/doi/10.1145/3581783.3611817",
        "scope_read": "papers.yaml extraction + third_party/TGCIR provenance.",
    },
    "LIMN": {
        "title": "LIMN: Multi-Modal Composed Image Retrieval (TPAMI 2024)",
        "year": "2024",
        "venue": "IEEE TPAMI 2024",
        "url": "https://doi.org/10.1109/TPAMI.2023.3346434",
        "scope_read": "papers.yaml extraction + third_party/LIMN provenance.",
    },
    "FBCIR": {
        "title": "FBCIR: Balancing Cross-Modal Focuses in Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2603.11520v1",
        "url": "https://arxiv.org/abs/2603.11520",
        "scope_read": "arXiv abstract (cross-modal focus balance between reference visual and text).",
    },
    "DQE_CIR": {
        "title": "DQE-CIR: Distinctive Query Embeddings through Learnable Attribute Weights and Target Relative Negative Sampling in Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2603.04037v1",
        "url": "https://arxiv.org/abs/2603.04037",
        "scope_read": "arXiv abstract (attribute weights & target-relative hard negatives).",
    },
    "WRF4CIR": {
        "title": "WRF4CIR: Weight-Regularized Fine-Tuning Network for Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2604.05583v1",
        "url": "https://arxiv.org/abs/2604.05583",
        "scope_read": "arXiv abstract (weight-regularized fine-tuning retention).",
    },
    "TEMA": {
        "title": "TEMA: Anchor the Image, Follow the Text for Multi-Modification Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2604.21806v2",
        "url": "https://arxiv.org/abs/2604.21806",
        "scope_read": "arXiv abstract (multi-modification anchor-image follow-text).",
    },
    "COMBINER_Attr": {
        "title": "COMBINER: Composed Image Retrieval Guided by Attribute-based Neighbor Relations",
        "year": "2026",
        "venue": "arXiv:2606.04604v1",
        "url": "https://arxiv.org/abs/2606.04604",
        "scope_read": "arXiv abstract (attribute-based neighbor relations & disentanglement).",
    },
    "ShowDontAsk": {
        "title": "Show, Don't Ask: Generative Visual Disambiguation for Composed Image Retrieval with Turn-Valid Coverage",
        "year": "2026",
        "venue": "arXiv:2606.18992v1",
        "url": "https://arxiv.org/abs/2606.18992",
        "scope_read": "arXiv abstract (query ambiguity & multi-valid candidate disambiguation).",
    },
    "ThinkingBeforeRetrieving": {
        "title": "Thinking Before Retrieving: Robust Zero-Shot Composed Image Retrieval via Strategic Planning and Self-Criticism",
        "year": "2026",
        "venue": "arXiv:2606.31222v2",
        "url": "https://arxiv.org/abs/2606.31222",
        "scope_read": "arXiv abstract (zero-shot planning & self-criticism for complex instructions).",
    },
    "AutoConcept": {
        "title": "AutoConcept: Training-Free Concept-Guided Reranking for Metadata-Available Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2609.01456v1",
        "url": "https://arxiv.org/abs/2609.01456",
        "scope_read": "arXiv abstract (training-free concept-guided reranking).",
    },
    "DecouplingEndpoint": {
        "title": "Decoupling Endpoint and Semantic Transition Learning for Zero-Shot Composed Image Retrieval",
        "year": "2026",
        "venue": "arXiv:2605.08389v2",
        "url": "https://arxiv.org/abs/2605.08389",
        "scope_read": "arXiv abstract (endpoint vs semantic transition decoupling).",
    },
}

_RW_SPECS: Dict[str, Dict[str, Any]] = {
    "F01": {
        "paper_keys": ["PinPoint", "EDIR", "QuRe", "ConeSep"],
        "coverage_type": "direct_benchmark_limited_fix",
        "coverage_note": "PinPoint (CVPR 2026) directly benchmarks explicit negation/exclusions (n=53 test); ConeSep/QuRe improve aggregate retrieval and hard negatives, but do not isolate or resolve bidirectional negation inversion.",
        "supported_gaps": "Specialists score 0–11.3% R@1 on PinPoint Negation and near-floor on EDIR V01; MLLM GME-2B reaches only 13.21% R@1 on PinPoint Negation. Standardized negation-specific evaluation & suppression verification remain open.",
        "unverified_hypotheses": "Whether contrastive InfoNCE without explicit negative-polarity terms causes bag-of-concepts attraction vs backbone tokenization blindness.",
        "overlap_note": "High overlap with existing PinPoint/EDIR benchmarks for measurement; low overlap for dedicated verified CIR negation solutions.",
        "feasibility_tier": "high",
        "feasibility_measured": "Existing PinPoint Negation (53 test), EDIR V01 (97 pairs), FIQ V01 (272 pairs), plus Codex visual checks on sampled negation queries. RTX 5070 Ti 16 GiB & 17 models ready.",
        "feasibility_estimates": "Low cost to expand negation diagnostic audit (0 GPU on existing banks; <1h GPU if evaluating additional slices).",
    },
    "F02": {
        "paper_keys": ["PinPoint", "CLIP4Cir", "FBCIR", "TEMA"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint documents ref_is_positive vs raw evaluation; FBCIR and TEMA address balancing visual anchoring vs following text edits, mostly reporting aggregate R@K.",
        "supported_gaps": "Raw PinPoint RefCopy@1 remains 49.2% on GME-2B and up to 89-98% on fine-tuned CLIP4Cir in V06; standard NoRef protocols mask reference-copy dominance.",
        "unverified_hypotheses": "How much of RefCopy@1 reflects training-objective shortcutting vs insufficient edit-magnitude conditioning.",
        "overlap_note": "Substantial overlap with modality-balance literature (F03/F29) at the symptom level.",
        "feasibility_tier": "high",
        "feasibility_measured": "100% deterministic measurement on full EDIR (1,003), PinPoint (1,337), and FIQ raw-split models (6,016) already computed.",
        "feasibility_estimates": "Zero additional GPU or human labeling required for raw vs noref monitoring.",
    },
    "F03": {
        "paper_keys": ["FBCIR", "SPRC", "CLIP4Cir", "GME"],
        "coverage_type": "direct",
        "coverage_note": "FBCIR (2026) directly targets cross-modal focus balancing; SPRC and GME target stronger vision-language alignment, though mostly reporting aggregate R@K.",
        "supported_gaps": "Even strong BLIP-2 and CLIP models frequently fail pairwise when one single-modality tower succeeds (I+T- or I-T+ -> F-), and vis_zero collapses Scene@1 while raising FWS_R@1.",
        "unverified_hypotheses": "Exact contribution of late-layer cross-attention weighting vs contrastive energy imbalance.",
        "overlap_note": "High conceptual overlap with F02 (Reference-Copy) and F29 (Pure Fusion Failure) in multimodal CIR.",
        "feasibility_tier": "high",
        "feasibility_measured": "Full per-query unimodal decomposition (m_img, m_txt, m_fus, m_adddev) exists for 16 specialists + GME on EDIR/PP/FIQ-450.",
        "feasibility_estimates": "Zero GPU needed to slice existing banks; moderate cost if testing dynamic gating across 16 backbones.",
    },
    "F04": {
        "paper_keys": ["TEMA", "HINT", "ThinkingBeforeRetrieving", "ENCODER"],
        "coverage_type": "direct_aggregate_eval",
        "coverage_note": "TEMA (multi-modification) and HINT (dual-path) target multi-clause instructions, but published metrics are mostly aggregate R@K rather than per-clause satisfaction rates.",
        "supported_gaps": "Missing human-verified per-clause ground truth (822 blind items / 4,688 slots unrated by humans); V04 proxy min>mean is scale-sensitive (11/16 raw vs 9/16 z-cal).",
        "unverified_hypotheses": "Whether mean-pooling in Q-Former/CLIP dilutes weaker constraint signals vs text encoder truncation.",
        "overlap_note": "Moderate-to-high overlap with TEMA, HINT, and multi-condition retrieval; clause-level verification remains under-evaluated.",
        "feasibility_tier": "medium",
        "feasibility_measured": "51 locked candidate banks + V05 frozen features (3,685 images, 4,656 pairs) on disk; Codex 6.1-sol-high provides AI-diagnostic coverage on sampled queries.",
        "feasibility_estimates": "Formal V05 unseen training remains gated on human labels (8,415 image-axis slots), though AI diagnostic screening runs immediately.",
    },
    "F05": {
        "paper_keys": ["ENCODER", "COMBINER_Attr", "DQE_CIR", "PAIR"],
        "coverage_type": "direct",
        "coverage_note": "ENCODER (AAAI 2025) and COMBINER (2026) explicitly model entity-relation / attribute-neighbor binding, evaluated primarily on aggregate CIRR/FIQ.",
        "supported_gaps": "Controlled dual_swap pairs (n=32) show -15.6pp to -50.0pp collapse even in ENCODER and strong BLIP-2/MLLM models.",
        "unverified_hypotheses": "Whether bag-of-attributes text pooling or cross-attention entanglement causes swapped-role blindness.",
        "overlap_note": "High research overlap on attribute binding (ENCODER, PAIR, COMBINER), yet paired swap stress tests remain rare.",
        "feasibility_tier": "medium",
        "feasibility_measured": "FIQ E09 n=32 same-neutral-ref pairs & J08 outputs on disk across 16 specialists + GME-2B.",
        "feasibility_estimates": "Small sample size (n=32) limits statistical power; expanding paired swap benchmarks requires curated multi-object datasets.",
    },
    "F06": {
        "paper_keys": ["TEMA", "SPRC", "ENCODER"],
        "coverage_type": "aggregate_only",
        "coverage_note": "Existing multi-clause CIR papers do not systematically test AB vs BA clause-order symmetry on balanced attribute families.",
        "supported_gaps": "In our balanced FIQ J08 audit (n=40 per order), AB vs BA clause-order contrast showed wide confidence intervals and did not reach significance (p=0.37..1.00; inconclusive rather than proven zero effect), showing earlier uncalibrated asymmetric drops were confounded by attribute family.",
        "unverified_hypotheses": "Whether order primacy emerges only for >2 clauses or long free-form instructions.",
        "overlap_note": "Low direct prior work; closely entangled with F04 multi-constraint interference.",
        "feasibility_tier": "medium",
        "feasibility_measured": "J08 balanced AB/BA dataset (n=88) and 4-model banks already evaluated.",
        "feasibility_estimates": "Low cost to test longer 3+ clause permutations on existing banks.",
    },
    "F07": {
        "paper_keys": ["DecouplingEndpoint", "DQE_CIR", "EDIR"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "Decoupling Endpoint & Semantic Transition (2026) and DQE-CIR (target-relative negatives) target relative transitions, without dedicated scalar luminance/degree ladder tests.",
        "supported_gaps": "On FIQ E06 brightness ladders (n=120) and J08 relative_more_B, specialists and GME-2B struggle heavily (near-random 7.5%-9.2% on 1-step ladder).",
        "unverified_hypotheses": "Shortcut lexical-visual correlation overriding reference-state delta estimation.",
        "overlap_note": "Moderate overlap with F20 (Open-Ended Difference) and transition-learning literature.",
        "feasibility_tier": "high",
        "feasibility_measured": "FIQ E06 (120 episodes) and J08 relative_more_B (44 episodes) ready on disk across 17 models.",
        "feasibility_estimates": "Low compute cost; semantic verification of relative magnitude benefits from visual judge.",
    },
    "F08": {
        "paper_keys": ["EDIR", "GME", "BLIP2"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "EDIR includes shape/spatial/viewpoint categories; GME reports general MLLM retrieval without isolating 3D geometric invariance.",
        "supported_gaps": "16 specialists achieve median 22.5% on EDIR F08_geom; GME-2B low64 gets 32.5% and rises to 45.0% at high256 (J04), still missing >50% of geometric edits.",
        "unverified_hypotheses": "Role of pre-trained ViT geometric-invariance augmentations vs spatial patch pooling.",
        "overlap_note": "Low-to-moderate overlap in CIR specifically; extensively studied in broader 3D/spatial VLM literature.",
        "feasibility_tier": "high",
        "feasibility_measured": "EDIR E11 geom subset (n=40 in E11; broader shape/spatial/viewpoint categories n=182 in EDIR test) + J04 2x2 GME embeddings on disk.",
        "feasibility_estimates": "Data and predictions already exist; evaluation/probing fits easily on RTX 5070 Ti.",
    },
    "F09": {
        "paper_keys": ["EDIR", "GME", "BLIP2"],
        "coverage_type": "aggregate_only",
        "coverage_note": "EDIR tags count/addition/removal queries, but existing CIR models rarely evaluate object-counting accuracy under controlled cardinality balances.",
        "supported_gaps": "GME-2B scores only 25.7% (low64) -> 31.4% (high256) on E11 F09_count (n=35); test sample count for balanced 1..4 objects is small and lacks human count verification.",
        "unverified_hypotheses": "Information loss in 32-token Q-Former or ViT pooling for exact object enumeration.",
        "overlap_note": "Low overlap in CIR; well-known limitation in general VLM counting.",
        "feasibility_tier": "medium",
        "feasibility_measured": "E11 count subset (n=35) + EDIR count category exist; Codex visual judge can count visible objects cleanly.",
        "feasibility_estimates": "Main bottleneck is small native sample count of balanced cardinality edits in current splits.",
    },
    "F10": {
        "paper_keys": ["EDIR", "GME", "COMBINER_Attr"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "GME supports dynamic high-res tokens, but CIR specialists typically lock 224x224 inputs; J04 directly measures 64 vs 256 token impact on EDIR.",
        "supported_gaps": "Specialists miss >70% of E11 OCR/fine-detail queries (med 28.2%), and naive 336px/ROI crops without fine-tuning fail (+0.0pp/-9.1pp); GME high256 gallery tokens lift F10_ocr from 30.9% to 40.0%, still leaving 60% failure.",
        "unverified_hypotheses": "Whether gallery-side token compression dominates over query-side resolution across other MLLMs.",
        "overlap_note": "Moderate overlap with high-res MLLM retrieval (GME); fine-grained OCR CIR benchmarks remain sparse.",
        "feasibility_tier": "high",
        "feasibility_measured": "EDIR E11 OCR subset (n=55) + J04 2x2 high256 cache on disk + Codex high-res (768px) visual check.",
        "feasibility_estimates": "Ready on ai-home; high-res gallery indexing costs ~4.4 GiB VRAM on RTX 5070 Ti.",
    },
    "F11": {
        "paper_keys": ["PinPoint", "SPRC", "CSMCIR"],
        "coverage_type": "direct",
        "coverage_note": "PinPoint (CVPR 2026) directly introduces 6-paraphrase testing across 266 groups, showing ~25%+ variance across 20+ CIR methods.",
        "supported_gaps": "GME-2B still exhibits 38.49% Top-1 pair flip rate (worst_AP10=0.1165) across PinPoint's 266 paraphrase groups, confirming MLLM 2B remains sensitive to surface phrasing.",
        "unverified_hypotheses": "Degree to which instruction-tuning diversity vs text encoder alignment stabilizes paraphrases.",
        "overlap_note": "Direct overlap with PinPoint (2026) as the diagnostic benchmark; mitigation remains open.",
        "feasibility_tier": "high",
        "feasibility_measured": "PinPoint 266 official paraphrase groups (2,620 pairs) already evaluated across all 16 specialists + GME-2B.",
        "feasibility_estimates": "Zero new data needed; fast evaluation on existing splits.",
    },
    "F12": {
        "paper_keys": ["PinPoint", "AutoConcept", "CLIP4Cir"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint includes Complement/Explore queries across product categories; AutoConcept (2026) explores metadata-guided concept reranking.",
        "supported_gaps": "On PinPoint Complement (n=70), most models stay <12% R@1 (top 22.9-25.7%); hard CLIP category routing destroys 31.7% of queries (424/1,337 zero-pos pools in E13).",
        "unverified_hypotheses": "Visual category inertia from I_ref embeddings overriding cross-category text intent.",
        "overlap_note": "Moderate overlap with category-routing and e-commerce complementary recommendation.",
        "feasibility_tier": "high",
        "feasibility_measured": "PinPoint test (1,337) + E13 category retention across all 17 models on disk.",
        "feasibility_estimates": "Zero additional GPU needed for bank analysis; metadata-aware reranking testable cheaply.",
    },
    "F13": {
        "paper_keys": ["PinPoint", "ThinkingBeforeRetrieving"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint categorizes Context Fit / Complement / Explore; Thinking Before Retrieving (2026) applies LLM planning for complex zero-shot intent.",
        "supported_gaps": "No causal benchmark separates pragmatic-intent failure from general retrieval difficulty or annotation ambiguity; human pragmatic compatibility labels remain absent.",
        "unverified_hypotheses": "Whether MLLM world-knowledge pretraining solves pragmatic context fit better than pixel-edit CIR training.",
        "overlap_note": "Low direct prior work on isolating pragmatic vs literal visual failures.",
        "feasibility_tier": "medium",
        "feasibility_measured": "PinPoint Context Fit (508), Complement (70), Explore (33) queries + Codex 6.1-sol-high visual audit on sampled cases.",
        "feasibility_estimates": "Requires careful semantic verification (AI diagnostic + future human audit) due to multi-valid ambiguity.",
    },
    "F14": {
        "paper_keys": ["EDIR", "DQE_CIR", "QuRe", "CLIP4Cir"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "EDIR & DQE-CIR highlight hard same-scene/target-relative negatives; QuRe mines hard negatives across batches.",
        "supported_gaps": "Models reach 94-98% Scene@1 on EDIR yet only 25-38% FWS_R@1; in J12 (27 runs), hard same-scene negative training clears strict query+seed CI gates on only 1/3 models (conesep +3.99pp) while sprc fails seed stability and clip4cir fails both.",
        "unverified_hypotheses": "Epoch-1 scene-recognition lock caused by random in-batch negatives vs shared visual encoder capacity.",
        "overlap_note": "Moderate overlap with hard-negative mining (QuRe, DQE-CIR); rigorous paired-caliper scene-vs-edit trade-off remains open.",
        "feasibility_tier": "high",
        "feasibility_measured": "EDIR 1,003 test (958 scenes), 741 all-sibling caliper support, J12 27-run training harness all ready on disk.",
        "feasibility_estimates": "Single-GPU training runs (~15-30 min per model-seed) easily feasible on RTX 5070 Ti.",
    },
    "F15": {
        "paper_keys": ["PinPoint", "GME", "SEARLE_CIRCO"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint evaluates 109.6k scale; CIRCO introduces multi-positive open-domain retrieval; neither isolates rare-positive (1-2 pos) collapse.",
        "supported_gaps": "Gallery-size scaling (within-query): 16 specialists on PinPoint prefix-nested 1k->109.6k noref drop median R@1 87.52%->27.56% (matching exact hypergeometric Null A tail dilution, gap ~0.00pp), and GME-2B drops 8.6k->109.6k noref mAP@10 35.14%->22.49% (-12.65pp, noref R@1 52.36%->36.87%). Separately, fixed-109.6k known-positive rarity (1-2 pos vs >5 pos) shows 16 spec R@1_raw 0.00%-13.79% vs 1.95%-32.27% (GME-2B 5.91% vs 30.09%), though this observational gap is confounded by 8.5x positive multiplicity, raw RefCopy@1, category mix, and incomplete qrels.",
        "unverified_hypotheses": "Distractor collision vs known-qrel incompleteness inflating apparent rarity penalty.",
        "overlap_note": "Moderate overlap with large-scale ANN/dense retrieval literature; rare-positive CIR scaling remains under-studied.",
        "feasibility_tier": "high",
        "feasibility_measured": "Full 109,598 PinPoint corpus & predictions for all 17 models already computed on disk.",
        "feasibility_estimates": "Zero new inference needed for baseline diagnostic; reranking/hard-negative methods fit on 16 GiB GPU.",
    },
    "F16": {
        "paper_keys": ["CSLS", "PinPoint"],
        "coverage_type": "aggregate_only",
        "coverage_note": "CSLS (ICLR 2018) mitigates hubness in word translation; CIR papers rarely report hubness concentration or non-transductive CSLS behavior.",
        "supported_gaps": "Non-transductive CSLS k=10 effects vary sharply by dataset and protocol (and CSLS gain is an intervention response, not direct hubness incidence): strict non-transductive EDIR is mixed/null (16 spec med ΔR@1 +0.05pp, 8/16 >0, no CIs; GME-2B -0.90pp, p=0.3408); strict non-transductive PinPoint shows modest specialist raw gains (12/16 ΔR@1 >0, med +0.49pp; 13/16 ΔmAP@10 >0; noref untested) vs non-significant GME-2B drops (-1.65pp raw R@1 p=0.1860; -0.97pp noref R@1 p=0.4652; -0.70pp noref mAP@10 p=0.1336); FashionIQ under transductive_val_gallery (strict_nontransductive=false, GME-2B untested) yields 14/16 spec ΔR@10 >0 (med +0.34pp) and 16/16 Gini reduction.",
        "unverified_hypotheses": "Why dense single-domain FIQ exhibits hubness remediable by CSLS while sparse open-domain EDIR/PP does not.",
        "overlap_note": "High overlap in general metric-learning/NLP hubness; low direct overlap in modern MLLM CIR.",
        "feasibility_tier": "high",
        "feasibility_measured": "Full gallery embeddings/predictions + non-transductive CSLS evaluator ready on CPU/GPU.",
        "feasibility_estimates": "Very cheap to test alternative neighborhood scalings/whitening (minutes on CPU).",
    },
    "F17": {
        "paper_keys": ["ShowDontAsk", "AirKnow", "ConeSep"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "Show, Don't Ask (2026) and uncertainty-calibration works (e.g. RUNC/CoPE lines) address ambiguous queries; Air-Know calibrates noisy triplets during training.",
        "supported_gaps": "Dev-calibrated logistic detector on similarity/margin achieves only AUROC 0.637-0.694 with 58.9%-62.1% FAR@TPR80 across EDIR/PP; absent-target Part B on EDIR/FIQ lacks human verification.",
        "unverified_hypotheses": "Whether generative disambiguation or cross-encoder verification substantially beats raw cosine margin.",
        "overlap_note": "Growing 2025-2026 literature on CIR uncertainty calibration; operational abstention/absent-target CIR still lacks standardized benchmarks.",
        "feasibility_tier": "medium",
        "feasibility_measured": "Full score/margin banks (EDIR/PP/FIQ) + F17 detector pipeline + Codex AI-diagnostic pool relevance checks ready.",
        "feasibility_estimates": "Training-free calibration is zero-GPU; formal absent-target benchmark requires human-verified negative pools.",
    },
    "F18": {
        "paper_keys": ["WRF4CIR", "PinPoint", "GME"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "WRF4CIR (2026) studies weight-regularized fine-tuning retention; PinPoint documents domain/demographic buckets.",
        "supported_gaps": "J13 (36 runs on PP 109.6k Women g=54 vs Men g=10) found positive transfer (+1.04..+9.21pp) rather than negative transfer, but Men's Fashion has only 10 ref groups (wide CIs) and far/demographic domains remain untested.",
        "unverified_hypotheses": "Whether negative transfer appears across distant domains (e.g. Vehicles/Animals vs Fashion) at full 109.6k scale.",
        "overlap_note": "Moderate overlap with multi-domain continual learning; CIR multi-domain fairness remains sparsely measured.",
        "feasibility_tier": "medium",
        "feasibility_measured": "PinPoint 109.6k multi-domain split + J13 E16 PCGrad/mixed training harness on disk.",
        "feasibility_estimates": "Far-domain pairs with small test groups suffer wide cluster CIs unless additional test queries are curated.",
    },
    "F19": {
        "paper_keys": ["PinPoint", "TME", "ConeSep", "AirKnow", "INTENT", "HABIT"],
        "coverage_type": "direct",
        "coverage_note": "TME (CVPR 2025), ConeSep (CVPR 2026), Air-Know (CVPR 2026), INTENT/HABIT (AAAI 2026) focus on synthetic Noisy Triplet Correspondence (NTC); PinPoint audits real false negatives via explicit negatives & multi-positives.",
        "supported_gaps": "NTC papers test simulated label flips (20-80%) rather than auditing natural benchmark FN/ambiguity rates in EDIR/FIQ/PP; 822 blind items still have 0 human labels (though Codex AI audit now quantifies pool-level ambiguity/FN rate).",
        "unverified_hypotheses": "Exact share of benchmark 'errors' on FIQ/EDIR that are valid unjudged targets (false negatives).",
        "overlap_note": "Very high paper count on synthetic NTC; genuine benchmark annotation-noise/FN auditing remains relatively under-measured.",
        "feasibility_tier": "medium",
        "feasibility_measured": "51 locked candidate banks + 300-query Codex 6.1-sol-high pool audit ready on disk; human blind pack v3 (822 items) staged.",
        "feasibility_estimates": "AI diagnostic complete; dual-rater human verification for gold benchmark release requires ~4,688 human slot ratings.",
    },
    "F20": {
        "paper_keys": ["ShowDontAsk", "EDIR", "SEARLE_CIRCO"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "Show, Don't Ask (2026) handles underspecified/open queries via visual disambiguation; standard benchmarks mostly specify explicit target attributes.",
        "supported_gaps": "On EDIR E06 open-ended color changes (n=105), GME-2B drops -17.14pp from explicit (68.57%) to open ('another color', 51.43%); 16 specialists perform worse than random guessing (-10.71pp in v3).",
        "unverified_hypotheses": "Inability of standard contrastive attraction to model repulsive ('different from I_ref') set constraints.",
        "overlap_note": "Low-to-moderate prior work specifically on repulsive/open-ended difference CIR.",
        "feasibility_tier": "high",
        "feasibility_measured": "EDIR E06 (105 queries) + J08 open_different_B (44 episodes) + Codex visual assessment ready.",
        "feasibility_estimates": "Zero new dataset collection needed to evaluate open-ended color/attribute shifts.",
    },
    "F21": {
        "paper_keys": ["CLIP4Cir", "SPRC", "COMBINER_Attr"],
        "coverage_type": "aggregate_only",
        "coverage_note": "FashionIQ papers train/eval on mixed mannequin/flat-lay/model photos without stratifying presentation-format invariance.",
        "supported_gaps": "In v4, F21 remained weakened/blocked because FashionIQ lacks SKU ground-truth IDs and e10_f21_v2 (n=75) relied on CLIP similarity >=0.76 proxy; Codex visual check now directly flags presentation gravity where observable.",
        "unverified_hypotheses": "Degree to which layout/mannequin cues override garment equivalence across FashionIQ.",
        "overlap_note": "Low direct prior work in CIR; related to cross-view fashion retrieval.",
        "feasibility_tier": "low",
        "feasibility_measured": "FashionIQ val images exist, and Codex can inspect presentation differences visually on sampled pools.",
        "feasibility_estimates": "Full benchmark quantification is blocked by missing SKU/garment-identity annotations in FashionIQ.",
    },
    "F22": {
        "paper_keys": ["SPRC", "INTENT", "ENCODER"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "SPRC and INTENT cite background/modality-inherent noise suppression, evaluated via aggregate benchmarks.",
        "supported_gaps": "In v4, ROI masking on FIQ (n=120) failed to consistently beat sham controls (weakened); true frequency of co-occurring object hijack in natural failures remained unmeasured until AI visual inspection.",
        "unverified_hypotheses": "Whether global visual pooling entangles co-occurring garments/props or if textual ambiguity dominates.",
        "overlap_note": "Moderate conceptual overlap with background-noise mitigation (SPRC, INTENT).",
        "feasibility_tier": "medium",
        "feasibility_measured": "FIQ E10 (120 episodes) + Codex visual identification of secondary-object hijack on sampled pools.",
        "feasibility_estimates": "Confirming causal visual leakage beyond AI observation requires clean foreground/object segmentation benchmarks.",
    },
    "F23": {
        "paper_keys": ["EDIR", "GME"],
        "coverage_type": "aggregate_only",
        "coverage_note": "Existing CIR literature does not isolate eye-gaze or head-orientation edits.",
        "supported_gaps": "EDIR contains only n=5 strict gaze test queries (0/5 R@1 on GME), leaving statistical power severely limited.",
        "unverified_hypotheses": "Global ViT pooling discarding subtle ocular/head-direction features.",
        "overlap_note": "Very low overlap in CIR; studied separately in gaze estimation.",
        "feasibility_tier": "low",
        "feasibility_measured": "Only 5 strict test queries in EDIR + sampled gaze candidates judged by Codex.",
        "feasibility_estimates": "Insufficient existing test queries on ai-home; serious study would require external gaze-editing datasets.",
    },
    "F24": {
        "paper_keys": ["EDIR", "GME"],
        "coverage_type": "aggregate_only",
        "coverage_note": "General CIR benchmarks occasionally include action/pose edits, but v4 rejected e10_f24_v2 (n=45) due to ~11/45 regex false positives.",
        "supported_gaps": "True limb-pose failure rate across CIR models remains undetermined without visual verification of pose edits.",
        "unverified_hypotheses": "Sensitivity of fine limb articulation to ViT resolution vs pretraining objective.",
        "overlap_note": "Low direct CIR overlap (niche sub-area compared to general pose retrieval).",
        "feasibility_tier": "medium",
        "feasibility_measured": "EDIR pose/action categories + Codex 6.1-sol-high visual validation filtering regex FPs.",
        "feasibility_estimates": "Moderate cost: AI visual screening works on existing EDIR/PinPoint images, though clean pose sample count is modest.",
    },
    "F25": {
        "paper_keys": ["PinPoint", "EDIR", "CSMCIR"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint tests paraphrase robustness; no prior CIR paper isolates token-matched homophone hijack ('sea through' vs 'see-through').",
        "supported_gaps": "Both 14 specialists and GME-2B (n=118 true homophones at matched 13.70 tokens) suffer 2.25-2.55x larger score drop on homophones (-0.0256) than length-matched typos (-0.0100).",
        "unverified_hypotheses": "Literal visual attraction of subword/tokenizer homophones in text-vision encoders.",
        "overlap_note": "Very low prior work in CIR; clean controlled phenomenon.",
        "feasibility_tier": "high",
        "feasibility_measured": "E12 F25 verified token-matched cohort (n=165: 118 true + 47 near) already built & scored on 15 models.",
        "feasibility_estimates": "Ready on ai-home with minimal extra compute; note ecological prevalence in clean benchmark queries is low.",
    },
    "F26": {
        "paper_keys": ["PinPoint", "CLIP4Cir"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "PinPoint records l1_interest / demographic metadata; fairness & gender-preservation in CIR remain largely unaddressed.",
        "supported_gaps": "PinPoint F26 (n=88 episodes / 32 refs) relies on l1_interest Men's vs Women's Fashion proxy and awaits human semantic verification (4-state).",
        "unverified_hypotheses": "Spurious gender-style associations learned during fashion/web pretraining.",
        "overlap_note": "Low overlap in CIR fairness specifically; high relevance to VLM bias audits.",
        "feasibility_tier": "medium",
        "feasibility_measured": "PinPoint 88-episode bank (352 slots) + Codex visual gender-consistency audit on sampled queries.",
        "feasibility_estimates": "AI diagnostic runs immediately; definitive demographic fairness claims require explicit demographic annotations.",
    },
    "F27": {
        "paper_keys": ["DecouplingEndpoint", "EDIR", "CLIP4Cir"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "Decoupling Endpoint (2026) analyzes semantic transition distance; standard benchmarks do not stratify by reference-to-target visual distance.",
        "supported_gaps": "EDIR E01 partial Spearman (controlling scene density & category) shows monotonic drop (+0.1601..+0.3968 across all 16 specialists), flagged CORRELATIONAL_ONLY.",
        "unverified_hypotheses": "Whether large visual edit distance breaks single-vector interpolation or simply correlates with intrinsically harder queries.",
        "overlap_note": "Low-to-moderate overlap; correlational observation without causal intervention yet.",
        "feasibility_tier": "high",
        "feasibility_measured": "Full EDIR/PP/FIQ embeddings and E01 density-controlled pipeline ready on disk.",
        "feasibility_estimates": "Cheap to analyze on CPU; separating edit-distance from intrinsic query difficulty requires controlled image synthesis.",
    },
    "F28": {
        "paper_keys": ["BLIP2", "SPRC", "ConeSep", "GME"],
        "coverage_type": "partial_or_proxy",
        "coverage_note": "BLIP-2 (2023) introduces 32-token Q-Former; SPRC/ConeSep/Air-Know build on BLIP-2 without diagnosing queries where CLIP beats BLIP-2.",
        "supported_gaps": "J06/J07 show Q-Former edit-tag linear separability drops L5->L11 (10/12 BH-FDR pairs, observational), yet Top-4 norm masking vs sham yielded 0/25 BH-FDR hits, and vis_zero also affects CLIP4Cir; causal Q-Former bottleneck remains open.",
        "unverified_hypotheses": "LayerNorm/Q-Former late-layer compression vs attention distraction by I_ref.",
        "overlap_note": "Low overlap on diagnosing BLIP-2-specific regressions vs CLIP; high architectural relevance to the 10 BLIP-2 models in cohort.",
        "feasibility_tier": "high",
        "feasibility_measured": "Full J06 Q-Former hooks, J07 feature banks (npz), and cross-family CLIP vs BLIP-2 predictions on disk.",
        "feasibility_estimates": "Strong infrastructure already built on ai-home; probing/intervention experiments fit comfortably on RTX 5070 Ti.",
    },
    "F29": {
        "paper_keys": ["FBCIR", "SPRC", "CLIP4Cir", "GME", "AutoConcept"],
        "coverage_type": "direct",
        "coverage_note": "FBCIR (2026) and SPRC (2024) compare multimodal fusion vs unimodal/late-fusion baselines, though typically only via aggregate R@K.",
        "supported_gaps": "On EDIR, 13/16 specialists (11/16 Holm-sig) lose to simple late score_add_dev by up to -18.94pp despite R@50>=98.9%, and conditional F-|I+&T+ occurs at 10-12% (specialists) and still >0 in GME-2B (1.62% EDIR / 1.02% PP).",
        "unverified_hypotheses": "Why learned combiners/Q-Formers underperform late score addition on EDIR yet outperform it on PinPoint/FIQ.",
        "overlap_note": "Moderate-to-high overlap on fusion vs late-fusion comparisons; conditional F-|I+&T+ decomposition is rarely reported in papers.",
        "feasibility_tier": "high",
        "feasibility_measured": "Complete E05 unimodal decomposition + J05 shortlist-k50 banks across all 17 models on all 3 datasets.",
        "feasibility_estimates": "Highest immediate experimental readiness on ai-home (banks, parity, and decomposition fully computed).",
    },
}


def build_and_save_related_work_matrix() -> Dict[str, Any]:
    """Assemble verified related work & ai-home feasibility matrix for all 29 failures."""
    def_cards = json.loads((ARTIFACT_ROOT / "definition_cards_F01_F29.json").read_text(encoding="utf-8"))
    titles = {c["F_id"]: c["title"] for c in def_cards["cards"]}

    rows: List[Dict[str, Any]] = []
    for fid in ALL_29_FIDS:
        spec = _RW_SPECS[fid]
        papers = [VERIFIED_PAPERS[k] for k in spec["paper_keys"]]
        rows.append({
            "F_id": fid,
            "title": titles[fid],
            "access_date": ACCESS_DATE,
            "n_papers": len(papers),
            "papers": papers,
            "papers_short": "; ".join(f"{p['title']} ({p['year']}, {p['venue']}) [{p['url']}]" for p in papers),
            "addresses_phenomenon_directly_or_aggregate_only": spec["coverage_type"],
            "coverage_note": spec["coverage_note"],
            "supported_gaps": spec["supported_gaps"],
            "unverified_hypotheses_to_check": spec["unverified_hypotheses"],
            "overlap_with_prior_work": spec["overlap_note"],
            "feasibility_tier": spec["feasibility_tier"],
            "feasibility_rubric": "high=data+labels/AI-diag+single-GPU ready; medium=needs targeted audit/labels or modest training; low=missing native ground-truth labels/insufficient test items",
            "feasibility_measured_facts": spec["feasibility_measured"],
            "feasibility_estimates_and_risks": spec["feasibility_estimates"],
        })

    payload = {
        "schema_version": "1.0.0",
        "access_date": ACCESS_DATE,
        "n_failures": len(rows),
        "scoring_policy": "No arbitrary composite weighted score combining novelty+feasibility+impact; qualitative feasibility tier uses explicit rubric only.",
        "rows": rows,
    }

    for out_dir in (ARTIFACT_ROOT, DOCS_ROOT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "related_work_matrix.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Save CSV
    csv_path = DOCS_ROOT / "related_work_matrix.csv"
    fieldnames = [
        "F_id", "title", "access_date", "n_papers", "papers_short",
        "addresses_phenomenon_directly_or_aggregate_only", "coverage_note",
        "supported_gaps", "unverified_hypotheses_to_check", "overlap_with_prior_work",
        "feasibility_tier", "feasibility_measured_facts", "feasibility_estimates_and_risks",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    # Save Markdown
    md_lines = [
        f"# Ma Trận Công Trình Liên Quan & Tính Khả Thi Trên `ai-home` (F01–F29)",
        f"",
        f"- **Ngày tra cứu (access_date):** `{ACCESS_DATE}`",
        f"- **Quy tắc:** Chỉ trích dẫn nguồn gốc đã mở/đọc xác minh (`papers.yaml`, `third_party/*/provenance.json`, `edir.pdf`, `pinpoint.pdf`, arXiv abstracts). Không gộp novelty + feasibility + impact thành một điểm tổng.",
        f"- **Rubric tính khả thi (`feasibility_tier`):** `high` = dữ liệu, nhãn/chẩn đoán AI và hạ tầng RTX 5070 Ti 16GB sẵn sàng; `medium` = thiếu nhãn người một phần hoặc cần bước lọc/tổ chức thêm; `low` = thiếu nhãn gốc trên benchmark hoặc số mẫu quá ít.",
        f"",
        "| F_id | Tên | Độ phủ nghiên cứu trước | Công trình liên quan chính (đã xác minh) | Khoảng trống được nguồn hỗ trợ | Mức trùng lặp | Khả thi (`ai-home`) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['F_id']}` | {r['title']} | `{r['addresses_phenomenon_directly_or_aggregate_only']}` | "
            + r["papers_short"].replace("|", "\\|")
            + " | "
            + r["supported_gaps"].replace("|", "\\|")
            + " | "
            + r["overlap_with_prior_work"].replace("|", "\\|")
            + f" | **{r['feasibility_tier']}** — {r['feasibility_measured_facts'].replace('|', '/')} |"
        )
    (DOCS_ROOT / "related_work_matrix.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    rw = build_and_save_related_work_matrix()
    print("Saved related_work_matrix for", rw["n_failures"], "failures.")
