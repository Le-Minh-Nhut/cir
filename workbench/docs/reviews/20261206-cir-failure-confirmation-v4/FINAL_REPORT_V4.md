# CIR One-Run Verification Report (`20261206_confirm_v4`)

- **Generated UTC:** `2026-12-07T11:02:23Z`
- **Protocol:** `v4.0`
- **Human Labels Present (`validated_labels_v3.json`):** `False`
- **VLM Proxy Boundary Intact (`label_source`):** `proxy_vlm_judge_tiered` (strictly isolated in `proxy_diagnostic_annex.json`, NEVER used as human GT)
- **Protected v3 Verification Errors:** `0`

## 1. Queue Execution Summary
- Status counts: `{'completed': 28, 'blocked_labels': 2, 'blocked_dependency': 1}`

## 2. Observed Failure vs Supported Mechanism vs Intervention Effect

| Domain / Failure | Observed Failure (Behavior) | Supported Mechanism (Probes / Decomposition) | Intervention Effect (Helps vs Harms) |
|---|---|---|---|
| F29 / F02 / F03 Fusion | Multimodal < `score_add_dev` unconditionally & `F- | I+&T+ > 0` (`J02`, `J05`) | Shortlist `R@50 >= 98.9%` on EDIR proves positives enter Top-50 (`J05`); `J07` linear probes test pre/post-fusion accessibility | `vis_zero` collapses `R@10` (`J06`); score-add helps where image copying dominates |
| F28 Q-Former Anchor | Late-layer multimodal bottleneck hypothesis (`J06`) | Layer `0..11` norm CV / LayerNorm uniformity & `noop` parity logged (`J06`) | `top4_norm_mask` vs 3-seed `sham_rand4_mask` paired CIs + BH-FDR (`J06` aggregate) |
| F08 / F10 / F11 Fine Detail & Resolution | E11 geom/OCR/count & E12 266 paraphrases on GME (`J03`) | GME 64 vs max256 native aspect ratio 2x2 on EDIR `28,645` (`J04`) | Direct high-res query vs gallery resolution delta recorded without proxy claims |
| F14 Same-Scene Lock (V06) | High `Scene@1` with low `FWS_R@1` (`J02`, `J12`) | Caliper-0.06 all-sibling support (`J00`) isolates matched non-designated distractors | 27-run `J12` contrast `hard_samescene_matched - hard_other_matched` (`J12`) |
| F18 Negative Transfer (E16) | Multi-domain trade-off check on PinPoint `109,598` (`J13`) | Independent-minibatch gradient cosine stats (`J13`) | 36-run `mixed/pcgrad` vs `single_A/single_B` at matched per-domain exposure (`J13`) |
| F04 / F17 / F19 / F26 Human-Gated | Candidate banks (49 v3 + 2 v4 GME = 51) verified (`J09`) | Frozen feature/score banks ready for zero-GPU import (`J09`, `J11`) | `J10` & `J11` kept `blocked_labels` until dual-rater human labels arrive |

## 3. Verdicts & Evidence Delta Log (`v3` → `v4`)
- `F14`: `qualified` → `confirmed_in_scope` (from `j02_recompute,j12_v06_aggregate`)
- `F18`: `qualified` → `qualified_domain_pair_tested` (from `j13_e16_aggregate`)

## 4. Deliverables
- `failure_status_F01_F29_v4.{json,csv,md}`
- `FINAL_STATUS.json`, `job_status.jsonl`, `artifact_manifest.json`, `blocked_items.md`, `evidence_export/`
