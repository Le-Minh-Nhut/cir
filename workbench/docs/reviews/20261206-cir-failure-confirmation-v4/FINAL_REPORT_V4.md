# CIR One-Run Verification Report (`20261206_confirm_v4`)

- **Generated UTC:** `2026-12-09T10:22:51Z`
- **Protocol:** `v4.0` (post-`18735b7` review remediation)
- **Human Labels Present (`validated_labels_v3.json`):** `False`
- **VLM Proxy Boundary Intact (`label_source`):** `proxy_vlm_judge_tiered` (strictly isolated in `proxy_diagnostic_annex.json`, NEVER used as human GT)
- **Protected v3 Verification Errors:** `0`

## 1. Queue Execution Summary
- Worker jobs (`n_worker_jobs=31`): `{'completed': 28, 'blocked_labels': 2, 'blocked_dependency': 1}`
- Full DAG including finalizer `j16_finalize` (`n_total_dag_jobs=32`): `{'completed': 29, 'blocked_labels': 2, 'blocked_dependency': 1}`

## 2. Observed Failure vs Supported Mechanism vs Intervention Effect

| Domain / Failure | Observed Failure (Behavior) | Supported Mechanism (Probes / Decomposition) | Intervention Effect (Helps vs Harms) |
|---|---|---|---|
| F29 / F02 / F03 Fusion | Multimodal < `score_add_dev` unconditionally & `F- | I+&T+ > 0` (`J02`, `J05`) | Shortlist `R@50 >= 98.9%` on EDIR proves positives enter Top-50 (`J05`); `J07` linear probes test pre/post-fusion accessibility | `vis_zero` collapses `R@10` (`J06`); score-add helps where image copying dominates |
| F28 Q-Former Anchor | Late-layer multimodal bottleneck (`J06`: `L5 -> L11` within-Q-Former BH-FDR 10/12 `J07`) | Observational `J07` edit-tag probes show `L5->L11` drop without pooling confound, whereas `L5->post_fusion` confounds pooling/PCA; NO LayerNorm ablation tested | `top4_norm_mask` vs 3-seed `sham_rand4_mask` paired CIs + BH-FDR (`J06` aggregate) |
| F08 / F10 / F11 Fine Detail & Resolution | E11 geom/OCR/count & E12 266 paraphrases on GME (`J03`) | GME 64 vs max256 native aspect ratio 2x2 on EDIR `28,645` (`J04`) | Direct high-res query vs gallery resolution delta recorded without proxy claims |
| F14 Same-Scene Lock (V06) | High `Scene@1` with low `FWS_R@1` (`J02`, `J12`) | Caliper-0.06 all-sibling support (`J00`); `clip4cir` init = pretrained RN50x4 + fresh Combiner (not fine-tuned) | 27-run `J12` contrast `hard_samescene_matched - hard_other_matched`: only `1/3` models (`conesep`) passes strict query+seed CI gate → `F14`=`qualified` |
| F18 Negative Transfer (E16) | Multi-domain trade-off check on PinPoint `109,598` (`J13`; Domain B `n_groups=10` wide cluster CIs) | Independent-minibatch gradient cosine stats (`J13`) | 36-run `mixed/pcgrad` vs `single_A/single_B` at matched per-domain exposure (`J13`) |
| F04 / F17 / F19 / F26 Human-Gated | Candidate banks (49 v3 + 2 v4 GME = 51) verified (`J09`) | Frozen feature/score banks ready for zero-GPU import (`J09`, `J11` LOO+resume CLI ready) | `J10`, `J11`, `J14` kept `blocked_labels` until dual-rater human labels arrive |

## 3. Verdicts & Evidence Delta Log (`v3` → `v4.0` → `v4.1`)
- `F14`: v3=`qualified` → v4.0=`confirmed_in_scope` → v4.1=`qualified` (from `j02_recompute,j12_v06_aggregate`)
- `F18`: v3=`qualified` → v4.0=`qualified_domain_pair_tested` → v4.1=`qualified_domain_pair_tested` (from `j13_e16_aggregate`)

## 4. Deliverables
- `failure_status_F01_F29_v4.{json,csv,md}`
- `FINAL_STATUS.json`, `job_status.jsonl`, `artifact_manifest.json`, `blocked_items.md`, `evidence_export/`, `verify_v4.py`
