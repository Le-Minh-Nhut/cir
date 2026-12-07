# Failure Status F01–F29 (`20261206_confirm_v4`)

| F-ID | Failure | v3 Verdict | v4 Verdict | Execution Status | Label Status | Next Unresolved Dependency |
|---|---|---|---|---|---|---|
| F01 | Negation Inversion | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F02 | Reference-Copy | `confirmed_in_scope` | `confirmed_in_scope` | `partial_blocked_labels` | `benchmark_official_qrels_or_split` | none |
| F03 | Modality Imbalance | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F04 | Multi-Constraint Interference | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F05 | Attribute Misbinding | `confirmed_in_scope` | `confirmed_in_scope` | `partial_blocked_labels` | `benchmark_official_qrels_or_split` | none |
| F06 | Caption Primacy Bias | `qualified` | `qualified` | `completed` | `benchmark_official_qrels_or_split` | none |
| F07 | Pseudo-Relative Reasoning | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F08 | Geometric Blindness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F09 | Cardinality Blindness | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F10 | Fine-Grained Blindness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F11 | Paraphrase Brittleness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F12 | Cross-Category Lock | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F13 | Pragmatic Intent Blindness | `undetermined` | `undetermined` | `blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F14 | Same-Scene Lock | `qualified` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F15 | Large-Scale Retrieval Degradation | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F16 | Embedding Hubness | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F17 | Uncertainty Blindness | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F18 | Negative Transfer & Domain Disparity | `qualified` | `qualified_domain_pair_tested` | `completed` | `benchmark_official_qrels_or_split` | none |
| F19 | Annotation Noise & False Negative | `undetermined` | `undetermined` | `partial_blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F20 | Open-Ended Difference | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F21 | Photo-Presentation Gravity | `weakened` | `weakened` | `blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F22 | Co-Occurring Object Leakage | `weakened` | `weakened` | `completed` | `benchmark_official_qrels_or_split` | none |
| F23 | Gaze Direction Blindness | `weakened` | `weakened` | `blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F24 | Limb Pose Blindness | `undetermined` | `undetermined` | `blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F25 | Homophone Hijack | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F26 | Gender-Identity Drop | `qualified` | `qualified` | `partial_blocked_labels` | `awaiting_human_labels` | validated_labels_v3.json + direct F23/F09/F24/F21/F13 human labels |
| F27 | Visual Edit-Distance Cliff | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
| F28 | BLIP-2 Blind Spot | `qualified` | `qualified` | `completed` | `benchmark_official_qrels_or_split` | none |
| F29 | Pure Fusion Failure | `confirmed_in_scope` | `confirmed_in_scope` | `completed` | `benchmark_official_qrels_or_split` | none |
