# Resource & Runtime Estimate — `20261206_confirm_v4`

- **Generated UTC:** `2026-12-06T18:46:03Z`
- **Free Disk on `/`:** `109.66 GiB` (Safety Stop Guard: `15.0 GiB`)
- **Estimated Peak Run Footprint:** `~7.5 GiB` (EDIR low64 ~84 MiB, EDIR high256 ~84 MiB, temporary train+val EVA-ViT caches ~2.6 GiB cleaned between J12/J13, trainable-only checkpoints + per-query JSONLs ~2.5 GiB; PinPoint 109,598 eval runs streamed with `0 GiB` gallery ViT memmap)
- **Estimated Total Wall Time:** `~12.05 hours` (~723 min across 32 DAG jobs including 27 V06 + 36 E16 training runs and streamed PinPoint 109,598 evaluations)
- **CPU Budget:** `<= 10` total threads (`AGENTS.md`)
- **GPU Budget:** `1` GPU process group at a time; smoke peaks: CLIP4Cir train=11.76 GiB, ConeSep train=5.673 GiB, GME high256=4.416 GiB

## Human-Blocked Items (`H` Gate)
- `j10_label_import`: `validated_labels_v3.json` absent (`0/4,688` human ratings); existing `vlm_proxy_judge/` kept strictly isolated.
- `j11_v05_train`: frozen feature banks extracted in `j11_v05_feature_banks`; official unseen training stays `blocked_labels` (8415 image×axis rows missing).
- `j14_weak_data_probes`: PinPoint descriptive intent metrics computed; direct F23/F09/F24/F21/F13 causal validation stays `blocked_labels`/`blocked_data`.
