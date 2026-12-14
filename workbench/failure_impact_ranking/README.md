# CIR Full-29 Failure Impact Ranking Pipeline (`workbench/failure_impact_ranking`)

Reproducible full-29 failure diagnostic ranking pipeline for Composed Image Retrieval (EDIR, PinPoint, FashionIQ; 17 models; 6 criteria; 3 comparability tracks).

- **Python interpreter (required):** `workbench/envs/ctl312h/bin/python`
- **CPU budget:** max `-n 10` workers (half of 20-core host per repo `AGENTS.md`).
- **Zero GPU / Zero training:** reads locked benchmark outputs & probe exports only.
- **Label boundary:** AI judgments (`label_source="ai_codex_6_1_sol_high"`, `human_verified=false`) are strictly separated from official qrels and human labels (`validated_labels_v3.json` is never created).

## Namespaces & 3-State Isolation

| Namespace / Snapshot | Contents |
|---|---|
| `workbench/artifacts/probe_runs/20261209_failure_impact_ranking/codex_judge/` | Original **sparse_v1** raw call logs (`codex_calls.jsonl`, untouched), reconciled (`codex_reconciled.jsonl`), and provenance. Used for the 120 diagnostic queries (`diagnostic_purposive`). |
| `workbench/artifacts/probe_runs/20261209_failure_impact_ranking/codex_judge_dense_v2/` | **dense_v2** 19-code × 4-state (`present`, `absent`, `uncertain`, `not_applicable`) raw calls (`dense_calls.jsonl`), reconciled (`dense_reconciled.jsonl`), provenance, and combined output (`combined_reconciled.jsonl`: 180 dense representative + 120 sparse diagnostic, explicitly tagged by `annotation_mode`). |
| `workbench/artifacts/probe_runs/20261209_failure_impact_ranking/snapshots/` | Local immutable snapshots for 3-state comparison (`state1_published_20cb662`, `state2_logic_fixed_sparse`, `state3_dense_final`). |

## CLI Commands

Set interpreter once:

```bash
cd ~/data/cir
PY=workbench/envs/ctl312h/bin/python
```

### 1. Plan & Preflight (Dense AI, Codex `6.1-sol-high`)

```bash
# Print locked 180-query representative pool, 895 unique candidates, and balanced_max5_v2 batch plan (zero AI)
"$PY" -m workbench.failure_impact_ranking.dense_judge --plan

# Run 3-query (1 EDIR, 1 PinPoint, 1 FashionIQ) Pass A+B preflight + cache-hit verification
"$PY" -m workbench.failure_impact_ranking.dense_judge --preflight
```

### 2. Run / Resume Dense AI Judging (Pass A, B, C)

All commands are atomically logged (`fsync`), content-hashed (`cache_version=3`), bounded-retry with backoff, and safely resumable without duplicating completed calls.

```bash
# Run or resume Dense Pass A + reversed Pass B across all 180 representative queries (239 batches/pass = 478 calls)
"$PY" -m workbench.failure_impact_ranking.dense_judge --run-ab --max-workers 4

# Run or resume independent Pass C adjudication on every A/B disagreement, reconcile, and emit combined artifacts
"$PY" -m workbench.failure_impact_ranking.dense_judge --run-c-and-reconcile --max-workers 4
```

### 3. Independent Raw Replay Verification (Zero AI)

```bash
# Independently replay raw valid dense_v2 calls and verify 100% parity with dense_reconciled.jsonl
"$PY" -m workbench.failure_impact_ranking.dense_judge --replay

# Independently replay original sparse_v1 calls and verify 100% parity with codex_reconciled.jsonl
"$PY" -m workbench.failure_impact_ranking.codex_judge --replay
```

### 4. Pure-CPU Recompute & Verification (Zero AI, Zero GPU)

```bash
# Recompute all tables, charts, 29 evidence cards, dashboard HTML, and report (auto-selects dense_v2 when complete)
"$PY" -m workbench.failure_impact_ranking.recompute

# Explicitly recompute under dense_v2 or legacy sparse_v1
"$PY" -m workbench.failure_impact_ranking.recompute --annotation-source dense_v2
"$PY" -m workbench.failure_impact_ranking.recompute --annotation-source sparse_v1

# Verify locked outputs only (no regeneration)
"$PY" -m workbench.failure_impact_ranking.recompute --verify-only
```

### 5. Full Test & Integrity Suite

```bash
"$PY" -m compileall -q workbench/failure_impact_ranking
"$PY" -m pytest workbench/failure_impact_ranking/tests -v -p no:cacheprovider -n 10
"$PY" -m workbench.failure_impact_ranking.recompute
"$PY" -m workbench.failure_impact_ranking.recompute --verify-only
"$PY" workbench/probes_v4/verify_v4.py --export-only
"$PY" workbench/probes_v3/verify_v3.py --skip-live-tests
git diff --check
```
