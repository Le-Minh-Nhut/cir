"""CIR Diagnostic Probes v2 — Audited, Leak-Free, Pre-Registered Rerun Suite.

Baseline v1 commit audited: e1638a9b55654b1ff890939162858c0f105d6290
v1 artifacts (read-only reference): workbench/artifacts/probe_runs/20261128_one_run
v2 artifacts (brand-new run ID):    workbench/artifacts/probe_runs/20261129_rerun_v2
v2 reports (brand-new files):       workbench/docs/reviews/20261129-cir-rerun-v2/
"""

from pathlib import Path

REPO_ROOT = Path("/home/heheboiz/data/cir")
V1_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261128_one_run"
V2_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V2_REPORT_DIR = REPO_ROOT / "workbench/docs/reviews/20261129-cir-rerun-v2"
BASELINE_V1_COMMIT = "e1638a9b55654b1ff890939162858c0f105d6290"
V2_CODE_VERSION = "2.0.0-rerun"
