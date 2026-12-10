"""Full-29 CIR Failure Impact Measurement & Ranking package (20261209_failure_impact_ranking)."""

from __future__ import annotations

import os
from pathlib import Path

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RUN_ID: str = "20261209_failure_impact_ranking"
SEED: int = 20261209
MAX_CPU_THREADS: int = 10

REPO_ROOT: Path = Path("/home/heheboiz/data/cir")
CTL_PYTHON: Path = REPO_ROOT / "workbench/envs/ctl312h/bin/python"
ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs" / RUN_ID
DOCS_ROOT: Path = REPO_ROOT / "workbench/docs/reviews" / f"20261209-failure-impact-ranking"

V4_DOCS_ROOT: Path = REPO_ROOT / "workbench/docs/reviews/20261206-cir-failure-confirmation-v4"
V4_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261206_confirm_v4"
V3_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261201_repair_v3"
V2_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V1_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261128_one_run"

EDIR_DIR: Path = REPO_ROOT / "data/EDIR"
EDIR_SPLIT: Path = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR: Path = REPO_ROOT / "data/PinPoint"
PP_SPLIT: Path = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR: Path = REPO_ROOT / "data/FashionIQ"

JUDGE_REQUESTED: str = "codex 6.1-sol-high"
CODEX_MODEL_SLUG: str = "gpt-6.1-sol"
CODEX_REASONING_EFFORT: str = "high"
LABEL_SOURCE_CODEX: str = "ai_codex_6_1_sol_high"

ALL_29_FIDS = tuple(f"F{i:02d}" for i in range(1, 30))

# 20 failures observable from a single query's reference image, edit text, and blind candidate pool.
# 9 controller-only failures (F11, F14, F15, F16, F17, F18, F27, F28, F29) require multi-query/score/model info.
JUDGE_OBSERVABLE_FIDS = (
    "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10",
    "F12", "F13", "F19", "F20", "F21", "F22", "F23", "F24", "F25", "F26",
)
CONTROLLER_ONLY_FIDS = ("F11", "F14", "F15", "F16", "F17", "F18", "F27", "F28", "F29")
