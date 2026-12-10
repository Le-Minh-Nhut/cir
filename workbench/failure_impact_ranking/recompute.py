"""Zero-AI, Zero-GPU reproducible reducer & verifier entrypoint for 20261209_failure_impact_ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from workbench.failure_impact_ranking import ARTIFACT_ROOT, DOCS_ROOT
from workbench.failure_impact_ranking.metrics_and_ranking import compute_all_metrics_and_ranking
from workbench.failure_impact_ranking.related_work import build_and_save_related_work_matrix
from workbench.failure_impact_ranking.render_outputs import render_all_deliverables
from workbench.failure_impact_ranking.verify import run_verification


def run_recompute(verify_only: bool = False) -> dict:
    if verify_only:
        return run_verification()

    judge_dir = ARTIFACT_ROOT / "codex_judge"
    rec_p = judge_dir / "codex_reconciled.jsonl"
    prov_p = judge_dir / "codex_provenance.json"

    rw_payload = build_and_save_related_work_matrix()
    metrics_bundle = compute_all_metrics_and_ranking(
        codex_reconciled_path=rec_p if rec_p.is_file() else None,
        codex_provenance_path=prov_p if prov_p.is_file() else None,
    )
    render_all_deliverables(metrics_bundle, rw_payload)
    ver = run_verification()
    return ver


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute all tables, charts, HTML, and reports without AI or GPU.")
    ap.add_argument("--verify-only", action="store_true", help="Only run verification checks on locked outputs.")
    args = ap.parse_args()
    ver = run_recompute(verify_only=args.verify_only)
    print(json.dumps({"total_errors": ver["total_errors"], "total_warnings": ver["total_warnings"]}, indent=2))
    if ver["total_errors"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
