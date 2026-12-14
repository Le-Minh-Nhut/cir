"""Zero-AI, Zero-GPU reproducible reducer & verifier entrypoint for 20261209_failure_impact_ranking."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Tuple

from workbench.failure_impact_ranking import ARTIFACT_ROOT, DOCS_ROOT
from workbench.failure_impact_ranking.metrics_and_ranking import compute_all_metrics_and_ranking
from workbench.failure_impact_ranking.related_work import build_and_save_related_work_matrix
from workbench.failure_impact_ranking.render_outputs import render_all_deliverables
from workbench.failure_impact_ranking.verify import run_verification


def resolve_annotation_paths(
    artifact_root: Path = ARTIFACT_ROOT,
    annotation_source: str = "auto",
) -> Tuple[str, Path, Path]:
    """Resolve (active_mode, reconciled_jsonl, provenance_json) without mutating sparse logs."""
    dense_dir = artifact_root / "codex_judge_dense_v2"
    comb_rec = dense_dir / "combined_reconciled.jsonl"
    comb_prov = dense_dir / "combined_provenance.json"
    sparse_dir = artifact_root / "codex_judge"
    sparse_rec = sparse_dir / "codex_reconciled.jsonl"
    sparse_prov = sparse_dir / "codex_provenance.json"

    if annotation_source == "dense_v2":
        if not (comb_rec.is_file() and comb_prov.is_file()):
            raise FileNotFoundError(f"Dense combined artifacts missing under {dense_dir}")
        return "dense_v2", comb_rec, comb_prov
    if annotation_source == "sparse_v1":
        return "sparse_v1", sparse_rec, sparse_prov
    # auto: prefer completed dense_v2 combined output when present
    if comb_rec.is_file() and comb_prov.is_file():
        return "dense_v2", comb_rec, comb_prov
    return "sparse_v1", sparse_rec, sparse_prov


def run_recompute(verify_only: bool = False, annotation_source: str = "auto") -> dict:
    if verify_only:
        return run_verification(annotation_source=annotation_source)

    active_mode, rec_p, prov_p = resolve_annotation_paths(ARTIFACT_ROOT, annotation_source=annotation_source)
    if prov_p.is_file():
        DOCS_ROOT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prov_p, DOCS_ROOT / "codex_provenance.json")

    rw_payload = build_and_save_related_work_matrix()
    metrics_bundle = compute_all_metrics_and_ranking(
        codex_reconciled_path=rec_p if rec_p.is_file() else None,
        codex_provenance_path=prov_p if prov_p.is_file() else None,
    )
    render_all_deliverables(metrics_bundle, rw_payload)
    ver = run_verification(annotation_source=active_mode)
    return ver


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute all tables, charts, HTML, and reports without AI or GPU.")
    ap.add_argument("--verify-only", action="store_true", help="Only run verification checks on locked outputs.")
    ap.add_argument(
        "--annotation-source",
        choices=["auto", "dense_v2", "sparse_v1"],
        default="auto",
        help="Select dense_v2 (180 dense rep + 120 sparse diag), sparse_v1 (legacy sparse), or auto.",
    )
    args = ap.parse_args()
    ver = run_recompute(verify_only=args.verify_only, annotation_source=args.annotation_source)
    print(json.dumps({"total_errors": ver["total_errors"], "total_warnings": ver["total_warnings"]}, indent=2))
    if ver["total_errors"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
