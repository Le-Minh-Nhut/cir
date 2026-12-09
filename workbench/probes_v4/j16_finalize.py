"""J16: Always-run Finalizer, Independent Digest Verifier, and V4 Evidence/Report Builder."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v4 import (  # noqa: E402
    RUN_ROOT,
    V3_ROOT,
    read_json,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.evidence import EvidenceWriter, ReportBuilder  # noqa: E402
from workbench.probes_v4.queue_def import build_v4_queue  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="J16 Always-Run Verifier & Report Builder")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--human-labels-path", type=Path, default=None)
    ap.add_argument("--direct-labels-path", type=Path, default=None)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    write_heartbeat(hb, "j16_finalize", "load_queue_state", 0, 3)

    jobs = build_v4_queue(
        run_root=run_root,
        human_labels_path=args.human_labels_path,
        direct_labels_path=args.direct_labels_path,
    )
    qs_p = run_root / "queue_state.json"
    qs = read_json(qs_p) if qs_p.is_file() else {}
    statuses: Dict[str, str] = dict(qs.get("statuses", {}))
    reasons: Dict[str, str] = dict(qs.get("reasons", {}))

    write_heartbeat(hb, "j16_finalize", "build_reports", 1, 3)
    final_status = ReportBuilder.build_all(run_root, jobs, statuses, reasons)

    write_heartbeat(hb, "j16_finalize", "manifest_and_export", 2, 3)
    EvidenceWriter.build_artifact_manifest(run_root, jobs)
    EvidenceWriter.export_small_evidence(run_root)

    write_heartbeat(hb, "j16_finalize", "done", 3, 3)
    print(f"[J16] Finalized v4 run report and evidence_export: counts={final_status['counts']}", flush=True)


if __name__ == "__main__":
    main()
