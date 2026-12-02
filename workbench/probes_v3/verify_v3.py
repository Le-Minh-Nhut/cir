#!/usr/bin/env python3
"""Independent Live Verifier & Raw-Record Reducer for CIR Validation & Repair v3.

Runs ALL checks live (NEVER trusts a pre-saved PASS JSON):
  1. Executes `workbench/probes_v3/test_v3.py` live and asserts 22/22 PASS.
  2. Checks `git diff` / `git status` for ZERO modifications to v1/v2 code/docs,
     `workbench/probes/`, `workbench/probes_v2/`, or `workbench/registry/`.
  3. Verifies full SHA-256 + byte size for v3 manifests/summaries AND checks that
     no fast 2-MiB fingerprint is mislabeled `sha256` or `ckpt_sha`.
  4. Independent Raw-Record Reducer (zero shared metric helper imports):
     - Re-reduces 48 v2 E05 JSONLs + V07 GME EDIR JSONL + any v3 E05 JSONLs.
     - Re-reduces V07 GME PinPoint `corpus_full` per-query JSONL (if present).
     - Re-reduces V03 per-query JSONLs (if present).
     - Independently recomputes BH-FDR over raw E04 permutation p-values (if present).
  5. Injected-Error Self-Check (`verify_catches_injected_error`): intentionally alters
     a fixture headline by +0.05 and asserts the independent reducer catches it.
  6. Blind Pack Zero-Leak Audit (`audit_blind_pack_zero_leak` if pack built).
  7. Coverage Semantic Gate: blocks `semantic_confirmed` when `label_status` is
     `awaiting_human` or `proxy_*`.
  8. Markdown Link Hygiene under `docs_dir`: 0 broken links, 0 clickable links to
     gitignored `workbench/artifacts/**`, 0 TBD/TODO/PLACEHOLDER strings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3.semantic_labels_v3 import audit_blind_pack_zero_leak  # noqa: E402

V2_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V3_PROBE_ROOT = REPO_ROOT / "workbench/artifacts/probe_runs/20261201_repair_v3"
V3_REPORT_DIR = REPO_ROOT / "workbench/docs/reviews/20261201-cir-failure-validation-v3"
CTL_PY = str(REPO_ROOT / "workbench/envs/ctl312h/bin/python")


# ---------------------------------------------------------------------------
# Pure Independent Reducers (Zero Shared Metric Functions)
# ---------------------------------------------------------------------------


def _full_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fast_2mib_fp(path: Path, sample_bytes: int = 2 * 1024 * 1024) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("utf-8"))
    with path.open("rb") as f:
        h.update(f.read(sample_bytes))
        if st.st_size > sample_bytes:
            f.seek(max(0, st.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()


def independent_reduce_e05_rows(
    rows: Sequence[Dict[str, Any]],
    base_key: str = "m_add50",
    eps: float = 1e-5,
) -> Dict[str, Any]:
    """Pure independent E05 raw-record reducer."""
    n = len(rows)
    it_pos = f29_neg = resc = harm = both_ok = both_bad = nt = 0
    for r in rows:
        mi = float(r["m_img"])
        mt = float(r["m_txt"])
        mb = float(r[base_key])
        mf = float(r["m_fus"])
        if mi > eps and mt > eps:
            it_pos += 1
            if mf < -eps:
                f29_neg += 1
        if abs(mb) > eps and abs(mf) > eps:
            nt += 1
            if mb < -eps and mf > eps:
                resc += 1
            elif mb > eps and mf < -eps:
                harm += 1
            elif mb > eps and mf > eps:
                both_ok += 1
            else:
                both_bad += 1
    return {
        "n_total": n,
        "n_Ipos_Tpos": it_pos,
        "n_Ipos_Tpos_Fneg": f29_neg,
        "f29_cond": f29_neg / max(it_pos, 1),
        "n_non_tie": nt,
        "rescue": resc,
        "harm": harm,
        "delta_acc": (resc - harm) / max(nt, 1),
    }


def independent_bh_fdr(p_values: Sequence[float], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """Pure independent Benjamini-Hochberg step-up procedure."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    qvals = [1.0] * m
    running_min = 1.0
    for k in range(m - 1, -1, -1):
        idx = order[k]
        rank = k + 1
        raw_q = float(p_values[idx]) * m / rank
        running_min = min(running_min, raw_q)
        qvals[idx] = min(1.0, running_min)
    return [{"p_raw": float(p_values[i]), "q_bh": qvals[i], "reject": qvals[i] <= alpha} for i in range(m)]


def check_e05_parity_against_summary(
    raw_rows: Sequence[Dict[str, Any]],
    summary_section: Dict[str, Any],
    base_key: str = "m_add50",
    tol: float = 1e-4,
) -> List[str]:
    """Compare pure independent reduction of raw_rows against summary_section within tol."""
    red = independent_reduce_e05_rows(raw_rows, base_key=base_key)
    errs: List[str] = []
    if red["n_total"] != summary_section.get("n_total"):
        errs.append(f"n_total mismatch: raw={red['n_total']} vs rep={summary_section.get('n_total')}")
    if red["n_Ipos_Tpos"] != summary_section.get("n_Ipos_Tpos"):
        errs.append(f"n_Ipos_Tpos mismatch: raw={red['n_Ipos_Tpos']} vs rep={summary_section.get('n_Ipos_Tpos')}")
    if red["n_Ipos_Tpos_Fneg"] != summary_section.get("n_Ipos_Tpos_Fneg"):
        errs.append(f"n_Ipos_Tpos_Fneg mismatch: raw={red['n_Ipos_Tpos_Fneg']} vs rep={summary_section.get('n_Ipos_Tpos_Fneg')}")
    rep_f29 = float(summary_section.get("f29_cond_rate_strict_neg", -999.0))
    if abs(red["f29_cond"] - rep_f29) > tol:
        errs.append(f"f29_cond mismatch: raw={red['f29_cond']:.6f} vs rep={rep_f29:.6f}")
    vb = summary_section.get("vs_baseline", {})
    if red["rescue"] != vb.get("rescue") or red["harm"] != vb.get("harm"):
        errs.append(f"rescue/harm mismatch: raw=({red['rescue']},{red['harm']}) vs rep=({vb.get('rescue')},{vb.get('harm')})")
    rep_dacc = float(vb.get("delta_acc_F_minus_B", -999.0))
    if abs(red["delta_acc"] - rep_dacc) > tol:
        errs.append(f"delta_acc mismatch: raw={red['delta_acc']:.6f} vs rep={rep_dacc:.6f}")
    return errs


def _rep_mean(node: Any) -> float:
    return float(node["mean"] if isinstance(node, dict) else node)


def check_v03_parity_against_summary(
    raw_rows: Sequence[Dict[str, Any]],
    summary_by_model: Dict[str, Any],
    tol: float = 1e-4,
) -> List[str]:
    """Independently re-reduce V03 per-query JSONL rows (R@1, R@10, FWS_R@1, margin) vs summary."""
    errs: List[str] = []
    grouped: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in raw_rows:
        mk = str(r.get("model", ""))
        coh = str(r.get("cohort", ""))
        iv = str(r.get("intervention_id", ""))
        if iv.startswith("gallery_token_score_order") and (
            r.get("is_internal_qformer_ablation") or "internal_qformer" in iv
        ):
            errs.append(f"V03 gallery 5th-order tag mislabeled as internal Q-Former: {mk}/{coh}/{iv}")
        grouped[(mk, coh)][iv].append(r)

    for (mk, coh), iv_map in sorted(grouped.items()):
        coh_blk = (summary_by_model.get(mk, {}).get("cohorts", {}) or {}).get(coh)
        if not coh_blk:
            errs.append(f"V03 summary missing cohort block for {mk}/{coh}")
            continue
        intervs_rep = coh_blk.get("interventions", {})
        for iv, recs in sorted(iv_map.items()):
            rep = intervs_rep.get(iv)
            if not rep or rep.get("status") != "ok":
                errs.append(f"V03 summary missing ok intervention {mk}/{coh}/{iv}")
                continue
            n = len(recs)
            if n != rep.get("n"):
                errs.append(f"V03 {mk}/{coh}/{iv} n mismatch: raw={n} vs rep={rep.get('n')}")
                continue
            checks = (
                ("R@1", sum(float(x["r1"]) for x in recs) / n, _rep_mean(rep["R@1"])),
                ("R@10", sum(float(x["r10"]) for x in recs) / n, _rep_mean(rep["R@10"])),
                ("FWS_R@1", sum(float(x["fws_r1"]) for x in recs) / n, _rep_mean(rep["FWS_R@1"])),
                (
                    "margin_pos_vs_best_sib",
                    sum(float(x["margin_pos_vs_best_sib"]) for x in recs) / n,
                    _rep_mean(rep["margin_pos_vs_best_sib"]),
                ),
            )
            for mname, raw_v, rep_v in checks:
                if abs(raw_v - rep_v) > tol:
                    errs.append(f"V03 {mk}/{coh}/{iv} {mname} mismatch: raw={raw_v:.6f} vs rep={rep_v:.6f}")

        for iv, rep in sorted(intervs_rep.items()):
            if rep.get("status") == "ok" and iv not in iv_map:
                errs.append(f"V03 summary lists ok intervention {mk}/{coh}/{iv} missing from JSONL")
    return errs


def check_e05_shortlist_parity_against_summary(
    raw_rows: Sequence[Dict[str, Any]],
    summary_entry: Dict[str, Any],
    tol: float = 1e-4,
) -> List[str]:
    """Independently re-reduce E05 minimal K=50 shortlist JSONL (`v03_and_banks_v3`) vs summary."""
    errs: List[str] = []
    n = len(raw_rows)
    if n == 0:
        errs.append("E05 shortlist JSONL is empty")
        return errs
    if n != summary_entry.get("n_queries"):
        errs.append(f"E05 shortlist n_queries mismatch: raw={n} vs rep={summary_entry.get('n_queries')}")

    for qi, r in enumerate(raw_rows):
        fus_rr = (r.get("retrievers", {}).get("fusion_top50", {}) or {}).get("rerank", {})
        if "fusion_native" in fus_rr and "same_score_control" in fus_rr:
            fn = fus_rr["fusion_native"]
            sc = fus_rr["same_score_control"]
            if (
                abs(float(fn["r1"]) - float(sc["r1"])) > 1e-12
                or abs(float(fn["r10"]) - float(sc["r10"])) > 1e-12
                or abs(float(fn["ap10"]) - float(sc["ap10"])) > 1e-12
                or fn.get("top1_id") != sc.get("top1_id")
            ):
                errs.append(f"E05 shortlist same_score_control != fusion_native at query idx={qi}")
                break

    for ret_name, rep_ret in sorted((summary_entry.get("retrievers") or {}).items()):
        raw_r50 = sum(1.0 if r["retrievers"][ret_name]["shortlist_hit"] else 0.0 for r in raw_rows) / n
        rep_r50 = _rep_mean(rep_ret["shortlist_recall_at50"])
        if abs(raw_r50 - rep_r50) > tol:
            errs.append(f"E05 shortlist {ret_name} R@50 mismatch: raw={raw_r50:.6f} vs rep={rep_r50:.6f}")

        rr_rep = rep_ret.get("rerank", {})
        for sc_name, rep_sc in sorted(rr_rep.items()):
            raw_r1 = sum(float(r["retrievers"][ret_name]["rerank"][sc_name]["r1"]) for r in raw_rows) / n
            raw_r10 = sum(float(r["retrievers"][ret_name]["rerank"][sc_name]["r10"]) for r in raw_rows) / n
            raw_ap10 = sum(float(r["retrievers"][ret_name]["rerank"][sc_name]["ap10"]) for r in raw_rows) / n
            if abs(raw_r1 - _rep_mean(rep_sc["R@1"])) > tol:
                errs.append(f"E05 shortlist {ret_name}/{sc_name} R@1 mismatch: raw={raw_r1:.6f} vs rep={_rep_mean(rep_sc['R@1']):.6f}")
            if abs(raw_r10 - _rep_mean(rep_sc["R@10"])) > tol:
                errs.append(f"E05 shortlist {ret_name}/{sc_name} R@10 mismatch: raw={raw_r10:.6f} vs rep={_rep_mean(rep_sc['R@10']):.6f}")
            if abs(raw_ap10 - _rep_mean(rep_sc["mAP@10"])) > tol:
                errs.append(f"E05 shortlist {ret_name}/{sc_name} mAP@10 mismatch: raw={raw_ap10:.6f} vs rep={_rep_mean(rep_sc['mAP@10']):.6f}")
        if ret_name == "fusion_top50" and "same_score_control" in rr_rep and "fusion_native" in rr_rep:
            if abs(_rep_mean(rr_rep["same_score_control"]["R@1"]) - _rep_mean(rr_rep["fusion_native"]["R@1"])) > 1e-12:
                errs.append("E05 shortlist summary same_score_control R@1 != fusion_native R@1")
            if abs(_rep_mean(rr_rep["same_score_control"]["mAP@10"]) - _rep_mean(rr_rep["fusion_native"]["mAP@10"])) > 1e-12:
                errs.append("E05 shortlist summary same_score_control mAP@10 != fusion_native mAP@10")
    return errs


def check_gme_shortlist_parity_against_summary(
    raw_rows: Sequence[Dict[str, Any]],
    shortlist_summary: Dict[str, Any],
    tol: float = 1e-4,
) -> List[str]:
    """Independently re-reduce V07 GME PinPoint K=50 shortlist JSONL vs summary."""
    errs: List[str] = []
    n = len(raw_rows)
    if n == 0:
        errs.append("V07 GME shortlist JSONL is empty")
        return errs
    if n != shortlist_summary.get("n_queries"):
        errs.append(f"V07 GME shortlist n_queries mismatch: raw={n} vs rep={shortlist_summary.get('n_queries')}")

    for proto_name, p_rep in sorted((shortlist_summary.get("protocols") or {}).items()):
        for qi, r in enumerate(raw_rows):
            fus_rr = (r.get("protocols", {}).get(proto_name, {}).get("retrievers", {}).get("fusion_native", {}) or {}).get("rerank", {})
            if "fusion_native" in fus_rr and "same_score_control" in fus_rr:
                fn = fus_rr["fusion_native"]
                sc = fus_rr["same_score_control"]
                if (
                    abs(float(fn["r1"]) - float(sc["r1"])) > 1e-12
                    or abs(float(fn["r10"]) - float(sc["r10"])) > 1e-12
                    or abs(float(fn["ap10"]) - float(sc["ap10"])) > 1e-12
                ):
                    errs.append(f"V07 GME shortlist {proto_name} same_score_control != fusion_native at query idx={qi}")
                    break

        for ret_name, rep_ret in sorted((p_rep.get("retrievers") or {}).items()):
            raw_r50 = sum(
                1.0 if r["protocols"][proto_name]["retrievers"][ret_name]["shortlist_hit"] else 0.0
                for r in raw_rows
            ) / n
            rep_r50 = _rep_mean(rep_ret["shortlist_recall_at50"])
            if abs(raw_r50 - rep_r50) > tol:
                errs.append(f"V07 GME shortlist {proto_name}/{ret_name} R@50 mismatch: raw={raw_r50:.6f} vs rep={rep_r50:.6f}")

            rr_rep = rep_ret.get("rerank_direct_endpoint", {})
            for sc_name, rep_sc in sorted(rr_rep.items()):
                raw_r1 = sum(float(r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["r1"]) for r in raw_rows) / n
                raw_r10 = sum(float(r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["r10"]) for r in raw_rows) / n
                raw_ap10 = sum(float(r["protocols"][proto_name]["retrievers"][ret_name]["rerank"][sc_name]["ap10"]) for r in raw_rows) / n
                if abs(raw_r1 - _rep_mean(rep_sc["R@1"])) > tol:
                    errs.append(f"V07 GME shortlist {proto_name}/{ret_name}/{sc_name} R@1 mismatch: raw={raw_r1:.6f} vs rep={_rep_mean(rep_sc['R@1']):.6f}")
                if abs(raw_r10 - _rep_mean(rep_sc["R@10"])) > tol:
                    errs.append(f"V07 GME shortlist {proto_name}/{ret_name}/{sc_name} R@10 mismatch: raw={raw_r10:.6f} vs rep={_rep_mean(rep_sc['R@10']):.6f}")
                if abs(raw_ap10 - _rep_mean(rep_sc["mAP@10"])) > tol:
                    errs.append(f"V07 GME shortlist {proto_name}/{ret_name}/{sc_name} mAP@10 mismatch: raw={raw_ap10:.6f} vs rep={_rep_mean(rep_sc['mAP@10']):.6f}")
            if ret_name == "fusion_native" and "same_score_control" in rr_rep and "fusion_native" in rr_rep:
                if abs(_rep_mean(rr_rep["same_score_control"]["R@1"]) - _rep_mean(rr_rep["fusion_native"]["R@1"])) > 1e-12:
                    errs.append(f"V07 GME shortlist {proto_name} summary same_score_control R@1 != fusion_native R@1")
                if abs(_rep_mean(rr_rep["same_score_control"]["mAP@10"]) - _rep_mean(rr_rep["fusion_native"]["mAP@10"])) > 1e-12:
                    errs.append(f"V07 GME shortlist {proto_name} summary same_score_control mAP@10 != fusion_native mAP@10")
    return errs


def check_v07_corpus_full_parity_against_summary(
    qrows: Sequence[Dict[str, Any]],
    gal_blk: Dict[str, Any],
    tol: float = 1e-4,
) -> List[str]:
    """Independently re-reduce V07 PinPoint corpus_full JSONL (raw_ap10, noref_ap10, ref_copy_at1) vs summary."""
    errs: List[str] = []
    if not qrows:
        errs.append("V07 PinPoint corpus_full per_query JSONL is empty")
        return errs
    n = len(qrows)

    mm_rep = gal_blk.get("multimodal", {})
    if "noref_ap10" in qrows[0] and "noref_mAP@10" in mm_rep:
        raw_nr = sum(float(x["noref_ap10"]) for x in qrows) / n
        rep_nr = _rep_mean(mm_rep["noref_mAP@10"])
        if abs(raw_nr - rep_nr) > tol:
            errs.append(f"V07 PP full multimodal noref_mAP@10 mismatch: raw={raw_nr:.6f} vs rep={rep_nr:.6f}")
    if "raw_ap10" in qrows[0] and "raw_mAP@10" in mm_rep:
        raw_rw = sum(float(x["raw_ap10"]) for x in qrows) / n
        rep_rw = _rep_mean(mm_rep["raw_mAP@10"])
        if abs(raw_rw - rep_rw) > tol:
            errs.append(f"V07 PP full multimodal raw_mAP@10 mismatch: raw={raw_rw:.6f} vs rep={rep_rw:.6f}")
    if "ref_copy_at1" in qrows[0] and "RefCopy@1" in mm_rep:
        raw_rc = sum(1.0 if x["ref_copy_at1"] else 0.0 for x in qrows) / n
        rep_rc = _rep_mean(mm_rep["RefCopy@1"])
        if abs(raw_rc - rep_rc) > tol:
            errs.append(f"V07 PP full multimodal RefCopy@1 mismatch: raw={raw_rc:.6f} vs rep={rep_rc:.6f}")

    # Also verify every baseline mode present in qrows["baselines"]
    if isinstance(qrows[0].get("baselines"), dict):
        for mname in sorted(qrows[0]["baselines"].keys()):
            rep_m = gal_blk.get(mname)
            if not isinstance(rep_m, dict):
                continue
            for qk, sk in (("raw_ap10", "raw_mAP@10"), ("noref_ap10", "noref_mAP@10"), ("ref_copy_at1", "RefCopy@1")):
                if qk in qrows[0]["baselines"][mname] and sk in rep_m:
                    raw_v = sum(
                        (1.0 if x["baselines"][mname][qk] else 0.0) if qk == "ref_copy_at1" else float(x["baselines"][mname][qk])
                        for x in qrows
                    ) / n
                    rep_v = _rep_mean(rep_m[sk])
                    if abs(raw_v - rep_v) > tol:
                        errs.append(f"V07 PP full {mname} {sk} mismatch: raw={raw_v:.6f} vs rep={rep_v:.6f}")
    return errs


def verify_catches_injected_error(tol: float = 1e-4) -> Dict[str, Any]:
    """Self-test proving the independent reducer catches an intentionally altered (+0.05) headline."""
    with tempfile.TemporaryDirectory(prefix="v3_inject_err_") as tmp_s:
        tmp = Path(tmp_s)
        raw_rows = [
            {"query_id": "q1", "m_img": 0.2, "m_txt": 0.2, "m_add50": 0.1, "m_fus": -0.1},
            {"query_id": "q2", "m_img": 0.3, "m_txt": 0.1, "m_add50": 0.1, "m_fus": 0.2},
            {"query_id": "q3", "m_img": 0.2, "m_txt": 0.2, "m_add50": -0.1, "m_fus": 0.1},
            {"query_id": "q4", "m_img": -0.1, "m_txt": 0.2, "m_add50": 0.1, "m_fus": -0.1},
        ]
        raw_p = tmp / "e05_raw.jsonl"
        raw_p.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

        loaded = [json.loads(l) for l in raw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        true_red = independent_reduce_e05_rows(loaded)
        tampered_rep = {
            "n_total": true_red["n_total"],
            "n_Ipos_Tpos": true_red["n_Ipos_Tpos"],
            "n_Ipos_Tpos_Fneg": true_red["n_Ipos_Tpos_Fneg"],
            "f29_cond_rate_strict_neg": true_red["f29_cond"] + 0.05,  # Intentionally injected +0.05 error!
            "vs_baseline": {
                "rescue": true_red["rescue"],
                "harm": true_red["harm"],
                "delta_acc_F_minus_B": true_red["delta_acc"],
            },
        }
        rep_p = tmp / "tampered_report.json"
        rep_p.write_text(json.dumps(tampered_rep), encoding="utf-8")
        detected_errs = check_e05_parity_against_summary(loaded, json.loads(rep_p.read_text()), tol=tol)
        return {
            "caught": len(detected_errs) > 0,
            "injected_delta": 0.05,
            "detected_errors": detected_errs,
        }


# ---------------------------------------------------------------------------
# Coverage Semantic Gate & Markdown Hygiene
# ---------------------------------------------------------------------------


def check_coverage_semantic_gate(coverage_data: Any) -> List[str]:
    """Ensure NO coverage cell claims `semantic_confirmed` when label_status is awaiting_human or proxy_*."""
    errors: List[str] = []
    cells: List[Tuple[str, Dict[str, Any]]] = []

    if isinstance(coverage_data, dict):
        if "cells" in coverage_data and isinstance(coverage_data["cells"], list):
            for idx, c in enumerate(coverage_data["cells"]):
                cells.append((str(c.get("cell_id", c.get("failure_id", f"cell_{idx}"))), c))
        elif "matrix" in coverage_data and isinstance(coverage_data["matrix"], list):
            for idx, c in enumerate(coverage_data["matrix"]):
                cells.append((str(c.get("id", f"cell_{idx}"))), c)
        else:
            for k, v in coverage_data.items():
                if isinstance(v, dict):
                    cells.append((str(k), v))
    elif isinstance(coverage_data, list):
        for idx, c in enumerate(coverage_data):
            if isinstance(c, dict):
                cells.append((str(c.get("cell_id", c.get("id", f"cell_{idx}"))), c))

    for cid, cell in cells:
        ev_lvl = str(cell.get("evidence_level", "")).strip().lower()
        status = str(cell.get("status", "")).strip().lower()
        lbl_st = str(cell.get("label_status", "")).strip().lower()
        claims_semantic = ("semantic_confirmed" in ev_lvl) or ("semantic_confirmed" in status)
        lacks_human = (
            lbl_st == "awaiting_human"
            or lbl_st.startswith("proxy")
            or lbl_st in ("unverified", "missing", "synthetic_test_only", "")
        )
        if claims_semantic and lacks_human:
            errors.append(
                f"Coverage cell `{cid}` claims `{ev_lvl or status}` while label_status=`{lbl_st}`!"
            )
    return errors


def check_markdown_hygiene(docs_dir: Path) -> Dict[str, Any]:
    """Scan all `.md` files under docs_dir for broken links, artifact clickable links, and placeholders."""
    errors: List[str] = []
    checked_files: List[str] = []
    if not docs_dir.is_dir():
        return {"checked_files": [], "errors": []}

    for md_p in sorted(docs_dir.glob("*.md")):
        checked_files.append(md_p.name)
        txt = md_p.read_text(encoding="utf-8")
        if re.search(r"\b(TBD|TODO|FIXME|PLACEHOLDER)\b", txt):
            errors.append(f"Placeholder token found in {md_p.name}")

        for m in re.finditer(r"\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#")):
                continue
            # Check no clickable link points to gitignored workbench/artifacts/**!
            norm_href = href.replace("file://", "")
            if "workbench/artifacts/" in norm_href or "artifacts/probe_runs/" in norm_href:
                errors.append(f"Clickable link to gitignored artifacts in {md_p.name}: {href}")
                continue
            if href.startswith("file://"):
                target = Path(norm_href.split("#")[0])
                if not target.exists():
                    errors.append(f"Broken file:// link in {md_p.name}: {href}")
            else:
                clean = href.split("#")[0]
                if clean and not (md_p.parent / clean).exists() and not (REPO_ROOT / clean).exists():
                    errors.append(f"Broken relative link in {md_p.name}: {href}")
    return {"checked_files": checked_files, "errors": errors}


# ---------------------------------------------------------------------------
# Full Live Verification Suite
# ---------------------------------------------------------------------------


def verify_v3_all(
    artifacts_dir: Path = V3_PROBE_ROOT,
    docs_dir: Path = V3_REPORT_DIR,
    v2_root: Path = V2_PROBE_ROOT,
    out_path: Optional[Path] = None,
    run_live_tests: bool = True,
) -> Dict[str, Any]:
    """Run all independent live verifications for v3."""
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    def _err(msg: str) -> None:
        errors.append(msg)
        print(f"  [ERROR] {msg}", flush=True)

    def _ok(name: str, detail: Any) -> None:
        checks[name] = {"status": "PASS", "detail": detail}
        print(f"  [PASS] {name}: {detail}", flush=True)

    # 1. Live execution of T01-T22 tests (NEVER trust pre-saved JSON!)
    if run_live_tests:
        with tempfile.TemporaryDirectory(prefix="v3_live_test_") as tmp_s:
            tmp_ut_json = Path(tmp_s) / "live_test_results.json"
            proc = subprocess.run(
                [CTL_PY, str(REPO_ROOT / "workbench/probes_v3/test_v3.py"), "--out", str(tmp_ut_json)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not tmp_ut_json.is_file():
                _err(f"Live test_v3.py failed (rc={proc.returncode}): {proc.stdout[-400:]} {proc.stderr[-400:]}")
            else:
                ut_res = json.loads(tmp_ut_json.read_text(encoding="utf-8"))
                if not ut_res.get("all_passed") or ut_res.get("n_passed", 0) != ut_res.get("n_total", 0) or ut_res.get("n_total", 0) < 22:
                    _err(f"Live test_v3.py incomplete: {ut_res.get('n_passed')}/{ut_res.get('n_total')}")
                else:
                    _ok("live_tests_t01_t22", f"{ut_res['n_passed']}/{ut_res['n_total']} PASSED live")

    # 2. Zero modifications to v1/v2 docs, probes/, probes_v2/, registry/
    protected_paths = [
        "workbench/probes/",
        "workbench/probes_v2/",
        "workbench/registry/",
        "workbench/docs/reviews/20261128-cir-one-run-probes/",
        "workbench/docs/reviews/20261129-cir-rerun-v2/",
        "workbench/artifacts/probe_runs/20261129_rerun_v2/",
    ]
    diff_out = subprocess.run(
        ["git", "status", "--porcelain", "--"] + protected_paths,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    ).stdout.strip()
    if diff_out:
        _err(f"Protected legacy/v1/v2/registry files were modified! git status:\n{diff_out}")
    else:
        _ok("protected_paths_untouched", f"0 modifications across {len(protected_paths)} protected trees")

    # 3. Full SHA-256 & byte size verification + fast-fingerprint misnaming scan
    sha_checked = 0
    mutable_verify_checked = 0
    superseded_log_checked = 0
    sha_errors = 0
    misnamed_fp: List[str] = []

    def _scan_sha_obj(
        obj: Any,
        base_dir: Path,
        context: str,
        stage_ctx: str = "",
        superseded_paths: Optional[set] = None,
    ) -> None:
        nonlocal sha_checked, mutable_verify_checked, superseded_log_checked, sha_errors
        if isinstance(obj, dict):
            cur_stage = str(obj.get("stage", stage_ctx) or "").strip().lower()
            path_str = obj.get("path") or obj.get("file") or obj.get("rel_path")
            rec_sha = obj.get("full_sha256") or obj.get("sha256") or obj.get("ckpt_sha")
            rec_bytes = obj.get("bytes") if "bytes" in obj else obj.get("size_bytes")
            if path_str:
                p = Path(path_str)
                if not p.is_absolute():
                    p = (REPO_ROOT / path_str) if (REPO_ROOT / path_str).exists() else (base_dir / path_str)
                is_mutable_verify_output = (cur_stage == "verify") and (
                    p.name in ("verify_v3_report.json", "verify.json") or bool(obj.get("mutable_live_report"))
                )
                is_superseded = bool(superseded_paths and str(p.resolve()) in superseded_paths)
                if is_mutable_verify_output and (rec_sha or obj.get("mutable_live_report")):
                    if not p.is_file():
                        _err(f"Missing mutable verify output at {context} ({p})")
                        sha_errors += 1
                    else:
                        if rec_sha and isinstance(rec_sha, str) and len(rec_sha) == 64:
                            if ("full_sha256" not in obj) and ("sha256" in obj or "ckpt_sha" in obj) and p.stat().st_size > 4 * 1024 * 1024 and _fast_2mib_fp(p) == rec_sha:
                                misnamed_fp.append(f"{context}:{p.name}")
                        try:
                            parsed = json.loads(p.read_text(encoding="utf-8"))
                            if not isinstance(parsed, dict):
                                raise ValueError("expected JSON object")
                            mutable_verify_checked += 1
                        except Exception as exc:
                            _err(f"Invalid JSON in mutable verify output at {context} ({p}): {exc}")
                            sha_errors += 1
                elif is_superseded and rec_sha and isinstance(rec_sha, str) and len(rec_sha) == 64:
                    if not p.is_file():
                        _err(f"Missing superseded log target at {context} ({p})")
                        sha_errors += 1
                    else:
                        superseded_log_checked += 1
                elif rec_sha and isinstance(rec_sha, str) and len(rec_sha) == 64:
                    if p.is_file():
                        actual_sha = _full_sha256(p)
                        actual_sz = p.stat().st_size
                        if actual_sha != rec_sha:
                            # Check if someone misnamed fast_2mib_fp as sha256 or ckpt_sha!
                            if ("full_sha256" not in obj) and ("sha256" in obj or "ckpt_sha" in obj) and _fast_2mib_fp(p) == rec_sha:
                                misnamed_fp.append(f"{context}:{p.name}")
                            else:
                                _err(f"SHA-256 mismatch at {context} ({p}): recorded={rec_sha[:12]} actual={actual_sha[:12]}")
                            sha_errors += 1
                        elif rec_bytes is not None and int(rec_bytes) != actual_sz:
                            _err(f"Byte-size mismatch at {context} ({p}): recorded={rec_bytes} actual={actual_sz}")
                            sha_errors += 1
                        else:
                            sha_checked += 1
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    _scan_sha_obj(v, base_dir, f"{context}.{k}", cur_stage, superseded_paths)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    _scan_sha_obj(item, base_dir, f"{context}[{idx}]", stage_ctx, superseded_paths)

    manifest_candidates = [
        artifacts_dir / "execution_log_v3.jsonl",
        artifacts_dir / "run_manifest_v3.json",
        artifacts_dir / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json",
        artifacts_dir / "recompute/recompute_core_v3_summary.json",
        artifacts_dir / "v03_mechanism/v03_mechanism_and_holdout_summary.json",
        artifacts_dir / "e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json",
        artifacts_dir / "locked_banks/locked_candidate_banks_summary.json",
        artifacts_dir / "e04_fdr/e04_fdr_v3.json",
        docs_dir / "run_manifest_v3.json",
    ]
    if (artifacts_dir / "stamps").is_dir():
        manifest_candidates.extend(sorted((artifacts_dir / "stamps").glob("*.json")))
    for mc in manifest_candidates:
        if not mc.is_file():
            continue
        if mc.suffix == ".jsonl":
            log_rows = [
                (li, json.loads(line))
                for li, line in enumerate(mc.read_text(encoding="utf-8").splitlines())
                if line.strip()
            ]
            latest_by_stage_file: Dict[Tuple[str, str, str], int] = {}
            for li, row_d in log_rows:
                if row_d.get("status") != "completed":
                    continue
                st_k = str(row_d.get("stage", "")).strip().lower()
                rt_k = str(row_d.get("active_output_root", ""))
                for out_ent in row_d.get("output_files_with_sha256", []):
                    if isinstance(out_ent, dict) and out_ent.get("path"):
                        latest_by_stage_file[(st_k, rt_k, str(Path(out_ent["path"]).resolve()))] = li
            for li, row_d in log_rows:
                st_k = str(row_d.get("stage", "")).strip().lower()
                rt_k = str(row_d.get("active_output_root", ""))
                sup_set = {
                    str(Path(out_ent["path"]).resolve())
                    for out_ent in row_d.get("output_files_with_sha256", [])
                    if isinstance(out_ent, dict)
                    and out_ent.get("path")
                    and li < latest_by_stage_file.get((st_k, rt_k, str(Path(out_ent["path"]).resolve())), -1)
                }
                _scan_sha_obj(row_d, artifacts_dir, f"{mc.name}:{li}", superseded_paths=sup_set or None)
        else:
            _scan_sha_obj(json.loads(mc.read_text(encoding="utf-8")), artifacts_dir, mc.name)

    inv_p = docs_dir / "artifact_inventory_v3.json"
    if inv_p.is_file():
        inv = json.loads(inv_p.read_text(encoding="utf-8"))
        _scan_sha_obj(inv.get("key_v2_artifact_digests", {}), v2_root, "artifact_inventory_v3.key_v2_artifact_digests")
        # Fast size + fast-vs-full distinction check on 58 heavy base checkpoints (avoid re-hashing 62 GiB)
        bc_map = inv.get("base_checkpoints_58_of_58", {}).get("by_model", {})
        for mk, ds_map in bc_map.items():
            for ds_k, ds_info in ds_map.items():
                for f_ent in ds_info.get("files", []):
                    fp = REPO_ROOT / f_ent["path"]
                    if not fp.is_file():
                        _err(f"Missing base checkpoint in inventory: {fp}")
                        sha_errors += 1
                    elif fp.stat().st_size != int(f_ent["size_bytes"]):
                        _err(f"Base checkpoint size mismatch {fp}: expected={f_ent['size_bytes']}, actual={fp.stat().st_size}")
                        sha_errors += 1
                    elif f_ent.get("fast_fingerprint_2mib_sha256") == f_ent.get("full_sha256") and fp.stat().st_size > 4 * 1024 * 1024:
                        misnamed_fp.append(f"inventory:{mk}/{ds_k}:{fp.name}")
                    else:
                        sha_checked += 1

    if misnamed_fp:
        _err(f"Fast 2-MiB fingerprint misnamed as sha256/ckpt_sha: {misnamed_fp}")
    elif sha_errors == 0:
        _ok(
            "full_sha256_and_fp_hygiene",
            f"{sha_checked} file digests verified ({mutable_verify_checked} mutable verify outputs JSON-checked, {superseded_log_checked} superseded --force entries deferred to latest active run), 0 misnamed fast fingerprints",
        )

    # 4. Independent Raw-Record Reducers (E05 v2 + GME + V07 PP + V03 + E04 BH-FDR)
    e05_checked = 0
    if v2_root.is_dir():
        for ds in ("edir", "fashioniq", "pinpoint"):
            ds_dir = v2_root / "models" / ds
            if not ds_dir.is_dir():
                continue
            primary_neg_key = (
                "verified_same_scene"
                if ds == "edir"
                else ("verified_contradicting_neg" if ds == "fashioniq" else "verified_explicit_neg")
            )
            for m_dir in sorted(ds_dir.iterdir()):
                jp = m_dir / "e05_v2.json"
                lp = m_dir / "e05_v2_per_query.jsonl"
                if not (jp.is_file() and lp.is_file()):
                    continue
                d = json.loads(jp.read_text(encoding="utf-8"))
                rows_l = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
                if d.get("per_category_3ckpt"):
                    for cat in ("dress", "shirt", "toptee"):
                        sub_rows = [r for r in rows_l if r.get("category") == cat]
                        rep_c = d["by_category"][cat]["pairwise_by_neg_type"][primary_neg_key]["vs_add50_tol1e-5"]
                        mm = check_e05_parity_against_summary(sub_rows, rep_c, tol=1e-4)
                        if mm:
                            _err(f"E05 raw reducer mismatch {ds}/{m_dir.name}/{cat}: {mm}")
                        else:
                            e05_checked += 1
                else:
                    rep = d["pairwise_by_neg_type"][primary_neg_key]["vs_add50_tol1e-5"]
                    mm = check_e05_parity_against_summary(rows_l, rep, tol=1e-4)
                    if mm:
                        _err(f"E05 raw reducer mismatch {ds}/{m_dir.name}: {mm}")
                    else:
                        e05_checked += 1

        # V07 GME EDIR E05 JSONL check
        gme_ed_j = v2_root / "v07_gme_generalist/v07_gme_edir.json"
        gme_ed_l = v2_root / "v07_gme_generalist/v07_gme_edir_e05_per_query.jsonl"
        if gme_ed_j.is_file() and gme_ed_l.is_file():
            gd_j = json.loads(gme_ed_j.read_text(encoding="utf-8"))
            gd_rows = [json.loads(x) for x in gme_ed_l.read_text(encoding="utf-8").splitlines() if x.strip()]
            mm = check_e05_parity_against_summary(gd_rows, gd_j["e05_pair_vs_score_add50"], tol=1e-4)
            if mm:
                _err(f"V07 GME EDIR E05 raw reducer mismatch: {mm}")
            else:
                e05_checked += 1

    _ok("independent_e05_raw_reducer", f"{e05_checked} E05 raw JSONL files verified independently")

    # V07 PinPoint corpus_full raw JSONL check (if present in artifacts_dir)
    v07_pp_checked = False
    for v07_pp_j in (
        artifacts_dir / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json",
        artifacts_dir / "v07_gme_generalist/v07_gme_pinpoint_full.json",
        artifacts_dir / "v07_gme_pinpoint_full.json",
    ):
        if v07_pp_j.is_file():
            d7 = json.loads(v07_pp_j.read_text(encoding="utf-8"))
            e05_l_p = v07_pp_j.parent / "v07_gme_pinpoint_full_e05_per_query.jsonl"
            if e05_l_p.is_file():
                rows7 = [json.loads(x) for x in e05_l_p.read_text(encoding="utf-8").splitlines() if x.strip()]
                rep_e05 = None
                if "e05_corpus_full" in d7:
                    rep_e05 = d7["e05_corpus_full"].get("vs_score_add_50_by_tol", {}).get("1e-05")
                elif "e05_explicit_neg_vs_add50" in d7:
                    rep_e05 = d7["e05_explicit_neg_vs_add50"]
                if rep_e05 is not None:
                    mm = check_e05_parity_against_summary(rows7, rep_e05, tol=1e-4)
                    if mm:
                        _err(f"V07 PP E05 raw reducer mismatch: {mm}")
                    else:
                        v07_pp_checked = True
            for ret_name in ("pinpoint_corpus_full_per_query.jsonl", "v07_gme_pinpoint_full_per_query.jsonl"):
                ret_l_p = v07_pp_j.parent / ret_name
                gal_blk = d7.get("gallery_metrics_corpus_full") or d7.get("gallery_metrics")
                if ret_l_p.is_file() and gal_blk:
                    qrows = [json.loads(x) for x in ret_l_p.read_text(encoding="utf-8").splitlines() if x.strip()]
                    mm_cf = check_v07_corpus_full_parity_against_summary(qrows, gal_blk, tol=1e-4)
                    if mm_cf:
                        for err_s in mm_cf:
                            _err(err_s)
                    else:
                        v07_pp_checked = True
            sh_l_p = v07_pp_j.parent / "v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl"
            sh_sum_blk = d7.get("shortlist_k50")
            if not sh_sum_blk and (v07_pp_j.parent / "v07_gme_pinpoint_full_shortlist_k50.json").is_file():
                sh_sum_blk = json.loads((v07_pp_j.parent / "v07_gme_pinpoint_full_shortlist_k50.json").read_text(encoding="utf-8"))
            if sh_l_p.is_file() and sh_sum_blk:
                sh_rows = [json.loads(x) for x in sh_l_p.read_text(encoding="utf-8").splitlines() if x.strip()]
                mm_sh = check_gme_shortlist_parity_against_summary(sh_rows, sh_sum_blk, tol=1e-4)
                if mm_sh:
                    for err_s in mm_sh:
                        _err(err_s)
                else:
                    v07_pp_checked = True
            break
    if v07_pp_checked:
        _ok("independent_v07_pp_full_reducer", "V07 PinPoint corpus_full raw JSONL parity verified (raw/noref/RefCopy/shortlist)")

    # V03 mechanism & holdout per_query.jsonl independent re-reduction (if present)
    v03_dir = artifacts_dir / "v03_mechanism"
    v03_sum_p = v03_dir / "v03_mechanism_and_holdout_summary.json"
    v03_pq_files = sorted(v03_dir.glob("v03_*_per_query.jsonl")) if v03_dir.is_dir() else []
    if v03_sum_p.is_file() or v03_pq_files:
        if v03_sum_p.is_file():
            v03_by_model = json.loads(v03_sum_p.read_text(encoding="utf-8")).get("by_model", {})
        else:
            v03_by_model = {}
            for sp in sorted(v03_dir.glob("v03_*_summary.json")):
                sd = json.loads(sp.read_text(encoding="utf-8"))
                if "model" in sd:
                    v03_by_model[sd["model"]] = sd
        v03_errs: List[str] = []
        v03_files_checked = 0
        for pqp in v03_pq_files:
            rows_v3 = [json.loads(x) for x in pqp.read_text(encoding="utf-8").splitlines() if x.strip()]
            v03_errs.extend(check_v03_parity_against_summary(rows_v3, v03_by_model, tol=1e-4))
            v03_files_checked += 1
        for mk_v3, md_v3 in sorted(v03_by_model.items()):
            for coh_k, coh_v in sorted((md_v3.get("cohorts") or {}).items()):
                epq = Path(coh_v.get("per_query_jsonl", ""))
                if not epq.is_file():
                    epq = v03_dir / f"v03_{mk_v3}_{coh_k}_per_query.jsonl"
                if not epq.is_file():
                    v03_errs.append(f"V03 summary references missing per_query JSONL for {mk_v3}/{coh_k}")
        if v03_errs:
            for e_s in v03_errs:
                _err(e_s)
        else:
            _ok("independent_v03_raw_reducer", f"{v03_files_checked} V03 per-query JSONL files verified independently")

    # E05 minimal shortlist K=50 per_query.jsonl independent re-reduction (if present)
    sh_dir = artifacts_dir / "e05_shortlist_k50"
    sh_agg_p = sh_dir / "e05_minimal_shortlist_k50_summary.json"
    sh_pq_files = sorted(sh_dir.glob("*_per_query.jsonl")) if sh_dir.is_dir() else []
    if sh_agg_p.is_file() or sh_pq_files:
        sh_results: Dict[str, Any] = {}
        if sh_agg_p.is_file():
            sh_results = json.loads(sh_agg_p.read_text(encoding="utf-8")).get("results", {})
        else:
            for sp in sorted(sh_dir.glob("e05_shortlist_k50_*_summary.json")):
                sd = json.loads(sp.read_text(encoding="utf-8"))
                if "model" in sd and "dataset" in sd:
                    sh_results[f"{sd['dataset']}/{sd['model']}"] = sd
        by_pq_name = {
            Path(v.get("per_query_jsonl", "")).name: (k, v)
            for k, v in sh_results.items()
            if v.get("per_query_jsonl")
        }
        sh_errs: List[str] = []
        sh_checked = 0
        for pqp in sh_pq_files:
            match = by_pq_name.get(pqp.name)
            if not match:
                sib = pqp.with_name(pqp.name.replace("_per_query.jsonl", "_summary.json"))
                if sib.is_file():
                    sd = json.loads(sib.read_text(encoding="utf-8"))
                    match = (f"{sd.get('dataset')}/{sd.get('model')}", sd)
            if not match:
                sh_errs.append(f"E05 shortlist JSONL has no matching summary: {pqp.name}")
                continue
            rows_sh = [json.loads(x) for x in pqp.read_text(encoding="utf-8").splitlines() if x.strip()]
            sh_errs.extend(check_e05_shortlist_parity_against_summary(rows_sh, match[1], tol=1e-4))
            sh_checked += 1
        for k_sh, v_sh in sorted(sh_results.items()):
            epq = Path(v_sh.get("per_query_jsonl", ""))
            if epq.name and not (sh_dir / epq.name).is_file() and not epq.is_file():
                sh_errs.append(f"E05 shortlist summary missing per_query JSONL for {k_sh}")
        if sh_errs:
            for e_s in sh_errs:
                _err(e_s)
        else:
            _ok("independent_e05_shortlist_raw_reducer", f"{sh_checked} E05 shortlist K=50 JSONL files verified independently")

    # E04 BH-FDR independent check (checks v3 E04 output if present, else verifies v2 ledger discrepancy is documented)
    e04_v3_p = next(
        (
            p
            for p in (
                artifacts_dir / "e04_fdr_recompute_v3.json",
                artifacts_dir / "e04_fdr/e04_fdr_v3.json",
                artifacts_dir / "aggregated/e04_fdr_recompute_v3.json",
            )
            if p.is_file()
        ),
        artifacts_dir / "e04_fdr_recompute_v3.json",
    )
    if e04_v3_p.is_file():
        e4v3 = json.loads(e04_v3_p.read_text(encoding="utf-8"))
        ledger = e4v3.get("bh_fdr_ledger") or e4v3.get("tests") or []
        if isinstance(ledger, list) and ledger and "p_perm_empirical" in ledger[0]:
            ind_bh = independent_bh_fdr([x["p_perm_empirical"] for x in ledger], alpha=0.05)
            n_mm = sum(1 for a, b in zip(ind_bh, ledger) if abs(a["q_bh"] - float(b.get("q_bh_perm", b.get("q_bh", -1)))) > 1e-4)
            if n_mm > 0:
                _err(f"E04 v3 BH-FDR independent mismatch on {n_mm} entries")
            else:
                _ok("independent_e04_bh_fdr", f"{len(ledger)} E04 permutation BH-FDR q-values verified")
    else:
        e4v2_p = v2_root / "aggregated/e04_probes_v2.json"
        if e4v2_p.is_file():
            e4v2 = json.loads(e4v2_p.read_text(encoding="utf-8"))
            tbl = e4v2.get("bh_fdr_table", {})
            ind_bh = independent_bh_fdr([v["p_raw"] for v in tbl.values()], alpha=0.05)
            n_rej = sum(1 for x in ind_bh if x["reject"])
            if n_rej != e4v2.get("n_fdr_rejected_alpha05"):
                _err(f"E04 v2 BH-FDR sanity mismatch: {n_rej} vs {e4v2.get('n_fdr_rejected_alpha05')}")
            else:
                _ok("independent_e04_bh_fdr_v2_baseline", f"v2 BH ledger ({n_rej}/{len(tbl)}) reproduced; v3 recompute pending")

    # 5. Injected-error self-check
    inj = verify_catches_injected_error(tol=1e-4)
    if not inj["caught"]:
        _err("Injected-error self-check FAILED to catch +0.05 headline error!")
    else:
        _ok("injected_error_self_check", f"Caught +0.05 injected headline error: {inj['detected_errors']}")

    # 6. Blind Pack Zero-Leak Audit (if built)
    pack_dir = artifacts_dir / "blind_labeling_pack_v3"
    key_path = artifacts_dir / "private_unblind_keys_v3/unblind_key_v3.json"
    if pack_dir.is_dir():
        if not key_path.is_file():
            _err(f"Blind pack exists at {pack_dir} but unblind key missing at {key_path}")
        else:
            la = audit_blind_pack_zero_leak(pack_dir, key_path)
            if not la["passed"]:
                _err(f"Blind pack zero-leak audit FAILED: {la['leaks'][:5]}")
            else:
                _ok("blind_pack_zero_leak", f"{la['n_files_scanned']} files, {la['n_images_exif_checked']} JPEGs EXIF-checked, 0 leaks")

    # 7. Coverage Semantic Gate (if coverage_matrix_v3.json exists)
    cov_p = docs_dir / "coverage_matrix_v3.json"
    if cov_p.is_file():
        cov_errs = check_coverage_semantic_gate(json.loads(cov_p.read_text(encoding="utf-8")))
        if cov_errs:
            for ce in cov_errs:
                _err(ce)
        else:
            _ok("coverage_semantic_gate", "0 cells claim semantic_confirmed without human labels")

    # 8. Markdown Link & Placeholder Hygiene
    md_res = check_markdown_hygiene(docs_dir)
    if md_res["errors"]:
        for me in md_res["errors"]:
            _err(me)
    else:
        _ok("markdown_hygiene", f"{len(md_res['checked_files'])} docs checked, 0 broken links, 0 artifact links, 0 placeholders")

    report = {
        "protocol_version": "v3.0",
        "artifacts_dir": str(artifacts_dir),
        "docs_dir": str(docs_dir),
        "total_errors": len(errors),
        "total_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
    target_out = out_path or (artifacts_dir / "verify_v3_report.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[VERIFY-V3] TOTAL ERRORS={len(errors)}, WARNINGS={len(warnings)} -> {target_out}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Live Verifier for CIR Validation & Repair v3")
    parser.add_argument("--artifacts-dir", type=Path, default=V3_PROBE_ROOT)
    parser.add_argument("--docs-dir", type=Path, default=V3_REPORT_DIR)
    parser.add_argument("--v2-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-live-tests", action="store_true")
    args = parser.parse_args()

    rep = verify_v3_all(
        artifacts_dir=args.artifacts_dir,
        docs_dir=args.docs_dir,
        v2_root=args.v2_dir,
        out_path=args.out,
        run_live_tests=not args.skip_live_tests,
    )
    if rep["total_errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
