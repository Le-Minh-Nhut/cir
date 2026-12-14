"""Render master CSV/JSON, subgroup tables, charts, 29 evidence cards, static HTML, and REPORT_FULL29.vi.md."""

from __future__ import annotations

import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from workbench.failure_impact_ranking import (
    ALL_29_FIDS,
    ARTIFACT_ROOT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    LABEL_SOURCE_CODEX,
)
from workbench.failure_impact_ranking.canonical_table import (
    ALL_17_BASE_MODELS,
    MODEL_FAMILIES,
    STRONG_COHORT_MODELS,
    read_jsonl_gz,
)


def _fmt_pct(val: Optional[float], digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    return f"{100.0 * float(val):.{digits}f}%"


def _fmt_ci(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None or hi is None:
        return "NA"
    return f"[{100.0 * lo:.2f}%, {100.0 * hi:.2f}%]"


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def _extract_examples_by_fid(
    canonical_queries: List[Dict[str, Any]],
    qm_rows: List[Dict[str, Any]],
    codex_rec_path: Path,
    pools_path: Path,
    unblinding_path: Path,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Collect up to 2 real hit/miss/uncertain examples per F_id with exact model, protocol, target-role, and hit/miss metadata."""
    q_by_ck = {q["canonical_query_key"]: q for q in canonical_queries}
    qm_by_cq_model = {(r["canonical_query_key"], r["model_id"]): r for r in qm_rows if r["model_id"] != "v07_gme_2b_high256"}
    examples: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        fid: {"present_miss": [], "absent_or_hit": [], "uncertain": []} for fid in ALL_29_FIDS
    }
    if not codex_rec_path.is_file():
        return examples

    pools = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in pools_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    unblind = json.loads(unblinding_path.read_text(encoding="utf-8"))
    crecs = [json.loads(l) for l in codex_rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prefer representative_prob (dense_v2) examples ahead of diagnostic_purposive (sparse_v1)
    crecs.sort(key=lambda r: (0 if pools.get(r["canonical_query_key"], {}).get("sample_design") == "representative_prob" else 1, r["canonical_query_key"]))

    cohort_by_ds = {
        "edir": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
        "pinpoint": ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b"),
        "fashioniq": ("sprc", "qure", "clip4cir"),
    }

    for crec in crecs:
        if crec.get("judge_status") != "assessed":
            continue
        ck = crec["canonical_query_key"]
        q = q_by_ck.get(ck)
        p = pools.get(ck)
        if not q or not p:
            continue
        ub = unblind.get(p["query_id_blind"], {})
        tgt_set = set(ub.get("official_target_ids", []))
        cand_prov = ub.get("candidate_provenance", {})
        ds = q["dataset"]
        cohort = cohort_by_ds.get(ds, ())

        for fid in JUDGE_OBSERVABLE_FIDS:
            if fid == "F19":
                unc_rels = ("ambiguous", "insufficient_visual_evidence")
                tgt_irrel_cids = [t for t in tgt_set if crec["candidates"].get(t, {}).get("relevance") == "irrelevant"]
                nontgt_rel_cids = [cid for cid, ci in crec["candidates"].items() if cid not in tgt_set and ci.get("relevance") == "relevant"]
                ambig_cids = [cid for cid, ci in crec["candidates"].items() if ci.get("relevance") in unc_rels]
                if tgt_irrel_cids or nontgt_rel_cids:
                    st = "present"
                    ev_cid = (nontgt_rel_cids or tgt_irrel_cids)[0]
                    role = "non-target rated relevant" if ev_cid in nontgt_rel_cids else "official target rated irrelevant"
                    ob_ev = crec["candidates"][ev_cid]["observations"].get("F19", {}).get("evidence", "")
                    ev_str = f"Unblinded qrel conflict ({role}). {ob_ev}".strip()
                elif ambig_cids:
                    st = "uncertain"
                    ev_cid = ambig_cids[0]
                    rel_v = crec["candidates"][ev_cid].get("relevance", "ambiguous")
                    ob_ev = crec["candidates"][ev_cid]["observations"].get("F19", {}).get("evidence", "")
                    ev_str = f"Candidate rated {rel_v}. {ob_ev}".strip()
                else:
                    st = "absent"
                    ev_cid = next(iter(crec["candidates"].keys()), "")
                    ev_str = "All judged pool candidates agree with qrels."
                ai_rel = crec["candidates"].get(ev_cid, {}).get("relevance", "NA")
                item = {
                    "dataset": ds,
                    "query_id": q["query_id"],
                    "sample_design": p["sample_design"],
                    "model_id": "query_pool_audit",
                    "protocol_version": q.get("protocol_version", ds),
                    "instruction": q["instruction_text"],
                    "ref_id": q["ref_id"],
                    "ref_image_path": q["ref_image_path"],
                    "candidate_id": ev_cid,
                    "is_official_target": ev_cid in tgt_set,
                    "official_hit_or_miss": "query_level_audit",
                    "ai_relevance": ai_rel,
                    "ai_status": st,
                    "candidate_provenance": cand_prov.get(ev_cid, []),
                    "strong_hit_rate": q["consensus"]["strong_hit_rate"],
                    "evidence": ev_str,
                }
                if st == "present" and len(examples[fid]["present_miss"]) < 2:
                    examples[fid]["present_miss"].append(item)
                elif st == "uncertain" and len(examples[fid]["uncertain"]) < 2:
                    examples[fid]["uncertain"].append(item)
                elif st == "absent" and q["consensus"]["strong_hit_rate"] >= 0.5 and len(examples[fid]["absent_or_hit"]) < 2:
                    examples[fid]["absent_or_hit"].append(item)
            else:
                for mk in cohort:
                    qm = qm_by_cq_model.get((ck, mk))
                    if not qm:
                        continue
                    cid = qm.get("top1_id")
                    if cid not in crec["candidates"]:
                        continue
                    cinfo = crec["candidates"][cid]
                    ob = cinfo["observations"].get(fid)
                    if not ob:
                        continue
                    st = ob.get("status", "not_flagged")
                    is_hit = bool(qm.get("hit_at_1_raw"))
                    item = {
                        "dataset": ds,
                        "query_id": q["query_id"],
                        "sample_design": p["sample_design"],
                        "model_id": mk,
                        "protocol_version": qm.get("protocol_version", ""),
                        "instruction": q["instruction_text"],
                        "ref_id": q["ref_id"],
                        "ref_image_path": q["ref_image_path"],
                        "candidate_id": cid,
                        "is_official_target": cid in tgt_set,
                        "official_hit_or_miss": "hit" if is_hit else "miss",
                        "ai_relevance": cinfo.get("relevance", "NA"),
                        "ai_status": st,
                        "candidate_provenance": cand_prov.get(cid, []),
                        "strong_hit_rate": q["consensus"]["strong_hit_rate"],
                        "evidence": ob.get("evidence", ""),
                    }
                    if st == "present" and (not is_hit) and len(examples[fid]["present_miss"]) < 2:
                        if all(e["query_id"] != q["query_id"] for e in examples[fid]["present_miss"]):
                            examples[fid]["present_miss"].append(item)
                    elif st == "uncertain" and len(examples[fid]["uncertain"]) < 2:
                        if all(e["query_id"] != q["query_id"] for e in examples[fid]["uncertain"]):
                            examples[fid]["uncertain"].append(item)
                    elif st in ("absent", "not_applicable") and is_hit and len(examples[fid]["absent_or_hit"]) < 2:
                        if all(e["query_id"] != q["query_id"] for e in examples[fid]["absent_or_hit"]):
                            examples[fid]["absent_or_hit"].append(item)
    return examples


def _heat_color(pct_val: float, max_val: float, palette: str = "red") -> str:
    t = min(1.0, max(0.0, pct_val / max(max_val, 1e-6)))
    if palette == "red":
        # Light yellow #fef9c3 -> orange #f97316 -> deep red #991b1b
        if t < 0.5:
            u = t * 2.0
            r = int(254 + (249 - 254) * u)
            g = int(249 + (115 - 249) * u)
            b = int(195 + (22 - 195) * u)
        else:
            u = (t - 0.5) * 2.0
            r = int(249 + (153 - 249) * u)
            g = int(115 + (27 - 115) * u)
            b = int(22 + (27 - 22) * u)
    else:
        # Light slate #f8fafc -> blue #2563eb
        r = int(248 + (37 - 248) * t)
        g = int(250 + (99 - 250) * t)
        b = int(252 + (235 - 252) * t)
    return f"rgb({r},{g},{b})"


def _render_charts(
    charts_dir: Path,
    metrics_bundle: Dict[str, Any],
    master_rows: List[Dict[str, Any]],
) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Track 1 Deterministic Full-Corpus Observed Burden + 95% CI (grouped strictly by comparable scope!)
    t1_by_fid = {r["F_id"]: r for r in master_rows if r["track1_det_burden"] is not None}
    if t1_by_fid:
        t1_sum = metrics_bundle["track1_summary"]
        panels = [
            ("Scope A — Common Support (17 models × EDIR & PinPoint Macro)", ["F29", "F03"], "#2563eb"),
            ("Scope B — EDIR-only (17 models, N=1,003)", ["F14"], "#7c3aed"),
            ("Scope C — PinPoint-raw-only (17 models, N=1,337; EDIR=NA_noref)", ["F02"], "#059669"),
            ("Scope D — BLIP-2-only Subset (10 BLIP-2 models × EDIR & PinPoint)", ["F28"], "#d97706"),
        ]
        # Keep only panels whose F_ids exist, sorted within each comparable panel
        active_panels = []
        for hdr, fids, col in panels:
            items = [t1_by_fid[f] for f in fids if f in t1_by_fid]
            items.sort(key=lambda x: float(x["track1_det_burden"]), reverse=True)
            if items:
                active_panels.append((hdr, items, col))
        extra_fids = sorted(set(t1_by_fid.keys()) - {f for _, fids, _ in panels for f in fids})
        if extra_fids:
            active_panels.append(("Other Scope", [t1_by_fid[f] for f in extra_fids], "#475569"))

        w, left_m, right_m, top_m, row_h, hdr_h = 900, 230, 120, 52, 34, 24
        n_rows_tot = sum(len(items) for _, items, _ in active_panels)
        h = top_m + len(active_panels) * (hdr_h + 6) + row_h * n_rows_tot + 38
        all_t1 = [r for _, items, _ in active_panels for r in items]
        max_x = max([100.0 * float(t1_sum[r["F_id"]]["ci_high"] or r["track1_det_burden"]) for r in all_t1] + [40.0])
        scale = (w - left_m - right_m) / max_x
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#fff;font-family:system-ui,sans-serif">',
            f'<text x="16" y="26" font-size="14" font-weight="700" fill="#0f172a">Track 1: Deterministic Observed Burden (Grouped by Comparable Scope — Do Not Compare Across Panels)</text>',
        ]
        for tick in range(0, int(max_x) + 10, 10):
            if tick > max_x:
                break
            tx = left_m + tick * scale
            parts.append(f'<line x1="{tx:.1f}" y1="{top_m}" x2="{tx:.1f}" y2="{h-26}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{tx:.1f}" y="{h-10}" font-size="10" text-anchor="middle" fill="#64748b">{tick}%</text>')

        cur_y = top_m
        for hdr, items, color in active_panels:
            parts.append(f'<rect x="14" y="{cur_y}" width="{w-28}" height="20" rx="3" fill="#f1f5f9"/>')
            parts.append(f'<text x="20" y="{cur_y+14}" font-size="10.5" font-weight="700" fill="#1e293b">{html.escape(hdr)}</text>')
            cur_y += hdr_h
            for r in items:
                val = 100.0 * float(r["track1_det_burden"])
                lo = 100.0 * float(t1_sum[r["F_id"]]["ci_low"] or r["track1_det_burden"])
                hi = 100.0 * float(t1_sum[r["F_id"]]["ci_high"] or r["track1_det_burden"])
                lbl = html.escape(f"{r['F_id']} {r['title']}")
                parts.append(f'<text x="{left_m-8}" y="{cur_y+13}" font-size="11" text-anchor="end" fill="#0f172a">{lbl}</text>')
                parts.append(f'<rect x="{left_m}" y="{cur_y}" width="{max(1.0, val*scale):.1f}" height="18" rx="3" fill="{color}" opacity="0.88"/>')
                x_lo, x_hi = left_m + lo * scale, left_m + hi * scale
                parts.append(f'<line x1="{x_lo:.1f}" y1="{cur_y+9}" x2="{x_hi:.1f}" y2="{cur_y+9}" stroke="#0f172a" stroke-width="1.6"/>')
                parts.append(f'<line x1="{x_lo:.1f}" y1="{cur_y+5}" x2="{x_lo:.1f}" y2="{cur_y+13}" stroke="#0f172a" stroke-width="1.4"/>')
                parts.append(f'<line x1="{x_hi:.1f}" y1="{cur_y+5}" x2="{x_hi:.1f}" y2="{cur_y+13}" stroke="#0f172a" stroke-width="1.4"/>')
                parts.append(f'<text x="{x_hi+6:.1f}" y="{cur_y+13}" font-size="10" fill="#334155">{val:.2f}% [{lo:.1f},{hi:.1f}]</text>')
                cur_y += row_h
            cur_y += 6
        parts.append("</svg>")
        (charts_dir / "observed_burden_ci_deterministic.svg").write_text("\n".join(parts), encoding="utf-8")

    # 2. Track 2 AI Representative HT-Weighted Observed Burden + 95% CI (Model-Retrieval Failures vs Query-Level Annotation Audit F19)
    ai_rep = metrics_bundle.get("ai_rep_summary", {})
    t2_model_items = [
        ai_rep[fid] for fid in JUDGE_OBSERVABLE_FIDS
        if fid != "F19" and fid in ai_rep and ai_rep[fid].get("ht_burden_strict") is not None
    ]
    t2_f19 = ai_rep.get("F19")
    if t2_model_items:
        t2_model_items.sort(key=lambda x: (-float(x["ht_burden_strict"]), x["F_id"]))
        w, left_m, right_m, top_m, row_h = 1000, 175, 225, 76, 30
        extra_f19_h = 56 if (t2_f19 and t2_f19.get("ht_burden_strict") is not None) else 0
        h = top_m + row_h * len(t2_model_items) + extra_f19_h + 40
        max_x = max(
            [100.0 * float(it["ht_burden_inclusive_ci_high"] or it["ht_burden_inclusive"] or 0.0) for it in t2_model_items]
            + ([100.0 * float(t2_f19["ht_burden_inclusive_ci_high"] or t2_f19["ht_burden_inclusive"] or 0.0)] if extra_f19_h else [])
            + [20.0]
        )
        scale = (w - left_m - right_m) / max_x
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#fff;font-family:system-ui,sans-serif">',
            f'<text x="16" y="22" font-size="13.5" font-weight="700" fill="#0f172a">Track 2: Codex 6.1-sol-high HT-Weighted Burden (Uniform Hit@1_raw; F19 Query Audit Separated)</text>',
            f'<rect x="16" y="32" width="12" height="10" fill="#0d9488"/><text x="32" y="41" font-size="10.5" fill="#334155">Strict (95% CI, Clopper-Pearson at 0)</text>',
            f'<rect x="260" y="32" width="12" height="10" fill="#ea580c"/><text x="276" y="41" font-size="10.5" fill="#334155">Explicit Incl (+ uncertain)</text>',
            f'<rect x="445" y="32" width="12" height="10" fill="#f59e0b" opacity="0.45"/><text x="461" y="41" font-size="10.5" fill="#334155">Manski Miss-Upper (+ uncertain + sparse)</text>',
            f'<text x="16" y="62" font-size="10.5" font-weight="700" fill="#1e293b">Part A — 19 Model-Retrieval Failures (unit: query × cohort model × failure slot)</text>',
        ]
        for i, it in enumerate(t2_model_items):
            y = top_m + i * row_h
            vs = 100.0 * float(it["ht_burden_strict"])
            vei = 100.0 * float(it.get("ht_burden_explicit_inclusive") if it.get("ht_burden_explicit_inclusive") is not None else it["ht_burden_strict"])
            vi = 100.0 * float(it["ht_burden_inclusive"])
            lo = 100.0 * float(it["ht_burden_strict_ci_low"] or 0.0)
            hi = 100.0 * float(it["ht_burden_strict_ci_high"] or vs / 100.0)
            slots = it.get("raw_error_and_manifested_slots", 0)
            parts.append(f'<text x="{left_m-8}" y="{y+14}" font-size="10.5" text-anchor="end" fill="#0f172a">{it["F_id"]} (slots={slots})</text>')
            parts.append(f'<rect x="{left_m}" y="{y+10}" width="{max(0.5, vi*scale):.1f}" height="9" rx="2" fill="#f59e0b" opacity="0.45"/>')
            parts.append(f'<rect x="{left_m}" y="{y+10}" width="{max(0.5, vei*scale):.1f}" height="9" rx="2" fill="#ea580c" opacity="0.88"/>')
            parts.append(f'<rect x="{left_m}" y="{y}" width="{max(0.5, vs*scale):.1f}" height="9.5" rx="2" fill="#0d9488"/>')
            x_lo, x_hi = left_m + lo * scale, left_m + hi * scale
            parts.append(f'<line x1="{x_lo:.1f}" y1="{y+4.75}" x2="{x_hi:.1f}" y2="{y+4.75}" stroke="#0f172a" stroke-width="1.3"/>')
            parts.append(f'<text x="{max(x_hi, left_m+vi*scale)+6:.1f}" y="{y+14}" font-size="9.2" fill="#334155">{vs:.2f}% [{lo:.1f},{hi:.1f}] | exp {vei:.2f}% | ub {vi:.2f}%</text>')
        if extra_f19_h and t2_f19 is not None:
            div_y = top_m + len(t2_model_items) * row_h + 8
            parts.append(f'<line x1="16" y1="{div_y}" x2="{w-16}" y2="{div_y}" stroke="#cbd5e1" stroke-dasharray="4,3"/>')
            parts.append(f'<text x="16" y="{div_y+16}" font-size="10.5" font-weight="700" fill="#7c2d12">Part B — Unblinded Annotation Audit (query-level F19; separate unit, not ranked above)</text>')
            y = div_y + 24
            vs = 100.0 * float(t2_f19["ht_burden_strict"])
            vei = 100.0 * float(t2_f19.get("ht_burden_explicit_inclusive") if t2_f19.get("ht_burden_explicit_inclusive") is not None else t2_f19["ht_burden_strict"])
            vi = 100.0 * float(t2_f19["ht_burden_inclusive"])
            lo = 100.0 * float(t2_f19["ht_burden_strict_ci_low"] or 0.0)
            hi = 100.0 * float(t2_f19["ht_burden_strict_ci_high"] or vs / 100.0)
            flagged_q = t2_f19.get("raw_flagged_queries", 0)
            n_q_tot = t2_f19.get("N_assessed", 180)
            parts.append(f'<text x="{left_m-8}" y="{y+14}" font-size="10.5" text-anchor="end" fill="#7c2d12">F19 (queries={flagged_q}/{n_q_tot})</text>')
            parts.append(f'<rect x="{left_m}" y="{y+10}" width="{max(0.5, vi*scale):.1f}" height="9" rx="2" fill="#fb923c" opacity="0.45"/>')
            parts.append(f'<rect x="{left_m}" y="{y+10}" width="{max(0.5, vei*scale):.1f}" height="9" rx="2" fill="#ea580c" opacity="0.88"/>')
            parts.append(f'<rect x="{left_m}" y="{y}" width="{max(0.5, vs*scale):.1f}" height="9.5" rx="2" fill="#9a3412"/>')
            x_lo, x_hi = left_m + lo * scale, left_m + hi * scale
            parts.append(f'<line x1="{x_lo:.1f}" y1="{y+4.75}" x2="{x_hi:.1f}" y2="{y+4.75}" stroke="#0f172a" stroke-width="1.3"/>')
            parts.append(f'<text x="{max(x_hi, left_m+vi*scale)+6:.1f}" y="{y+14}" font-size="9.2" fill="#334155">{vs:.2f}% [{lo:.1f},{hi:.1f}] | exp {vei:.2f}% | ub {vi:.2f}%</text>')
        parts.append("</svg>")
        (charts_dir / "observed_burden_ci_ai_weighted.svg").write_text("\n".join(parts), encoding="utf-8")

    # 3. Model x Failure Heatmap (17 models x 29 failures, NA = hatched gray, NEVER 0!)
    det_cells = metrics_bundle["det_cell_rows"]
    ai_cells = metrics_bundle["ai_per_model_cells"]
    val_map: Dict[tuple, float] = {}
    tmp_det: Dict[tuple, List[float]] = defaultdict(list)
    for r in det_cells:
        if r["dataset"] in ("edir", "pinpoint") and r.get("observed_burden") is not None:
            tmp_det[(r["model_id"], r["F_id"])].append(float(r["observed_burden"]))
    for k, vs in tmp_det.items():
        val_map[k] = float(np.mean(vs))
    tmp_ai: Dict[tuple, List[float]] = defaultdict(list)
    for r in ai_cells:
        if r.get("observed_burden") is not None and "noref" not in str(r.get("protocol_version", "")):
            tmp_ai[(r["model_id"], r["F_id"])].append(float(r["observed_burden"]))
    for k, vs in tmp_ai.items():
        if k not in val_map:
            val_map[k] = float(np.mean(vs))

    models_ord = list(ALL_17_BASE_MODELS)
    cell_w, cell_h, left_m, top_m = 28, 22, 115, 58
    w = left_m + cell_w * len(ALL_29_FIDS) + 30
    h = top_m + cell_h * len(models_ord) + 45
    max_v = max([100.0 * v for v in val_map.values()] + [35.0])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#fff;font-family:system-ui,sans-serif">',
        '<defs><pattern id="naHatch" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#e2e8f0"/><line x1="0" y1="0" x2="0" y2="6" stroke="#94a3b8" stroke-width="1.4"/></pattern></defs>',
        f'<text x="14" y="24" font-size="13.5" font-weight="700" fill="#0f172a">Model × Failure Observed Burden (%) — * = Strong Cohort | Hatched Gray = NA / Not Assessed (Never 0)</text>',
    ]
    for fi, fid in enumerate(ALL_29_FIDS):
        cx = left_m + fi * cell_w + cell_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{top_m-8}" font-size="9" text-anchor="middle" fill="#0f172a">{fid}</text>')
    for mi, mk in enumerate(models_ord):
        cy = top_m + mi * cell_h
        lbl = f"{mk}{'*' if mk in STRONG_COHORT_MODELS else ''}"
        parts.append(f'<text x="{left_m-6}" y="{cy+15}" font-size="10" text-anchor="end" fill="#0f172a">{lbl}</text>')
        for fi, fid in enumerate(ALL_29_FIDS):
            cx = left_m + fi * cell_w
            v = val_map.get((mk, fid))
            if v is None:
                parts.append(f'<rect x="{cx}" y="{cy}" width="{cell_w-1}" height="{cell_h-1}" fill="url(#naHatch)" stroke="#cbd5e1" stroke-width="0.5"/>')
            else:
                pct_v = 100.0 * v
                fill_c = _heat_color(pct_v, max_v, "red")
                txt_c = "#fff" if pct_v > max_v * 0.6 else "#0f172a"
                parts.append(f'<rect x="{cx}" y="{cy}" width="{cell_w-1}" height="{cell_h-1}" fill="{fill_c}" stroke="#fff" stroke-width="0.5"/>')
                parts.append(f'<text x="{cx+cell_w/2:.1f}" y="{cy+14.5}" font-size="8" text-anchor="middle" fill="{txt_c}">{pct_v:.0f}</text>')
    parts.append("</svg>")
    (charts_dir / "model_x_failure_heatmap.svg").write_text("\n".join(parts), encoding="utf-8")

    # 4. Co-occurrence Jaccard Heatmap (SVG)
    co_mat = metrics_bundle.get("cooccur_matrix", {})
    cell_sz, lm, tm = 22, 60, 55
    hw = lm + cell_sz * 29 + 25
    hh = tm + cell_sz * 29 + 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{hw}" height="{hh}" style="background:#fff;font-family:system-ui,sans-serif">',
        '<defs><pattern id="naHatch2" width="5" height="5" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse"><rect width="5" height="5" fill="#f1f5f9"/><line x1="0" y1="0" x2="0" y2="5" stroke="#cbd5e1" stroke-width="1"/></pattern></defs>',
        '<text x="14" y="24" font-size="13" font-weight="700" fill="#0f172a">Slot-Level Failure Co-Occurrence Jaccard (rep180 Cohort Wrong Slots; Hatched = Unresolved/NA)</text>',
    ]
    for i, fid in enumerate(ALL_29_FIDS):
        parts.append(f'<text x="{lm + i*cell_sz + cell_sz/2:.1f}" y="{tm-6}" font-size="8" text-anchor="middle" fill="#334155">{fid}</text>')
        parts.append(f'<text x="{lm-5}" y="{tm + i*cell_sz + 14}" font-size="8" text-anchor="end" fill="#334155">{fid}</text>')
        for j, fjb in enumerate(ALL_29_FIDS):
            cell = co_mat.get(fid, {}).get(fjb, {})
            jv = cell.get("jaccard")
            cx, cy = lm + j * cell_sz, tm + i * cell_sz
            if jv is None:
                parts.append(f'<rect x="{cx}" y="{cy}" width="{cell_sz-1}" height="{cell_sz-1}" fill="url(#naHatch2)"/>')
            else:
                fc = _heat_color(float(jv), 1.0, "blue")
                parts.append(f'<rect x="{cx}" y="{cy}" width="{cell_sz-1}" height="{cell_sz-1}" fill="{fc}"/>')
    parts.append("</svg>")
    (charts_dir / "cooccurrence_jaccard_heatmap.svg").write_text("\n".join(parts), encoding="utf-8")


def render_all_deliverables(
    metrics_bundle: Dict[str, Any],
    rw_payload: Dict[str, Any],
    codex_reconciled_path: Optional[Path] = None,
) -> None:
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    tables_dir = DOCS_ROOT / "tables"
    charts_dir = DOCS_ROOT / "charts"
    cards_dir = DOCS_ROOT / "evidence_cards"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    cards_dir.mkdir(parents=True, exist_ok=True)

    def_cards = {c["F_id"]: c for c in json.loads((ARTIFACT_ROOT / "definition_cards_F01_F29.json").read_text(encoding="utf-8"))["cards"]}
    rw_by_fid = {r["F_id"]: r for r in rw_payload["rows"]}
    sampling_manifest = json.loads((ARTIFACT_ROOT / "sampling_manifest.json").read_text(encoding="utf-8"))
    strong_spec = json.loads((ARTIFACT_ROOT / "strong_cohort_spec.json").read_text(encoding="utf-8"))
    canonical_queries = read_jsonl_gz(ARTIFACT_ROOT / "canonical_queries.jsonl.gz")
    qm_rows = read_jsonl_gz(ARTIFACT_ROOT / "canonical_query_model.jsonl.gz")

    rec_p = codex_reconciled_path or (ARTIFACT_ROOT / "codex_judge/codex_reconciled.jsonl")
    examples_by_fid = _extract_examples_by_fid(
        canonical_queries,
        qm_rows,
        rec_p,
        ARTIFACT_ROOT / "blind_query_pools.jsonl",
        ARTIFACT_ROOT / "unblinding_key.json",
    )

    # Enrich master_rows with related work & caveat fields
    master_rows = metrics_bundle["master_rows"]
    for r in master_rows:
        fid = r["F_id"]
        rw = rw_by_fid[fid]
        r["related_work_short"] = rw["papers_short"]
        r["gap_short"] = rw["supported_gaps"]
        r["feasibility_tier"] = rw["feasibility_tier"]
        r["feasibility_summary"] = rw["feasibility_measured_facts"]
        r["caveat"] = (
            "Exploratory observational co-occurrence (not causal gain); "
            + ("AI-diagnostic sampling CI excludes systematic judge error." if r["label_source"] == LABEL_SOURCE_CODEX else "See track/denominator scope.")
        )

    # 1. Master CSV & JSON
    master_fields = [
        "F_id", "title", "observable_description", "issue_type", "measurement_unit",
        "v4_evidence_status", "primary_track", "rank_status", "rank_band", "scope_summary",
        "N_total", "N_applicable", "N_assessed", "N_known", "N_not_flagged_sparse", "N_uncertain",
        "prevalence_rate", "error_and_manifested_count",
        "observed_burden", "observed_burden_ci_low", "observed_burden_ci_high", "error_share", "p_error_given_manifested",
        "track1_det_burden", "track2_ai_ht_burden_strict", "track2_ai_ht_burden_explicit_inclusive", "track2_ai_ht_burden_inclusive",
        "track2_diag120_in_cohort_rate", "track2_diag120_slot_burden", "track3_specialized_metric",
        "affected_models_count", "evaluated_models_count", "breadth_threshold",
        "breadth_det_gt1pct", "breadth_det_gt0", "breadth_ai_cohort_gt1pct", "breadth_ai_cohort_gt0", "breadth_ai_all6_with_dcnet_gt1pct",
        "affected_datasets", "evaluated_datasets",
        "strong_cohort_persistence", "unique_confirmed_all_others_resolved", "unique_observed_within_assessed", "mean_other_unassessed_failures",
        "label_source", "judge_stability_note", "related_work_short", "gap_short",
        "feasibility_tier", "feasibility_summary", "caveat", "evidence_link",
    ]
    _write_csv(DOCS_ROOT / "failure_impact_ranking.csv", master_rows, master_fields)
    t3_prov = {fid: v.get("evidence_provenance") for fid, v in metrics_bundle.get("track3_evidence", {}).items()}
    (DOCS_ROOT / "failure_impact_ranking.json").write_text(
        json.dumps(
            {
                "n_failures": len(master_rows),
                "rows": master_rows,
                "track2_19_model_failures": metrics_bundle.get("track2_19_table", []),
                "track2_19_overlap_analysis": metrics_bundle.get("track2_19_overlap_analysis", []),
                "track3_evidence_provenance": t3_prov,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1b. Dedicated Track 2 19-Model-Failure Table (includes F02 & F03 on identical 780-slot Hit@1_raw footing; excludes F19!)
    t2_19_rows = metrics_bundle.get("track2_19_table", [])
    if t2_19_rows:
        _write_csv(tables_dir / "track2_19_model_failures.csv", t2_19_rows, list(t2_19_rows[0].keys()))

    # 1b2. Directed Failure Overlap Analysis Table (19 Track 2 Model Failures: Marginal / Shared / Residual / Unique)
    t2_ov_rows = metrics_bundle.get("track2_19_overlap_analysis", [])
    if t2_ov_rows:
        _write_csv(tables_dir / "track2_19_overlap_analysis.csv", t2_ov_rows, list(t2_ov_rows[0].keys()))

    # 1c. Track 3 Evidence Provenance Table
    t3_prov_rows = []
    for fid, t3d in sorted(metrics_bundle.get("track3_evidence", {}).items()):
        pr = t3d.get("evidence_provenance", {})
        t3_prov_rows.append({
            "F_id": fid,
            "evidence_status": t3d.get("evidence_status"),
            "evaluated_models": t3d.get("evaluated_models"),
            "affected_models": t3d.get("affected_models"),
            "N_total": t3d.get("N_total"),
            "effect_value": t3d.get("effect_value"),
            "metric": pr.get("metric"),
            "split": pr.get("split"),
            "protocol": pr.get("protocol"),
            "aggregation": pr.get("aggregation"),
            "source_files": "; ".join(pr.get("source_files", [])),
            "json_paths": "; ".join(pr.get("json_paths", [])),
            "summary_str": t3d.get("summary_str"),
        })
    _write_csv(
        tables_dir / "track3_evidence_provenance.csv",
        t3_prov_rows,
        ["F_id", "evidence_status", "evaluated_models", "affected_models", "N_total", "effect_value", "metric", "split", "protocol", "aggregation", "source_files", "json_paths", "summary_str"],
    )

    # 1d. Per-Failure Pass A/B Agreement Table (including explicit RELEVANCE row separate from 19 model codes)
    prov_sum = (metrics_bundle.get("codex_provenance") or {}).get("summary", {})
    ab_map = prov_sum.get("per_failure_ab_agreement", {})
    if ab_map:
        ab_rows = []
        if prov_sum.get("pass_ab_relevance_pairs"):
            n_rp = int(prov_sum["pass_ab_relevance_pairs"])
            n_ra = int(prov_sum.get("pass_ab_relevance_agree", 0))
            ab_rows.append({
                "F_id": "RELEVANCE_F19_BASIS",
                "n_pairs": n_rp,
                "exact_agreement_rate": prov_sum.get("pass_ab_relevance_agreement_rate"),
                "positive_agreement_rate": None,
                "n_positive_both": None,
                "n_positive_union": None,
                "uncertain_either_rate": None,
                "pass_c_trigger_rate": round((n_rp - n_ra) / n_rp, 4) if n_rp else None,
                "cohens_kappa": prov_sum.get("pass_ab_relevance_cohens_kappa"),
            })
        for fid in JUDGE_OBSERVABLE_FIDS:
            if fid in ab_map:
                ab_rows.append({"F_id": fid, **ab_map[fid]})
        _write_csv(
            tables_dir / "per_failure_ab_agreement.csv",
            ab_rows,
            ["F_id", "n_pairs", "exact_agreement_rate", "positive_agreement_rate", "n_positive_both", "n_positive_union", "uncertain_either_rate", "pass_c_trigger_rate", "cohens_kappa"],
        )

    # 1e. Dense Coverage & Exact Counts Table (all 19 AI model-retrieval failures + F19 query-level audit)
    ai_rep_map = metrics_bundle.get("ai_rep_summary") or {}
    t2_19_by_fid = {r["F_id"]: r for r in metrics_bundle.get("track2_19_table", [])}
    master_by_fid = {r["F_id"]: r for r in master_rows}
    if ai_rep_map:
        cov_rows = []
        for fid in JUDGE_OBSERVABLE_FIDS:
            ar = ai_rep_map.get(fid)
            if not ar:
                continue
            mr_row = master_by_fid.get(fid, {})
            t2_row = t2_19_by_fid.get(fid, {})
            n_ass = int(ar.get("N_assessed", 0))
            n_pres = int(ar.get("n_present_slots", 0))
            n_abs = int(ar.get("n_absent_slots", 0))
            n_unc_all = int(ar.get("n_uncertain_label_slots", 0))
            n_na = int(ar.get("n_not_applicable_slots", 0))
            n_sp = int(ar.get("n_not_flagged_label_slots", ar.get("N_not_flagged_sparse", 0)))
            n_ml = int(ar.get("n_missing_label_slots", ar.get("N_missing_label", 0)))
            n_app_kno = int(ar.get("n_applicable_known_slots", n_pres + n_abs))
            n_miss_tot = n_sp + n_ml
            cov_rate = round((n_ass - n_miss_tot) / n_ass, 4) if n_ass > 0 else None

            def _r4(v):
                return round(float(v), 4) if v is not None else None

            cov_rows.append({
                "F_id": fid,
                "unit_granularity": ar.get("unit_granularity"),
                "annotation_mode": ar.get("annotation_mode"),
                "label_source": ar.get("label_source"),
                "N_queries_rep": 180,
                "N_slots_assessed": n_ass,
                "n_applicable_known": n_app_kno,
                "n_present": n_pres,
                "n_absent": n_abs,
                "n_uncertain_all_slots": n_unc_all,
                "n_uncertain_miss_slots": ar.get("N_uncertain"),
                "n_not_applicable": n_na,
                "n_not_flagged_sparse": n_sp,
                "n_missing_label": n_ml,
                "explicit_label_coverage": cov_rate,
                "prevalence_strict": _r4(ar.get("ht_prevalence_strict")),
                "prevalence_exp_incl": _r4(ar.get("ht_prevalence_explicit_inclusive")),
                "prevalence_upper": _r4(ar.get("ht_prevalence_inclusive")),
                "burden_strict": _r4(ar.get("ht_burden_strict")),
                "burden_ci_low": _r4(ar.get("ht_burden_strict_ci_low")),
                "burden_ci_high": _r4(ar.get("ht_burden_strict_ci_high")),
                "burden_exp_incl": _r4(ar.get("ht_burden_explicit_inclusive")),
                "burden_upper": _r4(ar.get("ht_burden_inclusive")),
                "error_share": _r4(ar.get("ht_error_share")),
                "p_error_given_manifested": _r4(ar.get("ht_p_error_given_manifested")),
                "pp_raw_only_burden": _r4(ar.get("ht_burden_pp_raw_only")),
                "pp_noref_only_burden": _r4(ar.get("ht_burden_pp_noref_only")),
                "pp_noref_3ds_burden": _r4(ar.get("ht_burden_pp_noref")),
                "strong_cohort_persistence": mr_row.get("ai_strong_cohort_persistence") or mr_row.get("strong_cohort_persistence"),
                "breadth_ai_cohort_gt1pct": t2_row.get("breadth_ai_cohort_gt1pct"),
                "breadth_ai_cohort_gt0": t2_row.get("breadth_ai_cohort_gt0"),
            })
        _write_csv(
            tables_dir / "dense_coverage_and_counts.csv",
            cov_rows,
            [
                "F_id", "unit_granularity", "annotation_mode", "label_source",
                "N_queries_rep", "N_slots_assessed", "n_applicable_known",
                "n_present", "n_absent", "n_uncertain_all_slots", "n_uncertain_miss_slots", "n_not_applicable",
                "n_not_flagged_sparse", "n_missing_label", "explicit_label_coverage",
                "prevalence_strict", "prevalence_exp_incl", "prevalence_upper",
                "burden_strict", "burden_ci_low", "burden_ci_high", "burden_exp_incl", "burden_upper",
                "error_share", "p_error_given_manifested",
                "pp_raw_only_burden", "pp_noref_only_burden", "pp_noref_3ds_burden",
                "strong_cohort_persistence", "breadth_ai_cohort_gt1pct", "breadth_ai_cohort_gt0",
            ],
        )

    # 1f. Three-State Comparison Table (state1_published_20cb662 vs state2_logic_fixed_sparse vs current)
    snap_root = ARTIFACT_ROOT / "snapshots"
    s1_p = snap_root / "state1_published_20cb662" / "docs" / "failure_impact_ranking.json"
    s2_p = snap_root / "state2_logic_fixed_sparse" / "docs" / "failure_impact_ranking.json"
    if s1_p.is_file() and s2_p.is_file():
        s1_rows = {r["F_id"]: r for r in json.loads(s1_p.read_text(encoding="utf-8")).get("rows", [])}
        s2_rows = {r["F_id"]: r for r in json.loads(s2_p.read_text(encoding="utf-8")).get("rows", [])}
        s2_t2_p = snap_root / "state2_logic_fixed_sparse" / "docs" / "tables" / "track2_19_model_failures.csv"
        s2_t2_map = (
            {r["F_id"]: r for r in csv.DictReader(s2_t2_p.open("r", encoding="utf-8"))}
            if s2_t2_p.is_file()
            else {}
        )
        # Sum miss-slot N_not_flagged_sparse directly from each snapshot's OWN per_model_metrics.csv
        # over the exact 13 primary Track 2 cohort cells (ensures identical 569-miss-slot unit for F02/F03
        # without ever borrowing State 2 into State 1 or mixing 780-all-slot counts!).
        t2_cohort_cells = {
            ("edir", "edir_test_28645_raw", m) for m in ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b")
        } | {
            ("pinpoint", "pinpoint_corpus_full_raw", m) for m in ("sprc", "conesep", "qure", "clip4cir", "v07_gme_2b")
        } | {
            ("fashioniq", "fashioniq_original_split", m) for m in ("sprc", "qure", "clip4cir")
        }

        def _miss_sparse_from_pm_csv(pm_path: Path) -> Dict[str, int]:
            if not pm_path.is_file():
                return {}
            sums: Dict[str, int] = defaultdict(int)
            seen_cnt: Dict[str, int] = defaultdict(int)
            with pm_path.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("label_source") != LABEL_SOURCE_CODEX:
                        continue
                    key = (row.get("dataset"), row.get("protocol_version"), row.get("model_id"))
                    if key in t2_cohort_cells:
                        fid_k = str(row.get("F_id", ""))
                        val_s = row.get("N_not_flagged_sparse")
                        if val_s not in (None, ""):
                            sums[fid_k] += int(val_s)
                            seen_cnt[fid_k] += 1
            return {k: v for k, v in sums.items() if seen_cnt[k] == len(t2_cohort_cells)}

        s1_miss_sparse_map = _miss_sparse_from_pm_csv(snap_root / "state1_published_20cb662" / "docs" / "tables" / "per_model_metrics.csv")
        s2_miss_sparse_map = _miss_sparse_from_pm_csv(snap_root / "state2_logic_fixed_sparse" / "docs" / "tables" / "per_model_metrics.csv")
        cur_mode = (metrics_bundle.get("codex_provenance") or {}).get("annotation_mode", "sparse_v1")
        cmp_rows = []
        for fid in ALL_29_FIDS:
            r1 = s1_rows.get(fid, {})
            r2 = s2_rows.get(fid, {})
            r3 = master_by_fid.get(fid, {})
            t2_s2 = s2_t2_map.get(fid, {})
            t2_s3 = t2_19_by_fid.get(fid, {})

            def _diff(a, b):
                if a is None or b is None or a == "" or b == "":
                    return None
                return round(float(b) - float(a), 4)

            b1 = r1.get("track2_ai_ht_burden_strict") if r1.get("track2_ai_ht_burden_strict") is not None else r1.get("observed_burden")
            b2 = r2.get("track2_ai_ht_burden_strict") if r2.get("track2_ai_ht_burden_strict") is not None else r2.get("observed_burden")
            b3 = r3.get("track2_ai_ht_burden_strict") if r3.get("track2_ai_ht_burden_strict") is not None else r3.get("observed_burden")
            ar_3 = ai_rep_map.get(fid, {})
            pp_raw_3 = round(float(ar_3["ht_burden_pp_raw_only"]), 4) if ar_3.get("ht_burden_pp_raw_only") is not None else t2_s3.get("ht_burden_pp_raw_only")
            pp_nr_3 = round(float(ar_3["ht_burden_pp_noref_only"]), 4) if ar_3.get("ht_burden_pp_noref_only") is not None else t2_s3.get("ht_burden_pp_noref_only")
            # Uniform 569-miss-slot unit for ALL 19 model failures (including F02/F03 directly from each state's own snapshot!)
            s1_sp_cnt = s1_miss_sparse_map.get(fid) if fid in ("F02", "F03") else r1.get("N_not_flagged_sparse")
            s2_sp_cnt = s2_miss_sparse_map.get(fid) if fid in ("F02", "F03") else r2.get("N_not_flagged_sparse")
            s3_sp_cnt = ar_3.get("N_not_flagged_sparse") if (fid in ("F02", "F03") and ar_3) else r3.get("N_not_flagged_sparse")
            cmp_rows.append({
                "F_id": fid,
                "primary_track": r3.get("primary_track"),
                "state3_mode": cur_mode,
                "s1_burden": b1,
                "s1_inclusive_upper": r1.get("track2_ai_ht_burden_inclusive"),
                "s1_not_flagged_sparse": s1_sp_cnt,
                "s1_rank_band": r1.get("rank_band"),
                "s2_burden": b2,
                "s2_inclusive_upper": r2.get("track2_ai_ht_burden_inclusive"),
                "s2_not_flagged_sparse": s2_sp_cnt,
                "s2_t2_19_rank": t2_s2.get("t2_point_rank_strict"),
                "s3_burden": b3,
                "s3_exp_incl": r3.get("track2_ai_ht_burden_explicit_inclusive"),
                "s3_inclusive_upper": r3.get("track2_ai_ht_burden_inclusive"),
                "s3_not_flagged_sparse": s3_sp_cnt,
                "s3_t2_19_rank": t2_s3.get("t2_point_rank_strict"),
                "delta_code_fix_s2_minus_s1": _diff(b1, b2),
                "delta_dense_s3_minus_s2": _diff(b2, b3),
                "s3_pp_raw_only": pp_raw_3,
                "s3_pp_noref_only": pp_nr_3,
                "delta_protocol_pp_noref_minus_raw": _diff(pp_raw_3, pp_nr_3),
            })
        _write_csv(
            tables_dir / "three_state_comparison.csv",
            cmp_rows,
            [
                "F_id", "primary_track", "state3_mode",
                "s1_burden", "s1_inclusive_upper", "s1_not_flagged_sparse", "s1_rank_band",
                "s2_burden", "s2_inclusive_upper", "s2_not_flagged_sparse", "s2_t2_19_rank",
                "s3_burden", "s3_exp_incl", "s3_inclusive_upper", "s3_not_flagged_sparse", "s3_t2_19_rank",
                "delta_code_fix_s2_minus_s1", "delta_dense_s3_minus_s2",
                "s3_pp_raw_only", "s3_pp_noref_only", "delta_protocol_pp_noref_minus_raw",
            ],
        )

    # 2. Subgroup & Auxiliary CSV Tables (include BOTH deterministic & AI model×dataset cells!)
    det_cells = metrics_bundle["det_cell_rows"]
    ai_cells = metrics_bundle["ai_per_model_cells"]
    all_subgroup_cells = det_cells + ai_cells
    _write_csv(
        tables_dir / "per_model_metrics.csv",
        all_subgroup_cells,
        [
            "dataset", "protocol_version", "model_id", "family", "in_strong_cohort", "F_id",
            "label_source", "N_total", "N_applicable", "N_assessed", "N_known", "N_not_flagged_sparse", "N_uncertain", "N_missing_label", "N_missing_candidate",
            "n_present", "n_absent", "n_not_applicable", "n_applicable_known",
            "coverage", "manifested_count", "prevalence_on_applicable", "prevalence_on_applicable_known",
            "prevalence_explicit_inclusive", "prevalence_inclusive", "prevalence_on_total",
            "error_total", "error_and_manifested_count", "observed_burden", "observed_burden_explicit_inclusive", "observed_burden_inclusive",
            "observed_burden_ci_low", "observed_burden_ci_high", "error_share", "p_error_given_manifested",
            "metric_name", "metric_inside_manifested", "metric_outside_manifested",
        ],
    )

    # Per-dataset aggregate (grouped cleanly by label_source × dataset × protocol_version × F_id)
    ds_agg: List[Dict[str, Any]] = []
    by_ds_f: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_subgroup_cells:
        by_ds_f[(r["label_source"], r["dataset"], r["protocol_version"], r["F_id"])].append(r)
    for (lsrc, ds, proto, fid), grp in sorted(by_ds_f.items()):
        obs_all = [x["observed_burden"] for x in grp if x["observed_burden"] is not None]
        obs_strong = [x["observed_burden"] for x in grp if x["in_strong_cohort"] and x["observed_burden"] is not None]
        obs_non_strong = [x["observed_burden"] for x in grp if not x["in_strong_cohort"] and x["observed_burden"] is not None]
        ds_agg.append({
            "label_source": lsrc,
            "dataset": ds,
            "protocol_version": proto,
            "F_id": fid,
            "n_models": len(grp),
            "mean_observed_burden": round(float(np.mean(obs_all)), 4) if obs_all else None,
            "strong_cohort_burden": round(float(np.mean(obs_strong)), 4) if obs_strong else None,
            "non_strong_burden": round(float(np.mean(obs_non_strong)), 4) if obs_non_strong else None,
        })
    _write_csv(
        tables_dir / "per_dataset_metrics.csv",
        ds_agg,
        ["label_source", "dataset", "protocol_version", "F_id", "n_models", "mean_observed_burden", "strong_cohort_burden", "non_strong_burden"],
    )

    # Per-family & strong-cohort breakdown
    fam_rows: List[Dict[str, Any]] = []
    by_fam_f: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_subgroup_cells:
        by_fam_f[(r["label_source"], r["dataset"], r["protocol_version"], r["family"], r["F_id"])].append(r)
    for (lsrc, ds, proto, fam, fid), grp in sorted(by_fam_f.items()):
        obs_vals = [x["observed_burden"] for x in grp if x["observed_burden"] is not None]
        prev_vals = [x["prevalence_on_applicable"] for x in grp if x["prevalence_on_applicable"] is not None]
        fam_rows.append({
            "label_source": lsrc,
            "dataset": ds,
            "protocol_version": proto,
            "family": fam,
            "F_id": fid,
            "n_models": len(grp),
            "mean_observed_burden": round(float(np.mean(obs_vals)), 4) if obs_vals else None,
            "mean_prevalence": round(float(np.mean(prev_vals)), 4) if prev_vals else None,
        })
    _write_csv(
        tables_dir / "per_family_and_strong_cohort.csv",
        fam_rows,
        ["label_source", "dataset", "protocol_version", "family", "F_id", "n_models", "mean_observed_burden", "mean_prevalence"],
    )

    # Co-occurrence (Slot-level primary + Query-pool separate) & unique_observed_within_assessed
    co_rows: List[Dict[str, Any]] = []
    co_mat = metrics_bundle.get("cooccur_matrix", {})
    for fa in ALL_29_FIDS:
        for fb in ALL_29_FIDS:
            c = co_mat.get(fa, {}).get(fb, {})
            co_rows.append({
                "unit": c.get("unit", "rep180_cohort_wrong_slot"),
                "weighting": c.get("weighting", "unweighted_and_ht_macro"),
                "F_a": fa,
                "F_b": fb,
                "n_both_assessed": c.get("n_both_assessed"),
                "n_cooccur": c.get("n_cooccur"),
                "n_either_pos": c.get("n_either_pos"),
                "n_unresolved_or_na": c.get("n_unresolved_or_na"),
                "jaccard": c.get("jaccard"),
                "weighted_jaccard": c.get("weighted_jaccard"),
                "n_both_applicable": c.get("n_both_applicable"),
                "jaccard_common_applicable": c.get("jaccard_common_applicable"),
                "weighted_jaccard_common_applicable": c.get("weighted_jaccard_common_applicable"),
            })
    _write_csv(
        tables_dir / "cooccurrence_matrix.csv",
        co_rows,
        [
            "unit", "weighting", "F_a", "F_b",
            "n_both_assessed", "n_cooccur", "n_either_pos", "n_unresolved_or_na",
            "jaccard", "weighted_jaccard",
            "n_both_applicable", "jaccard_common_applicable", "weighted_jaccard_common_applicable",
        ],
    )

    co_qp_rows = metrics_bundle.get("cooccur_query_pool_rows", [])
    if co_qp_rows:
        _write_csv(
            tables_dir / "cooccurrence_query_pool.csv",
            co_qp_rows,
            ["sample_design", "unit", "F_a", "F_b", "n_both_assessed", "n_cooccur", "n_either_pos", "n_unresolved_or_na", "jaccard"],
        )

    uniq_rows = [metrics_bundle["unique_within_assessed"][fid] for fid in ALL_29_FIDS if fid in metrics_bundle.get("unique_within_assessed", {})]
    _write_csv(
        tables_dir / "unique_observed_within_assessed.csv",
        uniq_rows,
        ["F_id", "unit", "n_positive_slots", "n_present_in_300", "unique_confirmed_all_others_resolved", "unique_observed_within_assessed", "mean_other_unassessed_failures"],
    )

    # Official vs AI diagnostic
    ov_rows = []
    for k, v in metrics_bundle.get("official_vs_ai_summary", {}).items():
        ov_rows.append({"sample_design": k, **v})
    _write_csv(
        tables_dir / "official_vs_ai_diagnostic.csv",
        ov_rows,
        [
            "sample_design", "n_queries_assessed", "official_targets_judged_in_pool",
            "official_targets_rated_irrelevant_count", "official_targets_rated_irrelevant_rate",
            "official_targets_rated_ambiguous_count", "non_target_pool_candidates_judged",
            "non_target_pool_candidates_rated_relevant_count", "non_target_pool_candidates_rated_relevant_rate",
            "queries_flagged_multiple_valid", "queries_flagged_annotation_ambiguity", "scope_note",
        ],
    )

    # Sensitivity & bounds table
    sens_rows: List[Dict[str, Any]] = []
    t1_sum = metrics_bundle["track1_summary"]
    t2_rep = metrics_bundle["ai_rep_summary"]
    for fid in ALL_29_FIDS:
        t1 = t1_sum.get(fid)
        t2 = t2_rep.get(fid)
        if t1 or t2:
            sens_rows.append({
                "F_id": fid,
                "t1_macro_ds_fam": round(t1["score"], 4) if t1 and t1["score"] is not None else None,
                "t1_equal_model": round(t1["equal_model_mean"], 4) if t1 and t1["equal_model_mean"] is not None else None,
                "t1_strong_cohort": round(t1["strong_cohort_mean"], 4) if t1 and t1["strong_cohort_mean"] is not None else None,
                "t2_ai_stable_only": round(t2["ht_burden_stable_only"], 4) if t2 and t2["ht_burden_stable_only"] is not None else None,
                "t2_ai_strict": round(t2["ht_burden_strict"], 4) if t2 and t2["ht_burden_strict"] is not None else None,
                "t2_ai_explicit_inclusive": round(t2["ht_burden_explicit_inclusive"], 4) if t2 and t2.get("ht_burden_explicit_inclusive") is not None else None,
                "t2_ai_inclusive": round(t2["ht_burden_inclusive"], 4) if t2 and t2["ht_burden_inclusive"] is not None else None,
                "t2_ai_pop_weighted": round(t2["ht_burden_pop_weighted"], 4) if t2 and t2.get("ht_burden_pop_weighted") is not None else None,
                "t2_ai_pp_raw_only": round(t2["ht_burden_pp_raw_only"], 4) if t2 and t2.get("ht_burden_pp_raw_only") is not None else None,
                "t2_ai_pp_noref_only": round(t2["ht_burden_pp_noref_only"], 4) if t2 and t2.get("ht_burden_pp_noref_only") is not None else None,
                "t2_ai_pp_noref": round(t2["ht_burden_pp_noref"], 4) if t2 and t2.get("ht_burden_pp_noref") is not None else None,
                "t2_ai_fiq_hit10": round(t2["ht_burden_fiq_hit10"], 4) if t2 and t2.get("ht_burden_fiq_hit10") is not None else None,
                "t2_rank_strict": metrics_bundle["track2_bands_strict"].get(fid, {}).get("point_rank") if t2 and (t2.get("ht_burden_strict") or 0.0) > 0 else None,
                "t2_rank_sampling_band": metrics_bundle["track2_bands_strict"].get(fid, {}).get("rank_band"),
                "t2_rank_exp_incl": metrics_bundle.get("track2_bands_exp_inc", {}).get(fid, {}).get("point_rank") if t2 and (t2.get("ht_burden_explicit_inclusive") or 0.0) > 0 else None,
                "t2_rank_ident_band": metrics_bundle.get("track2_bands_ident", {}).get(fid, {}).get("rank_band"),
            })
    _write_csv(
        tables_dir / "sensitivity_and_bounds.csv",
        sens_rows,
        [
            "F_id", "t1_macro_ds_fam", "t1_equal_model", "t1_strong_cohort",
            "t2_ai_stable_only", "t2_ai_strict", "t2_ai_explicit_inclusive", "t2_ai_inclusive",
            "t2_ai_pop_weighted", "t2_ai_pp_raw_only", "t2_ai_pp_noref_only", "t2_ai_pp_noref", "t2_ai_fiq_hit10",
            "t2_rank_strict", "t2_rank_sampling_band", "t2_rank_exp_incl", "t2_rank_ident_band",
        ],
    )

    # 3. Charts
    _render_charts(charts_dir, metrics_bundle, master_rows)

    # 4. 29 Evidence Cards (F01..F29)
    for r in master_rows:
        fid = r["F_id"]
        card = def_cards[fid]
        rw = rw_by_fid[fid]
        exs = examples_by_fid[fid]
        ar_card = ai_rep_map.get(fid)
        if r["primary_track"] == "track_2_ai_representative_weighted" and ar_card and fid != "F19":
            n_app_detail = f"`{r['N_applicable']}` (`n_applicable_known={ar_card.get('n_applicable_known_slots', 0)}`, `n_not_applicable={ar_card.get('n_not_applicable_slots', 0)}`)"
        else:
            n_app_detail = f"`{r['N_applicable']}`"
        aff_m_disp = r["affected_models_count"] if r["affected_models_count"] is not None else "NA"
        eval_m_disp = r["evaluated_models_count"] if r["evaluated_models_count"] is not None else "NA"
        lines = [
            f"# {fid}: {r['title']}",
            "",
            f"- **Trạng thái v4:** `{r['v4_evidence_status']}` | **Track xếp hạng chính:** `{r['primary_track']}` | **Rank / Status:** `{r['rank_status']}`",
            f"- **Loại vấn đề & Đơn vị đo:** `{r['issue_type']}` / `{r['measurement_unit']}`",
            f"- **Nguồn nhãn:** `{r['label_source']}` (`human_verified=false` với nhãn AI)",
            "",
            "## 1. Định nghĩa quan sát được",
            f"- **Biểu hiện quan sát:** {card['observable_description']}",
            f"- **Giả thuyết cơ chế (CHƯA kiểm chứng, không dùng làm nhãn):** {card['mechanism_hypothesis_unverified']}",
            f"- **Điều kiện áp dụng:** {card['applicability_rule']}",
            "",
            "## 2. Số liệu đo đạc & Độ bất định",
            f"- `N_total`: `{r['N_total']}` | `N_applicable`: {n_app_detail} | `N_assessed`: `{r['N_assessed']}` | `N_known`: `{r['N_known']}` | `N_not_flagged_sparse`: `{r['N_not_flagged_sparse']}` | `N_uncertain`: `{r['N_uncertain']}`",
            f"- **Tỷ lệ phổ biến (trên mẫu số tương ứng):** `{_fmt_pct(r['prevalence_rate'])}`",
            f"- **Observed Burden & 95% CI:** `{_fmt_pct(r['observed_burden'])}` `{_fmt_ci(r['observed_burden_ci_low'], r['observed_burden_ci_high'])}` *(đồng xuất hiện sai & biểu hiện, KHÔNG phải mức thu hồi nhân quả)*",
            f"- **Tỷ lệ trên tổng ca sai (`error_share`):** `{_fmt_pct(r['error_share'])}` (`n_err_and_man = {r['error_and_manifested_count'] if r['error_and_manifested_count'] is not None else 'NA'}`)",
            f"- **Độ rộng:** `{aff_m_disp}/{eval_m_disp}` models | Datasets: `{r['evaluated_datasets']}`",
            f"- **Độ dai dẳng ở cohort mạnh:** {r['strong_cohort_persistence']}",
            f"- **Chồng lấp:** `unique_observed_within_assessed = {r['unique_observed_within_assessed'] if r['unique_observed_within_assessed'] is not None else 'NA'}` (TB `{r['mean_other_unassessed_failures'] if r['mean_other_unassessed_failures'] is not None else 'NA'}` failure khác chưa được đánh giá cùng trên ca đó)",
            f"- **Track 1 (Deterministic full-corpus):** `{_fmt_pct(r['track1_det_burden'])}` | **Track 2 AI HT (strict / exp-incl / miss-upper):** `{_fmt_pct(r['track2_ai_ht_burden_strict'])}` / `{_fmt_pct(r.get('track2_ai_ht_burden_explicit_inclusive'))}` / `{_fmt_pct(r['track2_ai_ht_burden_inclusive'])}` | **Diag-120 in-cohort:** `{_fmt_pct(r['track2_diag120_in_cohort_rate'])}`",
            f"- **Track 3 (Controlled cohort / non-binary):** {r['track3_specialized_metric'] or 'NA'}",
            "",
            "## 3. Ví dụ thực tế từ dữ liệu & Kiểm định Codex 6.1-sol-high",
        ]
        if any(exs.values()):
            for grp_label, grp_key in (("Ca mắc biểu hiện / sai", "present_miss"), ("Ca đúng / không mắc", "absent_or_hit"), ("Ca không chắc chắn (uncertain)", "uncertain")):
                if exs[grp_key]:
                    lines.append(f"### {grp_label}")
                    for ex in exs[grp_key]:
                        lines.append(
                            f"- **[{ex['dataset']}:{ex['query_id']}]** (`{ex['sample_design']}`, model=`{ex['model_id']}`, protocol=`{ex['protocol_version']}`, "
                            f"official=`{ex['official_hit_or_miss']}`, is_target=`{ex['is_official_target']}`, ai_rel=`{ex['ai_relevance']}`, ai_status=`{ex['ai_status']}`): "
                            f"\"{ex['instruction']}\" | Ref: `{ex['ref_id']}` (`{ex['ref_image_path']}`) | Cand: `{ex['candidate_id']}` ({', '.join(ex['candidate_provenance'])}) — *Codex evidence:* {ex['evidence']}"
                        )
        else:
            lines.append("- *Không có ví dụ gắn nhãn trực tiếp ở mức từng ảnh từ Codex cho mục này (controller-only hoặc 0 ca phát hiện trong mẫu).*")

        lines.extend([
            "",
            "## 4. Công trình liên quan, Khoảng trống & Tính khả thi trên `ai-home`",
            f"- **Ngày tra cứu:** `{rw['access_date']}` | **Mức độ xử lý của nghiên cứu trước:** `{rw['addresses_phenomenon_directly_or_aggregate_only']}`",
        ])
        for p in rw["papers"]:
            lines.append(f"  - [{p['title']} ({p['year']}, {p['venue']})]({p['url']}) — *Phạm vi đọc:* {p['scope_read']}")
        lines.extend([
            f"- **Khoảng trống được nguồn hỗ trợ:** {rw['supported_gaps']}",
            f"- **Giả thuyết cần kiểm chứng thêm:** {rw['unverified_hypotheses_to_check']}",
            f"- **Mức trùng lặp với nghiên cứu trước:** {rw['overlap_with_prior_work']}",
            f"- **Tính khả thi (`{rw['feasibility_tier']}`):**",
            f"  - *Số đo thực tế hiện có:* {rw['feasibility_measured_facts']}",
            f"  - *Ước lượng & rủi ro:* {rw['feasibility_estimates_and_risks']}",
            "",
            "## 5. Giới hạn & Lưu ý",
            f"- {r['caveat']}",
        ])
        (cards_dir / f"{fid}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. Static Interactive HTML Dashboard
    _render_static_html(DOCS_ROOT / "index.html", master_rows, all_subgroup_cells, co_rows, uniq_rows, rw_payload["rows"], strong_spec, sampling_manifest, metrics_bundle)

    # 6. Comprehensive Vietnamese Report
    _render_report_vi(DOCS_ROOT / "REPORT_FULL29.vi.md", master_rows, metrics_bundle, rw_payload["rows"], strong_spec, sampling_manifest)


def _render_static_html(
    html_path: Path,
    master_rows: List[Dict[str, Any]],
    det_cells: List[Dict[str, Any]],
    co_rows: List[Dict[str, Any]],
    uniq_rows: List[Dict[str, Any]],
    rw_rows: List[Dict[str, Any]],
    strong_spec: Dict[str, Any],
    sampling_manifest: Dict[str, Any],
    metrics_bundle: Dict[str, Any],
) -> None:
    cards_md = {
        fid: (DOCS_ROOT / "evidence_cards" / f"{fid}.md").read_text(encoding="utf-8")
        for fid in ALL_29_FIDS
    }
    embedded = {
        "master": master_rows,
        "track2_19": metrics_bundle.get("track2_19_table", []),
        "track2_19_overlap": metrics_bundle.get("track2_19_overlap_analysis", []),
        "det_cells": det_cells,
        "cooccur": co_rows,
        "unique": uniq_rows,
        "related_work": rw_rows,
        "cards_md": cards_md,
        "codex_provenance": metrics_bundle.get("codex_provenance", {}),
        "official_vs_ai": metrics_bundle.get("official_vs_ai_summary", {}),
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CIR Full-29 Failure Impact Ranking (20261209)</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --accent:#2563eb; --teal:#0d9488; --amber:#d97706; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:18px; line-height:1.45; }}
  .wrap {{ max-width:1480px; margin:0 auto; }}
  header {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin-bottom:14px; }}
  h1 {{ margin:0 0 6px 0; font-size:1.35rem; }}
  .meta {{ color:var(--muted); font-size:0.86rem; display:flex; flex-wrap:wrap; gap:14px; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }}
  .tab-btn {{ border:1px solid var(--line); background:var(--card); padding:8px 13px; border-radius:8px; cursor:pointer; font-weight:600; font-size:0.86rem; }}
  .tab-btn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .panel {{ display:none; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }}
  .panel.active {{ display:block; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px; align-items:center; }}
  select, input {{ padding:6px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:0.85rem; }}
  button.export-btn {{ padding:6px 11px; border:1px solid var(--teal); background:var(--teal); color:#fff; border-radius:6px; cursor:pointer; font-size:0.82rem; font-weight:600; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.81rem; }}
  th, td {{ border-bottom:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; position:sticky; top:0; cursor:pointer; user-select:none; white-space:nowrap; }}
  th:hover {{ background:#e2e8f0; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:0.74rem; font-weight:600; }}
  .b-confirmed {{ background:#dcfce7; color:#166534; }}
  .b-qualified {{ background:#fef3c7; color:#92400e; }}
  .b-weakened {{ background:#fee2e2; color:#991b1b; }}
  .b-undetermined {{ background:#e2e8f0; color:#334155; }}
  .b-track1 {{ background:#dbeafe; color:#1e40af; }}
  .b-track2 {{ background:#ccfbf1; color:#115e59; }}
  .b-track3 {{ background:#f3e8ff; color:#6b21a8; }}
  .scroll-x {{ overflow-x:auto; max-height:74vh; }}
  .charts-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(480px, 1fr)); gap:16px; }}
  .chart-card {{ border:1px solid var(--line); border-radius:8px; padding:10px; background:#fff; }}
  .chart-card img {{ width:100%; height:auto; }}
  .modal-bg {{ display:none; position:fixed; inset:0; background:rgba(15,23,42,0.55); z-index:999; align-items:center; justify-content:center; }}
  .modal-bg.open {{ display:flex; }}
  .modal {{ background:#fff; max-width:900px; width:92vw; max-height:85vh; overflow:auto; border-radius:10px; padding:20px; box-shadow:0 20px 50px rgba(0,0,0,0.3); }}
  pre {{ white-space:pre-wrap; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.82rem; background:#f8fafc; padding:12px; border-radius:8px; border:1px solid var(--line); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>CIR Full-29 Failure Impact Ranking &amp; Diagnostic Dashboard (<code>20261209_failure_impact_ranking</code>)</h1>
    <div class="meta">
      <span><strong>Phạm vi:</strong> Đầy đủ 29 mục <code>F01–F29</code> (không rút gọn, không tự chọn đề tài)</span>
      <span><strong>Dữ liệu:</strong> EDIR (1,003 / 28,645), PinPoint (1,337 / 109,598), FashionIQ (6,016 val)</span>
      <span><strong>Mô hình:</strong> 17 models (16 specialists + GME-2B) · Strong Cohort: <code>{", ".join(strong_spec["strong_cohort_models"])}</code></span>
      <span><strong>AI Judge:</strong> <code>codex 6.1-sol-high</code> (<code>n={sampling_manifest["total_unique_queries"]}</code>: 180 representative + 120 diagnostic; <code>human_verified=false</code>)</span>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">1. Tổng quan 29 Failure</button>
    <button class="tab-btn" onclick="showTab('t2_19', this)">1b. Track 2 (19 mã Model)</button>
    <button class="tab-btn" onclick="showTab('fullcols', this)">2. Đầy đủ 6 tiêu chí &amp; Bounds</button>
    <button class="tab-btn" onclick="showTab('subgroups', this)">3. Chi tiết Dataset / Model / Family</button>
    <button class="tab-btn" onclick="showTab('cooccur', this)">4. Chồng lấp &amp; Co-occurrence</button>
    <button class="tab-btn" onclick="showTab('charts', this)">5. Biểu đồ &amp; Heatmap (NA != 0)</button>
    <button class="tab-btn" onclick="showTab('rw', this)">6. Related Work &amp; Khả thi (29 mục)</button>
  </div>

  <div id="tab-overview" class="panel active">
    <div class="controls">
      <input id="q-search" type="text" placeholder="Tìm F_id, tên, mô tả..." oninput="renderTables()">
      <select id="f-track" onchange="renderTables()">
        <option value="">Tất cả Tracks (3 tracks)</option>
        <option value="track_1_deterministic_full_corpus">Track 1: Deterministic Full-Corpus</option>
        <option value="track_2_ai_representative_weighted">Track 2: AI Representative Weighted</option>
        <option value="track_3_specialized_or_nonbinary">Track 3: Specialized / Non-binary</option>
      </select>
      <select id="f-v4" onchange="renderTables()">
        <option value="">Tất cả v4 status</option>
        <option value="confirmed_in_scope">confirmed_in_scope</option>
        <option value="qualified">qualified</option>
        <option value="qualified_domain_pair_tested">qualified_domain_pair_tested</option>
        <option value="weakened">weakened</option>
        <option value="undetermined">undetermined</option>
      </select>
      <select id="f-feas" onchange="renderTables()">
        <option value="">Tất cả mức khả thi</option>
        <option value="high">high</option>
        <option value="medium">medium</option>
        <option value="low">low</option>
      </select>
      <select id="f-src" onchange="renderTables()">
        <option value="">Tất cả nguồn nhãn</option>
        <option value="deterministic_benchmark_output">deterministic_benchmark_output</option>
        <option value="ai_codex_6_1_sol_high">ai_codex_6_1_sol_high</option>
        <option value="v4_controlled_cohort">v4_controlled_cohort / other</option>
      </select>
      <button class="export-btn" onclick="exportCSV()">Xuất CSV (29 dòng)</button>
      <button class="export-btn" onclick="exportJSON()">Xuất JSON (29 dòng)</button>
    </div>
    <div id="overview-count" style="font-size:0.83rem;color:var(--muted);margin-bottom:6px;"></div>
    <div class="scroll-x">
      <table id="tbl-overview">
        <thead>
          <tr>
            <th onclick="sortMaster('F_id')">F_id</th>
            <th onclick="sortMaster('title')">Tên Failure</th>
            <th onclick="sortMaster('primary_track')">Track</th>
            <th onclick="sortMaster('rank_status')">Rank / Status</th>
            <th onclick="sortMaster('v4_evidence_status')">v4 Status</th>
            <th class="num" onclick="sortMaster('prevalence_rate')">Phổ biến</th>
            <th class="num" onclick="sortMaster('observed_burden')">Observed Burden (CI)</th>
            <th class="num" onclick="sortMaster('error_share')">% Ca sai</th>
            <th onclick="sortMaster('strong_cohort_persistence')">Dai dẳng (Cohort mạnh)</th>
            <th onclick="sortMaster('affected_models_count')">Độ rộng (Models / DS)</th>
            <th onclick="sortMaster('feasibility_tier')">Khả thi</th>
            <th>Evidence Card</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-t2_19" class="panel">
    <p style="font-size:0.86rem;color:var(--muted);">Bảng so sánh chung đúng 19 model-retrieval failures trên cùng cohort Track 2 (<code>Hit@1_raw</code>, 780 slots), bao gồm cả <code>F02</code> và <code>F03</code> để so sánh ngang hàng; tách riêng <code>F19</code> (query-level annotation audit). Không dùng cận trên thiếu nhãn để xếp thứ tự ưu tiên.</p>
    <div class="scroll-x">
      <table id="tbl-t2-19">
        <thead>
          <tr>
            <th>F_id</th><th>Tên</th><th>Strict Rank (Samp / Ident)</th><th class="num">Prevalence</th><th class="num">Burden Strict [95% CI]</th>
            <th class="num">Exp-Incl</th><th class="num">Miss-Upper</th><th class="num">P(E|M)</th><th class="num">PP Raw → NoRef</th><th>Breadth (AI Cohort &gt;1% / &gt;0)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-fullcols" class="panel">
    <div class="scroll-x">
      <table id="tbl-full">
        <thead>
          <tr>
            <th>F_id</th><th>Loại / Đơn vị</th><th>N_tot / N_app / N_ass / N_kno / N_sp / N_unc</th>
            <th class="num">Track 1 Det Burden</th><th class="num">Track 2 AI Strict</th><th class="num">Track 2 AI Exp-Incl</th><th class="num">Track 2 AI Miss-Upper</th>
            <th class="num">Diag-120 Rate</th><th>Track 3 Controlled Metric</th>
            <th>Unique-within-Assessed</th><th>Label Source &amp; Judge Stability</th><th>Caveat</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-subgroups" class="panel">
    <div class="controls">
      <select id="sg-src" onchange="renderSubgroups()"><option value="">Tất cả nguồn (Det + AI)</option><option value="deterministic_benchmark_output">deterministic_benchmark_output</option><option value="ai_codex_6_1_sol_high">ai_codex_6_1_sol_high</option></select>
      <select id="sg-ds" onchange="renderSubgroups()"><option value="">Tất cả datasets</option><option value="edir">edir</option><option value="pinpoint">pinpoint</option><option value="fashioniq">fashioniq</option><option value="fashioniq_v2_450">fashioniq_v2_450</option></select>
      <select id="sg-fam" onchange="renderSubgroups()"><option value="">Tất cả họ kiến trúc</option><option value="classic">classic</option><option value="clip">clip</option><option value="blip2_vitl">blip2_vitl</option><option value="blip2_evag">blip2_evag</option><option value="mllm">mllm</option></select>
      <select id="sg-strong" onchange="renderSubgroups()"><option value="">Tất cả models</option><option value="true">Chỉ Strong Cohort (7)</option><option value="false">Chỉ Non-Strong (10)</option></select>
      <select id="sg-fid" onchange="renderSubgroups()"><option value="">Tất cả F_id</option></select>
    </div>
    <div class="scroll-x">
      <table id="tbl-subgroups">
        <thead><tr><th>Source</th><th>Dataset</th><th>Protocol</th><th>Model</th><th>Family</th><th>Strong?</th><th>F_id</th><th class="num">N_app / N_tot</th><th class="num">Phổ biến</th><th class="num">Observed Burden [95% CI]</th><th class="num">% Ca sai</th><th>Metric (In vs Out)</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-cooccur" class="panel">
    <p style="font-size:0.86rem;color:var(--muted);">Chú ý: Không cộng tỷ lệ 29 failure thành 100%. Phân rã <strong>Marginal / Shared / Residual / Unique observed burden</strong> bên dưới chỉ mô tả đồng xuất hiện trên 569 wrong slots của 19 mã Track 2 — <strong>KHÔNG phải hiệu ứng nhân quả hay mức Recall có thể thu hồi</strong>.</p>
    <h3 style="margin:8px 0 6px 0;font-size:0.95rem;">Phân tích chồng lấp có hướng (19 Track 2 Model Failures)</h3>
    <div class="scroll-x" style="margin-bottom:16px;">
      <table id="tbl-t2-overlap">
        <thead><tr><th>F_id</th><th>Tên</th><th class="num">Marginal Burden</th><th class="num">#Wrong+P</th><th>Top Co-F</th><th class="num">P(j|i,E) Unw / Wt</th><th class="num">Shared Burden</th><th class="num">Residual (excl Top)</th><th class="num">Unique w/in 19 (Burden / #Obs / #Conf)</th><th class="num">Exact RefCopy%</th><th class="num">Unres (Top / Any18)</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <h3 style="margin:8px 0 6px 0;font-size:0.95rem;">Unique-within-assessed (bao gồm cả Track 1 F14/F28/F29)</h3>
    <div class="scroll-x">
      <table id="tbl-unique">
        <thead><tr><th>F_id</th><th class="num">Số ca hiện diện (rep180 wrong slots)</th><th class="num">Unique within assessed</th><th class="num">TB failure khác chưa đánh giá cùng</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-charts" class="panel">
    <div class="charts-grid">
      <div class="chart-card"><img src="charts/observed_burden_ci_deterministic.svg" alt="Track 1 Deterministic Burden"></div>
      <div class="chart-card"><img src="charts/observed_burden_ci_ai_weighted.svg" alt="Track 2 AI Weighted Burden"></div>
      <div class="chart-card"><img src="charts/model_x_failure_heatmap.svg" alt="Model x Failure Heatmap"></div>
      <div class="chart-card"><img src="charts/cooccurrence_jaccard_heatmap.svg" alt="Co-occurrence Heatmap"></div>
    </div>
  </div>

  <div id="tab-rw" class="panel">
    <div class="scroll-x">
      <table id="tbl-rw">
        <thead><tr><th>F_id</th><th>Tên</th><th>Mức độ xử lý</th><th>Công trình liên quan (verified URLs)</th><th>Khoảng trống</th><th>Trùng lặp</th><th>Khả thi (ai-home)</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<div id="modal-bg" class="modal-bg" onclick="if(event.target===this)this.classList.remove('open')">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <strong id="modal-title">Evidence Card</strong>
      <button onclick="document.getElementById('modal-bg').classList.remove('open')">Đóng</button>
    </div>
    <pre id="modal-body"></pre>
  </div>
</div>

<script>
const DATA = {data_json};
let sortCol = 'F_id', sortAsc = true;

function pct(v) {{ return (v === null || v === undefined) ? 'NA' : (v * 100).toFixed(2) + '%'; }}
function ci(lo, hi) {{ return (lo === null || hi === null || lo === undefined) ? '' : ` [${{(lo*100).toFixed(2)}}%, ${{(hi*100).toFixed(2)}}%]`; }}
function trackBadge(t) {{
  if (t.startsWith('track_1')) return '<span class="badge b-track1">Track 1 Det</span>';
  if (t.startsWith('track_2')) return '<span class="badge b-track2">Track 2 AI</span>';
  return '<span class="badge b-track3">Track 3 Cohort</span>';
}}
function v4Badge(s) {{
  if (s === 'confirmed_in_scope') return `<span class="badge b-confirmed">${{s}}</span>`;
  if (s.startsWith('qualified')) return `<span class="badge b-qualified">${{s}}</span>`;
  if (s === 'weakened') return `<span class="badge b-weakened">${{s}}</span>`;
  return `<span class="badge b-undetermined">${{s}}</span>`;
}}
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
function sortMaster(col) {{
  if (sortCol === col) sortAsc = !sortAsc; else {{ sortCol = col; sortAsc = true; }}
  renderTables();
}}
function openCard(fid) {{
  document.getElementById('modal-title').textContent = 'Evidence Card ' + fid;
  document.getElementById('modal-body').textContent = DATA.cards_md[fid] || '';
  document.getElementById('modal-bg').classList.add('open');
}}
function getFilteredMaster() {{
  const q = document.getElementById('q-search').value.toLowerCase();
  const tr = document.getElementById('f-track').value;
  const v4 = document.getElementById('f-v4').value;
  const fe = document.getElementById('f-feas').value;
  const sr = document.getElementById('f-src').value;
  return DATA.master.filter(r => {{
    if (q && !(r.F_id + ' ' + r.title + ' ' + r.observable_description).toLowerCase().includes(q)) return false;
    if (tr && r.primary_track !== tr) return false;
    if (v4 && r.v4_evidence_status !== v4) return false;
    if (fe && r.feasibility_tier !== fe) return false;
    if (sr) {{
      if (sr === 'v4_controlled_cohort' && (r.label_source === 'deterministic_benchmark_output' || r.label_source === 'ai_codex_6_1_sol_high')) return false;
      if (sr !== 'v4_controlled_cohort' && r.label_source !== sr) return false;
    }}
    return true;
  }}).sort((a, b) => {{
    let va = a[sortCol], vb = b[sortCol];
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === 'number' && typeof vb === 'number') return sortAsc ? va - vb : vb - va;
    return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  }});
}}
function renderTables() {{
  const rows = getFilteredMaster();
  document.getElementById('overview-count').textContent = `Đang hiển thị ${{rows.length}} / ${{DATA.master.length}} failure (mặc định đủ 29 mục).`;
  document.querySelector('#tbl-overview tbody').innerHTML = rows.map(r => `<tr>
    <td><strong>${{r.F_id}}</strong></td>
    <td><strong>${{r.title}}</strong><br><span style="color:#475569;font-size:0.75rem">${{r.observable_description}}</span></td>
    <td>${{trackBadge(r.primary_track)}}</td>
    <td>${{r.rank_status}}</td>
    <td>${{v4Badge(r.v4_evidence_status)}}</td>
    <td class="num">${{pct(r.prevalence_rate)}}</td>
    <td class="num"><strong>${{pct(r.observed_burden)}}</strong><br><span style="font-size:0.72rem;color:#475569">${{ci(r.observed_burden_ci_low, r.observed_burden_ci_high)}}</span></td>
    <td class="num">${{pct(r.error_share)}}</td>
    <td>${{r.strong_cohort_persistence}}</td>
    <td>${{r.affected_models_count ?? 'NA'}}/${{r.evaluated_models_count ?? 'NA'}}<br><span style="font-size:0.72rem;color:#475569">${{r.evaluated_datasets}}</span></td>
    <td><strong>${{r.feasibility_tier}}</strong></td>
    <td><button onclick="openCard('${{r.F_id}}')">Xem</button> <a href="${{r.evidence_link}}" target="_blank">.md</a></td>
  </tr>`).join('');

  document.querySelector('#tbl-full tbody').innerHTML = DATA.master.map(r => `<tr>
    <td><strong>${{r.F_id}}</strong></td>
    <td>${{r.issue_type}}<br><code>${{r.measurement_unit}}</code></td>
    <td>${{r.N_total ?? 'NA'}} / ${{r.N_applicable ?? 'NA'}} / ${{r.N_assessed ?? 'NA'}} / ${{r.N_known ?? 'NA'}} / ${{r.N_not_flagged_sparse ?? '0'}} / ${{r.N_uncertain ?? 'NA'}}</td>
    <td class="num">${{pct(r.track1_det_burden)}}</td>
    <td class="num">${{pct(r.track2_ai_ht_burden_strict)}}</td>
    <td class="num">${{pct(r.track2_ai_ht_burden_explicit_inclusive)}}</td>
    <td class="num">${{pct(r.track2_ai_ht_burden_inclusive)}}</td>
    <td class="num">${{pct(r.track2_diag120_in_cohort_rate)}}</td>
    <td>${{r.track3_specialized_metric || 'NA'}}</td>
    <td class="num">${{r.unique_observed_within_assessed ?? 'NA'}} (unass=${{r.mean_other_unassessed_failures ?? 'NA'}})</td>
    <td><code>${{r.label_source}}</code><br><span style="font-size:0.72rem">${{r.judge_stability_note}}</span></td>
    <td style="font-size:0.73rem">${{r.caveat}}</td>
  </tr>`).join('');
}}
function renderSubgroups() {{
  const sr = document.getElementById('sg-src').value;
  const ds = document.getElementById('sg-ds').value;
  const fm = document.getElementById('sg-fam').value;
  const st = document.getElementById('sg-strong').value;
  const fd = document.getElementById('sg-fid').value;
  const sub = DATA.det_cells.filter(r =>
    (!sr || r.label_source === sr) && (!ds || r.dataset === ds) && (!fm || r.family === fm) &&
    (!st || String(r.in_strong_cohort) === st) && (!fd || r.F_id === fd)
  );
  document.querySelector('#tbl-subgroups tbody').innerHTML = sub.map(r => `<tr>
    <td><code>${{r.label_source === 'ai_codex_6_1_sol_high' ? 'AI' : 'Det'}}</code></td>
    <td>${{r.dataset}}</td><td>${{r.protocol_version}}</td><td>${{r.model_id}}</td><td>${{r.family}}</td>
    <td>${{r.in_strong_cohort ? 'Strong' : 'No'}}</td><td><strong>${{r.F_id}}</strong></td>
    <td class="num">${{r.N_applicable}}/${{r.N_total}}</td><td class="num">${{pct(r.prevalence_on_applicable)}}</td>
    <td class="num">${{pct(r.observed_burden)}}${{ci(r.observed_burden_ci_low, r.observed_burden_ci_high)}}</td>
    <td class="num">${{pct(r.error_share)}}</td>
    <td>${{r.metric_name}}: ${{pct(r.metric_inside_manifested)}} vs ${{pct(r.metric_outside_manifested)}}</td>
  </tr>`).join('');
}}
function exportJSON() {{
  const blob = new Blob([JSON.stringify(DATA.master, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'failure_impact_ranking_29.json'; a.click();
}}
function exportCSV() {{
  const cols = Object.keys(DATA.master[0]);
  const esc = v => '"' + String(v ?? '').replaceAll('"', '""') + '"';
  const lines = [cols.join(','), ...DATA.master.map(r => cols.map(c => esc(r[c])).join(','))];
  const blob = new Blob([lines.join('\\n')], {{type:'text/csv'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'failure_impact_ranking_29.csv'; a.click();
}}

// Init dropdowns & tables
const fidSel = document.getElementById('sg-fid');
[...new Set(DATA.det_cells.map(r => r.F_id))].sort().forEach(f => {{
  const o = document.createElement('option'); o.value = f; o.textContent = f; fidSel.appendChild(o);
}});
document.querySelector('#tbl-t2-19 tbody').innerHTML = (DATA.track2_19 || []).map(r => `<tr>
  <td><strong>${{r.F_id}}</strong></td><td>${{r.title}}</td>
  <td>${{r.t2_point_rank_strict ? '#' + r.t2_point_rank_strict + ' (' + r.t2_sampling_rank_band + ' / ' + r.t2_missingness_ident_band + ')' : 'zero_strict (samp ' + (r.t2_sampling_rank_band ?? 'NA') + ' / ident ' + r.t2_missingness_ident_band + ')'}}</td>
  <td class="num">${{pct(r.ht_prevalence_strict)}}</td>
  <td class="num"><strong>${{pct(r.ht_burden_strict)}}</strong>${{ci(r.ht_burden_strict_ci_low, r.ht_burden_strict_ci_high)}}</td>
  <td class="num">${{pct(r.ht_burden_exp_incl)}}</td>
  <td class="num">${{pct(r.ht_burden_miss_upper)}}</td>
  <td class="num">${{pct(r.ht_p_error_given_manifested)}}</td>
  <td class="num">${{pct(r.ht_burden_pp_raw_only)}} → ${{pct(r.ht_burden_pp_noref_only)}}</td>
  <td><code>${{r.breadth_ai_cohort_gt1pct ?? 'NA'}}</code> / <code>${{r.breadth_ai_cohort_gt0 ?? 'NA'}}</code></td>
</tr>`).join('');
document.querySelector('#tbl-t2-overlap tbody').innerHTML = (DATA.track2_19_overlap || []).map(r => `<tr>
  <td><strong>${{r.F_id}}</strong></td><td>${{r.title}}</td>
  <td class="num"><strong>${{pct(r.marginal_observed_burden)}}</strong></td>
  <td class="num">${{r.n_wrong_manifested_slots}}</td>
  <td>${{r.top_cooccurring_failure ? r.top_cooccurring_failure + ' (' + r.top_cooccur_wrong_slots + ')' : 'NA'}}${{r.second_cooccurring_failure ? '<br><span style="font-size:0.72rem;color:#475569">2nd: ' + r.second_cooccurring_failure + ' (' + r.second_cooccur_wrong_slots + ', ' + pct(r.second_directed_overlap_weighted) + ')</span>' : ''}}</td>
  <td class="num">${{pct(r.directed_overlap_unweighted)}} / ${{pct(r.directed_overlap_weighted)}}</td>
  <td class="num">${{pct(r.shared_observed_burden)}}</td>
  <td class="num">${{pct(r.residual_observed_burden_excl_top)}}</td>
  <td class="num">${{pct(r.unique_observed_burden_within_19)}} (${{r.unique_observed_slots_within_19}} / ${{r.unique_confirmed_slots_within_19}})</td>
  <td class="num">${{pct(r.exact_ref_copy_share_of_fi)}}</td>
  <td class="num">${{r.n_unresolved_top_cooccur_on_fi}} / ${{r.n_unresolved_any_other18_on_fi}}</td>
</tr>`).join('');
document.querySelector('#tbl-unique tbody').innerHTML = DATA.unique.map(r => `<tr>
  <td><strong>${{r.F_id}}</strong></td><td class="num">${{r.n_positive_slots ?? r.n_present_in_300 ?? 'NA'}}</td>
  <td class="num">${{r.unique_observed_within_assessed ?? 'NA'}} (confirmed: ${{r.unique_confirmed_all_others_resolved ?? 'NA'}})</td><td class="num">${{r.mean_other_unassessed_failures ?? 'NA'}}</td>
</tr>`).join('');
document.querySelector('#tbl-rw tbody').innerHTML = DATA.related_work.map(r => `<tr>
  <td><strong>${{r.F_id}}</strong></td><td>${{r.title}}</td><td><code>${{r.addresses_phenomenon_directly_or_aggregate_only}}</code></td>
  <td style="font-size:0.75rem">${{r.papers.map(p => `<div><a href="${{p.url}}" target="_blank">${{p.title}}</a> (${{p.year}}, ${{p.venue}})</div>`).join('')}}</td>
  <td style="font-size:0.75rem">${{r.supported_gaps}}</td>
  <td style="font-size:0.75rem">${{r.overlap_with_prior_work}}</td>
  <td style="font-size:0.75rem"><strong>${{r.feasibility_tier}}</strong>: ${{r.feasibility_measured_facts}}</td>
</tr>`).join('');
renderTables();
renderSubgroups();
</script>
</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")


def _render_report_vi(
    report_path: Path,
    master_rows: List[Dict[str, Any]],
    metrics_bundle: Dict[str, Any],
    rw_rows: List[Dict[str, Any]],
    strong_spec: Dict[str, Any],
    sampling_manifest: Dict[str, Any],
) -> None:
    prov = metrics_bundle.get("codex_provenance", {})
    ov_ai = metrics_bundle.get("official_vs_ai_summary", {})
    lines = [
        "# BÁO CÁO ĐO ĐẠC VÀ XẾP HẠNG ẢNH HƯỞNG ĐẦY ĐỦ 29 FAILURE CIR (`F01–F29`)",
        "",
        "- **Run ID:** `20261209_failure_impact_ranking`",
        "- **Phạm vi dữ liệu & mô hình:** EDIR (`1,003` test / `28,645` gallery), PinPoint (`1,337` test / `109,598` corpus_full), FashionIQ (`6,016` val / `15,415` gallery); `16` specialist CIR + `GME-Qwen2-VL-2B` (`17` models thuộc `5` họ kiến trúc).",
        f"- **Strong Cohort (khóa trước khi xếp hạng):** `{', '.join(strong_spec['strong_cohort_models'])}` *(chỉ gọi là mạnh trong cohort hiện tại, không gọi là SOTA toàn ngành)*.",
        f"- **Nguồn nhãn AI chẩn đoán:** `label_source={LABEL_SOURCE_CODEX}`, `human_verified=false`. Toàn bộ verdict khoa học `v1–v4` và ranh giới thiếu `validated_labels_v3.json` được giữ nguyên tuyệt đối.",
        "",
        "## 1. Cấu hình & Chứng cứ kiểm định Codex 6.1-sol-high",
        f"- **Model / Reasoning yêu cầu:** `{prov.get('judge_requested', 'codex 6.1-sol-high')}` (`model_slug={prov.get('model_slug_requested')}`, `reasoning_effort={prov.get('reasoning_effort_requested')}`)",
        f"- **CLI runner:** `{prov.get('codex_cli_version', 'NA')}`",
        f"- **Command template (đã khử secrets):** `{prov.get('command_template_redacted', 'NA')}`",
        f"- **Actual model ID quan sát được:** `{prov.get('actual_model_id_observed') if prov.get('actual_model_id_observed') is not None else 'null'}` — *{prov.get('model_verification_note', 'Chỉ xác minh cấu hình yêu cầu nếu CLI không in model phục vụ')}*",
        f"- **Thống kê lượt chấm:** "
        + (
            f"Mẫu đại diện `dense_v2` = `{prov.get('summary', {}).get('n_queries_assessed', 0)}/{sampling_manifest['representative_prob_count']}` query "
            f"(`{prov.get('summary', {}).get('raw_calls_ok', 0)}/{prov.get('summary', {}).get('raw_calls_total', 0)}` cuộc gọi hợp lệ, "
            f"Pass C = `{prov.get('summary', {}).get('n_batches_disagreed_ab', 0)}` batch / `{prov.get('summary', {}).get('n_pass_c_adjudicated_queries', 0)}` query, "
            f"thiếu ô = `{prov.get('summary', {}).get('total_missing_cells', 0)}`); "
            f"mẫu chẩn đoán tách riêng `sparse_v1` = `{prov.get('combined_annotation_policy', {}).get('n_diagnostic_sparse', sampling_manifest['diagnostic_purposive_count'])}/{sampling_manifest['diagnostic_purposive_count']}` query; "
            f"đồng thuận Pass A↔B relevance = `{prov.get('summary', {}).get('pass_ab_relevance_agreement_rate')}` (Cohen's κ = `{prov.get('summary', {}).get('pass_ab_relevance_cohens_kappa')}`). "
            f"Xem chi tiết độ ổn định từng mã tại [`tables/per_failure_ab_agreement.csv`](tables/per_failure_ab_agreement.csv), "
            f"độ phủ tại [`tables/dense_coverage_and_counts.csv`](tables/dense_coverage_and_counts.csv), "
            f"so sánh 3 trạng thái tại [`tables/three_state_comparison.csv`](tables/three_state_comparison.csv), "
            f"và báo cáo sửa lỗi + kiểm toán tại [`BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md`](BUGFIX_AND_DENSE_AUDIT_20cb662.vi.md)."
            if prov.get("annotation_mode") == "dense_v2"
            else f"Tổng `{prov.get('summary', {}).get('n_queries_assessed', 0)}/{sampling_manifest['total_unique_queries']}` query, đồng thuận Pass A↔B relevance = `{prov.get('summary', {}).get('pass_ab_relevance_agreement_rate')}` (Cohen's κ = `{prov.get('summary', {}).get('pass_ab_relevance_cohens_kappa')}`), số lượt trọng tài Pass C = `{prov.get('summary', {}).get('n_pass_c_adjudicated')}`."
        ),
        "",
        "## 2. Thiết kế lấy mẫu & Tách bạch 3 Track so sánh",
        f"- **Mẫu xác suất đại diện (`n={sampling_manifest['representative_prob_count']}`):** Phân tầng cân bằng EDIR (`60`), PinPoint (`60`), FashionIQ (`60`), bao gồm cả ca đúng và ca sai; ước lượng toàn tập dùng Horvitz-Thompson ($w_i = N_h/n_h$) với stratified cluster bootstrap 95% CI (`B=2,000`).",
        f"- **Mẫu chẩn đoán tập trung (`n={sampling_manifest['diagnostic_purposive_count']}`):** Tách biệt hoàn toàn (`overlap=0`), chọn các ca bất đồng giữa họ kiến trúc, đích hiếm và ứng viên failure ít phủ. **Tuyệt đối không gộp mẫu này vào tỷ lệ toàn tập.**",
        "- **3 Track xếp hạng:** (1) `Track 1` đo trên toàn tập từ output tất định (`F02, F03, F14, F28, F29`), (2) `Track 2` đo qua AI chẩn đoán trọng số HT macro `1/3` mỗi dataset với cohort đồng nhất `Hit@1_raw` trên EDIR/PinPoint (`sprc, conesep, qure, clip4cir, v07_gme_2b`) và FashionIQ (`sprc, qure, clip4cir`) cho `19` model-retrieval failures ở đơn vị nguyên tử `(query, model, failure)` slot (`top1_id_noref` riêng cho `pinpoint_corpus_full_noref`, không bao giờ mượn nhãn raw), đồng thời tách riêng `F19` thành `T2-Annotation-Audit` mức query (kèm nhánh `insufficient_visual_evidence`); (3) `Track 3` đo các đơn vị chuyên biệt (`F05, F06, F07, F11, F15, F16, F17, F18, F27`). **Lưu ý missingness:** Track 2 đếm theo từng `(query, model, F_id)` slot gồm `N_known`, `N_not_flagged_sparse` (bỏ sót không gắn cờ dưới prompt thưa, tính là chưa biết thay vì 0), và `N_uncertain`; báo cáo cả `strict`, `explicit_inclusive` (`present + uncertain`), và Manski `miss_upper` (`present + uncertain + sparse`) vào identification band; khi `observed_burden=0` dùng cận trên Clopper-Pearson (Kish `n_eff`).",
        "",
        "## 3. Bảng tổng hợp ĐẦY ĐỦ 29 Failure (`F01–F29`)",
        "",
        "| F_id | Tên | Track & Rank/Status | v4 Status | Phổ biến | Observed Burden [95% CI] | % Ca sai | Cohort mạnh | Độ rộng (M / DS) | Khả thi | Nguồn nhãn |",
        "|---|---|---|---|---:|---|---:|---|---|---|---|",
    ]
    for r in master_rows:
        aff_m_disp = r["affected_models_count"] if r["affected_models_count"] is not None else "NA"
        eval_m_disp = r["evaluated_models_count"] if r["evaluated_models_count"] is not None else "NA"
        lines.append(
            f"| [`{r['F_id']}`]({r['evidence_link']}) | {r['title']} | `{r['rank_status']}` | `{r['v4_evidence_status']}` | "
            f"{_fmt_pct(r['prevalence_rate'])} | **{_fmt_pct(r['observed_burden'])}** {_fmt_ci(r['observed_burden_ci_low'], r['observed_burden_ci_high'])} | "
            f"{_fmt_pct(r['error_share'])} | {r['strong_cohort_persistence']} | "
            f"{aff_m_disp}/{eval_m_disp} ({r['evaluated_datasets']}) | `{r['feasibility_tier']}` | `{r['label_source']}` |"
        )

    lines.extend([
        "",
        "## 3b. Phân rã theo Dataset, Họ kiến trúc & Strong Cohort (Track 1)",
        "",
        "| F_id | Tên | EDIR Macro | PinPoint Macro | Strong Cohort | Non-Strong | Range (min..max model) |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    t1_sum = metrics_bundle.get("track1_summary", {})
    for fid in ("F02", "F03", "F14", "F28", "F29", "F01", "F12"):
        t1 = t1_sum.get(fid)
        if not t1:
            continue
        title = next((r["title"] for r in master_rows if r["F_id"] == fid), fid)
        by_ds = t1.get("by_dataset", {})
        rng_str = f"{_fmt_pct(t1.get('model_min_burden'))}..{_fmt_pct(t1.get('model_max_burden'))}"
        lines.append(
            f"| `{fid}` | {title} | {_fmt_pct(by_ds.get('edir'))} | {_fmt_pct(by_ds.get('pinpoint'))} | "
            f"{_fmt_pct(t1.get('strong_cohort_mean'))} | {_fmt_pct(t1.get('non_strong_cohort_mean'))} | `{rng_str}` |"
        )

    lines.extend([
        "",
        "## 3c. Độ nhạy Trọng số & Giới hạn Strict vs Inclusive",
        "",
        "| F_id | T1 Macro DS×Fam | T1 Equal-Model | T1 Strong-Only | T2 AI Stable-Only | T2 AI Strict | T2 AI Exp-Incl | T2 AI Miss-Upper | T2 AI Pop-Wt | T2 PP-Raw | T2 PP-NoRef | T2 3DS-NoRef | T2 FIQ-H10 | Rank (Strict / Samp / Ident) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    t2_rep = metrics_bundle.get("ai_rep_summary", {})
    b_st = metrics_bundle.get("track2_bands_strict", {})
    b_id = metrics_bundle.get("track2_bands_ident", {})
    for r in master_rows:
        fid = r["F_id"]
        t1 = t1_sum.get(fid)
        t2 = t2_rep.get(fid)
        if not (t1 or t2):
            continue
        if fid == "F19":
            rk_str = "Audit (query-level)"
        elif t2 and (t2.get("ht_burden_strict") or 0.0) > 0:
            rk_s = b_st.get(fid, {}).get("point_rank", "NA")
            rk_sb = b_st.get(fid, {}).get("rank_band", "NA")
            rk_id = b_id.get(fid, {}).get("rank_band", "NA")
            rk_str = f"#{rk_s} / {rk_sb} / {rk_id}"
        elif t2:
            rk_sb = b_st.get(fid, {}).get("rank_band", "NA")
            rk_id = b_id.get(fid, {}).get("rank_band", "NA")
            rk_str = f"zero_strict / {rk_sb} / {rk_id}"
        else:
            rk_str = "T1-only"
        lines.append(
            f"| `{fid}` | {_fmt_pct(t1['score']) if t1 else 'NA'} | {_fmt_pct(t1['equal_model_mean']) if t1 else 'NA'} | "
            f"{_fmt_pct(t1['strong_cohort_mean']) if t1 else 'NA'} | "
            f"{_fmt_pct(t2['ht_burden_stable_only']) if t2 else 'NA'} | {_fmt_pct(t2['ht_burden_strict']) if t2 else 'NA'} | "
            f"{_fmt_pct(t2.get('ht_burden_explicit_inclusive')) if t2 else 'NA'} | "
            f"{_fmt_pct(t2['ht_burden_inclusive']) if t2 else 'NA'} | {_fmt_pct(t2.get('ht_burden_pop_weighted')) if t2 else 'NA'} | "
            f"{_fmt_pct(t2.get('ht_burden_pp_raw_only')) if t2 else 'NA'} | {_fmt_pct(t2.get('ht_burden_pp_noref_only')) if t2 else 'NA'} | "
            f"{_fmt_pct(t2.get('ht_burden_pp_noref')) if t2 else 'NA'} | {_fmt_pct(t2.get('ht_burden_fiq_hit10')) if t2 else 'NA'} | `{rk_str}` |"
        )

    t2_19 = metrics_bundle.get("track2_19_table", [])
    if t2_19:
        lines.extend([
            "",
            "## 3d. Bảng Track 2 riêng 19 Model-Retrieval Failures (bao gồm F02, F03; tách F19)",
            "*Đơn vị đồng nhất: 780 cohort `(query, model)` slots trên `rep180` (`Hit@1_raw`). Các mục bằng 0 strict & thiếu nhãn hiển thị `zero_strict` thay vì thứ hạng ưu tiên.*",
            "",
            "| F_id | Tên | Strict Rank (Samp / Ident) | Mode | Present / Absent / N/A / Unc / Sparse | Prevalence | Burden Strict [95% CI] | Exp-Incl | Miss-Upper | P(E|M) | PP Raw → NoRef | Breadth AI Cohort (>1% / >0) |",
            "|---|---|---|---|---|---:|---|---:|---:|---:|---|---|",
        ])
        for x in t2_19:
            rk_txt = (
                f"#{x['t2_point_rank_strict']} ({x['t2_sampling_rank_band']} / {x['t2_missingness_ident_band']})"
                if x["t2_point_rank_strict"] is not None
                else f"zero_strict (samp {x['t2_sampling_rank_band']} / ident {x['t2_missingness_ident_band']})"
            )
            counts_s = f"{x['n_present']}/{x['n_absent']}/{x['n_not_applicable']}/{x['n_uncertain']}/{x['n_not_flagged_sparse']}"
            lines.append(
                f"| `{x['F_id']}` | {x['title']} | `{rk_txt}` | `{x['annotation_mode']}` | `{counts_s}` | "
                f"{_fmt_pct(x['ht_prevalence_strict'])} | **{_fmt_pct(x['ht_burden_strict'])}** {_fmt_ci(x['ht_burden_strict_ci_low'], x['ht_burden_strict_ci_high'])} | "
                f"{_fmt_pct(x['ht_burden_exp_incl'])} | {_fmt_pct(x['ht_burden_miss_upper'])} | {_fmt_pct(x['ht_p_error_given_manifested'])} | "
                f"{_fmt_pct(x['ht_burden_pp_raw_only'])} → {_fmt_pct(x['ht_burden_pp_noref_only'])} | "
                f"`{x['breadth_ai_cohort_gt1pct']}` / `{x['breadth_ai_cohort_gt0']}` |"
            )

    t2_ov = metrics_bundle.get("track2_19_overlap_analysis", [])
    if t2_ov:
        lines.extend([
            "",
            "## 3e. Phân tích chồng lấp có hướng & Phân rã Burden (19 Track 2 Model Failures)",
            "*Tính trực tiếp từ 569 wrong slots trên cohort `rep180` (`Hit@1_raw`, trọng số HT macro `1/3` mỗi dataset; file đầy đủ: [`tables/track2_19_overlap_analysis.csv`](tables/track2_19_overlap_analysis.csv)).*",
            "- **Phân biệt 4 đại lượng (chỉ là đồng xuất hiện quan sát, KHÔNG phải causal effect hay mức Recall thu hồi được):** "
            "(1) `Marginal observed burden` $= \\widehat{P}(E, F_i)$; "
            "(2) `Shared observed burden` $= \\widehat{P}(E, F_i, F_{j^*})$ với $F_{j^*}$ là failure đồng xuất hiện có trọng số lớn nhất; "
            "(3) `Residual observed burden` $= \\widehat{P}(E, F_i, \\neg F_{j^*})$ tính trực tiếp trên từng slot; "
            "(4) `Unique observed burden` (trong 19 mã Track 2) $= \\widehat{P}(E, F_i, \\forall k\\neq i: \\neg F_k)$.",
            "- **Nguồn gốc overlap cao:** (i) *Bao hàm logic theo định nghĩa/rubric* (`F02 ⊂ F03` 161/161, `F06 ⊂ F04` 75/75, `F12 ⊂ F03` 39/39); "
            "(ii) *Hiệu ứng dây chuyền exact ref-copy dưới giao thức `raw`* (`top1_id == ref_id` đồng kích hoạt mọi mã có điều kiện edit không được thực thi, đặc biệt `F21` 95/127, `F13` 63/75, `F10` 64/123, `F07` 46/79); "
            "(iii) *Ghép tiền điều kiện theo loại query* (`F12–F13` trên PinPoint Complement/Explore); và (iv) *Đồng xuất hiện thực nghiệm* (`F04` với `F10`/`F07`/`F08`/`F01`).",
            "",
            "| F_id | Marginal Burden | #Wrong+P | Top Co-F (#) | P(j\\|i,E) Unw / Wt | Shared Burden | Residual (excl Top) | Unique w/in 19 (Burden / #Obs / #Conf) | Exact RefCopy% | Unres (Top / Any18) |",
            "|---|---:|---:|---|---:|---:|---:|---|---:|---:|",
        ])
        for o in t2_ov:
            top_s = f"`{o['top_cooccurring_failure']}` ({o['top_cooccur_wrong_slots']})" if o["top_cooccurring_failure"] else "NA"
            if o.get("second_cooccurring_failure") and o["F_id"] == "F04":
                top_s += f" *(2nd: `{o['second_cooccurring_failure']}` {o['second_cooccur_wrong_slots']}, {_fmt_pct(o['second_directed_overlap_weighted'])})*"
            lines.append(
                f"| `{o['F_id']}` | **{_fmt_pct(o['marginal_observed_burden'])}** | {o['n_wrong_manifested_slots']} | {top_s} | "
                f"{_fmt_pct(o['directed_overlap_unweighted'])} / {_fmt_pct(o['directed_overlap_weighted'])} | "
                f"{_fmt_pct(o['shared_observed_burden'])} | {_fmt_pct(o['residual_observed_burden_excl_top'])} | "
                f"{_fmt_pct(o['unique_observed_burden_within_19'])} ({o['unique_observed_slots_within_19']} / {o['unique_confirmed_slots_within_19']}) | "
                f"{_fmt_pct(o['exact_ref_copy_share_of_fi'])} | {o['n_unresolved_top_cooccur_on_fi']} / {o['n_unresolved_any_other18_on_fi']} |"
            )

    lines.extend([
        "",
        "## 4. Đối chiếu song song: Official Qrels vs AI-Diagnostic Layer (trong pool đã chấm)",
    ])
    for dname, info in ov_ai.items():
        lines.append(
            f"- **`{dname}` (`n={info['n_queries_assessed']}`):** "
            f"Official targets bị AI chấm `irrelevant` = `{info['official_targets_rated_irrelevant_count']}/{info['official_targets_judged_in_pool']}` (`{100*info['official_targets_rated_irrelevant_rate']:.2f}%`); "
            f"ứng viên không thuộc target trong pool được AI chấm `relevant` (tiềm năng false negative trong pool) = `{info['non_target_pool_candidates_rated_relevant_count']}/{info['non_target_pool_candidates_judged']}` (`{100*info['non_target_pool_candidates_rated_relevant_rate']:.2f}%`). "
            f"*{info['scope_note']}*"
        )

    rw_by_fid = {x["F_id"]: x for x in rw_rows}
    lines.extend([
        "",
        "## 5. Tóm tắt đủ 29 Failure theo 6 tiêu chí (`F01–F29`)",
        "*Ghi chú: Toàn bộ 29 mục được trình bày trung lập theo dữ liệu đo được; không có khuyến nghị chọn đề tài nào.*",
        "",
    ])
    for r in master_rows:
        fid = r["F_id"]
        rw = rw_by_fid[fid]
        uniq_disp = r["unique_observed_within_assessed"] if r["unique_observed_within_assessed"] is not None else "NA"
        if r["primary_track"] == "track_1_deterministic_full_corpus":
            t2_extra = (
                f" | Track 2 AI (strict/exp-incl/miss-upper): `{_fmt_pct(r['track2_ai_ht_burden_strict'])}` / "
                f"`{_fmt_pct(r.get('track2_ai_ht_burden_explicit_inclusive'))}` / `{_fmt_pct(r['track2_ai_ht_burden_inclusive'])}`"
                if r.get("track2_ai_ht_burden_strict") is not None
                else ""
            )
            burden_frag = f"`observed_burden (Track 1 det) = {_fmt_pct(r['observed_burden'])} {_fmt_ci(r['observed_burden_ci_low'], r['observed_burden_ci_high'])}`{t2_extra}"
        else:
            burden_frag = f"`observed_burden = {_fmt_pct(r['observed_burden'])} {_fmt_ci(r['observed_burden_ci_low'], r['observed_burden_ci_high'])}` (`exp-incl = {_fmt_pct(r.get('track2_ai_ht_burden_explicit_inclusive'))}`, `miss-upper = {_fmt_pct(r['track2_ai_ht_burden_inclusive'])}`)"
        lines.extend([
            f"### {fid} — {r['title']} ([Evidence Card]({r['evidence_link']}))",
            f"- **Định nghĩa quan sát & đơn vị:** {r['observable_description']} *(Loại: `{r['issue_type']}`, Đơn vị: `{r['measurement_unit']}`)*.",
            f"- **Phổ biến & Liên quan ca sai:** `N_app/N_tot = {r['N_applicable']}/{r['N_total']}` (`N_kno/N_sp/N_unc = {r['N_known']}/{r['N_not_flagged_sparse']}/{r['N_uncertain']}`), `prevalence = {_fmt_pct(r['prevalence_rate'])}`, {burden_frag}, `error_share = {_fmt_pct(r['error_share'])}` (Track 3: `{r['track3_specialized_metric'] or 'NA'}`; Diag-120: `{_fmt_pct(r['track2_diag120_in_cohort_rate'])}`).",
            f"- **Độ dai dẳng & Độ rộng:** {r['strong_cohort_persistence']} | `{r['affected_models_count'] if r['affected_models_count'] is not None else 'NA'}/{r['evaluated_models_count'] if r['evaluated_models_count'] is not None else 'NA'}` models trên `{r['evaluated_datasets']}` | `unique_within_assessed = {uniq_disp}`.",
            f"- **Khoảng trống & Khả thi (`{r['feasibility_tier']}`):** {rw['supported_gaps']} *Khả thi:* {rw['feasibility_measured_facts']}",
            "",
        ])

    lines.extend([
        "Chi tiết đầy đủ URL đã mở/đọc và rubric khả thi xem tại [related_work_matrix.md](related_work_matrix.md).",
        "",
        "## 6. Giới hạn còn lại & Bước tiếp theo",
        "- Vòng này chỉ đo hiện tượng và đồng xuất hiện quan sát được; không có can thiệp nhân quả mới và không kết luận mục nào nên chọn — quyết định chọn failure nghiên cứu thuộc về người dùng.",
        "- `validated_labels_v3.json` của người chấm vẫn vắng mặt (`0/4,688` slots); nhãn `ai_codex_6_1_sol_high` chỉ là bằng chứng chẩn đoán AI.",
        "- Sampling CI ở Track 2 chưa bao gồm sai số hệ thống của AI judge; độ nhạy strict vs inclusive được báo cáo đầy đủ tại [tables/sensitivity_and_bounds.csv](tables/sensitivity_and_bounds.csv).",
        "- Trên FashionIQ, GME-2B thiếu file top-50 đầy đủ cho 6,016 queries (chỉ có summary và E08 bank 88 dòng), và 16 specialist dùng 3 protocol gallery khác nhau nên không gộp mù.",
        "",
        "## 7. Lệnh tái tính xác định (Zero-AI, Zero-GPU)",
        "```bash",
        "workbench/envs/ctl312h/bin/python -m workbench.failure_impact_ranking.recompute",
        "```",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
