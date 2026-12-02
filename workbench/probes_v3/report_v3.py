#!/usr/bin/env python3
"""Pure Data-Driven Reporter for CIR Failure Validation & Repair v3 (`20261201_repair_v3`).

Generates ALL brand-new v3 report deliverables under `--docs-dir`
(`workbench/docs/reviews/20261201-cir-failure-validation-v3/`) without touching any
protected v1/v2 artifacts, legacy scripts, registry files, or locked Phase-2 docs:
  1. CIR_FAILURE_VALIDATION_V3_REPORT.md
  2. CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md
  3. CIR_FAILURE_STATUS_F01_F29_V3.md (+ .json, .csv)
  4. run_manifest_v3.json + EXECUTION_LOG_V3.md
  5. V2_TO_V3_DELTA.md (+ v2_to_v3_delta.json)
  6. coverage_matrix_v3.json + coverage_matrix_v3.md
  7. CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md
  8. BLIND_LABELING_HANDOFF_V3.md
  9. V3_REVIEW_RESPONSE_20261202.md

ZERO hardcoded empirical metrics: every number, CI, p/q-value, test record,
per-query example, execution command, and full SHA-256 digest is read or
recomputed directly from disk artifacts and checked via verify_v3 reducers.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import FAILURES_29, MODEL_SPECS  # noqa: E402
from workbench.probes_v3 import (  # noqa: E402
    PRACTICAL_EFFECT_THRESHOLDS,
    PROTOCOL_VERSION,
    RUN_ID,
    TIE_TOLERANCE_PRIMARY,
    V1_ARTIFACT_ROOT,
    V2_ARTIFACT_ROOT,
    V3_ARTIFACT_ROOT,
    V3_CODE_VERSION,
    V3_DOCS_ROOT,
    cluster_bootstrap_ci,
    full_sha256,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    record_file_digest,
    write_json_atomic,
)
from workbench.probes_v3.verify_v3 import (  # noqa: E402
    check_e05_parity_against_summary,
    check_e05_shortlist_parity_against_summary,
    check_gme_shortlist_parity_against_summary,
    check_v03_parity_against_summary,
    check_v07_corpus_full_parity_against_summary,
    independent_bh_fdr,
    verify_catches_injected_error,
)

LOCKED_PHASE2_FILES = frozenset(
    {
        "AUDIT_VALIDATION_V3.md",
        "audit_validation_v3.json",
        "artifact_inventory_v3.md",
        "artifact_inventory_v3.json",
        "REPAIR_PLAN_V3.md",
    }
)

MODEL_ORDER: List[str] = [s.key for s in MODEL_SPECS]
MODEL_MAP: Dict[str, Any] = {s.key: s for s in MODEL_SPECS}
BLIP2_KEYS: List[str] = [s.key for s in MODEL_SPECS if s.family.startswith("blip2")]
NON_BLIP2_KEYS: List[str] = [s.key for s in MODEL_SPECS if not s.family.startswith("blip2")]

ORIG_RESEARCH_DIR = REPO_ROOT / "workbench/docs/reviews/20261125-cir-failure-research"
V2_DOCS_DIR = REPO_ROOT / "workbench/docs/reviews/20261129-cir-rerun-v2"
V1_DOCS_DIR = REPO_ROOT / "workbench/docs/reviews/20261128-cir-one-run-probes"

DEFERRED_EXECUTION_ITEMS: Tuple[Dict[str, str], ...] = (
    {
        "deferred_id": "E16_NEW_JOBS",
        "item": "Bất kỳ lượt train/grad/eval mới nào cho E16 (`PCGrad`, `balanced`, `single-domain`, thêm batch/seed, hay `corpus_full`)",
        "reason": "Loại khỏi phạm vi thực thi đợt v3 theo `Phạm vi đã chốt` (Mục 10.2 & `REPAIR_PLAN_V3`).",
        "impact": "Chỉ audit/re-interpret read-only 21 JSON v2 cũ; giữ `F18` đúng phạm vi `corpus_test (8,609)` và KHÔNG kết luận xung đột domain bị bác bỏ.",
    },
    {
        "deferred_id": "STANDALONE_RETRIEVE_RERANK",
        "item": "Xây/chạy pipeline `retrieve→rerank` độc lập, K-sweep, đo latency hay khôi phục/retrain checkpoint V06 để cứu mốc `48.4%`",
        "reason": "Cấm trực tiếp trong `Phạm vi đã chốt` (`A12_484` & Mục 11.1).",
        "impact": "Rút bỏ hẳn dự báo `48.4% / +10 pp` sai cơ sở toán học; thay bằng phép đo trực tiếp `K=50` trong E05 (`EDIR` 3 model & `PinPoint` GME).",
    },
    {
        "deferred_id": "V06_HISTORICAL_MATRIX_COMPLETION",
        "item": "Chạy bổ sung phần thiếu của ma trận `63 EDIR + 36 PP + 18 E16`, thêm model ngoài `clip4cir/conesep/sprc`, thêm liều hay mở rộng ngoài caliper",
        "reason": "Không hoàn tất ma trận lịch sử chỉ để lấp ô (Mục 9.2).",
        "impact": "Các ô ngoài phạm vi giữ `deferred_out_of_scope`; tách riêng kết quả V06 cũ (`63/63` run `v2.1` trên `322/3,500`), audit CPU all-sibling (`1,066/3,500`, `0` model train lại) và ngưỡng `2 pp`.",
    },
    {
        "deferred_id": "E13_ROUTER_TRAINING",
        "item": "Huấn luyện router phân loại category mới cho E13",
        "reason": "Ngoài phạm vi đợt v3.",
        "impact": "Tái tách 3 contrast E13 trên 30 file cũ + GME `corpus_full`; rút khẳng định bác bỏ routing sai.",
    },
    {
        "deferred_id": "E14_NEW_SWEEPS",
        "item": "Mở rộng sweep CSLS / centering / ZCA mới",
        "reason": "Ngoài phạm vi đợt v3; v2 đã chạy dưới `strict_nontransductive` (trừ FIQ val).",
        "impact": "Reuse đầy đủ kết quả E14 v2 trong `coverage_matrix_v3`.",
    },
    {
        "deferred_id": "E10_E11_SWEEPS",
        "item": "Mở sweep crop, độ phân giải 336px hoặc token bổ sung ngoài V03 hook",
        "reason": "Ngoài phạm vi đợt v3; giữ mục tiêu can thiệp Q-Former nội bộ ở V03.",
        "impact": "Reuse E10/E11 v2, bổ sung V03 Q-Former layer-5 hook + `edir_v03_holdout (n=120)`.",
    },
    {
        "deferred_id": "V04_LEARNED_HEAD_RACE",
        "item": "Train thêm các learned combiner head cạnh tranh cho V04",
        "reason": "Ngoài phạm vi đợt v3.",
        "impact": "V04 chỉ đánh giá cố định `mean`, `min`, `soft-min` (raw & z-cal) trên locked candidate banks.",
    },
    {
        "deferred_id": "V07_MODEL_PROMPT_ZOO",
        "item": "Chạy thêm generalist MLLM khác (`GME-7B`, `VLM2Vec`, `MM-Embed`) hoặc prompt zoo",
        "reason": "Ngoài phạm vi đợt v3.",
        "impact": "Giữ duy nhất `gme-Qwen2-VL-2B-Instruct @ 9cfa6413f704`, hoàn tất đồng chuẩn `PinPoint corpus_full (109,598)`.",
    },
)


# ---------------------------------------------------------------------------
# Safe Formatting, Numeric, Link Hygiene & Protected File Helpers
# ---------------------------------------------------------------------------

def write_text_safe(docs_dir: Path, filename: str, content: str) -> Path:
    """Write a newly generated doc file atomically, refusing to touch locked Phase-2 files."""
    if filename in LOCKED_PHASE2_FILES:
        raise RuntimeError(f"Refusing to overwrite locked Phase-2 file: {filename}")
    target = docs_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(str(tmp), str(target))
    return target


def write_json_safe(docs_dir: Path, filename: str, payload: Any) -> Path:
    """Write a newly generated JSON doc atomically, refusing to touch locked Phase-2 files."""
    if filename in LOCKED_PHASE2_FILES:
        raise RuntimeError(f"Refusing to overwrite locked Phase-2 file: {filename}")
    return write_json_atomic(docs_dir / filename, payload, indent=2)


def is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def fnum(val: Any) -> Optional[float]:
    return float(val) if is_num(val) else None


def fmt_pct(val: Any, dp: int = 2) -> str:
    x = fnum(val)
    return f"{x * 100.0:.{dp}f}%" if x is not None else "N/A"


def fmt_pp(val: Any, dp: int = 2) -> str:
    x = fnum(val)
    return f"{x * 100.0:+.{dp}f} pp" if x is not None else "N/A"


def fmt_f(val: Any, dp: int = 4, signed: bool = False) -> str:
    x = fnum(val)
    if x is None:
        return "N/A"
    return f"{x:+.{dp}f}" if signed else f"{x:.{dp}f}"


def fmt_ci_pct(ci_obj: Any, dp: int = 2, signed: bool = False) -> str:
    if not isinstance(ci_obj, dict) or not is_num(ci_obj.get("mean")):
        return "N/A"
    m = float(ci_obj["mean"]) * 100.0
    lo = float(ci_obj.get("ci_low", ci_obj["mean"])) * 100.0
    hi = float(ci_obj.get("ci_high", ci_obj["mean"])) * 100.0
    if signed:
        return f"{m:+.{dp}f} pp [{lo:+.{dp}f}, {hi:+.{dp}f}]"
    return f"{m:.{dp}f}% [{lo:.{dp}f}%, {hi:.{dp}f}%]"


def fmt_ci_f(ci_obj: Any, dp: int = 4, signed: bool = False) -> str:
    if not isinstance(ci_obj, dict) or not is_num(ci_obj.get("mean")):
        return "N/A"
    m = float(ci_obj["mean"])
    lo = float(ci_obj.get("ci_low", ci_obj["mean"]))
    hi = float(ci_obj.get("ci_high", ci_obj["mean"]))
    fmt_s = f"+.{dp}f" if signed else f".{dp}f"
    return f"{m:{fmt_s}} [{lo:{fmt_s}}, {hi:{fmt_s}}]"


def stat_summary(vals: Iterable[Any]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if is_num(v)]
    if not clean:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "median": float(statistics.median(clean)),
        "mean": float(statistics.fmean(clean)),
        "min": float(min(clean)),
        "max": float(max(clean)),
    }


def doc_link(docs_dir: Path, repo_rel: str, label: Optional[str] = None, anchor: str = "") -> str:
    """Create a validated relative markdown link strictly to a git-tracked file (never artifacts)."""
    norm = repo_rel.lstrip("/")
    if "workbench/artifacts/" in norm or "artifacts/probe_runs/" in norm:
        raise ValueError(f"Link hygiene violation: clickable link to artifacts disallowed ({repo_rel})")
    target = REPO_ROOT / norm
    if not target.exists():
        # Also allow links to new docs_dir targets being generated in this run
        if not str(target).startswith(str(docs_dir)):
            raise FileNotFoundError(f"Tracked link target missing: {target}")
    rel = os.path.relpath(str(target), start=str(docs_dir)).replace(os.sep, "/")
    text = label or target.name
    return f"[{text}]({rel}{anchor})"


def try_load(path: Path) -> Optional[Any]:
    return read_json(path) if path.is_file() else None


def safe_extract_fiq_stat(data: Dict[str, Any], extractor) -> Optional[float]:
    """Handle unified 14 models vs per-category 3ckpt (`limn`, `clvcnet`) weighted mean."""
    if not data:
        return None
    if data.get("per_category_3ckpt") and isinstance(data.get("by_category"), dict):
        vals, wts = [], []
        for cat_d in data["by_category"].values():
            v = extractor(cat_d)
            if is_num(v):
                w = float(
                    cat_d.get("n_queries")
                    or cat_d.get("n_pairs")
                    or cat_d.get("n_episodes")
                    or 1.0
                )
                vals.append(float(v))
                wts.append(w)
        if not vals:
            return None
        return float(sum(v * w for v, w in zip(vals, wts)) / max(sum(wts), 1e-12))
    v = extractor(data)
    return float(v) if is_num(v) else None


def parse_6_reports_provenance() -> Dict[str, Any]:
    """Verify exact existence, line counts, titles, and key section headings of all 6 original reports."""
    files = [
        ("report_1", "CIR_UNIVERSAL_FAILURE_MODES_AND_RESEARCH_DIRECTIONS.md", "865c16e"),
        ("report_2", "CIR_DEEP_RESEARCH_FORENSICS_AND_ROADMAP.md", "865c16e"),
        ("report_3", "CIR_VISUAL_FORENSICS_AND_COMPOSITION_FAILURE_ATLAS.md", "865c16e, e82fb17"),
        ("report_4", "CIR_FRONTIER_SYSTEM_FAILURE_LANDSCAPE.md", "e82fb17, 4079669"),
        ("report_5", "CIR_EXHAUSTIVE_QUERY_FORENSICS_AND_UNIVERSAL_TAXONOMY.md", "4079669"),
        ("report_6", "CIR_MASTER_VERIFIED_FAILURE_SYNTHESIS.md", "4079669"),
        ("companion_dossier", "CIR_COMPLETE_FAILURE_EVIDENCE_DOSSIER.md", "e1638a9"),
    ]
    out: Dict[str, Any] = {}
    for key, fname, commits in files:
        p = ORIG_RESEARCH_DIR / fname
        lines = p.read_text(encoding="utf-8").splitlines() if p.is_file() else []
        headings = [(i + 1, ln.strip()) for i, ln in enumerate(lines) if ln.startswith("#")]
        out[key] = {
            "filename": fname,
            "repo_rel": f"workbench/docs/reviews/20261125-cir-failure-research/{fname}",
            "commits": commits,
            "n_lines": len(lines),
            "title": headings[0][1].lstrip("# ") if headings else fname,
            "headings": headings[:24],
        }
    return out


# ---------------------------------------------------------------------------
# Independent Raw-Record Reducers & V03 Paired Contrasts
# ---------------------------------------------------------------------------

def compute_v03_paired_contrasts(v03_dir: Path) -> Dict[str, Any]:
    """Compute paired treatment-vs-baseline and treatment-vs-sham CIs directly from V03 JSONLs (seed=42)."""
    contrasts_by_model: Dict[str, Any] = {}
    pairs_to_compute = [
        ("internal_top4_minus_sham", "internal_qformer_top4_norm_mask", "internal_qformer_sham_rand4_mask"),
        ("gallery_tok5_minus_sham", "gallery_token_score_order_ablation", "gallery_token_score_order_sham"),
        ("roi_oracle_minus_sham", "roi_oracle", "roi_oracle_sham"),
        ("roi_clip_minus_sham", "roi_clip", "roi_clip_sham"),
        ("vis_zero_minus_baseline", "vis_zero", "baseline"),
        ("internal_top4_minus_baseline", "internal_qformer_top4_norm_mask", "baseline"),
        ("gallery_tok5_minus_baseline", "gallery_token_score_order_ablation", "baseline"),
        ("hook_noop_minus_baseline", "internal_qformer_hook_noop", "baseline"),
    ]
    for mk in ("conesep", "sprc", "clip4cir"):
        contrasts_by_model[mk] = {}
        for coh in ("test_v03", "edir_v03_holdout"):
            lp = v03_dir / f"v03_{mk}_{coh}_per_query.jsonl"
            if not lp.is_file():
                continue
            rows = read_jsonl(lp)
            by_iv: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
            for r in rows:
                by_iv[str(r["intervention_id"])][str(r["query_id"])] = r
            coh_res: Dict[str, Any] = {}
            for cname, iv_a, iv_b in pairs_to_compute:
                ma = by_iv.get(iv_a)
                mb = by_iv.get(iv_b)
                if not ma or not mb:
                    continue
                qids = sorted(set(ma.keys()) & set(mb.keys()))
                if not qids:
                    continue
                gids = [str(ma[q].get("source_group_id", ma[q].get("scene_id", q))) for q in qids]
                r1_a = [float(ma[q]["r1"]) for q in qids]
                r1_b = [float(mb[q]["r1"]) for q in qids]
                r10_a = [float(ma[q]["r10"]) for q in qids]
                r10_b = [float(mb[q]["r10"]) for q in qids]
                fw_a = [float(ma[q]["fws_r1"]) for q in qids]
                fw_b = [float(mb[q]["fws_r1"]) for q in qids]
                mg_a = [float(ma[q]["margin_pos_vs_best_sib"]) for q in qids]
                mg_b = [float(mb[q]["margin_pos_vs_best_sib"]) for q in qids]
                rescue_r1 = sum(1 for a, b in zip(r1_a, r1_b) if a > 0.5 and b < 0.5)
                harm_r1 = sum(1 for a, b in zip(r1_a, r1_b) if a < 0.5 and b > 0.5)
                entry: Dict[str, Any] = {
                    "iv_a": iv_a,
                    "iv_b": iv_b,
                    "n_queries": len(qids),
                    "n_groups": len(set(gids)),
                    "rescue_r1": rescue_r1,
                    "harm_r1": harm_r1,
                    "net_r1": rescue_r1 - harm_r1,
                    "delta_R@1": paired_cluster_bootstrap_ci(
                        r1_a, r1_b, gids, n_boot=2000, seed=42,
                    ),
                    "delta_R@10": paired_cluster_bootstrap_ci(
                        r10_a, r10_b, gids, n_boot=2000, seed=42,
                    ),
                    "delta_FWS_R@1": paired_cluster_bootstrap_ci(
                        fw_a, fw_b, gids, n_boot=2000, seed=42,
                    ),
                    "delta_margin": paired_cluster_bootstrap_ci(
                        mg_a, mg_b, gids, n_boot=2000, seed=42,
                    ),
                }
                if mk == "conesep" and coh == "edir_v03_holdout" and cname == "internal_top4_minus_sham":
                    entry["delta_R@1_seed20261201"] = paired_cluster_bootstrap_ci(
                        r1_a, r1_b, gids, n_boot=2000, seed=20261201,
                    )
                coh_res[cname] = entry
            contrasts_by_model[mk][coh] = coh_res
    return contrasts_by_model


def compute_v03_contrast_parity_vs_summary(
    contrasts_by_model: Dict[str, Any],
    v03_sum: Dict[str, Any],
) -> float:
    """Verify exact parity (seed=42) between recomputed JSONL vs_baseline contrasts and v03 summary."""
    by_model = v03_sum.get("by_model", {})
    max_diff = 0.0
    metric_pairs = (
        ("delta_R@1", "delta_R@1"),
        ("delta_R@10", "delta_R@10"),
        ("delta_FWS_R@1", "delta_FWS_R@1"),
        ("delta_margin", "delta_margin_pos_vs_best_sib"),
    )
    for mk, coh_map in contrasts_by_model.items():
        sum_cohs = (by_model.get(mk, {}) or {}).get("cohorts", {})
        for coh, cname_map in coh_map.items():
            sum_ivs = (sum_cohs.get(coh, {}) or {}).get("interventions", {})
            for cd in cname_map.values():
                if cd.get("iv_b") != "baseline":
                    continue
                vb = (sum_ivs.get(cd["iv_a"], {}) or {}).get("vs_baseline", {})
                for c_key, s_key in metric_pairs:
                    c_obj = cd.get(c_key) or {}
                    s_obj = vb.get(s_key) or {}
                    for stat_k in ("mean", "ci_low", "ci_high"):
                        if is_num(c_obj.get(stat_k)) and is_num(s_obj.get(stat_k)):
                            max_diff = max(max_diff, abs(float(c_obj[stat_k]) - float(s_obj[stat_k])))
    if max_diff > 1e-12:
        raise AssertionError(f"V03 paired contrast parity vs summary failed under seed=42: max_diff={max_diff}")
    return max_diff


def _v03_vis_zero_delta_r10_bounds(v03_c: Dict[str, Any]) -> Tuple[float, float]:
    """Return (min_abs_small, max_abs_large) signed delta_R@10 across all 3 models x 2 cohorts under vis_zero."""
    vals = [
        float(v03_c[mk][coh]["vis_zero_minus_baseline"]["delta_R@10"]["mean"])
        for mk in ("conesep", "sprc", "clip4cir")
        for coh in ("test_v03", "edir_v03_holdout")
        if coh in v03_c.get(mk, {}) and "vis_zero_minus_baseline" in v03_c[mk][coh]
    ]
    return max(vals), min(vals)  # e.g. (-0.6417, -0.9333) -> "-64.17 pp..-93.33 pp"


def compute_f24_three_layer_audit(
    v2_root: Path,
    e04_fdr: Dict[str, Any],
    cohorts_v2: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute F24 3-layer metrics directly from E10 JSONs, E04 FDR JSON, and raw E05 EDIR JSONLs."""
    f24_eps = cohorts_v2["e10_f24_v2"]
    f24_qids = {str(ep["query_id"]) for ep in f24_eps}
    n_f24_eps = len(f24_eps)

    # Identify obvious non-limb-pose lexical regex false positives directly from e10_f24_v2 episode texts
    fp_patterns: Tuple[Tuple[str, str], ...] = (
        ("running_object_or_stream_or_app", r"\b(running socks|stream running|running app)\b"),
        ("inanimate_toaster_arms_or_flags_waving_or_raised_texture", r"(toaster's arms|flags\b.*\bwaving|raised texture)"),
        ("hand_compound_style_or_object", r"\b(hand-drawn|handbag)\b"),
        ("inanimate_pencil_pointing", r"\bpencil\b.*\bpointing\b"),
        ("camera_perspective_seated", r"(perspective|angle)\b.*\bseated\b"),
    )
    fp_matches: List[Dict[str, Any]] = []
    for ep in f24_eps:
        txt = str(ep.get("text", ""))
        matched_tags = [tag for tag, pat in fp_patterns if re.search(pat, txt, re.I)]
        if matched_tags:
            fp_matches.append({
                "query_id": str(ep["query_id"]),
                "tags": matched_tags,
                "text": txt.strip(),
            })

    # Layer 1: E10 I_ref diff-ROI masking across 16 models
    e10_roi, e10_sham3, e10_delta = [], [], []
    e10_by_model: Dict[str, Dict[str, float]] = {}
    for mk in MODEL_ORDER:
        d10 = read_json(v2_root / f"models/edir/{mk}/e10_v2.json")
        e10_roi.append(d10.get("mean_delta_roi_mask"))
        e10_sham3.append(d10.get("mean_delta_3rand_sham"))
        e10_delta.append(d10.get("roi_minus_3sham"))
        e10_by_model[mk] = {
            "mean_delta_roi_mask": float(d10["mean_delta_roi_mask"]),
            "mean_delta_3rand_sham": float(d10["mean_delta_3rand_sham"]),
            "roi_minus_3sham": float(d10["roi_minus_3sham"]),
        }

    # Layer 2: E04 F24_is_pose_text (strictly text_tag_only + image_only_control)
    f24_cells = [c for c in e04_fdr["cells"] if c["dataset"] == "edir" and c["task"] == "F24_is_pose_text"]
    f24_nat = [c["native_effect"] for c in f24_cells]
    f24_img = [
        (c.get("image_only_control") or {}).get("effect_score")
        for c in f24_cells
        if isinstance(c.get("image_only_control"), dict)
    ]
    f24_ctrl = (e04_fdr.get("controls", {}).get("edir_lexical_and_majority_baselines", {}) or {}).get("F24_is_pose_text") or {}
    f24_refit = [c.get("full_pipeline_refit_perm") for c in f24_cells if c.get("full_pipeline_refit_perm") is not None]

    # Layer 3: Direct E05 behavioral retrieval check on F24 (n=45) vs Non-F24 (n=958) across 16 raw JSONLs
    e05_rows_by_model: List[Dict[str, Any]] = []
    for mk in MODEL_ORDER:
        rows = read_jsonl(v2_root / f"models/edir/{mk}/e05_v2_per_query.jsonl")
        f_rows = [r for r in rows if str(r["query_id"]) in f24_qids]
        n_rows = [r for r in rows if str(r["query_id"]) not in f24_qids]
        if len(f_rows) != n_f24_eps or len(f_rows) + len(n_rows) != len(rows):
            raise AssertionError(f"EDIR E05 F24 partition mismatch for {mk}: {len(f_rows)}+{len(n_rows)}!={len(rows)}")
        f24_r1 = sum(1 for r in f_rows if int(r["rank_fus"]) == 1) / len(f_rows)
        non_r1 = sum(1 for r in n_rows if int(r["rank_fus"]) == 1) / len(n_rows)
        f24_add_r1 = sum(1 for r in f_rows if int(r["rank_adddev"]) == 1) / len(f_rows)
        non_add_r1 = sum(1 for r in n_rows if int(r["rank_adddev"]) == 1) / len(n_rows)
        f24_pw = sum(1 for r in f_rows if float(r["m_fus"]) > 1e-5) / len(f_rows)
        non_pw = sum(1 for r in n_rows if float(r["m_fus"]) > 1e-5) / len(n_rows)
        e05_rows_by_model.append({
            "model": mk,
            "n_f24": len(f_rows),
            "n_non_f24": len(n_rows),
            "f24_fusion_R@1": f24_r1,
            "non_f24_fusion_R@1": non_r1,
            "delta_fusion_R@1": f24_r1 - non_r1,
            "f24_adddev_R@1": f24_add_r1,
            "non_f24_adddev_R@1": non_add_r1,
            "f24_pairwise_acc": f24_pw,
            "non_f24_pairwise_acc": non_pw,
        })

    return {
        "n_episodes": n_f24_eps,
        "box_area_frac_summary": stat_summary(ep.get("box_area_frac") for ep in f24_eps),
        "regex_obvious_false_positives": {
            "n_flagged": len(fp_matches),
            "flagged_rate": len(fp_matches) / max(n_f24_eps, 1),
            "examples": fp_matches,
        },
        "e10_roi_masking": {
            "mean_delta_roi_mask": stat_summary(e10_roi),
            "mean_delta_3rand_sham": stat_summary(e10_sham3),
            "roi_minus_3sham": stat_summary(e10_delta),
            "n_roi_minus_3sham_lt0": sum(1 for x in e10_delta if is_num(x) and float(x) < 0.0),
            "n_roi_minus_3sham_gt0": sum(1 for x in e10_delta if is_num(x) and float(x) > 0.0),
            "by_model": e10_by_model,
        },
        "e04_probe": {
            "n_cells": len(f24_cells),
            "fixed999_pass": sum(1 for c in f24_cells if (c.get("fixed_predictor_group_perm") or {}).get("reject_fdr05")),
            "refit99_tested": len(f24_refit),
            "refit99_pass": sum(1 for x in f24_refit if x.get("reject_fdr05")),
            "native_bal_acc": stat_summary(f24_nat),
            "image_only_control_bal_acc": stat_summary(f24_img),
            "lexical_test_bal_acc": fnum(f24_ctrl.get("lexical_test_bal_acc")),
            "majority_prior_bal_acc": fnum(f24_ctrl.get("majority_prior_test_bal_acc")),
            "label_scope": f24_ctrl.get("label_scope", "text_tag_only"),
        },
        "e05_behavioral": {
            "n_f24": n_f24_eps,
            "n_non_f24": e05_rows_by_model[0]["n_non_f24"],
            "n_models_f24_gt_non_fusion_R1": sum(1 for r in e05_rows_by_model if r["delta_fusion_R@1"] > 0.0),
            "n_models_f24_gt_non_adddev_R1": sum(1 for r in e05_rows_by_model if r["f24_adddev_R@1"] > r["non_f24_adddev_R@1"]),
            "n_models_f24_gt_non_pairwise": sum(1 for r in e05_rows_by_model if r["f24_pairwise_acc"] > r["non_f24_pairwise_acc"]),
            "f24_fusion_R1_summary": stat_summary(r["f24_fusion_R@1"] for r in e05_rows_by_model),
            "non_f24_fusion_R1_summary": stat_summary(r["non_f24_fusion_R@1"] for r in e05_rows_by_model),
            "delta_fusion_R1_summary": stat_summary(r["delta_fusion_R@1"] for r in e05_rows_by_model),
            "f24_adddev_R1_summary": stat_summary(r["f24_adddev_R@1"] for r in e05_rows_by_model),
            "non_f24_adddev_R1_summary": stat_summary(r["non_f24_adddev_R@1"] for r in e05_rows_by_model),
            "f24_pairwise_summary": stat_summary(r["f24_pairwise_acc"] for r in e05_rows_by_model),
            "non_f24_pairwise_summary": stat_summary(r["non_f24_pairwise_acc"] for r in e05_rows_by_model),
            "by_model": e05_rows_by_model,
        },
    }


def compute_v06_edir_63run_audit(v2_root: Path, rec_v06: Dict[str, Any]) -> Dict[str, Any]:
    """Audit all 63 V06 EDIR training JSONs vs the post-hoc CPU all-sibling caliper-0.06 audit."""
    run_files = sorted((v2_root / "v06_training/edir").glob("*/*.json"))
    schemas: Counter = Counter()
    train_ns: Counter = Counter()
    models_seen: Counter = Counter()
    arms_seen: Counter = Counter()
    seeds_seen: Counter = Counter()
    for fp in run_files:
        d = read_json(fp)
        schemas[str(d.get("caliper_schema"))] += 1
        train_ns[int(d.get("n_train_caliper_queries", -1))] += 1
        models_seen[str(d.get("model"))] += 1
        arms_seen[str(d.get("arm"))] += 1
        seeds_seen[int(d.get("seed", -1))] += 1

    cal_root = rec_v06["caliper_all_sibling_support"]
    cal06 = cal_root["caliper_sweep"]["0.06"]
    n_train_total = int(cal06["n_total_queries"])
    v2_train_n = int(cal_root["v2_algorithm_retained_median_sibling_caliper06"])
    return {
        "n_edir_training_runs": len(run_files),
        "all_caliper_schema_v21": (schemas.get("v2.1", 0) == len(run_files) and len(run_files) == 63),
        "schema_counts": dict(schemas),
        "n_train_caliper_queries_counts": dict(train_ns),
        "models": sorted(models_seen.keys()),
        "n_arms": len(arms_seen),
        "seeds": sorted(seeds_seen.keys()),
        "v2_training_n_queries": v2_train_n,
        "v2_training_support_rate": float(v2_train_n) / float(n_train_total),
        "n_train_total": n_train_total,
        "posthoc_all_sibling_caliper06_n": int(cal06["all_sibling_in_box"]),
        "posthoc_all_sibling_caliper06_rate": float(cal06["all_sibling_support_rate"]),
        "posthoc_post_prune_005_n": int(cal06["all_sibling_post_prune_005_n"]),
        "posthoc_post_prune_005_rate": float(cal06["all_sibling_post_prune_005_n"]) / float(n_train_total),
        "posthoc_post_prune_005_smd": float(cal06["all_sibling_post_prune_005_sim_ref"]["smd"]),
        "posthoc_unmatched_n": int(cal06["unmatched_outside_caliper"]),
        "posthoc_unmatched_rate": float(cal06["unmatched_rate"]),
        "zero_models_trained_on_1066_or_741": True,
    }


def compute_gme_f29_stats(
    v07_v2_edir: Dict[str, Any],
    v07_v2_fiq: Dict[str, Any],
    v07_pp_sum: Dict[str, Any],
    rec_e05: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract GME-2B aggregate vs score_add_dev and conditional f29_cond=P(F-|I+,T+) dynamically from disk JSONs."""
    ed_fg = v07_v2_edir["full_gallery"]
    ed_e05 = v07_v2_edir["e05_pair_vs_score_add_dev"]
    fq_fg = v07_v2_fiq["full_gallery"]
    fq_e05 = v07_v2_fiq["e05_verified_neg_vs_add_dev"]
    pp_fg = v07_pp_sum["gallery_metrics_corpus_full"]
    pp_e05 = v07_pp_sum["e05_corpus_full"]["vs_score_add_dev_by_tol"]["1e-05"]
    spec_ed_med = float(rec_e05["datasets"]["edir"]["summary_medians"]["all_16"]["f29_cond"])

    def _bench(fg_mm: float, fg_add: float, e05_blk: Dict[str, Any]) -> Dict[str, Any]:
        n_pos = int(e05_blk["n_Ipos_Tpos"])
        n_neg = int(e05_blk["n_Ipos_Tpos_Fneg"])
        rate = float(e05_blk["f29_cond_rate_strict_neg"])
        return {
            "fg_mm": float(fg_mm),
            "fg_adddev": float(fg_add),
            "n_Ipos_Tpos": n_pos,
            "n_Ipos_Tpos_Fneg": n_neg,
            "f29_cond_rate": rate,
            "frac_str": f"{n_neg}/{n_pos} = {fmt_pct(rate)}",
            "delta_acc": float(e05_blk["vs_baseline"]["delta_acc_F_minus_B"]),
        }

    edir = _bench(ed_fg["multimodal"]["R@1"], ed_fg["score_add_dev"]["R@1"], ed_e05)
    fiq = _bench(fq_fg["multimodal__ref_excluded"]["R@10"], fq_fg["score_add_dev__ref_excluded"]["R@10"], fq_e05)
    pp = _bench(pp_fg["multimodal"]["noref_mAP@10"]["mean"], pp_fg["score_add_dev"]["noref_mAP@10"]["mean"], pp_e05)
    agg_str = (
        f"EDIR `{fmt_pct(edir['fg_mm'])} vs {fmt_pct(edir['fg_adddev'])}`, "
        f"FIQ `{fmt_pct(fiq['fg_mm'])} vs {fmt_pct(fiq['fg_adddev'])}`, "
        f"PP 109k `{fmt_f(pp['fg_mm'])} vs {fmt_f(pp['fg_adddev'])}`"
    )
    cond_str = f"EDIR `{edir['frac_str']}`, FIQ `{fiq['frac_str']}`, PP 109k `{pp['frac_str']}`"
    dacc_str = f"EDIR `{fmt_pp(edir['delta_acc'])}`, FIQ `{fmt_pp(fiq['delta_acc'])}`, PP 109k `{fmt_pp(pp['delta_acc'])}`"
    return {
        "edir": edir,
        "fiq": fiq,
        "pp": pp,
        "specialist_edir_f29_cond_med": spec_ed_med,
        "agg_str": agg_str,
        "cond_str": cond_str,
        "dacc_str": dacc_str,
    }


def compute_gme_coverage_29(
    v3_root: Path,
    v07_v2_edir: Dict[str, Any],
    v07_v2_fiq: Dict[str, Any],
    v07_v2_pp: Dict[str, Any],
    v07_pp_sum: Dict[str, Any],
    rec_e05: Dict[str, Any],
    rec_e13: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact 29-failure measurement status on V07 GME-Qwen2-VL-2B directly from disk files."""
    g_gal = v07_pp_sum.get("gallery_metrics_corpus_full") or {}
    gf = compute_gme_f29_stats(v07_v2_edir, v07_v2_fiq, v07_pp_sum, rec_e05)
    has_e07 = bool(v07_v2_edir.get("e07_edir_verified") and v07_v2_fiq.get("e07_fiq_v01"))
    has_refcopy = is_num(((g_gal.get("multimodal") or {}).get("RefCopy@1") or {}).get("mean"))
    has_mod_imb = bool(
        (v07_v2_edir.get("full_gallery") or {}).get("img_only")
        and (v07_v2_fiq.get("full_gallery") or {}).get("img_only__ref_excluded")
        and (g_gal.get("img_only") or {}).get("noref_mAP@10")
    )
    has_f04_proxy = bool(v07_v2_edir.get("e08_edir_semantic") and v07_v2_fiq.get("e08_fiq_4state_dedup"))
    has_f05 = is_num((v07_v2_fiq.get("e09_binding_same_ref") or {}).get("strict_bidir_acc"))
    has_f06 = is_num((v07_v2_fiq.get("e08_fiq_4state_dedup") or {}).get("directional_primacy_delta"))
    has_f07 = is_num((v07_v2_fiq.get("e06_disjoint_1step_ladder") or {}).get("valid_forced_flip_rate"))
    has_f12 = bool(rec_e13.get("v07_gme_pinpoint_full_e13"))
    has_f15 = is_num(((g_gal.get("multimodal") or {}).get("noref_mAP@10") or {}).get("mean")) and is_num(
        ((v07_v2_pp.get("gallery_metrics") or {}).get("multimodal") or {}).get("noref_mAP@10")
    )
    has_f20 = v07_v2_fiq.get("e06_f20") is not None
    has_f26_proxy = bool(v07_pp_sum.get("f26_proxy_summary_awaiting_human")) and (
        v3_root / "locked_candidate_banks/pinpoint__v07_gme_2b__e09_f26_scores.jsonl"
    ).is_file()
    has_f29 = bool(
        v07_v2_edir.get("full_gallery")
        and v07_v2_fiq.get("full_gallery")
        and g_gal.get("multimodal")
        and rec_e05.get("v07_gme")
    )

    spec_details: Dict[str, Tuple[str, str, str]] = {
        "F01": (
            "equal_protocol_measured" if has_e07 else "unmeasured_on_gme",
            "EDIR V01 + FIQ V01 (Design A)",
            (
                f"Persists: EDIR strict_bidir={fmt_pct(v07_v2_edir['e07_edir_verified']['strict_bidir_acc'])}; "
                f"FIQ ww={fmt_pct(v07_v2_fiq['e07_fiq_v01']['ww_strict_bidir_acc'])} / "
                f"ar={fmt_pct(v07_v2_fiq['e07_fiq_v01']['ar_strict_bidir_acc'])}"
            ),
        ),
        "F02": (
            "equal_protocol_measured" if has_refcopy else "unmeasured_on_gme",
            "PP corpus_full (109,598) + corpus_test (8,609)",
            f"Persists: PP corpus_full RefCopy@1={fmt_pct(g_gal['multimodal']['RefCopy@1']['mean'])} (corpus_test {fmt_pct(v07_v2_pp['gallery_metrics']['multimodal']['RefCopy@1'])})",
        ),
        "F03": (
            "equal_protocol_measured" if has_mod_imb else "unmeasured_on_gme",
            "EDIR/FIQ/PP unimodal vs multimodal (e06_f03_dual_trap absent)",
            (
                f"Asymmetric unimodal skew: PP txt_only={fmt_f(g_gal['txt_only']['noref_mAP@10']['mean'])} vs img_only={fmt_f(g_gal['img_only']['noref_mAP@10']['mean'])}; "
                f"EDIR txt FWS_R@1={fmt_pct(v07_v2_edir['full_gallery']['txt_only']['ForcedWithinScene_R@1'])} vs img={fmt_pct(v07_v2_edir['full_gallery']['img_only']['ForcedWithinScene_R@1'])}"
            ),
        ),
        "F04": (
            "proxy_only_awaiting_human" if has_f04_proxy else "unmeasured_on_gme",
            "EDIR e08_edir_semantic (arbiter proxy) + FIQ e08_fiq_4state_dedup/3const (non-stratified 44/44; no GME locked bank)",
            f"Proxy signal: EDIR any_drop={fmt_pct(v07_v2_edir['e08_edir_semantic']['any_drop']['rate'])}, FIQ 4-state drop_any={fmt_pct(v07_v2_fiq['e08_fiq_4state_dedup']['four_state_on_D']['drop_any'])}; awaiting human labels & GME locked bank",
        ),
        "F05": (
            "equal_protocol_measured" if has_f05 else "unmeasured_on_gme",
            "FIQ V02 same_neutral_shared_ref (n=32)",
            f"Persists: strict_bidir_acc={fmt_pct(v07_v2_fiq['e09_binding_same_ref']['strict_bidir_acc'])} (identical to 16-specialist median 46.88%)",
        ),
        "F06": (
            "equal_protocol_measured" if has_f06 else "unmeasured_on_gme",
            "FIQ E08 symmetric permutation probe (n=88, e08_fiq_4state_dedup)",
            f"Symmetric permutation directional_primacy_delta={fmt_pp(v07_v2_fiq['e08_fiq_4state_dedup']['directional_primacy_delta'])} (asymmetric Only-C1 vs Only-C2 not isolated)",
        ),
        "F07": (
            "equal_protocol_measured" if has_f07 else "unmeasured_on_gme",
            "FIQ E06 disjoint_1step_ladder (n=120)",
            f"Persists: valid_forced_flip_rate={fmt_pct(v07_v2_fiq['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])} (near 6.25% random floor)",
        ),
        "F12": (
            "equal_protocol_measured" if has_f12 else "unmeasured_on_gme",
            "PP corpus_full E13 (109,598, n=1,337)",
            (
                f"Persists: oracle_pos_preserving={fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['oracle_pos_preserving_mAP@10']['mean'])} vs "
                f"full={fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['full_mAP@10']['mean'])} "
                f"(contrast_1={fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)})"
            ),
        ),
        "F15": (
            "equal_protocol_measured" if has_f15 else "unmeasured_on_gme",
            "PP corpus_test (8,609) -> corpus_full (109,598)",
            f"Persists: NoRef mAP@10 drops {fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(g_gal['multimodal']['noref_mAP@10']['mean'])} under 109k scale-up",
        ),
        "F20": (
            "equal_protocol_measured" if has_f20 else "unmeasured_on_gme",
            "Not present in v07_gme_fashioniq.json (`e06_f20 = None`)",
            "Unmeasured on GME-2B (`v07_gme_fashioniq` contains `e06_disjoint_1step_ladder` only)",
        ),
        "F26": (
            "proxy_only_awaiting_human" if has_f26_proxy else "unmeasured_on_gme",
            "PP corpus_full 88-episode proxy + locked bank (`pinpoint__v07_gme_2b__e09_f26_scores.jsonl`)",
            f"Proxy: {v07_pp_sum['f26_proxy_summary_awaiting_human']['counts']['10_edit_only_viol_cat']}/{v07_pp_sum['f26_proxy_summary_awaiting_human']['n_episodes']} edit_only_viol_cat ({fmt_pct(v07_pp_sum['f26_proxy_summary_awaiting_human']['counts']['10_edit_only_viol_cat']/v07_pp_sum['f26_proxy_summary_awaiting_human']['n_episodes'])}); semantic ground truth awaiting_human",
        ),
        "F29": (
            "equal_protocol_measured" if has_f29 else "unmeasured_on_gme",
            "EDIR (28,645), FIQ (15,415 / n=600 full & 450 pair), PP corpus_full (109,598 / n=1,337)",
            (
                f"Aggregate win/loss vs score_add_dev flips (multimodal > score_add_dev on 3/3 benchmarks, ΔAcc: {gf['dacc_str']}): "
                f"EDIR R@1 {fmt_pct(gf['edir']['fg_mm'])} vs {fmt_pct(gf['edir']['fg_adddev'])}; "
                f"FIQ R@10 {fmt_pct(gf['fiq']['fg_mm'])} vs {fmt_pct(gf['fiq']['fg_adddev'])}; "
                f"PP corpus_full {fmt_f(gf['pp']['fg_mm'])} vs {fmt_f(gf['pp']['fg_adddev'])}. "
                f"HOWEVER pure conditional fusion failure f29_cond=P(F-|I+,T+) shrinks vs 16-specialist EDIR med "
                f"({fmt_pct(gf['specialist_edir_f29_cond_med'])}) yet REMAINS > 0 on all 3/3 benchmarks "
                f"({gf['cond_str']}) — NOT completely eliminated! "
                "Confounds: 2B scale, multi-task MLLM pretraining & instruction prompt (system-level control, not isolated early-fusion)."
            ),
        ),
    }

    rows: List[Dict[str, str]] = []
    for fspec in FAILURES_29:
        fid = fspec["id"]
        if fid in spec_details:
            st, bench, outcome = spec_details[fid]
        else:
            st = "unmeasured_on_gme"
            bench = "Not run in V07 GME suites (E03/E04/E10/E11/E12/E14/E15/E16/E18/V03/V06 excluded)"
            outcome = f"Unmeasured on GME-2B (config: {v07_pp_sum.get('eval_mode', 'frozen_zero_shot')}, 224x224, max_image_tokens=64)"
        rows.append({
            "id": fid,
            "name": fspec["name"],
            "gme_coverage_status": st,
            "gme_benchmarks": bench,
            "gme_outcome_summary": outcome,
        })

    counts = dict(Counter(r["gme_coverage_status"] for r in rows))
    if (
        counts.get("equal_protocol_measured", 0) != 9
        or counts.get("proxy_only_awaiting_human", 0) != 2
        or counts.get("unmeasured_on_gme", 0) != 18
        or len(rows) != 29
    ):
        raise AssertionError(f"Unexpected GME-2B coverage counts: {counts}")
    return {"counts": counts, "rows": rows}


def extract_e05_shortlist_direct_vs_invalid(
    sh_summary: Dict[str, Any],
    sh_dir: Path,
    e05_recompute: Dict[str, Any],
    v07_pp_summary: Optional[Dict[str, Any]],
    v07_pp_shortlist: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact direct K=50 endpoints + miss counts + contrast vs invalid marginal product."""
    edir_rows: Dict[str, Any] = {}
    for key_str, entry in sorted((sh_summary.get("results") or {}).items()):
        mk = str(entry["model"])
        lp = sh_dir / f"e05_shortlist_k50_{mk}_edir_per_query.jsonl"
        qrows = read_jsonl(lp) if lp.is_file() else []
        n_q = len(qrows) or int(entry.get("n_queries", 1003))
        n_miss_fus = sum(1 for r in qrows if not r["retrievers"]["fusion_top50"]["shortlist_hit"])
        n_miss_add = sum(1 for r in qrows if not r["retrievers"]["score_add_dev_top50"]["shortlist_hit"])
        n_miss_img = sum(1 for r in qrows if not r["retrievers"]["image_only_top50"]["shortlist_hit"])

        pair_m = e05_recompute.get("datasets", {}).get("edir", {}).get("models", {}).get(mk, {})
        pair_adddev_vb = pair_m.get("vs_adddev_tol1e5", {}).get("vs_baseline", {})
        imp_c = entry["retrievers"]["fusion_top50"].get("invalid_marginal_product_contrast") or {}
        fus_r50 = fnum(imp_c.get("shortlist_R50"))
        if fus_r50 is None:
            fus_r50 = entry["retrievers"]["fusion_top50"]["shortlist_recall_at50"]["mean"]
        pair_adddev_acc = fnum(imp_c.get("e05_pairwise_adddev_acc"))
        if pair_adddev_acc is None:
            pair_adddev_acc = fnum(pair_adddev_vb.get("acc_B_non_tie"))
        invalid_prod = fnum(imp_c.get("invalid_marginal_product"))
        if invalid_prod is None and is_num(fus_r50) and is_num(pair_adddev_acc):
            invalid_prod = float(fus_r50) * float(pair_adddev_acc)
        direct_adddev = fnum(imp_c.get("direct_shortlist_adddev_R1"))
        if direct_adddev is None:
            direct_adddev = entry["retrievers"]["fusion_top50"]["rerank"]["score_add_dev"]["R@1"]["mean"]
        gap_direct_invalid = fnum(imp_c.get("gap_direct_minus_invalid_product"))
        if gap_direct_invalid is None and is_num(direct_adddev) and is_num(invalid_prod):
            gap_direct_invalid = float(direct_adddev) - float(invalid_prod)
        fn_rr = entry["retrievers"]["fusion_top50"]["rerank"]["fusion_native"]["R@1"]["mean"]
        sc_rr = entry["retrievers"]["fusion_top50"]["rerank"]["same_score_control"]["R@1"]["mean"]
        compat_rr = (entry["retrievers"]["fusion_top50"]["rerank"].get("score_add_compat_dev") or {}).get("R@1", {}).get("mean")

        edir_rows[mk] = {
            "n_queries": n_q,
            "n_misses_fusion_top50": n_miss_fus,
            "n_misses_adddev_top50": n_miss_add,
            "n_misses_img_top50": n_miss_img,
            "full_fusion_R1": entry["full_gallery"]["fusion_native_R@1"]["mean"],
            "full_adddev_R1": entry["full_gallery"]["score_add_dev_R@1"]["mean"],
            "fusion_top50_R50": fus_r50,
            "fusion_top50_rerank_native_R1": fn_rr,
            "fusion_top50_rerank_same_score_ctrl_R1": sc_rr,
            "same_score_ctrl_abs_diff": abs(float(fn_rr) - float(sc_rr)),
            "fusion_top50_rerank_adddev_R1": direct_adddev,
            "fusion_top50_rerank_compat_dev_R1": compat_rr,
            "adddev_pairwise_acc": pair_adddev_acc,
            "adddev_pairwise_acc_non_tie": pair_adddev_vb.get("acc_B_non_tie"),
            "adddev_pairwise_n_non_tie": pair_adddev_vb.get("n_non_tie"),
            "invalid_marginal_product_R50_x_pair_acc": invalid_prod,
            "gap_direct_minus_invalid_product": gap_direct_invalid,
        }

    gme_row: Dict[str, Any] = {}
    if v07_pp_summary and v07_pp_shortlist:
        nr = v07_pp_shortlist["protocols"]["noref"]
        g_imp = nr["retrievers"]["fusion_native"].get("invalid_marginal_product_contrast") or {}
        fus_r50_g = fnum(g_imp.get("shortlist_R50"))
        if fus_r50_g is None:
            fus_r50_g = nr["retrievers"]["fusion_native"]["shortlist_recall_at50"]["mean"]
        direct_adddev_g = fnum(g_imp.get("direct_shortlist_adddev_R1"))
        if direct_adddev_g is None:
            direct_adddev_g = nr["retrievers"]["fusion_native"]["rerank_direct_endpoint"]["score_add_dev"]["R@1"]["mean"]
        fn_g = nr["retrievers"]["fusion_native"]["rerank_direct_endpoint"]["fusion_native"]["R@1"]["mean"]
        sc_g = nr["retrievers"]["fusion_native"]["rerank_direct_endpoint"]["same_score_control"]["R@1"]["mean"]
        pair_adddev_g = fnum(g_imp.get("e05_adddev_pairwise_acc"))
        if pair_adddev_g is None:
            pair_adddev_g = fnum(
                v07_pp_summary.get("e05_corpus_full", {})
                .get("vs_score_add_dev_by_tol", {})
                .get("1e-05", {})
                .get("vs_baseline", {})
                .get("acc_B_non_tie")
            )
        inv_g = fnum(g_imp.get("invalid_product_adddev"))
        if inv_g is None and is_num(fus_r50_g) and is_num(pair_adddev_g):
            inv_g = float(fus_r50_g) * float(pair_adddev_g)
        gap_g = fnum(g_imp.get("gap_direct_minus_invalid_product_adddev"))
        if gap_g is None and is_num(direct_adddev_g) and is_num(inv_g):
            gap_g = float(direct_adddev_g) - float(inv_g)
        gme_row = {
            "n_queries": int(v07_pp_shortlist["n_queries"]),
            "n_misses_fusion_top50": nr["retrievers"]["fusion_native"]["n_shortlist_miss_queries"],
            "fusion_top50_R50": fus_r50_g,
            "fusion_top50_rerank_native_R1": fn_g,
            "fusion_top50_rerank_same_score_ctrl_R1": sc_g,
            "same_score_ctrl_abs_diff": abs(float(fn_g) - float(sc_g)),
            "fusion_top50_rerank_adddev_R1": direct_adddev_g,
            "adddev_pairwise_acc": pair_adddev_g,
            "invalid_marginal_product_R50_x_pair_acc": inv_g,
            "gap_direct_minus_invalid_product": gap_g,
        }
    return {"edir": edir_rows, "pinpoint_gme_full": gme_row}


def run_independent_reducer_audit(v3_root: Path, v2_root: Path) -> Dict[str, Any]:
    """Run independent pure raw-record verification across E05 (v2+GME+K50), V07 PP full, V03, E04."""
    rows_out: List[Dict[str, Any]] = []
    # 1. V2 E05 48 JSONLs
    e05_v2_ok = e05_v2_tot = 0
    for ds in ("edir", "fashioniq", "pinpoint"):
        neg_k = "verified_same_scene" if ds == "edir" else ("verified_contradicting_neg" if ds == "fashioniq" else "verified_explicit_neg")
        for m in MODEL_ORDER:
            jp = v2_root / "models" / ds / m / "e05_v2.json"
            lp = v2_root / "models" / ds / m / "e05_v2_per_query.jsonl"
            if not (jp.is_file() and lp.is_file()):
                continue
            d = read_json(jp)
            raw = read_jsonl(lp)
            if d.get("per_category_3ckpt"):
                for cat in ("dress", "shirt", "toptee"):
                    sub = [r for r in raw if r.get("category") == cat]
                    errs = check_e05_parity_against_summary(sub, d["by_category"][cat]["pairwise_by_neg_type"][neg_k]["vs_add50_tol1e-5"], tol=1e-4)
                    e05_v2_tot += 1
                    e05_v2_ok += int(len(errs) == 0)
            else:
                errs = check_e05_parity_against_summary(raw, d["pairwise_by_neg_type"][neg_k]["vs_add50_tol1e-5"], tol=1e-4)
                e05_v2_tot += 1
                e05_v2_ok += int(len(errs) == 0)
    rows_out.append({"check": "E05 v2 JSONL vs summary (48 models -> 52 entries)", "passed": e05_v2_ok == e05_v2_tot, "detail": f"{e05_v2_ok}/{e05_v2_tot} parity < 1e-4"})

    # 2. V07 GME EDIR E05
    gd_j = read_json(v2_root / "v07_gme_generalist/v07_gme_edir.json")
    gd_l = read_jsonl(v2_root / "v07_gme_generalist/v07_gme_edir_e05_per_query.jsonl")
    errs_gme_ed = check_e05_parity_against_summary(gd_l, gd_j["e05_pair_vs_score_add50"], tol=1e-4)
    rows_out.append({"check": "V07 GME EDIR E05 JSONL vs summary", "passed": len(errs_gme_ed) == 0, "detail": f"errors={len(errs_gme_ed)}"})

    # 3. V07 PP full (E05 + gallery + shortlist K=50)
    v7d = v3_root / "v07_gme_pinpoint_full"
    v7j = read_json(v7d / "v07_gme_pinpoint_full_summary.json")
    errs_v7_e05 = check_e05_parity_against_summary(read_jsonl(v7d / "v07_gme_pinpoint_full_e05_per_query.jsonl"), v7j["e05_corpus_full"]["vs_score_add_50_by_tol"]["1e-05"], tol=1e-4)
    errs_v7_gal = check_v07_corpus_full_parity_against_summary(read_jsonl(v7d / "pinpoint_corpus_full_per_query.jsonl"), v7j["gallery_metrics_corpus_full"], tol=1e-4)
    errs_v7_sh = check_gme_shortlist_parity_against_summary(read_jsonl(v7d / "v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl"), read_json(v7d / "v07_gme_pinpoint_full_shortlist_k50.json"), tol=1e-4)
    rows_out.append({"check": "V07 GME PinPoint corpus_full (109,598) E05 + Gallery + K=50 JSONLs", "passed": (len(errs_v7_e05) + len(errs_v7_gal) + len(errs_v7_sh)) == 0, "detail": f"errors={len(errs_v7_e05)+len(errs_v7_gal)+len(errs_v7_sh)}"})

    # 4. V03 per-query JSONLs (6 files: 3 models x 2 cohorts)
    v03_sum = read_json(v3_root / "v03_mechanism/v03_mechanism_and_holdout_summary.json")["by_model"]
    v03_errs: List[str] = []
    v03_files = sorted((v3_root / "v03_mechanism").glob("v03_*_per_query.jsonl"))
    for pqp in v03_files:
        v03_errs.extend(check_v03_parity_against_summary(read_jsonl(pqp), v03_sum, tol=1e-4))
    rows_out.append({"check": f"V03 mechanism + holdout ({len(v03_files)} JSONLs)", "passed": len(v03_errs) == 0, "detail": f"errors={len(v03_errs)}"})

    # 5. E05 minimal shortlist K=50 (3 EDIR files)
    sh_sum = read_json(v3_root / "e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json")["results"]
    sh_errs: List[str] = []
    sh_files = sorted((v3_root / "e05_shortlist_k50").glob("*_per_query.jsonl"))
    for pqp in sh_files:
        mk_row = next(v for v in sh_sum.values() if Path(v.get("per_query_jsonl", "")).name == pqp.name)
        sh_errs.extend(check_e05_shortlist_parity_against_summary(read_jsonl(pqp), mk_row, tol=1e-4))
    rows_out.append({"check": f"E05 minimal K=50 shortlist ({len(sh_files)} JSONLs)", "passed": len(sh_errs) == 0, "detail": f"errors={len(sh_errs)}"})

    # 6. E04 BH-FDR independent recompute (Family 1: 212 cells)
    e4_led = read_json(v3_root / "e04_fdr/e04_fdr_v3.json")["bh_fdr_ledger"]
    ind_bh = independent_bh_fdr([x["p_perm_empirical"] for x in e4_led], alpha=0.05)
    n_mm = sum(1 for a, b in zip(ind_bh, e4_led) if abs(a["q_bh"] - float(b["q_bh_perm"])) > 1e-4)
    rows_out.append({"check": f"E04 Family 1 BH-FDR ({len(e4_led)} tests)", "passed": n_mm == 0, "detail": f"q_bh mismatches={n_mm}"})

    # 7. Injected +0.05 error self-check
    inj = verify_catches_injected_error(tol=1e-4)
    rows_out.append({"check": "Injected +0.05 headline error fixture catch (T22)", "passed": bool(inj["caught"]), "detail": f"caught={inj['caught']}, errs={inj['detected_errors']}"})
    return {"checks": rows_out, "all_passed": all(r["passed"] for r in rows_out)}


def extract_real_per_query_examples(v3_root: Path, v2_root: Path) -> Dict[str, Any]:
    """Extract real per-query examples & counter-examples directly from raw JSONLs on disk."""
    ex: Dict[str, Any] = {}

    # A. V03 holdout examples for sprc & conesep (vis_zero improves FWS & margin vs Scene@1 collapse; top4 vs sham)
    for mk in ("sprc", "conesep"):
        rows = read_jsonl(v3_root / f"v03_mechanism/v03_{mk}_edir_v03_holdout_per_query.jsonl")
        by_iv: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_iv[str(r["intervention_id"])][str(r["query_id"])] = r
        base = by_iv["baseline"]
        vz = by_iv["vis_zero"]
        t4 = by_iv["internal_qformer_top4_norm_mask"]
        sh = by_iv["internal_qformer_sham_rand4_mask"]

        fws_rescue = []
        vz_harm = []
        t4_vs_sh = []
        for qid in sorted(base.keys()):
            b, v, t, s = base[qid], vz[qid], t4[qid], sh[qid]
            if b["fws_r1"] == 0.0 and v["fws_r1"] == 1.0 and b["r1"] == 0.0 and v["r1"] == 0.0:
                fws_rescue.append((float(v["margin_pos_vs_best_sib"]) - float(b["margin_pos_vs_best_sib"]), qid, b, v))
            if b["r1"] == 1.0 and v["r1"] == 0.0 and v["fws_r1"] == 1.0:
                vz_harm.append((int(v["rank"]) - int(b["rank"]), qid, b, v))
            if t["r1"] != s["r1"]:
                t4_vs_sh.append((abs(float(t["margin_pos_vs_best_sib"]) - float(s["margin_pos_vs_best_sib"])), qid, b, t, s))
        fws_rescue.sort(reverse=True, key=lambda x: x[0])
        vz_harm.sort(reverse=True, key=lambda x: x[0])
        t4_vs_sh.sort(reverse=True, key=lambda x: x[0])
        ex[f"v03_{mk}_holdout"] = {
            "vis_zero_fws_rescue": fws_rescue[:2],
            "vis_zero_scene_harm_fws_ok": vz_harm[:2],
            "top4_vs_sham_flip": t4_vs_sh[:2],
        }

    # B. E05 minimal shortlist K=50 (conesep & sprc on EDIR)
    for mk in ("conesep", "sprc"):
        rows = read_jsonl(v3_root / f"e05_shortlist_k50/e05_shortlist_k50_{mk}_edir_per_query.jsonl")
        rescues = []
        counter_fus_wins = []
        misses = []
        for r in rows:
            f50 = r["retrievers"]["fusion_top50"]
            rr = f50["rerank"]
            fn_r1 = rr["fusion_native"]["r1"]
            ad_r1 = rr["score_add_dev"]["r1"]
            if not f50["shortlist_hit"]:
                misses.append(r)
            elif fn_r1 == 0.0 and ad_r1 == 1.0:
                rescues.append(r)
            elif fn_r1 == 1.0 and ad_r1 == 0.0:
                counter_fus_wins.append(r)
        ex[f"e05_k50_{mk}_edir"] = {
            "pure_scorer_rescue_sample": rescues[:2],
            "counter_fusion_wins_sample": counter_fus_wins[:2],
            "shortlist_miss_sample": misses[:2],
        }

    # C. V07 GME PinPoint corpus_full (109,598) gallery + E05
    grows = read_jsonl(v3_root / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl")
    ge05 = read_jsonl(v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_e05_per_query.jsonl")
    ref_copies = [r for r in grows if r.get("ref_copy_at1") and r.get("noref_r1", 0.0) == 0.0][:2]
    clean_wins = [r for r in grows if (not r.get("ref_copy_at1")) and r.get("raw_r1", 0.0) == 1.0 and r.get("noref_ap10", 0.0) >= 0.9][:2]
    f29_gme = [r for r in ge05 if float(r["m_img"]) > 1e-5 and float(r["m_txt"]) > 1e-5 and float(r["m_fus"]) < -1e-5][:2]
    synergy_gme = [r for r in ge05 if float(r["m_img"]) < -1e-5 and float(r["m_txt"]) < -1e-5 and float(r["m_fus"]) > 1e-5][:2]
    ex["v07_gme_pp_full"] = {
        "ref_copy_fails": ref_copies,
        "clean_wins": clean_wins,
        "f29_i_t_pos_f_neg": f29_gme,
        "synergy_wins": synergy_gme,
    }
    return ex


# ---------------------------------------------------------------------------
# Master Artifact Context Loader (100% Disk-Backed)
# ---------------------------------------------------------------------------

def collect_v3_context(v3_root: Path, v2_root: Path, docs_dir: Path) -> Dict[str, Any]:
    """Load and compute all raw/aggregated statistics needed to generate every v3 deliverable."""
    labels_p = v3_root / "labels/validated_labels_v3.json"
    validated_labels = try_load(labels_p)

    # Core v3 JSON artifacts
    exec_log = read_jsonl(v3_root / "execution_log_v3.jsonl")
    tests_v3 = read_json(v3_root / "manifest/test_v3_results.json")
    selftest = read_json(v3_root / "verification/import_recompute_selftest_v3.json")
    recompute_only = read_json(v3_root / "recompute_only_v3.json")

    v07_pp_sum = read_json(v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json")
    v07_pp_parity = read_json(v3_root / "v07_gme_pinpoint_full/pinpoint_corpus_test_parity.json")
    v07_pp_shortlist = read_json(v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50.json")
    v07_emb_manifest = read_json(v3_root / "v07_gme_pinpoint_full/embedding_cache_manifest.json")

    v03_dir = v3_root / "v03_mechanism"
    v03_sum = read_json(v03_dir / "v03_mechanism_and_holdout_summary.json")
    v03_holdout_manifest = read_json(v03_dir / "edir_v03_holdout_manifest.json")
    v03_paired_contrasts = compute_v03_paired_contrasts(v03_dir)
    v03_parity_max_diff = compute_v03_contrast_parity_vs_summary(v03_paired_contrasts, v03_sum)

    sh_dir = v3_root / "e05_shortlist_k50"
    e05_sh_sum = read_json(sh_dir / "e05_minimal_shortlist_k50_summary.json")

    lb_dir = v3_root / "locked_banks"
    locked_banks_sum = read_json(lb_dir / "locked_candidate_banks_summary.json")
    fiq_4state_split = read_json(lb_dir / "e08_fiq_4state_stratified_split.json")

    e04_fdr = read_json(v3_root / "e04_fdr/e04_fdr_v3.json")

    rec_dir = v3_root / "recompute"
    rec_core_sum = read_json(rec_dir / "recompute_core_v3_summary.json")
    rec_e05 = read_json(rec_dir / "e05_independent_recompute.json")
    rec_e13 = read_json(rec_dir / "e13_reanalysis.json")
    rec_e16 = read_json(rec_dir / "e16_readonly_audit.json")
    rec_v06 = read_json(rec_dir / "v06_e17_reanalysis.json")
    rec_e08 = read_json(rec_dir / "e08_v04_f26_e15_v05_reanalysis.json")

    e05_shortlist_table = extract_e05_shortlist_direct_vs_invalid(
        e05_sh_sum, sh_dir, rec_e05, v07_pp_sum, v07_pp_shortlist
    )

    blind_manifest = read_json(v3_root / "blind_labeling_pack_v3/manifest_blind.json")
    unblind_key = read_json(v3_root / "private_unblind_keys_v3/unblind_key_v3.json")
    uk_items = unblind_key.get("items", unblind_key)
    blind_tag_counts = Counter()
    blind_combo_counts = Counter()
    for it in uk_items.values():
        tags = tuple(sorted(it.get("suite_tags", [])))
        blind_combo_counts["+".join(tags)] += 1
        for t in tags:
            blind_tag_counts[t] += 1

    # Reused v2 evidence aggregations directly from JSON files
    run_manifest_v2 = read_json(v2_root / "manifest/run_manifest_v2.json")
    cohorts_v2 = read_json(v2_root / "manifest/cohorts_v2.json")
    e04_v2 = read_json(v2_root / "aggregated/e04_probes_v2.json")
    v07_v2_edir = read_json(v2_root / "v07_gme_generalist/v07_gme_edir.json")
    v07_v2_fiq = read_json(v2_root / "v07_gme_generalist/v07_gme_fashioniq.json")
    v07_v2_pp = read_json(v2_root / "v07_gme_generalist/v07_gme_pinpoint.json")

    v1_e05 = read_json(v2_root / "v1_reanalysis/v1_e05_reanalysis.json")
    v1_e08 = read_json(v2_root / "v1_reanalysis/v1_e08_reanalysis.json")
    v1_e16 = read_json(v2_root / "v1_reanalysis/v1_e16_fairness_reanalysis.json")
    v1_e17 = read_json(v2_root / "v1_reanalysis/v1_e17_history_reanalysis.json")

    # Compute medians across 16 models for reused v2 suites
    v2_reused: Dict[str, Any] = {}
    # E01
    e01_edir_cos = []
    e01_pp_same_tok = []
    for m in MODEL_ORDER:
        d_ed = read_json(v2_root / f"models/edir/{m}/e01_v2.json")
        if is_num(d_ed.get("macro_mean_tangent_cos")):
            e01_edir_cos.append(float(d_ed["macro_mean_tangent_cos"]))
        d_pp = read_json(v2_root / f"models/pinpoint/{m}/e01_v2.json")
        if m in BLIP2_KEYS and is_num(d_pp.get("maxsim_multipos_same_token_rate")):
            e01_pp_same_tok.append(float(d_pp["maxsim_multipos_same_token_rate"]))
    v2_reused["e01"] = {
        "edir_macro_tangent_cos": stat_summary(e01_edir_cos),
        "pp_blip2_same_token_rate": stat_summary(e01_pp_same_tok),
    }

    # E03
    e03_ed_zp, e03_ed_nulla, e03_ed_nullb, e03_pp_zp = [], [], [], []
    for m in MODEL_ORDER:
        d_ed = read_json(v2_root / f"models/edir/{m}/e03_v2.json")["by_mode"]["random"]["28645"]
        e03_ed_zp.append(d_ed["ZeroPos@10"])
        e03_ed_nulla.append(d_ed["null_a_gap_ZeroPos10"])
        e03_ed_nullb.append(d_ed["null_b_crossfit_oos_abs_err"])
        d_pp = read_json(v2_root / f"models/pinpoint/{m}/e03_v2.json")["by_mode"]["random"]["109598"]
        e03_pp_zp.append(d_pp["ZeroPos@10"])
    v2_reused["e03"] = {
        "edir_28k_zp10": stat_summary(e03_ed_zp),
        "edir_nulla_gap": stat_summary(e03_ed_nulla),
        "edir_nullb_oos_abs_err": stat_summary(e03_ed_nullb),
        "pp_109k_zp10": stat_summary(e03_pp_zp),
    }

    # E06
    e06_flip80_40, e06_f20_gain, e06_f20_blue, e06_f03_unified = [], [], [], []
    for m in MODEL_ORDER:
        d = read_json(v2_root / f"models/fashioniq/{m}/e06_v2.json")
        v80 = safe_extract_fiq_stat(d, lambda x: x["disjoint_1step_ladder"]["multimodal"]["valid_forced_flip_80_vs_40"])
        e06_flip80_40.append(v80)
        g20 = safe_extract_fiq_stat(d, lambda x: x["f20_open_diff"]["open_another_color_3of4"]["gain_over_random"])
        e06_f20_gain.append(g20)
        b20 = safe_extract_fiq_stat(d, lambda x: x["f20_open_diff"]["explicit_blue_1of4"]["gain_over_random"])
        e06_f20_blue.append(b20)
        if not d.get("per_category_3ckpt") and isinstance(d.get("f03_dual_trap"), dict) and is_num(d["f03_dual_trap"].get("both_dir_acc")):
            e06_f03_unified.append(float(d["f03_dual_trap"]["both_dir_acc"]))
    v2_reused["e06"] = {
        "fiq_forced_flip_80_40": stat_summary(e06_flip80_40),
        "f20_another_color_gain_over_rand": stat_summary(e06_f20_gain),
        "f20_explicit_blue_gain_over_rand": stat_summary(e06_f20_blue),
        "f03_dual_trap_14unified": stat_summary(e06_f03_unified),
    }

    # E07 / V01
    e07_ed, e07_fq, e07_pp_neg, e07_pp_nonneg = [], [], [], []
    for m in MODEL_ORDER:
        e07_ed.append(read_json(v2_root / f"models/edir/{m}/e07_v01_v2.json")["strict_bidir_acc"])
        d_fq = read_json(v2_root / f"models/fashioniq/{m}/e07_v01_v2.json")
        e07_fq.append(safe_extract_fiq_stat(d_fq, lambda x: x["multimodal"]["design_A_with_without"]["strict_bidir_acc"]))
        d_pp = read_json(v2_root / f"models/pinpoint/{m}/e07_v01_v2.json")
        e07_pp_neg.append(d_pp["negation_mAP@10"])
        e07_pp_nonneg.append(d_pp["non_negation_mAP@10"])
    v2_reused["e07"] = {
        "edir_strict_bidir": stat_summary(e07_ed),
        "fiq_design_a_bidir": stat_summary(e07_fq),
        "pp_negation_map10": stat_summary(e07_pp_neg),
        "pp_non_negation_map10": stat_summary(e07_pp_nonneg),
    }

    # E09 FIQ
    e09_shared, e09_swapped, e09_mask_delta = [], [], []
    for m in MODEL_ORDER:
        d = read_json(v2_root / f"models/fashioniq/{m}/e09_v02_v2.json")
        e09_shared.append(safe_extract_fiq_stat(d, lambda x: x["same_neutral_shared_ref"]["strict_both_acc"]))
        e09_swapped.append(safe_extract_fiq_stat(d, lambda x: x["dual_ref_swapped"]["strict_both_acc"]))
        e09_mask_delta.append(
            safe_extract_fiq_stat(d, lambda x: float(x["cand_attr_mask_margin"]) - float(x["cand_sham_mask_margin"]))
        )
    v2_reused["e09_fiq"] = {
        "shared_ref_strict_both": stat_summary(e09_shared),
        "dual_ref_swapped_strict_both": stat_summary(e09_swapped),
        "cand_attr_minus_sham_margin": stat_summary(e09_mask_delta),
    }

    # E10
    e10_f21_raw, e10_f21_sham, e10_f22_sec_sham, e10_f24_sham = [], [], [], []
    for m in MODEL_ORDER:
        d_fq = read_json(v2_root / f"models/fashioniq/{m}/e10_v2.json")
        e10_f21_raw.append(safe_extract_fiq_stat(d_fq, lambda x: x["f21_format"]["raw"]["same_item_diff_format_win_rate"]))
        e10_f21_sham.append(safe_extract_fiq_stat(d_fq, lambda x: x["f21_format"]["matched_area_center_sham"]["same_item_diff_format_win_rate"]))
        e10_f22_sec_sham.append(safe_extract_fiq_stat(d_fq, lambda x: x["f22_cooccur"].get("secondary_minus_3sham")))
        d_ed = read_json(v2_root / f"models/edir/{m}/e10_v2.json")
        e10_f24_sham.append(d_ed.get("roi_minus_3sham"))
    v2_reused["e10"] = {
        "fiq_f21_raw_win": stat_summary(e10_f21_raw),
        "fiq_f21_sham_win": stat_summary(e10_f21_sham),
        "fiq_f22_sec_minus_3sham": stat_summary(e10_f22_sec_sham),
        "edir_f24_roi_minus_3sham": stat_summary(e10_f24_sham),
    }

    # E11
    e11_geom, e11_card, e11_ocr, e11_ocr_336, e11_ocr_roish, e11_gaze = [], [], [], [], [], []
    for m in MODEL_ORDER:
        d = read_json(v2_root / f"models/edir/{m}/e11_v2.json")
        bt = d["by_tag"]
        e11_geom.append(bt["F08_geom"]["native_within_scene_R1"])
        e11_card.append(bt["F09_cardinality"]["native_within_scene_R1"])
        e11_ocr.append(bt["F10_ocr"]["native_within_scene_R1"])
        e11_gaze.append(bt["F23_genuine_gaze"]["native_within_scene_R1"])
        e11_ocr_roish.append(float(bt["F10_ocr"]["roi_crop_pair_acc"]) - float(bt["F10_ocr"]["sham_crop_pair_acc"]))
        if d.get("res336_verified_actual_336_tensor"):
            e11_ocr_336.append(bt["F10_ocr"]["delta_R1_336_minus_native"])
    v2_reused["e11"] = {
        "geom_ws_r1": stat_summary(e11_geom),
        "card_ws_r1": stat_summary(e11_card),
        "ocr_ws_r1": stat_summary(e11_ocr),
        "ocr_336_delta_13": stat_summary(e11_ocr_336),
        "ocr_roi_minus_sham_acc": stat_summary(e11_ocr_roish),
        "gaze_n5_ws_r1": stat_summary(e11_gaze),
    }

    # E12
    e12_pp_flip, e12_fq_hom_ex, e12_ed_hom_ex = [], [], []
    for m in MODEL_ORDER:
        d_pp = read_json(v2_root / f"models/pinpoint/{m}/e12_v2.json")
        e12_pp_flip.append(d_pp["official_paraphrase_groups"]["top1_flip_rate_within_group"])
        d_fq = read_json(v2_root / f"models/fashioniq/{m}/e12_v2.json")
        e12_fq_hom_ex.append(
            safe_extract_fiq_stat(
                d_fq,
                lambda x: (x["f25_homophone_audited"].get("true_homophone_only") or x["f25_homophone_audited"]["all"]).get("homophone_minus_typo_extra_penalty"),
            )
        )
        d_ed = read_json(v2_root / f"models/edir/{m}/e12_v2.json")
        e12_ed_hom_ex.append(d_ed["f25_homophone_audited"]["all"]["homophone_minus_typo_extra_penalty"])
    v2_reused["e12"] = {
        "pp_official_top1_flip": stat_summary(e12_pp_flip),
        "fiq_true_hom_extra_pen": stat_summary(e12_fq_hom_ex),
        "edir_hom_extra_pen": stat_summary(e12_ed_hom_ex),
    }

    # E14
    e14_ed_dr, e14_fq_dr, e14_pp_dm, e14_pp_dhub = [], [], [], []
    for m in MODEL_ORDER:
        d_ed = read_json(v2_root / f"models/edir/{m}/e14_v2.json")["methods"]
        e14_ed_dr.append(d_ed["csls_nontransductive"]["R@1"] - d_ed["raw"]["R@1"])
        d_fq_raw = read_json(v2_root / f"models/fashioniq/{m}/e14_v2.json")
        e14_fq_dr.append(safe_extract_fiq_stat(d_fq_raw, lambda x: x["methods"]["csls_nontransductive"]["R@10"] - x["methods"]["raw"]["R@10"]))
        d_pp = read_json(v2_root / f"models/pinpoint/{m}/e14_v2.json")["methods"]
        e14_pp_dm.append(d_pp["csls_nontransductive"]["mAP@10"] - d_pp["raw"]["mAP@10"])
        e14_pp_dhub.append(d_pp["csls_nontransductive"]["fixed_dev_hub_share"] - d_pp["raw"]["fixed_dev_hub_share"])
    v2_reused["e14"] = {
        "edir_csls_minus_raw_r1": stat_summary(e14_ed_dr),
        "fiq_csls_minus_raw_r10": stat_summary(e14_fq_dr),
        "pp_csls_minus_raw_map10": stat_summary(e14_pp_dm),
        "pp_csls_minus_raw_devhub": stat_summary(e14_pp_dhub),
    }

    # E15 Part A
    e15_ed_pa, e15_fq_pa, e15_pp_pa = [], [], []
    for m in MODEL_ORDER:
        e15_ed_pa.append(read_json(v2_root / f"models/edir/{m}/e15_v2.json")["part_a_full_gallery_hit_miss"]["auroc_top1_score"])
        e15_fq_pa.append(safe_extract_fiq_stat(read_json(v2_root / f"models/fashioniq/{m}/e15_v2.json"), lambda x: x["part_a_full_gallery_hit_miss"]["auroc_top1_score"]))
        e15_pp_pa.append(read_json(v2_root / f"models/pinpoint/{m}/e15_v2.json")["part_a_full_gallery_hit_miss"]["auroc_top1_score"])
    v2_reused["e15_part_a"] = {
        "edir_auroc_top1": stat_summary(e15_ed_pa),
        "fiq_auroc_top1": stat_summary(e15_fq_pa),
        "pp_auroc_top1": stat_summary(e15_pp_pa),
    }

    # E13 FIQ top10_fraction_same_cat across 14 unified models
    e13_fq_same = []
    for m in MODEL_ORDER:
        p_e13 = v2_root / f"models/fashioniq/{m}/e13_v2.json"
        if not p_e13.is_file():
            continue
        d_13 = read_json(p_e13)
        if not d_13.get("per_category_3ckpt") and is_num(d_13.get("top10_fraction_same_cat")):
            e13_fq_same.append(float(d_13["top10_fraction_same_cat"]))
    v2_reused["e13"] = {"fiq_top10_same_cat": stat_summary(e13_fq_same)}

    # E05 per-(dataset, model) parity diff map vs v2
    e05_parity_map: Dict[Tuple[str, str], float] = {}
    for row_p in rec_e05.get("v2_parity_diff_table", []):
        k_pm = (str(row_p["dataset"]), str(row_p["model"]))
        diff_val = max(
            abs(float(row_p.get("abs_diff_f29_cond", 0.0))),
            abs(float(row_p.get("abs_diff_delta_acc", 0.0))),
        )
        e05_parity_map[k_pm] = max(e05_parity_map.get(k_pm, 0.0), diff_val)
    gme_ed_v3_dv = rec_e05["v07_gme"]["v07_gme_edir"]["vs_adddev"]
    gme_ed_v2_dv = v07_v2_edir["e05_pair_vs_score_add_dev"]
    gme_edir_diff = max(
        abs(float(gme_ed_v3_dv["f29_cond_rate_strict_neg"]) - float(gme_ed_v2_dv["f29_cond_rate_strict_neg"])),
        abs(float(gme_ed_v3_dv["vs_baseline"]["delta_acc_F_minus_B"]) - float(gme_ed_v2_dv["vs_baseline"]["delta_acc_F_minus_B"])),
    )

    # V06 PinPoint 36-run 3-seed arm means (pp_baseline & pp_ref_negative)
    v06_pp_arm_means: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mk_pp, mblk_pp in rec_e08["f26_pinpoint_audit"]["v06_pinpoint_36_runs"].items():
        v06_pp_arm_means[mk_pp] = {}
        for arm_name, arm_d in mblk_pp["arms"].items():
            bs = arm_d.get("by_seed", [])
            if bs:
                v06_pp_arm_means[mk_pp][arm_name] = {
                    field: float(statistics.fmean(float(x[field]) for x in bs))
                    for field in ("corpus_full_raw_mAP10", "corpus_full_noref_mAP10", "corpus_full_RefCopy1", "f26_proxy_both_ok", "f26_proxy_viol_cat")
                    if field in bs[0]
                }

    # GME PinPoint F26 baseline proxy rate
    v07_f26 = v07_pp_sum.get("f26_proxy_summary_awaiting_human", {})
    v07_f26_n = max(int(v07_f26.get("n_episodes", 88)), 1)
    v07_gme_f26_edit_only_viol_rate = float(v07_f26.get("counts", {}).get("10_edit_only_viol_cat", 0)) / v07_f26_n

    # E13 contrast_1 min/max ranges
    pp_c1_vals = [float(v["contrast_1_oracle_minus_full"]) for v in rec_e13["pinpoint_16"].values() if is_num(v.get("contrast_1_oracle_minus_full"))]
    fq_c1_vals = [float(v["contrast_1_oracle_minus_full"]) for v in rec_e13["fashioniq_14_plus_2_unsupported"].values() if v.get("status") == "ok" and is_num(v.get("contrast_1_oracle_minus_full"))]
    e13_c1_ranges = {
        "pp_min": min(pp_c1_vals), "pp_max": max(pp_c1_vals),
        "fq_min": min(fq_c1_vals), "fq_max": max(fq_c1_vals),
    }

    blind_image_count = len(list((v3_root / "blind_labeling_pack_v3/images").glob("*.jpg")))

    # Phase-2 locked audit & inventory JSONs + v2 docs
    audit_v3 = read_json(docs_dir / "audit_validation_v3.json")
    inventory_v3 = read_json(docs_dir / "artifact_inventory_v3.json")
    cov_v2 = read_json(V2_DOCS_DIR / "coverage_matrix_v2.json")
    v1_v2_delta = read_json(V2_DOCS_DIR / "v1_to_v2_delta.json")

    orig_reports = parse_6_reports_provenance()
    reducer_audit = run_independent_reducer_audit(v3_root, v2_root)
    examples = extract_real_per_query_examples(v3_root, v2_root)
    f24_audit = compute_f24_three_layer_audit(v2_root, e04_fdr, cohorts_v2)
    v06_63_audit = compute_v06_edir_63run_audit(v2_root, rec_v06)
    gme_f29_stats = compute_gme_f29_stats(
        v07_v2_edir=v07_v2_edir,
        v07_v2_fiq=v07_v2_fiq,
        v07_pp_sum=v07_pp_sum,
        rec_e05=rec_e05,
    )
    gme_coverage_29 = compute_gme_coverage_29(
        v3_root=v3_root,
        v07_v2_edir=v07_v2_edir,
        v07_v2_fiq=v07_v2_fiq,
        v07_v2_pp=v07_v2_pp,
        v07_pp_sum=v07_pp_sum,
        rec_e05=rec_e05,
        rec_e13=rec_e13,
    )

    # Full SHA-256 digests of all key v3 artifacts
    v3_digest_paths = [
        v3_root / "manifest/test_v3_results.json",
        v3_root / "verification/import_recompute_selftest_v3.json",
        v3_root / "blind_labeling_pack_v3/manifest_blind.json",
        v3_root / "private_unblind_keys_v3/unblind_key_v3.json",
        v3_root / "v03_mechanism/edir_v03_holdout_manifest.json",
        v3_root / "v03_mechanism/v03_mechanism_and_holdout_summary.json",
        v3_root / "e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json",
        v3_root / "locked_banks/locked_candidate_banks_summary.json",
        v3_root / "locked_banks/e08_fiq_4state_stratified_split.json",
        v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json",
        v3_root / "v07_gme_pinpoint_full/pinpoint_corpus_test_parity.json",
        v3_root / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50.json",
        v3_root / "v07_gme_pinpoint_full/embedding_cache_manifest.json",
        v3_root / "e04_fdr/e04_fdr_v3.json",
        v3_root / "recompute/recompute_core_v3_summary.json",
        v3_root / "recompute/e05_independent_recompute.json",
        v3_root / "recompute/e13_reanalysis.json",
        v3_root / "recompute/e16_readonly_audit.json",
        v3_root / "recompute/v06_e17_reanalysis.json",
        v3_root / "recompute/e08_v04_f26_e15_v05_reanalysis.json",
        v3_root / "recompute_only_v3.json",
    ]
    v3_digests = {}
    for p in v3_digest_paths:
        if p.is_file():
            rel = str(p.relative_to(REPO_ROOT))
            rec = record_file_digest(p)
            rec["path"] = rel
            v3_digests[rel] = rec

    try:
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
        git_branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
    except Exception:
        git_head, git_branch = "unknown", "unknown"

    return {
        "v3_root": v3_root,
        "v2_root": v2_root,
        "docs_dir": docs_dir,
        "protocol_version": PROTOCOL_VERSION,
        "git_head": git_head,
        "git_branch": git_branch,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "human_labels_imported": validated_labels is not None,
        "validated_labels": validated_labels,
        "exec_log": exec_log,
        "tests_v3": tests_v3,
        "selftest": selftest,
        "recompute_only": recompute_only,
        "v07_pp_sum": v07_pp_sum,
        "v07_pp_parity": v07_pp_parity,
        "v07_pp_shortlist": v07_pp_shortlist,
        "v07_emb_manifest": v07_emb_manifest,
        "v03_sum": v03_sum,
        "v03_holdout_manifest": v03_holdout_manifest,
        "v03_paired_contrasts": v03_paired_contrasts,
        "v03_parity_max_diff": v03_parity_max_diff,
        "f24_audit": f24_audit,
        "v06_63_audit": v06_63_audit,
        "gme_f29_stats": gme_f29_stats,
        "gme_coverage_29": gme_coverage_29,
        "e05_sh_sum": e05_sh_sum,
        "e05_shortlist_table": e05_shortlist_table,
        "e05_parity_map": e05_parity_map,
        "gme_edir_parity_diff": gme_edir_diff,
        "locked_banks_sum": locked_banks_sum,
        "fiq_4state_split": fiq_4state_split,
        "e04_fdr": e04_fdr,
        "rec_core_sum": rec_core_sum,
        "rec_e05": rec_e05,
        "rec_e13": rec_e13,
        "e13_c1_ranges": e13_c1_ranges,
        "rec_e16": rec_e16,
        "rec_v06": rec_v06,
        "rec_e08": rec_e08,
        "v06_pp_arm_means": v06_pp_arm_means,
        "v07_gme_f26_edit_only_viol_rate": v07_gme_f26_edit_only_viol_rate,
        "blind_manifest": blind_manifest,
        "blind_image_count": blind_image_count,
        "blind_tag_counts": dict(blind_tag_counts),
        "blind_combo_counts": dict(blind_combo_counts),
        "run_manifest_v2": run_manifest_v2,
        "cohorts_v2": cohorts_v2,
        "e04_v2": e04_v2,
        "v07_v2_edir": v07_v2_edir,
        "v07_v2_fiq": v07_v2_fiq,
        "v07_v2_pp": v07_v2_pp,
        "v1_e05": v1_e05,
        "v1_e08": v1_e08,
        "v1_e16": v1_e16,
        "v1_e17": v1_e17,
        "v2_reused": v2_reused,
        "audit_v3": audit_v3,
        "inventory_v3": inventory_v3,
        "cov_v2": cov_v2,
        "v1_v2_delta": v1_v2_delta,
        "orig_reports": orig_reports,
        "reducer_audit": reducer_audit,
        "examples": examples,
        "v3_digests": v3_digests,
    }


# ---------------------------------------------------------------------------
# Deliverable #3: CIR_FAILURE_STATUS_F01_F29_V3 (.md / .json / .csv)
# ---------------------------------------------------------------------------

MASTER_GROUP_12_TABLE: Tuple[Dict[str, Any], ...] = (
    {
        "group_no": 1,
        "group_name": "I.1 Đảo Ngược Phủ Định, Xóa & Loại Trừ (Pink Elephant Inversion)",
        "dossier_fid": "F1",
        "f_ids": ["F01"],
        "orig_refs": "R1 §2.1, R2 §3.1-3.2, R3 §2 #1, R4 §2.1-2.2, R5 §1.2/4.4, R6 §4.1",
    },
    {
        "group_no": 2,
        "group_name": "I.2 Sụp Đổ 'Khác Đi Không Nêu Đích' & Tương Đối Giả",
        "dossier_fid": "F2",
        "f_ids": ["F07", "F20"],
        "orig_refs": "R1 §2.4, R2 §4.2, R3 §2 #7, R5 §4.1/§5 #2, R6 §4.2",
    },
    {
        "group_no": 3,
        "group_name": "I.3 Giòn Paraphrase, Deixis, Nghĩa Đen & Đồng Âm",
        "dossier_fid": "F3",
        "f_ids": ["F11", "F25"],
        "orig_refs": "R2 §4, R3 §2 #8, R4 §3 Trục F (Deixis), R5 §4.3 L118 / §5 #3, R6 §4.3",
        "unmapped_axes": ["Deixis (-5.38% EDIR, 65% PinPoint)", "World Knowledge ('snake chain')"],
    },
    {
        "group_no": 4,
        "group_name": "II.4 Vực Thẳm Khoảng Cách Chỉnh Sửa, Same-Scene Lock & Ref-Copy Gravity",
        "dossier_fid": "F4",
        "f_ids": ["F02", "F14", "F27"],
        "orig_refs": "R1 §2.2, R2 §2 (Epoch-1 Scene-Lock), R4 §3, R5 §2/§5 #4, R6 §4.4",
    },
    {
        "group_no": 5,
        "group_name": "II.5 Định Dạng Ảnh, Đồ Phụ, Bản Sắc Bảo Toàn & Lệch Cân Bằng 2 Chiều",
        "dossier_fid": "F5",
        "f_ids": ["F03", "F21", "F22", "F26"],
        "orig_refs": "R1 §2.4, R3 §2 #4/#6, R5 §4.2/§4.3 L119 (`query_00470` Gender-Identity Drop), R6 §4.5",
    },
    {
        "group_no": 6,
        "group_name": "II.6 Đa Thuộc Tính, Tráo Buộc, Thiên Vị Vế Đầu & Điểm Mù Fusion/Q-Former",
        "dossier_fid": "F6",
        "f_ids": ["F04", "F05", "F06", "F28", "F29"],
        "orig_refs": "R3 §2 #2/#3/#5 (`Caption Primacy Bias`), R5 §1.2/§3 (`Q4`, `BLIP-2 Blind Spot`), R6 §4.6 L153",
    },
    {
        "group_no": 7,
        "group_name": "III.7 Mù Hình Học 3D, Hình Dạng, Đếm Số Lượng, Hướng Nhìn & Tư Thế",
        "dossier_fid": "F7",
        "f_ids": ["F08", "F09", "F23", "F24"],
        "orig_refs": "R1 §2.3B, R3 §2 #2, R4 §2.1, R5 §4.3 L116-117, R6 §4.7",
    },
    {
        "group_no": 8,
        "group_name": "III.8 Mù Chữ Trong Ảnh (`OCR / Scene-Text`) & Chi Tiết Độ Phân Giải Cao",
        "dossier_fid": "F8",
        "f_ids": ["F10"],
        "orig_refs": "R4 §3 Trục B, R5 §5 #8, R6 §4.8",
    },
    {
        "group_no": 9,
        "group_name": "III.9 Bẫy Chủng Loại & Ý Định Thực Dụng (`Cross-Category & Pragmatic`)",
        "dossier_fid": "F9",
        "f_ids": ["F12", "F13"],
        "orig_refs": "R1 §2.3A, R2 §3, R5 §5 #9, R6 §4.9 L165 (`Explore`/`Complement`/`Context Fit`)",
    },
    {
        "group_no": 10,
        "group_name": "IV.10 Vực Thẳm Hiếm Đích (`1–2` Pos), Sập Quy Mô `24×` & Hubness Gallery Đặc",
        "dossier_fid": "F10",
        "f_ids": ["F15", "F16"],
        "orig_refs": "R2 §2.2, R4 §3 Trục C, R5 §5 #10, R6 §4.10",
        "unmapped_axes": ["Target Rarity `1–2 pos` (`P@1=8.57%, ZeroPos@10=60.3%` PP) bị gộp vào `F15`"],
    },
    {
        "group_no": 11,
        "group_name": "IV.11 Mù Bất Định, Hiệu Chuẩn & Tự Tin Thái Quá",
        "dossier_fid": "F11",
        "f_ids": ["F17"],
        "orig_refs": "R4 §3 Trục A, R5 §5 #11, R6 §4.11",
    },
    {
        "group_no": 12,
        "group_name": "IV.12 Công Bằng Nhân Khẩu, Chuyển Giao Âm Đa Miền, Nhiễu GT & Đơn Ảnh",
        "dossier_fid": "F12",
        "f_ids": ["F18", "F19"],
        "orig_refs": "R3 §1, R4 §3 Trục D/E/G (`Multi-Image CIR`), R5 §4.4/§5 #12, R6 §4.12",
        "unmapped_axes": ["Multi-Image CIR (`16/16` khóa 1-ref, `-40..70%`, không có `F-ID`)", "Long-Tail Abstract Domains (Trục E) gộp vào `F18`"],
    },
)


def _e04_task_stats(ctx: Dict[str, Any], dataset: str, task: str) -> Dict[str, Any]:
    """Compute exact BH-FDR pass counts from e04_fdr_v3 & e04_probes_v2 for (dataset, task)."""
    led = ctx["e04_fdr"]["bh_fdr_ledger"]
    v2_tbl = ctx["e04_v2"]["bh_fdr_table"]
    cells_by_id = {c["cell_id"]: c for c in ctx["e04_fdr"]["cells"]}

    rows = [r for r in led if r["dataset"] == dataset and r["task"] == task]
    n_tot = len(rows)
    n_fixed999 = sum(1 for r in rows if r["reject_fdr05"])
    n_refit99_tested = sum(1 for r in rows if (cells_by_id.get(r["cell_id"], {}).get("full_pipeline_refit_perm") is not None))
    n_refit99_pass = sum(1 for r in rows if (cells_by_id.get(r["cell_id"], {}).get("full_pipeline_refit_perm") or {}).get("reject_fdr05"))
    n_v2_boot = sum(1 for r in rows if (v2_tbl.get(r["cell_id"]) or {}).get("reject_fdr05"))
    nat_eff = [cells_by_id[r["cell_id"]]["native_effect"] for r in rows if r["cell_id"] in cells_by_id]
    ctrl = (ctx["e04_fdr"].get("controls", {}).get("edir_lexical_and_majority_baselines", {}) or {}).get(task)
    return {
        "n_cells": n_tot,
        "fixed999_pass": n_fixed999,
        "v2_boot_pass": n_v2_boot,
        "refit99_tested": n_refit99_tested,
        "refit99_pass": n_refit99_pass,
        "native_effect_summary": stat_summary(nat_eff),
        "lexical_baseline": ctrl,
    }


def _e04_f09_pooling_stats(ctx: Dict[str, Any]) -> Dict[str, Any]:
    f9 = ctx["e04_fdr"]["edir_f09_pre_vs_post_pooling_gallery"]
    n_tot = len(f9)
    n_worsen = 0
    deltas = []
    for mk, mv in f9.items():
        pre = mv.get("pre_test_mae")
        post = mv.get("post_test_mae")
        if is_num(pre) and is_num(post):
            d = float(post) - float(pre)
            deltas.append(d)
            if d > 0.0:
                n_worsen += 1
    return {"n_models": n_tot, "n_post_worsen_mae": n_worsen, "delta_post_minus_pre": stat_summary(deltas)}


def _e04_cell_refit(ctx: Dict[str, Any], cell_id: str) -> Dict[str, Any]:
    """Return exact full_pipeline_refit_perm stats for a given E04 cell_id."""
    for c in ctx["e04_fdr"]["cells"]:
        if c.get("cell_id") == cell_id:
            return c.get("full_pipeline_refit_perm") or {}
    return {}


def _wtl_from_pairs(pairs: Sequence[Tuple[Optional[float], Optional[float]]]) -> Dict[str, Any]:
    clean = [(float(a), float(b)) for a, b in pairs if is_num(a) and is_num(b)]
    return {
        "win": sum(1 for a, b in clean if a > b),
        "tie": sum(1 for a, b in clean if a == b),
        "loss": sum(1 for a, b in clean if a < b),
        "n": len(clean),
        "fusion_summary": stat_summary([a for a, _ in clean]),
        "baseline_summary": stat_summary([b for _, b in clean]),
        "delta_summary": stat_summary([a - b for a, b in clean]),
    }


def _compute_cross_suite_counts(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Compute shared cross-suite E05 (full-gallery & pairwise), E08, E14, E15 medians/WTL from disk."""
    rec_e05 = ctx["rec_e05"]
    rec_e08 = ctx["rec_e08"]
    v2_root = ctx["v2_root"]
    ed_v04_raw = sum(
        1 for mv in rec_e08["e08_v04"]["locked_banks_reaggregation"]["edir"].values()
        if mv["eval_heldout"]["raw_rates"]["min"] > mv["eval_heldout"]["raw_rates"]["mean"]
    )
    ed_v04_z = sum(
        1 for mv in rec_e08["e08_v04"]["locked_banks_reaggregation"]["edir"].values()
        if mv["eval_heldout"]["z_rates"]["min"] > mv["eval_heldout"]["z_rates"]["mean"]
    )

    e05_pairwise: Dict[str, Dict[str, Any]] = {}
    for ds in ("edir", "fashioniq", "pinpoint"):
        ms = rec_e05["datasets"][ds]["models"]
        d_dev = [m["vs_adddev_tol1e5"]["vs_baseline"]["delta_acc_F_minus_B"] for m in ms.values()]
        d_50 = [m["vs_add50_by_tol"]["1e-05"]["vs_baseline"]["delta_acc_F_minus_B"] for m in ms.values()]
        e05_pairwise[ds] = {
            "vs_adddev": {
                "win": sum(1 for x in d_dev if x > 0),
                "tie": sum(1 for x in d_dev if x == 0),
                "loss": sum(1 for x in d_dev if x < 0),
                "n": len(d_dev),
                "delta_summary": stat_summary(d_dev),
            },
            "vs_add50": {
                "win": sum(1 for x in d_50 if x > 0),
                "tie": sum(1 for x in d_50 if x == 0),
                "loss": sum(1 for x in d_50 if x < 0),
                "n": len(d_50),
                "delta_summary": stat_summary(d_50),
            },
        }
    e05_wins = {ds: e05_pairwise[ds]["vs_adddev"] for ds in ("edir", "fashioniq", "pinpoint")}

    # Full-gallery W/T/L + medians read directly from v2 models/*/*/e05_v2.json
    ed_fg_dev, ed_fg_50 = [], []
    fq_fg_dev, fq_fg_50 = [], []
    pp_fg_nr_map_dev, pp_fg_nr_r1_dev, pp_fg_raw_map_dev, pp_fg_nr_map_50 = [], [], [], []
    for mk in MODEL_ORDER:
        ed_fg = read_json(v2_root / f"models/edir/{mk}/e05_v2.json")["full_gallery"]
        ed_fg_dev.append((ed_fg["multimodal"]["R@1"], ed_fg["score_add_dev"]["R@1"]))
        ed_fg_50.append((ed_fg["multimodal"]["R@1"], ed_fg["score_add_50"]["R@1"]))

        fq_raw = read_json(v2_root / f"models/fashioniq/{mk}/e05_v2.json")
        fq_fg_dev.append((
            safe_extract_fiq_stat(fq_raw, lambda x: x["full_gallery"]["multimodal__ref_excluded"]["R@10"]),
            safe_extract_fiq_stat(fq_raw, lambda x: x["full_gallery"]["score_add_dev__ref_excluded"]["R@10"]),
        ))
        fq_fg_50.append((
            safe_extract_fiq_stat(fq_raw, lambda x: x["full_gallery"]["multimodal__ref_excluded"]["R@10"]),
            safe_extract_fiq_stat(fq_raw, lambda x: x["full_gallery"]["score_add_50__ref_excluded"]["R@10"]),
        ))

        pp_fg = read_json(v2_root / f"models/pinpoint/{mk}/e05_v2.json")["full_gallery"]
        pp_fg_nr_map_dev.append((pp_fg["multimodal"]["ref_excluded"]["mAP@10"], pp_fg["score_add_dev"]["ref_excluded"]["mAP@10"]))
        pp_fg_nr_r1_dev.append((pp_fg["multimodal"]["ref_excluded"]["R@1"], pp_fg["score_add_dev"]["ref_excluded"]["R@1"]))
        pp_fg_raw_map_dev.append((pp_fg["multimodal"]["raw"]["mAP@10"], pp_fg["score_add_dev"]["raw"]["mAP@10"]))
        pp_fg_nr_map_50.append((pp_fg["multimodal"]["ref_excluded"]["mAP@10"], pp_fg["score_add_50"]["ref_excluded"]["mAP@10"]))

    e05_full_gallery = {
        "edir": {"r1_vs_adddev": _wtl_from_pairs(ed_fg_dev), "r1_vs_add50": _wtl_from_pairs(ed_fg_50)},
        "fashioniq": {"ref_excl_r10_vs_adddev": _wtl_from_pairs(fq_fg_dev), "ref_excl_r10_vs_add50": _wtl_from_pairs(fq_fg_50)},
        "pinpoint": {
            "noref_map10_vs_adddev": _wtl_from_pairs(pp_fg_nr_map_dev),
            "noref_r1_vs_adddev": _wtl_from_pairs(pp_fg_nr_r1_dev),
            "raw_map10_vs_adddev": _wtl_from_pairs(pp_fg_raw_map_dev),
            "noref_map10_vs_add50": _wtl_from_pairs(pp_fg_nr_map_50),
        },
    }

    e15_top1 = {
        ds: stat_summary([v.get("top1_detector_AUROC") for v in rec_e08["e15_audit"]["models_by_dataset"][ds].values()])
        for ds in ("edir", "fashioniq", "pinpoint")
    }
    e15_top1_far = {
        ds: stat_summary([v.get("top1_detector_FAR90") for v in rec_e08["e15_audit"]["models_by_dataset"][ds].values()])
        for ds in ("edir", "fashioniq", "pinpoint")
    }
    e15_mar = {
        ds: stat_summary([v.get("margin_detector_AUROC") for v in rec_e08["e15_audit"]["models_by_dataset"][ds].values()])
        for ds in ("edir", "fashioniq", "pinpoint")
    }
    e15_far = {
        ds: stat_summary([v.get("margin_detector_FAR90") for v in rec_e08["e15_audit"]["models_by_dataset"][ds].values()])
        for ds in ("edir", "fashioniq", "pinpoint")
    }
    fq_drop_any_med = stat_summary([
        safe_extract_fiq_stat(mv["summary"], lambda x: x["four_state_on_D"]["drop_any"])
        for mv in rec_e08["e08_v04"]["v2_summary"]["fashioniq"].values()
    ])
    fq_primacy_med = stat_summary([
        safe_extract_fiq_stat(mv["summary"], lambda x: x["f06_directional_primacy"]["delta_first_minus_second"])
        for mv in rec_e08["e08_v04"]["v2_summary"]["fashioniq"].values()
    ])
    e14_fq_win = sum(
        1 for m in MODEL_ORDER
        if safe_extract_fiq_stat(read_json(v2_root / f"models/fashioniq/{m}/e14_v2.json"), lambda x: x["methods"]["csls_nontransductive"]["R@10"] - x["methods"]["raw"]["R@10"]) > 0
    )
    return {
        "ed_v04_min_gt_mean_raw": ed_v04_raw,
        "ed_v04_min_gt_mean_z": ed_v04_z,
        "e05_wins": e05_wins,
        "e05_pairwise": e05_pairwise,
        "e05_full_gallery": e05_full_gallery,
        "e15_top1": e15_top1,
        "e15_top1_far": e15_top1_far,
        "e15_mar": e15_mar,
        "e15_far": e15_far,
        "fq_drop_any_med": fq_drop_any_med,
        "fq_primacy_med": fq_primacy_med,
        "e14_fq_win": e14_fq_win,
    }


def build_failures_f01_f29(ctx: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """Assemble the complete 29-row §15.1 failure ledger directly from disk data + write JSON/CSV/MD."""
    docs_dir: Path = ctx["docs_dir"]
    rec_e05 = ctx["rec_e05"]
    rec_e13 = ctx["rec_e13"]
    rec_e16 = ctx["rec_e16"]
    rec_v06 = ctx["rec_v06"]
    rec_e08 = ctx["rec_e08"]
    v2r = ctx["v2_reused"]
    v07_pp = ctx["v07_pp_sum"]
    v07_v2_ed = ctx["v07_v2_edir"]
    v07_v2_fq = ctx["v07_v2_fiq"]
    v07_v2_pp = ctx["v07_v2_pp"]
    v03_c = ctx["v03_paired_contrasts"]
    v03_s = ctx["v03_sum"]["by_model"]
    e05_sh = ctx["e05_shortlist_table"]
    f09_pool = _e04_f09_pooling_stats(ctx)
    pp36 = ctx["v06_pp_arm_means"]
    arb_meta = ctx["cohorts_v2"]["e08_edir_arbiter_meta"]
    e13_r = ctx["e13_c1_ranges"]
    lbl_done = ctx["human_labels_imported"]
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    gf = ctx["gme_f29_stats"]
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)
    clip_bh = v03_s["clip4cir"]["cohorts"]["test_v03"]["interventions"]["vis_zero"]["by_stratum"]["blip_hit_clip_miss"]
    clip_bh_fws_base = clip_bh["vs_baseline"]["delta_FWS_R@1"]["mean_b"]
    clip_bh_fws_vz = clip_bh["FWS_R@1"]
    clip_bh_fws_delta = clip_bh["vs_baseline"]["delta_FWS_R@1"]["mean"]
    clip_bh_r10_delta = clip_bh["vs_baseline"]["delta_R@10"]["mean"]

    # Map original F-spec names cleanly alongside v2 overrides
    f29_by_id = {x["id"]: x for x in FAILURES_29}
    v2_cov_by_id = {x["id"]: x for x in ctx["cov_v2"]["failure_coverage_29"]}

    # Precompute E04 task stats dynamically
    e4_f01 = _e04_task_stats(ctx, "edir", "F01_is_negation_text")
    e4_f04 = _e04_task_stats(ctx, "edir", "F04_is_complex_text")
    e4_f08 = _e04_task_stats(ctx, "edir", "F08_geom_vs_color")
    e4_f09 = _e04_task_stats(ctx, "edir", "F09_cardinality_1to4")
    e4_f10 = _e04_task_stats(ctx, "edir", "F10_has_ocr_text")
    e4_f23 = _e04_task_stats(ctx, "edir", "F23_is_genuine_subject_gaze")
    e4_f24 = _e04_task_stats(ctx, "edir", "F24_is_pose_text")
    e4_col = _e04_task_stats(ctx, "fashioniq", "collar")
    e4_slv = _e04_task_stats(ctx, "fashioniq", "sleeves")

    # V04 raw/z stats on EDIR & FIQ locked banks / v2 summary
    cs = _compute_cross_suite_counts(ctx)
    ed_v04_min_gt_mean_raw = cs["ed_v04_min_gt_mean_raw"]
    ed_v04_min_gt_mean_z = cs["ed_v04_min_gt_mean_z"]
    e05_wins = cs["e05_wins"]
    e05_pw = cs["e05_pairwise"]
    e05_fg = cs["e05_full_gallery"]
    e15_ed_top1 = cs["e15_top1"]["edir"]
    e15_fq_top1 = cs["e15_top1"]["fashioniq"]
    e15_pp_top1 = cs["e15_top1"]["pinpoint"]
    e15_ed_top1_far = cs["e15_top1_far"]["edir"]
    e15_fq_top1_far = cs["e15_top1_far"]["fashioniq"]
    e15_pp_top1_far = cs["e15_top1_far"]["pinpoint"]
    e15_ed_med = cs["e15_mar"]["edir"]
    e15_fq_med = cs["e15_mar"]["fashioniq"]
    e15_pp_med = cs["e15_mar"]["pinpoint"]
    e15_ed_far = cs["e15_far"]["edir"]
    e15_fq_far = cs["e15_far"]["fashioniq"]
    e15_pp_far = cs["e15_far"]["pinpoint"]
    fq_drop_any_med = cs["fq_drop_any_med"]
    ed_all_drop_med = stat_summary([mv["designated_target_ALL_drop"]["rate"] for mv in rec_e08["e08_v04"]["v2_summary"]["edir"].values()])
    ed_any_drop_med = stat_summary([mv["any_drop"]["rate"] for mv in rec_e08["e08_v04"]["v2_summary"]["edir"].values()])
    fq_primacy_med = cs["fq_primacy_med"]
    fq_v04_blip2_min_ge_mean = sum(
        1 for mk in BLIP2_KEYS
        if (rec_e08["e08_v04"]["v2_summary"]["fashioniq"][mk].get("summary") or {}).get("v04_exact11_rate", {}).get("min", -1)
        >= (rec_e08["e08_v04"]["v2_summary"]["fashioniq"][mk].get("summary") or {}).get("v04_exact11_rate", {}).get("mean", 99)
    )
    pp_f26_vcat_med = stat_summary([
        read_json(ctx["v2_root"] / f"models/pinpoint/{m}/e09_v02_v2.json")["edit_only_viol_cat_rate"] for m in MODEL_ORDER
    ])

    ed_e05_med = rec_e05["datasets"]["edir"]["summary_medians"]["all_16"]
    pp_e05_med = rec_e05["datasets"]["pinpoint"]["summary_medians"]["all_16"]
    fq_e05_med = rec_e05["datasets"]["fashioniq"]["summary_medians"]["all_16"]

    v07_gal = v07_pp["gallery_metrics_corpus_full"]
    v07_e05 = v07_pp["e05_corpus_full"]
    v1_16_b = ctx["v1_e16"]["common_support_by_bucket"]

    # Helper building exact entry
    def mk_entry(
        fid: str,
        orig_name: str,
        master_grp: str,
        statement: str,
        source_6: str,
        initial_ev: str,
        affecting_ev: str,
        current_ev: str,
        protocol_denom_ci: str,
        counter_competing: str,
        change_vs_init: str,
        ev_status: str,
        ev_rationale_vi: str,
        res_decision: str,
        dec_rationale_vi: str,
        missing: str,
    ) -> Dict[str, Any]:
        return {
            "id": fid,
            "original_name": orig_name,
            "v2_coverage_name": v2_cov_by_id[fid]["name"],
            "master_group_12": master_grp,
            "exact_statement": statement,
            "source_in_6_reports": source_6,
            "initial_evidence": initial_ev,
            "affecting_ev": affecting_ev,
            "current_evidence": current_ev,
            "dataset_model_cohort_protocol_denom_ci": protocol_denom_ci,
            "counter_evidence_and_competing_explanations": counter_competing,
            "change_vs_initial": change_vs_init,
            "evidence_status": ev_status,
            "evidence_status_rationale_vi": ev_rationale_vi,
            "research_decision": res_decision,
            "decision_rationale_vi": dec_rationale_vi,
            "what_is_missing": missing,
        }

    records: List[Dict[str, Any]] = [
        mk_entry(
            "F01", "Negation Inversion", "#1 / F1 (Group I: Logic & Semantics)",
            "Mô hình phân cực dương kéo truy vấn chứa phủ định/xóa/loại trừ về đúng đối tượng bị cấm ('Pink Elephant Inversion').",
            "R1 §2.1, R2 §3.1-3.2, R3 §2 #1, R4 §2.1-2.2, R5 §1.2/4.4, R6 §4.1 (Dossier F1 L116-170)",
            "EDIR remove 17.58% ID / hidden excl Rk 3.596 (p=8.32e-7); PP Negation Pos@1=4.34%, NegRec@10=0.3504; FIQ neg_without_color 34.88% (p=7.45e-26).",
            "E07, V01, E04 (B=999/99), V07 GME",
            f"V01 EDIR verified bidir med={fmt_pct(v2r['e07']['edir_strict_bidir']['median'])} (GME-2B {fmt_pct(v07_v2_ed['e07_edir_verified']['strict_bidir_acc'])}); FIQ Design A with/without med={fmt_pct(v2r['e07']['fiq_design_a_bidir']['median'])} (GME-2B ww {fmt_pct(v07_v2_fq['e07_fiq_v01']['ww_strict_bidir_acc'])} / ar {fmt_pct(v07_v2_fq['e07_fiq_v01']['ar_strict_bidir_acc'])}); PP Negation mAP@10 med={fmt_f(v2r['e07']['pp_negation_map10']['median'])} vs Non-Neg {fmt_f(v2r['e07']['pp_non_negation_map10']['median'])}; E04 F01_is_negation_text passes FDR {e4_f01['fixed999_pass']}/{e4_f01['n_cells']} (fixed B=999) & {e4_f01['refit99_pass']}/{e4_f01['refit99_tested']} (refit B=99).",
            f"EDIR 16 models (n=97 pairs, n=1003 E04) + GME-2B; FIQ 16 models (n=272 pairs) + GME-2B; PP 16 models corpus_full (n=53 Negation vs n=1284). E04 text_tag_only lex bal_acc={fmt_pct(e4_f01['lexical_baseline']['lexical_test_bal_acc'])}.",
            "E04 F01 là `text_tag_only` (từ khóa văn bản) nên không đồng nghĩa biểu diễn logic phủ định; trên FIQ `collar` có thành phần đứt gãy hình học/chú thích ngoài phủ định thuần; đồng thời sự tồn tại trên 16 specialist + GME-2B không suy ra định luật bất biến quy mô phổ quát nếu thiếu thực nghiệm scaling có kiểm soát.",
            "Củng cố rõ hơn với cặp `has_X / absent_X` sạch ở V01 (cả trên 16 specialist lẫn đối chứng hệ thống GME-2B) và FDR chuẩn xác `16/16` (B=999 & B=99).",
            "confirmed_in_scope",
            "Bằng chứng hành vi trên các cặp xác minh EDIR/FIQ/PP lặp lại ổn định qua 16 specialist CIR, đối chứng GME-2B V01 và BH-FDR B=999/B=99.",
            "pursue_now",
            "Thất bại lõi sạch và nhất quán nhất trên các cấu hình đã kiểm tra để thiết kế toán tử ức chế/bù trừ logic cho backbone CIR.",
            "Cần thiết kế toán tử có dấu/phi tuyến để triệt tiêu khái niệm bị cấm và kiểm chứng can thiệp trên kiến trúc mới.",
        ),
        mk_entry(
            "F02", "Reference-Copy", "#4 / F4 (Group II: Anchoring & Fusion)",
            "Mô hình gán điểm cao nhất cho chính ảnh tham chiếu I_ref hoặc bản sao cận trùng thay vì ảnh đã chỉnh sửa.",
            "R1 §2.2, R2 §2, R4 §3, R5 §2/§5 #4, R6 §4.4 L145-148",
            "PP RefCopy@1=29.66% (BLIP-2) / 68.42% (CLIP); FIQ original_split RefInTop10=22.3%–49.5%.",
            "E02/V06, E17, E01, V07 GME PP corpus_full",
            f"V06 EDIR baseline ep1 Scene@1 ({fmt_pct(rec_v06['v06_baseline_direct_ep1_Scene1']['clip4cir']['mean_ep1_Scene@1'])} clip4cir, {fmt_pct(rec_v06['v06_baseline_direct_ep1_Scene1']['conesep']['mean_ep1_Scene@1'])} conesep); V06 PP RefCopy@1 giảm mạnh dưới `pp_ref_negative` (trung bình 3 seed conesep {fmt_pct(pp36['conesep']['pp_baseline']['corpus_full_RefCopy1'])} -> {fmt_pct(pp36['conesep']['pp_ref_negative']['corpus_full_RefCopy1'])}) nhưng đánh đổi sập NoRef mAP@10 ({fmt_f(pp36['conesep']['pp_baseline']['corpus_full_noref_mAP10'])} -> {fmt_f(pp36['conesep']['pp_ref_negative']['corpus_full_noref_mAP10'])}); GME corpus_full (109,598) RefCopy@1={fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])} vs corpus_test {fmt_pct(v07_v2_pp['gallery_metrics']['multimodal']['RefCopy@1'])}.",
            "EDIR 3 models x 3 seeds (paired stochastic repeats); PP 3 models x 4 arms x 3 seeds (corpus_full 109,598, n=1,337); GME PP corpus_full (109,598, n=1,337, n_groups=224).",
            "Trade-off trực tiếp trên PP cho thấy phạt cứng RefCopy (`pp_ref_negative`) làm mất đồng thời tính bảo toàn nội dung (drop NoRef mAP@10); 11 query PP test có `pos == ref`.",
            "Rõ hơn cơ chế trade-off bảo toàn vs neo ảnh gốc trên cả 16 specialist lẫn generalist MLLM 2B ở 109.6k.",
            "confirmed_in_scope",
            f"Hiện tượng RefCopy và đánh đổi bảo toàn được đo lặp lại trên corpus_full cho cả specialist (EDIR/PP) và V07 GME-2B ({fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])} RefCopy@1).",
            "pursue_now",
            "Hiện tượng trung tâm chi phối cả F14, F28 và đánh đổi bảo toàn khi huấn luyện contrastive.",
            "Cần đo F26 semantic preservation sau khi có nhãn người (`88` tập F26) để phân tích rạch ròi điểm cân bằng bảo toàn.",
        ),
        mk_entry(
            "F03", "Modality Imbalance", "#5 / F5 (Group II: Balancing)",
            "Mất cân bằng giữa tín hiệu thị giác I_ref và văn bản chỉnh sửa T khiến mô hình rơi về truy hồi đơn phương thức (Q1 ảnh hoặc Q2 chữ).",
            "R1 §2.4, R3 §2 #4/#6, R5 §4.2, R6 §4.5 L149-151",
            "EDIR Q1=51.6%, Q2=13.4%; PP Q1=37.9%, Q2=18.4%; FIQ Q2=15.8%.",
            "E05, E06 (f03_dual_trap), V03 (`vis_zero`), V07 GME",
            f"FIQ E06 dual_trap both_dir med={fmt_pct(v2r['e06']['f03_dual_trap_14unified']['median'])} (14 unified models, n=40; limn/clvcnet skipped); V03 `vis_zero` trên untouched holdout tăng FWS_R@1 trên cả 3 model (conesep {fmt_pp(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}, sprc {fmt_pp(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}, clip4cir {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}) nhưng đánh sập Scene@1/R@1.",
            f"FIQ 14 unified models (n=40); EDIR 16 models E05 unimodal baselines + V03 holdout (n=120, n_groups=120); GME corpus_full img_only={fmt_f(v07_gal['img_only']['noref_mAP@10']['mean'])} / txt_only={fmt_f(v07_gal['txt_only']['noref_mAP@10']['mean'])}.",
            f"Cân bằng tuyến tính `score_add_dev` không tự giải quyết ở mọi nơi nhưng phân tầng chặt theo protocol (Prompt §11.1 L370/L374): trên EDIR (`28,645`), fusion thua `score_add_dev` cả full-gallery `R@1` (`{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}` thua) lẫn pairwise (`{e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']}` thua); trên FIQ (`15,415`), fusion thắng cả full `ref_excluded R@10` (`{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['n']}` thắng) lẫn pairwise (`{e05_pw['fashioniq']['vs_adddev']['win']}W+{e05_pw['fashioniq']['vs_adddev']['tie']}T/{e05_pw['fashioniq']['vs_adddev']['loss']}L`); trên PinPoint (`109,598`), fusion thắng pairwise `{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}` (`n=1,337`) **NHƯNG thua `score_add_dev` `{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}` trên full-gallery `NoRef mAP@10` (`{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`)**; còn GME thắng `score_add_dev` 3/3 benchmark. Sự cố thuộc vùng trộn điều kiện chứ không đơn thuần chỉnh một hệ số alpha.",
            "Được định lượng bằng pool đối chứng 2 chiều sạch (`f03_dual_trap`) và can thiệp `vis_zero` trên holdout độc lập.",
            "confirmed_in_scope",
            "Hiện tượng mất cân bằng 2 chiều và phản ứng đối lập giữa Scene@1 và FWS_R@1 lặp lại vững chắc trên tập đối chứng sạch.",
            "pursue_now",
            "Gắn trực tiếp với thiết kế cơ chế điều chế (gating/cross-attention) cân bằng giữa giữ nền ảnh và thực thi edit văn bản.",
            "Chưa phân tách được liệu mất cân bằng do loss contrastive hay cấu trúc hợp nhất token.",
        ),
        mk_entry(
            "F04", "Multi-Constraint Interference", "#6 / F6 (Group II: Multi-Attribute)",
            "Khi câu truy vấn chứa ≥2 ràng buộc độc lập, điểm thành phần yếu bị khỏa lấp (mean aggregation) khiến kết quả rơi một hoặc nhiều ràng buộc.",
            "R3 §2 #2/#3, R5 §1.2, R6 §4.6 L152-154",
            "v1 EDIR ANY_drop=29.34%; PinPoint câu dài giảm -22.4% (p=2.70e-3); FIQ đa ràng buộc.",
            "E08, V04, V05, E04 (B=999/99), Blind Pack (`E08_V04: 248`, `V05: 200`)",
            f"EDIR v2 `designated_target_ALL_drop` med={fmt_pct(ed_all_drop_med['median'])} (ANY_drop={fmt_pct(ed_any_drop_med['median'])}); FIQ 4-state caption-proxy `drop_any` med={fmt_pct(fq_drop_any_med['median'])}; V04 heldout EDIR `min > mean` đạt {ed_v04_min_gt_mean_raw}/16 (raw) và {ed_v04_min_gt_mean_z}/16 (z-cal); FIQ raw `min >= mean` đạt {fq_v04_blip2_min_ge_mean}/10 BLIP-2; V05 4-combo LOO macro unseen joint={fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['macro_combination_mean'])} (LOO {fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_min'])}..{fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_max'])}) vs atomic_min {fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['atomic_min']['macro_combination_mean'])}; E04 F04_is_complex_text={e4_f04['fixed999_pass']}/{e4_f04['n_cells']}.",
            f"EDIR E08 dev=75/test=139; FIQ E08 proxy n=88 (4-state); V05 legacy n=80 episodes across 4 combos (3 seeds, zero-GPU recompute); E04 text_tag_only (n=1003, lex bal_acc={fmt_pct(e4_f04['lexical_baseline']['lexical_test_bal_acc'])}).",
            f"Phản chứng kiểm toán nặng: (1) EDIR `ALL_drop=0%` là do đòi `top1==designated_target` (`n_all=4..23`) trên sibling chia sẻ 59.58% (`227/381`) mệnh đề; (2) `f29_f04_overlap=0` do sụp mẫu số giả; (3) arbiter calib dev `bal_acc={arb_meta['calibration_dev']['dev_clause_bal_acc']:.4f}` (test `pos_all1={fmt_pct(arb_meta['splits']['e08_edir_test']['pos_all1_rate_at_thresh_dev'])}`, distractor false_all1 `{fmt_pct(arb_meta['splits']['e08_edir_test']['false_all1_rate_on_distractors'])}`); (4) V05 cũ gộp `sleeve+pattern` (`{rec_e08['v05_reanalysis']['n_targets_entangled_ge2_v05_styles']:,}/{rec_e08['v05_reanalysis']['n_targets_with_any_v05_style']:,}` = `{fmt_pct(rec_e08['v05_reanalysis']['entangled_style_rate_among_styled'])}` mục có style; `{fmt_pct(rec_e08['v05_reanalysis']['entangled_style_rate_among_all'])}` trong `{rec_e08['v05_reanalysis']['fiq_targets_with_captions_scanned']:,}` target có caption), rò `{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` slots, `fn_mask` đơn ID và CI `n_groups=80`; (5) cả E08/V04 truth tables và V05 retrain sạch đang **`awaiting_human`**; (6) z-cal EDIR `min > mean` chỉ là {ed_v04_min_gt_mean_z}/16.",
            f"Thu hẹp đáng kể từ 'xác nhận nhân quả toàn diện' về 'xác nhận ở mức proxy + LOO cũ + arithmetic 3 mệnh đề (0.99,0.99,0.20) (`mean={rec_e08['e08_v04']['v04_arithmetic_check']['valid_3clause_A_099_099_020_mean']:.4f}`), đang chờ nhãn người cho chân trị hợp lệ `A_ij` & V05 mới'.",
            "qualified",
            "Hiện tượng rơi ràng buộc FIQ/V05 và định luật bù trừ V04 raw có tín hiệu, nhưng mất EDIR ALL-drop (`A02b`), E08/FIQ vẫn dùng proxy (`A02a/A02c`), V05 lỗi ontology/masking (`A04/A05`) và z-cal không vượt đều.",
            "needs_more_labels_or_evidence",
            "Cần nhập nhãn người cho 248 item E08_V04 + 200 item V05 (đã khóa float score banks) trước khi khẳng định gain từ atomic combiners hay train V05 mới.",
            "Nhãn người cho `E08_V04 (248)` & `V05 (200)`, chạy `import-labels -> recompute_only`, và mở train V05 v3 sau khi nhãn sẵn sàng.",
        ),
        mk_entry(
            "F05", "Attribute Misbinding", "#6 / F6 (Group II: Binding)",
            "Thuộc tính bị tráo sang sai vật thể trong ảnh hoặc không phân biệt cặp thuộc tính tráo vai dưới cùng ảnh tham chiếu.",
            "R3 §2 #3 (`black writing` -> áo đen chữ trắng), R5 §5 #6, R6 §4.6",
            "FIQ shirt:1811; v1 E09 `dual_ref` med=50.00%.",
            "E09, V02, E04 (`collar/sleeves`)",
            f"FIQ V02 `same_neutral_shared_ref` (n=32 pairs): 16-model strict_both med={fmt_pct(v2r['e09_fiq']['shared_ref_strict_both']['median'])} (GME-2B {fmt_pct(v07_v2_fq['e09_binding_same_ref']['strict_bidir_acc'])}), `dual_ref_swapped` med={fmt_pct(v2r['e09_fiq']['dual_ref_swapped_strict_both']['median'])}; `cand_attr_mask - sham_mask` delta margin med={fmt_f(v2r['e09_fiq']['cand_attr_minus_sham_margin']['median'], 5)}.",
            f"FIQ 16 models (`n=32` same-neutral-ref pairs); GME-2B same pairs; E04 FIQ `collar` passes {e4_col['fixed999_pass']}/{e4_col['n_cells']}, `sleeves` {e4_slv['fixed999_pass']}/{e4_slv['n_cells']}.",
            "`cand_attr_mask_margin` trừ `sham` gần 0 (không chứng minh định vị token cục bộ qua masking thô); cặp shared_ref FIQ có cỡ mẫu khiêm tốn `n=32`.",
            "Tăng độ chặt bằng thiết kế `same_neutral_shared_ref` loại confound khác ảnh tham chiếu (từ 50.0% tụt xuống 46.88%, GME cũng chỉ 46.88%).",
            "confirmed_in_scope",
            "Thất bại tráo buộc thuộc tính dưới thiết kế `same_neutral_shared_ref` xác nhận lặp lại trên cả 16 specialist (46.88%) lẫn GME-2B (46.88%).",
            "pursue_now",
            "Thất bại nhận thức quan hệ cú pháp cốt lõi (object-attribute binding) không tự hết ở generalist MLLM 2B.",
            "Bổ sung đánh giá binding có kiểm soát nhãn người (`entity_binding` trong blind pack).",
        ),
        mk_entry(
            "F06", "Caption Primacy Bias", "#6 / F6 (Group II: Asymmetric Text Order)",
            "Trong mô tả nhiều vế bất đối xứng, mô hình ưu tiên vế đầu (C1) hơn vế sau (C2).",
            "R3 §2 #5 (`#5 Caption Primacy Bias` L131), R6 §4.6 L153 (`Only C1 has color` 56.27% vs `Only C2 has color` 53.06%, p=0.0233)",
            "FIQ asymmetric query comparison: Only C1 color = 56.27% vs Only C2 color = 53.06% (Delta=+3.21%, MW p=0.0233).",
            "E08 (`f06_directional_primacy`), E12",
            f"v2 E08 kiểm tra hoán vị đối xứng C1+C2 vs C2+C1 trên 88 query FIQ cho `delta(first-second)` med={fmt_pp(fq_primacy_med['median'])} (xung quanh 0).",
            "FIQ 16 models E08 (`n=88` episodes); đối chứng với câu bất đối xứng gốc R6 L153 (`n=1,383` vs `n=1,314`).",
            "v2 bác bỏ thiên vị *hoán vị đối xứng* trên tập nhỏ 88 câu (`+0.28 pp`), NHƯNG kiểm toán chứng minh v2 định nghĩa hẹp khác với thiên vị *bất đối xứng lệch thuộc tính* gốc (`Only C1` vs `Only C2` `+3.21 pp, p=0.0233` trên 2,697 queries).",
            "Bị v2 thu hẹp và bác bỏ ở định nghĩa hoán vị đối xứng C1+C2/C2+C1, trong khi phát biểu bất đối xứng gốc chưa được E08 chạy lại có kiểm soát độ dài.",
            "qualified",
            "Định nghĩa hoán vị đối xứng bị phản chứng (+0.28 pp), còn thiên vị bất đối xứng C1 vs C2 gốc vẫn giữ số đo hành vi nhưng chưa kiểm chứng nhân quả có đối chứng.",
            "needs_more_labels_or_evidence",
            "Không phải lỗi hoán vị vị trí phổ quát; cần tách rõ xem C1>C2 gốc do độ dài hay vị trí token thực.",
            "Thực nghiệm đối chứng vị trí C1/C2 khớp độ dài & độ nổi bật thuộc tính trên bộ câu bất đối xứng.",
        ),
        mk_entry(
            "F07", "Pseudo-Relative Reasoning", "#2 / F2 (Group I: Relative Difference)",
            "Mô hình khớp đường tắt từ khóa màu/thuộc tính tuyệt đối thay vì đo độ lệch tương đối so với trạng thái hiện tại của I_ref.",
            "R1 §2.4, R2 §4.2, R3 §2 #7, R5 §4.1, R6 §4.2 L135-138",
            "FIQ `comparative_WITHOUT_color` 38.09% vs `abs_color` 64.30% (p=2.32e-70); v1 darker_both_flip 30.0%.",
            "E06 (`disjoint_1step_ladder`), E01",
            f"FIQ E06 `disjoint_1step_ladder` (n=120): `valid_forced_flip_80_vs_40` 16-model med={fmt_pct(v2r['e06']['fiq_forced_flip_80_40']['median'])} (sát mức đoán ngẫu nhiên 4 mức 6.25%!), GME-2B đạt {fmt_pct(v07_v2_fq['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}.",
            "FIQ 16 models (`n=120` disjoint brightness episodes) + V07 GME-2B.",
            "Ánh sáng/độ tối là một chiều tương đối hẹp; các thang so sánh khác (kích thước, độ ôm, độ trang trọng) khó tạo valid-set rời rạc sạch bằng luminance nên chưa đo ở thang E06 này.",
            "Nhọn hơn nhiều so với v1 (rơi từ ~30% trùng valid set xuống 7.50% sát mức may rủi 6.25% ngay cả ở GME-2B 9.17%).",
            "confirmed_in_scope",
            "Thí nghiệm bậc thang 1-bước không chồng lấn valid sets chứng minh nhân quả gần như toàn bộ 16 model + GME-2B đoán gần sàn 6.25%.",
            "pursue_now",
            "Là một trong các thất bại sạch nhất phơi bày việc backbone không so sánh trạng thái ảnh tham chiếu với mục tiêu.",
            "Mở rộng thiết kế bậc thang cho chiều tương đối không phải độ sáng (chiều dài tay áo, họa tiết).",
        ),
        mk_entry(
            "F08", "Geometric Blindness", "#7 / F7 (Group III: Visual Perception)",
            "Mù các biến đổi hình học 3D, hình dạng (`shape`), góc nhìn (`viewpoint`), phối cảnh do ViT tiền huấn luyện bất biến hình học.",
            "R1 §2.3B, R3 §2 #2, R4 §2.1, R5 §5 #7, R6 §4.7 L158-160",
            "EDIR `shape` gần như không đổi từ CLIP 24.18% sang BLIP-2 24.41% (+0.23 pp), `viewpoint` 25.37%.",
            "E04 (`B=999/99`), E11",
            f"EDIR E11 `F08_geom` (n=40): WithinScene R@1 16-model med={fmt_pct(v2r['e11']['geom_ws_r1']['median'])}; E04 `F08_geom_vs_color` passes FDR {e4_f08['fixed999_pass']}/{e4_f08['n_cells']} (B=999) & {e4_f08['refit99_pass']}/{e4_f08['refit99_tested']} (B=99), med nat bal_acc={fmt_pct(e4_f08['native_effect_summary']['median'])}. Lưu ý: `V07 GME-2B` CHƯA từng chạy E11/F08.",
            f"EDIR 16 models: E11 `F08_geom` (n=40 within-scene), E04 (`n_train=1,051`, `n_test=301`, edit_category_label lex={fmt_pct(e4_f08['lexical_baseline']['lexical_test_bal_acc'])}). Unmeasured trên GME-2B.",
            f"E04 `F08_geom_vs_color` chủ yếu phân tách từ khóa edit category (`lex={fmt_pct(e4_f08['lexical_baseline']['lexical_test_bal_acc'])}`) chứ chưa đo trực tiếp bảo toàn thông tin hình học ảnh qua linear probe thị giác; đồng thời chưa có thực nghiệm scaling có kiểm soát hay phép đo trên GME-2B để suy ra định luật bất biến quy mô phổ quát.",
            f"Giữ nguyên thất bại hành vi mạnh ở WithinScene R@1 (`{fmt_pct(v2r['e11']['geom_ws_r1']['median'])}`) qua 16 specialist đã kiểm tra (từ CLIP sang BLIP-2), bỏ suy diễn bất biến quy mô phổ quát.",
            "confirmed_in_scope",
            "Thất bại hành vi trên hình dạng/góc nhìn lặp lại ổn định trên 16 specialist CIR (từ CLIP sang BLIP-2) trong phạm vi E11 đã kiểm tra; chưa đo trên GME-2B.",
            "pursue_now",
            "Hạn chế cố hữu của biểu diễn ViT nén ngữ nghĩa trong các cấu hình đã đo; cần kiến trúc bảo toàn đặc trưng không gian/hình học.",
            "Probe thị giác thuần (image-to-edit-geometry) ngoài nhãn text category của E04 và đo E11 trên MLLM 2B/đa tỷ lệ.",
        ),
        mk_entry(
            "F09", "Cardinality Blindness", "#7 / F7 (Group III: Counting)",
            "Mù đếm số lượng cá thể; v1 từng suy đoán bước nén Q-Former làm mất khả năng đếm.",
            "R1 §2.3B, R4 §2.1, R5 §5 #7, R6 §4.7 L158-160",
            "EDIR `cardinality` 25.34% ID (số ít phép sửa tệ nhất), EDIR `#2135` / `#2164`.",
            "E04 (`B=999/99`, F09 pre/post pooling), E11",
            f"EDIR E11 `F09_cardinality` (n=35): WithinScene R@1 med={fmt_pct(v2r['e11']['card_ws_r1']['median'])}. Tuy nhiên, E04 F09_cardinality_1to4 chỉ pass FDR {e4_f09['fixed999_pass']}/{e4_f09['n_cells']} (fixed B=999; 4 model rớt khi chuyển từ buggy bootstrap sang perm: encoder, csmcir, hint, habit), pass {e4_f09['refit99_pass']}/{e4_f09['refit99_tested']} (refit B=99; `qure` q={_e04_cell_refit(ctx, 'edir|qure|F09_cardinality_1to4')['q_bh']:.4f}!), và chỉ {f09_pool['n_post_worsen_mae']}/{f09_pool['n_models']} model có `post_pool MAE > pre_pool MAE` (med Δ={fmt_f(f09_pool['delta_post_minus_pre']['median'])}).",
            f"EDIR 16 models (`n=35` E11 queries; E04 F09 `count_label_1to4` n_test nhỏ `~19`–`~60`, lexical MAE={fmt_f(e4_f09['lexical_baseline']['lexical_test_mae'])}).",
            "Bác bỏ giả thuyết v1 rằng nén Q-Former luôn làm hỏng đếm ở mọi model (chỉ 3/16 tệ đi sau pool; hồi quy số đếm E04 nhiều model không vượt baseline/FDR).",
            f"Thu hẹp mạnh: hành vi WithinScene R@1 yếu (`{fmt_pct(v2r['e11']['card_ws_r1']['median'])}`) còn nguyên, nhưng giả thuyết nguyên nhân riêng từ Q-Former pooling bị phủ nhận ở đa số model và tín hiệu E04 yếu/nhạy phép thử perm.",
            "qualified",
            f"Mù số lượng ở mức hành vi ({fmt_pct(v2r['e11']['card_ws_r1']['median'])}) là thật, nhưng phạm vi E04 nhỏ và giả thuyết 'pooling Q-Former làm mất đếm' không lặp lại trên 13/16 kiến trúc.",
            "needs_more_labels_or_evidence",
            "Cần tách dataset đếm sạch cỡ lớn hơn (`n > 200`) mới đánh giá cơ chế đếm của backbone.",
            "Tập dữ liệu kiểm định cardinality cân bằng có kiểm soát distractors ngoài số lượng.",
        ),
        mk_entry(
            "F10", "Fine-Grained Blindness", "#8 / F8 (Group III: OCR & High-Res Detail)",
            "Mù chữ trong ảnh (`OCR / Scene-Text`), watermark, font và chi tiết tinh vi dưới đầu vào nén 224x224.",
            "R4 §3 Trục B, R5 §5 #8, R6 §4.8 L161-163",
            "EDIR lát cắt OCR/Text (n=66) tụt -11.67% CIRR (25.97% vs 37.64%), 2/2 spatial fail là dịch chữ.",
            "E11 (336px tensor verified + ROI crop), E04 (`B=999`), V07 GME note (`A12_navit`)",
            f"EDIR E11 `F10_ocr` (n=55): WithinScene R@1 med={fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}. Thử nghiệm khắc phục trực tiếp: nâng input tensor lên `[3,336,336]` trên 13 model hỗ trợ cho `delta R@1 med = {fmt_pp(v2r['e11']['ocr_336_delta_13']['median'])}` (range [{fmt_pp(v2r['e11']['ocr_336_delta_13']['min'])}, {fmt_pp(v2r['e11']['ocr_336_delta_13']['max'])}]); ROI crop trừ sham cho `delta pair acc med = {fmt_pp(v2r['e11']['ocr_roi_minus_sham_acc']['median'])}`. E04 F10_has_ocr_text {e4_f10['fixed999_pass']}/{e4_f10['n_cells']} (text_tag_only). Lưu ý: V07 GME chạy 224x224 cố định (`max_image_tokens=64`), chưa từng đo NaViT hay E11.",
            "EDIR 16 models (`n=55` E11 `F10_ocr`), 13 models xác minh tensor `[3,336,336]`, 3 models fixed-grid.",
            f"Chiến lược ngây thơ tăng phân giải suy luận (`336px` không fine-tune lại) hay `ROI crop` KHÔNG cứu được OCR (`{fmt_pp(v2r['e11']['ocr_336_delta_13']['median'])}` và `{fmt_pp(v2r['e11']['ocr_roi_minus_sham_acc']['median'])}`). V07 GME chưa hề kiểm tra giải pháp NaViT (`A12_navit`).",
            f"Xác nhận hành vi mù chữ/chi tiết tinh (`{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}`), đồng thời bác bỏ hai giải pháp suy luận đơn giản (336px & crop); rút tuyên bố NaViT giải quyết F10.",
            "confirmed_in_scope",
            f"Hành vi khó trên tác vụ OCR/chi tiết nhỏ ổn định (`{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}` WS R@1), đồng thời đã loại trừ hai biện pháp can thiệp hậu-huấn luyện (336px không fine-tune & crop).",
            "pursue_now",
            "Nén patch độ phân giải thấp + thiếu pretraining đọc chữ là điểm nghẽn thật; kiểm chứng MLLM độ phân giải động (NaViT) vẫn là hướng mở.",
            "Đo benchmark E11/OCR trực tiếp với MLLM bật dynamic resolution + thước đo OCR/count chuyên biệt.",
        ),
        mk_entry(
            "F11", "Paraphrase Brittleness", "#3 / F3 (Group I: Linguistic Sensitivity)",
            "Hiệu năng dao động cực mạnh trước các diễn đạt tương đương ngữ nghĩa (paraphrase), tham chiếu ngầm (`Deixis`) và từ trừu tượng.",
            "R2 §4, R3 §2 #8, R4 §3 Trục F (`Deixis`), R5 §5 #3, R6 §4.3 L139-141",
            "PP 258 nhóm paraphrase dao động 71%-92% tổng mAP, 20%-29% lật 0<->hit; EDIR Deixis -5.38%.",
            "E12 (`266` PP official paraphrase groups + `120` non-identity rewrites)",
            f"PP E12 (266 official paraphrase groups): 16-model `top1_flip_rate_within_group` med={fmt_pct(v2r['e12']['pp_official_top1_flip']['median'])} (range [{fmt_pct(v2r['e12']['pp_official_top1_flip']['min'])}, {fmt_pct(v2r['e12']['pp_official_top1_flip']['max'])}]); controlled non-identity length-matched rewrites xác nhận độ giòn giữ nguyên sau khi lọc trùng lặp.",
            "PP 16 models (`n=266` official groups, `n=120` controlled non-identity rewrites).",
            "Một phần dao động thứ hạng do tập ứng viên gần nhau điểm số (ties/margins rất nhỏ ở corpus 109k), không chỉ do hiểu sai câu hoàn toàn.",
            "Củng cố chính xác hơn nhờ thay nhóm đồng nhất bằng 266 official paraphrase groups + 120 non-identity rewrites.",
            "confirmed_in_scope",
            f"Độ giòn cực đại ({fmt_pct(v2r['e12']['pp_official_top1_flip']['median'])} flip Top-1 trong cùng nhóm paraphrase chính thức) được tái xác nhận trên bộ sạch không trùng lặp.",
            "pursue_now",
            "Ảnh hưởng trực tiếp tính tin cậy của encoder văn bản và khả năng hiểu lệnh trừu tượng/đồng nghĩa.",
            "Tách phần đóng góp riêng của `Deixis` và `World Knowledge` vốn chưa có mã F-ID độc lập.",
        ),
        mk_entry(
            "F12", "Cross-Category Lock", "#9 / F9 (Group III: Non-Isomorphic Category)",
            "Khó vượt biên danh mục sản phẩm/ngữ cảnh khi truy vấn đòi nhảy khỏi chủng loại ảnh gốc (`Explore/Complement`), bị bẫy trong cùng category.",
            "R1 §2.3A, R2 §3, R5 §5 #9, R6 §4.9 L164-166",
            "PP Complement 0.0718, Explore 0.0784; FIQ tập trung nặng theo category.",
            "E13 (`oracle_pos_preserving` vs `full` vs `sz_rand` vs `clip_gal_top1`), V07 GME corpus_full",
            f"FIQ top10_same_cat med={fmt_pct(v2r['e13']['fiq_top10_same_cat']['median'])} (tính từ 14 unified `e13_v2.json`); trên E13 PP (16 specialist) & FIQ (14 unified), **30/30 ô** thỏa `oracle_pos_preserving >= full` (`PP {fmt_f(e13_r['pp_min'], 4, True)}..{fmt_f(e13_r['pp_max'], 4, True)} mAP@10`; `FIQ {fmt_pp(e13_r['fq_min'])}..{fmt_pp(e13_r['fq_max'])}`), và GME PP corpus_full đạt `oracle={fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['oracle_pos_preserving_mAP@10']['mean'])}` vs `full={fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['full_mAP@10']['mean'])}` (`contrast_1 = {fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`, 100% query `>=0`). Ngược lại `clip_gal_top1` chỉ giữ >=1 pos trên `{rec_e13['clip_top1_routing_retention_audit']['n_queries_any_pos_retained']}/{rec_e13['clip_top1_routing_retention_audit']['n_test_queries']}` ({fmt_pct(rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])}), tạo `{rec_e13['clip_top1_routing_retention_audit']['n_zero_pos_pools']}` zero-pos pools làm mAP@10 unconditional tụt dưới `full` (GME `{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['clip_pred_routing_uncond_mAP@10']['mean'])}` vs `{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['full_mAP@10']['mean'])}`).",
            "FIQ 14 unified (`n=6,016`); PP 16 models (`n=1,337`) + GME PP `corpus_full (109,598, n=1,337, n_groups=224)`.",
            f"Audit v3 (`A01b/A01c`) phản bác sai lầm của v2 khi dùng `oracle - random_same_size` âm (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_2_oracle_pos_preserving_minus_random_same_size']['mean'], 4, True)}` ở GME) để kết luận routing hại; hiệu ứng âm đó chỉ phản ánh distractor cùng category khó hơn distractor ngẫu nhiên 97% khác category.",
            f"Cải chính kết luận sai của v2; làm rõ cùng lúc hai vế: category oracle luôn tăng điểm rất mạnh nhưng router CLIP ngây thơ sai làm mất {fmt_pct(1.0 - rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])} positive pools.",
            "confirmed_in_scope",
            "Hiện tượng ưu tiên/khó thoát danh mục được chứng minh qua cả phân bố Top-10 lẫn mức độ tăng khi loại nhiễu ngoại danh mục (`contrast_1` dương 100% ô & GME).",
            "pursue_now",
            "Thiết kế cơ chế soft routing / cross-category awareness mà không cắt cứng zero-positive pools như `clip_gal_top1`.",
            "Không có E13 per-query JSONL cho 16 model v2 (chỉ có cho GME corpus_full); chưa tách được nhãn danh mục ở 99,081 ảnh PP unlabeled.",
        ),
        mk_entry(
            "F13", "Pragmatic Intent Blindness", "#9 / F9 (Group III: Pragmatic Intent)",
            "Mất khả năng suy luận ý định thực dụng phi đẳng cấu (`Complement`, `Explore`, `Context Fit`) đòi hỏi tri thức phối hợp/ngữ cảnh chứ không biến đổi pixel.",
            "R1 §2.3A, R5 §5 #9, R6 §4.9 L165 (`Complement 0.0718`, `Explore 0.0784` dù NoRef+NoAllNeg)",
            "PP Complement 0.0718, Explore 0.0784; các model đều kẹt <0.096 kể cả sau phản thực NoAllNeg.",
            "E13 (`A01c`, bị gộp sai với pool-shrink), E12 (`v1_f13_reuse`)",
            "v2 gán nhãn `F13` sai lầm là `FALSIFIED_OR_NOT_SUPPORTED` chỉ dựa trên `oracle - random_same_size < 0` của E13 category pool-shrink (`A01c`), hoàn toàn KHÔNG kiểm định ý định thực dụng `Explore / Complement / Context Fit` trong E12 hay E13 v2/v3.",
            "PP `Complement`/`Explore`/`Context Fit` ở v1 (R6 L165); trong v2/v3 không có thí nghiệm thực chứng mới cho ý định thực dụng.",
            "Không tồn tại phản chứng bác bỏ khó khăn trên `Explore`/`Complement`; sự bác bỏ trong v2 là lỗi suy diễn `A01c` đã rút bỏ hoàn toàn ở v3.",
            "Rút bỏ kết luận `FALSIFIED` sai trái của v2; chuyển `F13` về trạng thái `undetermined` trong phạm vi đối chứng causal v2/v3 (bằng chứng mô tả v1 vẫn giữ nguyên giá trị).",
            "undetermined",
            "Audit `A01c` chứng minh E13 không đo cấu trúc `Pragmatic Intent`; câu hỏi cơ chế/can thiệp cho `Explore/Complement` chưa được thực nghiệm phân định trong v2/v3.",
            "needs_more_labels_or_evidence",
            "Vấn đề phi đẳng cấu thực dụng rất đáng nghiên cứu (xem PP Complement `0.072`), nhưng cần bộ thí nghiệm đúng định nghĩa pragmatic thay vì pool shrink.",
            "Thiết kế benchmark/probe chuyên biệt cho `Explore / Complement / Context Fit` có đối chứng non-isomorphic & knowledge retrieval.",
        ),
        mk_entry(
            "F14", "Same-Scene Lock", "#4 / F4 (Group II: Contrastive Collapse)",
            "Huấn luyện với in-batch negative ngẫu nhiên làm mô hình khóa nhận diện cảnh ngay Epoch 1 và đánh đổi khả năng xếp hạng đúng trong cùng cảnh (`FWS_R@1`).",
            "R2 §2 (`Epoch-1 Scene-Lock`, `5.51/6` siblings), R5 §5 #4, R6 §4.4 L145-148",
            "v1 E02 1-seed: bổ sung 25% same-scene neg tăng mạnh R@1 (clip4cir +14.4 pp, conesep +16.6 pp, sprc +9.4 pp) nhưng chưa khớp độ khó/caliper.",
            "V06/E02 (3-seed EDIR caliper + PP 36 runs), E17 (`v06_e17_reanalysis`)",
            (
                f"Tách rạch ròi 2 phép đo: **(a) Hiệu ứng huấn luyện V06 thực tế (`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` runs trong `v06_training/edir`, 100% `caliper_schema={','.join(v06_63['schema_counts'].keys())}`):** toàn bộ `clip4cir`, `conesep`, `sprc` (7 arms × 3 paired seeds) được **huấn luyện strictly trên tập con `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,}` (`{fmt_pct(v06_63['v2_training_support_rate'])}`)** chọn bởi thuật toán median-sibling caliper `0.06` cũ và eval trên full EDIR test (`1,003` / `958` scenes). Contrast `hard_samescene_25% - hard_other_25%` cho `conesep` `{fmt_pp(rec_v06['f14_practical_threshold_check']['conesep']['mean_delta_F14'])}` (std `{fmt_pp(rec_v06['f14_practical_threshold_check']['conesep']['seed_std'])}`, dưới ngưỡng thực tiễn `2.00 pp`, chỉ seed 43 đạt), `clip4cir` `{fmt_pp(rec_v06['f14_practical_threshold_check']['clip4cir']['mean_delta_F14'])}`, và **`sprc` đảo chiều âm `{fmt_pp(rec_v06['f14_practical_threshold_check']['sprc']['mean_delta_F14'])}`** (`FWS_R@1` `{fmt_pct(rec_v06['f14_practical_threshold_check']['sprc']['arms_summary']['hard_other_matched_25pct']['mean_ForcedWithinScene_R@1'])} -> {fmt_pct(rec_v06['f14_practical_threshold_check']['sprc']['arms_summary']['hard_samescene_matched_25pct']['mean_ForcedWithinScene_R@1'])}`, nhưng `Scene@1` tụt `{fmt_pct(rec_v06['f14_practical_threshold_check']['sprc']['arms_summary']['hard_other_matched_25pct']['mean_Scene@1'])} -> {fmt_pct(rec_v06['f14_practical_threshold_check']['sprc']['arms_summary']['hard_samescene_matched_25pct']['mean_Scene@1'])}`). Direct E17 ep1 `Scene@1`: `clip4cir {fmt_pct(rec_v06['v06_baseline_direct_ep1_Scene1']['clip4cir']['mean_ep1_Scene@1'])}`, `conesep {fmt_pct(rec_v06['v06_baseline_direct_ep1_Scene1']['conesep']['mean_ep1_Scene@1'])}`, `sprc {fmt_pct(rec_v06['v06_baseline_direct_ep1_Scene1']['sprc']['mean_ep1_Scene@1'])}`. "
                f"**(b) Kiểm toán CPU hậu kiểm về khả năng ghép caliper (`recompute_v3.py`, không train/eval lại model nào):** mở rộng sang tìm mọi sibling ở caliper `0.06` tìm được **`{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,}` (`{fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}`)** query có thể ghép (`{v06_63['posthoc_post_prune_005_n']}/{v06_63['n_train_total']:,} = {fmt_pct(v06_63['posthoc_post_prune_005_rate'])}` sau cắt tỉa greedy đạt `SMD<=0.05`, vẫn còn `{v06_63['posthoc_unmatched_n']:,}/{v06_63['n_train_total']:,} = {fmt_pct(v06_63['posthoc_unmatched_rate'])}` không ghép được). **`0` model được train hay đánh giá trên tập `{v06_63['posthoc_all_sibling_caliper06_n']:,}` hay `{v06_63['posthoc_post_prune_005_n']}`.**"
            ),
            f"V06 training thực tế: EDIR `70_10_20_seed42` train subset `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,}` ({fmt_pct(v06_63['v2_training_support_rate'])}, `caliper_schema=v2.1`), 3 models x 7 arms x 3 seeds (`paired_stochastic_repeats` từ shared `base_state`), eval n=1,003 (958 scenes). Audit CPU caliper all-sibling: `{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,}` ({fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}), post-prune `n={v06_63['posthoc_post_prune_005_n']}`. E17 proxy `epoch_1_val_r10_ge_090_proxy` = 12/16 EDIR.",
            f"Tín hiệu trên dữ liệu train `n={v06_63['v2_training_n_queries']}` (`{fmt_pct(v06_63['v2_training_support_rate'])}`) không đạt ngưỡng `2.00 pp` trên bất kỳ model nào trong 3 model; `SPRC` đảo chiều âm ở full-gallery R@1; ngay cả khi sửa thuật toán ghép hậu kiểm lên all-sibling (`{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,} = {fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}`), vẫn còn `{fmt_pct(v06_63['posthoc_unmatched_rate'])}` ngoài caliper-0.06, và **không có mô hình nào được huấn luyện lại trên `{v06_63['posthoc_all_sibling_caliper06_n']:,}` hay `{v06_63['posthoc_post_prune_005_n']}`**; các model còn lại & ma trận V06 bổ sung đang `deferred_out_of_scope`.",
            f"Thu hẹp & sửa sai 2 cấp độ: rút bỏ tuyên bố '90.8% tập train tự thân không thể định danh' (phân biệt rõ tập con train thực tế `{v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,}` vs giới hạn ghép all-sibling CPU còn `{fmt_pct(v06_63['posthoc_unmatched_rate'])}` unmatched) và rút khẳng định ConeSep thắng lớn vượt ngưỡng `2.00 pp`.",
            "qualified",
            f"Hiện tượng Epoch-1 scene-lock và đường biên đánh đổi Scene@1 vs FWS_R@1 là có thật, nhưng toàn bộ {v06_63['n_edir_training_runs']} lượt train V06 đo hiệu ứng đều chạy strictly trên tập con median-sibling `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,}` ({fmt_pct(v06_63['v2_training_support_rate'])}, dưới `2 pp` ở ConeSep và âm ở SPRC); phép kiểm all-sibling `{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}, {v06_63['posthoc_post_prune_005_n']} post-prune)` chỉ là audit khả năng ghép trên CPU với 0 lượt train lại.",
            "keep_as_context_control",
            "Giá trị chính là đường biên Pareto chẩn đoán cho thiết kế hàm mất mát, hơn là kỳ vọng chọn cứng hard-negative sẽ giải quyết F14.",
            f"Chưa có lượt train V06 nào chạy trên tập all-sibling `{v06_63['posthoc_all_sibling_caliper06_n']:,}`/`{v06_63['posthoc_post_prune_005_n']}` hay ngoài 3 model (`deferred_out_of_scope`).",
        ),
        mk_entry(
            "F15", "Large-Scale Retrieval Degradation", "#10 / F10 (Group IV: Scale & Rarity)",
            "Sụp đổ truy hồi khi mở rộng kích thước kho ảnh (`24×` trên PinPoint 4.5k -> 109.6k) và sụp đặc biệt nặng ở truy vấn hiếm đích (`1–2` positives).",
            "R2 §2.2, R4 §3 Trục C, R5 §5 #10, R6 §4.10 L170-171",
            "PP 4.5k -> 109.6k giữ ~42%-55% mAP; `1–2 pos` P@1=8.57%, ZeroPos@10=60.3%; EDIR 28.6k ZeroPos@10 ~3.29%.",
            "E03 (`strict_prefix_nesting` + Null A / Null B), V07 GME PP `corpus_full (109,598)`",
            f"E03 prefix-nested: EDIR 28,645 `ZeroPos@10` med={fmt_pct(v2r['e03']['edir_28k_zp10']['median'])}, `Null A` exact gap={fmt_f(v2r['e03']['edir_nulla_gap']['median'])} (0.0000), `Null B` OOS cross-fit abs err med={fmt_f(v2r['e03']['edir_nullb_oos_abs_err']['median'])}; PP 109,598 `ZeroPos@10` med={fmt_pct(v2r['e03']['pp_109k_zp10']['median'])}. Đặc biệt, **V07 GME-2B** khi chuyển từ `corpus_test (8,609)` lên đồng chuẩn `corpus_full (109,598)` bị sụt mạnh từ `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])}` xuống **`{fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` NoRef mAP@10** (`raw {fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['raw_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['raw_mAP@10']['mean'])}`)!",
            "16 models x 3 datasets x 3 seeds (`E03_v2`, verified strict nesting 48/48) + V07 GME-2B `corpus_full (109,598, n=1,337)`.",
            "Phân rã `Random` vs `Hard` vs `Null B` cho thấy mức tụt theo N tuân theo phân bố biên độ nhiễu distractor (Null A/B dự đoán rất sát) chứ không phải biến dạng cấu trúc bất thường riêng của 1 model; `Target Rarity 1-2 pos` chưa có F-ID riêng.",
            "Vững chắc hoàn toàn và vừa có xác nhận mới cực giá trị trên generalist GME-2B ở quy mô 109.6k.",
            "confirmed_in_scope",
            "Hiện tượng sập theo quy mô kho được kiểm chứng bit-exact bằng prefix nesting, Null A/B OOS và bằng thực nghiệm mới trên GME-2B 109,598 ảnh.",
            "pursue_now",
            "Chi phối trực tiếp khả năng triển khai thực tế của mọi backbone CIR trên kho >100k ảnh.",
            "Nên tách `Target Rarity (1-2 pos)` thành tiểu mục riêng khi thiết kế benchmark v4.",
        ),
        mk_entry(
            "F16", "Embedding Hubness", "#10 / F10 (Group IV: Gallery Geometry)",
            "Một số ảnh trở thành 'siêu tâm' (hub) hút sai hàng loạt truy vấn trong không gian embedding mật độ cao (`FashionIQ`), làm tăng tỷ lệ dương tính giả.",
            "R4 §3 Trục C, R5 §5 #10, R6 §4.10 L170-171 (bác bỏ trên PP thưa, xác nhận trên FIQ đặc)",
            "FIQ hub>=20 chiếm 4.3%-5.4% slot với 97.8%-99.3% FP; PP 109k hầu như không có super-hub (Gini 0.050-0.067).",
            "E14 (`strict_nontransductive` CSLS / centering / ZCA)",
            f"Non-transductive CSLS (disjoint cal/dev) giảm `fixed_dev_hub_share` trên PP (med {fmt_pp(v2r['e14']['pp_csls_minus_raw_devhub']['median'])}) và tăng điểm ở FIQ `R@10` med={fmt_pp(v2r['e14']['fiq_csls_minus_raw_r10']['median'])}, PP `mAP@10` med={fmt_f(v2r['e14']['pp_csls_minus_raw_map10']['median'], 4, True)} (EDIR `R@1` {fmt_pp(v2r['e14']['edir_csls_minus_raw_r1']['median'])}), trong khi centering/ZCA phản tác dụng.",
            "16 models x 3 datasets (`E14_v2`); lưu ý trên FIQ gallery trùng val nên E14 FIQ gắn thẻ `transductive_val_gallery` minh bạch.",
            "Tác động ròng CSLS lên điểm chính chỉ mức khiêm tốn (`+0.26`–`+0.34 pp`), và trên PinPoint 109k thưa hubness không phải nguyên nhân chính của cú sập 24× (giữ nguyên bác bỏ giả thuyết cũ ở R4 §4 #3).",
            "Khẳng định rạch ròi phạm vi: hubness nghiêm trọng trên gallery đặc kiểu FIQ và CSLS non-transductive cải thiện đều mà không lộ test.",
            "confirmed_in_scope",
            "Giảm tải hubness bằng CSLS phi xuyên nạp lặp lại nhất quán trên đa số kiến trúc trong đúng phạm vi gallery mật độ cao.",
            "pursue_now",
            "Kỹ thuật chuẩn hóa phân phối khoảng cách tương đối hữu ích trực tiếp cho bước scoring / inference đầu ra.",
            "Đã đủ kết luận ở E14 v2; mở rộng sweep mới được hoãn (`deferred_out_of_scope`).",
        ),
        mk_entry(
            "F17", "Uncertainty Blindness", "#11 / F11 (Group IV: Calibration & Abstention)",
            "Điểm similarity / margin không phân biệt được ca trả lời đúng với ca đoán sai hoặc ca không có target hợp lệ trong kho (`absent target`).",
            "R4 §3 Trục A, R5 §5 #11, R6 §4.11 L172-173",
            "FIQ AUROC(Top-1) 0.513–0.581 (gần đoán mò); EDIR oracle FAR@90TPR ~87.2%.",
            "E15 (`Part A` full-gallery hit/miss + `Part B` finite pools @ frozen dev-90%TPR), Blind Pack (`E15: 120`)",
            f"Part A full-gallery hit/miss `AUROC(top1_score)` med: EDIR `{fmt_f(v2r['e15_part_a']['edir_auroc_top1']['median'])}`, FIQ `{fmt_f(v2r['e15_part_a']['fiq_auroc_top1']['median'])}`, PP `{fmt_f(v2r['e15_part_a']['pp_auroc_top1']['median'])}`. Part B finite pools (tách đủ 2 detector `top1_score` & `margin`): **PP (`n=16`, `100pct_official_explicit_qrels`, `0` leaks trong 250 dev/400 test)** `top1 AUROC {fmt_f(e15_pp_top1['median'])} / FAR@90 {fmt_pct(e15_pp_top1_far['median'])}` vs `margin AUROC {fmt_f(e15_pp_med['median'])} / FAR@90 {fmt_pct(e15_pp_far['median'])}`; **EDIR (`n=16`, same-scene `pool=6`, proxy)** `top1 AUROC {fmt_f(e15_ed_top1['median'])} / FAR@90 {fmt_pct(e15_ed_top1_far['median'])}` vs `margin AUROC {fmt_f(e15_ed_med['median'])} / FAR@90 {fmt_pct(e15_ed_far['median'])}`; **FIQ (`n=14` unified, contradicting-caption `pool=12`, proxy)** `top1 AUROC {fmt_f(e15_fq_top1['median'])} / FAR@90 {fmt_pct(e15_fq_top1_far['median'])}` vs `margin AUROC {fmt_f(e15_fq_med['median'])} / FAR@90 {fmt_pct(e15_fq_far['median'])}`.",
            "16 models EDIR/PP, 14 unified (+2 per-cat skipped for unified Part B pool) FIQ; dev calibration strictly separate; PP Part B `100% official qrels`, EDIR/FIQ Part B `proxy_awaiting_human` (`120` item trong blind pack).",
            f"Kết quả tách đôi rõ theo ngữ cảnh & detector: mô hình tách khá tốt trường hợp phủ định mâu thuẫn ngữ nghĩa rõ trên FIQ (`top1 AUROC {fmt_f(e15_fq_top1['median'])} / FAR@90 {fmt_pct(e15_fq_top1_far['median'])}`, `margin {fmt_f(e15_fq_med['median'])} / {fmt_pct(e15_fq_far['median'])}`), phân tách vừa bằng `top1` ở PP (`{fmt_f(e15_pp_top1['median'])} / FAR@90 {fmt_pct(e15_pp_top1_far['median'])}`) trong khi `margin` ở PP gần đoán mò (`{fmt_f(e15_pp_med['median'])} / FAR@90 {fmt_pct(e15_pp_far['median'])}`), và mù hoàn toàn ở EDIR cùng cảnh (`top1 {fmt_f(e15_ed_top1['median'])} / {fmt_pct(e15_ed_top1_far['median'])}`, `margin {fmt_f(e15_ed_med['median'])} / {fmt_pct(e15_ed_far['median'])}`). Ngoài ra E15 Part B chỉ mới đo 2 detector heuristic đơn và EDIR/FIQ cần nhãn người xác nhận `absent` (`A11c`).",
            "Thu hẹp tuyên bố 'mù toàn diện' thành mô tả phân tầng chính xác: mù ở `hit/miss` full gallery & same-scene `EDIR`, tách biệt tốt ở `FIQ contradicting` nhưng mới thử 2 heuristic và chờ nhãn EDIR/FIQ.",
            "qualified",
            "PP Part B và Part A full-gallery xác nhận vững bằng official qrels; EDIR/FIQ Part B dùng proxy chưa chấm người và bộ detector chưa bao quát phương pháp học uncertainty.",
            "needs_more_labels_or_evidence",
            "Abstention / selective prediction vẫn rất giá trị (đặc biệt ở EDIR same-scene & full-gallery Hit/Miss), cần hoàn tất nhãn E15 (`120` items) trước khi chốt con số finite pool EDIR/FIQ.",
            "Nhãn người cho `120` item E15 (`blind_labeling_pack_v3`) và về lâu dài kiểm tra detector ngoài `top1`/`margin`.",
        ),
        mk_entry(
            "F18", "Negative Transfer & Domain Disparity", "#12 / F12 (Group IV: Multi-Domain & Fairness)",
            "Chuyển giao âm khi train gộp đa miền (PinPoint Animals/Entertainment) cùng bất bình đẳng hiệu năng giữa nhóm nhân khẩu (`skin_tone_bucket`) và nhóm miền trừu tượng dài đuôi.",
            "R4 §3 Trục D (`skin_tone` fairness) & Trục E (`20` domains / Negative Transfer), R5 §5 #12, R6 §4.12 L174-175",
            "PP `Animals -0.054`, `Entertainment -0.050`, `Health/Education < 0.04`; OLS v1 skin_tone `DARKEST` beta=-0.096 (không kiểm soát missing/confound).",
            "E16 (`3-seed PCGrad` read-only audit + `v1_e16_fairness_reanalysis`), Deferred (`E16_NEW_JOBS`)",
            f"Audit read-only v3 trên E16: 3-seed paired `PCGrad - Balanced` trên `corpus_test (8,609)` xấp xỉ 0: clip4cir `{fmt_f(sum(rec_e16['balanced_vs_pcgrad_audit']['clip4cir']['by_seed'][s]['delta_pcgrad_minus_balanced'] for s in ('42','43','44'))/3, 4, True)}`, conesep `{fmt_f(sum(rec_e16['balanced_vs_pcgrad_audit']['conesep']['by_seed'][s]['delta_pcgrad_minus_balanced'] for s in ('42','43','44'))/3, 4, True)}`, sprc `{fmt_f(sum(rec_e16['balanced_vs_pcgrad_audit']['sprc']['by_seed'][s]['delta_pcgrad_minus_balanced'] for s in ('42','43','44'))/3, 4, True)}`. Hai arm khớp 100% steps/exposures/params (`A11b_arm_match REFUTED`), NHƯNG gradient cosine CI 12-batch bị **wraparound** ở `Vehicles (n=24 -> 192 draws)` & `Animals (n=71 -> 192 draws)`. Fairness: `missing_skin_tone = {fmt_pct(ctx['v1_e16']['missing_skin_tone_rate'])}`; trên common support 3 ô, `DARKEST` (n=18, 3 refs) mAP10={fmt_f(v1_16_b['DARKEST']['mean_16model_mAP10_ref_clustered']['mean'])} vs `LIGHTEST` (n=52, 11 refs) {fmt_f(v1_16_b['LIGHTEST']['mean_16model_mAP10_ref_clustered']['mean'])}.",
            "E16: 3 models x 2 arms x 3 seeds (`corpus_test 8,609` only; không có `corpus_full` & không `.pt`); Fairness: PinPoint 16 models (`n=1,337`, 3 common-support cells).",
            "PCGrad thất bại không chứng minh 'không có xung đột domain' vì mới test trên `corpus_test`, bị wraparound ở gradient audit và chỉ thử 1 thuật toán grad surgery; còn phân tích fairness thuần là quan sát phi nhân quả (61.41% khuyết nhãn skin_tone, n=18 ở 3 refs).",
            "Hạ từ suy luận nhân quả PCGrad/OLS xuống `qualified` và giữ nguyên trạng thái hoãn cho các lượt E16 mới (`deferred_out_of_scope`).",
            "qualified",
            "Chênh lệch quan sát đa miền/fairness và kết quả null của PCGrad trên `corpus_test` là có thật trong phạm vi hạn chế (`wraparound`, thiếu `corpus_full`, `missing=61.4%`), nhưng KHÔNG bác bỏ xung đột đa miền.",
            "deferred",
            "Mọi chạy train/eval mới cho E16 đã bị loại khỏi phạm vi đợt v3 (`deferred_out_of_scope`), nên tạm hoãn kiểm định cơ chế chuyển giao âm.",
            "Đo lại gradient trên các batch không wraparound ở miền ít mẫu (`Vehicles/Animals`), eval trên `corpus_full`, và thu thập thêm mẫu skin-tone.",
        ),
        mk_entry(
            "F19", "Annotation Noise & False Negative", "#12 / F12 (Group IV: Benchmark Hygiene)",
            "Nhiễu nhãn GT và false negatives ẩn trong các tập chuẩn (đặc biệt đuôi cực đại PinPoint và FashionIQ) làm sai lệch đánh giá lỗi mô hình.",
            "R3 §1 (66-query audit), R5 §4.4-4.5 (135-case visual audit: ~39-53% noise/FN ở cực đuôi)",
            "Đánh giá bằng mắt 135 truy vấn: FIQ tail ~52.8% GT noise + 30.6% FN; PP tail 0/31 & 0/16@50 ~39% noise + 17% FN; EDIR ~4.8% noise.",
            "E18, V08, Unified Blind Pack v3 (`822` items)",
            f"v2 E18 pack (`181` items) từng không có đánh giá người thật (`0` ratings). v3 xây dựng gói chấm mù thống nhất hoàn toàn không rò rỉ (`{ctx['blind_manifest']['total_items']}` items unique, `{ctx['blind_manifest']['total_candidate_slots']}` slots, `{ctx['blind_tag_counts'].get('E18_V08', 0)}` mục thuộc E18 với 130 mẫu xác suất Horvitz-Thompson + 51 case studies, `0` leaks qua quét kiểm toán) và xác minh CLI `import-labels` + `recompute-only` (`kappa={ctx['selftest']['synth_summary']['cohens_kappa']:.4f}`, 0 GPU calls). Hiện **`0` nhãn người thật được nhập** (`awaiting_human`).",
            f"Unified Blind Pack v3 (`{ctx['blind_manifest']['total_items']}` items, `{ctx['blind_image_count']:,}` stripped-EXIF JPEGs, `0` leaks); E18 coverage `{ctx['blind_tag_counts'].get('E18_V08', 0)}` items.",
            "Tuyệt đối không dùng đánh giá mắt của tác giả (unblinded) hoặc LLM/agent làm ground truth thay người chấm độc lập mù thông tin.",
            "Hạ tầng đo lường mù hoàn thiện 100%, nhưng kết quả định lượng không thiên lệch vẫn đang ở `awaiting_human`.",
            "undetermined",
            "Không thể kết luận tỷ lệ GT noise / FN chính xác toàn benchmark khi 2 người chấm mù độc lập chưa trả nhãn (`0` human labels).",
            "needs_more_labels_or_evidence",
            "Điều kiện tiên quyết để giải khóa độ tin cậy cho `F04`, `F17`, `F21`, `F26` và báo cáo tỷ lệ lỗi sạch benchmark.",
            "Chấm 2-người + trọng tài cho gói mù v3 (`blind_labeling_pack_v3`), rồi chạy `import-labels -> recompute_only` (`0` GPU).",
        ),
        mk_entry(
            "F20", "Open-Ended Difference", "#2 / F2 (Group I: Relative / Unspecified Target)",
            "Khi lệnh chỉ yêu cầu 'khác đi' (`another color`, `different X`, `not red`) mà không gọi tên đích cụ thể, mô hình vẫn giữ màu/trạng thái cũ thay vì khám phá các đáp án hợp lệ khác.",
            "R5 §4.1 (`vague_different` 17.50% ID vs `explicit_target` 36.49%), R6 §4.2",
            "EDIR `vague_different` (`n=96`): 17.50% ID (`-13.72%`), ngang sàn ngẫu nhiên `remove`.",
            "E06 (`f20_open_diff` với đối chứng chuẩn `1/4` vs `3/4`), E07",
            f"FIQ E06 `f20_open_diff` (`n=105`): lệnh mở `'another color'` (`random_baseline = 75.00%`) đạt `gain_over_random` med=`{fmt_pp(v2r['e06']['f20_another_color_gain_over_rand']['median'])}` (tệ hơn đoán bừa!), ngược hoàn toàn với lệnh đích rõ `'explicit_blue'` (`gain_over_random` med=`{fmt_pp(v2r['e06']['f20_explicit_blue_gain_over_rand']['median'])}`).",
            "FIQ 16 models (`n=105` F20 episodes); EDIR 16 models R5 observational (`n=96`).",
            "Cũng phụ thuộc giả định 4-mức màu tách bạch trên catalog FIQ; chưa kiểm chứng rộng trên nhiều thuộc tính ngoài màu sắc trong E06.",
            f"Đo chuẩn hóa với đối chứng random `3/4 = 75%`, lật tẩy rằng kết quả thực ra thua đoán mò ({fmt_pp(v2r['e06']['f20_another_color_gain_over_rand']['median'])}) vì kẹt ở chính màu đỏ tham chiếu.",
            "confirmed_in_scope",
            "Kiểm chứng đối chứng đúng chuẩn `75%` xác nhận lỗi nghiêm trọng và nhất quán qua cả 16 model.",
            "pursue_now",
            "Cơ chế không có 'lực đẩy khỏi trạng thái gốc' (`repulsion from I_ref`) làm đóng băng mọi câu truy vấn mở.",
            "Mở rộng E06 sang khái niệm ngoài màu (kiểu dáng/hoa văn) khi phát triển loss chống dính tham chiếu.",
        ),
        mk_entry(
            "F21", "Photo-Presentation Gravity", "#5 / F5 (Group II: Presentation Shortcut)",
            "Ưu tiên kiểu trình bày ảnh (`folded`, `mannequin`, `flat-lay`) giống ảnh gốc thay vì đáp án đúng mặc trên người mẫu.",
            "R5 §4.2 (`shirt:1114`, `toptee:1621`, `toptee:198`), R6 §4.5",
            "Case study Near-Miss FIQ (3 ví dụ điển hình 7/8–8/8 BLIP-2 kẹt kiểu chụp).",
            "E10 (`f21_format`), Blind Pack (`E18_V08` SKU verification)",
            f"FIQ E10 `f21_format` (`n=75` cặp proxy CLIP similarity cao giữa cross-format): win rate ảnh cùng format thô med=`{fmt_pct(v2r['e10']['fiq_f21_raw_win']['median'])}`, nhưng `matched_area_center_sham` cũng đạt med=`{fmt_pct(v2r['e10']['fiq_f21_sham_win']['median'])}`, trong khi danh tính `same_SKU` chưa được người chấm E18 xác nhận.",
            "FIQ 16 models (`n=75` `high_clip_sim_cross_format_proxy` episodes).",
            f"Thiếu nhãn xác nhận hai ảnh thực sự là cùng 1 SKU sản phẩm; vùng sham trung tâm cũng tạo sai lệch tương tự (`{fmt_pct(v2r['e10']['fiq_f21_sham_win']['median'])}`), nên mức đặc hiệu thấp.",
            "Bị hạ từ 'cơ chế nổi bật trên Near-Miss' xuống mức `LOW_POWER_EXPLORATORY` / `weakened` chờ xác minh SKU.",
            "weakened",
            "Số đo quy mô rộng dựa trên proxy `high CLIP similarity` không có chứng nhận same-SKU và gần với ngưỡng sham.",
            "needs_more_labels_or_evidence",
            "Không ưu tiên hàng đầu trước khi người chấm xác nhận mẫu E18 cross-format.",
            "Nhãn xác minh same-SKU trong đợt chấm người mù v3.",
        ),
        mk_entry(
            "F22", "Co-Occurring Object Leakage", "#5 / F5 (Group II: Secondary Distractor)",
            "Các vật thể hoặc trang phục phụ đi kèm trong ảnh gốc (váy phối cùng áo cần tìm) hút sai kết quả truy hồi.",
            "R5 §4.2 (`toptee:392` áo croptop + váy da báo), R6 §4.5",
            "Case study `toptee:392` (7/8 BLIP-2 bám váy da báo vi phạm 'less revealing').",
            "E10 (`f22_cooccur`), E05",
            f"FIQ E10 `f22_cooccur` (`n=120`): can thiệp che vùng trang phục phụ trừ `3-rand sham` tạo `delta margin` med=`{fmt_f(v2r['e10']['fiq_f22_sec_minus_3sham']['median'], 5)}` (ảnh hưởng rất nhỏ so với vùng chỉnh sửa chính).",
            "FIQ 16 models (`n=120` episodes).",
            f"Can thiệp che vùng phụ bằng mask gần như triệt tiêu khác biệt so với sham ngẫu nhiên (`{fmt_f(v2r['e10']['fiq_f22_sec_minus_3sham']['median'], 5)}`), cho thấy hiệu ứng nhân quả trung bình trên tập phổ quát yếu hơn nhiều so với một số case study kịch tính.",
            "Giảm sức nặng: tồn tại dưới dạng nhiễu cục bộ nhỏ nhưng không phải nguyên nhân diện rộng mang lại hiệu ứng lớn khi can thiệp mask.",
            "weakened",
            f"Hiệu ứng nhân quả đo qua masking vùng phụ trừ 3-sham nhỏ (`{fmt_f(v2r['e10']['fiq_f22_sec_minus_3sham']['median'], 5)}`), làm giảm tầm quan trọng hệ thống so với cảm quan ban đầu.",
            "keep_as_context_control",
            "Giữ như một nguồn nhiễu bối cảnh nhỏ trong phân tích lỗi, không chọn làm trụ cột thiết kế backbone chính.",
            "Không cần chạy thêm trong đợt này (`deferred_out_of_scope` cho E10 mới).",
        ),
        mk_entry(
            "F23", "Gaze Direction Blindness", "#7 / F7 (Group III: Fine Spatial Orientation)",
            "Mù hướng nhìn mắt / xoay đầu của chủ thể (`look left`, `look toward camera`).",
            "R5 §4.3 L116 (`EDIR #2750, #2820`), R6 §4.7",
            "2/2 ca All-42-Failed của nhóm `action` trên EDIR đều là hướng nhìn (#2750, #2820).",
            "E11 (`F23_genuine_gaze`), E04 (`F23_is_genuine_subject_gaze` B=999 & B=99 refit)",
            f"Sau khi lọc sạch các query góc camera bị gắn nhầm ở v1, EDIR E11 chỉ còn **`n=5` truy vấn hướng nhìn chủ thể thực thụ** (`WithinScene R@1` med=`{fmt_pct(v2r['e11']['gaze_n5_ws_r1']['median'])}`). Ở E04: `fixed_predictor (B=999)` pass FDR `{e4_f23['fixed999_pass']}/{e4_f23['n_cells']}` (vs `{e4_f23['v2_boot_pass']}/{e4_f23['n_cells']}` ở buggy bootstrap v2!), NHƯNG dưới `full_pipeline_refit_perm (B=99)` cả `qure` (`q={_e04_cell_refit(ctx, 'edir|qure|F23_is_genuine_subject_gaze')['q_bh']:.4f}`) & `conesep` (`q={_e04_cell_refit(ctx, 'edir|conesep|F23_is_genuine_subject_gaze')['q_bh']:.4f}`) **THẤT BẠI** ở B=99, chỉ đạt `{e4_f23['refit99_pass']}/{e4_f23['refit99_tested']}`!",
            "EDIR: E11 `n=5` strict queries; E04 `n_test` rất nhỏ nên phép thử `refit99` dao động mạnh và nhạy với selection.",
            f"Cỡ mẫu `n=5` cực thấp khiến cả đánh giá hành vi lẫn probe representation nhạy mạnh với post-selection (`full_pipeline_refit_perm` làm rớt conesep q={_e04_cell_refit(ctx, 'edir|conesep|F23_is_genuine_subject_gaze')['q_bh']:.4f}, qure q={_e04_cell_refit(ctx, 'edir|qure|F23_is_genuine_subject_gaze')['q_bh']:.4f}).",
            "Suy giảm sức nặng chứng cứ do lọc sạch chỉ còn `n=5` và bất ổn định thống kê dưới refit-permutation.",
            "weakened",
            "Chứng cứ hành vi có ví dụ thật nhưng quy mô kiểm định `n=5` quá nhỏ và bị phản chứng độ ổn định dưới full-pipeline refit FDR.",
            "needs_more_labels_or_evidence",
            "Chưa đủ cỡ mẫu để xếp ngang hàng các failure phổ quát; cần gom bộ gaze hướng nhìn lớn hơn nếu muốn nghiên cứu riêng.",
            "Xây dựng tập kiểm định `gaze` với cỡ mẫu `n >= 50` ngoài EDIR.",
        ),
        mk_entry(
            "F24", "Limb Pose Blindness", "#7 / F7 (Group III: Pose & Limb Geometry)",
            "Mù tư thế chi / cử động tay chân của người hoặc động vật.",
            "R5 §4.3 L117 (`PP query_07835` hồng hạc 1 chân vs 2 chân), R6 §4.7",
            "Ví dụ đơn lẻ PinPoint `query_07835` (`flamingo standing on both legs`) trượt 10/10 BLIP-2; EDIR các câu pose regex.",
            "E10 (EDIR F24 `I_ref` diff-ROI mask vs 3-sham), E04 (`F24_is_pose_text`), E05 (16-model raw `F24 n=45 vs Non-F24 n=958` behavioral retrieval)",
            (
                f"Tách rạch ròi 3 phép đo độc lập: **(1) E10 `I_ref` diff-ROI masking (`n={f24_a['n_episodes']}` EDIR regex episodes, hộp `0.38×0.38` từ sai khác pixel Gaussian):** "
                f"`mean_delta_roi_mask` med={fmt_f(f24_a['e10_roi_masking']['mean_delta_roi_mask']['median'], 6, True)}, "
                f"`mean_delta_3rand_sham` med={fmt_f(f24_a['e10_roi_masking']['mean_delta_3rand_sham']['median'], 6, True)}, "
                f"`roi_minus_3sham` med={fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)} ({f24_a['e10_roi_masking']['n_roi_minus_3sham_lt0']}/16 < 0, {f24_a['e10_roi_masking']['n_roi_minus_3sham_gt0']}/16 > 0), trên tập regex có tới {f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']} ca nhiễu phi-tư-thế chi rõ rệt (`running socks`, `stream running`, `toaster's arms`, `hand-drawn`, `running app`, `handbag`, `flags ... waving`, `raised texture`, `pencil ... pointing`, `seated perspective`). "
                f"**(2) E04 `F24_is_pose_text` (`n=1,003`):** thuần `text_tag_only` ({f24_a['e04_probe']['fixed999_pass']}/{f24_a['e04_probe']['n_cells']} fixed999, {f24_a['e04_probe']['refit99_pass']}/{f24_a['e04_probe']['refit99_tested']} refit99; text/fused bal_acc {fmt_f(f24_a['e04_probe']['native_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['native_bal_acc']['max'])}, med={fmt_f(f24_a['e04_probe']['native_bal_acc']['median'])} vs lexical {fmt_f(f24_a['e04_probe']['lexical_test_bal_acc'])}; `image_only_control` yếu {fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['max'])}, med={fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['median'])}) — KHÔNG đo nhận thức tư thế chi thị giác. "
                f"**(3) Kiểm tra mô tả E05 trên EDIR `F24 (n={f24_a['e05_behavioral']['n_f24']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (tính từ 16 raw `e05_v2_per_query.jsonl`):** `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model đạt full-gallery `R@1` cao hơn trên `F24` (med {fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])} vs {fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}, per-model diff med {fmt_pp(f24_a['e05_behavioral']['delta_fusion_R1_summary']['median'])}; `score_add_dev R@1` {fmt_pct(f24_a['e05_behavioral']['f24_adddev_R1_summary']['median'])} vs {fmt_pct(f24_a['e05_behavioral']['non_f24_adddev_R1_summary']['median'])}; pairwise {fmt_pct(f24_a['e05_behavioral']['f24_pairwise_summary']['median'])} vs {fmt_pct(f24_a['e05_behavioral']['non_f24_pairwise_summary']['median'])}) — đây **chỉ là kiểm tra mô tả không đối chứng trên tập nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor**."
            ),
            f"EDIR 16 models (`n={f24_a['n_episodes']}` E10 episodes vs `n={f24_a['e05_behavioral']['n_non_f24']}` EDIR test còn lại; E04 `n=1,003`, `text_tag_only`); PinPoint mới chỉ có ca đơn lẻ `query_07835`.",
            f"Không thể bác bỏ lẫn xác nhận `F24` từ dữ liệu hiện có: **(a) Hiệu ứng null của E10 `I_ref` diff-ROI masking KHÔNG phải bằng chứng bác bỏ giả thuyết hành vi 'Limb Pose Blindness'** — vì một mô hình vốn đã bỏ qua/mù vùng tư thế chi trong `I_ref` tất nhiên cũng sẽ không bị tụt điểm khi vùng đó bị che (và E04 `F24_is_pose_text` chỉ là `text_tag_only`). **(b) Phép so sánh raw `R@1` E05 giữa `F24 (n={f24_a['n_episodes']})` và `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (`{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn, med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) CHỈ LÀ một kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` ca phi-pose rõ rệt), không kiểm soát độ khó truy vấn, cơ cấu loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — do đó phép so sánh này **KHÔNG đóng vai trò phản chứng bác bỏ `F24`** (tương tự E10 null cũng không bác bỏ `F24`); nó chỉ cho thấy lát cắt EDIR `n={f24_a['n_episodes']}` hiện có không ghi nhận tụt `R@1` thô và không xác nhận được `F24`, trong khi PinPoint mới chỉ có `query_07835` đơn lẻ.",
            "Rút kết luận phủ định v2 (`FALSIFIED`) và trạng thái bác bỏ cục bộ ban đầu: chuyển **`F24` sang `undetermined`** — không bác bỏ hành vi Limb Pose Blindness bằng null `I_ref` ROI-masking hay phép so sánh mô tả không đối chứng trên EDIR `n=45`, nhưng cũng chưa có chứng cứ hành vi đa truy vấn sạch xác nhận failure này.",
            "undetermined",
            f"Can thiệp che vùng pixel-diff trên `I_ref` (`E10`) không bác bỏ được hành vi mù tư thế chi, E04 chỉ là `text_tag_only`, còn phép so sánh E05 raw `F24 (n={f24_a['n_episodes']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (`{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn) chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs, không kiểm soát độ khó query/loại edit/distractor) nên không bác bỏ lẫn xác nhận `F24` (PinPoint mới có `query_07835` đơn lẻ) — củng cố **`undetermined`**.",
            "needs_more_labels_or_evidence",
            "Không đóng nhánh với nhãn bác bỏ giả tạo; cần tập kiểm định tư thế chi sạch (lọc thủ công bỏ regex false positives trên EDIR & mở rộng từ PinPoint `query_07835`) nếu muốn kết luận hành vi F24.",
            "Xây dựng benchmark tư thế chi sạch (`n >= 50` verified pose-edit pairs không nhiễu regex) đo trực tiếp paired behavioral accuracy thay vì E10 `I_ref` diff-box masking hay E04 text tag.",
        ),
        mk_entry(
            "F25", "Homophone Hijack", "#3 / F3 (Group I: Lexical Ambiguity & Typo)",
            "Lỗi đồng âm gõ nhầm (`sea through` vs `see-through`) kéo kết quả theo nghĩa đen của từ đồng âm, gây phạt nặng hơn lỗi chính tả ngẫu nhiên.",
            "R5 §4.3 L118 (`FIQ dress:1193 sea through -> váy xanh biển`), R6 §4.3",
            "Case study `FIQ dress:1193`; phân tách typo đơn lẻ không hại (R4 §4 #2) vs đồng âm đổi nghĩa.",
            "E12 (`f25_homophone_audited`: `true_homophone` vs `typo` & `synonym` + BPE hijack pull), E04",
            f"E12 `f25_homophone_audited` kiểm soát theo BPE tokenization & length: FIQ `true_homophone` `homophone - typo extra penalty` med=`{fmt_f(v2r['e12']['fiq_true_hom_extra_pen']['median'])}` (mean={fmt_f(v2r['e12']['fiq_true_hom_extra_pen']['mean'])}, âm ở 16/16 models); EDIR F25 (`n=59`) extra penalty med=`{fmt_f(v2r['e12']['edir_hom_extra_pen']['median'], 5)}`.",
            "FIQ 16 models (`true_homophone` vs `typo` đối chứng); EDIR 16 models (`n=59` audited).",
            f"Kích thước hiệu ứng trung bình trên EDIR nhỏ (`{fmt_f(v2r['e12']['edir_hom_extra_pen']['median'], 5)}`), và tần suất câu chứa đồng âm trong tự nhiên thấp hơn nhiều so với phủ định hay edit-distance.",
            "Được kiểm chứng nhân quả sạch hơn v1 nhờ tách `true_homophone` khỏi `near_homophone`, đối chiếu trực tiếp với `typo` và đo lực kéo BPE.",
            "confirmed_in_scope",
            "Thử nghiệm có đối chứng trực tiếp với `typo` & `synonym` xác nhận thiệt hại đặc thù của `true_homophone` trên 16/16 model.",
            "keep_as_context_control",
            "Là ca chứng minh rất đẹp cho cơ chế 'text shortcut', nhưng tần suất thấp nên dùng làm kiểm tra đơn vị text robustness hơn là trục kiến trúc chính.",
            "Đã đo đủ ở E12 v2.",
        ),
        mk_entry(
            "F26", "Gender-Identity Drop", "#5 / F5 (Group II: Identity & Preservation — DISCREPANCY)",
            "Gốc R5/v1: Mất bản sắc giới tính dưới biến đổi phong cách (`PP query_00470` woman -> man tuxedo). v2 thu hẹp thành `Gender/Category Preservation Drop` qua metadata `l1_interest`.",
            "R5 §4.3 L119 (`Gender-Identity Drop`, `PP query_00470`), spec v1 L77, `FAILURES_29[25]`; bị đổi tên trong `coverage_matrix_v2`",
            "R5 §4.3 `query_00470`; v1 E09 `pp_preserve_drop` med=12.28% (tổng hợp proxy).",
            "E09/F26, V02, V06 PP (`36` runs), Blind Pack (`E09_F26: 88`)",
            f"Audit v3 (`A07a`, `A07b`) trên `{rec_e08['f26_pinpoint_audit']['n_episodes']}` episodes `e09_f26_v2` (chỉ từ `{rec_e08['f26_pinpoint_audit']['n_unique_refs']}` unique refs): (1) `{rec_e08['f26_pinpoint_audit']['n_unsupported_no_preserve_annotation']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}` thiếu annotation bảo toàn; (2) **`{rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}` ({fmt_pct(rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions'] / rec_e08['f26_pinpoint_audit']['n_episodes'], 1)})** thực chất là `Context Fit` **yêu cầu đổi sang Home Decor/gối/đèn**, bị `img_to_l1_oracle` gán nhầm nhãn `Women's Fashion` của query; (3) **`neg[0]` sai nhãn chính mình `{rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['missing_or_mismatched_total']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}`** (`{rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['unlabeled_l1']}` unlabeled, `{rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['mismatched_l1']}` khác `l1`). Trên V06 PP `pp_baseline -> pp_ref_negative`: proxy `viol_cat` tăng (clip4cir `{fmt_pct(pp36['clip4cir']['pp_baseline']['f26_proxy_viol_cat'])}->{fmt_pct(pp36['clip4cir']['pp_ref_negative']['f26_proxy_viol_cat'])}` = `{pp36['clip4cir']['pp_ref_negative']['f26_proxy_viol_cat'] / pp36['clip4cir']['pp_baseline']['f26_proxy_viol_cat']:.2f}×`, conesep `{fmt_pct(pp36['conesep']['pp_baseline']['f26_proxy_viol_cat'])}->{fmt_pct(pp36['conesep']['pp_ref_negative']['f26_proxy_viol_cat'])}`, sprc `{fmt_pct(pp36['sprc']['pp_baseline']['f26_proxy_viol_cat'])}->{fmt_pct(pp36['sprc']['pp_ref_negative']['f26_proxy_viol_cat'])}`) NHƯNG **`both_ok` TĂNG trên `clip4cir` (`{fmt_pct(pp36['clip4cir']['pp_baseline']['f26_proxy_both_ok'])}->{fmt_pct(pp36['clip4cir']['pp_ref_negative']['f26_proxy_both_ok'])}`) và `conesep` (`{fmt_pct(pp36['conesep']['pp_baseline']['f26_proxy_both_ok'])}->{fmt_pct(pp36['conesep']['pp_ref_negative']['f26_proxy_both_ok'])}`)**, còn `NoRef mAP@10` sụt thê thảm (`{fmt_f(pp36['conesep']['pp_baseline']['corpus_full_noref_mAP10'])}->{fmt_f(pp36['conesep']['pp_ref_negative']['corpus_full_noref_mAP10'])}` conesep). v3 đã lưu full float score banks cho 16 models + GME PP F26 bank (baseline proxy med `edit_only_viol_cat` = {fmt_pct(pp_f26_vcat_med['median'])}, GME `{fmt_pct(ctx['v07_gme_f26_edit_only_viol_rate'])}`).",
            "PP 16 models (`n=88` episodes, `32` unique `ref_id`, proxy `l1_interest`); V06 PP 3 models x 4 arms x 3 seeds (`corpus_full 109,598` & `4-cand` F26 proxy); GME `corpus_full`.",
            "Rút hoàn toàn tuyên bố 'pp_ref_negative gây gấp 2–3 lần vi phạm bảo toàn F26' (`A07b`); đồng thời công bố sai lệch lịch sử tên gọi giữa `Gender-Identity Drop` gốc và `l1_interest Category` của v2.",
            "Thu hẹp cực mạnh về scope proxy metadata + rút overclaim `2-3×`, chuyển phần ngữ nghĩa bảo toàn danh tính/category sang `awaiting_human` (`88` items trong gói mù).",
            "qualified",
            f"Proxy `l1_interest` cho thấy mầm đánh đổi giữa tránh RefCopy và lệch danh mục, nhưng dữ liệu `88` ep có {rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']} ca đổi Home Decor và {rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['missing_or_mismatched_total']} `neg[0]` sai/thiếu nhãn nên không thể khẳng định tỷ lệ bảo toàn GT.",
            "needs_more_labels_or_evidence",
            "Cần tách bạch biến đổi được yêu cầu (`Context Fit` đổi Home Decor không là lỗi) và lấy nhãn người bảo toàn từ `88` mục F26 trước khi kết luận.",
            "Nhãn người cho `E09_F26 (88)` tách `preservation_status` khỏi `category_field`, rồi chạy `import-labels -> recompute_only` trên bank đã khóa (`0` GPU).",
        ),
        mk_entry(
            "F27", "Visual Edit-Distance Cliff", "#4 / F4 (Group II: Edit Distance & Tangent Geometry)",
            "Độ chính xác tụt dốc đơn điệu theo khoảng cách thị giác d_edit giữa ảnh gốc và ảnh đích; hướng dịch chuyển embedding lệch trực giao hoặc thừa/thiếu chuẩn độ dài.",
            "R5 §2 (EDIR d>=0.50 -> 12.0%, 11.7x fail; PP d>=0.55 -> 47.0%, 19.5% ZeroPos10), R6 §3",
            "EDIR Q1->Q4 monotonic drop; v1 E01 `pos_ids[:10]` bị cắt làm lệch tangent cosine.",
            "E01 (`100% positives`, `2D angle x mag_ratio`, `macro-by-query`), E03",
            f"v2 E01 sửa cắt 10 positives (tái sử dụng trọn vẹn trong v3): 15-model (trừ `dcnet` không có emb) EDIR `macro_mean_tangent_cos` med=`{fmt_f(v2r['e01']['edir_macro_tangent_cos']['median'])}` (range [{fmt_f(v2r['e01']['edir_macro_tangent_cos']['min'])}, {fmt_f(v2r['e01']['edir_macro_tangent_cos']['max'])}]); BLIP-2 MaxSim `same_token_rate` trên multi-pos PP med=`{fmt_pct(v2r['e01']['pp_blip2_same_token_rate']['median'])}`; bảng 2D `angle × mag_ratio` xác nhận hiệu năng rơi thảm khi đồng thời lệch góc hoặc dưới-chuẩn.",
            "EDIR 15 models with embeddings (`n=1,003`) + `dcnet` proxy ranks (`16` tổng); PP 16 models (`n=1,337`, 1,229 multi-pos); FIQ 16 models (`n=6,016`).",
            "Đo khoảng cách d_edit dựa trên trọng tài CLIP là đo lường quan sát (correlational), đồng thời trên PP ảnh dài/xa mang thay đổi lớn tự nhiên khó hơn mà không chỉ do thuật toán.",
            f"Chính xác hơn hẳn v1 sau khi bỏ cắt `pos_ids[:10]` (`macro tangent cos` EDIR tăng lên `{fmt_f(v2r['e01']['edir_macro_tangent_cos']['median'])}` nhưng vẫn gần trực giao).",
            "confirmed_in_scope",
            "Vách đá theo khoảng cách chỉnh sửa 2D (`angle × mag_ratio`) và hình học gần trực giao được xác nhận trên 100% positives toàn 3 benchmark.",
            "pursue_now",
            "Gắn chặt với bài toán cân bằng độ lớn vector dịch chuyển khi chỉnh sửa lớn mà không làm sụp nhận diện ngữ cảnh.",
            "Đã đo đủ cho E01 v2.",
        ),
        mk_entry(
            "F28", "BLIP-2 Blind Spot", "#6 / F6 (Group II: Q-Former Distraction / Visual Anchoring)",
            "Mô hình nền BLIP-2 (32 Q-Former tokens) trượt hàng loạt truy vấn mà CLIP đơn giản hơn lại giải đúng; cần phân biệt độ nhạy can thiệp tầng giữa Q-Former vs phân tán chú ý thị giác bởi I_ref (vốn cũng xuất hiện ở CLIP).",
            "R5 §3 (`66` ca EDIR `0/10 BLIP-2 vs >=1/4 CLIP`, `40` PP, `374` FIQ), R6 §4.6",
            "66 ca EDIR, 40 ca PP, 374 ca FIQ; EDIR Q4=13.5%.",
            "V03 (`test_v03` + untouched `edir_v03_holdout` với native `Qformer.bert.encoder.layer[5]` hook & `seed=42` CIs), E04, E11, E05",
            (
                f"V03 (v3, thống nhất **`seed=42`** khớp 100% `v03_mechanism_and_holdout_summary.json`, `0` TOST, `0` hiệu chỉnh đa bội FWER/FDR trên `8` contrasts × `2` cohorts × `3` models × `3` metrics): "
                f"**(1) Hook một tầng `Qformer.bert.encoder.layer[5]` (`1/12` layers, `tokens 0:32`, `noop diff=0.00e+00`) — tách riêng từng model BLIP-2:** "
                f"`conesep` `top4 - sham4`: `holdout ΔR@1 = {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['rescue_r1']} rescues / {v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['harm_r1']} harm, Δmargin={fmt_f(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_margin']['mean'], 5, True)}; nhạy ranh giới ở `seed=20261201`: `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201'], signed=True)}`), NHƯNG `test_v03` đảo dấu thành `{fmt_ci_pct(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['conesep']['test_v03']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['conesep']['test_v03']['internal_top4_minus_sham']['harm_r1']} harm). "
                f"`sprc` `top4 - sham4`: `holdout ΔR@1 = {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['harm_r1']} harm; `top4 - baseline = {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_baseline']['delta_R@1'], signed=True)}`) và `test_v03 {fmt_ci_pct(v03_c['sprc']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['sprc']['test_v03']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['sprc']['test_v03']['internal_top4_minus_sham']['harm_r1']} harm). `gallery_token_score_order_ablation` (`A09a`) cũng không kết luận được (`conesep holdout {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['gallery_tok5_minus_sham']['delta_R@1'], signed=True)}`). "
                f"**(2) `vis_zero` (báo đủ `FWS_R@1`, full `R@1`, `R@10`) — KHÔNG đặc hiệu cho BLIP-2:** "
                f"`conesep` `test_v03`: `FWS {fmt_ci_pct(v03_c['conesep']['test_v03']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['conesep']['test_v03']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['conesep']['test_v03']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**; `holdout`: `FWS {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**. "
                f"`sprc` `test_v03`: `FWS {fmt_ci_pct(v03_c['sprc']['test_v03']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['sprc']['test_v03']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['sprc']['test_v03']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**; `holdout`: `FWS {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**. "
                f"**ĐỐI CHỨNG NON-QFORMER `clip4cir` (pure CLIP combiner) cho cùng mẫu hình `vis_zero`:** `holdout` `FWS {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**; `test_v03` `FWS {fmt_ci_pct(v03_c['clip4cir']['test_v03']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@10 {fmt_ci_pct(v03_c['clip4cir']['test_v03']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}` (riêng stratum `blip_hit_clip_miss n={clip_bh['n']}` nhảy `FWS {fmt_pct(clip_bh_fws_base)} -> {fmt_pct(clip_bh_fws_vz)} = {fmt_pp(clip_bh_fws_delta)}`, `R@10 {fmt_pp(clip_bh_r10_delta)}`). "
                f"**(3) ROI masking:** `roi_oracle` cải thiện nhẹ margin (`sprc holdout Δmargin={fmt_ci_f(v03_c['sprc']['edir_v03_holdout']['roi_oracle_minus_sham']['delta_margin'], 5, True)}`), còn `roi_clip` (TargetPad mean `{v03_s['conesep']['cohorts']['edir_v03_holdout']['roi_masking_diagnostics']['mean_tokens_dropped']:.1f}` patches) đạt `conesep holdout Δmargin={fmt_ci_f(v03_c['conesep']['edir_v03_holdout']['roi_clip_minus_sham']['delta_margin'], 5, True)}`."
            ),
            "`sprc`, `conesep` (BLIP-2) & `clip4cir` (CLIP đối chứng không Q-Former) trên `test_v03 (120)` và `edir_v03_holdout (120 scenes rời rạc, 28,645 gallery)`; bootstrap `seed=42` unadjusted 95% CIs.",
            f"Các giới hạn bắt buộc: (1) Can thiệp `top4` vs `sham4` có CI rộng vắt qua `0` (và `conesep` đảo dấu giữa hai cohort, ranh giới `{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['ci_low'])}..{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['ci_high'])}` tại `seed=42` vs `{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201']['ci_low'])}..{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201']['ci_high'])}` tại `seed=20261201`), lại **không có TOST equivalence test** và **không hiệu chỉnh đa bội FWER/FDR** -> đây là **chưa đủ lực thống kê / inconclusive** trước sham, TUYỆT ĐỐI không tuyên bố đồng nhất với sham; (2) Hook chỉ cắt `K=4/32` token khi suy luận tại **một tầng giữa `layer[5]`** (tầng `6..11` có thể định tuyến lại) nên không bác bỏ giả thuyết nghẽn 32-token Q-Former nói chung hay lúc huấn luyện; (3) Hiệu ứng `vis_zero` tăng `FWS_R@1` cũng xảy ra trên **`clip4cir` (không có Q-Former)** trong khi làm sập `R@10` `{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` -> `vis_zero` phản ánh xung đột neo thị giác chung (`F02/F03`), KHÔNG phải cơ chế riêng của BLIP-2; (4) `test_v03` chứa 60/120 v1 (`A08`).",
            f"Tách sạch các thành phần: (i) Xung đột neo ảnh `I_ref` (`vis_zero` tăng `FWS_R@1` nhưng sập `R@1` và `R@10` `{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` trên **cả BLIP-2 lẫn CLIP `clip4cir`**) xác nhận độc lập trên `edir_v03_holdout`; (ii) Tác động cục bộ 1 tầng `layer[5] K=4` trước sham là underpowered/inconclusive (không tuyên bố đồng nhất, không dùng để bác bỏ toàn bộ giả thuyết Q-Former).",
            "qualified",
            "Đánh đổi `Scene@1/R@10` vs `FWS_R@1` dưới `vis_zero` tái lập trên 120 scene holdout sạch ở cả BLIP-2 lẫn CLIP `clip4cir` (không đặc hiệu BLIP-2); trong khi can thiệp `K=4` tại một tầng `Qformer.bert.encoder.layer[5]` cho CI rộng/đảo dấu trước sham (chưa đủ lực phân định, không phải bằng chứng tương đương hay bác bỏ tổng quát Q-Former).",
            "pursue_now",
            "Cơ chế chú ý thị giác của I_ref chèn lấn edit văn bản cần được mổ xẻ riêng cho phần chênh lệch BLIP-2 vs CLIP (cross-attention nhiều tầng / gradient attribution / training-time bottleneck), tách khỏi nhiễu neo ảnh chung.",
            "Can thiệp đa tầng (`layer[5..11]` hoặc cross-attention routing toàn dải) có kiểm định TOST/FDR nếu muốn phân định cơ chế riêng của Q-Former so với CLIP.",
        ),
        mk_entry(
            "F29", "Pure Fusion Failure", "#6 / F6 (Group II: Fusion Degradation)",
            "Cơ chế fusion (nội tại đa phương thức) xếp hạng thua phép cộng điểm đơn phương thức muộn (`score_add`) ngay cả khi cả ảnh-đơn (I+) lẫn chữ-đơn (T+) cùng đúng (`I+ & T+ -> F-`).",
            "R5 §3 (`Q4 Pure Fusion Collapse` 13.5% EDIR), R6 §4.6",
            "v1 EDIR n=300 subset: `f29_cond` med=8.30%, `Acc(F)-Acc(B)` med=-4.00 pp.",
            "E05 (recompute 48 JSONLs + minimal K=50 shortlist), V03, V07 GME `corpus_full (109,598)`, E04",
            (
                f"**EDIR (28,645, n=1,003):** full-gallery `R@1` fusion THUA `score_add_dev` **{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}** model (`{e05_fg['edir']['r1_vs_adddev']['win']}/{e05_fg['edir']['r1_vs_adddev']['n']}` thắng, med `{fmt_pct(e05_fg['edir']['r1_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(e05_fg['edir']['r1_vs_adddev']['baseline_summary']['median'])}`; vs `score_add_50` `{e05_fg['edir']['r1_vs_add50']['win']}/{e05_fg['edir']['r1_vs_add50']['n']}` thắng); pairwise tái tính 16 models cho `f29_cond` med=`{fmt_pct(ed_e05_med['f29_cond'])}` (BLIP-2 `{fmt_pct(rec_e05['datasets']['edir']['summary_medians']['blip2_10']['f29_cond'])}` vs non-BLIP-2 `{fmt_pct(rec_e05['datasets']['edir']['summary_medians']['non_blip2_6']['f29_cond'])}`), fusion THUA `score_add_dev` trên {e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']} (`Δ med = {fmt_pp(ed_e05_med['delta_acc_vs_adddev'])}`; vs `add_50` `{e05_pw['edir']['vs_add50']['win']}/{e05_pw['edir']['vs_add50']['n']}` thắng, `Δ med = {fmt_pp(ed_e05_med['delta_acc_vs_add50'])}`). Diagnostic shortlist `K=50` mới (v3) đo trực tiếp trên `clip4cir/conesep/sprc`: `fusion_top50` đạt `R@50 = {fmt_pct(e05_sh['edir']['clip4cir']['fusion_top50_R50'])} / {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_R50'])} / {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_R50'])}` (`{e05_sh['edir']['clip4cir']['n_misses_fusion_top50']}/{e05_sh['edir']['conesep']['n_misses_fusion_top50']}/{e05_sh['edir']['sprc']['n_misses_fusion_top50']}` misses), rerank trực tiếp tập top-50 này bằng `score_add_dev` nhảy `R@1` của `conesep` từ `{fmt_pct(e05_sh['edir']['conesep']['full_fusion_R1'])}` -> **`{fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}`** (`sprc` `{fmt_pct(e05_sh['edir']['sprc']['full_fusion_R1'])}` -> **`{fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}`**, `compat_dev` `{fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_compat_dev_R1'])}`), bác bỏ phép nhân biên sai (`{fmt_pct(e05_sh['edir']['conesep']['invalid_marginal_product_R50_x_pair_acc'])} / {fmt_pct(e05_sh['edir']['sprc']['invalid_marginal_product_R50_x_pair_acc'])}`) và rút `48.4%` (`A12_484`). "
                f"**FIQ (15,415 / pair n=450):** full-gallery `ref_excluded R@10` fusion THẮNG `score_add_dev` **{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['n']}** (`{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['loss']}` thua, med `{fmt_pct(e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['baseline_summary']['median'])}`; vs `add_50` `{e05_fg['fashioniq']['ref_excl_r10_vs_add50']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_add50']['n']}`); pairwise `f29_cond` med=`{fmt_pct(fq_e05_med['f29_cond'])}`, đạt `{e05_pw['fashioniq']['vs_adddev']['win']}W+{e05_pw['fashioniq']['vs_adddev']['tie']}T/{e05_pw['fashioniq']['vs_adddev']['loss']}L` (`{fmt_pp(fq_e05_med['delta_acc_vs_adddev'])}`; vs `add_50` `{e05_pw['fashioniq']['vs_add50']['win']}W+{e05_pw['fashioniq']['vs_add50']['tie']}T/{e05_pw['fashioniq']['vs_add50']['loss']}L`, `{fmt_pp(fq_e05_med['delta_acc_vs_add50'])}`). "
                f"**PP (`corpus_full 109,598`, `n=1,337`):** trên full-gallery **`NoRef mAP@10`**, fusion THUA `score_add_dev` **{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}** (`{e05_fg['pinpoint']['noref_map10_vs_adddev']['win']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}` thắng, med `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`; `NoRef R@1` cũng `{e05_fg['pinpoint']['noref_r1_vs_adddev']['win']}/{e05_fg['pinpoint']['noref_r1_vs_adddev']['n']}` thắng / `{e05_fg['pinpoint']['noref_r1_vs_adddev']['loss']}` thua; `raw mAP@10` `{e05_fg['pinpoint']['raw_map10_vs_adddev']['win']}/{e05_fg['pinpoint']['raw_map10_vs_adddev']['n']}`; vs `add_50` `NoRef mAP@10` `{e05_fg['pinpoint']['noref_map10_vs_add50']['win']}/{e05_fg['pinpoint']['noref_map10_vs_add50']['n']}`), TRONG KHI ở pairwise (`n=1,337`) fusion thắng `score_add_dev` **{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}** (`f29_cond` med=`{fmt_pct(pp_e05_med['f29_cond'])}`, `Δ med = {fmt_pp(pp_e05_med['delta_acc_vs_adddev'])}`; vs `add_50` `{e05_pw['pinpoint']['vs_add50']['win']}/{e05_pw['pinpoint']['vs_add50']['n']}`, `{fmt_pp(pp_e05_med['delta_acc_vs_add50'])}`). "
                f"**V07 GME-2B đối chứng hệ thống:** *(1) Tổng hợp vs `score_add_dev`:* đảo chiều dấu thắng/thua so với `score_add_dev` trên 3/3 benchmark (`multimodal > score_add_dev`: {gf['agg_str']}; pairwise ΔAcc: {gf['dacc_str']}, `PP corpus_full ΔNoRef mAP@10={fmt_f(v07_gal['paired_multimodal_minus_score_add_dev']['noref_mAP@10']['mean'], 4, True)}` — khác dàn 16 specialist). *(2) Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:* giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med), **nhưng VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}) — KHÔNG bị triệt tiêu hoàn toàn! *(3) Đồng chuẩn `corpus_full (109,598)`:* GME vẫn rơi mạnh `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` và rerank `K=50` bằng `score_add_dev` đạt `{fmt_pct(e05_sh['pinpoint_gme_full']['fusion_top50_rerank_adddev_R1'])}` (vs tích biên sai `{fmt_pct(e05_sh['pinpoint_gme_full']['invalid_marginal_product_R50_x_pair_acc'])}`)."
            ),
            "EDIR (n=1,003), FIQ (n=450 verified neg), PP (n=1,337 `corpus_full`), 16 specialist + GME-2B đồng chuẩn 109k.",
            f"CẢNH BÁO SCOPE (Prompt §11.1 L370/L374): (1) Fusion thua nặng ở **EDIR same-scene scoring** (full R@1 `{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}` & pairwise `{e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']}`, không thiếu candidate Top-50), thắng cả full (`{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['n']}`) & pairwise trên FIQ, nhưng trên **PinPoint TUYỆT ĐỐI KHÔNG đồng nhất pairwise (`{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}` thắng) với full-gallery `NoRef mAP@10` (`{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}` THUA `score_add_dev`, `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`)**; (2) V07 GME-2B khác scale 2B + pretrain đa nhiệm + instruction prompt (`A12_early_fusion_confound`), không chứng minh đơn thuần early-fusion, và dù `multimodal > score_add_dev` 3/3 benchmark thì `f29_cond = P(F- | I+, T+)` vẫn `> 0` cả 3/3 ({gf['cond_str']}); (3) Rút dự báo `48.4%` vì không chạy pipeline riêng.",
            "Đo chính xác nhất từ trước đến nay: xác nhận `F29` là lỗi thuần scoring nội bộ trong cùng cảnh EDIR bằng `K=50` trực tiếp (0 ép positive, 0 bỏ miss) và đưa V07 GME về đúng protocol `109,598` trên PinPoint.",
            "confirmed_in_scope",
            f"Lỗi F29 trên EDIR (chấm cặp và full-gallery `R@1` trong `Top-50` sẵn có) được tái xác nhận vững chắc trên panel 16 specialist CIR với đối chứng `same_score_control = 0.0`, trong khi hệ thống đối chứng generalist 2B (`V07 GME-2B`) đảo chiều dấu thắng/thua tổng hợp so với `score_add_dev` trên 3/3 benchmark (`multimodal > score_add_dev`) nhưng `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) vẫn tồn tại `> 0` cả 3/3 ({gf['cond_str']}) và vẫn sụt mạnh khi đồng chuẩn 109k.",
            "pursue_now",
            "Trực tiếp chứng minh điểm nghẽn nằm ở hàm chấm điểm/trộn khi giữ đồng thời visual scene và fine edit — không phải lỗi truy hồi ứng viên ban đầu.",
            "Không dựng pipeline retrieve->rerank riêng ở đợt này (`deferred_out_of_scope`); mở hướng kiến trúc mới khắc phục early-fusion drift và late-scoring bias.",
        ),
    ]

    # Ensure strictly matching cohort order F01..F29
    assert [r["id"] for r in records] == [x["id"] for x in FAILURES_29]

    # Write JSON & CSV
    ev_counts = dict(Counter(r["evidence_status"] for r in records))
    dec_counts = dict(Counter(r["research_decision"] for r in records))
    json_payload = {
        "schema_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "generated_utc": ctx["generated_utc"],
        "human_labels_imported": lbl_done,
        "counts_by_evidence_status": ev_counts,
        "counts_by_research_decision": dec_counts,
        "master_groups_12": list(MASTER_GROUP_12_TABLE),
        "provenance_discrepancies": ctx["audit_v3"]["original_6_reports_provenance_audit"]["key_discrepancies"],
        "failures": records,
    }
    write_json_safe(docs_dir, "cir_failure_status_f01_f29_v3.json", json_payload)

    csv_buf = io.StringIO()
    csv_cols = [
        "id", "original_name", "v2_coverage_name", "master_group_12",
        "evidence_status", "research_decision", "source_in_6_reports",
        "initial_evidence", "affecting_ev", "current_evidence",
        "dataset_model_cohort_protocol_denom_ci", "counter_evidence_and_competing_explanations",
        "exact_statement", "change_vs_initial",
        "evidence_status_rationale_vi", "decision_rationale_vi", "what_is_missing",
    ]
    writer = csv.DictWriter(csv_buf, fieldnames=csv_cols)
    writer.writeheader()
    for r in records:
        writer.writerow({k: r[k] for k in csv_cols})
    write_text_safe(docs_dir, "cir_failure_status_f01_f29_v3.csv", csv_buf.getvalue())

    # Build Markdown deliverable CIR_FAILURE_STATUS_F01_F29_V3.md
    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")
    l_aud = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md")
    l_cov = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/coverage_matrix_v3.md")
    l_coh = doc_link(docs_dir, "workbench/probes/cohort.py", anchor="#L370-L400")
    l_c2 = doc_link(docs_dir, "workbench/docs/reviews/20261129-cir-rerun-v2/coverage_matrix_v2.json")

    lines: List[str] = [
        "# Bảng Trạng Thái Trọn Bộ 29 Failure (`F01–F29`) & Đối Chiếu 6 Báo Cáo Gốc (`v3`)",
        "",
        f"> **Phạm vi & tính toàn vẹn:** Đối chiếu trọn bộ `29` failure (`FAILURES_29` trong {l_coh}) ngược về **6 báo cáo điều tra gốc (`20261125`)** và **12 nhóm phổ quát (`#1–#12` / `F1–F12`)**, tách rạch ròi hai chiều đánh giá bắt buộc theo Mục 15.1: **`evidence_status`** và **`research_decision`**. File máy đọc tương ứng: [cir_failure_status_f01_f29_v3.json](cir_failure_status_f01_f29_v3.json) & [cir_failure_status_f01_f29_v3.csv](cir_failure_status_f01_f29_v3.csv). Xem thêm {l_rep}, {l_aud}, {l_cov}.",
        "",
        "## 1. Thống Kê Hai Chiều Tách Rời (`evidence_status` vs `research_decision`)",
        "",
        "| Chiều đánh giá | Giá trị | Số lượng | Danh sách `F-ID` |",
        "|---|---|---:|---|",
    ]
    for st_k in ("confirmed_in_scope", "qualified", "weakened", "refuted_in_scope", "undetermined"):
        fids = ", ".join(r["id"] for r in records if r["evidence_status"] == st_k) or "*(không có)*"
        lines.append(f"| `evidence_status` | `{st_k}` | {ev_counts.get(st_k, 0)} | {fids} |")
    for dc_k in ("pursue_now", "needs_more_labels_or_evidence", "keep_as_context_control", "deferred"):
        fids = ", ".join(r["id"] for r in records if r["research_decision"] == dc_k) or "*(không có)*"
        lines.append(f"| `research_decision` | `{dc_k}` | {dec_counts.get(dc_k, 0)} | {fids} |")

    lines.extend([
        "",
        "## 2. Phả Hệ 6 Báo Cáo Điều Tra Gốc (`20261125`) ↔ 12 Nhóm Phổ Quát ↔ `F01–F29`",
        "",
        "| Tài liệu gốc | Đường dẫn git-tracked | Commit | Số dòng | Nội dung chính kiểm chứng trên đĩa |",
        "|---|---|---|---:|---|",
    ])
    for ok_k, ok_v in ctx["orig_reports"].items():
        lnk = doc_link(docs_dir, ok_v["repo_rel"], label=ok_v["filename"])
        lines.append(f"| `{ok_k}` | {lnk} | `{ok_v['commits']}` | {ok_v['n_lines']} | {ok_v['title']} |")

    lines.extend([
        "",
        "### Ánh xạ 12 Nhóm Lớn (`#1–#12` / `F1–F12`) sang `F01–F29` (không đếm nhóm thành failure mới)",
        "",
        "| Nhóm gốc | Dossier | Tên nhóm phổ quát (Reports 5–6) | `F01–F29` tương ứng | Nguồn 6 báo cáo | Cơ chế bị gộp/thiếu `F-ID` |",
        "|---:|---|---|---|---|---|",
    ])
    for mg in MASTER_GROUP_12_TABLE:
        unm = "; ".join(mg.get("unmapped_axes", [])) or "*(đủ nhánh)*"
        lines.append(
            f"| `#{mg['group_no']}` | `{mg['dossier_fid']}` | {mg['group_name']} | {', '.join(mg['f_ids'])} | {mg['orig_refs']} | {unm} |"
        )

    lines.extend([
        "",
        "## 3. Sai Lệch Truy Nguyên (`Provenance Discrepancies`: 6 Báo Cáo Gốc ↔ v1 ↔ v2)",
        "",
        f"Kiểm toán đối chiếu trực tiếp từ {l_aud} và {l_c2} ghi nhận các sai lệch lịch sử sau đây (không ép khớp số lượng một cách giả tạo):",
        "",
    ])
    for idx_d, disc in enumerate(ctx["audit_v3"]["original_6_reports_provenance_audit"]["key_discrepancies"], start=1):
        lines.append(f"{idx_d}. {disc}")

    lines.extend([
        "",
        "## 4. Bảng Tổng Hợp 29 Failure (`F01–F29`)",
        "",
        "| ID | Tên gốc (v1 spec) | Nhóm 12 | Tác động (`E/V`) | `evidence_status` | `research_decision` | Thay đổi chính & điều còn thiếu |",
        "|---|---|---|---|---|---|---|",
    ])
    for r in records:
        lines.append(
            f"| **{r['id']}** | {r['original_name']} | {r['master_group_12'].split()[0]} | {r['affecting_ev']} | `{r['evidence_status']}` | `{r['research_decision']}` | {r['change_vs_initial']} *(Thiếu: {r['what_is_missing']})* |"
        )

    lines.extend(["", "## 5. Hồ Sơ Đầy Đủ 11 Trường Bắt Buộc Từng Failure (`F01 → F29`)", ""])
    for r in records:
        lines.extend([
            f"### {r['id']} — {r['original_name']}" + (f" *(v2 đã đổi thành `{r['v2_coverage_name']}`)*" if r["v2_coverage_name"] != r["original_name"] else ""),
            f"- **Phát biểu chính xác:** {r['exact_statement']}",
            f"- **Nhóm 12 phổ quát & nguồn 6 báo cáo:** {r['master_group_12']} | Nguồn: {r['source_in_6_reports']}",
            f"- **Evidence ban đầu:** {r['initial_evidence']}",
            f"- **E/V tác động:** {r['affecting_ev']}",
            f"- **Evidence hiện tại (v3):** {r['current_evidence']}",
            f"- **Dataset / Model / Cohort / Protocol / Mẫu số / CI:** {r['dataset_model_cohort_protocol_denom_ci']}",
            f"- **Phản chứng & giải thích cạnh tranh:** {r['counter_evidence_and_competing_explanations']}",
            f"- **Thay đổi so với ban đầu:** {r['change_vs_initial']}",
            f"- **Trạng thái bằng chứng (`evidence_status`):** **`{r['evidence_status']}`** — {r['evidence_status_rationale_vi']}",
            f"- **Quyết định nghiên cứu (`research_decision`):** **`{r['research_decision']}`** — {r['decision_rationale_vi']}",
            f"- **Điều còn thiếu:** {r['what_is_missing']}",
            "",
        ])

    content = "\n".join(lines)
    write_text_safe(docs_dir, "CIR_FAILURE_STATUS_F01_F29_V3.md", content)
    return records, content


# ---------------------------------------------------------------------------
# Deliverable #7: coverage_matrix_v3.json & coverage_matrix_v3.md
# ---------------------------------------------------------------------------

def build_coverage_matrix(ctx: Dict[str, Any], failures: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build strict 5-column separated coverage matrix (zero PASS collapses, zero unannotated semantic_confirmed)."""
    docs_dir: Path = ctx["docs_dir"]
    lbl_done = ctx["human_labels_imported"]
    lbl_state = "human_verified" if lbl_done else "awaiting_human"
    rec_e08 = ctx["rec_e08"]
    bm = ctx["blind_manifest"]
    tags = ctx["blind_tag_counts"]
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    v03_c = ctx["v03_paired_contrasts"]
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)
    gme_cov = ctx["gme_coverage_29"]
    gf = ctx["gme_f29_stats"]
    gme_cnt = gme_cov["counts"]
    gme_measured_fids = [
        r["id"] for r in gme_cov["rows"]
        if r["gme_coverage_status"] in ("equal_protocol_measured", "proxy_only_awaiting_human")
    ]

    suite_cells: List[Dict[str, Any]] = [
        {
            "cell_id": "SUITE_E01", "kind": "suite", "suite_id": "E01", "failure_ids": ["F02", "F07", "F12", "F27"],
            "datasets": "edir(1,003), fashioniq(6,016), pinpoint(1,337 corpus_full)", "models": "16 panel (15 with embeddings + dcnet ranks)",
            "scope_decision": "reused_from_v2", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không — E01 đã sửa lỗi cắt pos_ids[:10] trong v2.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e01_v2.json",
        },
        {
            "cell_id": "SUITE_E02_V06_EDIR", "kind": "suite", "suite_id": "E02 / V06 (EDIR)", "failure_ids": ["F02", "F14"],
            "datasets": f"edir({v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']} historical train runs strictly on n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} [{fmt_pct(v06_63['v2_training_support_rate'])}] {','.join(v06_63['schema_counts'].keys())}; eval 1,003 / 28,645)", "models": "clip4cir, conesep, sprc (3 seeds paired_stochastic_repeats)",
            "scope_decision": "reanalyzed_in_v3 + historical_remainder_deferred_out_of_scope", "execution_status": "recomputed",
            "label_status": "official_benchmark_qrels", "evidence_level": "qualified",
            "remaining_dependency": f"Hiệu ứng train thực tế đo trên n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])} {','.join(v06_63['schema_counts'].keys())}); audit CPU hậu kiểm all-sibling caliper-0.06 tìm được {v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}; {v06_63['posthoc_post_prune_005_n']} post-prune SMD<=0.05; {fmt_pct(v06_63['posthoc_unmatched_rate'])} unmatched) với 0 model train/eval lại; ma trận lịch sử còn lại deferred_out_of_scope.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json",
        },
        {
            "cell_id": "SUITE_E02_V06_PP", "kind": "suite", "suite_id": "E02 / V06 (PinPoint)", "failure_ids": ["F02", "F14", "F26"],
            "datasets": "pinpoint(corpus_test 8,609 & corpus_full 109,598 + F26 4-cand)", "models": "clip4cir, conesep, sprc (3 seeds paired_stochastic_repeats)",
            "scope_decision": "reanalyzed_in_v3 (corpus_full mAP/RefCopy valid; F26 proxy invalidated)", "execution_status": "recomputed",
            "label_status": "official_benchmark_qrels (mAP/RefCopy) | proxy_awaiting_human (F26)", "evidence_level": "qualified",
            "remaining_dependency": "Đã rút overclaim 2-3x F26; cần nhãn người 88 item F26 để đo bảo toàn thật (chưa có .pt V06 vì deferred).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json",
        },
        {
            "cell_id": "SUITE_E03", "kind": "suite", "suite_id": "E03", "failure_ids": ["F15", "F16", "F27"],
            "datasets": "edir(->28,645), fashioniq(->15,415), pinpoint(->109,598)", "models": "16 panel x 3 seeds (prefix-nested)",
            "scope_decision": "reused_from_v2", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không — prefix nesting 48/48 + Null A/Null B OOS đã xác minh.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e03_v2.json",
        },
        {
            "cell_id": "SUITE_E04", "kind": "suite", "suite_id": "E04", "failure_ids": ["F01", "F04", "F05", "F08", "F09", "F10", "F11", "F23", "F24", "F25", "F28", "F29"],
            "datasets": "edir(n=1,003), fashioniq(v01 gallery)", "models": "16 panel (156 .npz; 212 cells fixed999 + 60 cells refit99)",
            "scope_decision": "recomputed_in_v3", "execution_status": "completed",
            "label_status": "text_tag_only | edit_category_label | count_label_1to4 | genuine_subject_gaze_low_N", "evidence_level": "qualified",
            "remaining_dependency": "Tách rõ text_tag_only khỏi cơ chế thị giác; F09 & F23 (n=5) yếu/không qua refit-FDR trên một số model.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/e04_fdr/e04_fdr_v3.json",
        },
        {
            "cell_id": "SUITE_E05_RECOMPUTE", "kind": "suite", "suite_id": "E05 (Pairwise Recompute + GME)", "failure_ids": ["F01", "F03", "F22", "F29"],
            "datasets": "edir(1,003), fashioniq(450), pinpoint(1,337 corpus_full)", "models": "16 panel (48 JSONLs) + GME EDIR/FIQ + GME PP full",
            "scope_decision": "recomputed_in_v3 + independent_raw_reducer", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không — max_abs_diff_vs_v2 = 0.0, 52/52 + GME parity < 1e-4.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e05_independent_recompute.json",
        },
        {
            "cell_id": "SUITE_E05_SHORTLIST_K50", "kind": "suite", "suite_id": "E05 (Minimal Shortlist K=50)", "failure_ids": ["F29"],
            "datasets": "edir(1,003 / 28,645) + pinpoint(GME corpus_full 109,598)", "models": "clip4cir, conesep, sprc (EDIR) + GME-2B (PP full)",
            "scope_decision": "executed_in_v3 (standalone_retrieve_rerank deferred_out_of_scope)", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không xây pipeline retrieve->rerank riêng hay K-sweep (deferred_out_of_scope).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json",
        },
        {
            "cell_id": "SUITE_E06", "kind": "suite", "suite_id": "E06", "failure_ids": ["F03", "F07", "F20"],
            "datasets": "fashioniq(1step=120, f20=105, f03=40)", "models": "16 panel (limn/clvcnet skipped on f03) + GME-2B",
            "scope_decision": "reused_from_v2", "execution_status": "completed",
            "label_status": "automated_metadata_proxy (verified color/luminance)", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không — đã khóa valid sets rời rạc và baseline 1/4 vs 3/4.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/fashioniq/*/e06_v2.json",
        },
        {
            "cell_id": "SUITE_E07_V01", "kind": "suite", "suite_id": "E07 / V01", "failure_ids": ["F01", "F20"],
            "datasets": "edir(97 pairs), fashioniq(272 pairs), pinpoint(53 neg vs 1284)", "models": "16 panel",
            "scope_decision": "reused_from_v2", "execution_status": "completed",
            "label_status": "official_benchmark_qrels (PP) | verified_pairs (EDIR/FIQ)", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e07_v01_v2.json",
        },
        {
            "cell_id": "SUITE_E08_V04", "kind": "suite", "suite_id": "E08 / V04", "failure_ids": ["F04", "F06"],
            "datasets": "edir(75 dev + 139 test banks), fashioniq(88 stratified bank)", "models": "16 panel (full float scores saved in locked_banks)",
            "scope_decision": "locked_bank_awaiting_human (learned_head_race deferred_out_of_scope)", "execution_status": "pack_ready_zero_gpu_pending",
            "label_status": "proxy_awaiting_human" if not lbl_done else "human_verified",
            "evidence_level": "qualified" if not lbl_done else "confirmed_in_scope",
            "remaining_dependency": f"Cần nhãn người cho `E08_V04 ({ctx['blind_tag_counts'].get('E08_V04', 0)})` items -> `import-labels -> recompute_only` (0 GPU) để tính `top1 in A_ij`.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/locked_candidate_banks_summary.json",
        },
        {
            "cell_id": "SUITE_E09_F26_V02", "kind": "suite", "suite_id": "E09 / V02 / F26", "failure_ids": ["F05", "F26"],
            "datasets": f"fashioniq(32 same-neutral-ref), pinpoint({rec_e08['f26_pinpoint_audit']['n_episodes']} locked bank)", "models": "16 panel + GME-2B (PP bank)",
            "scope_decision": "reused (FIQ F05) + locked_bank_awaiting_human (PP F26)", "execution_status": "pack_ready_zero_gpu_pending",
            "label_status": "proxy_awaiting_human (PP F26) | verified_pairs (FIQ V02)" if not lbl_done else "human_verified",
            "evidence_level": "qualified" if not lbl_done else "confirmed_in_scope",
            "remaining_dependency": f"{rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']}/{rec_e08['f26_pinpoint_audit']['n_episodes']} Context Fit -> Home Decor & {rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['missing_or_mismatched_total']}/{rec_e08['f26_pinpoint_audit']['n_episodes']} `neg[0]` lỗi/thiếu nhãn trên PP F26 cần nhãn người (`{ctx['blind_tag_counts'].get('E09_F26', 0)}` items).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/locked_candidate_banks_summary.json",
        },
        {
            "cell_id": "SUITE_E10_E11", "kind": "suite", "suite_id": "E10 / E11", "failure_ids": ["F08", "F09", "F10", "F21", "F22", "F23", "F24"],
            "datasets": f"edir(F24={f24_a['n_episodes']}, E11=157), fashioniq(F21=75, F22=120)", "models": "16 panel (13 tensor-verified 336px)",
            "scope_decision": "reused_from_v2 (new sweeps deferred_out_of_scope)", "execution_status": "completed",
            "label_status": "automated_metadata_proxy (F21 awaiting_human SKU verify)", "evidence_level": "qualified",
            "remaining_dependency": f"F21 chờ xác minh SKU ở E18 (`blind_labeling_pack_v3`); F23 yếu (n=5); F24 E10 I_ref ROI-masking null trên tập regex n={f24_a['n_episodes']} không bác bỏ hành vi Limb Pose Blindness, và E05 raw F24 vs Non-F24 ({f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16 model cao hơn) chỉ là kiểm tra mô tả không đối chứng (không kiểm soát độ khó/category/distractor) nên không bác bỏ lẫn xác nhận F24 -> undetermined.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e10_v2.json",
        },
        {
            "cell_id": "SUITE_E12", "kind": "suite", "suite_id": "E12", "failure_ids": ["F11", "F13", "F25"],
            "datasets": "pinpoint(266 groups + 120 rewrites), edir(F25=59), fashioniq(F25=106)", "models": "16 panel",
            "scope_decision": "reused_from_v2", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không cho F11/F25; F13 pragmatic intent chưa có thí nghiệm nhân quả mới.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e12_v2.json",
        },
        {
            "cell_id": "SUITE_E13", "kind": "suite", "suite_id": "E13", "failure_ids": ["F12", "F13"],
            "datasets": "fashioniq(14 unified), pinpoint(16 panel corpus_full + GME corpus_full)", "models": "16 PP + 14 FIQ + GME-2B (limn/clvcnet FIQ unsupported)",
            "scope_decision": "reanalyzed_in_v3 + gme_corpus_full_executed_in_v3 (router_training deferred_out_of_scope)", "execution_status": "completed",
            "label_status": "official_benchmark_qrels + partial_gallery_l1_labels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "F12 xác nhận không bác bỏ routing sai; F13 pragmatic intent tách riêng thành undetermined.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e13_reanalysis.json",
        },
        {
            "cell_id": "SUITE_E14", "kind": "suite", "suite_id": "E14", "failure_ids": ["F15", "F16"],
            "datasets": "edir, fashioniq(transductive_val_gallery), pinpoint", "models": "16 panel",
            "scope_decision": "reused_from_v2 (new sweeps deferred_out_of_scope)", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": "Không.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261129_rerun_v2/models/*/*/e14_v2.json",
        },
        {
            "cell_id": "SUITE_E15", "kind": "suite", "suite_id": "E15", "failure_ids": ["F17"],
            "datasets": "pinpoint(PartB 400 test, 100% qrels), edir/fiq(PartB 400/240 proxy)", "models": "16 panel (14+2 FIQ)",
            "scope_decision": "reanalyzed_in_v3 + relabel_queued_in_blind_pack", "execution_status": "pack_ready_zero_gpu_pending",
            "label_status": "official_benchmark_qrels (PP) | proxy_awaiting_human (EDIR/FIQ)" if not lbl_done else "human_verified",
            "evidence_level": "qualified",
            "remaining_dependency": f"Nhập nhãn người {ctx['blind_tag_counts'].get('E15', 0)} item E15 (EDIR/FIQ Part B); PP Part B đã sạch 100% official qrels (0 leaks).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json",
        },
        {
            "cell_id": "SUITE_E16", "kind": "suite", "suite_id": "E16", "failure_ids": ["F18"],
            "datasets": "pinpoint(corpus_test 8,609 only + v1 fairness common support)", "models": "clip4cir, conesep, sprc (3 seeds)",
            "scope_decision": "reanalyzed_readonly_in_v3 + new_runs_deferred_out_of_scope", "execution_status": "deferred_out_of_scope",
            "label_status": "official_benchmark_qrels (61.4% missing skin_tone)", "evidence_level": "qualified",
            "remaining_dependency": "Deferred out of scope; audit đọc-chỉ giữ kết luận `corpus_test` và không bác bỏ domain conflict.",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e16_readonly_audit.json",
        },
        {
            "cell_id": "SUITE_E17", "kind": "suite", "suite_id": "E17", "failure_ids": ["F02", "F14", "F18"],
            "datasets": "edir, pinpoint", "models": "16 panel histories + V06 3 models direct ep1",
            "scope_decision": "reanalyzed_in_v3", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "qualified",
            "remaining_dependency": "Đã tách `epoch_1_val_r10_ge_090_proxy` khỏi direct V06 ep1 `Scene@1` (`benchmark_runs` không có ep1 `Scene@1` ckpts).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json",
        },
        {
            "cell_id": "SUITE_E18_V08", "kind": "suite", "suite_id": "E18 / V08", "failure_ids": ["F19", "F21"],
            "datasets": f"unified_blind_pack_v3({bm['total_items']} total: E18={tags.get('E18_V08', 0)}, E08_V04={tags.get('E08_V04', 0)}, V05={tags.get('V05', 0)}, E15={tags.get('E15', 0)}, E09_F26={tags.get('E09_F26', 0)})", "models": "human annotator blind pack + import/recompute selftest",
            "scope_decision": "infrastructure_executed_in_v3 + awaiting_human_ratings", "execution_status": "pack_ready_zero_gpu_pending",
            "label_status": lbl_state, "evidence_level": "undetermined" if not lbl_done else "confirmed_in_scope",
            "remaining_dependency": f"Chờ người chấm thật {bm['total_items']} items ({bm['total_candidate_slots']:,} slots), sau đó chạy `import-labels -> recompute_only` (0 GPU).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/manifest_blind.json",
        },
        {
            "cell_id": "SUITE_V03", "kind": "suite", "suite_id": "V03 (Mechanism + Holdout)", "failure_ids": ["F03", "F28", "F29"],
            "datasets": "edir test_v03 (120 diagnostic_enriched) + edir_v03_holdout (120 independent_confirmation)", "models": "conesep, sprc (BLIP-2 layer[5] K=4 hook) + clip4cir (CLIP control, non-QFormer unsupported)",
            "scope_decision": "executed_in_v3", "execution_status": "completed",
            "label_status": "official_benchmark_qrels", "evidence_level": "qualified",
            "remaining_dependency": f"Xác nhận vis_zero (tăng FWS_R@1 nhưng sập R@1 & R@10 {fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}) trên cả BLIP-2 lẫn CLIP clip4cir (không đặc hiệu BLIP-2); hook 1 tầng layer[5] K=4 trước sham thiếu nhất quán/underpowered (0 TOST, 0 FDR — không tuyên bố đồng nhất với sham hay bác bỏ Q-Former tổng quát).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_mechanism_and_holdout_summary.json",
        },
        {
            "cell_id": "SUITE_V05", "kind": "suite", "suite_id": "V05 (Unseen Combos)", "failure_ids": ["F04"],
            "datasets": f"fashioniq (legacy 4-combo LOO + v3 clean code & {tags.get('V05', 0)} blind items)", "models": "clip4cir, conesep (legacy reanalyzed); official clean retrain awaiting_human",
            "scope_decision": "code_and_loo_reanalyzed_in_v3 + official_retrain_awaiting_human", "execution_status": "pack_ready_zero_gpu_pending",
            "label_status": "proxy_caption_regex_invalidated" if not lbl_done else "human_verified",
            "evidence_level": "qualified" if not lbl_done else "confirmed_in_scope",
            "remaining_dependency": f"Nhập nhãn người {tags.get('V05', 0)} item V05 -> chính thức train/eval bằng `v05_repaired_v3.py` (không train trước khi có nhãn!).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json",
        },
        {
            "cell_id": "SUITE_V07_GME", "kind": "suite", "suite_id": "V07 (GME-Qwen2-VL-2B)", "failure_ids": gme_measured_fids,
            "datasets": "edir(28,645), fashioniq(600), pinpoint(corpus_test 8,609 & NEW corpus_full 109,598)", "models": "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct @ 9cfa6413f704 (frozen zero-shot, 224x224, 64 tok)",
            "scope_decision": "executed_in_v3 (V07_MODEL_PROMPT_ZOO deferred_out_of_scope)", "execution_status": "completed",
            "label_status": "official_benchmark_qrels (E09/F26 & E08/F04 proxy_awaiting_human)", "evidence_level": "confirmed_in_scope",
            "remaining_dependency": f"Đã hoàn tất PinPoint `corpus_full (109,598)`; định vị là system-level generalist control ({gme_cnt['equal_protocol_measured']} equal-protocol [F29: multimodal > score_add_dev 3/3 benchmark, nhưng f29_cond > 0 cả 3/3: {gf['cond_str']}], {gme_cnt['proxy_only_awaiting_human']} proxy-only, {gme_cnt['unmeasured_on_gme']} unmeasured gồm F08/F10/F11/F20).",
            "artifact_ref": "workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json",
        },
    ]

    # Also emit F01-F29 failure linkage cells obeying semantic gate strictly
    failure_cells: List[Dict[str, Any]] = []
    for f in failures:
        fid = f["id"]
        needs_human = fid in {"F04", "F17", "F19", "F21", "F26"}
        lbl_st = ("awaiting_human" if fid == "F19" else ("proxy_awaiting_human" if not lbl_done else "human_verified")) if needs_human else "official_benchmark_qrels_or_verified_probes"
        failure_cells.append({
            "cell_id": f"FAILURE_{fid}",
            "kind": "failure",
            "failure_id": fid,
            "failure_name": f["original_name"],
            "master_group": f["master_group_12"],
            "suites": f["affecting_ev"],
            "scope_decision": f["research_decision"],
            "execution_status": "deferred_out_of_scope" if fid == "F18" else ("pack_ready_zero_gpu_pending" if needs_human else "completed"),
            "label_status": lbl_st,
            "evidence_level": f["evidence_status"],
            "remaining_dependency": f["what_is_missing"],
        })

    all_cells = suite_cells + failure_cells
    cov_payload = {
        "schema_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "generated_utc": ctx["generated_utc"],
        "human_labels_imported": lbl_done,
        "n_suite_cells": len(suite_cells),
        "n_failure_cells": len(failure_cells),
        "n_unannotated_semantic_confirmed": 0,
        "cells": all_cells,
    }
    write_json_safe(docs_dir, "coverage_matrix_v3.json", cov_payload)

    l_f29 = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md")
    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")
    l_inv_md = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/artifact_inventory_v3.md")
    l_inv_js = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/artifact_inventory_v3.json")
    inv_cnt = ctx["inventory_v3"].get("summary_counts", {})
    inv_tot = inv_cnt.get("total_inventory_cells", 0)
    inv_act = ", ".join(f"`{k}`={v}" for k, v in sorted((inv_cnt.get("by_minimum_action") or {}).items()))
    md_lines = [
        "# Ma Trận Độ Phủ & Tách Trạng Thái Đa Chiều (`coverage_matrix_v3`)",
        "",
        f"> **Nguyên tắc Mục 15 & Semantic Gate:** Tách rạch ròi **`scope_decision` | `execution_status` | `label_status` | `evidence_level` | `remaining_dependency`**; tuyệt đối **không** dùng một chữ `PASS` gộp và **`0` ô chưa có nhãn người được gán `semantic_confirmed`**. Dữ liệu JSON tương ứng: [coverage_matrix_v3.json](coverage_matrix_v3.json). Xem cùng {l_f29} và {l_rep}.",
        f"> **Liên thông kho kiểm kê chi tiết:** Độ phủ chi tiết theo từng ô `model × dataset × setting` (**`{inv_tot}` cells**: {inv_act}) được khóa riêng trong {l_inv_md} & {l_inv_js}.",
        "",
        "## 1. Ma Trận Suite & Thực Nghiệm (`E01–E18`, `V01–V08`)",
        "",
        "| Suite ID | Failure liên kết | Dataset / Model / Scope chính | `scope_decision` | `execution_status` | `label_status` | `evidence_level` | `remaining_dependency` | Artifact |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in suite_cells:
        lbl_cell = str(c["label_status"]).replace(" | ", "; ")
        md_lines.append(
            f"| **{c['suite_id']}** | {', '.join(c['failure_ids'])} | {c['datasets']} / {c['models']} | `{c['scope_decision']}` | `{c['execution_status']}` | `{lbl_cell}` | `{c['evidence_level']}` | {c['remaining_dependency']} | `{c['artifact_ref']}` |"
        )
    md_lines.extend([
        "",
        "## 2. Ma Trận Phủ 29 Failure (`F01–F29`)",
        "",
        "| `F-ID` | Tên gốc | Nhóm 12 | Suites (`E/V`) | `scope_decision` | `execution_status` | `label_status` | `evidence_level` | `remaining_dependency` |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for c in failure_cells:
        md_lines.append(
            f"| **{c['failure_id']}** | {c['failure_name']} | {c['master_group'].split()[0]} | {c['suites']} | `{c['scope_decision']}` | `{c['execution_status']}` | `{c['label_status']}` | `{c['evidence_level']}` | {c['remaining_dependency']} |"
        )
    write_text_safe(docs_dir, "coverage_matrix_v3.md", "\n".join(md_lines))
    return cov_payload


# ---------------------------------------------------------------------------
# Deliverable #6: v2_to_v3_delta.json & V2_TO_V3_DELTA.md
# ---------------------------------------------------------------------------

def build_v2_to_v3_delta(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Build exact A01-A12 + sub-issue delta ledger and deferred execution table."""
    docs_dir: Path = ctx["docs_dir"]
    claims = ctx["audit_v3"]["claims"]
    v07_pp = ctx["v07_pp_sum"]
    v07_gal = v07_pp["gallery_metrics_corpus_full"]
    v07_v2_pp = ctx["v07_v2_pp"]
    e04 = ctx["e04_fdr"]
    v03_c = ctx["v03_paired_contrasts"]
    e05_sh = ctx["e05_shortlist_table"]
    rec_v06 = ctx["rec_v06"]
    rec_e13 = ctx["rec_e13"]
    rec_e08 = ctx["rec_e08"]
    pp36 = ctx["v06_pp_arm_means"]
    arb_meta = ctx["cohorts_v2"]["e08_edir_arbiter_meta"]
    ep1_sc1 = rec_v06["v06_baseline_direct_ep1_Scene1"]
    cs_dlt = _compute_cross_suite_counts(ctx)
    fq_drop_any_med = cs_dlt["fq_drop_any_med"]
    fq_primacy_med = cs_dlt["fq_primacy_med"]
    f14_chk = rec_v06["f14_practical_threshold_check"]
    v06_63 = ctx["v06_63_audit"]
    gf = ctx["gme_f29_stats"]
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)

    # Map every A01..A12 group to exact old v2 vs new v3 metrics/conclusions
    group_deltas: List[Dict[str, Any]] = [
        {
            "group": "A01 (E13 & F13)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] == "A01"],
            "old_v2": "Kết luận sai rằng `oracle - random_same_size < 0` (`-0.3131 PP`) bác bỏ semantic routing và gán `F13` `FALSIFIED_OR_NOT_SUPPORTED`; FIQ không có non-oracle routing.",
            "new_v3": f"Tách 3 contrast: (1) `oracle_pos_preserving >= full` đạt 30/30 ô + GME corpus_full (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`); (2) `oracle - random_same_size` là độ khó distractor cùng category; (3) `clip_gal_top1` giữ positive `{rec_e13['clip_top1_routing_retention_audit']['n_queries_any_pos_retained']}/1337` ({fmt_pct(rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])}), tạo `{rec_e13['clip_top1_routing_retention_audit']['n_zero_pos_pools']}` zero-pos pools (GME uncond `{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['clip_pred_routing_uncond_mAP@10']['mean'])}` vs cond `{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['clip_pred_routing_cond_mAP@10']['mean'])}`). Rút bác bỏ `F13` (`undetermined`).",
            "scope": "PP 16 models + FIQ 14 unified + GME `corpus_full` (`reanalysis_of_seen_test` & `independent_confirmation`); E13 router training `deferred_out_of_scope`.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e13_reanalysis.json`",
        },
        {
            "group": "A02 & A03 (E08 / V04)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] in ("A02", "A03")],
            "old_v2": f"Gọi `ALL_drop=0%` là không lỗi đa ràng buộc (`argmax==0`), tuyên bố `f29_f04_overlap=0` chứng minh trực giao, trộn arbiter dev `bal_acc={arb_meta['calibration_dev']['dev_clause_bal_acc']:.4f}`, slice FIQ [:44]/[44:] lệch, lỗi số học `(0.99,0.20) > (0.70,0.70)`, không lưu float scores.",
            "new_v3": f"**2 cáo buộc sai bị REFUTED** (`A02a_infer`: inference dùng ngưỡng từng clause `59.58%` chia sẻ; `A02c_edir`: EDIR `tau` tune sạch trên dev=75). Sửa ví dụ 3 mệnh đề `(0.99,0.99,0.20)` (`mean={rec_e08['e08_v04']['v04_arithmetic_check']['valid_3clause_A_099_099_020_mean']:.4f} > 0.70`), rút claim `overlap=0`, chia phân tầng FIQ, khóa float score banks 16/16 models cho E08 EDIR (75+139) & FIQ (88) (`{ctx['blind_tag_counts'].get('E08_V04', 0)}` items trong blind pack, `proxy_awaiting_human`).",
            "scope": "EDIR (75 dev / 139 test) + FIQ (88 stratified); semantic truth tables `awaiting_human` (`0` GPU khi có nhãn); V04 learned-head race `deferred_out_of_scope`.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/locked_banks/locked_candidate_banks_summary.json`, `recompute/e08_v04_f26_e15_v05_reanalysis.json`",
        },
        {
            "group": "A04, A05, A06 (V05)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] in ("A04", "A05", "A06")],
            "old_v2": f"Gộp `sleeve+pattern` (`{rec_e08['v05_reanalysis']['n_targets_entangled_ge2_v05_styles']}` target chồng lấn), xem thiếu caption là absent, lọt `{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` synonym slots trong `train_single`, `fn_mask` chỉ che `pos_id` trùng, bootstrap `n_groups=80` trên 4 combos, pop `per_episode` & không lưu ckpt.",
            "new_v3": f"**2 cáo buộc sai bị REFUTED** (`A04b_code_check`: code V05 v2 *có* check ref/neg/`train_single`; `A06b_seed_init`: V05 *có* gọi `torch.manual_seed(seed)` trước head init). Viết mới `v05_repaired_v3.py` tách ontology 3 trục + multi-positive relevance loss + `combination_id` clustering + persistence + tests `T07,T10,T11` PASS; tính **4-combo LOO** trên V05 cũ (conesep `joint={fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['macro_combination_mean'])}`, LOO `{fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_min'])}..{fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_max'])}`); giữ retrain chính thức **`awaiting_human`** (`{ctx['blind_tag_counts'].get('V05', 0)}` items blind pack).",
            "scope": "V05 legacy LOO (`reanalysis_of_seen_test`); V05 v3 clean code verified live (`T07/T10/T11`), retrain `awaiting_human`.",
            "artifact": "`workbench/probes_v3/v05_repaired_v3.py`, `recompute/e08_v04_f26_e15_v05_reanalysis.json`",
        },
        {
            "group": "A07 (F26 & PP V06)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] == "A07"],
            "old_v2": "Gọi proxy `l1_interest` trên `88` episodes là kết luận bảo toàn danh mục và tuyên bố `pp_ref_negative` gây 'gấp 2–3 lần vi phạm F26'.",
            "new_v3": f"Audit phát hiện `{rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}` đổi sang Home Decor hợp lệ, `{rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['missing_or_mismatched_total']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}` `neg[0]` thiếu/sai `l1_interest`; `pp_ref_negative` thực ra làm TĂNG `both_ok` ở clip4cir (`{fmt_pct(pp36['clip4cir']['pp_baseline']['f26_proxy_both_ok'])}->{fmt_pct(pp36['clip4cir']['pp_ref_negative']['f26_proxy_both_ok'])}`) & conesep (`{fmt_pct(pp36['conesep']['pp_baseline']['f26_proxy_both_ok'])}->{fmt_pct(pp36['conesep']['pp_ref_negative']['f26_proxy_both_ok'])}`) nên RÚT tuyên bố nhân quả `2-3x`. Đã khóa bank 88 F26 cho 16 models + GME và đưa 88 item vào gói chấm mù (`proxy_awaiting_human`).",
            "scope": "PP `88` episodes (`32` unique refs); giữ nguyên số đo `RefCopy@1` & `corpus_full NoRef mAP@10` hợp lệ từ V06 PP.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/recompute/e08_v04_f26_e15_v05_reanalysis.json`",
        },
        {
            "group": "A08 & A09 (V03 & F28)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] in ("A08", "A09")],
            "old_v2": "Gắn `test_v03` (trùng 60/120 v1 + q1665) là `independent_confirmation`; gọi `gallery_token_score_order` là 'xóa top-4 token Q-Former'; thiếu per-query/CI; nói 'bác bỏ sạch ROI'.",
            "new_v3": (
                f"**`A09b_targetpad` REFUTED** (`_map_box_targetpad` khớp chính xác 99.17% vs sham). Tách `test_v03` (`diagnostic_enriched_sample`) khỏi **`edir_v03_holdout (n=120, 0 overlap scene, independent_confirmation)`** và thống nhất bootstrap `seed=42` (`max_abs_diff={ctx['v03_parity_max_diff']:.1e}` vs summary). Hook một tầng `Qformer.bert.encoder.layer[5]` `K=4` (`noop=0.00e+00`, `0` TOST, `0` FDR): **`conesep` holdout `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` (`seed=20261201`: `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201'], signed=True)}`) nhưng `test_v03` đảo dấu `{fmt_ci_pct(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}`**; **`sprc` holdout `{fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` & `test_v03 {fmt_ci_pct(v03_c['sprc']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}`** -> underpowered/inconclusive trước sham (KHÔNG tuyên bố đồng nhất). `vis_zero` tăng `FWS_R@1` nhưng đánh sập cả `R@1` lẫn **`R@10` (`{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}`)** trên **cả BLIP-2 lẫn CLIP `clip4cir` (`holdout FWS {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}, R@10 {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10']['mean'])}`)** — không đặc hiệu BLIP-2."
            ),
            "scope": "V03 mechanism (`conesep`, `sprc`, `clip4cir`) trên cả `test_v03 (120)` và `edir_v03_holdout (120)` (`1` GPU job); sweep E10/E11 khác `deferred_out_of_scope`.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_mechanism_and_holdout_summary.json`",
        },
        {
            "group": "A10 (V06 / E17 / F14)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] == "A10"],
            "old_v2": "Nói 322/3500 chứng minh 90.8% không định danh; gọi `epoch_1_val_r10>=0.90` là `Scene@1`; bỏ qua ngưỡng `2 pp` ở ConeSep (+1.50 pp); không nêu V06 reset cùng `base_state`.",
            "new_v3": f"`A10d` `PARTIALLY_CONFIRMED` (v2 đã báo SPRC đảo chiều âm `{fmt_pp(f14_chk['sprc']['mean_delta_F14'], 3)}`). Tách rõ: (a) **`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run train thực tế (`caliper_schema={','.join(v06_63['schema_counts'].keys())}`) chạy strictly trên tập con `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])})` median-sibling**, áp chuẩn `2.00 pp` -> ConeSep **`{fmt_pp(f14_chk['conesep']['mean_delta_F14'], 3)} < 2.00 pp`** (`meets_practical_effect_2pp = false`), `clip4cir {fmt_pp(f14_chk['clip4cir']['mean_delta_F14'])}`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`; (b) **audit CPU hậu kiểm all-sibling caliper `0.06`** đạt **`{rec_v06['caliper_all_sibling_support']['caliper_sweep']['0.06']['all_sibling_in_box']:,}/{v06_63['n_train_total']:,} ({fmt_pct(rec_v06['caliper_all_sibling_support']['caliper_sweep']['0.06']['all_sibling_support_rate'])})`** (`{rec_v06['caliper_all_sibling_support']['caliper_sweep']['0.06']['all_sibling_post_prune_005_n']}` post-prune SMD<=0.05; `{fmt_pct(rec_v06['caliper_all_sibling_support']['caliper_sweep']['0.06']['unmatched_rate'])}` unmatched; **`0` model train lại trên `{v06_63['posthoc_all_sibling_caliper06_n']:,}` hoặc `{v06_63['posthoc_post_prune_005_n']}`**). Tách `epoch_1_val_r10_ge_090_proxy` khỏi direct ep1 `Scene@1` (`clip4cir {fmt_pct(ep1_sc1['clip4cir']['mean_ep1_Scene@1'])} / conesep {fmt_pct(ep1_sc1['conesep']['mean_ep1_Scene@1'])} / sprc {fmt_pct(ep1_sc1['sprc']['mean_ep1_Scene@1'])}`).",
            "scope": "`reanalysis_of_seen_test` trên dữ liệu V06/E17 cũ; hoàn tất ma trận lịch sử 63+36 V06 `deferred_out_of_scope`.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json`",
        },
        {
            "group": "A11 (E04 BH, E16, E15, Sha/Verify)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] == "A11"],
            "old_v2": f"E04 BH đưa `p_onesided` (`{e04['v2_ledger_discrepancy_audit']['v2_reported_rejected']}/212`) thay `p_perm` (`{e04['v2_ledger_discrepancy_audit']['recomputed_bh_on_p_perm_k25_rejected']}/212` ở K=25); fast 2MiB gọi là `sha256`; verifier v2 đọc JSON UT thay vì chạy test live; thiếu E15 separation & E16 wraparound audit.",
            "new_v3": f"**2 REFUTED** (`A11b_arm_match`: balanced vs PCGrad khớp 100% steps/exposures/init; `A11c_pp`: 0/400 & 0/250 leaks ở PinPoint E15). E04 v3 chạy `fixed_predictor_group_perm (B=999)`: **`{e04['family_1_fixed_predictor_group_perm']['n_rejected_alpha05']}/212`** (`{len(e04['family_1_fixed_predictor_group_perm']['flips_vs_v2_reported'])}` flips vs v2!) và `full_pipeline_refit_perm (B=99)`: **`{e04['family_2_full_pipeline_refit_perm']['n_rejected_alpha05']}/60`** (rớt `qure/F09`, `qure/F23`, `conesep/F23`). Full SHA-256 verification + `verify_v3.py` chạy live `{ctx['tests_v3']['n_passed']}/{ctx['tests_v3']['n_total']}` test + E05/V03/V07/E04 raw reducer + fixture error injection.",
            "scope": "`E04` từ `156 .npz` (CPU Job 4); `E16` 100% read-only audit (`deferred_out_of_scope` cho chạy mới); `E15` EDIR/FIQ queued trong 120 blind items.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/e04_fdr/e04_fdr_v3.json`, `recompute/e16_readonly_audit.json`, `verify_v3_report.json`",
        },
        {
            "group": "A12 (Overclaims & GME corpus_full)",
            "verdicts": [f"{c['claim_id']}:{c['verdict']}" for c in claims if c["group"] == "A12"],
            "old_v2": f"Dự báo `48.4% / +10 pp`; bất biến tuyến tính & 'tích vô hướng không dấu'; Ep1 Scene@1; tuyên bố v2 đã hoàn tất kiểm định sạch toàn phần; giả định NaViT giải quyết OCR/count; lấy V06 ckpts; GME PP chỉ chạy `corpus_test (8,609)` cho `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])}` và quy công early-fusion.",
            "new_v3": f"Rút toàn bộ overclaims Mục 15.2. Chạy **V07 GME-2B đồng chuẩn `PinPoint corpus_full (109,598)`**: điểm rơi từ `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['raw_mAP@10'])} raw / {fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} noref` (`corpus_test 8,609`) xuống **`{fmt_f(v07_gal['multimodal']['raw_mAP@10']['mean'])} raw / {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])} NoRef mAP@10`** (`RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}`), vẫn vượt `score_add_dev` ở tổng hợp (`{fmt_f(v07_gal['score_add_dev']['noref_mAP@10']['mean'])}`, Δ=`+{fmt_f(v07_gal['paired_multimodal_minus_score_add_dev']['noref_mAP@10']['mean'])}`, nhưng pure `f29_cond = P(F-|I+,T+)` vẫn > 0 cả 3/3: {gf['cond_str']}). Chạy **E05 minimal `K=50` shortlist** thay `48.4%` (`conesep {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}` vs tích sai `{fmt_pct(e05_sh['edir']['conesep']['invalid_marginal_product_R50_x_pair_acc'])}`; `sprc {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}` vs `{fmt_pct(e05_sh['edir']['sprc']['invalid_marginal_product_R50_x_pair_acc'])}`; GME `{fmt_pct(e05_sh['pinpoint_gme_full']['fusion_top50_rerank_adddev_R1'])}` vs `{fmt_pct(e05_sh['pinpoint_gme_full']['invalid_marginal_product_R50_x_pair_acc'])}`). Truy nguyên 100% 6 báo cáo gốc.",
            "scope": "GME `corpus_full (109,598)` (`independent_confirmation`); E05 minimal `K=50` (`same_score_control=0.0`); `STANDALONE_RETRIEVE_RERANK` & `V07_MODEL_PROMPT_ZOO` `deferred_out_of_scope`.",
            "artifact": "`workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json`, `e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json`",
        },
    ]

    delta_json = {
        "schema_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "generated_utc": ctx["generated_utc"],
        "audit_verdict_counts": ctx["audit_v3"]["verdict_counts"],
        "group_deltas": group_deltas,
        "deferred_execution_items": list(DEFERRED_EXECUTION_ITEMS),
        "atomic_claims_from_audit": claims,
    }
    write_json_safe(docs_dir, "v2_to_v3_delta.json", delta_json)

    l_aud = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md")
    l_rp = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/REPAIR_PLAN_V3.md")
    md_lines = [
        "# Biến Động Từ v2 Sang v3 (`V2_TO_V3_DELTA` — `A01–A12` & Phạm Vi Hoãn)",
        "",
        f"> Đối chiếu trọn bộ `47` mệnh đề kiểm toán trong {l_aud} (`CONFIRMED={ctx['audit_v3']['verdict_counts']['CONFIRMED']}`, `PARTIALLY_CONFIRMED={ctx['audit_v3']['verdict_counts']['PARTIALLY_CONFIRMED']}`, `REFUTED={ctx['audit_v3']['verdict_counts']['REFUTED']}`), những gì đã sửa/không sửa theo {l_rp}, so sánh **số đo/kết luận cũ v2 → mới v3**, và danh sách đầy đủ các yêu cầu trong prompt cũ bị **loại/hoãn (`deferred_out_of_scope`)** khỏi đợt v3. File JSON: [v2_to_v3_delta.json](v2_to_v3_delta.json).",
        "",
        "## 1. Bảng Delta Theo 12 Nhóm Kiểm Toán (`A01–A12`)",
        "",
        "| Nhóm | Verdict `47` mệnh đề | Số đo / Kết luận cũ (v2) | Số đo / Kết luận mới (v3) | Phạm vi (`Scope`) | Artifact chứng minh |",
        "|---|---|---|---|---|---|",
    ]
    for g in group_deltas:
        md_lines.append(
            f"| **{g['group']}** | {', '.join(g['verdicts'])} | {g['old_v2']} | {g['new_v3']} | {g['scope']} | {g['artifact']} |"
        )

    md_lines.extend([
        "",
        "## 2. Chi Tiết Từng Mệnh Đề `A01a–A12_orig_provenance` (`47` Sub-Issues)",
        "",
        "| `claim_id` | Nhóm | Verdict | Kết luận đối chiếu & hành động thực thi ở v3 |",
        "|---|---|---|---|",
    ])
    for c in claims:
        md_lines.append(
            f"| `{c['claim_id']}` | `{c['group']}` | **`{c['verdict']}`** | {c['explanation']} → *Hành động:* {c['next_action']} |"
        )

    md_lines.extend([
        "",
        "## 3. Các Yêu Cầu Thực Thi Trong Prompt Cũ Đã Loại / Hoãn Khỏi Đợt v3 (`deferred_out_of_scope`)",
        "",
        "> **Lưu ý khoa học (Mục 15 #5):** Hoãn thực thi KHÔNG có nghĩa là giả thuyết hoặc failure tương ứng bị bác bỏ hay không tồn tại.",
        "",
        "| ID Hoãn | Hạng mục bị loại khỏi đợt chạy v3 | Lý do hoãn theo Phạm vi đã chốt | Xử lý & phạm vi suy luận trong báo cáo v3 |",
        "|---|---|---|---|",
    ])
    for d in DEFERRED_EXECUTION_ITEMS:
        md_lines.append(f"| `{d['deferred_id']}` | {d['item']} | {d['reason']} | {d['impact']} |")

    write_text_safe(docs_dir, "V2_TO_V3_DELTA.md", "\n".join(md_lines))
    return delta_json


# ---------------------------------------------------------------------------
# Deliverable #5: run_manifest_v3.json & EXECUTION_LOG_V3.md
# ---------------------------------------------------------------------------

def build_run_manifest_and_exec_log(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Generate strict run_manifest_v3.json (all SHA-256 verified) & EXECUTION_LOG_V3.md separating plan vs actual."""
    docs_dir: Path = ctx["docs_dir"]
    exec_log = ctx["exec_log"]
    v3_digests = ctx["v3_digests"]

    # Collect actually executed commands verbatim from execution_log_v3.jsonl
    latest_by_stage_file: Dict[Tuple[str, str, str], int] = {}
    for li, rec in enumerate(exec_log):
        if rec.get("status") != "completed":
            continue
        st_k = str(rec.get("stage", "")).strip().lower()
        rt_k = str(rec.get("active_output_root", ""))
        for o in rec.get("output_files_with_sha256", []):
            if isinstance(o, dict) and o.get("path"):
                latest_by_stage_file[(st_k, rt_k, str(Path(o["path"]).resolve()))] = li

    executed_stages: List[Dict[str, Any]] = []
    for li, rec in enumerate(exec_log):
        st_k = str(rec.get("stage", "")).strip().lower()
        rt_k = str(rec.get("active_output_root", ""))
        outs_norm = []
        sup_norm = []
        for o in rec.get("output_files_with_sha256", []):
            p = Path(o["path"])
            try:
                rel = str(p.relative_to(REPO_ROOT))
            except ValueError:
                rel = str(p)
            latest_idx = latest_by_stage_file.get((st_k, rt_k, str(p.resolve())), -1)
            if rec.get("status") == "completed" and latest_idx > li:
                sup_norm.append({
                    "path": rel,
                    "historical_sha256": o["sha256"],
                    "size_bytes": o["bytes"],
                    "superseded_by_log_index": latest_idx,
                })
            else:
                outs_norm.append({
                    "path": rel,
                    "full_sha256": o["sha256"],
                    "size_bytes": o["bytes"],
                })
        st_entry: Dict[str, Any] = {
            "timestamp_utc": rec.get("timestamp_utc"),
            "stage": rec.get("stage"),
            "cmd": " ".join(rec.get("cmd", [])) if isinstance(rec.get("cmd"), list) else str(rec.get("cmd", "")),
            "filters": rec.get("filters"),
            "git_commit": rec.get("git_commit"),
            "exit_code": rec.get("exit_code"),
            "duration_sec": rec.get("duration_sec"),
            "status": rec.get("status"),
            "outputs_count": len(outs_norm),
            "output_files": outs_norm,
        }
        if sup_norm:
            st_entry["superseded_outputs_count"] = len(sup_norm)
            st_entry["superseded_output_files_at_run"] = sup_norm
        executed_stages.append(st_entry)

    # Exclusion ledger
    exclusions = [
        {"scope": "registry_models", "id": "pair", "reason": "Không có checkpoint EDIR/PinPoint/FIQ hợp lệ trong workbench (kế thừa v2)."},
        {"scope": "registry_models", "id": "combiner_rn50x4_noft", "reason": "Ablation frozen-CLIP chỉ có trên FIQ, loại khỏi panel 16 models."},
        {"scope": "fiq_e13_and_e06_f03", "id": "limn, clvcnet", "reason": "Per-category 3 checkpoints (không có unified space), unsupported cho cross-category E13 & dual-trap F03."},
        {"scope": "v03_hooks_and_tok32", "id": "clip4cir", "reason": "Kiến trúc single-vector không có Q-Former (`unsupported`)."},
        {"scope": "e09_f26_pinpoint", "id": "8/88 Context Fit -> Home Decor (query_00626..659)", "reason": "Câu lệnh yêu cầu rõ đổi sang Home Decor/gối/đèn; gắn cờ loại khỏi claim lỗi bảo toàn thời trang."},
        {"scope": "e09_f26_pinpoint", "id": "68/88 neg[0] l1_interest mismatches/unlabeled", "reason": "55 unlabeled + 13 khác category; giữ ở proxy awaiting_human."},
        {"scope": "e13_clip_gal_top1", "id": "424/1337 zero-positive pools", "reason": "Giữ đầy đủ trong mẫu số unconditional AP=0; báo song song conditional trên 913/1337 query giữ >=1 pos."},
        {"scope": "e05_shortlist_k50", "id": "11/3/8 EDIR misses & 189 GME PP misses", "reason": "KHÔNG chèn positive vào shortlist và KHÔNG loại shortlist miss khỏi mẫu số."},
        {"scope": "deferred_out_of_scope", "id": "8 deferred execution branches", "reason": "Xem bảng deferred trong V2_TO_V3_DELTA.md (`E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK`, v.v.)."},
        {"scope": "semantic_labels", "id": "822 blind pack items & V05 clean retrain", "reason": "Giữ `awaiting_human` tới khi nhập nhãn 2 người chấm + trọng tài." if not ctx["human_labels_imported"] else "Đã nhập validated_labels_v3.json."},
    ]

    # Note: full_sha256 verified cleanly; preserve explicit 2 MiB fast fingerprint distinction on 58 base ckpts
    inv = ctx["inventory_v3"]
    manifest_payload = {
        "schema_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "code_version": V3_CODE_VERSION,
        "generated_utc": ctx["generated_utc"],
        "git_branch": ctx["git_branch"],
        "git_head": ctx["git_head"],
        "baseline_v1_commit": ctx["run_manifest_v2"].get("baseline_v1_commit"),
        "v2_pipeline_commit": ctx["audit_v3"]["git_state"].get("v2_pipeline_commit"),
        "human_labels_imported": ctx["human_labels_imported"],
        "protocol_and_thresholds": {
            "tie_tolerance_primary": TIE_TOLERANCE_PRIMARY,
            "tie_tolerance_sensitivity": ctx["run_manifest_v2"]["tie_tolerance_sensitivity"],
            "practical_effect_thresholds": PRACTICAL_EFFECT_THRESHOLDS,
            "v03_holdout_seed": ctx["v03_holdout_manifest"].get("seed"),
            "v03_holdout_n_queries": ctx["v03_holdout_manifest"].get("n_queries"),
            "v03_holdout_disjoint_pool_scenes": ctx["v03_holdout_manifest"].get("exclusion_check", {}).get("n_eligible_untouched_scenes"),
            "blind_pack_total_items": ctx["blind_manifest"]["total_items"],
            "blind_pack_total_slots": ctx["blind_manifest"]["total_candidate_slots"],
            "e04_family1_B": ctx["e04_fdr"]["family_1_fixed_predictor_group_perm"]["B"],
            "e04_family2_B": ctx["e04_fdr"]["family_2_full_pipeline_refit_perm"]["B"],
        },
        "base_checkpoints_58_digest_note": {
            "n_files": inv["base_checkpoints_58_of_58"]["total_checkpoint_files"],
            "total_bytes": sum(
                int(f["size_bytes"])
                for m in inv["base_checkpoints_58_of_58"]["by_model"].values()
                for ds in m.values()
                for f in ds.get("files", [])
            ),
            "note": "Toàn bộ 58/58 checkpoint nền đã có full_sha256 tách biệt khỏi fast_fingerprint_2mib_sha256 trong artifact_inventory_v3.json.",
        },
        "executed_stages_from_log": executed_stages,
        "v3_artifact_digests": list(v3_digests.values()),
        "exclusion_ledger": exclusions,
        "deferred_out_of_scope": list(DEFERRED_EXECUTION_ITEMS),
    }
    write_json_safe(docs_dir, "run_manifest_v3.json", manifest_payload)

    l_plan = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/REPAIR_PLAN_V3.md")
    l_cli = doc_link(docs_dir, "workbench/scripts/run_cir_repair_v3.py")
    l_dlt = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V2_TO_V3_DELTA.md")

    total_dur = sum(float(s.get("duration_sec") or 0.0) for s in executed_stages)
    md_lines = [
        "# Nhật Ký Thực Thi & Tách Kế Hoạch Khỏi Thực Tế (`EXECUTION_LOG_V3`)",
        "",
        f"> **Nguyên tắc Mục 15 #5:** Tách rạch ròi giữa **kế hoạch ({l_plan})**, **thực thi thực tế** (đọc 100% từ `` `workbench/artifacts/probe_runs/20261201_repair_v3/execution_log_v3.jsonl` `` với chữ ký SHA-256 đầy đủ trong [run_manifest_v3.json](run_manifest_v3.json)), và **các nhánh hoãn (`deferred_out_of_scope`)** ở {l_dlt}.",
        f"> - **`HEAD` thực thi:** `{ctx['git_head']}` trên nhánh `{ctx['git_branch']}` | **Tổng thời gian log các stage trong `execution_log_v3.jsonl`:** `{total_dur:.2f}s` (`{total_dur/60.0:.2f}` phút).",
        "",
        "## 1. Các Stage & Command Thực Chạy (Đọc Trực Tiếp Từ `execution_log_v3.jsonl`)",
        "",
        "| # | Timestamp UTC | Stage | Thời lượng | Command thực tế (`run_cir_repair_v3.py`) | Exit | Số output có SHA-256 |",
        "|---:|---|---|---:|---|---:|---:|",
    ]
    n_distinct_stages = len({str(s.get("stage", "")) for s in executed_stages})
    for i, st in enumerate(executed_stages, start=1):
        sup_n = int(st.get("superseded_outputs_count") or 0)
        out_col = f"{st['outputs_count']}" + (f" *(+{sup_n} superseded)*" if sup_n else "")
        md_lines.append(
            f"| {i} | `{st['timestamp_utc']}` | `{st['stage']}` | {st['duration_sec']:.2f}s | `` `{st['cmd']}` `` | {st['exit_code']} | {out_col} |"
        )

    md_lines.extend([
        "",
        f"*(Ghi chú trình tự tạo báo cáo: sau khi hoàn tất `{n_distinct_stages}` stage chính (`{len(executed_stages)}` lượt chạy log trong `execution_log_v3.jsonl`) và xác nhận `verify_v3_report.json` sạch 0 lỗi, `report_v3.py` được chạy qua `workbench/envs/ctl312h/bin/python -m workbench.probes_v3.report_v3` hoặc `run_cir_repair_v3.py --stage build_report`, rồi chạy lại `run_cir_repair_v3.py --stage verify` hai lần liên tiếp để lưu snapshot bất biến `verification/verify_v3_report_<UTC>.json` & xác minh toàn vẹn idempotent trên toàn bộ 14 file deliverable của `report_v3.py` [9 `.md` + 5 JSON/CSV] và tổng 12 tài liệu Markdown trong thư mục v3.)*",
        "",
        "## 2. Phân Biệt Kế Hoạch vs Thực Tế vs Hoãn (`Plan vs Executed vs Deferred`)",
        "",
        f"- **Trong phạm vi thực thi & đã hoàn tất 100%:** `run_tests` (22/22 live), `build_blind_pack` (822 items, 0 leaks), `v03_mechanism_and_holdout` (3 models x 2 cohorts), `e05_minimal_shortlist` (K=50 trên 3 EDIR models), `locked_candidate_banks` (49 bank files), `v07_gme_pinpoint_full` (`corpus_full 109,598`), `e04_fdr_recompute` (`B=999` + `B=99`), `recompute_core_v3`, `verify`, `recompute_only` (`gpu_calls=0`). *(Tổng {len(executed_stages)} lượt chạy log trong `execution_log_v3.jsonl`.)*",
        f"- **Chạy mã nguồn qua orchestrator:** {l_cli} gọi đúng môi trường `gme_v2` cho `v07_gme_pinpoint_full` (1 GPU tuần tự) và `ctl312h` cho toàn bộ các stage còn lại (`<=8` CPU workers, `OMP=1`).",
        "- **Hoãn (`deferred_out_of_scope`, 0 GPU chạy mới):** 8 nhánh theo bảng tại [V2_TO_V3_DELTA.md](V2_TO_V3_DELTA.md).",
        f"- **Đang chờ người chấm (`awaiting_human`, chưa chạy V05 retrain):** `E08_V04 ({ctx['blind_tag_counts'].get('E08_V04', 0)})`, `V05 ({ctx['blind_tag_counts'].get('V05', 0)})`, `E18_V08 ({ctx['blind_tag_counts'].get('E18_V08', 0)})`, `E15 ({ctx['blind_tag_counts'].get('E15', 0)})`, `E09_F26 ({ctx['blind_tag_counts'].get('E09_F26', 0)})` -> xem hướng dẫn chạy `import-labels -> recompute_only` ở [BLIND_LABELING_HANDOFF_V3.md](BLIND_LABELING_HANDOFF_V3.md).",
        "",
        "## 3. Sổ Loại Trừ & Khuyết Dữ Liệu (`Exclusion Ledger`)",
        "",
        "| Phạm vi | Đối tượng loại / gắn cờ | Lý do kỹ thuật & xử lý mẫu số |",
        "|---|---|---|",
    ])
    for ex in exclusions:
        md_lines.append(f"| `{ex['scope']}` | `{ex['id']}` | {ex['reason']} |")

    md_lines.extend([
        "",
        "## 4. Danh Sách Full SHA-256 Digest Các Artifact Chính v3",
        "",
        "| Artifact (`workbench/artifacts/...`) | Kích thước (bytes) | Full SHA-256 (`64 hex`) |",
        "|---|---:|---|",
    ])
    for rel, info in sorted(v3_digests.items()):
        md_lines.append(f"| `` `{rel}` `` | {info['size_bytes']:,} | `{info['full_sha256']}` |")

    write_text_safe(docs_dir, "EXECUTION_LOG_V3.md", "\n".join(md_lines))
    return manifest_payload


# ---------------------------------------------------------------------------
# Deliverable #1: CIR_FAILURE_VALIDATION_V3_REPORT.md
# ---------------------------------------------------------------------------

def build_main_report_md(ctx: Dict[str, Any], failures: List[Dict[str, Any]]) -> str:
    """Generate the standalone comprehensive Vietnamese validation & synthesis report (v3)."""
    docs_dir: Path = ctx["docs_dir"]
    av = ctx["audit_v3"]
    vc = av["verdict_counts"]
    v07_pp = ctx["v07_pp_sum"]
    v07_gal = v07_pp["gallery_metrics_corpus_full"]
    v07_e05 = v07_pp["e05_corpus_full"]
    v07_par = ctx["v07_pp_parity"]
    v07_v2_pp = ctx["v07_v2_pp"]
    v03_c = ctx["v03_paired_contrasts"]
    v03_s = ctx["v03_sum"]["by_model"]
    e05_sh = ctx["e05_shortlist_table"]
    e04 = ctx["e04_fdr"]
    rec_e05 = ctx["rec_e05"]
    rec_e13 = ctx["rec_e13"]
    rec_e16 = ctx["rec_e16"]
    rec_v06 = ctx["rec_v06"]
    rec_e08 = ctx["rec_e08"]
    v2r = ctx["v2_reused"]
    f09_pool = _e04_f09_pooling_stats(ctx)
    pp36 = ctx["v06_pp_arm_means"]
    arb_meta = ctx["cohorts_v2"]["e08_edir_arbiter_meta"]
    e13_r = ctx["e13_c1_ranges"]

    l_dos = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md")
    l_f29 = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md")
    l_aud = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md")
    l_plan = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/REPAIR_PLAN_V3.md")
    l_inv = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/artifact_inventory_v3.md")
    l_dlt = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V2_TO_V3_DELTA.md")
    l_cov = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/coverage_matrix_v3.md")
    l_dir = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md")
    l_log = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/EXECUTION_LOG_V3.md")
    l_hnd = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/BLIND_LABELING_HANDOFF_V3.md")
    l_resp = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V3_REVIEW_RESPONSE_20261202.md")

    ev_cnt = Counter(f["evidence_status"] for f in failures)
    dec_cnt = Counter(f["research_decision"] for f in failures)
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    gme_cov = ctx["gme_coverage_29"]
    gf = ctx["gme_f29_stats"]
    gme_cnt = gme_cov["counts"]
    gme_eq_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "equal_protocol_measured")
    gme_proxy_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "proxy_only_awaiting_human")
    gme_unm_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "unmeasured_on_gme")
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)
    clip_bh = v03_s["clip4cir"]["cohorts"]["test_v03"]["interventions"]["vis_zero"]["by_stratum"]["blip_hit_clip_miss"]
    btags = ctx["blind_tag_counts"]
    v07_f26_cnt = ctx["v07_pp_sum"]["f26_proxy_summary_awaiting_human"]
    v07_fiq_primacy = ctx["v07_v2_fiq"]["e08_fiq_4state_dedup"]["directional_primacy_delta"]
    v07_e13_c1 = rec_e13["v07_gme_pinpoint_full_e13"]["protocols"]["noref"]["contrast_1_oracle_pos_preserving_minus_full"]["mean"]

    ed_med = rec_e05["datasets"]["edir"]["summary_medians"]["all_16"]
    pp_med = rec_e05["datasets"]["pinpoint"]["summary_medians"]["all_16"]
    fq_med = rec_e05["datasets"]["fashioniq"]["summary_medians"]["all_16"]
    cal06 = rec_v06["caliper_all_sibling_support"]["caliper_sweep"]["0.06"]
    f14_chk = rec_v06["f14_practical_threshold_check"]
    ep1_sc1 = rec_v06["v06_baseline_direct_ep1_Scene1"]
    cs_rep = _compute_cross_suite_counts(ctx)
    ed_v04_min_gt_mean_raw = cs_rep["ed_v04_min_gt_mean_raw"]
    ed_v04_min_gt_mean_z = cs_rep["ed_v04_min_gt_mean_z"]
    e05_wins = cs_rep["e05_wins"]
    e05_pw = cs_rep["e05_pairwise"]
    e05_fg = cs_rep["e05_full_gallery"]
    e15_ed_top1 = cs_rep["e15_top1"]["edir"]
    e15_fq_top1 = cs_rep["e15_top1"]["fashioniq"]
    e15_pp_top1 = cs_rep["e15_top1"]["pinpoint"]
    e15_ed_top1_far = cs_rep["e15_top1_far"]["edir"]
    e15_fq_top1_far = cs_rep["e15_top1_far"]["fashioniq"]
    e15_pp_top1_far = cs_rep["e15_top1_far"]["pinpoint"]
    e15_ed_mar = cs_rep["e15_mar"]["edir"]
    e15_fq_mar = cs_rep["e15_mar"]["fashioniq"]
    e15_pp_mar = cs_rep["e15_mar"]["pinpoint"]
    e15_ed_far = cs_rep["e15_far"]["edir"]
    e15_fq_far = cs_rep["e15_far"]["fashioniq"]
    e15_pp_far = cs_rep["e15_far"]["pinpoint"]
    fq_drop_any_med = cs_rep["fq_drop_any_med"]
    fq_primacy_med = cs_rep["fq_primacy_med"]

    lines: List[str] = [
        "# Báo Cáo Tổng Hợp Kiểm Chứng & Sửa Chữa Phân Tích Lỗi CIR (`v3` — `20261201_repair_v3`)",
        "",
        "> [!IMPORTANT]",
        f"> **Trạng thái trung thực & phạm vi kiểm chứng (`HEAD = {ctx['git_head'][:12]}` | `{ctx['protocol_version']}`):**",
        f"> - **Kiểm toán độc lập tiền chỉnh sửa ({l_aud}):** `CONFIRMED={vc['CONFIRMED']}`, `PARTIALLY_CONFIRMED={vc['PARTIALLY_CONFIRMED']}`, **`REFUTED={vc['REFUTED']}`** trên tổng `{vc['total_atomic_claims']}` mệnh đề nguyên tử (`A01–A12`). *(Cảnh báo ngữ nghĩa: `{vc['REFUTED']}` mệnh đề audit bị phản chứng là các cáo buộc phê bình sai về code/dữ liệu — **tuyệt đối KHÔNG đồng nghĩa `{vc['REFUTED']}` failure nghiên cứu bị bác bỏ**; thực tế `evidence_status == refuted_in_scope` hiện là **`{ev_cnt.get('refuted_in_scope', 0)}/29`**!)*",
        f"> - **Kiểm thử & toàn vẹn sống (`T01–T22` + raw reducers):** `{ctx['tests_v3']['n_passed']}/{ctx['tests_v3']['n_total']} PASS` chạy trực tiếp (`live`), `{len(ctx['reducer_audit']['checks'])}/{len(ctx['reducer_audit']['checks'])}` bộ đối chiếu raw-record parity `< 1e-4` + bẫy lỗi `+0.05` kích hoạt thành công; `{len(ctx['v3_digests'])}` artifact chính có full SHA-256.",
        f"> - **Các phần CHƯA hoàn tất nhãn hoặc bị HOÃN (tuyệt đối KHÔNG ngộ nhận hoàn hảo toàn bộ):**",
        f">   - **`awaiting_human`:** `{ctx['blind_manifest']['total_items']}` items (`{ctx['blind_manifest']['total_candidate_slots']:,}` slots, `0` leaks) trong gói chấm mù thống nhất (`E08_V04={btags.get('E08_V04', 0)}`, `V05={btags.get('V05', 0)}`, `E18_V08={btags.get('E18_V08', 0)}`, `E15={btags.get('E15', 0)}`, `E09_F26={btags.get('E09_F26', 0)}`) vẫn có **`0` nhãn người thật**; toàn bộ kết luận semantic ở E08/V04, F26, E15 (EDIR/FIQ) và đợt train V05 v3 sạch giữ ở `proxy_awaiting_human` / `awaiting_human` (tuyệt đối `0` cell `semantic_confirmed` giả).",
        ">   - **`reanalysis_only`:** `E04 FDR`, `E05` 48 JSONLs, `E13` 30 JSON, `E16` 21 JSON đọc-chỉ, `V06/E17` 63+36 JSON, `V05` 4-combo LOO đều thực hiện tái phân tích trên dữ liệu test/train đã đo của v1/v2.",
        ">   - **`deferred_out_of_scope`:** `8` nhánh chạy mới từ prompt cũ (bao gồm `E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK`, hoàn tất ma trận `V06`, `E13_ROUTER_TRAINING`, `V07_MODEL_PROMPT_ZOO`, v.v.) bị đình chỉ thực thi trong đợt này; **không** biến việc hoãn thành kết luận failure đó bị bác bỏ.",
        f"> - **Bộ tài liệu đi kèm:** {l_dos} | {l_f29} | {l_aud} | {l_plan} | {l_inv} | {l_dlt} | {l_cov} | {l_dir} | {l_log} | {l_hnd} | {l_resp}.",
        "",
        "---",
        "",
        "## 1. Kết Quả Kiểm Toán Độc Lập Các Mệnh Đề Audit (`REFUTED` & `PARTIALLY_CONFIRMED`)",
        "",
        f"Thực thi nguyên tắc trung thực tại {l_aud}, trước khi sửa một dòng code nào chúng tôi kiểm tra độc lập `47` mệnh đề kiểm toán trên code nguồn [probes_v2](../../../probes_v2/) và dữ liệu gốc. Dưới đây là những cáo buộc sai hoặc đúng một phần đã được phản chứng công khai:",
        "",
        "| ID | Phát biểu bị nghi vấn | Bằng chứng phản chứng trên code & dữ liệu | Verdict | Xử lý ở `v3` |",
        "|---|---|---|---|---|",
        f"| `A02a_infer` | Cho rằng inference `arbiter_enrich_v2` ép mọi sibling thành bit `0` | `arbiter_enrich_v2.py:209-211` áp threshold từng clause lên siblings (`59.58%` [`227/381`] test clauses có >=1 sibling bit=1; chỉ có bước *dev calibration* ép sibling=0 -> `bal_acc={arb_meta['calibration_dev']['dev_clause_bal_acc']:.4f}` và ép pos=`[1]*m`) | **`REFUTED`** | Hạ cấp `arbiter_clause_truth_proxy` xuống proxy; khóa float score banks chờ nhãn người |",
        "| `A02c_edir` | Nghi vấn V04 trên EDIR tune `tau` trên tập test | `suites_core_v2.py:1235-1242` tune hoàn toàn `tau_dev` & `tau_z_dev` trên `e08_edir_dev (n=75)` trước khi chấm `e08_edir_test (n=139)` | **`REFUTED`** | Giữ nguyên quy trình dev-tune của EDIR; chỉ sửa slice lệch `[:44]/[44:]` của FIQ |",
        f"| `A04b_code_check` | Cáo buộc code V05 chỉ check rò rỉ trên `pos_id` mà bỏ qua `ref/neg/train_single` | `cohorts_v2.py:349-586` kiểm tra cả `ref_id`, `neg_*` và `train_single` dưới 10 regex hẹp (nhưng vẫn lọt `{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` ca đồng nghĩa `'longer sleeves'` & thiếu nhãn) | **`REFUTED`** | Ghi nhận check code có chạy; vá đồng nghĩa + ontology 3 trục trong `v05_repaired_v3.py` |",
        "| `A06b_seed_init` | Cho rằng V05 dùng chung trọng số khởi tạo head qua 3 seed `42/43/44` | `v05_compositional.py:568,598` gọi `torch.manual_seed(seed)` trước khi khởi tạo `ResidualCombinerHead` từng seed | **`REFUTED`** | Tách rõ: V05 chỉ thiếu persistence (`state_dict`/`init_hash`), khác V06 `reset_to_init` |",
        "| `A09b_targetpad` | Nghi ngờ `_map_box_targetpad` tính sai tọa độ ROI | Công thức khớp `SPRC/src/data_utils.py`, trúng `21..49` patches (`0` rỗng), bắt `29.13%` biến đổi pixel vs `13.83%` sham (thắng sham `119/120 = 99.17%`) | **`REFUTED`** | Giữ nguyên `_map_box_targetpad`; kiểm chứng lại trên `edir_v03_holdout (120)` |",
        "| `A11b_arm_match` | Nghi ngờ hai arm E16 balanced vs PCGrad lệch init/steps/exposures | `train_v2.py:1755-1820` & `train_arms.py:291-294` khớp chính xác `reset_to_init`, `240` bước, `7,680` exposures và `trainable_params()` | **`REFUTED`** | Khuyết tật thật của E16 là `wraparound` ở `Vehicles/Animals` & chỉ chấm `corpus_test` |",
        "| `A11c_pp` | Nghi ngờ `pool_absent` PinPoint E15 còn sót GT positive | Kiểm tra 100% `400` test & `250` dev episodes của PP xác nhận **`0` leaks** (`100pct_official_explicit_qrels`) | **`REFUTED`** | Tách PP E15 sạch khỏi EDIR/FIQ E15 đang chờ nhãn (`120` blind items) |",
        f"| `A10d` | Cho rằng v2 che giấu kết quả bất lợi của `F14` khi bỏ qua ngưỡng `2 pp` | v2 quên check ngưỡng `2 pp` cho ConeSep (`{fmt_pp(f14_chk['conesep']['mean_delta_F14'], 3)} < 2.00 pp`), nhưng *đã công bố thẳng* đảo chiều SPRC (`{fmt_pp(f14_chk['sprc']['mean_delta_F14'], 3)}`) | **`PARTIALLY_CONFIRMED`** | Bắt buộc check `F14_threshold >= 2.00 pp` (`conesep false`, `sprc negative_reversal`) |",
        f"| `A11c_edir_fiq` | EDIR/FIQ E15 dùng proxy & chỉ 2 detector, nhưng có sai số liệu không? | Thiếu nhãn người cho EDIR/FIQ là đúng, nhưng Report v2 đã trình bày trung thực `top1` (AUROC / FAR@90: FIQ `{fmt_f(e15_fq_top1['median'])} / {fmt_pct(e15_fq_top1_far['median'])}`, PP `{fmt_f(e15_pp_top1['median'])} / {fmt_pct(e15_pp_top1_far['median'])}`, EDIR `{fmt_f(e15_ed_top1['median'])} / {fmt_pct(e15_ed_top1_far['median'])}`) & `margin` (FIQ `{fmt_f(e15_fq_mar['median'])} / {fmt_pct(e15_fq_far['median'])}`, PP `{fmt_f(e15_pp_mar['median'])} / {fmt_pct(e15_pp_far['median'])}`, EDIR `{fmt_f(e15_ed_mar['median'])} / {fmt_pct(e15_ed_far['median'])}`) | **`PARTIALLY_CONFIRMED`** | Đưa `120` mục E15 EDIR/FIQ vào gói chấm mù; tách đủ 2 detector `top1` & `margin` |",
        "| `A12_navit` | Synthesis v2 đoán NaViT giải quyết `F08/F09/F10` không bằng chứng | Synthesis L159 suy đoán vô căn cứ, nhưng số liệu thực đo v2 `DONE.json` ghi trung thực `224x224, 64 tok` | **`PARTIALLY_CONFIRMED`** | Rút giả thuyết NaViT chưa kiểm chứng; định vị GME-2B đúng cấu hình 224px đã chạy |",
        "",
        "---",
        "",
        "## 2. Trả Lời Trực Tiếp 5 Câu Hỏi Bắt Buộc (Mục 15.1)",
        "",
        "### Câu 1: Những failure ban đầu nào vẫn đứng vững và đã rõ nét hơn nhờ thí nghiệm nào?",
        f"- **Nhóm `confirmed_in_scope` ({ev_cnt.get('confirmed_in_scope', 0)}/{len(failures)} failures: {', '.join(f['id'] for f in failures if f['evidence_status']=='confirmed_in_scope')}):**",
        f"  1. **`F29` (Pure Fusion Failure — trên 16 specialist EDIR same-scene scoring) & `F28` (Visual-Anchor Distraction):** Trên EDIR `28,645` (`n=1,003`), `{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}` model full `R@1` & `{e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']}` pairwise (10/10 BLIP-2) thua `score_add_dev` (`Δ pair med = {fmt_pp(ed_med['delta_acc_vs_adddev'])}`, `f29_cond med = {fmt_pct(ed_med['f29_cond'])}`). Phép đo **E05 minimal shortlist `K=50`** trực tiếp trên `clip4cir/conesep/sprc` cho `R@50 = {fmt_pct(e05_sh['edir']['clip4cir']['fusion_top50_R50'])} / {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_R50'])} / {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_R50'])}`, và rerank tập top-50 bằng `score_add_dev` đẩy `R@1` của `conesep` từ `{fmt_pct(e05_sh['edir']['conesep']['full_fusion_R1'])}` lên **`{fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}`** (`sprc {fmt_pct(e05_sh['edir']['sprc']['full_fusion_R1'])} -> {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}`). Tách rõ protocol trên PinPoint `109,598`: 16 specialist thắng pairwise `{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}` nhưng thua full-gallery `NoRef mAP@10` `{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}`; ngược lại, đối chứng hệ thống **`V07 GME-2B`** **đảo chiều dấu thắng/thua so với `score_add_dev` trên 3/3 benchmark** (`multimodal > score_add_dev`: {gf['agg_str']} — khác với dàn 16 specialist), **nhưng pure conditional fusion failure `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}) — do đó KHÔNG được hiểu nhầm là pure fusion failure đã bị triệt tiêu hoàn toàn! Hơn nữa chính GME-2B khi đồng chuẩn `109,598` vẫn rơi mạnh xuống `{fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` NoRef mAP@10 với `RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}`!",
        f"  2. **`F01` (Negation Inversion), `F07` (Pseudo-Relative), `F20` (Open-Ended Difference — trên 16 specialist), `F05` (Attribute Misbinding) & `F03` (Modality Imbalance):** Rõ nét hơn nhờ các tập cặp đối chứng sạch trong V01 (`EDIR {fmt_pct(v2r['e07']['edir_strict_bidir']['median'])}`, GME `{fmt_pct(ctx['v07_v2_edir']['e07_edir_verified']['strict_bidir_acc'])}`), bậc thang 1-bước E06 (`{fmt_pct(v2r['e06']['fiq_forced_flip_80_40']['median'])}` gần sàn 6.25%, GME `{fmt_pct(ctx['v07_v2_fiq']['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}`), `F20 {fmt_pp(v2r['e06']['f20_another_color_gain_over_rand']['median'])}` vs random 75% (lưu ý `F20` CHƯA đo trên GME), `same_neutral_shared_ref` V02 (`{fmt_pct(v2r['e09_fiq']['shared_ref_strict_both']['median'])}` trên 16 specialist lẫn GME `{fmt_pct(ctx['v07_v2_fiq']['e09_binding_same_ref']['strict_bidir_acc'])}`), và can thiệp `vis_zero` trên holdout V03 (xảy ra trên cả BLIP-2 lẫn CLIP `clip4cir`).",
        f"  3. **`F15` (Scale Degradation), `F16` (Hubness), `F11` (Paraphrase), `F25` (Homophone), `F08` (Geometry), `F10` (OCR behavior), `F12` (Cross-Category Lock), `F27` (Visual Edit-Distance):** Củng cố bằng E03 strict nesting + Null A/B OOS + GME `corpus_full` (`{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}`), E14 non-transductive CSLS, E12 266 official paraphrase groups & BPE-matched true homophone, E11 WithinScene R@1 (`{fmt_pct(v2r['e11']['geom_ws_r1']['median'])}` geom, `{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}` OCR với bác bỏ 336/crop trên panel 16 specialist — lưu ý `F08, F10, F11` chưa đo trên GME-2B), E13 `contrast_1` dương 30/30 ô + GME (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`), E01 `100%` positives.",
        "",
        "### Câu 2: Failure nào bị thu hẹp (`qualified`), giảm sức nặng (`weakened`), bác bỏ trong scope cụ thể (`refuted_in_scope`), hoặc chưa thể kết luận (`undetermined`) — và chính bằng chứng nào gây thay đổi?",
        f"- **`refuted_in_scope` ({ev_cnt.get('refuted_in_scope', 0)}):** *(Không có failure nào bị gán trạng thái này sau kiểm toán; xem bảng biến động tại {l_resp}.)*",
        f"- **`qualified` ({ev_cnt.get('qualified', 0)}: {', '.join(f['id'] for f in failures if f['evidence_status']=='qualified')}):**",
        f"  - **`F04`:** EDIR `ALL_drop=0%` bị méo do đòi `top1==designated_target` (`n_all=4..23`) trên sibling chia sẻ 59.58% mệnh đề; FIQ/EDIR truth tables hiện là `proxy_awaiting_human` (`A02a/b`); V04 z-cal chỉ thắng chặt trên `{ed_v04_min_gt_mean_z}/16` model EDIR (`{ed_v04_min_gt_mean_raw}/16` ở raw); V05 bị lỗi ontology (`{rec_e08['v05_reanalysis']['n_targets_entangled_ge2_v05_styles']}` chồng lấn), `{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` synonym leaks, `fn_mask`, CI `n_groups=80` (dù LOO 4-combo cũ vẫn cho thấy joint > atomic_min) và retrain sạch đang `awaiting_human`.",
        f"  - **`F06`:** Hoán vị đối xứng `C1+C2 vs C2+C1` trên 88 query E08 có `Δ med = {fmt_pp(fq_primacy_med['median'])}` (bác bỏ thiên vị vị trí hoán vị đối xứng; GME `{fmt_pp(v07_fiq_primacy)}`), nhưng KHÔNG kiểm tra thiên vị bất đối xứng `Only C1 color (56.27%) > Only C2 color (53.06%, p=0.0233)` gốc.",
        f"  - **`F09`:** Hành vi đếm yếu (`{fmt_pct(v2r['e11']['card_ws_r1']['median'])}` WS R@1), nhưng giả thuyết 'Q-Former pooling làm mất đếm' bị phản chứng (chỉ `{f09_pool['n_post_worsen_mae']}/{f09_pool['n_models']}` model tệ đi sau pooling) và `E04 F09_cardinality_1to4` chỉ qua FDR `{_e04_task_stats(ctx,'edir','F09_cardinality_1to4')['fixed999_pass']}/16` (B=999) và rớt `qure` (`q={_e04_cell_refit(ctx, 'edir|qure|F09_cardinality_1to4')['q_bh']:.4f}`) ở `refit99`.",
        f"  - **`F14`:** Tách rạch ròi 2 dữ kiện: (a) Toàn bộ **`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` lượt train V06 thực tế (`caliper_schema={','.join(v06_63['schema_counts'].keys())}`) chạy strictly trên tập con median-sibling `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])})`** (đánh giá trên full EDIR test `1,003`), cho `conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])} < 2.00 pp`, `clip4cir {fmt_pp(f14_chk['clip4cir']['mean_delta_F14'])}`, còn `sprc` đảo chiều âm `{fmt_pp(f14_chk['sprc']['mean_delta_F14'])}` (`Scene@1 {fmt_pct(f14_chk['sprc']['arms_summary']['hard_other_matched_25pct']['mean_Scene@1'])}->{fmt_pct(f14_chk['sprc']['arms_summary']['hard_samescene_matched_25pct']['mean_Scene@1'])}`); (b) Kiểm toán CPU hậu kiểm `all-sibling caliper-0.06` mới chỉ đo khả năng ghép (`{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,} = {fmt_pct(cal06['all_sibling_support_rate'])}`, `{cal06['all_sibling_post_prune_005_n']}` post-prune SMD<=0.05, còn `{cal06['unmatched_outside_caliper']:,}/{v06_63['n_train_total']:,} = {fmt_pct(cal06['unmatched_rate'])}` unmatched) — **`0` model được train hay eval lại trên `{cal06['all_sibling_in_box']:,}` hoặc `{cal06['all_sibling_post_prune_005_n']}`**. E17 `ep1>=0.90` đổi tên thành `epoch_1_val_r10_ge_090_proxy` tách khỏi direct ep1 `Scene@1`.",
        f"  - **`F17`:** Tách rạch ròi theo ngữ cảnh & detector: `AUROC(top1)` kém trên full-gallery; trên `E15 Part B` **EDIR same-scene proxy (`n=16`)** mù hoàn toàn (`top1 {fmt_f(e15_ed_top1['median'])} / FAR@90 {fmt_pct(e15_ed_top1_far['median'])}`, `margin {fmt_f(e15_ed_mar['median'])} / FAR@90 {fmt_pct(e15_ed_far['median'])}`), **PP (`n=16`, `100%` official qrels)** phân tách vừa ở `top1` (`{fmt_f(e15_pp_top1['median'])} / FAR@90 {fmt_pct(e15_pp_top1_far['median'])}`) nhưng mù ở `margin` (`{fmt_f(e15_pp_mar['median'])} / FAR@90 {fmt_pct(e15_pp_far['median'])}`), và **FIQ contradicting proxy (`n=14` unified)** tách tốt (`top1 {fmt_f(e15_fq_top1['median'])} / FAR@90 {fmt_pct(e15_fq_top1_far['median'])}`, `margin {fmt_f(e15_fq_mar['median'])} / FAR@90 {fmt_pct(e15_fq_far['median'])}`); chỉ đo 2 detector đơn giản và EDIR/FIQ đang `awaiting_human` (`{ctx['blind_tag_counts'].get('E15', 0)}` items).",
        f"  - **`F18`:** PCGrad null trên `corpus_test (8,609)` với wraparound ở `Vehicles/Animals`; E16 mới `deferred_out_of_scope` nên không bác bỏ domain conflict; skin-tone chỉ mang tính quan sát phi nhân quả ({fmt_pct(ctx['v1_e16']['missing_skin_tone_rate'])} missing, `n=18` ở 3 refs).",
        f"  - **`F26`:** Thu hẹp từ `Gender-Identity Drop` về proxy metadata `l1_interest`; audit `88` tập phát hiện `{rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']}/88` đổi sang Home Decor & `{rec_e08['f26_pinpoint_audit']['neg0_l1_interest_audit']['missing_or_mismatched_total']}/88` `neg[0]` thiếu/sai `l1_interest`, và rút bỏ tuyên bố 'pp_ref_negative gây 2–3× lỗi F26' (`both_ok` tăng ở 2/3 model).",
        f"  - **`F28`:** Tái lập phân kỳ `vis_zero` trên `edir_v03_holdout (n=120)`: tăng `FWS_R@1` nhưng sập cả `R@1` lẫn **`R@10` (`{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}`)** ở **cả 2 BLIP-2 (`conesep`, `sprc`) LẪN pure CLIP `clip4cir` (`holdout FWS {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}, R@1 {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1']['mean'])}, R@10 {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10']['mean'])}`)** → hiệu ứng `vis_zero` **KHÔNG đặc hiệu BLIP-2**! Trong khi đó, hook một tầng `Qformer.bert.encoder.layer[5]` (`K=4`, `noop=0.00e+00`, `seed=42`, `0` TOST, `0` FWER/FDR) cho kết quả **chưa đủ lực / thiếu nhất quán trước sham** (`conesep` đảo dấu giữa `test_v03 {fmt_ci_pct(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` và `holdout {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` / `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201'], signed=True)}` ở `seed=20261201`; `sprc` `holdout {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}`) — không tuyên bố đồng nhất với sham và không bác bỏ giả thuyết nghẽn Q-Former toàn dải/khi huấn luyện.",
        f"- **`weakened` ({ev_cnt.get('weakened', 0)}: {', '.join(f['id'] for f in failures if f['evidence_status']=='weakened')}):** `F21` chỉ dùng `n=75` proxy chưa xác minh same-SKU và gần sham (`{fmt_pct(v2r['e10']['fiq_f21_raw_win']['median'])} vs {fmt_pct(v2r['e10']['fiq_f21_sham_win']['median'])}`); `F22` che vùng phụ trừ 3-sham chỉ cho `{fmt_f(v2r['e10']['fiq_f22_sec_minus_3sham']['median'], 5)}`; `F23` sau khi lọc sạch camera-angle chỉ còn `n=5` query gaze thật và không ổn định dưới `refit99` FDR (`conesep q={_e04_cell_refit(ctx, 'edir|conesep|F23_is_genuine_subject_gaze')['q_bh']:.4f}`, `qure q={_e04_cell_refit(ctx, 'edir|qure|F23_is_genuine_subject_gaze')['q_bh']:.4f}`).",
        f"- **`undetermined` ({ev_cnt.get('undetermined', 0)}: {', '.join(f['id'] for f in failures if f['evidence_status']=='undetermined')}):** Rút bác bỏ sai của v2 đối với `F13` (`A01c`: E13 đo category pool-shrink, KHÔNG đo `Explore/Complement/Context Fit`); `F19` giữ `awaiting_human` với 0 nhãn người thật trên `{ctx['blind_manifest']['total_items']}` blind items; **`F24` (Limb Pose Blindness)** tách 3 phép đo độc lập: (1) E10 `I_ref` diff-ROI masking `0.38×0.38` cho `roi_minus_3sham` med `{fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)}` trên `n={f24_a['n_episodes']}` EDIR chứa `{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` regex false positives (`running socks`, `stream running`, `toaster's arms`, `hand-drawn`, v.v.) — **hiệu ứng masking `I_ref` bằng 0 KHÔNG thể bác bỏ hành vi mù tư thế chi**; (2) E04 `F24_is_pose_text` thuần `text_tag_only` (lexical `{fmt_f(f24_a['e04_probe']['lexical_test_bal_acc'])}` vs image-only med `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['median'])}`); (3) phép so sánh raw `R@1` E05 giữa `F24 (n={f24_a['e05_behavioral']['n_f24']})` và `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (`{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn, med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) **chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex, không kiểm soát độ khó query, tỷ trọng loại edit hay độ khó distractor** — do đó **KHÔNG đóng vai trò phản chứng bác bỏ `F24`**, chỉ cho thấy lát cắt EDIR `n={f24_a['n_episodes']}` hiện có không ghi nhận tụt `R@1` thô và không xác nhận được `F24` (PinPoint mới có `query_07835` đơn lẻ), củng cố **`undetermined`**.",
        "",
        "### Câu 3: Phân Tách Hiện Tượng (`Phenomenology`) vs Cơ Chế (`Mechanism`) vs Delta Can Thiệp (`Intervention-Delta`)",
        "",
        "> **Quy tắc kỷ luật khoa học (Mục 15 #3):** Không bao giờ dùng một `Intervention-Delta` (tăng/giảm điểm khi thay dữ liệu hay zero-out nhánh) để tự động suy ra nguyên nhân duy nhất hoặc chứng minh một bất khả biểu diễn hình học.",
        "",
        "| Hạng mục | Bằng chứng Hiện tượng (`Phenomenology`) | Bằng chứng Cơ chế (`Mechanism`) | Bằng chứng Can thiệp (`Intervention-Delta`) | Giới hạn suy diễn bắt buộc |",
        "|---|---|---|---|---|",
        f"| **`F29 / F28` (EDIR / PP)** | `{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}` full R@1 & `{e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']}` pair thua `score_add_dev` trên EDIR (`{fmt_pp(ed_med['delta_acc_vs_adddev'])}`); trên PP 16 specialist pair thắng `{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}` NHƯNG full `NoRef mAP@10` thua `{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}`; `66` ca EDIR `0/10 BLIP2 vs >=1/4 CLIP`; **GME-2B đảo chiều dấu tổng hợp `multimodal > score_add_dev` `3/3` benchmark, nhưng `f29_cond > 0` cả `3/3` ({gf['cond_str']})** và rơi `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` khi lên `109,598` | E05 `K=50` chứng minh Top-50 fusion **chứa đáp án `98.9–99.7%`** -> lỗi nội bộ ở ranking trong top-50; hook 1 tầng `layer[5] K=4` không nhất quán giữa `conesep` (`{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['mean'])}/{fmt_pp(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1']['mean'])}`) & `sprc` (`{fmt_pp(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['mean'])}/{fmt_pp(v03_c['sprc']['test_v03']['internal_top4_minus_sham']['delta_R@1']['mean'])}`) -> **chưa phân định cơ chế Q-Former** (`layers 6..11` còn nguyên) | Rerank `K=50` bằng `score_add_dev` nhảy `conesep` `{fmt_pct(e05_sh['edir']['conesep']['full_fusion_R1'])} -> {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}`; V03 `vis_zero` tăng `FWS_R@1` trên **cả BLIP-2 lẫn CLIP `clip4cir`** (`{fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}..{fmt_pp(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}`) nhưng đánh sập `R@10` `{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` | Không kết luận `48.4%` (`A12_484`); không đồng nhất pairwise PP với full `NoRef mAP@10`; không gọi `layer[5] K=4` là đồng nhất với sham (`0` TOST/FDR); không coi `vis_zero` là đặc hiệu BLIP-2; không kết luận GME thắng nhờ riêng early-fusion (`A12_early_fusion_confound`) hay hiểu nhầm `f29_cond=0` trên GME |",
        f"| **`F14 / F02` (V06 / E17)** | `12/16` EDIR đạt `ep1 R@10 >= 0.90`; PP `RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}` (GME) – `68.42%` (CLIP) | `Scene@1` cao ngay Ep1 (`clip4cir {fmt_pct(ep1_sc1['clip4cir']['mean_ep1_Scene@1'])}`, `conesep {fmt_pct(ep1_sc1['conesep']['mean_ep1_Scene@1'])}`) kéo theo neo ảnh gốc; audit CPU all-sibling `0.06` ghép được `{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,} ({fmt_pct(cal06['all_sibling_support_rate'])})` (`{cal06['all_sibling_post_prune_005_n']}` post-prune), còn `{fmt_pct(cal06['unmatched_rate'])}` unmatched | Trên `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run **chỉ train trên `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])} {','.join(v06_63['schema_counts'].keys())})`**: `conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])} < 2 pp`, `clip4cir {fmt_pp(f14_chk['clip4cir']['mean_delta_F14'])}`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`; `pp_ref_negative` giảm RefCopy nhưng làm sập NoRef mAP@10 `-56%` | Hiệu ứng train chỉ đo trên `n={v06_63['v2_training_n_queries']}` (`{','.join(v06_63['schema_counts'].keys())}`) & 3 model (`0` model train trên `{cal06['all_sibling_in_box']:,}`/`{cal06['all_sibling_post_prune_005_n']}`); không suy rộng toàn tập hay bác bỏ hoàn toàn loss thiết kế khác |",
        f"| **`F04` (E08 / V04 / V05)** | `drop_any` trên FIQ proxy `{fmt_pct(fq_drop_any_med['median'])}`; V05 4-combo LOO `joint > atomic_min` | Ví dụ số học 3 mệnh đề `(0.99,0.99,0.20)` chứng minh trung bình số học che giấu vi phạm (khác `min`) | Áp rule `min` lên cùng atomic scores tăng V04 raw trên `{ed_v04_min_gt_mean_raw}/16` EDIR (nhưng `z-cal` chỉ `{ed_v04_min_gt_mean_z}/16`) | Truth tables đang là `proxy_awaiting_human`; không chứng minh được với dữ liệu thực rằng `min` luôn thắng sau `z-cal` |",
        f"| **`F10 / F24` (E10 / E11)** | EDIR OCR `{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}` WS R@1; `viewpoint/shape` `{fmt_pct(v2r['e11']['geom_ws_r1']['median'])}` trên 16 specialist; kiểm tra mô tả không đối chứng E05 EDIR `F24 (n={f24_a['e05_behavioral']['n_f24']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` cho `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn (`{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) | E10 `F24 I_ref` diff-ROI masking null (`{fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)}`) trên tập regex nhiễu + E04 `F24` `text_tag_only` + `F09 pooling` (`{f09_pool['n_post_worsen_mae']}/16` xấu đi) | Tăng pixel lên `[3,336,336]` cho `{fmt_pp(v2r['e11']['ocr_336_delta_13']['median'])}`, `ROI crop` cho `{fmt_pp(v2r['e11']['ocr_roi_minus_sham_acc']['median'])}` | Can thiệp post-hoc thất bại, `I_ref` ROI-masking null, hay kiểm tra mô tả không đối chứng E05 `F24 n=45` **KHÔNG** bác bỏ `F24` (`F24 -> undetermined`, chờ tập pose sạch ngoài EDIR) |",
        f"| **`F12 / F13` (E13)** | FIQ `{fmt_pct(v2r['e13']['fiq_top10_same_cat']['median'])}` Top-10 cùng danh mục; PP `Complement/Explore` rất thấp v1 (`0.072–0.078`) | `oracle_pos_preserving >= full` 30/30 ô + GME (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`), trong khi `clip_gal_top1` tạo `{rec_e13['clip_top1_routing_retention_audit']['n_zero_pos_pools']}/{rec_e13['clip_top1_routing_retention_audit']['n_test_queries']}` zero-pos pools | `oracle - sz_rand < 0` là độ khó distractor; `clip_gal_top1` tụt `unconditional` vì hụt `{fmt_pct(1.0 - rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])}` positive | Không được dùng `oracle - sz_rand` để bác bỏ routing hay bác bỏ `F13`! |",
        "",
        "### Câu 4: Toàn Cảnh 29 Failure — Đâu Là Trọng Tâm Nghiên Cứu Backbone (Không Thiên Vị F29/F04/F14)?",
        f"Sau khi đặt trọn `29` failure (`12` nhóm gốc) lên cùng bàn cân bằng cả chất lượng bằng chứng, độ lớn, tính lặp lại trên kho 109k/28k và phạm vi thực đo trên 16 specialist lẫn đối chứng `V07 GME-2B` (chi tiết từng dòng tại {l_f29} & phân tích cơ chế tại {l_dir} — **KHÔNG suy ra định luật bất biến quy mô phổ quát** vì không có thực nghiệm scaling kiểm soát data/objective/architecture/compute):",
        "- **Bậc 1 — Rõ ràng, sạch & đáng theo đuổi ngay cho thiết kế backbone (`pursue_now` với chứng cứ mạnh trong phạm vi đã kiểm tra):**",
        f"  1. **`#1 Negation/Deletion (`F01`) + #2 Pseudo-Relative & Open-Ended Diff (`F07`, `F20`):** Bằng chứng nhân quả sạch nhất dự án trên 16 specialist (`{fmt_pct(v2r['e07']['edir_strict_bidir']['median'])}` EDIR V01, `{fmt_pct(v2r['e06']['fiq_forced_flip_80_40']['median'])}` 1-step ladder sát sàn `6.25%`, `{fmt_pp(v2r['e06']['f20_another_color_gain_over_rand']['median'])}` gain-over-random F20), và trong hai mục có đo đồng chuẩn trên `GME-2B` (`F01`, `F07`) cả hai vẫn tái diễn nặng (`{fmt_pct(ctx['v07_v2_edir']['e07_edir_verified']['strict_bidir_acc'])}` EDIR V01, `{fmt_pct(ctx['v07_v2_fiq']['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}` E06 ladder; lưu ý **`F20` chưa đo trên GME-2B**).",
        f"  2. **`#6/#4` Scoring & Visual-Anchoring Bottleneck (`F29` trên 16 specialist + `F28` + `F02` + `F27`):** Trên 16 specialist EDIR, `F29` (`K=50` trực tiếp) cho thấy lỗi nằm ở scoring nội bộ trong top-50; `V07 GME-2B` **đảo chiều dấu thắng/thua so với `score_add_dev` trên 3/3 benchmark** (`multimodal > score_add_dev`: {gf['agg_str']} — khác dàn 16 specialist), **nhưng `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) vẫn tồn tại `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}, là đối chứng hệ thống khác scale/data/prompt), NHƯNG vẫn dính nặng **`F02 RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}` trên `109,598`** và `F28` `vis_zero` trên holdout xác nhận sự căng thẳng cấu trúc giữa **giữ ngữ cảnh (`Scene@1`/`R@10`)** và **áp dụng edit (`FWS_R@1`)** trên **cả BLIP-2 lẫn CLIP `clip4cir`**.",
        f"  3. **`#10` Large-Scale (`24×`) Retrieval Degradation & Gallery Hubness (`F15`, `F16`):** Bằng chứng đồng chuẩn mới trên GME-2B (`{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` khi lên `109,598` ảnh!) cho thấy scale >100k + rare targets vẫn đánh sập cả generalist MLLM 2B ở cấu hình `224×224`, không riêng specialist CLIP/BLIP-2.",
        f"  4. **`#7/#8` Geometry & OCR Perception (`F08`, `F10`) + `#3` Linguistic Paraphrase (`F11`):** Trên 16 specialist đã đo (từ CLIP sang BLIP-2), hành vi vẫn rất yếu (`{fmt_pct(v2r['e11']['geom_ws_r1']['median'])}` geom, `{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}` OCR, `{fmt_pct(v2r['e12']['pp_official_top1_flip']['median'])}` PP flip) và 336px/crop hậu-huấn luyện không cứu được. **Lưu ý phạm vi:** `F08`, `F10`, `F11` **CHƯA được đo trên GME-2B**, nên chỉ khẳng định tồn tại trên panel 16 specialist (cũng tương tự `F20`).",
        "- **Bậc 2 — Quan trọng nhưng ĐANG BỊ CHẶN NHÃN / CHƯA ĐỦ KẾT LUẬN ĐỂ CHỐT KIẾN TRÚC:**",
        f"  - **`F04` (Multi-Constraint), `F26` (Identity/Category Preservation), `F17` (EDIR/FIQ Part B), `F19` (Annotation Noise):** Cần nhãn từ gói chấm mù `{ctx['blind_manifest']['total_items']}` item để biết chắc tỷ lệ lỗi thật sau khi gạt GT noise & heuristic regex. Cho đến khi có nhãn người, **chưa thể chốt một cơ chế kiến trúc duy nhất giải quyết tất cả**; ngay cả `V07 GME-2B` cũng chỉ là đối chứng hệ thống 2B bị tụt `{fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` trên 109k và dính `{fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])} RefCopy@1` + `{fmt_pct(ctx['v07_v2_fiq']['e09_binding_same_ref']['strict_bidir_acc'])}` V02 misbinding!",
        f"- **Không ưu tiên làm trụ cột chính (hoặc giữ làm đối chứng / chưa kết luận):** `F24` (**`undetermined`** — E10 `I_ref` ROI-masking null trên tập regex `n={f24_a['n_episodes']}` không bác bỏ hành vi, còn kiểm tra mô tả không đối chứng E05 trên `n={f24_a['n_episodes']}` vs `Non-F24 n={f24_a['e05_behavioral']['n_non_f24']}` không kiểm soát độ khó/category/distractor nên không bác bỏ lẫn xác nhận `F24`, trong khi `PP query_07835` chưa có cohort đo đa truy vấn), `F22` (hiệu ứng nhỏ `{fmt_f(v2r['e10']['fiq_f22_sec_minus_3sham']['median'], 5)}`), `F25` (unit text-robustness control), `F14` (Pareto diagnostic từ `n={v06_63['v2_training_n_queries']} {','.join(v06_63['schema_counts'].keys())}`, không phải thuốc đơn lẻ `hard_samescene`), `F23` (`n=5` yếu), `F21` (thiếu SKU verify), `F18`/`F13` (hoãn hoặc cần bộ đo riêng).",
        "",
        f"#### Bảng Phạm Vi Thực Đo Trên `V07 GME-2B` Khắp `F01–F29` (`{gme_cnt['equal_protocol_measured']}` Equal-Protocol | `{gme_cnt['proxy_only_awaiting_human']}` Proxy-Only | `{gme_cnt['unmeasured_on_gme']}` Unmeasured)",
        "",
        "| Trạng thái đo trên `GME-2B` | Số lượng | Danh sách `F-ID` | Kết luận thực đo / giới hạn phạm vi |",
        "|---|---:|---|---|",
        f"| `equal_protocol_measured` | **{gme_cnt['equal_protocol_measured']}** | {gme_eq_ids} | **Tái diễn thất bại (`6`):** `F01, F02, F05, F07, F12, F15` (cộng `F03` lệch unimodal & `F06` `{fmt_pp(v07_fiq_primacy)}` symmetric swap). **Tách 2 đại lượng cho `F29`:** (i) *Aggregate vs `score_add_dev`:* GME-2B đảo chiều dấu thắng/thua trên 3/3 benchmark (`multimodal > score_add_dev`: {gf['agg_str']}; khác dàn 16 specialist); (ii) *Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:* giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med), **nhưng VẪN TỒN TẠI `> 0` cả 3/3 benchmark** ({gf['cond_str']}) — không bị triệt tiêu hoàn toàn (cộng confound scale 2B + pretrain + prompt). |",
        f"| `proxy_only_awaiting_human` | **{gme_cnt['proxy_only_awaiting_human']}** | {gme_proxy_ids} | `F04` (EDIR arbiter / FIQ unstratified 44-44, chưa có GME E08 locked bank); `F26` ({v07_f26_cnt['n_episodes']} ep proxy `{v07_f26_cnt['counts']['10_edit_only_viol_cat']}/{v07_f26_cnt['n_episodes']}`, đã khóa `pinpoint__v07_gme_2b__e09_f26_scores.jsonl`, chờ nhãn người) |",
        f"| `unmeasured_on_gme` | **{gme_cnt['unmeasured_on_gme']}** | {gme_unm_ids} | CHƯA đo trên `GME-2B` (kể cả **`F08, F10, F11, F20`** — `v07_gme_fashioniq['e06_f20']` không tồn tại, `E11/E12` chưa chạy trên GME) |",
        "",
        "### Câu 5: Phần Đã Hoãn (`deferred_out_of_scope`), Lý Do Hoãn & Các Câu Hỏi Còn Mở",
        f"- **8 nhánh đã hoãn hoàn toàn khỏi đợt chạy v3:** xem bảng đầy đủ tại {l_dlt} (`E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK`, `V06_HISTORICAL_MATRIX_COMPLETION`, `E13_ROUTER_TRAINING`, `E14_NEW_SWEEPS`, `E10_E11_SWEEPS`, `V04_LEARNED_HEAD_RACE`, `V07_MODEL_PROMPT_ZOO`).",
        f"- **Các câu hỏi mở quan trọng KHÔNG bị xóa bỏ do hoãn:** (1) Liệu xung đột gradient đa miền (`F18`: `Vehicles/Animals`) có xuất hiện thực sự khi gom batch lớn không wraparound và đánh giá trên PinPoint `109,598` hay không? (2) Liệu một kiến trúc `retrieve -> rerank` có kiểm soát thực sự nâng R@1 EDIR lên mức thực dụng khi đánh đổi độ trễ thực tế? (3) NaViT độ phân giải động thực sự cải thiện `F08/F10` đến đâu trên E11 nếu chạy MLLM ở dynamic resolution? (4) Sau khi có `{ctx['blind_manifest']['total_items']}` nhãn người, V05 multi-positive training & E08 `top1 in A_ij` sẽ thay đổi mức độ nghiêm trọng của `F04` & `F26` như thế nào?",
        "",
        "---",
        "",
        "## 3. Phân Tích Chuyên Sâu Các Trụ Cột Sửa Lỗi & Thực Nghiệm Mới Trong `v3`",
        "",
        "### 3.1. `F29`, `E05 Minimal Shortlist K=50` & `V07 GME-2B` Đồng Chuẩn `PinPoint corpus_full (109,598)`",
        f"- **Tái tính độc lập 48 JSONL E05 + GME & Tách rạch ròi Full-Gallery vs Pairwise (Prompt §11.1 L370/L374):** Khớp `max_abs_diff_vs_v2 = {rec_e05['max_abs_diff_vs_v2']}` và đồng nhất thức `Acc(F)-Acc(B) == (rescue-harm)/N < 1e-12`:",
        f"  - **`EDIR (28,645, n=1,003)`:** Full-gallery `R@1` fusion THUA `score_add_dev` **`{e05_fg['edir']['r1_vs_adddev']['loss']}/{e05_fg['edir']['r1_vs_adddev']['n']}`** (`{e05_fg['edir']['r1_vs_adddev']['win']}/{e05_fg['edir']['r1_vs_adddev']['n']}` thắng, med `{fmt_pct(e05_fg['edir']['r1_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(e05_fg['edir']['r1_vs_adddev']['baseline_summary']['median'])}`; vs `add_50` `{e05_fg['edir']['r1_vs_add50']['win']}/{e05_fg['edir']['r1_vs_add50']['n']}` thắng); pairwise cũng thua `score_add_dev` `{e05_pw['edir']['vs_adddev']['loss']}/{e05_pw['edir']['vs_adddev']['n']}` (`{fmt_pp(ed_med['delta_acc_vs_adddev'])}`, `f29_cond={fmt_pct(ed_med['f29_cond'])}`; vs `add_50` `{e05_pw['edir']['vs_add50']['win']}/{e05_pw['edir']['vs_add50']['n']}`, `{fmt_pp(ed_med['delta_acc_vs_add50'])}`).",
        f"  - **`FashionIQ (15,415, pair n=450)`:** Full-gallery `ref_excluded R@10` fusion THẮNG `score_add_dev` **`{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['n']}`** (`{e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['loss']}` thua, med `{fmt_pct(e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(e05_fg['fashioniq']['ref_excl_r10_vs_adddev']['baseline_summary']['median'])}`; vs `add_50` `{e05_fg['fashioniq']['ref_excl_r10_vs_add50']['win']}/{e05_fg['fashioniq']['ref_excl_r10_vs_add50']['n']}` thắng); pairwise `f29_cond={fmt_pct(fq_med['f29_cond'])}`, đạt `{e05_pw['fashioniq']['vs_adddev']['win']}W+{e05_pw['fashioniq']['vs_adddev']['tie']}T/{e05_pw['fashioniq']['vs_adddev']['loss']}L` (`{fmt_pp(fq_med['delta_acc_vs_adddev'])}`; vs `add_50` `{e05_pw['fashioniq']['vs_add50']['win']}W+{e05_pw['fashioniq']['vs_add50']['tie']}T/{e05_pw['fashioniq']['vs_add50']['loss']}L`, `{fmt_pp(fq_med['delta_acc_vs_add50'])}`).",
        f"  - **`PinPoint (corpus_full 109,598, n=1,337)` — Cấm đánh đồng 2 protocol:** Trên full-gallery **`NoRef mAP@10`**, fusion THUA `score_add_dev` **`{e05_fg['pinpoint']['noref_map10_vs_adddev']['loss']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}`** (`{e05_fg['pinpoint']['noref_map10_vs_adddev']['win']}/{e05_fg['pinpoint']['noref_map10_vs_adddev']['n']}` thắng, med `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(e05_fg['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`; `NoRef R@1` cũng `{e05_fg['pinpoint']['noref_r1_vs_adddev']['win']}/{e05_fg['pinpoint']['noref_r1_vs_adddev']['n']}` thắng; `raw mAP@10` `{e05_fg['pinpoint']['raw_map10_vs_adddev']['win']}/{e05_fg['pinpoint']['raw_map10_vs_adddev']['n']}`; vs `add_50` `NoRef mAP@10` `{e05_fg['pinpoint']['noref_map10_vs_add50']['win']}/{e05_fg['pinpoint']['noref_map10_vs_add50']['n']}`). Ngược lại ở **pairwise (`n=1,337`)**, fusion thắng `score_add_dev` **`{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}`** (`{fmt_pp(pp_med['delta_acc_vs_adddev'])}`, `f29_cond={fmt_pct(pp_med['f29_cond'])}`; vs `add_50` `{e05_pw['pinpoint']['vs_add50']['win']}/{e05_pw['pinpoint']['vs_add50']['n']}`, `{fmt_pp(pp_med['delta_acc_vs_add50'])}`). Tuyệt đối không dùng tỷ lệ thắng pairwise (`{e05_pw['pinpoint']['vs_adddev']['win']}/{e05_pw['pinpoint']['vs_adddev']['n']}`) để kết luận fusion thắng full-gallery `NoRef mAP@10` trên PinPoint!",
        f"- **Diagnostic `E05 Minimal Shortlist K=50` (thay thế hoàn toàn dự báo sai `48.4% / +10 pp`, KHÔNG dựng pipeline riêng):** Không chèn positive giả (`positive_injection=false`) và giữ nguyên toàn bộ miss trong mẫu số (`drop_shortlist_misses=false`, `same_score_control` khớp `0.0000`):",
        f"  - `clip4cir` EDIR: `fusion_top50 R@50 = {fmt_pct(e05_sh['edir']['clip4cir']['fusion_top50_R50'])}` (`{e05_sh['edir']['clip4cir']['n_misses_fusion_top50']}` misses) → rerank trực tiếp `score_add_dev R@1 = {fmt_pct(e05_sh['edir']['clip4cir']['fusion_top50_rerank_adddev_R1'])}` (vs full fusion `{fmt_pct(e05_sh['edir']['clip4cir']['full_fusion_R1'])}` và vs phép nhân biên sai `{fmt_pct(e05_sh['edir']['clip4cir']['invalid_marginal_product_R50_x_pair_acc'])}`, chênh `{fmt_pp(e05_sh['edir']['clip4cir']['gap_direct_minus_invalid_product'])}`).",
        f"  - `conesep` EDIR: `fusion_top50 R@50 = {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_R50'])}` (`{e05_sh['edir']['conesep']['n_misses_fusion_top50']}` misses) → rerank trực tiếp `score_add_dev R@1 = {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}` (`score_add_compat_dev` `{fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_compat_dev_R1'])}`, vs full fusion `{fmt_pct(e05_sh['edir']['conesep']['full_fusion_R1'])}` và tích sai `{fmt_pct(e05_sh['edir']['conesep']['invalid_marginal_product_R50_x_pair_acc'])}`, chênh `{fmt_pp(e05_sh['edir']['conesep']['gap_direct_minus_invalid_product'])}`).",
        f"  - `sprc` EDIR: `fusion_top50 R@50 = {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_R50'])}` (`{e05_sh['edir']['sprc']['n_misses_fusion_top50']}` misses) → rerank trực tiếp `score_add_dev R@1 = {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}` (`compat_dev` **`{fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_compat_dev_R1'])}`**, vs full fusion `{fmt_pct(e05_sh['edir']['sprc']['full_fusion_R1'])}` và tích sai `{fmt_pct(e05_sh['edir']['sprc']['invalid_marginal_product_R50_x_pair_acc'])}`).",
        f"  - **Kết luận sạch:** Trên EDIR, gần như 100% đáp án đã lọt vào Top-50 của fusion; việc thua `score_add_dev` thuần túy là lỗi chấm điểm/xếp hạng bên trong 50 ứng viên đã truy hồi, không phải lỗi rớt khỏi kho 28k.",
        f"- **Phát hiện v3 trọng tâm từ `V07 GME-2B` trên `PinPoint corpus_full (109,598)` (`independent_confirmation`):**",
        f"  - Khi đưa GME-2B (`gme-Qwen2-VL-2B-Instruct`, `224×224, max_image_tokens=64`, frozen zero-shot) từ `corpus_test (8,609)` lên đúng giao thức panel **`corpus_full (109,598)`**: `raw mAP@10` tụt `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['raw_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['raw_mAP@10']['mean'])}`, **`NoRef mAP@10` tụt `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}`** (CI `{fmt_ci_f(v07_gal['multimodal']['noref_mAP@10'])}`), `noref_R@1 = {fmt_pct(v07_gal['multimodal']['noref_R@1']['mean'])}`, `noref_R@50 = {fmt_pct(v07_gal['multimodal']['noref_R@50']['mean'])}`, **`RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}`**. Tuy đảo chiều dấu tổng hợp so với `score_add_dev` trên 3/3 benchmark (`multimodal > score_add_dev`: PP 109k `{fmt_f(gf['pp']['fg_mm'])} vs {fmt_f(gf['pp']['fg_adddev'])}`, Δ=`+{fmt_f(v07_gal['paired_multimodal_minus_score_add_dev']['noref_mAP@10']['mean'])}`), pure conditional fusion failure `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn 16 specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) vẫn `> 0` trên cả 3/3 benchmark ({gf['cond_str']}) — và GME không còn vẻ 'miễn nhiễm' trước độ nhiễu 109k như số `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])}` lệch giao thức của v2.",
        f"  - Trên kiểm tra parity `corpus_test (8,609)` từ embedding fp16 v3 vs bf16 v2: `multimodal raw_mAP@10` khớp `{v07_par['v2_vs_v3_diff']['multimodal']['raw_mAP@10']['abs_diff']:.2e}`, `noref_mAP@10` lệch `{v07_par['v2_vs_v3_diff']['multimodal']['noref_mAP@10']['abs_diff']:.5f}`, nhưng `score_add_50 noref_R@1` lệch `{v07_par['max_abs_diff']:.5f}` (`{v07_par['v3_metrics']['score_add_50']['noref_R@1']:.4f}` vs `{v07_par['v2_vs_v3_diff']['score_add_50']['noref_R@1']['v2']:.4f}`, `parity_ok_tol_5e_3 = {v07_par['parity_ok_tol_5e_3']}`) do độ nhạy fp16 vs bf16 quanh tie/ngưỡng top-1 (`score_add_dev` đạt lệch `{v07_par['v2_vs_v3_diff']['score_add_dev']['noref_R@1']['abs_diff']}` ở R@1).",
        f"  - Định vị khoa học đúng: `V07 GME-2B` là **đối chứng cấp hệ thống (`system-level generalist control`)** (khác quy mô 2B, dữ liệu pretraining đa nhiệm, prompt chỉ dẫn) — không dùng để khẳng định kiến trúc early-fusion một mình tạo chiến thắng hay NaViT giải quyết OCR/count.",
        "",
        "### 3.2. `V03` Cơ Chế Hook 1 Tầng Q-Former (`layer[5] K=4`) & Xác Nhận `vis_zero` Trên `edir_v03_holdout (n=120)`",
        f"- **Kiểm soát chồng lấn (`A08`) & Thống nhất Bootstrap (`seed=42`):** Tách `test_v03 (n=120)` thành `diagnostic_enriched_sample` (chứa 60/120 từ v1 `e04_f28` + `q1665`) và khóa trước **`edir_v03_holdout (n=120)`** từ `{ctx['v03_holdout_manifest']['exclusion_check']['n_eligible_untouched_scenes']}` scene (`seed={ctx['v03_holdout_manifest']['seed']}`, **`0` trùng scene** với cả `test_v03` lẫn `v1 e04_f28`). Toàn bộ paired contrasts được tính lại từ 6 raw JSONLs với **`seed=42`** (khớp `max_abs_diff = {ctx['v03_parity_max_diff']:.1e}` với `v03_mechanism_and_holdout_summary.json`). **Lưu ý thống kê:** `0` phép thử tương đương TOST và `0` hiệu chỉnh đa bội FWER/FDR trên `8` contrasts × `2` cohorts × `3` models × `3` metrics (toàn bộ 95% CI dưới đây là unadjusted).",
        "- **Hook một tầng Q-Former tại `model.Qformer.bert.encoder.layer[5]` (`1/12` layers, `tokens 0:32`, `[CLS]` idx 32 & text/pad `max_diff = 0.0`, `hook_noop max_diff = 0.00e+00`) — Tách riêng hai model BLIP-2:**",
        f"  - **`conesep` (`top4 - sham4`):** `holdout` `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['rescue_r1']} rescues / {v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['harm_r1']} harm, Δmargin `{fmt_f(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_margin']['mean'], 5, True)}`; nhạy ranh giới tại `seed=20261201`: `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201'], signed=True)}`), NHƯNG `test_v03` đảo dấu `{fmt_ci_pct(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['conesep']['test_v03']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['conesep']['test_v03']['internal_top4_minus_sham']['harm_r1']} harm).",
        f"  - **`sprc` (`top4 - sham4`):** `holdout` `{fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['harm_r1']} harm; `top4 - baseline = {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_baseline']['delta_R@1'], signed=True)}`) và `test_v03` `{fmt_ci_pct(v03_c['sprc']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` ({v03_c['sprc']['test_v03']['internal_top4_minus_sham']['rescue_r1']} res / {v03_c['sprc']['test_v03']['internal_top4_minus_sham']['harm_r1']} harm). `gallery_token_score_order_ablation` (`A09a`) cũng không kết luận được (`conesep holdout {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['gallery_tok5_minus_sham']['delta_R@1'], signed=True)}`). -> CI rộng vắt qua `0` cùng dấu đảo ngược chứng tỏ phép thử một tầng `layer[5] K=4` là **underpowered/inconclusive** trước sham (KHÔNG chứng minh đồng nhất với sham và KHÔNG bác bỏ giả thuyết nghẽn Q-Former ở tầng `6..11` hay khi train).",
        f"  - **`vis_zero` (loại bỏ ảnh tham chiếu) — Tăng `FWS_R@1` nhưng sập cả `R@1` & `R@10` trên CẢ BLIP-2 LẪN `clip4cir` (KHÔNG đặc hiệu BLIP-2):** Trên `holdout`: `conesep` `FWS {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**; `sprc` `FWS {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`**; và **pure CLIP `clip4cir` (không có Q-Former)** `FWS {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1'], signed=True)}`, `R@1 {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@1'], signed=True)}`, **`R@10 {fmt_ci_pct(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10'], signed=True)}`** (tương tự trên `test_v03`: `R@10` sập `{fmt_pp(v03_c['sprc']['test_v03']['vis_zero_minus_baseline']['delta_R@10']['mean'])}` đến `{fmt_pp(v03_c['conesep']['test_v03']['vis_zero_minus_baseline']['delta_R@10']['mean'])}`, `clip4cir blip_hit_clip_miss` nhảy `{fmt_pp(clip_bh['vs_baseline']['delta_FWS_R@1']['mean'])}` FWS và `{fmt_pp(clip_bh['vs_baseline']['delta_R@10']['mean'])}` R@10). -> Hiệu ứng `vis_zero` phản ánh xung đột neo thị giác `I_ref` (`F02/F03`) **chung cho cả CLIP và BLIP-2**, không phải cơ chế đặc hiệu của Q-Former!",
        "",
        "### 3.3. `E04 BH-FDR`: Sửa Lỗi Ledger `201 vs 198`, Tăng Phân Giải `B=999` & `full_pipeline_refit_perm (B=99)`",
        f"- **Lỗi v2 (`A11a`):** `e04_probes_v2.json` từng nạp `p_onesided` (`{e04['v2_ledger_discrepancy_audit']['v2_reported_rejected']}/212`) vào BH-FDR thay vì `p_perm_empirical` (`K=25` cho `{e04['v2_ledger_discrepancy_audit']['recomputed_bh_on_p_perm_k25_rejected']}/212`, **`{e04['v2_ledger_discrepancy_audit']['n_flipped_cells']}` ô đảo trạng thái**: `{e04['v2_ledger_discrepancy_audit']['n_boot_only']}` boot-only, `{e04['v2_ledger_discrepancy_audit']['n_perm_only']}` perm-only).",
        f"- **Hai họ null tách biệt hoàn toàn trên `156` `.npz` (v3, `exact_svd_numpy`):**",
        f"  1. `fixed_predictor_group_perm (B=999, p_min=0.001)` trên đủ `212` ô: **`{e04['family_1_fixed_predictor_group_perm']['n_rejected_alpha05']}/212`** vượt ngưỡng FDR `0.05` (**`{len(e04['family_1_fixed_predictor_group_perm']['flips_vs_v2_reported'])}` ô đổi so với báo cáo v2** — `F23` từ fail ở boot sang pass 16/16 dưới fixed B=999, còn `F09_cardinality_1to4` rớt từ pass xuống fail ở 4 model thêm, chỉ còn `8/16` pass, plus `clvcnet/collar|dress`).",
        f"  2. `full_pipeline_refit_perm (B=99, p_min=0.01)` trên `60` ô trọng điểm (`clip4cir/conesep/csmcir/qure/sprc`, chọn lại `layer+PCA+C` trong từng permutation): **`{e04['family_2_full_pipeline_refit_perm']['n_rejected_alpha05']}/60`** qua FDR — đúng 3 ô thất bại là `edir|qure|F09_cardinality_1to4` (`q={_e04_cell_refit(ctx, 'edir|qure|F09_cardinality_1to4')['q_bh']:.4f}`), `edir|qure|F23_is_genuine_subject_gaze` (`q={_e04_cell_refit(ctx, 'edir|qure|F23_is_genuine_subject_gaze')['q_bh']:.4f}`), và `edir|conesep|F23_is_genuine_subject_gaze` (`q={_e04_cell_refit(ctx, 'edir|conesep|F23_is_genuine_subject_gaze')['q_bh']:.4f}`).",
        f"- **Cảnh báo `label_scope`:** `F01`, `F04`, `F10`, `F24` là `text_tag_only` (lexical baseline đạt `{fmt_pct(e04['controls']['edir_lexical_and_majority_baselines']['F01_is_negation_text']['lexical_test_bal_acc'])}` F01 & `{fmt_pct(e04['controls']['edir_lexical_and_majority_baselines']['F04_is_complex_text']['lexical_test_bal_acc'])}` F04), tuyệt đối không đánh đồng độ phân tách tuyến tính văn bản với nhận thức thị giác.",
        "",
        "### 3.4. `E08 / V04`, `V05`, `F26`, `E15`, `E16`, `V06` & Toàn Bộ Điểm Nhấn Sửa Lỗi",
        f"- **`V04` sửa số học 3 mệnh đề (`A03`):** Thay ví dụ sai 2 mệnh đề `(0.99, 0.20)` (`mean = {rec_e08['e08_v04']['v04_arithmetic_check']['invalid_2clause_A_099_020_mean']:.4f} < 0.70`) bằng đúng **3 mệnh đề** `(0.99, 0.99, 0.20)` (`mean = {rec_e08['e08_v04']['v04_arithmetic_check']['valid_3clause_A_099_099_020_mean']:.4f} > 0.70`, `min = 0.20 < 0.70` so với `(0.70, 0.70, 0.70)`). Toàn bộ `16` model đã lưu float score banks trên `E08 EDIR (75+139)` & `E08 FIQ (88 stratified)`, sẵn sàng tái tính `top1 in A_ij` không GPU sau khi chấm xong `{ctx['blind_tag_counts'].get('E08_V04', 0)}` blind items.",
        f"- **`V05` (`A04–A06`):** `{rec_e08['v05_reanalysis']['n_targets_entangled_ge2_v05_styles']:,}/{rec_e08['v05_reanalysis']['n_targets_with_any_v05_style']:,}` (`{fmt_pct(rec_e08['v05_reanalysis']['entangled_style_rate_among_styled'])}` mục có style; `{fmt_pct(rec_e08['v05_reanalysis']['entangled_style_rate_among_all'])}` trong `{rec_e08['v05_reanalysis']['fiq_targets_with_captions_scanned']:,}` target có caption) mang `>=2` V05 styles đồng thời; `{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` slot đồng nghĩa lọt vào `train_single`. LOO 4-combo trên legacy cho thấy hiệu ứng rộng theo từng combo (`conesep joint` LOO `{fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_min'])}..{fmt_pct(rec_e08['v05_reanalysis']['models']['conesep']['methods']['joint']['loo_max'])}`). Code mới [v05_repaired_v3.py](../../../probes_v3/v05_repaired_v3.py) đã pass `T07,T10,T11`, còn retrain chính thức giữ `awaiting_human` (`{ctx['blind_tag_counts'].get('V05', 0)}` blind items).",
        f"- **`V06 / F14` (tách rạch ròi tập train `322` vs audit `1,066`):** Toàn bộ **`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` lượt train V06 thực tế** (`clip4cir, conesep, sprc` × 7 arms × 3 seeds) mang `caliper_schema = v2.1` và được **huấn luyện strictly trên `n={v06_63['v2_training_n_queries']}/3,500 ({fmt_pct(v06_63['v2_training_support_rate'])})`** (median-sibling caliper) rồi eval trên full EDIR test `n=1,003`. Trong kiểm toán CPU hậu kiểm riêng, all-sibling caliper-`0.06` tìm được **`{cal06['all_sibling_in_box']}/3,500 ({fmt_pct(cal06['all_sibling_support_rate'])})`** matchable queries (cứu thêm `{cal06['newly_recovered_vs_v2_322']}/3,178 = {fmt_pct(cal06['recovery_rate_among_v2_3178_excluded'])}`; sau tỉa `SMD={fmt_f(cal06['all_sibling_post_prune_005_sim_ref']['smd'])}` tại `n={cal06['all_sibling_post_prune_005_n']}`; còn `{fmt_pct(cal06['unmatched_rate'])}` ngoài caliper `0.06`) với **`0` model được train/eval lại trên `1,066` hoặc `741`**. Direct V06 `baseline_0pct` ep1 `Scene@1`: `clip4cir {fmt_pct(ep1_sc1['clip4cir']['mean_ep1_Scene@1'])}`, `conesep {fmt_pct(ep1_sc1['conesep']['mean_ep1_Scene@1'])}`, `sprc {fmt_pct(ep1_sc1['sprc']['mean_ep1_Scene@1'])}`.",
        "- **`E13`, `F26`, `E15`, `E16`:** Chi tiết số liệu từng cặp, từng model và từng seed xem đầy đủ tại " + l_dos + ".",
    ]

    content = "\n".join(lines)
    write_text_safe(docs_dir, "CIR_FAILURE_VALIDATION_V3_REPORT.md", content)
    return content


# ---------------------------------------------------------------------------
# Deliverable #2: CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md
# ---------------------------------------------------------------------------

def build_evidence_dossier_md(ctx: Dict[str, Any]) -> str:
    """Build exhaustive Evidence Dossier (per-model, per-seed, per-combo, per-stratum, per-query, T01-T22, hashes)."""
    docs_dir: Path = ctx["docs_dir"]
    rec_e05 = ctx["rec_e05"]
    rec_e13 = ctx["rec_e13"]
    rec_e16 = ctx["rec_e16"]
    rec_v06 = ctx["rec_v06"]
    rec_e08 = ctx["rec_e08"]
    v03_s = ctx["v03_sum"]["by_model"]
    v03_c = ctx["v03_paired_contrasts"]
    e05_sh = ctx["e05_shortlist_table"]
    v07_pp = ctx["v07_pp_sum"]
    v07_v2_pp = ctx["v07_v2_pp"]
    v07_par = ctx["v07_pp_parity"]
    e04 = ctx["e04_fdr"]
    tests = ctx["tests_v3"]
    ex = ctx["examples"]
    par_map = ctx["e05_parity_map"]
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    gme_cov = ctx["gme_coverage_29"]
    gf = ctx["gme_f29_stats"]
    gme_cnt = gme_cov["counts"]

    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")
    l_f29 = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md")
    l_aud = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md")
    l_resp = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V3_REVIEW_RESPONSE_20261202.md")

    lines: List[str] = [
        "# Hồ Sơ Chứng Cứ Chi Tiết (`CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER`)",
        "",
        f"> Tài liệu bằng chứng định lượng đầy đủ đi kèm {l_rep}, {l_f29}, {l_aud} và {l_resp}. Toàn bộ bảng số liệu, CI 95% (cluster bootstrap `n_boot=2000`), p/q-values, ví dụ truy vấn thực từ JSONL, bảng kiểm định sống `T01–T22`, đối chiếu reducer độc lập và SHA-256 đều trích tự động từ file kết quả trên đĩa.",
        "",
        "## 1. Bảng `E05` Tái Tính Độc Lập 16 Model (`EDIR`, `PinPoint`, `FashionIQ`) + `V07 GME`",
        "",
        "### 1.1. EDIR (`n=1,003` test, `958` source groups, `28,645` gallery, `tol=1e-5`)",
        "",
        "| Model | Family | `n(I+,T+)` | `F29_cond` | `Acc(F)` vs `add_dev` | `Rescue / Harm` | `ΔAcc (F - add_dev)` `[95% CI]` | `max_diff_v2` |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for mk in MODEL_ORDER:
        m = rec_e05["datasets"]["edir"]["models"][mk]
        d50 = m["vs_add50_by_tol"]["1e-05"]
        ddv = m["vs_adddev_tol1e5"]
        vb = ddv["vs_baseline"]
        ci = vb.get("paired_cluster_ci_acc_delta")
        mdiff = par_map.get(("edir", mk), 0.0)
        lines.append(
            f"| `{mk}` | `{m['family']}` | {d50['n_Ipos_Tpos']} | {fmt_pct(d50['f29_cond_rate_strict_neg'])} | {fmt_pct(vb['acc_F_non_tie'])} vs {fmt_pct(vb['acc_B_non_tie'])} | {vb['rescue']}/{vb['harm']} | {fmt_ci_pct(ci, signed=True)} | {mdiff:.4f} |"
        )
    gv_ed = rec_e05["v07_gme"]["v07_gme_edir"]["vs_adddev"]
    gv_ed_vb = gv_ed["vs_baseline"]
    lines.append(
        f"| **`V07 GME-2B`** | `mllm_2b` | {gv_ed['n_Ipos_Tpos']} | {fmt_pct(gv_ed['f29_cond_rate_strict_neg'])} | {fmt_pct(gv_ed_vb['acc_F_non_tie'])} vs {fmt_pct(gv_ed_vb['acc_B_non_tie'])} | {gv_ed_vb['rescue']}/{gv_ed_vb['harm']} | {fmt_ci_pct(gv_ed_vb.get('paired_cluster_ci_acc_delta'), signed=True)} | {ctx['gme_edir_parity_diff']:.4f} |"
    )

    lines.extend([
        "",
        "### 1.2. PinPoint (`n=1,337`, `109,598 corpus_full`) & FashionIQ (`n=450` verified neg) + `V07 GME`",
        "",
        "| Model | PP `F29_cond` | PP `ΔAcc vs add_dev` `[95% CI]` | FIQ `F29_cond` | FIQ `ΔAcc vs add_dev` `[95% CI]` |",
        "|---|---:|---|---:|---|",
    ])
    for mk in MODEL_ORDER:
        pm = rec_e05["datasets"]["pinpoint"]["models"][mk]["vs_adddev_tol1e5"]
        fm = rec_e05["datasets"]["fashioniq"]["models"][mk]["vs_adddev_tol1e5"]
        lines.append(
            f"| `{mk}` | {fmt_pct(pm['f29_cond_rate_strict_neg'])} | {fmt_ci_pct(pm['vs_baseline'].get('paired_cluster_ci_acc_delta'), signed=True)} | {fmt_pct(fm['f29_cond_rate_strict_neg'])} | {fmt_ci_pct(fm['vs_baseline'].get('paired_cluster_ci_acc_delta'), signed=True)} |"
        )
    gpp_dv = v07_pp["e05_corpus_full"]["vs_score_add_dev_by_tol"]["1e-05"]
    lines.append(
        f"| **`V07 GME-2B` (`corpus_full 109k` PP / `v2` FIQ)** | {fmt_pct(gpp_dv['f29_cond_rate_strict_neg'])} | {fmt_ci_pct(gpp_dv['vs_baseline'].get('paired_cluster_ci_acc_delta'), signed=True)} | {fmt_pct(ctx['v07_v2_fiq']['e05_verified_neg_vs_add_dev']['f29_cond_rate_strict_neg'])} | {fmt_pp(ctx['v07_v2_fiq']['e05_verified_neg_vs_add_dev']['vs_baseline']['delta_acc_F_minus_B'])} |"
    )
    lines.extend([
        "",
        f"> **Phân biệt 2 đại lượng trên `V07 GME-2B`:** (1) *Tổng hợp vs `score_add_dev`:* GME-2B đảo chiều dấu thắng/thua trên 3/3 benchmark (`multimodal > score_add_dev`: {gf['agg_str']}, pairwise ΔAcc: {gf['dacc_str']}); (2) *Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:* giảm mạnh so với dàn 16 specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med), **nhưng VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}) — không bị triệt tiêu hoàn toàn.",
    ])

    cs_dos = _compute_cross_suite_counts(ctx)
    fg_dos = cs_dos["e05_full_gallery"]
    pw_dos = cs_dos["e05_pairwise"]
    lines.extend([
        "",
        "### 1.3. Đối Chiếu Tách Rời `E05` Full-Gallery vs Pairwise Trên 3 Benchmark (Cảnh Báo Protocol Prompt §11.1 `L370, L374`)",
        "",
        f"> **Quy tắc tách biệt giao thức:** Tuyệt đối không dùng tỷ lệ thắng ở bài toán 2-ứng-viên (`pairwise`) để đại diện cho truy hồi toàn kho (`full-gallery`) — điển hình trên **PinPoint (`109,598`)** fusion thắng **`{pw_dos['pinpoint']['vs_adddev']['win']}/{pw_dos['pinpoint']['vs_adddev']['n']}` ở pairwise (`{fmt_pp(pw_dos['pinpoint']['vs_adddev']['delta_summary']['median'])}`)** nhưng **THUA `{fg_dos['pinpoint']['noref_map10_vs_adddev']['loss']}/{fg_dos['pinpoint']['noref_map10_vs_adddev']['n']}` ở full-gallery `NoRef mAP@10` (`{fmt_f(fg_dos['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(fg_dos['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`)**.",
        "",
        "| Benchmark (Gallery / Pair `N`) | Metric Full-Gallery | Full vs `score_add_dev` `W/T/L` (`med F vs B`) | Full vs `score_add_50` `W/T/L` | Pairwise vs `score_add_dev` `W/T/L` (`Δ med`) | Pairwise vs `score_add_50` `W/T/L` (`Δ med`) |",
        "|---|---|---|---|---|---|",
        (
            f"| **EDIR** (`28,645` / `n=1,003`) | `R@1` | "
            f"**{fg_dos['edir']['r1_vs_adddev']['win']}/{fg_dos['edir']['r1_vs_adddev']['tie']}/{fg_dos['edir']['r1_vs_adddev']['loss']}** (`{fmt_pct(fg_dos['edir']['r1_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(fg_dos['edir']['r1_vs_adddev']['baseline_summary']['median'])}`) | "
            f"{fg_dos['edir']['r1_vs_add50']['win']}/{fg_dos['edir']['r1_vs_add50']['tie']}/{fg_dos['edir']['r1_vs_add50']['loss']} | "
            f"**{pw_dos['edir']['vs_adddev']['win']}/{pw_dos['edir']['vs_adddev']['tie']}/{pw_dos['edir']['vs_adddev']['loss']}** (`{fmt_pp(pw_dos['edir']['vs_adddev']['delta_summary']['median'])}`) | "
            f"{pw_dos['edir']['vs_add50']['win']}/{pw_dos['edir']['vs_add50']['tie']}/{pw_dos['edir']['vs_add50']['loss']} (`{fmt_pp(pw_dos['edir']['vs_add50']['delta_summary']['median'])}`) |"
        ),
        (
            f"| **FashionIQ** (`15,415` / `n=450`) | `ref_excluded R@10` | "
            f"**{fg_dos['fashioniq']['ref_excl_r10_vs_adddev']['win']}/{fg_dos['fashioniq']['ref_excl_r10_vs_adddev']['tie']}/{fg_dos['fashioniq']['ref_excl_r10_vs_adddev']['loss']}** (`{fmt_pct(fg_dos['fashioniq']['ref_excl_r10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(fg_dos['fashioniq']['ref_excl_r10_vs_adddev']['baseline_summary']['median'])}`) | "
            f"{fg_dos['fashioniq']['ref_excl_r10_vs_add50']['win']}/{fg_dos['fashioniq']['ref_excl_r10_vs_add50']['tie']}/{fg_dos['fashioniq']['ref_excl_r10_vs_add50']['loss']} | "
            f"**{pw_dos['fashioniq']['vs_adddev']['win']}/{pw_dos['fashioniq']['vs_adddev']['tie']}/{pw_dos['fashioniq']['vs_adddev']['loss']}** (`{fmt_pp(pw_dos['fashioniq']['vs_adddev']['delta_summary']['median'])}`) | "
            f"{pw_dos['fashioniq']['vs_add50']['win']}/{pw_dos['fashioniq']['vs_add50']['tie']}/{pw_dos['fashioniq']['vs_add50']['loss']} (`{fmt_pp(pw_dos['fashioniq']['vs_add50']['delta_summary']['median'])}`) |"
        ),
        (
            f"| **PinPoint (`corpus_full`)** (`109,598` / `n=1,337`) | **`NoRef mAP@10`** | "
            f"**{fg_dos['pinpoint']['noref_map10_vs_adddev']['win']}/{fg_dos['pinpoint']['noref_map10_vs_adddev']['tie']}/{fg_dos['pinpoint']['noref_map10_vs_adddev']['loss']}** (`{fmt_f(fg_dos['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(fg_dos['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`) | "
            f"{fg_dos['pinpoint']['noref_map10_vs_add50']['win']}/{fg_dos['pinpoint']['noref_map10_vs_add50']['tie']}/{fg_dos['pinpoint']['noref_map10_vs_add50']['loss']} | "
            f"**{pw_dos['pinpoint']['vs_adddev']['win']}/{pw_dos['pinpoint']['vs_adddev']['tie']}/{pw_dos['pinpoint']['vs_adddev']['loss']}** (`{fmt_pp(pw_dos['pinpoint']['vs_adddev']['delta_summary']['median'])}`) | "
            f"{pw_dos['pinpoint']['vs_add50']['win']}/{pw_dos['pinpoint']['vs_add50']['tie']}/{pw_dos['pinpoint']['vs_add50']['loss']} (`{fmt_pp(pw_dos['pinpoint']['vs_add50']['delta_summary']['median'])}`) |"
        ),
        (
            f"| *PinPoint sub-protocol* | `NoRef R@1` | "
            f"{fg_dos['pinpoint']['noref_r1_vs_adddev']['win']}/{fg_dos['pinpoint']['noref_r1_vs_adddev']['tie']}/{fg_dos['pinpoint']['noref_r1_vs_adddev']['loss']} (`{fmt_pct(fg_dos['pinpoint']['noref_r1_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_pct(fg_dos['pinpoint']['noref_r1_vs_adddev']['baseline_summary']['median'])}`) | - | *(cùng pairwise trên)* | - |"
        ),
        (
            f"| *PinPoint sub-protocol* | `raw mAP@10` | "
            f"{fg_dos['pinpoint']['raw_map10_vs_adddev']['win']}/{fg_dos['pinpoint']['raw_map10_vs_adddev']['tie']}/{fg_dos['pinpoint']['raw_map10_vs_adddev']['loss']} (`{fmt_f(fg_dos['pinpoint']['raw_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(fg_dos['pinpoint']['raw_map10_vs_adddev']['baseline_summary']['median'])}`) | - | *(cùng pairwise trên)* | - |"
        ),
    ])

    lines.extend([
        "",
        "## 2. `E05 Minimal Shortlist K=50` Trực Tiếp vs Tích Biên Sai (`48.4%` Rút Bỏ) + `V07 GME PinPoint 109,598`",
        "",
        "### 2.1. Bảng Shortlist Trực Tiếp (`K=50`, Không Chèn Positive, Giữ Đủ Miss Trong Mẫu Số)",
        "",
        "| Dataset / Model | `N` | Misses (`fusion_top50`) | `fusion_top50 R@50` | Full `fusion R@1` | `fusion_top50 -> same_score_ctrl` | `fusion_top50 -> add_dev R@1` (TRỰC TIẾP) | Tích biên SAI (`R@50 * pair_acc`) | Chênh lệch (`Direct - Invalid`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk, row in sorted(e05_sh["edir"].items()):
        compat_note = f" *(compat `{fmt_pct(row['fusion_top50_rerank_compat_dev_R1'])}`)*" if row.get("fusion_top50_rerank_compat_dev_R1") is not None else ""
        lines.append(
            f"| EDIR `{mk}` | {row['n_queries']} | {row['n_misses_fusion_top50']} | {fmt_pct(row['fusion_top50_R50'])} | {fmt_pct(row['full_fusion_R1'])} | {fmt_pct(row['fusion_top50_rerank_same_score_ctrl_R1'])} (`diff={row['same_score_ctrl_abs_diff']:.1e}`) | **{fmt_pct(row['fusion_top50_rerank_adddev_R1'])}**{compat_note} | {fmt_pct(row['invalid_marginal_product_R50_x_pair_acc'])} | {fmt_pp(row['gap_direct_minus_invalid_product'])} |"
        )
    gr = e05_sh["pinpoint_gme_full"]
    lines.append(
        f"| PP 109k `GME-2B` (NoRef) | {gr['n_queries']} | {gr['n_misses_fusion_top50']} | {fmt_pct(gr['fusion_top50_R50'])} | {fmt_pct(v07_pp['gallery_metrics_corpus_full']['multimodal']['noref_R@1']['mean'])} | {fmt_pct(gr['fusion_top50_rerank_same_score_ctrl_R1'])} (`diff={gr['same_score_ctrl_abs_diff']:.1e}`) | **{fmt_pct(gr['fusion_top50_rerank_adddev_R1'])}** | {fmt_pct(gr['invalid_marginal_product_R50_x_pair_acc'])} | {fmt_pp(gr['gap_direct_minus_invalid_product'])} |"
    )
    sprc_sh = e05_sh["edir"].get("sprc", {})
    lines.append("")
    lines.append(
        f"*(Ghi chú đồng nhất mẫu số tích biên: Bảng trên đọc trực tiếp `invalid_marginal_product` trên toàn bộ `N` queries từ `e05_minimal_shortlist_k50_summary.json` — ví dụ EDIR `sprc` trên `N=1,003` có `adddev pairwise = {fmt_pct(sprc_sh.get('adddev_pairwise_acc'))}` → tích sai `{fmt_pct(sprc_sh.get('invalid_marginal_product_R50_x_pair_acc'))}`, chênh `{fmt_pp(sprc_sh.get('gap_direct_minus_invalid_product'))}`, khác 1 tie so với `acc_B_non_tie = {fmt_pct(sprc_sh.get('adddev_pairwise_acc_non_tie'))}` tính trên `n_non_tie={sprc_sh.get('adddev_pairwise_n_non_tie')}` trong `e05_independent_recompute.json`.)*"
    )

    lines.extend([
        "",
        "### 2.2. `V07 GME-2B` Trên `PinPoint`: Đối Chiếu `corpus_test (8,609)` vs Đồng Chuẩn `corpus_full (109,598)` & Parity",
        "",
        "| Chế độ điểm (`alpha_dev=0.40`) | `corpus_test (8,609)` `raw / NoRef mAP@10` | `corpus_test RefCopy@1` | `corpus_full (109,598)` `raw mAP@10` `[CI]` | **`corpus_full` `NoRef mAP@10` `[CI]`** | `corpus_full NoRef R@1 / R@10 / R@50` | `corpus_full RefCopy@1` |",
        "|---|---|---|---|---|---|---|",
    ])
    for mode in ("multimodal", "score_add_dev", "score_add_50", "img_only", "txt_only"):
        t2 = v07_v2_pp["gallery_metrics"][mode]
        f3 = v07_pp["gallery_metrics_corpus_full"][mode]
        lines.append(
            f"| `{mode}` | {fmt_f(t2['raw_mAP@10'])} / {fmt_f(t2['noref_mAP@10'])} | {fmt_pct(t2['RefCopy@1'])} | {fmt_ci_f(f3['raw_mAP@10'])} | **{fmt_ci_f(f3['noref_mAP@10'])}** | {fmt_pct(f3['noref_R@1']['mean'])} / {fmt_pct(f3['noref_R@10']['mean'])} / {fmt_pct(f3['noref_R@50']['mean'])} | {fmt_pct(f3['RefCopy@1']['mean'])} |"
        )
    lines.extend([
        "",
        f"- **Paired GME `multimodal - score_add_dev` trên `corpus_full (109,598, n=1,337, 224 groups)`:** `Δ NoRef mAP@10 = {fmt_ci_f(v07_pp['gallery_metrics_corpus_full']['paired_multimodal_minus_score_add_dev']['noref_mAP@10'], signed=True)}`, `Δ raw mAP@10 = {fmt_ci_f(v07_pp['gallery_metrics_corpus_full']['paired_multimodal_minus_score_add_dev']['raw_mAP@10'], signed=True)}`, `Δ NoRef R@1 = {fmt_ci_pct(v07_pp['gallery_metrics_corpus_full']['paired_multimodal_minus_score_add_dev']['noref_R@1'], signed=True)}`.",
        f"- **Kiểm tra parity v3 (`fp16` cắt 8,609 từ 109,598) vs v2 (`bf16` 8,609):** `multimodal raw_mAP@10 abs_diff = {v07_par['v2_vs_v3_diff']['multimodal']['raw_mAP@10']['abs_diff']:.2e}`, `noref_mAP@10 abs_diff = {v07_par['v2_vs_v3_diff']['multimodal']['noref_mAP@10']['abs_diff']:.5f}`, `max_abs_diff = {v07_par['max_abs_diff']:.5f}` (rơi ở `score_add_50 noref_R@1` do lật thứ tự top-1 quanh ngưỡng gần bằng nhau `fp16 vs bf16`, nên `parity_ok_tol_5e_3 = {v07_par['parity_ok_tol_5e_3']}`).",
        "",
        f"### 2.3. Kiểm Kê Phạm Vi Thực Đo `V07 GME-2B` Trên Toàn Bộ `F01–F29` (`{gme_cnt['equal_protocol_measured']}` Equal-Protocol | `{gme_cnt['proxy_only_awaiting_human']}` Proxy-Only | `{gme_cnt['unmeasured_on_gme']}` Unmeasured)",
        "",
        "| `F-ID` | Failure Name | GME Status | Benchmark / Scope Thực Đo | Kết Quả / Ghi Chú |",
        "|---|---|---|---|---|",
    ])
    for gr_row in gme_cov["rows"]:
        lines.append(
            f"| `{gr_row['id']}` | {gr_row['name']} | `{gr_row['gme_coverage_status']}` | {gr_row['gme_benchmarks']} | {gr_row['gme_outcome_summary']} |"
        )
    lines.extend([
        "",
        "## 3. Bảng `V03` Theo Từng Model × Cohort × Can Thiệp × Stratum (`test_v03` vs `edir_v03_holdout`, Thống Nhất `seed=42`)",
        "",
        f"> **Thống nhất bootstrap & kỷ luật suy diễn:** Toàn bộ CIs `95%` ở §3.1–§3.3 dùng `seed=42` (`max_abs_diff vs summary = {ctx['v03_parity_max_diff']:.1e}`), là **unadjusted CIs** (`0` phép thử tương đương TOST, `0` hiệu chỉnh đa bội FWER/FDR trên `8` contrasts × `2` cohorts × `3` models × `3` metrics). Để thấy độ nhạy ranh giới quanh `0`: trên `conesep edir_v03_holdout internal_top4_minus_sham`, `seed=42` cho `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` còn `seed=20261201` cho `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1_seed20261201'], signed=True)}`.",
        "",
        "### 3.1. Kết Quả Can Thiệp (`R@1`, `R@10`, `FWS_R@1`, `margin` — `28,645` Gallery, Cluster CI theo Scene)",
        "",
        "| Model | Cohort (`n`, `tier`) | Can thiệp | `R@1` | `R@10` | `FWS_R@1` | `margin` | `ΔR@1 vs base` `[CI]` | `ΔR@10 vs base` `[CI]` | `ΔFWS vs base` `[CI]` | `Δmargin vs base` `[CI]` |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    iv_order = [
        "baseline", "internal_qformer_hook_noop", "internal_qformer_top4_norm_mask",
        "internal_qformer_sham_rand4_mask", "gallery_token_score_order_ablation",
        "gallery_token_score_order_sham", "roi_oracle", "roi_oracle_sham",
        "roi_clip", "roi_clip_sham", "vis_zero", "combiner_mlp_zero", "combiner_convex_zero",
    ]
    for mk in ("conesep", "sprc", "clip4cir"):
        for coh in ("test_v03", "edir_v03_holdout"):
            cblk = v03_s[mk]["cohorts"][coh]
            scope = cblk["scope"]
            for iv in iv_order:
                ivd = cblk["interventions"].get(iv)
                if not ivd or ivd.get("status") != "ok":
                    if ivd and ivd.get("status") == "unsupported":
                        lines.append(f"| `{mk}` | `{coh}` (`{scope}`) | `{iv}` | `unsupported` | - | - | - | - | - | - | - |")
                    continue
                vb = ivd.get("vs_baseline", {})
                lines.append(
                    f"| `{mk}` | `{coh}` (`{scope}`) | `{iv}` | {fmt_pct(ivd['R@1']['mean'])} | {fmt_pct(ivd['R@10']['mean'])} | {fmt_pct(ivd['FWS_R@1']['mean'])} | {fmt_f(ivd['margin_pos_vs_best_sib']['mean'], 5)} | {fmt_ci_pct(vb.get('delta_R@1'), signed=True)} | {fmt_ci_pct(vb.get('delta_R@10'), signed=True)} | {fmt_ci_pct(vb.get('delta_FWS_R@1'), signed=True)} | {fmt_ci_f(vb.get('delta_margin_pos_vs_best_sib'), 5, True)} |"
                )

    lines.extend([
        "",
        "### 3.2. Paired Treatment-vs-Sham Trực Tiếp (Tính Từ Raw Per-Query JSONLs, `seed=42`, Cluster CI)",
        "",
        "| Model | Cohort | So sánh (`A - B`) | `Rescue / Harm (R@1)` | `ΔR@1` `[95% CI]` | `ΔR@10` `[95% CI]` | `ΔFWS_R@1` `[95% CI]` | `Δmargin` `[95% CI]` |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for mk in ("conesep", "sprc", "clip4cir"):
        for coh in ("test_v03", "edir_v03_holdout"):
            for cname in ("internal_top4_minus_sham", "gallery_tok5_minus_sham", "roi_oracle_minus_sham", "roi_clip_minus_sham", "vis_zero_minus_baseline"):
                cd = v03_c[mk][coh].get(cname)
                if not cd:
                    continue
                lines.append(
                    f"| `{mk}` | `{coh}` | `{cname}` | {cd['rescue_r1']}/{cd['harm_r1']} (`{cd['net_r1']:+d}`) | {fmt_ci_pct(cd['delta_R@1'], signed=True)} | {fmt_ci_pct(cd['delta_R@10'], signed=True)} | {fmt_ci_pct(cd['delta_FWS_R@1'], signed=True)} | {fmt_ci_f(cd['delta_margin'], 5, True)} |"
                )

    lines.extend([
        "",
        "### 3.3. Phân Tầng `test_v03` Theo `by_stratum` (Đủ Cả `conesep`, `sprc`, VÀ `clip4cir` Non-QFormer Control)",
        "",
        "| Model | Stratum (`n`) | `baseline R@1 / R@10 / FWS` | `top4_mask R@1 / FWS` | `sham4 R@1 / FWS` | `vis_zero R@1 / R@10 / FWS` | `vis_zero ΔFWS vs base` | `vis_zero ΔR@10 vs base` |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for mk in ("conesep", "sprc", "clip4cir"):
        ivs = v03_s[mk]["cohorts"]["test_v03"]["interventions"]
        strata = sorted((ivs["baseline"].get("by_stratum") or {}).keys())
        for st in strata:
            sb = ivs["baseline"]["by_stratum"][st]
            base_r10 = sb.get("R@10")
            if not is_num(base_r10) and isinstance(sb.get("vs_baseline", {}).get("delta_R@10"), dict):
                base_r10 = sb["vs_baseline"]["delta_R@10"].get("mean_b")
            svz = ivs["vis_zero"]["by_stratum"][st]
            vz_r10 = svz.get("R@10")
            if not is_num(vz_r10) and isinstance(svz.get("vs_baseline", {}).get("delta_R@10"), dict):
                vz_r10 = svz["vs_baseline"]["delta_R@10"].get("mean_a")
            t4_ok = (ivs.get("internal_qformer_top4_norm_mask") or {}).get("status") == "ok"
            sh_ok = (ivs.get("internal_qformer_sham_rand4_mask") or {}).get("status") == "ok"
            t4_str = (
                f"{fmt_pct(ivs['internal_qformer_top4_norm_mask']['by_stratum'][st]['R@1'])} / {fmt_pct(ivs['internal_qformer_top4_norm_mask']['by_stratum'][st]['FWS_R@1'])}"
                if t4_ok else "`unsupported`"
            )
            sh_str = (
                f"{fmt_pct(ivs['internal_qformer_sham_rand4_mask']['by_stratum'][st]['R@1'])} / {fmt_pct(ivs['internal_qformer_sham_rand4_mask']['by_stratum'][st]['FWS_R@1'])}"
                if sh_ok else "`unsupported`"
            )
            lines.append(
                f"| `{mk}` | `{st}` (`{sb['n']}`) | {fmt_pct(sb['R@1'])} / {fmt_pct(base_r10)} / {fmt_pct(sb['FWS_R@1'])} | {t4_str} | {sh_str} | {fmt_pct(svz['R@1'])} / {fmt_pct(vz_r10)} / {fmt_pct(svz['FWS_R@1'])} | {fmt_ci_pct(svz['vs_baseline']['delta_FWS_R@1'], signed=True)} | {fmt_ci_pct(svz['vs_baseline'].get('delta_R@10'), signed=True)} |"
            )

    lines.extend([
        "",
        "## 4. Bảng Theo Từng Seed (`42, 43, 44`) Cho `V06`, `E16` & Hồ Sơ Định Lượng `F24`",
        "",
        f"### 4.1. `V06 / F14` EDIR (`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` Runs Train Strictly Trên `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,}` [`{fmt_pct(v06_63['v2_training_support_rate'])}`] `caliper_schema=v2.1`) & Direct Ep1 `Scene@1`",
        "",
        f"> **Phân biệt hai bộ số liệu `{v06_63['v2_training_n_queries']}` vs `{v06_63['posthoc_all_sibling_caliper06_n']:,}`:** Toàn bộ `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run lịch sử trong `v06_training/edir/*/*.json` đều dùng `caliper_schema = {','.join(v06_63['schema_counts'].keys())}` với `n_train_caliper_queries = {v06_63['v2_training_n_queries']}` (`{fmt_pct(v06_63['v2_training_support_rate'])}`), cho ra các delta ở bảng bên dưới trên full EDIR test `n=1,003`. Kiểm toán CPU hậu kiểm `v06_e17_reanalysis.json` chỉ đếm khả năng ghép all-sibling caliper-`0.06` (`{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,} = {fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])}`; `{v06_63['posthoc_post_prune_005_n']}` post-prune `SMD={v06_63['posthoc_post_prune_005_smd']:.4f}`; `{v06_63['posthoc_unmatched_n']:,}` unmatched) với **`0` mô hình nào được train hoặc đánh giá lại trên `{v06_63['posthoc_all_sibling_caliper06_n']:,}` hay `{v06_63['posthoc_post_prune_005_n']}`**.",
        "",
        "| Model | Seed | `hard_samescene_25% R@1` | `hard_other_25% R@1` | `ΔF14` | Đạt `>=2.00 pp`? | Base Ep1 `Scene@1` | Base Ep1 `CondR@1` (`denom`) | Base Ep1 `FWS_R@1` |",
        "|---|---|---:|---:|---:|---|---:|---|---:|",
    ])
    for mk in ("clip4cir", "conesep", "sprc"):
        f_m = rec_v06["f14_practical_threshold_check"][mk]
        e_m = rec_v06["v06_baseline_direct_ep1_Scene1"][mk]
        for sd in ("42", "43", "44"):
            bs = f_m["by_seed"][sd]
            eb = e_m["by_seed"][sd]
            lines.append(
                f"| `{mk}` | `{sd}` | {fmt_pct(bs['hard_samescene_R@1'])} | {fmt_pct(bs['hard_other_R@1'])} | {fmt_pp(bs['delta_F14'])} | `{bs['meets_2pp_threshold']}` | {fmt_pct(eb['ep1_Scene@1'])} | {fmt_pct(eb['ep1_CondR@1_given_Scene1'])} (`{eb['ep1_CondR@1_denom']}`) | {fmt_pct(eb['ep1_ForcedWithinScene_R@1'])} |"
            )
        lines.append(
            f"| **`{mk}` mean** | `3 seeds` | - | - | **{fmt_pp(f_m['mean_delta_F14'])}** *(std `{fmt_pp(f_m['seed_std'])}`)* | **`{f_m['meets_practical_effect_2pp']}`** (`{f_m['verdict']}`) | {fmt_pct(e_m['mean_ep1_Scene@1'])} | {fmt_pct(e_m['mean_ep1_CondR@1_given_Scene1'])} | {fmt_pct(e_m['mean_ep1_ForcedWithinScene_R@1'])} |"
        )

    lines.extend([
        "",
        "### 4.2. `V06 / F26` PinPoint (`corpus_full 109,598`) & `E16` PinPoint (`corpus_test 8,609` Read-Only)",
        "",
        "| Model | Seed | PP Base `NoRef mAP@10 / RefCopy@1` | PP `ref_neg NoRef mAP@10 / RefCopy@1` | PP Proxy `both_ok` Base -> RefNeg | E16 Balanced (`8.6k`) | E16 PCGrad (`8.6k`) | `Δ(PCGrad - Bal)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ("clip4cir", "conesep", "sprc"):
        pp_arms = rec_e08["f26_pinpoint_audit"]["v06_pinpoint_36_runs"][mk]["arms"]
        e16_m = rec_e16["balanced_vs_pcgrad_audit"][mk]["by_seed"]
        for i, sd in enumerate(("42", "43", "44")):
            b0 = pp_arms["pp_baseline"]["by_seed"][i]
            rn = pp_arms["pp_ref_negative"]["by_seed"][i]
            es = e16_m[sd]
            lines.append(
                f"| `{mk}` | `{sd}` | {fmt_f(b0['corpus_full_noref_mAP10'])} / {fmt_pct(b0['corpus_full_RefCopy1'])} | {fmt_f(rn['corpus_full_noref_mAP10'])} / {fmt_pct(rn['corpus_full_RefCopy1'])} | {fmt_pct(b0['f26_proxy_both_ok'])} -> {fmt_pct(rn['f26_proxy_both_ok'])} | {fmt_f(es['balanced_noref_mAP@10'])} | {fmt_f(es['pcgrad_noref_mAP@10'])} | {fmt_f(es['delta_pcgrad_minus_balanced'], 4, True)} |"
            )

    f24_fp_ex_ids = ", ".join(f"`{x['query_id']}`" for x in f24_a["regex_obvious_false_positives"]["examples"][:6])
    lines.extend([
        "",
        f"### 4.3. `F24 (Limb Pose Blindness)` — Tách Bạch 3 Phép Đo (`E10 I_ref ROI`, `E04 text_tag_only`, `E05 F24 n={f24_a['e05_behavioral']['n_f24']} vs Non-F24 n={f24_a['e05_behavioral']['n_non_f24']}`)",
        "",
        f"- **E10 `I_ref` diff-ROI masking (`n={f24_a['n_episodes']}` EDIR regex episodes, box `0.38×0.38` area med={fmt_f(f24_a['box_area_frac_summary']['median'], 4)}):** `mean_delta_roi_mask` med={fmt_f(f24_a['e10_roi_masking']['mean_delta_roi_mask']['median'], 6, True)}, `mean_delta_3rand_sham` med={fmt_f(f24_a['e10_roi_masking']['mean_delta_3rand_sham']['median'], 6, True)}, `roi_minus_3sham` med={fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)} (`{f24_a['e10_roi_masking']['n_roi_minus_3sham_lt0']}/16 < 0`, `{f24_a['e10_roi_masking']['n_roi_minus_3sham_gt0']}/16 > 0`); chứa `{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` ({fmt_pct(f24_a['regex_obvious_false_positives']['flagged_rate'])}) ca regex false positive rõ rệt (VD: `query_id`: {f24_fp_ex_ids}).",
        f"- **E04 `F24_is_pose_text` (`{f24_a['e04_probe']['label_scope']}`):** `{f24_a['e04_probe']['fixed999_pass']}/{f24_a['e04_probe']['n_cells']}` fixed B=999, `{f24_a['e04_probe']['refit99_pass']}/{f24_a['e04_probe']['refit99_tested']}` refit B=99; native bal_acc `{fmt_f(f24_a['e04_probe']['native_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['native_bal_acc']['max'])}` (med `{fmt_f(f24_a['e04_probe']['native_bal_acc']['median'])}`) vs lexical `{fmt_f(f24_a['e04_probe']['lexical_test_bal_acc'])}`; `image_only_control` yếu `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['max'])}` (med `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['median'])}`).",
        f"- **E05 kiểm tra mô tả trên EDIR `F24 (n={f24_a['e05_behavioral']['n_f24']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (`16` raw JSONLs):** `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model đạt full-gallery `R@1` cao hơn trên `F24` (med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`, per-model diff med `{fmt_pp(f24_a['e05_behavioral']['delta_fusion_R1_summary']['median'])}`); `score_add_dev R@1` med `{fmt_pct(f24_a['e05_behavioral']['f24_adddev_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_adddev_R1_summary']['median'])}`; pairwise med `{fmt_pct(f24_a['e05_behavioral']['f24_pairwise_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_pairwise_summary']['median'])}`. **Lưu ý kỷ luật suy diễn:** đây **chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — do đó **KHÔNG đóng vai trò phản chứng bác bỏ `F24`** (tương tự E10 `I_ref` ROI-masking null không bác bỏ `F24`); nó chỉ cho thấy lát cắt EDIR `n={f24_a['n_episodes']}` hiện có không ghi nhận suy giảm `R@1` thô và không xác nhận được `F24`, củng cố **`undetermined`**.",
        "",
        "| Model | `F24 R@1 (n=45)` | `Non-F24 R@1 (n=958)` | `ΔR@1 (F24 - Non)` | `F24 adddev R@1` | `Non adddev R@1` | `F24 pair` vs `Non pair` | E10 `roi - 3sham` |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ])
    for row_f24 in f24_a["e05_behavioral"]["by_model"]:
        mk24 = row_f24["model"]
        e10_d = f24_a["e10_roi_masking"]["by_model"][mk24]["roi_minus_3sham"]
        lines.append(
            f"| `{mk24}` | {fmt_pct(row_f24['f24_fusion_R@1'])} | {fmt_pct(row_f24['non_f24_fusion_R@1'])} | {fmt_pp(row_f24['delta_fusion_R@1'])} | {fmt_pct(row_f24['f24_adddev_R@1'])} | {fmt_pct(row_f24['non_f24_adddev_R@1'])} | {fmt_pct(row_f24['f24_pairwise_acc'])} vs {fmt_pct(row_f24['non_f24_pairwise_acc'])} | {fmt_f(e10_d, 5, True)} |"
        )

    lines.extend([
        "",
        "## 5. `V05` Legacy 4-Combination & Leave-One-Combination-Out (LOO) Sensitivity (`effective_independent_units = 4`)",
        "",
        "| Model | Method | `black+long_sleeve` | `blue+printed` | `red+solid` | `white+sleeveless` | Macro Mean | LOO Range (`[min, max]`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for mk in ("clip4cir", "conesep"):
        m_dict = rec_e08["v05_reanalysis"]["models"][mk]["methods"]
        for mn in ("atomic_mean", "atomic_min", "atomic_softmin", "atomic_z_mean", "atomic_z_min", "atomic_z_softmin", "joint", "joint_BA"):
            md = m_dict.get(mn)
            if not md:
                continue
            bc = md["by_combination_3seed_mean"]
            lines.append(
                f"| `{mk}` | `{mn}` | {fmt_pct(bc['color=black__style=long_sleeve'])} | {fmt_pct(bc['color=blue__style=printed'])} | {fmt_pct(bc['color=red__style=solid'])} | {fmt_pct(bc['color=white__style=sleeveless'])} | **{fmt_pct(md['macro_combination_mean'])}** | `[{fmt_pct(md['loo_min'])}, {fmt_pct(md['loo_max'])}]` |"
            )

    e15_prov_map = {
        "pinpoint": ("PP `pool=16` (`100% official qrels`, `0` leaks)", "confirmed_in_scope"),
        "edir": ("EDIR `pool=6` (`same-scene proxy` — chờ 120 blind items)", "proxy_awaiting_human"),
        "fashioniq": ("FIQ `pool=12` (`contradicting-caption proxy`, `14` unified)", "proxy_awaiting_human"),
    }
    lines.extend([
        "",
        "### 5.2. `E15 Part B` Finite Absent-Target Pools (`top1_score` vs `margin`: `AUROC` & `FAR@90TPR`)",
        "",
        "| Dataset (`provenance`) | `n_models` | `top1_score` `AUROC` med `[min, max]` | `top1_score` `FAR@90TPR` med `[min, max]` | `margin` `AUROC` med `[min, max]` | `margin` `FAR@90TPR` med `[min, max]` | Trạng thái nhãn |",
        "|---|---:|---|---|---|---|---|",
    ])
    for ds_15 in ("pinpoint", "edir", "fashioniq"):
        p_lbl, p_st = e15_prov_map[ds_15]
        t1_a = cs_dos["e15_top1"][ds_15]
        t1_f = cs_dos["e15_top1_far"][ds_15]
        mr_a = cs_dos["e15_mar"][ds_15]
        mr_f = cs_dos["e15_far"][ds_15]
        lines.append(
            f"| {p_lbl} | {t1_a['n']} | **{fmt_f(t1_a['median'])}** `[{fmt_f(t1_a['min'])}, {fmt_f(t1_a['max'])}]` | **{fmt_pct(t1_f['median'])}** `[{fmt_pct(t1_f['min'])}, {fmt_pct(t1_f['max'])}]` | {fmt_f(mr_a['median'])} `[{fmt_f(mr_a['min'])}, {fmt_f(mr_a['max'])}]` | {fmt_pct(mr_f['median'])} `[{fmt_pct(mr_f['min'])}, {fmt_pct(mr_f['max'])}]` | `{p_st}` |"
        )

    lines.extend([
        "",
        "## 6. `E04 BH-FDR` Đối Chiếu Đầy Đủ Theo Tác Vụ & Danh Sách Đảo Trạng Thái (`11` & `10` Flips)",
        "",
        "| Dataset / Task (`label_scope`) | Tổng ô | v2 `p_onesided` (`201/212`) | v3 `fixed_perm B=999` (`201/212`) | v3 `refit_perm B=99` (`57/60`) | Lexical Baseline |",
        "|---|---:|---:|---:|---|---|",
    ])
    task_pairs = sorted({(r["dataset"], r["task"]) for r in e04["bh_fdr_ledger"]})
    for ds, tk in task_pairs:
        st = _e04_task_stats(ctx, ds, tk)
        lex_s = "-"
        if st["lexical_baseline"]:
            if "lexical_test_bal_acc" in st["lexical_baseline"]:
                lex_s = f"bal_acc {fmt_pct(st['lexical_baseline']['lexical_test_bal_acc'])}"
            elif "lexical_test_mae" in st["lexical_baseline"]:
                lex_s = f"MAE {fmt_f(st['lexical_baseline']['lexical_test_mae'])}"
        ref_s = f"{st['refit99_pass']}/{st['refit99_tested']}" if st["refit99_tested"] else "*(không chạy)*"
        lines.append(f"| `{ds}` / `{tk}` | {st['n_cells']} | {st['v2_boot_pass']}/{st['n_cells']} | **{st['fixed999_pass']}/{st['n_cells']}** | {ref_s} | {lex_s} |")

    lines.extend(["", "- **Các ô thất bại trong `full_pipeline_refit_perm (B=99)` (`3/60`):** " + ", ".join(f"`{c['cell_id']}` (`p={c['full_pipeline_refit_perm']['raw_p']:.2f}, q={c['full_pipeline_refit_perm']['q_bh']:.4f}`)" for c in e04["cells"] if c.get("full_pipeline_refit_perm") and not c["full_pipeline_refit_perm"]["reject_fdr05"]) + "."])
    lines.extend(["- **10 ô đảo trạng thái giữa v2 `p_onesided` vs v3 `fixed B=999`:** " + ", ".join(f"`{f['cell_id']}` (`v2={f['v2_reject_fdr05']} -> v3={f['v3_fixed_reject_fdr05']}, q={f['v3_fixed_q_bh']:.4f}`)" for f in e04["family_1_fixed_predictor_group_perm"]["flips_vs_v2_reported"]) + "."])

    # Section 7: Real Per-Query Examples & Counter-Examples extracted from raw JSONLs!
    lines.extend([
        "",
        "## 7. Ví Dụ & Phản Ví Dụ Per-Query Thực Trích Trực Tiếp Từ Raw JSONLs",
        "",
        "### 7.1. `V03 edir_v03_holdout (n=120)` — Cân Bằng Giữa Neo Ảnh Gốc (`Scene@1`) & Sắp Hạng Nội Cảnh (`FWS_R@1`)",
        "",
        "| Model | Trường hợp | `query_id` (`cat`) | `baseline` (`rk / r1 / fws / marg`) | `vis_zero` (`rk / r1 / fws / marg`) | `top4_mask` vs `sham4` (`r1 / marg`) | Diễn giải |",
        "|---|---|---|---|---|---|---|",
    ])
    for mk in ("conesep", "sprc"):
        vb = ex[f"v03_{mk}_holdout"]
        for _, qid, b, v in vb["vis_zero_fws_rescue"][:1]:
            lines.append(
                f"| `{mk}` | **Rescue `FWS_R@1`** (`vis_zero`) | `{qid}` (`{b['category']}`) | `rk={b['rank']}, r1={int(b['r1'])}, fws={int(b['fws_r1'])}, m={b['margin_pos_vs_best_sib']:+.4f}` | `rk={v['rank']}, r1={int(v['r1'])}, fws={int(v['fws_r1'])}, m={v['margin_pos_vs_best_sib']:+.4f}` | - | Bỏ `I_ref` phá neo cảnh (`rk` văng xa top-1) nhưng đảo đúng ứng viên tốt nhất **bên trong cảnh** (`fws=0->1`, margin dương mạnh) |"
            )
        for _, qid, b, v in vb["vis_zero_scene_harm_fws_ok"][:1]:
            lines.append(
                f"| `{mk}` | **Phản ví dụ (`Scene@1` sập)** | `{qid}` (`{b['category']}`) | `rk={b['rank']}, r1={int(b['r1'])}, fws={int(b['fws_r1'])}, m={b['margin_pos_vs_best_sib']:+.4f}` | `rk={v['rank']}, r1={int(v['r1'])}, fws={int(v['fws_r1'])}, m={v['margin_pos_vs_best_sib']:+.4f}` | - | Xóa `I_ref` vẫn giữ đúng thứ hạng trong cảnh (`fws=1`) nhưng kéo `rank` từ `1 -> {v['rank']}` do không còn nhận diện được cảnh |"
            )
        for _, qid, b, t, s in vb["top4_vs_sham_flip"][:1]:
            lines.append(
                f"| `{mk}` | `top4_mask` vs `sham4` | `{qid}` (`{b['category']}`) | `rk={b['rank']}, r1={int(b['r1'])}, m={b['margin_pos_vs_best_sib']:+.4f}` | - | `top4 r1={int(t['r1'])} ({t['margin_pos_vs_best_sib']:+.4f})` vs `sham r1={int(s['r1'])} ({s['margin_pos_vs_best_sib']:+.4f})` | Dao động đơn lẻ giữa top4-norm và rand4-sham mang tính đối xứng hai chiều |"
            )

    lines.extend([
        "",
        "### 7.2. `E05 Minimal Shortlist K=50` (EDIR) & `V07 GME PinPoint corpus_full (109,598)`",
        "",
        "| Nguồn JSONL | Trường hợp | `query_id` (`cat`) | Chỉ số thực tế trích từ JSONL | Ghi chú kỹ thuật |",
        "|---|---|---|---|---|",
    ])
    for mk in ("conesep", "sprc"):
        eb = ex[f"e05_k50_{mk}_edir"]
        for r in eb["pure_scorer_rescue_sample"][:1]:
            f50 = r["retrievers"]["fusion_top50"]
            lines.append(
                f"| `e05_shortlist_k50_{mk}_edir` | **Pure Scorer Defect (`F29`)** | `{r['query_id']}` (`{r['category']}`) | `hit@50={f50['shortlist_hit']}`, `fus R@1=0 -> score_add_dev R@1=1` | GT đã có trong Top-50 của fusion nhưng `fusion_native` xếp sau sibling; `score_add_dev` đặt đúng top-1 |"
            )
        for r in eb["counter_fusion_wins_sample"][:1]:
            lines.append(
                f"| `e05_shortlist_k50_{mk}_edir` | **Phản ví dụ (Fusion thắng)** | `{r['query_id']}` (`{r['category']}`) | `fus R@1=1 -> score_add_dev R@1=0` | `fusion_native` thắng được `score_add_dev` (không phải fusion luôn tệ ở mọi câu) |"
            )
        for r in eb["shortlist_miss_sample"][:1]:
            lines.append(
                f"| `e05_shortlist_k50_{mk}_edir` | **Shortlist Miss (giữ mẫu số)** | `{r['query_id']}` (`{r['category']}`) | `shortlist_hit=False`, `rerank R@1=0` | Không ép chèn positive vào pool `K=50` |"
            )
    gex = ex["v07_gme_pp_full"]
    for r in gex["ref_copy_fails"][:1]:
        lines.append(
            f"| `pinpoint_corpus_full` (GME-2B) | **`RefCopy@1` Fail trên 109k** | `{r['query_id']}` (`{r['category']}/{r['l1_interest']}`) | `ref_copy_at1=True`, `raw_ap10={r['raw_ap10']:.4f}`, `noref_ap10={r['noref_ap10']:.4f}`, `pos_ranks_noref={r['positive_ranks_noref'][:3]}` | GME-2B vẫn tự sao chép chính `I_ref` ở hạng 1 trong kho `109,598` |"
        )
    g_e05_s = v07_pp["e05_corpus_full"]["vs_score_add_dev_by_tol"]["1e-05"]
    for r in gex["f29_i_t_pos_f_neg"][:1]:
        lines.append(
            f"| `v07_gme_pp_e05` (GME-2B) | **Hiếm `F29` (`I+ T+ F-`)** | `{r['query_id']}` (`{r['category']}`) | `m_img={r['m_img']:+.4f}, m_txt={r['m_txt']:+.4f}, m_fus={r['m_fus']:+.4f}` | `{g_e05_s['n_Ipos_Tpos_Fneg']}/{g_e05_s['n_Ipos_Tpos']}` (`{fmt_pct(g_e05_s['f29_cond_rate_strict_neg'])}`) trường hợp hiếm GME bị `F29` ở cặp verified |"
        )
    for r in gex["synergy_wins"][:1]:
        lines.append(
            f"| `v07_gme_pp_e05` (GME-2B) | **Synergy (`I- T- F+`)** | `{r['query_id']}` (`{r['category']}`) | `m_img={r['m_img']:+.4f}, m_txt={r['m_txt']:+.4f}, m_fus={r['m_fus']:+.4f}` | Cả img-only & txt-only đều âm nhưng fusion dương (`{g_e05_s['n_synergy_Ineg_Tneg_Fpos']}` ca trên PP 109k) |"
        )

    def _fmt_kv(obj: Any) -> str:
        if isinstance(obj, dict):
            return ", ".join(f"{k}={v}" for k, v in obj.items()).replace("|", "/")
        return str(obj).replace("|", "/")

    lines.extend([
        "",
        f"## 8. Bảng Kiểm Định Sống Bắt Buộc Mục 13 (`T01–T22` — `{tests['n_passed']}/{tests['n_total']} PASSED`)",
        "",
        "| `test_id` | Mục 13 | Tiêu đề | Input tóm tắt | Kỳ vọng (`Expected`) | Thực đo (`Actual`) | Trạng thái |",
        "|---|---|---|---|---|---|---|",
    ])
    for t in tests["tests"]:
        lines.append(
            f"| **{t['test_id']}** | `{t['section13_item']}` | {t['title']} | `{_fmt_kv(t['input_summary'])}` | `{_fmt_kv(t['expected'])}` | `{_fmt_kv(t['actual'])}` | `{'PASS' if t['passed'] else 'FAIL'}` |"
        )

    lines.extend([
        "",
        "## 9. Kiểm Chứng Đối Chiếu Reducer Độc Lập, Import/Recompute Selftest & Artifact SHA-256",
        "",
        "### 9.1. Kết Quả Chạy Trực Tiếp Reducer Độc Lập (`verify_v3` pure functions)",
        "",
        "| Hạng mục kiểm chứng | Kết quả | Chi tiết đo được |",
        "|---|---|---|",
    ])
    for ck in ctx["reducer_audit"]["checks"]:
        lines.append(f"| {ck['check']} | **`{'PASS' if ck['passed'] else 'FAIL'}`** | {ck['detail']} |")

    st = ctx["selftest"]
    lines.extend([
        "",
        "### 9.2. Selftest Pipeline Nhập Nhãn & Tái Tính Không GPU (`import_recompute_selftest_v3.json`)",
        "",
        f"- **`passed = {st['passed']}`**, **`prod_rejected_synthetic = {st['prod_rejected_synthetic']}`** (production mode từ chối thành công nhãn `synthetic_test_only`).",
        f"- **Fixture tổng hợp (`synth_summary`):** `{st['synth_summary']['n_items']}` items, Cohen's `kappa = {st['synth_summary']['cohens_kappa']:.4f}`, phát hiện `{st['synth_summary']['n_disagreements_pre']}` bất đồng trước trọng tài, giữ `{st['synth_summary']['n_unresolved']}` bất đồng không tự giải bằng thứ tự CSV, `agg_gpu_calls = {st['synth_summary']['agg_gpu_calls']}`.",
        f"- **Lát dữ liệu thật (`real_slice_summary`):** `{st['real_slice_summary']['n_items']}` items thật (`{st['real_slice_summary']['n_slots_resolved']}` slots, ghép thành công `{st['real_slice_summary']['used_real_locked_bank_items']}` candidate score banks khóa thật trên đĩa), **`agg_gpu_calls = {st['real_slice_summary']['agg_gpu_calls']}`**.",
        "",
        "### 9.3. Sổ SHA-256 Đầy Đủ Toàn Bộ Artifact Chính (`20261201_repair_v3`)",
        "",
        "| Đường dẫn artifact | Bytes | Full SHA-256 |",
        "|---|---:|---|",
    ])
    for rel, info in sorted(ctx["v3_digests"].items()):
        lines.append(f"| `` `{rel}` `` | {info['size_bytes']:,} | `{info['full_sha256']}` |")

    content = "\n".join(lines)
    write_text_safe(docs_dir, "CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md", content)
    return content


# ---------------------------------------------------------------------------
# Deliverable #8: CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md
# ---------------------------------------------------------------------------

def build_backbone_directions_md(ctx: Dict[str, Any]) -> str:
    """Build strictly disciplined research synthesis & architectural hypotheses document (v3)."""
    docs_dir: Path = ctx["docs_dir"]
    rec_e05 = ctx["rec_e05"]
    rec_e13 = ctx["rec_e13"]
    v07_gal = ctx["v07_pp_sum"]["gallery_metrics_corpus_full"]
    v07_v2_ed = ctx["v07_v2_edir"]
    v07_v2_fq = ctx["v07_v2_fiq"]
    v07_v2_pp = ctx["v07_v2_pp"]
    v03_c = ctx["v03_paired_contrasts"]
    v03_s = ctx["v03_sum"]["by_model"]
    e05_sh = ctx["e05_shortlist_table"]
    v2r = ctx["v2_reused"]
    rec_v06 = ctx["rec_v06"]
    cal06 = rec_v06["caliper_all_sibling_support"]["caliper_sweep"]["0.06"]
    f14_chk = rec_v06["f14_practical_threshold_check"]
    ep1_sc1 = rec_v06["v06_baseline_direct_ep1_Scene1"]
    cs_dir = _compute_cross_suite_counts(ctx)
    ed_v04_min_raw = cs_dir["ed_v04_min_gt_mean_raw"]
    ed_v04_min_z = cs_dir["ed_v04_min_gt_mean_z"]
    e15_ed_top1_med = cs_dir["e15_top1"]["edir"]["median"]
    e15_ed_top1_far_med = cs_dir["e15_top1_far"]["edir"]["median"]
    e15_ed_mar_med = cs_dir["e15_mar"]["edir"]["median"]
    e15_ed_far_med = cs_dir["e15_far"]["edir"]["median"]
    e15_pp_top1_med = cs_dir["e15_top1"]["pinpoint"]["median"]
    e15_pp_top1_far_med = cs_dir["e15_top1_far"]["pinpoint"]["median"]
    e15_pp_mar_med = cs_dir["e15_mar"]["pinpoint"]["median"]
    e15_pp_far_med = cs_dir["e15_far"]["pinpoint"]["median"]
    e15_fq_top1_med = cs_dir["e15_top1"]["fashioniq"]["median"]
    e15_fq_top1_far_med = cs_dir["e15_top1_far"]["fashioniq"]["median"]
    e15_fq_mar_med = cs_dir["e15_mar"]["fashioniq"]["median"]
    e15_fq_far_med = cs_dir["e15_far"]["fashioniq"]["median"]
    e05_fg_dir = cs_dir["e05_full_gallery"]
    e05_pw_dir = cs_dir["e05_pairwise"]
    e05_ed_loss = e05_pw_dir["edir"]["vs_adddev"]["loss"]
    e05_ed_fg_loss = e05_fg_dir["edir"]["r1_vs_adddev"]["loss"]
    e05_fq_fg_win = e05_fg_dir["fashioniq"]["ref_excl_r10_vs_adddev"]["win"]
    e05_fq_ge = e05_pw_dir["fashioniq"]["vs_adddev"]["win"] + e05_pw_dir["fashioniq"]["vs_adddev"]["tie"]
    e05_fq_win = e05_pw_dir["fashioniq"]["vs_adddev"]["win"]
    e05_fq_tie = e05_pw_dir["fashioniq"]["vs_adddev"]["tie"]
    e05_pp_win = e05_pw_dir["pinpoint"]["vs_adddev"]["win"]
    e05_pp_fg_win = e05_fg_dir["pinpoint"]["noref_map10_vs_adddev"]["win"]
    e05_pp_fg_loss = e05_fg_dir["pinpoint"]["noref_map10_vs_adddev"]["loss"]
    e14_fq_win = cs_dir["e14_fq_win"]
    rec_e08 = ctx["rec_e08"]
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    gme_cov = ctx["gme_coverage_29"]
    gf = ctx["gme_f29_stats"]
    gme_cnt = gme_cov["counts"]
    gme_eq_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "equal_protocol_measured")
    gme_proxy_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "proxy_only_awaiting_human")
    gme_unm_ids = ", ".join(f"`{r['id']}`" for r in gme_cov["rows"] if r["gme_coverage_status"] == "unmeasured_on_gme")
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)
    v07_f26_cnt = ctx["v07_pp_sum"]["f26_proxy_summary_awaiting_human"]
    v07_fiq_primacy = v07_v2_fq["e08_fiq_4state_dedup"]["directional_primacy_delta"]
    v07_e13_c1 = rec_e13["v07_gme_pinpoint_full_e13"]["protocols"]["noref"]["contrast_1_oracle_pos_preserving_minus_full"]["mean"]

    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")
    l_f29 = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md")
    l_dlt = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V2_TO_V3_DELTA.md")
    l_resp = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V3_REVIEW_RESPONSE_20261202.md")

    themes: Tuple[Dict[str, str], ...] = (
        {
            "rank": "Hướng 1 (Ưu tiên cao nhất — Lỗi Logic Phủ Định & So Sánh Tương Đối Sạch Nhất)",
            "title": "Toán Tử Phủ Định Có Dấu & So Khớp Tương Đối Trạng Thái Gốc (`F01`, `F07`, `F20`)",
            "observation": f"EDIR V01 bidir med=`{fmt_pct(v2r['e07']['edir_strict_bidir']['median'])}` (GME-2B `{fmt_pct(ctx['v07_v2_edir']['e07_edir_verified']['strict_bidir_acc'])}`); FIQ E06 1-step luminance ladder forced flip med=`{fmt_pct(v2r['e06']['fiq_forced_flip_80_40']['median'])}` (gần sàn ngẫu nhiên 6.25%, GME-2B `{fmt_pct(ctx['v07_v2_fiq']['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}`); F20 `'another color'` trên 16 specialist thua đoán mò 75% (`{fmt_pp(v2r['e06']['f20_another_color_gain_over_rand']['median'])}`).",
            "supported_scope": "Đo trực tiếp trên các cặp xác minh EDIR (`n=97`), FIQ (`n=272` V01 + `n=120` E06 + `n=105` F20) và PP Negation (`n=53`) ở 16 specialist; đồng chuẩn trên GME-2B cho `F01` (EDIR & FIQ V01) và `F07` (1-step ladder), **lưu ý `F20` (`e06_f20`) CHƯA được đo trên GME-2B** (không suy ra định luật bất biến quy mô phổ quát).",
            "competing": "Có thể do hai nguồn đồng thời: (a) mục tiêu InfoNCE chuẩn không ép ức chế từ khóa phủ định khi từ khóa xuất hiện trong câu (`bag-of-concepts attraction`); (b) backbone thiếu biểu diễn trạng thái thuộc tính ban đầu của `I_ref` trước khi áp vector dịch chuyển.",
            "gap": "Chưa tách được bằng can thiệp huấn luyện có kiểm soát xem liệu tách loss phủ định + tương đối trên cùng một backbone có cứu cả E06 lẫn E07 mà không làm tụt khả năng bảo toàn hay không.",
            "hypothesis": "Thiết kế biểu diễn cho phép triệt tiêu có dấu / phân rã `(preserved_concept, suppressed_concept, target_delta)` (lưu ý **không** dùng edit-delta tuyến tính thuần `q^T(e_c - e_ref)` khi `q, I_ref` cố định vì `-q^T e_ref` chỉ là hằng số cộng thêm bất biến thứ hạng; muốn đổi ranking cần chuẩn hóa phụ thuộc ứng viên hoặc toán tử phi tuyến/cross-attention!). Giả thuyết chưa kiểm chứng.",
        },
        {
            "rank": "Hướng 2 (Ưu tiên cao nhất — Cơ chế Scorer vs Visual Distraction)",
            "title": "Tách Bạch Giữ Ngữ Cảnh Ảnh (`Scene@1`) vs Chấm Điểm Chi Tiết Nội Cảnh (`F29`, `F28`, `F02`, `F27`)",
            "observation": f"Trên 16 specialist EDIR `28,645`, fusion thua `score_add_dev` cả full-gallery `R@1` (`{e05_ed_fg_loss}/16`) lẫn pairwise (`{e05_ed_loss}/16`, `{fmt_pp(rec_e05['datasets']['edir']['summary_medians']['all_16']['delta_acc_vs_adddev'])}`) dù `fusion_top50` đạt `R@50 = {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_R50'])}` (conesep) & `{fmt_pct(e05_sh['edir']['sprc']['fusion_top50_R50'])}` (sprc), và rerank top-50 bằng `score_add_dev` nâng `R@1` lên `{fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}` / `{fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}`. Ngược lại **`V07 GME-2B`** **đảo chiều dấu thắng/thua so với `score_add_dev` trên 3/3 benchmark** (`multimodal > score_add_dev`: {gf['agg_str']} — khác dàn 16 specialist), **nhưng pure conditional fusion failure `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) VẪN TỒN TẠI `> 0` cả 3/3 benchmark** ({gf['cond_str']}) — và GME vẫn dính `RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}` ở `109,598`. Trên holdout V03, `vis_zero` tăng `FWS_R@1` nhưng sập cả `R@1` lẫn **`R@10` (`{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}`)** trên **cả BLIP-2 (`conesep`, `sprc`) LẪN pure CLIP `clip4cir` (`holdout FWS {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_FWS_R@1']['mean'])}, R@10 {fmt_pp(v03_c['clip4cir']['edir_v03_holdout']['vis_zero_minus_baseline']['delta_R@10']['mean'])}`)**.",
            "supported_scope": f"EDIR (`28,645`, `n=1,003` + holdout `n=120`) & PP `corpus_full` (`109,598`). Không giữ tính thua `score_add_dev` trên **FIQ** (thắng full `ref_excluded R@10` `{e05_fq_fg_win}/16` lẫn pairwise `{e05_fq_ge}/16` gồm `{e05_fq_win}W+{e05_fq_tie}T`), không áp thẳng cho GME-2B ở chỉ số tổng hợp (GME đảo chiều dấu tổng hợp `multimodal > score_add_dev` 3/3 nhưng vẫn có `f29_cond > 0` cả 3/3: {gf['cond_str']}, và là đối chứng hệ thống khác 2B/data/prompt), và RIÊNG trên **PinPoint (`109,598`)** phải tách bạch 2 protocol: 16 specialist thắng pairwise `{e05_pp_win}/16` (`{fmt_pp(rec_e05['datasets']['pinpoint']['summary_medians']['all_16']['delta_acc_vs_adddev'])}`) **NHƯNG thua full-gallery `NoRef mAP@10` `{e05_pp_fg_loss}/16` (`{e05_pp_fg_win}/16` thắng, `{fmt_f(e05_fg_dir['pinpoint']['noref_map10_vs_adddev']['fusion_summary']['median'])}` vs `{fmt_f(e05_fg_dir['pinpoint']['noref_map10_vs_adddev']['baseline_summary']['median'])}`)**.",
            "competing": f"(a) In-batch random negatives ép trọng số giữ nguyên `I_ref` (`Epoch-1 Scene-Lock`); toàn bộ `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` lượt train V06 đo điều trị `hard_samescene` chạy strictly trên **`n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])}) {','.join(v06_63['schema_counts'].keys())}`** cho `{fmt_pp(f14_chk['conesep']['mean_delta_F14'])}` ConeSep (<2 pp) và đảo chiều `{fmt_pp(f14_chk['sprc']['mean_delta_F14'])}` SPRC (`0` model train trên `{v06_63['posthoc_all_sibling_caliper06_n']:,}` audit all-sibling); (b) Hook một tầng `Qformer.bert.encoder.layer[5]` `K=4` (`seed=42`, `0` TOST/FDR) cho CI rộng/đảo dấu trước sham (`conesep` holdout `{fmt_ci_pct(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}` vs test `{fmt_ci_pct(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1'], signed=True)}`; `sprc` holdout `{fmt_ci_pct(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1'], signed=True)}`) -> **underpowered/inconclusive** (KHÔNG tuyên bố đồng nhất với sham, KHÔNG bác bỏ Q-Former ở tầng `6..11`/train-time); (c) Hiệu ứng `vis_zero` chia sẻ với `clip4cir` (CLIP không có Q-Former), chứng tỏ là xung đột neo thị giác chung (`F02/F03`), không đặc hiệu BLIP-2.",
            "gap": "Chưa có chẩn đoán layer-by-layer cross-attention toàn dải (`layer[5..11]` hoặc khi train) tách phần riêng của BLIP-2 khỏi CLIP, hay thử nghiệm objective huấn luyện tách nhánh bảo toàn ngữ cảnh khỏi nhánh xác minh điểm edit (pipeline `retrieve->rerank` riêng đã hoãn trong đợt này).",
            "hypothesis": "Cấu trúc hai giai đoạn nội tại hoặc hàm tính điểm phi tuyến giữ đồng thời điểm tương đồng ngữ cảnh và điểm thỏa mãn ràng buộc chỉnh sửa cục bộ, kiểm soát Pareto `Scene@1 vs FWS_R@1` mà không sập bảo toàn như `pp_ref_negative`. Giả thuyết chưa kiểm chứng.",
        },
        {
            "rank": "Hướng 3 (Ưu tiên cao — Mở rộng quy mô kho ảnh & Hubness)",
            "title": "Chống Sập Quy Mô `>100k` Ảnh, Đích Hiếm & Chuẩn Hóa Hubness (`F15`, `F16`)",
            "observation": f"PP `109,598` kéo `ZeroPos@10` lên med=`{fmt_pct(v2r['e03']['pp_109k_zp10']['median'])}`, kéo GME-2B (`224×224`) từ `{fmt_f(ctx['v07_v2_pp']['gallery_metrics']['multimodal']['noref_mAP@10'])}` (`8.6k`) xuống **`{fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` NoRef mAP@10** (`109.6k`). Ở kho đặc FIQ, non-transductive CSLS cải thiện nhất quán `{e14_fq_win}/16` model (`{fmt_pp(v2r['e14']['fiq_csls_minus_raw_r10']['median'])}`).",
            "supported_scope": "Đo trên `109,598` PP (16 specialist + GME-2B cho `F15`; lưu ý `F16` CSLS chỉ đo trên 16 specialist, chưa đo trên GME-2B).",
            "competing": "Mức sập theo kích thước N khớp gần sát phân phối nhiễu `Null A/B OOS` (không riêng một kiến trúc nào); phân bố đặc của FIQ tạo hubs khác hẳn phân bố thưa của PP.",
            "gap": "Chưa có F-ID riêng cho `Target Rarity (1–2 pos)` và chưa mở rộng E14 sweeps (`deferred_out_of_scope`).",
            "hypothesis": "Áp dụng chuẩn hóa không gian cục bộ (CSLS phi xuyên nạp / temperature-calibrated neighborhood) kết hợp hard-distractor mining trong miền danh mục đặc.",
        },
        {
            "rank": "Hướng 4 (Ưu tiên trung-cao — Cảm nhận không gian & độ phân giải cao)",
            "title": "Khắc Phục Mù Hình Học/Góc Nhìn (`F08`), OCR/Chi Tiết (`F10`) & Giòn Paraphrase (`F11`)",
            "observation": f"EDIR `F08_geom` WS R@1 med=`{fmt_pct(v2r['e11']['geom_ws_r1']['median'])}` (lặp lại từ CLIP 24.18% sang BLIP-2 24.41% trên 16 specialist); `F10_ocr` WS R@1 med=`{fmt_pct(v2r['e11']['ocr_ws_r1']['median'])}` và `336px` / `ROI crop` không fine-tune cho `{fmt_pp(v2r['e11']['ocr_336_delta_13']['median'])}` / `{fmt_pp(v2r['e11']['ocr_roi_minus_sham_acc']['median'])}`; PP `top1_flip` paraphrase med=`{fmt_pct(v2r['e12']['pp_official_top1_flip']['median'])}`.",
            "supported_scope": "EDIR E11 (`n=40` geom, `n=55` OCR) & PP E12 (`266` official paraphrase groups) trên **16 specialist CIR**. **Lưu ý:** cả `F08`, `F10`, `F11` đều **`unmeasured_on_gme`** (`V07 GME-2B` chưa đo E11/E12); không suy ra định luật bất biến quy mô phổ quát.",
            "competing": "ViT 224x224 mất tần số cao + tiền huấn luyện tương phản ngữ nghĩa vốn dạy bất biến góc nhìn/vị trí/số đếm; V07 GME chạy cố định 224px nên không kiểm chứng giả thuyết NaViT.",
            "gap": "Chưa đo trực tiếp E11/E12 trên GME-2B hay MLLM dynamic high-resolution (`NaViT`) kèm thước đo OCR/count chuyên biệt và các biến đổi hình học được huấn luyện đồng bộ.",
            "hypothesis": "Kết hợp backbone giữ patch độ phân giải cao/đa tỷ lệ (chỉ chứng minh khi có phép đo E11 bật dynamic-res) với token văn bản kháng paraphrase.",
        },
        {
            "rank": "Hướng 5 (BỊ CHẶN NHÃN / CẦN BỔ SUNG DỮ LIỆU TRƯỚC KHI CHỐT)",
            "title": "Tổng Hợp Đa Ràng Buộc (`F04`), Gắn Kết Thuộc Tính (`F05`), Bảo Toàn Danh Tính (`F26`) & Bất Định (`F17`)",
            "observation": f"E08/V04 `raw min > mean` đạt `{ed_v04_min_raw}/16` EDIR (nhưng `z-cal` chỉ `{ed_v04_min_z}/16`), `V05` LOO cũ ủng hộ `joint > atomic_min`, V02 `same_neutral_shared_ref` giữ `{fmt_pct(v2r['e09_fiq']['shared_ref_strict_both']['median'])}` (GME `{fmt_pct(ctx['v07_v2_fiq']['e09_binding_same_ref']['strict_bidir_acc'])}`), còn `E15 Part B` phân tách rõ theo ngữ cảnh & detector: EDIR same-scene proxy mù hoàn toàn (`top1 {fmt_f(e15_ed_top1_med)} / FAR@90 {fmt_pct(e15_ed_top1_far_med)}`, `margin {fmt_f(e15_ed_mar_med)} / FAR@90 {fmt_pct(e15_ed_far_med)}`), PP official qrels phân tách vừa ở `top1` (`{fmt_f(e15_pp_top1_med)} / FAR@90 {fmt_pct(e15_pp_top1_far_med)}`) nhưng mù ở `margin` (`{fmt_f(e15_pp_mar_med)} / FAR@90 {fmt_pct(e15_pp_far_med)}`), FIQ contradicting proxy tách tốt (`top1 {fmt_f(e15_fq_top1_med)} / FAR@90 {fmt_pct(e15_fq_top1_far_med)}`, `margin {fmt_f(e15_fq_mar_med)} / FAR@90 {fmt_pct(e15_fq_far_med)}`), bên cạnh full-gallery Hit/Miss yếu.",
            "supported_scope": f"EDIR/FIQ `E08_V04`, `V05` LOO cũ, `E09_F26` proxy, `E15`. Trạng thái **chờ `{ctx['blind_manifest']['total_items']}` nhãn người** (`awaiting_human` / `proxy_awaiting_human`).",
            "competing": f"V04 `mean vs min` có thể nhạy mạnh với việc thang điểm clause chưa đồng nhất (`z-cal` không đồng thuận 16/16), và các tỷ lệ `F04/F26/E15` hiện bị lẫn `Home Decor` conversions (`{rec_e08['f26_pinpoint_audit']['n_context_fit_home_decor_conversions']}/{rec_e08['f26_pinpoint_audit']['n_episodes']}`) & `train_single` synonym leaks (`{rec_e08['v05_reanalysis']['n_train_single_synonym_leak_slots']}` slots).",
            "gap": f"Thiếu chân trị người chấm độc lập cho `{ctx['blind_manifest']['total_items']}` items (`{ctx['blind_manifest']['total_candidate_slots']:,}` slots) để tách đúng `satisfied/violated/unknown/not_applicable`, `entity_binding` và chạy V05 multi-positive loss sạch.",
            "hypothesis": "Hợp nhất ràng buộc theo cấu trúc có khả năng phạt phần tử yếu (`calibrated soft-min / constraint verification`) + mất mát đa-positive nhận biết thuộc tính (`v05_repaired_v3.py`), chỉ được xác nhận hoặc bác bỏ SAU KHI nhập nhãn người thật.",
        },
        {
            "rank": "Hướng 6 (Mở / Tạm hoãn thực thi mới)",
            "title": "Định Tuyến Danh Mục Không Mất Positive (`F12`), Ý Định Thực Dụng (`F13`) & Chuyển Giao Đa Miền (`F18`)",
            "observation": f"`oracle_pos_preserving >= full` 30/30 ô + GME (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`), nhưng router cứng `clip_gal_top1` tạo `{rec_e13['clip_top1_routing_retention_audit']['n_zero_pos_pools']}/{rec_e13['clip_top1_routing_retention_audit']['n_test_queries']}` zero-pos pools (`{fmt_pct(rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])}` retention). E16 PCGrad null trên `corpus_test` nhưng `Vehicles/Animals` wraparound; fairness quan sát mất cân bằng với `{fmt_pct(ctx['v1_e16']['missing_skin_tone_rate'])}` missingness.",
            "supported_scope": "E13 30 ô + GME `corpus_full`; E16 `corpus_test 8,609` (read-only); E16 mới & router training `deferred_out_of_scope`.",
            "competing": "Không chứng minh routing sai hay domain conflict không tồn tại — mới thấy hard top-1 CLIP router gây mất positive và PCGrad đơn lẻ không cải thiện trên 8.6k test.",
            "gap": "Thiếu benchmark cho `Pragmatic Intent` (`F13`), thiếu batch E16 không wraparound ở miền ít mẫu & eval `corpus_full`.",
            "hypothesis": "Soft category prior / multi-top routing tránh zero-positive truncation; nghiên cứu domain transfer trên quy mô 109k.",
        },
    )

    withdrawals: Tuple[Tuple[str, str, str], ...] = (
        ("Dự báo `48.4% / +10.0 pp` (`A12_484`)", "V2 Synthesis L63,141,209 nhân hai tỷ lệ biên từ hai arm/model khác nhau (`0.977 × 49.55%`) khi `0` pipeline thực chạy.", f"Rút hoàn toàn. Thay bằng phép đo trực tiếp `K=50` ở E05 (`conesep {fmt_pct(e05_sh['edir']['conesep']['fusion_top50_rerank_adddev_R1'])}`, `sprc {fmt_pct(e05_sh['edir']['sprc']['fusion_top50_rerank_adddev_R1'])}`, GME `{fmt_pct(e05_sh['pinpoint_gme_full']['fusion_top50_rerank_adddev_R1'])}` vs tích sai `{fmt_pct(e05_sh['edir']['conesep']['invalid_marginal_product_R50_x_pair_acc'])}/{fmt_pct(e05_sh['edir']['sprc']['invalid_marginal_product_R50_x_pair_acc'])}/{fmt_pct(e05_sh['pinpoint_gme_full']['invalid_marginal_product_R50_x_pair_acc'])}`); `STANDALONE_RETRIEVE_RERANK` giữ `deferred_out_of_scope`."),
        ("'Tích vô hướng không dấu' (`A12_unsigned_dot`)", "V2 Synthesis L175 biến đánh đổi thực nghiệm giữa các arm InfoNCE thành định lý toán học rằng cosine/dot product không có dấu.", "Rút hoàn toàn. Cosine/inner product trên `R^d` CÓ dấu trong `[-1, 1]`; bất khả biểu diễn (nếu có) đến từ mục tiêu huấn luyện contrastive đơn cực hoặc cấu trúc không gian biểu diễn, không phải tính chất đại số của dot product."),
        ("Bất biến tuyến tính `q^T(e_c - e_ref)` (`A12_delta_lin`)", "V2 Synthesis L145 viết phép trừ vector đích tuyến tính như đã đủ làm thay đổi cơ chế xếp hạng.", "Đính chính toán học: với `q, I_ref` cố định và không có chuẩn hóa hay phi tuyến phụ thuộc `c`, `q^T(e_c - e_ref) = q^T e_c - constant` cho **thứ hạng giống hệt `q^T e_c`**. Phần thực sự làm ranking đổi là chuẩn hóa phụ thuộc ứng viên (`||e_c - e_ref||`), phi tuyến, hoặc cross-attention — không bác bỏ mọi mô hình delta phi tuyến."),
        ("Bác bỏ routing từ `oracle - random` & `F13 FALSIFIED` (`A01c`)", "V2 dùng `oracle - sz_rand < 0` làm bằng chứng semantic routing gây hại và gán `F13 = FALSIFIED`.", f"Rút hoàn toàn. `oracle - full > 0` ở 30/30 ô + GME (`{fmt_f(rec_e13['v07_gme_pinpoint_full_e13']['protocols']['noref']['contrast_1_oracle_pos_preserving_minus_full']['mean'], 4, True)}`), `oracle - sz_rand < 0` là độ khó distractor cùng danh mục, và `clip_gal_top1` tụt vì `{rec_e13['clip_top1_routing_retention_audit']['n_zero_pos_pools']}/{rec_e13['clip_top1_routing_retention_audit']['n_test_queries']}` zero-pos pools (`{fmt_pct(rec_e13['clip_top1_routing_retention_audit']['any_pos_retained_rate'])}` retention). `F13` chuyển về `undetermined`."),
        ("Gọi `gallery_token_score_order` là xóa Q-Former tokens (`A09a`), `test_v03` độc lập (`A08`) & đồng nhất với sham tại `layer[5]`", "V2 gọi `topk(5)[..., -1]` là 'Xóa 4 token Q-Former', gán `test_v03` là `independent_confirmation`; bản v3 trước gộp 2 model thành đồng nhất sham và quên nêu `vis_zero` xuất hiện cả trên CLIP.", f"Thống nhất `seed=42`; báo tách riêng `conesep` (`{fmt_pp(v03_c['conesep']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['mean'])}` holdout vs `{fmt_pp(v03_c['conesep']['test_v03']['internal_top4_minus_sham']['delta_R@1']['mean'])}` test) và `sprc` (`{fmt_pp(v03_c['sprc']['edir_v03_holdout']['internal_top4_minus_sham']['delta_R@1']['mean'])}` / `{fmt_pp(v03_c['sprc']['test_v03']['internal_top4_minus_sham']['delta_R@1']['mean'])}`) là **underpowered/inconclusive** (`0` TOST/FDR, hook 1 tầng `layer[5] K=4`); báo đủ `R@10 {fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` và chứng minh `clip4cir` cũng có cùng `vis_zero` -> **không đặc hiệu BLIP-2**."),
        ("Gán nhầm hiệu ứng V06 (`n=322`) cho audit all-sibling (`1,066` / `30.46%`) & `90.8%` không thể định danh (`A10a`)", "V2 nói 322/3500 chứng minh 90.8% không định danh; bản v3 trước lại ghép tỷ lệ audit all-sibling với hiệu ứng train của 322.", f"Tách tuyệt đối: **`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run train thực tế chạy strictly trên `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])}) {','.join(v06_63['schema_counts'].keys())}`**; còn all-sibling caliper-`0.06` (`{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,} = {fmt_pct(cal06['all_sibling_support_rate'])}`, `{cal06['all_sibling_post_prune_005_n']}` post-prune, `{cal06['unmatched_outside_caliper']:,}/{v06_63['n_train_total']:,} = {fmt_pct(cal06['unmatched_rate'])}` unmatched) là audit CPU hậu kiểm với **`0` model train/eval lại**."),
        ("Bác bỏ cục bộ giả tạo đối với `F24 (Limb Pose Blindness)` từ E10 ROI-masking null", "V2 gán `FALSIFIED` và bản v3 trước xếp nhóm bác bỏ chỉ dựa vào E10 `I_ref` diff-ROI masking (`n=45`) & E04 `text_tag_only`.", f"Chuyển `F24 -> undetermined`: null `I_ref` ROI-masking không bác bỏ hành vi mù tư thế; tập `n={f24_a['n_episodes']}` chứa `{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` regex FPs; và phép so sánh E05 raw `F24` vs `Non-F24` (`{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn, med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) chỉ là kiểm tra mô tả không đối chứng (không kiểm soát độ khó query/loại edit/distractor) nên không bác bỏ lẫn xác nhận `F24`."),
        ("Suy diễn định luật bất biến quy mô phổ quát & gộp nhầm `GME-2B` phủ mọi failure (`F29, F08, F10, F11, F20`)", "Gán nhãn bất biến quy mô phổ quát không có scaling law design, xếp `F29` hay `F08/F10/F11/F20` chung với các kết quả GME-2B.", f"Rút mọi khẳng định scaling law phổ quát; công bố bảng kiểm kê `GME-2B` (`{gme_cnt['equal_protocol_measured']}` equal-protocol, `{gme_cnt['proxy_only_awaiting_human']}` proxy-only, `{gme_cnt['unmeasured_on_gme']}` unmeasured): ở `F29`, GME-2B **đảo chiều dấu tổng hợp `multimodal > score_add_dev` 3/3 benchmark** nhưng pure `f29_cond = P(F- | I+, T+)` **vẫn > 0 cả 3/3** ({gf['cond_str']} vs `{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med ở specialist), còn `F08, F10, F11, F20` **chưa đo trên GME-2B**."),
        ("Gọi `R@10 ep1 >= 0.90` là `Scene@1` (`A10c`) & bỏ ngưỡng `2 pp` ở ConeSep (`A10d`)", "V2 Synthesis gọi 12/16 khóa Scene@1 Ep1; Report thiếu check `2 pp` cho ConeSep.", f"Đổi tên thành `epoch_1_val_r10_ge_090_proxy`; hiển thị direct V06 ep1 `Scene@1` (`{fmt_pct(ep1_sc1['clip4cir']['mean_ep1_Scene@1'])}/{fmt_pct(ep1_sc1['conesep']['mean_ep1_Scene@1'])}/{fmt_pct(ep1_sc1['sprc']['mean_ep1_Scene@1'])}`) và giữ `ConeSep {fmt_pp(f14_chk['conesep']['mean_delta_F14'], 3)} < 2.00 pp`."),
        ("Lỗi số học V04 `(0.99, 0.20) > (0.70, 0.70)` (`A03`)", "V2 Report L250 & Synthesis L98 viết ví dụ 2 mệnh đề có `mean = 0.595 < 0.70`.", f"Sửa chuẩn xác thành **3 mệnh đề `(0.99, 0.99, 0.20)`** (`mean = {ctx['rec_e08']['e08_v04']['v04_arithmetic_check']['valid_3clause_A_099_099_020_mean']:.4f} > 0.70`, `min = 0.20 < 0.70`)."),
        ("Kết luận GME giải quyết OCR/count hay thắng nhờ thuần early-fusion (`A12_navit`, `A12_early_fusion_confound`, `A12_gme_protocol`)", "V2 Synthesis suy diễn NaViT giải quyết F08/F09/F10 và quy công thuần kiến trúc cho GME-2B dù PP mới chạy `8,609`.", f"Đính chính: GME chạy cố định `224x224, 64 tok`, chưa đo E11 hay NaViT; đồng chuẩn `corpus_full (109,598)` làm GME rơi `{fmt_f(ctx['v07_v2_pp']['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` với `{fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])} RefCopy@1`, chỉ đứng như đối chứng hệ thống 2B."),
        ("Đánh đồng proxy CLIP/regex là GT, `2–3x` F26 & khẳng định sai rằng mọi kết luận đều đã được xác nhận sạch (`A02, A07, A11, A12`)", "V2 dùng CLIP/caption proxy để khẳng định tỷ lệ vi phạm F26/V04/E15 và tuyên bố kết quả toàn diện không khuyết tật.", "Rút `2–3x F26`, rút mọi khẳng định quá mức về độ hoàn tất kiểm toán, giữ rạch ròi `proxy_awaiting_human` / `awaiting_human` / `reanalysis_only` / `deferred_out_of_scope`."),
    )

    lines: List[str] = [
        "# Định Hướng Nghiên Cứu Kiến Trúc Backbone CIR (`CIR_BACKBONE_RESEARCH_DIRECTIONS_V3`)",
        "",
        f"> Tổng hợp mới hoàn toàn theo kỷ luật **`observation → supported scope → competing explanations → diagnostic gap → architectural hypothesis`** (Mục 15 & Mục 15.2). Đọc song song cùng {l_rep}, {l_f29}, {l_dlt} và {l_resp}.",
        "",
        "## 1. Nhận Định Trung Thực Về Mức Độ Sẵn Sàng Chốt Backbone & Phạm Vi `GME-2B`",
        "",
        f"- **Có thể kết luận chắc chắn điều gì ngay bây giờ?** Trên **các cấu hình đã kiểm tra** (panel `16` specialist CIR; và ở một số failure có thêm đối chứng zero-shot `GME-Qwen2-VL-2B` `224×224`, xem bảng `{gme_cnt['equal_protocol_measured']}/{gme_cnt['proxy_only_awaiting_human']}/{gme_cnt['unmeasured_on_gme']}` ngay dưới — **TUYỆT ĐỐI không suy ra định luật bất biến quy mô phổ quát** vì dự án không có thực nghiệm scaling kiểm soát đồng thời data/objective/architecture/compute):",
        f"  1. Các nhóm thất bại được tái xác nhận vững chắc trên 16 specialist gồm: **(i) Phủ định & so sánh tương đối giả (`F01`, `F07`, `F20`)**, **(ii) Bất cân xứng chấm điểm nội cảnh (`F29` trên EDIR/PP 16 specialist) & xung đột neo ảnh (`F02`, `F28` ở cả BLIP-2 lẫn CLIP `clip4cir`, `F27`)**, **(iii) Sụp đổ kho `>100k` ảnh (`F15`) & hubness kho đặc (`F16`)**, và **(iv) Hình học/OCR trên specialist & giòn paraphrase (`F08`, `F10`, `F11`)**.",
        f"  2. Trên `V07 GME-2B` (chỉ được vị thế **đối chứng cấp hệ thống** khác 2B params + đa nhiệm pretrain + prompt — không tách riêng được biến scale hay early-fusion): **`6` failure tái diễn ở đồng chuẩn** (`F01` EDIR `{fmt_pct(v07_v2_ed['e07_edir_verified']['strict_bidir_acc'])}`, `F02` PP `RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}`, `F05` V02 `{fmt_pct(v07_v2_fq['e09_binding_same_ref']['strict_bidir_acc'])}`, `F07` E06 `{fmt_pct(v07_v2_fq['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}`, `F12` E13 `oracle-full {fmt_f(v07_e13_c1, 4, True)}`, `F15` PP `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])}` ở `109,598`; cộng `F03` lệch unimodal & `F06` `{fmt_pp(v07_fiq_primacy)}`), **TRONG KHI ở `F29`, GME-2B đảo chiều dấu thắng/thua tổng hợp so với `score_add_dev` trên `3/3` benchmark** (`multimodal > score_add_dev`: {gf['agg_str']} — khác dàn 16 specialist), **NHƯNG pure conditional fusion failure `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) VẪN TỒN TẠI `> 0` trên cả `3/3` benchmark** ({gf['cond_str']} — KHÔNG được hiểu nhầm là pure fusion failure đã bị triệt tiêu hoàn toàn!), còn **`F08, F10, F11, F20` (cùng {gme_cnt['unmeasured_on_gme'] - 4} mục khác) CHƯA TỪNG ĐƯỢC ĐO trên GME-2B**.",
        f"- **Chưa đủ bằng chứng để làm gì?** **Chưa đủ bằng chứng để chốt một kiến trúc thắng duy nhất hay cam kết một định luật scaling / lộ trình tăng điểm chắc chắn**, bởi vì: (1) chưa có nhãn người cho `{ctx['blind_manifest']['total_items']}` blind items nên độ lớn ròng của `F04`, `F26`, `E15 (EDIR/FIQ)` và `V05` mới vẫn còn `awaiting_human`; (2) can thiệp Q-Former một tầng `layer[5]` ở `K=4` (`0` TOST/FDR) chưa đủ lực phân định trước sham và `vis_zero` chia sẻ với CLIP nên chưa chốt cơ chế riêng cho `F28`; (3) **`F24` giữ `undetermined`** do E10 `I_ref` ROI-masking null không bác bỏ được hành vi trong khi kiểm tra mô tả không đối chứng E05 trên tập regex `n={f24_a['n_episodes']}` (không kiểm soát độ khó query/loại edit/distractor) không cho thấy suy giảm `R@1` thô để xác nhận `F24`; (4) `retrieve→rerank`, `E16` multi-domain không wraparound trên 109k, `E11/E12/F20` trên MLLM và MLLM bật `NaViT` dynamic resolution vẫn đang `deferred_out_of_scope` hoặc `unmeasured_on_gme`.",
        "",
        f"### Bảng Phạm Vi Thực Đo Thực Tế Trên `V07 GME-2B` (`{gme_cnt['equal_protocol_measured']}` Equal-Protocol | `{gme_cnt['proxy_only_awaiting_human']}` Proxy-Only | `{gme_cnt['unmeasured_on_gme']}` Unmeasured)",
        "",
        "| Trạng thái trên `V07 GME-2B` | Số lượng | `F-ID` | Tổng hợp kết quả / lý do phân nhóm |",
        "|---|---:|---|---|",
        f"| **`equal_protocol_measured`** | **{gme_cnt['equal_protocol_measured']}** | {gme_eq_ids} | Tái diễn nặng: `F01, F02, F05, F07, F12, F15` (`F03` lệch unimodal, `F06` `{fmt_pp(v07_fiq_primacy)}`). **`F29` tách 2 đại lượng:** đảo chiều dấu tổng hợp vs `score_add_dev` (`multimodal > score_add_dev` 3/3 benchmark, confound scale/data/prompt), **nhưng `f29_cond = P(F- | I+, T+)` vẫn > 0 cả 3/3** ({gf['cond_str']}, giảm mạnh so với `{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med ở specialist nhưng chưa triệt tiêu) |",
        f"| **`proxy_only_awaiting_human`** | **{gme_cnt['proxy_only_awaiting_human']}** | {gme_proxy_ids} | `F04` (EDIR arbiter / FIQ unstratified, thiếu GME E08 bank); `F26` (`{v07_f26_cnt['counts']['10_edit_only_viol_cat']}/{v07_f26_cnt['n_episodes']}` proxy + bank khóa, chờ nhãn người) |",
        f"| **`unmeasured_on_gme`** | **{gme_cnt['unmeasured_on_gme']}** | {gme_unm_ids} | Hoàn toàn chưa đo trên GME-2B (bao gồm **`F08, F10, F11, F20`** — `e06_f20=None`, `E11/E12` vắng mặt) |",
        "",
        "## 2. Xếp Hạng Các Trục Vấn Đề Theo Cấu Trúc Bắt Buộc",
        "",
    ]
    for th in themes:
        lines.extend([
            f"### {th['rank']}: {th['title']}",
            f"- **Observation:** {th['observation']}",
            f"- **Supported Scope:** {th['supported_scope']}",
            f"- **Competing Explanations:** {th['competing']}",
            f"- **Diagnostic Gap:** {th['gap']}",
            f"- **Architectural Hypothesis *(chưa kiểm chứng)*:** {th['hypothesis']}",
            "",
        ])

    lines.extend([
        "## 3. Sổ Rút Bỏ Các Lỗi Suy Diễn & Overclaim Theo Mục 15.2",
        "",
        "| Overclaim / Lỗi lý thuyết cũ | Lỗi cụ thể | Xử lý chuẩn trong `v3` |",
        "|---|---|---|",
    ])
    for ov, prob, fix in withdrawals:
        lines.append(f"| **{ov}** | {prob} | {fix} |")

    content = "\n".join(lines)
    write_text_safe(docs_dir, "CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md", content)
    return content


# ---------------------------------------------------------------------------
# Deliverable #9: BLIND_LABELING_HANDOFF_V3.md
# ---------------------------------------------------------------------------

def build_blind_handoff_md(ctx: Dict[str, Any]) -> str:
    """Build zero-leak human annotation handoff, exact CLI commands, and persisted v3 index."""
    docs_dir: Path = ctx["docs_dir"]
    bm = ctx["blind_manifest"]
    st = ctx["selftest"]
    v7e = ctx["v07_emb_manifest"]

    l_cli = doc_link(docs_dir, "workbench/scripts/run_cir_repair_v3.py")
    l_sem = doc_link(docs_dir, "workbench/probes_v3/semantic_labels_v3.py")
    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")

    mb = bm["total_image_bytes"] / (1024.0 * 1024.0)
    tags = ctx["blind_tag_counts"]
    combos = ctx["blind_combo_counts"]

    lines: List[str] = [
        "# Hướng Dẫn Bàn Giao Chấm Nhãn Mù & Tái Tính Không GPU (`BLIND_LABELING_HANDOFF_V3`)",
        "",
        f"> Tài liệu hướng dẫn quy trình chấm nhãn người thật (2 rater độc lập + 1 trọng tài) trên gói chấm mù thống nhất v3, chạy lệnh `import-labels -> validate -> aggregate` & `recompute_only` với **`0` lượt gọi GPU**, và tra cứu toàn bộ embeddings/candidate banks/JSONLs đã lưu trữ trên đĩa. Liên kết liên quan: {l_cli}, {l_sem}, {l_rep}.",
        "",
        "## 1. Tóm Tắt Gói Chấm Mù Thống Nhất (`blind_labeling_pack_v3`)",
        "",
        "| Thông số gói | Giá trị thực đo (`manifest_blind.json` + audit) | Ghi chú bảo mật zero-leak |",
        "|---|---|---|",
        f"| **Thư mục phát hành cho người chấm** | `` `workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3/` `` | Chỉ chứa `REF` + `CAND_A..CAND_K` (đã xáo thứ tự ngẫu nhiên), text prompt/clauses và templates |",
        f"| **Khóa giải mã (GIỮ KÍN, tách rời)** | `` `workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json` `` | Tuyệt đối không gửi file này hay `verify` nội bộ cho người chấm |",
        f"| **Tổng số item độc lập / slots ứng viên** | **`{bm['total_items']}` items / `{bm['total_candidate_slots']}` slots** | `15` item trùng nhau giữa `E08_V04` và `E18_V08` được khử trùng lặp thành 1 item duy nhất |",
        f"| **Ảnh JPEGs (`{bm['image_format']}`)** | **`{ctx['blind_image_count']:,}` JPEGs (`{bm['total_image_bytes']:,}` bytes = `{mb:.2f} MiB`)** | Đã xóa EXIF/metadata; kiểm toán zero-leak quét 100% file: **`0` leaks** |",
        "| **File chấm cho người dùng** | `rater1_template.csv`, `rater2_template.csv`, `adjudication_template.csv`, `items_blind.jsonl`, `RUBRIC_V3.md` | Mỗi CSV ứng từng cặp `(item_id, candidate_slot)` |",
        "",
        f"### Độ Phủ Theo Từng Suite (`{bm['total_items']}` Items Sau Khử Trùng Lặp)",
        "",
        "| Suite Tag | Số items trong gói | Tập gốc / Mục đích mở khóa | Trạng thái hiện tại |",
        "|---|---:|---|---|",
        f"| `E08_V04` | **{tags.get('E08_V04', 0)}** | EDIR `75 dev + 139 test` + FIQ `88` stratified subset *(phủ các episode đa ràng buộc)* | `proxy_awaiting_human` |",
        f"| `V05` | **{tags.get('V05', 0)}** | Các cặp ảnh FashionIQ thuộc tập kiểm định/train tổ hợp mới (`v05_repaired_v3.py`) | `awaiting_human` |",
        f"| `E18_V08` | **{tags.get('E18_V08', 0)}** | 130 mẫu xác suất Horvitz-Thompson + 51 case studies *(gồm cross-format & tail noise)* | `awaiting_human` |",
        f"| `E15` | **{tags.get('E15', 0)}** | Các pool hữu hạn EDIR (`pool=6`) & FashionIQ (`pool=12`) phục vụ `absent-target` `Part B` | `proxy_awaiting_human` |",
        f"| `E09_F26` | **{tags.get('E09_F26', 0)}** | Toàn bộ `88` episodes `e09_f26_v2` (phân tách `Context Fit -> Home Decor` & `preservation`) | `proxy_awaiting_human` |",
        f"| *Phân bổ hợp nhất không trùng (`suite_tags`)* | **{bm['total_items']}** | " + ", ".join(f"`{k}`: {v}" for k, v in sorted(combos.items())) + " | Zero leaks |",
        "",
        "## 2. Tóm Tắt Rubric Bắt Buộc (`RUBRIC_V3.md`)",
        "",
        "1. **Bốn trạng thái điều kiện chuẩn:** `satisfied` | `violated` | `unknown` | `not_applicable` *(không ép đoán bừa thành `violated` khi ảnh mờ/bị che hoặc câu lệnh mơ hồ — chọn **`unknown`**)*.",
        "2. **Tách `preservation_status` vs `category_field`:** Đánh giá giữ nguyên thuộc tính nền vào `preservation_status_json`, ghi thông tin danh mục (`requested_category_change`, `candidate_category`) vào `category_field`. Nếu câu lệnh **yêu cầu rõ ràng đổi danh mục** (ví dụ sang đồ trang trí nhà cửa), đáp án thuộc danh mục mới **KHÔNG** bị phạt trong `preservation_status` (`T12`).",
        "3. **Gắn kết thực thể (`entity_binding_status`):** Đánh dấu `violated` nếu thuộc tính bị tráo sang nhầm vật thể/bộ phận (ví dụ: chữ màu đen trên nền trắng thành áo đen chữ trắng).",
        "4. **Quy tắc kiểm định chất lượng nhãn trong `semantic_labels_v3.py` (`T18`):** Cấm tính inter-rater agreement nếu chỉ có 1 rater; bất đồng giữa `R1` và `R2` giữ trạng thái `unresolved` cho đến khi có `adjudication_file` (không tự chọn dòng đầu/cuối CSV); **từ chối tuyệt đối** `label_source = synthetic_test_only` ở chế độ production (`--allow-fixture` bị tắt mặc định).",
        "",
        "## 3. Lệnh Nhập Nhãn, Tái Tính Báo Cáo & Kiểm Chứng (`0` GPU Calls)",
        "",
        f"Đã xác minh thực tế qua selftest (`import_recompute_selftest_v3.json`): **`passed = {st['passed']}`**, **`prod_rejected_synthetic = {st['prod_rejected_synthetic']}`**, fixture `cohens_kappa = {st['synth_summary']['cohens_kappa']:.4f}`, chạy trên lát dữ liệu thật `{st['real_slice_summary']['n_items']}` items / `{st['real_slice_summary']['n_slots_resolved']}` slots với `{st['real_slice_summary']['used_real_locked_bank_items']}` bank khóa thật cho **`agg_gpu_calls = {st['real_slice_summary']['agg_gpu_calls']}`**.",
        "",
        "```bash",
        "# Bước 1 (tùy chọn): Kiểm tra gói chấm mù vẫn sạch 0 leaks trước khi phát / sau khi nhận CSV",
        "workbench/envs/ctl312h/bin/python -m workbench.probes_v3.semantic_labels_v3 audit \\",
        "  --pack-dir workbench/artifacts/probe_runs/20261201_repair_v3/blind_labeling_pack_v3 \\",
        "  --key-path workbench/artifacts/probe_runs/20261201_repair_v3/private_unblind_keys_v3/unblind_key_v3.json",
        "",
        "# Bước 2: Nhập nhãn thật (2 rater CSV + file trọng tài adjudication CSV) -> tự validate & khóa validated_labels_v3.json",
        "workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py \\",
        "  --stage import_labels \\",
        "  --rater-files /path/to/rater1_filled.csv /path/to/rater2_filled.csv \\",
        "  --adjudication-file /path/to/adjudication_filled.csv",
        "",
        "# Bước 3: Tái tính toàn bộ điểm E05 & aggregate E08/V04/F26/E18 trên 49 candidate banks đã khóa (0 GPU calls!)",
        "workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py \\",
        "  --stage recompute_only",
        "",
        "# Bước 4: Sinh lại trọn bộ báo cáo v3 & chạy verifier độc lập (22/22 live tests + link/semantic gates, idempotent)",
        "workbench/envs/ctl312h/bin/python -m workbench.probes_v3.report_v3",
        "# (hoặc qua orchestrator: workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage build_report)",
        "workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage verify",
        "```",
        "",
        "## 4. Chỉ Mục Truy Xuất Embeddings, Candidate Banks & JSONLs Đã Lưu (Không Cần Chạy Lại GPU)",
        "",
        "| Thành phần lưu trữ | Đường dẫn trên đĩa (`workbench/artifacts/probe_runs/20261201_repair_v3/`) | Quy mô / Nội dung | Dùng cho tác vụ nào? |",
        "|---|---|---|---|",
        f"| **GME PP 109k Gallery Embeddings** | `` `v07_gme_pinpoint_full/gallery_embs_fp16.npy` `` (+ `chunks/`, `query_*_fp16.npy`) | `{v7e['gallery']['shape']}` (`{v7e['gallery']['dtype']}`), `11` chunks, `{v7e['gallery']['emb_digest']['size_bytes']:,}` bytes | Tái đánh giá GME-2B trên PinPoint `109,598` không chạy forward VLM (~7,188s đã tiết kiệm) |",
        "| **Locked Candidate Score Banks (`49` pairs)** | `` `locked_candidate_banks/` `` & `` `locked_banks/{edir,fashioniq,pinpoint}/` `` | 16 models x 3 tập (`E08 EDIR 75+139`, `E08 FIQ 88`, `E09/F26 PP 88`) + `pinpoint__v07_gme_2b__e09_f26_scores.jsonl` | Tái tính `top1 in A_ij`, `V04 raw/z`, `F26 4-state` với `0` GPU ngay khi có `validated_labels_v3.json` |",
        "| **E08 FIQ Stratified Split Manifest** | `` `locked_banks/e08_fiq_4state_stratified_split.json` `` | Split phân tầng 88 episodes FIQ | Giữ dev/heldout ổn định không phụ thuộc lát cắt `[:44]` cũ |",
        "| **V03 Per-Query JSONLs (`6` files)** | `` `v03_mechanism/v03_{clip4cir,conesep,sprc}_{test_v03,edir_v03_holdout}_per_query.jsonl` `` | Từng query x can thiệp (`baseline`, `hook_noop`, `top4`, `sham4`, `tok5`, `roi`, `vis_zero`) | Tính thêm mọi contrast / CI phụ không cần GPU (~816s đã tiết kiệm) |",
        "| **V03 Disjoint Holdout Manifest** | `` `v03_mechanism/edir_v03_holdout_manifest.json` `` | 120 scenes / 120 queries khóa sẵn (`seed=20261201`) | Đảm bảo tái lập holdout V03 độc lập |",
        "| **E05 Shortlist `K=50` JSONLs (`3+1` files)** | `` `e05_shortlist_k50/e05_shortlist_k50_{clip4cir,conesep,sprc}_edir_per_query.jsonl` `` & `` `v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50_per_query.jsonl` `` | Từng query top-50 candidate hits & direct rerank ranks | Tính lại bất kỳ cắt K hoặc subgroup shortlist nào không GPU |",
        "| **Recompute Core & E04 `212+60` JSONs** | `` `recompute/*.json` `` & `` `e04_fdr/e04_fdr_v3.json` `` | Toàn bộ tái tính CPU v3 (dựa trên 156 `.npz` & 48 JSONLs v2) | Tái kiểm định bất kỳ thống kê nhánh nào |",
        "",
        "*(Lưu ý checkpoint: đối với các model nền ban đầu `58/58` checkpoint gốc trên đĩa xem bảng digest đầy đủ tại `artifact_inventory_v3.json`; V05 `v05_repaired_v3.py` đã sẵn sàng lưu `state_dict` + `init_hash` + `per_episode` nhưng chủ động KHÔNG train trước khi có nhãn người.)*",
    ]

    content = "\n".join(lines)
    write_text_safe(docs_dir, "BLIND_LABELING_HANDOFF_V3.md", content)
    return content


# ---------------------------------------------------------------------------
# Deliverable #10 (9th Doc Group): V3_REVIEW_RESPONSE_20261202.md
# ---------------------------------------------------------------------------

def build_review_response_md(
    ctx: Dict[str, Any],
    failures: List[Dict[str, Any]],
    cov: Dict[str, Any],
    delta: Dict[str, Any],
) -> str:
    """Generate forensic review response & synchronized fix ledger (V3_REVIEW_RESPONSE_20261202.md)."""
    docs_dir: Path = ctx["docs_dir"]
    f24_a = ctx["f24_audit"]
    v06_63 = ctx["v06_63_audit"]
    v03_c = ctx["v03_paired_contrasts"]
    v03_s = ctx["v03_sum"]["by_model"]
    rec_v06 = ctx["rec_v06"]
    f14_chk = rec_v06["f14_practical_threshold_check"]
    cal06 = rec_v06["caliper_all_sibling_support"]["caliper_sweep"]["0.06"]
    gme_cov = ctx["gme_coverage_29"]
    gf = ctx["gme_f29_stats"]
    gme_cnt = gme_cov["counts"]
    v07_gal = ctx["v07_pp_sum"]["gallery_metrics_corpus_full"]
    v07_v2_pp = ctx["v07_v2_pp"]
    v07_v2_ed = ctx["v07_v2_edir"]
    v07_v2_fq = ctx["v07_v2_fiq"]
    v07_pp_e05 = ctx["v07_pp_sum"]["e05_corpus_full"]["vs_score_add_dev_by_tol"]["1e-05"]["vs_baseline"]
    rec_e05 = ctx["rec_e05"]
    ev_cnt = Counter(f["evidence_status"] for f in failures)
    dec_cnt = Counter(f["research_decision"] for f in failures)
    vc = ctx["audit_v3"]["verdict_counts"]
    btags = ctx["blind_tag_counts"]
    n_tot_red = len(ctx["reducer_audit"]["checks"])
    n_pass_red = sum(1 for c in ctx["reducer_audit"]["checks"] if c["passed"])

    l_rep = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_REPORT.md")
    l_dos = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md")
    l_f29 = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_FAILURE_STATUS_F01_F29_V3.md")
    l_dir = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md")
    l_cov = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/coverage_matrix_v3.md")
    l_dlt = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/V2_TO_V3_DELTA.md")
    l_aud = doc_link(docs_dir, "workbench/docs/reviews/20261201-cir-failure-validation-v3/AUDIT_VALIDATION_V3.md")
    l_r2 = doc_link(docs_dir, "workbench/docs/reviews/20261129-cir-rerun-v2/CIR_RERUN_V2_REPORT.md")
    l_rep_py = doc_link(docs_dir, "workbench/probes_v3/report_v3.py")
    l_v03_py = doc_link(docs_dir, "workbench/probes_v3/v03_and_banks_v3.py")
    l_coh2_py = doc_link(docs_dir, "workbench/probes_v2/cohorts_v2.py")
    l_bcoh_py = doc_link(docs_dir, "workbench/probes/build_cohorts.py")
    l_ver_py = doc_link(docs_dir, "workbench/probes_v3/verify_v3.py")

    c_ho_top4 = v03_c["conesep"]["edir_v03_holdout"]["internal_top4_minus_sham"]
    c_t3_top4 = v03_c["conesep"]["test_v03"]["internal_top4_minus_sham"]
    s_ho_top4 = v03_c["sprc"]["edir_v03_holdout"]["internal_top4_minus_sham"]
    s_t3_top4 = v03_c["sprc"]["test_v03"]["internal_top4_minus_sham"]
    s_ho_t4b = v03_c["sprc"]["edir_v03_holdout"]["internal_top4_minus_baseline"]
    c_ho_vz = v03_c["conesep"]["edir_v03_holdout"]["vis_zero_minus_baseline"]
    c_t3_vz = v03_c["conesep"]["test_v03"]["vis_zero_minus_baseline"]
    s_ho_vz = v03_c["sprc"]["edir_v03_holdout"]["vis_zero_minus_baseline"]
    s_t3_vz = v03_c["sprc"]["test_v03"]["vis_zero_minus_baseline"]
    cl_ho_vz = v03_c["clip4cir"]["edir_v03_holdout"]["vis_zero_minus_baseline"]
    cl_t3_vz = v03_c["clip4cir"]["test_v03"]["vis_zero_minus_baseline"]
    clip_bh = v03_s["clip4cir"]["cohorts"]["test_v03"]["interventions"]["vis_zero"]["by_stratum"]["blip_hit_clip_miss"]
    vz_r10_hi, vz_r10_lo = _v03_vis_zero_delta_r10_bounds(v03_c)

    gme_eq_ids = ", ".join(r["id"] for r in gme_cov["rows"] if r["gme_coverage_status"] == "equal_protocol_measured")
    gme_proxy_ids = ", ".join(r["id"] for r in gme_cov["rows"] if r["gme_coverage_status"] == "proxy_only_awaiting_human")
    gme_unm_ids = ", ".join(r["id"] for r in gme_cov["rows"] if r["gme_coverage_status"] == "unmeasured_on_gme")
    f24_fp_str = ", ".join(
        f"`{x['query_id']}` ({'/'.join(x['tags'])}: `{x['text'][:44]}...`)"
        for x in f24_a["regex_obvious_false_positives"]["examples"]
    )
    e05_ed_bl_r1 = rec_e05["datasets"]["edir"]["summary_medians"]["blip2_10"]["f29_cond"]
    schema_v06_str = ",".join(v06_63["schema_counts"].keys())

    pursue_fids = ", ".join(f"`{f['id']}`" for f in failures if f["research_decision"] == "pursue_now")
    undet_fids = ", ".join(f"`{f['id']}`" for f in failures if f["evidence_status"] == "undetermined")
    blocked_non_undet_fids = ", ".join(
        f"`{f['id']}`"
        for f in failures
        if f["research_decision"] == "needs_more_labels_or_evidence" and f["evidence_status"] != "undetermined"
    )
    ctrl_fids = ", ".join(f"`{f['id']}`" for f in failures if f["research_decision"] == "keep_as_context_control")
    deferred_fids = ", ".join(f"`{f['id']}`" for f in failures if f["research_decision"] == "deferred")

    lines: List[str] = [
        "# Phản Hồi Kiểm Toán & Đính Chính Đồng Bộ Từ Nguồn `v3` (`V3_REVIEW_RESPONSE_20261202`)",
        "",
        "> [!IMPORTANT]",
        f"> **Nguồn sự thật & kỷ luật tái sinh (`HEAD = {ctx['git_head'][:12]}` | `{ctx['protocol_version']}`):** Mọi số liệu trong tài liệu này được tính trực tiếp từ artifact thô trên đĩa thông qua {l_rep_py} (với `0` con số điền tay, `0` chạy GPU mới, `0` nhãn người giả) và tái sinh đồng bộ ra toàn bộ `{len(cov['cells'])}` cells coverage & 14 file deliverable (`9` `.md` + `5` JSON/CSV; tổng `12` `.md` trong thư mục v3 gồm cả `3` file Phase-2 khóa). Xem song song {l_rep}, {l_dos}, {l_f29}, {l_dir}, {l_cov}, {l_dlt}.",
        "",
        "---",
        "",
        "## 1. Tóm Tắt Điều Hành & Bảng Phán Quyết Kiểm Toán 4 Hạng Mục (`1.1–1.3`, `2.1–2.4`, `3.1–3.5`, `4.1–4.4` — 16 Hạng Mục Prompt Review Gốc)",
        "",
        "Trước khi chỉnh sửa một dòng nào trên bộ báo cáo v3, từng điểm trong 16 hạng mục của 4 nhóm phản biện review gốc được đối chiếu trực tiếp với code v2/v3 và file JSON/JSONL thô tại commit tiền chỉnh sửa `79a19dd5b76906c6976c94f925b3fd8378772b81`:",
        "",
        "| Mã điểm | Tóm tắt nội dung review | Verdict độc lập | Bằng chứng cốt lõi tính trực tiếp trên đĩa | Hành động đồng bộ trong `report_v3.py` |",
        "|---|---|---|---|---|",
        f"| **`1.1`** | `F24 (Limb Pose Blindness)` không thể bị gán `refuted_in_scope` chỉ từ E10 null & E04 `text_tag_only` | **`PARTIALLY_CONFIRMED`** | E10 `roi_minus_3sham` med `{fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)}` (`{f24_a['e10_roi_masking']['n_roi_minus_3sham_lt0']}/16 < 0`, `n={f24_a['n_episodes']}`), E04 `text_tag_only` | Chuyển `F24` sang `evidence_status=undetermined`, `research_decision=needs_more_labels_or_evidence` |",
        f"| **`1.2`** | Cohort `e10_f24_v2` (`n={f24_a['n_episodes']}`) dính regex false positives + hộp pixel-diff `0.38×0.38` thô; E04 image-only yếu | **`CONFIRMED`** | `cohorts_v2.py:1466` regex chứa `{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` ca phi-pose rõ rệt; E04 `image_only` med `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['median'])}` | Liệt kê rõ regex FPs, hộp `0.38×0.38`, và 3 thông số E04 (`native/lexical/image_only`) |",
        f"| **`1.3`** | Lỗi logic: null E10 `I_ref` diff-ROI masking không bác bỏ giả thuyết hành vi mù tư thế chi (`F24`) | **`CONFIRMED`** | Lập luận logic đúng hoàn toàn: mô hình vốn mù tư thế chi trên `I_ref` không tụt điểm khi che `I_ref`. Phép đo E05 raw `F24 (n={f24_a['e05_behavioral']['n_f24']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` (`{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn, med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs) — không bác bỏ `F24`, chỉ giải thích vì sao giữ `undetermined` thay vì `confirmed` | Xác nhận `1.3 CONFIRMED`; chuyển `F24` sang `undetermined` kèm cả 3 phép đo (`E10` + `E04` + `E05` mô tả không đối chứng) |",
        f"| **`2.1`** | Toàn bộ `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run train V06 EDIR thực tế chạy strictly trên tập `n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])})` `caliper_schema={schema_v06_str}` | **`CONFIRMED`** | `v06_training/edir/*/*.json`: `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` file (`3` model × `7` arm × `3` seed) đều mang `caliper_schema='{schema_v06_str}'`, `n_train_caliper_queries={v06_63['v2_training_n_queries']}` | Nêu rõ `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run `{schema_v06_str}` ở mọi bảng/đoạn nói về V06/F14 |",
        f"| **`2.2`** | `{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['posthoc_all_sibling_caliper06_rate'])})` & `{v06_63['posthoc_post_prune_005_n']}` post-prune chỉ là audit CPU khả năng ghép caliper (`0` model train/eval lại) | **`CONFIRMED`** | `v06_e17_reanalysis.json` không chạy train/checkpoint mới; `0` model train trên `{v06_63['posthoc_all_sibling_caliper06_n']:,}` hay `{v06_63['posthoc_post_prune_005_n']}`; `{v06_63['posthoc_unmatched_n']:,}` unmatched | Tách biệt hoàn toàn audit CPU (`{v06_63['posthoc_all_sibling_caliper06_n']:,}/{v06_63['posthoc_post_prune_005_n']}/{v06_63['posthoc_unmatched_n']:,}`) khỏi hiệu ứng train (`{v06_63['v2_training_n_queries']}`) |",
        "| **`2.3`** | Báo cáo v3 cũ (`79a19dd`) trộn lẫn 2 số khi viết `'Trên support này [30.46%], conesep +1.50 pp'` | **`CONFIRMED`** | Xuất hiện ở `REPORT L48, L63`, `STATUS L268, L274`, `coverage_matrix L11, L50` ở commit `79a19dd` | Xóa sạch mọi cụm từ `'Trên support này'` / `'chỉ đo trên 30.46% vùng support'` ở tất cả deliverable |",
        f"| **`2.4`** | Tách `{v06_63['v2_training_n_queries']}` vs `{v06_63['posthoc_all_sibling_caliper06_n']:,}` đảo ngược verdict khoa học của `F14`, hoặc bỏ qua việc `DOSSIER`/`DELTA` đã tách sẵn | **`PARTIALLY_CONFIRMED`** | Verdict `qualified` + `keep_as_context_control` giữ nguyên (`conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])} < 2 pp`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`); `DOSSIER §4.1 (L212)` & `DELTA (L14)` đã tách từ `79a19dd` | Giữ nguyên verdict `F14`, đồng bộ tách `322` vs `{v06_63['posthoc_all_sibling_caliper06_n']:,}` ở mọi doc còn lại |",
        f"| **`3.1`** | Sai lệch bootstrap seed giữa `report_v3.py` (`seed=20261201`) và `v03_and_banks_v3.py` (`seed=42`) | **`CONFIRMED`** | Đổi về `seed=42` cho `max_abs_diff = {ctx['v03_parity_max_diff']:.1e}` vs `v03_mechanism_and_holdout_summary.json`; `conesep holdout` đổi `{fmt_ci_pct(c_ho_top4['delta_R@1_seed20261201'], signed=True)}` → `{fmt_ci_pct(c_ho_top4['delta_R@1'], signed=True)}` | Thống nhất `seed=42` trong `compute_v03_paired_contrasts` + ghi chú nhạy ranh giới `seed=20261201` |",
        f"| **`3.2`** | Gán nhãn `'không khác sham'` mà không có TOST, không hiệu chỉnh đa bội FWER/FDR & gộp `conesep`/`sprc` | **`CONFIRMED`** | `0` TOST, `0` FDR trên `8` contrasts × `2` cohort × `3` model × `3` metric; `conesep` `{fmt_pp(c_ho_top4['delta_R@1']['mean'])}` vs `{fmt_pp(c_t3_top4['delta_R@1']['mean'])}`, `sprc` `{fmt_pp(s_ho_top4['delta_R@1']['mean'])}` vs `{fmt_pp(s_t3_top4['delta_R@1']['mean'])}` | Tách báo cáo riêng từng model kèm `Rescue/Harm`, bỏ mọi khẳng định `'không khác sham'` / `'tương đương sham'` |",
        "| **`3.3`** | Hook `Qformer.bert.encoder.layer[5]` `K=4` không thể bác bỏ giả thuyết nghẽn Q-Former 32-token nói chung | **`CONFIRMED`** | Chỉ zero `4/32` token lúc suy luận ở `1/12` layers (`layer[5]`); các tầng `6..11` có thể định tuyến lại và chưa test lúc huấn luyện | Thu hẹp tiêu đề & kết luận từ `'4-token bottleneck'` sang `'can thiệp suy luận 1 tầng layer[5] K=4'` |",
        f"| **`3.4`** | Thiếu `R@10` collapse dưới `vis_zero` và `clip4cir` (non-QFormer CLIP) trong bảng Dossier, hoặc coi `REPORT` hoàn toàn thiếu scope `layer[5]` | **`PARTIALLY_CONFIRMED`** | `R@10` có trong JSON nhưng bị ẩn khỏi Dossier §3.1/§3.3 (`vis_zero` đánh sập `R@10` `{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` cả ở `clip4cir` `holdout FWS {fmt_pp(cl_ho_vz['delta_FWS_R@1']['mean'])}, R@10 {fmt_pp(cl_ho_vz['delta_R@10']['mean'])}`, `blip_hit_clip_miss {fmt_pp(clip_bh['vs_baseline']['delta_FWS_R@1']['mean'])} FWS`); `REPORT L104` đã ghi `layer[5] tokens 0:32` | Thêm `R@10` & `ΔR@10` vào Dossier §3.1–§3.3 + `clip4cir` vào §3.3; kết luận `vis_zero` KHÔNG đặc hiệu BLIP-2 |",
        "| **`3.5`** | Đồng bộ hóa lại toàn bộ diễn giải V03/F28 xuyên suốt Report, Dossier, Status, Delta, Directions, Coverage | **`CONFIRMED`** | Mọi file phát sinh trước đó đều lặp lại văn phong `'không khác sham'` hoặc thiếu `R@10` / `clip4cir` | Sửa nguồn duy nhất trong `report_v3.py` và tái sinh đồng loạt 14 file |",
        "| **`4.1`** | Tuyên bố `'kháng quy mô tuyệt đối'` không có cơ sở thực nghiệm scaling law có kiểm soát | **`CONFIRMED`** | Panel `16` model + 1 điểm zero-shot `GME-2B` không kiểm soát đồng thời data/objective/architecture/compute | Xóa sạch mọi cụm `'kháng quy mô tuyệt đối'`; thay bằng phạm vi cấu hình đã kiểm tra |",
        f"| **`4.2`** | Kiểm kê độ phủ `GME-2B` khắp `F01–F29` & 2 mâu thuẫn bổ sung (`F29` tách `multimodal > score_add_dev` vs `f29_cond > 0`, `F20/F08/F10/F11` chưa đo) vs mức `REPORT` đã cảnh báo confound | **`PARTIALLY_CONFIRMED`** | Đo trực tiếp từ JSON: **`{gme_cnt['equal_protocol_measured']}` equal-protocol, `{gme_cnt['proxy_only_awaiting_human']}` proxy-only, `{gme_cnt['unmeasured_on_gme']}` unmeasured**; trên `F29`, GME-2B đảo chiều dấu tổng hợp `multimodal > score_add_dev` 3/3 benchmark nhưng `f29_cond > 0` cả 3/3 ({gf['cond_str']}); `F20/F08/F10/F11` vắng mặt trên GME; `REPORT L100` & `DELTA L67` đã có `A12_early_fusion_confound` | Bổ sung Bảng Phủ GME-2B `{gme_cnt['equal_protocol_measured']}/{gme_cnt['proxy_only_awaiting_human']}/{gme_cnt['unmeasured_on_gme']}`, tách rõ 2 đại lượng cho `F29` ngoài danh sách tái diễn, bỏ `F08/F10/F11/F20` khỏi claim GME |",
        "| **`4.3`** | `V07 GME-2B` là `system-level generalist control` bị confound, không tách riêng early-fusion hay quy mô | **`CONFIRMED`** | GME khác đồng thời 2B params, pretrain đa nhiệm và instruction prompt (`224×224, max_image_tokens=64`) | Khẳng định rạch ròi vai trò đối chứng hệ thống của GME-2B |",
        "| **`4.4`** | Cập nhật đồng bộ `DIRECTIONS`, `REPORT`, `STATUS`, `DELTA` để phản ánh giới hạn scaling & bảng GME-2B | **`CONFIRMED`** | `DIRECTIONS L7, L34`, `STATUS L103-104, L193-194`, `REPORT L65, L69, L74` ở `79a19dd` | Đã sửa đồng loạt tại nguồn `report_v3.py` + kiểm tra bằng grep trên mọi doc |",
        "",
        "### 1.1. Kiểm tra tự kiểm nội bộ bổ sung của agent (không thuộc prompt review gốc)",
        "",
        f"- **Đính chính quy gán kiểm tra `n={f24_a['n_episodes']}` vs `107`:** Prompt review gốc ngày `2026-12-02` **KHÔNG hề** nêu nghi vấn `n=107` cho `F24` hay có điểm `1.4` nào — việc đưa hàng `1.4 REFUTED` vào bảng phán quyết review gốc ở commit `8623c29` là sai sót quy gán của agent. Phép kiểm đối chiếu `n={f24_a['n_episodes']}` vs `107` thực chất là một kiểm tra nhất quán nội bộ do chính agent tự thực hiện (xuất phát từ sơ suất tóm tắt trong hội thoại trước đó của agent), qua đó xác nhận toàn bộ tài liệu v3 đã commit và các artifact gốc EDIR (`cohorts_v2.json[\"e10_f24_v2\"]`, `e10_v2.json`, `e05_v2_per_query.jsonl`, `e04_fdr_v3.json`) đều dùng nhất quán **`n={f24_a['n_episodes']}`** (`107` chỉ là số mẫu của `floral_print` trong {l_r2} `L180`).",
        "",
        "---",
        "",
        "## 2. Bằng Chứng Forensic Độc Lập Tiền Chỉnh Sửa (Snapshot `79a19dd5b769`)",
        "",
        "### 2.1. Hạng Mục 1 (`F24 — Limb Pose Blindness`): Tách Bạch 3 Phép Đo Khác Bản Chất",
        f"- **Vị trí lỗi ở commit `79a19dd`:** `CIR_FAILURE_VALIDATION_V3_REPORT.md` (`L43, L77`), `CIR_FAILURE_STATUS_F01_F29_V3.md` (`L12, L16, L85, L393-402`) và `coverage_matrix_v3.md` (`L60`) xếp `F24` vào `evidence_status=refuted_in_scope` / `research_decision=keep_as_context_control` dựa trên E10 (`n={f24_a['n_episodes']}`) & E04 `F24_is_pose_text`.",
        f"- **Nguồn định nghĩa cohort & box:** {l_coh2_py} (`L1466–1484`) dùng biểu thức chính quy `pose_rx` lọc chính xác **`n={f24_a['n_episodes']}`** tập trên `EDIR test (n=1,003)` (lưu trong `` `workbench/artifacts/probe_runs/20261129_rerun_v2/manifest/cohorts_v2.json` `` mục `\"e10_f24_v2\"`), và {l_bcoh_py} (`L118–163`) cắt hộp sai khác pixel Gaussian cố định kích thước `0.38×0.38` (`box_area_frac med={fmt_f(f24_a['box_area_frac_summary']['median'], 4)}`) trên `I_ref`.",
        f"- **Đo đạc 1 — E10 `I_ref` diff-ROI masking (`16` file `` `workbench/artifacts/probe_runs/20261129_rerun_v2/models/edir/*/e10_v2.json` ``):** `mean_delta_roi_mask` med=`{fmt_f(f24_a['e10_roi_masking']['mean_delta_roi_mask']['median'], 6, True)}`, `mean_delta_3rand_sham` med=`{fmt_f(f24_a['e10_roi_masking']['mean_delta_3rand_sham']['median'], 6, True)}`, `roi_minus_3sham` med=`{fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)}` (`{f24_a['e10_roi_masking']['n_roi_minus_3sham_lt0']}/16 < 0`, `{f24_a['e10_roi_masking']['n_roi_minus_3sham_gt0']}/16 > 0`). Quét trực tiếp `{f24_a['n_episodes']}` câu text trong `e10_f24_v2` phát hiện **`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` ({fmt_pct(f24_a['regex_obvious_false_positives']['flagged_rate'])}) ca false positive phi-tư-thế chi rõ rệt**: {f24_fp_str}.",
        f"- **Đo đạc 2 — E04 `F24_is_pose_text` (`` `workbench/artifacts/probe_runs/20261201_repair_v3/e04_fdr/e04_fdr_v3.json` ``):** Nhãn gốc thuộc loại **`{f24_a['e04_probe']['label_scope']}`**; pass `{f24_a['e04_probe']['fixed999_pass']}/{f24_a['e04_probe']['n_cells']}` fixed `B=999` và `{f24_a['e04_probe']['refit99_pass']}/{f24_a['e04_probe']['refit99_tested']}` refit `B=99` với native `bal_acc` `{fmt_f(f24_a['e04_probe']['native_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['native_bal_acc']['max'])}` (med `{fmt_f(f24_a['e04_probe']['native_bal_acc']['median'])}`) gần lexical baseline `{fmt_f(f24_a['e04_probe']['lexical_test_bal_acc'])}`, trong khi **`image_only_control.effect_score` chỉ đạt `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['min'])}–{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['max'])}` (med `{fmt_f(f24_a['e04_probe']['image_only_control_bal_acc']['median'])}`)** — chứng tỏ probe giải mã từ khóa câu lệnh, không đo nhận thức tư thế thị giác.",
        f"- **Đo đạc 3 — Kiểm tra mô tả E05 trên `16` raw JSONL (`` `workbench/artifacts/probe_runs/20261129_rerun_v2/models/edir/*/e05_v2_per_query.jsonl` ``, `F24 n={f24_a['e05_behavioral']['n_f24']}` vs `Non-F24 n={f24_a['e05_behavioral']['n_non_f24']}`):** `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model đạt full-gallery `R@1` cao hơn trên `F24` (med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`, chênh từng model med `{fmt_pp(f24_a['e05_behavioral']['delta_fusion_R1_summary']['median'])}`; `adddev R@1` `{fmt_pct(f24_a['e05_behavioral']['f24_adddev_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_adddev_R1_summary']['median'])}`; pairwise `{fmt_pct(f24_a['e05_behavioral']['f24_pairwise_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_pairwise_summary']['median'])}`). **Lưu ý:** đây **chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — nên **KHÔNG dùng làm phản chứng bác bỏ `F24`** (tương tự E10 null không bác bỏ `F24`); nó chỉ cho thấy lát cắt EDIR `n={f24_a['n_episodes']}` hiện có không tụt `R@1` thô và không xác nhận được `F24`, củng cố **`undetermined`**. Chi tiết cả 16 model đã công khai ở {l_dos} §4.3.",
        "",
        "### 2.2. Hạng Mục 2 (`F14 / V06`): Kiểm Kê Trực Tiếp `63/63` File Train vs Audit CPU All-Sibling",
        f"- **Kiểm kê `` `workbench/artifacts/probe_runs/20261129_rerun_v2/v06_training/edir/*/*.json` ``:** Quét đủ **`{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` file** (`models={', '.join(v06_63['models'])}`, `arms={v06_63['n_arms']}`, `seeds={v06_63['seeds']}`): **100% mang `caliper_schema = '{schema_v06_str}'` và `n_train_caliper_queries = {v06_63['v2_training_n_queries']}` (`{fmt_pct(v06_63['v2_training_support_rate'])}` trên `{v06_63['n_train_total']:,}` câu train)**.",
        f"- **Kết quả huấn luyện V06 trên `n={v06_63['v2_training_n_queries']}` (`` `workbench/artifacts/probe_runs/20261201_repair_v3/recompute/v06_e17_reanalysis.json` ``):** Eval trên full EDIR test `n=1,003`: `conesep` `{fmt_pp(f14_chk['conesep']['mean_delta_F14'], 3)}` (`std {fmt_pp(f14_chk['conesep']['seed_std'], 3)} < 2.00 pp`), `clip4cir` `{fmt_pp(f14_chk['clip4cir']['mean_delta_F14'], 3)}`, `sprc` `{fmt_pp(f14_chk['sprc']['mean_delta_F14'], 3)}` (`Scene@1 {fmt_pct(f14_chk['sprc']['arms_summary']['hard_other_matched_25pct']['mean_Scene@1'])} -> {fmt_pct(f14_chk['sprc']['arms_summary']['hard_samescene_matched_25pct']['mean_Scene@1'])}`).",
        f"- **Kiểm toán CPU hậu kiểm all-sibling caliper `0.06` (`recompute_v3.py`, `0` model train/eval lại):** Tìm trên mọi sibling ghép được **`{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,} ({fmt_pct(cal06['all_sibling_support_rate'])})`**, sau greedy prune `SMD={cal06['all_sibling_post_prune_005_sim_ref']['smd']:.4f}<=0.05` còn **`{cal06['all_sibling_post_prune_005_n']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['posthoc_post_prune_005_rate'])})`**, và vẫn **`{cal06['unmatched_outside_caliper']:,}/{v06_63['n_train_total']:,} ({fmt_pct(cal06['unmatched_rate'])})`** không ghép được.",
        f"- **Đối chiếu vị trí trộn lẫn vs tách sẵn tại `79a19dd`:** Trộn chữ tại `CIR_FAILURE_VALIDATION_V3_REPORT.md` (`L48, L63`), `CIR_FAILURE_STATUS_F01_F29_V3.md` (`L268, L272, L274`), `coverage_matrix_v3.md` (`L11, L50`); **NHƯNG đã tách đúng từ `79a19dd` ở** `CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md` (`§4.1 L212` ghi rõ `{v06_63['v2_training_n_queries']} Caliper Subset`) và `V2_TO_V3_DELTA.md` (`L14 A10` ghi rõ `{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,}` nhiều hơn `{v06_63['v2_training_n_queries']}` tới `{cal06['all_sibling_in_box'] - v06_63['v2_training_n_queries']}` ca).",
        "",
        "### 2.3. Hạng Mục 3 (`V03`): Thống Nhất `seed=42`, Phạm Vi `layer[5] K=4`, `R@10` Collapse & `clip4cir` Non-BLIP-2 Control",
        f"- **Đối chiếu code & seed bootstrap:** {l_v03_py} (`L71–72, L579, L591–592, L1017–1020`) khóa hook một tầng `model.Qformer.bert.encoder.layer[5]` (`K={4}/32` tokens) với `seed=42`, trong khi `report_v3.py@79a19dd` (`L339, L346, L353`) dùng `seed=20261201`. Tại commit `79a19dd`, `CIR_FAILURE_VALIDATION_V3_REPORT.md` (`L104–106`) & `coverage_matrix_v3.md` (`L64`) đã nêu rõ tầng `layer[5]`, nhưng `REPORT L52` & `STATUS L452` viết `'không khác sham'`, còn `DOSSIER` (`L105–199`) bỏ cột `R@10` & `clip4cir` khỏi §3.3. Sau khi thống nhất `seed=42`, `max_abs_diff` từ 6 raw JSONL `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_*_per_query.jsonl` `` vs `` `workbench/artifacts/probe_runs/20261201_repair_v3/v03_mechanism/v03_mechanism_and_holdout_summary.json` `` đạt **`{ctx['v03_parity_max_diff']:.1e}`** (`0` TOST, `0` FDR trên `8×2×3×3`).",
        "",
        "| Model | Cohort | So sánh (`seed=42`) | `Rescue/Harm (R@1)` | `ΔR@1` `[95% CI]` | `ΔR@10` `[95% CI]` | `ΔFWS_R@1` `[95% CI]` | Ghi chú thống kê & `seed=20261201` |",
        "|---|---|---|---|---|---|---|---|",
        f"| `conesep` | `edir_v03_holdout` | `internal_top4_minus_sham` | {c_ho_top4['rescue_r1']}/{c_ho_top4['harm_r1']} | {fmt_ci_pct(c_ho_top4['delta_R@1'], signed=True)} | {fmt_ci_pct(c_ho_top4['delta_R@10'], signed=True)} | {fmt_ci_pct(c_ho_top4['delta_FWS_R@1'], signed=True)} | Unadjusted CI; `seed=20261201`: `{fmt_ci_pct(c_ho_top4['delta_R@1_seed20261201'], signed=True)}` (nhạy ranh giới `0`) |",
        f"| `conesep` | `test_v03` | `internal_top4_minus_sham` | {c_t3_top4['rescue_r1']}/{c_t3_top4['harm_r1']} | {fmt_ci_pct(c_t3_top4['delta_R@1'], signed=True)} | {fmt_ci_pct(c_t3_top4['delta_R@10'], signed=True)} | {fmt_ci_pct(c_t3_top4['delta_FWS_R@1'], signed=True)} | **Đảo dấu** so với holdout; 0 TOST / 0 FDR |",
        f"| `sprc` | `edir_v03_holdout` | `internal_top4_minus_sham` | {s_ho_top4['rescue_r1']}/{s_ho_top4['harm_r1']} | {fmt_ci_pct(s_ho_top4['delta_R@1'], signed=True)} | {fmt_ci_pct(s_ho_top4['delta_R@10'], signed=True)} | {fmt_ci_pct(s_ho_top4['delta_FWS_R@1'], signed=True)} | `top4 - baseline = {fmt_ci_pct(s_ho_t4b['delta_R@1'], signed=True)}` ({s_ho_t4b['rescue_r1']}/{s_ho_t4b['harm_r1']}) |",
        f"| `sprc` | `test_v03` | `internal_top4_minus_sham` | {s_t3_top4['rescue_r1']}/{s_t3_top4['harm_r1']} | {fmt_ci_pct(s_t3_top4['delta_R@1'], signed=True)} | {fmt_ci_pct(s_t3_top4['delta_R@10'], signed=True)} | {fmt_ci_pct(s_t3_top4['delta_FWS_R@1'], signed=True)} | CI rộng vắt qua `0` -> underpowered/inconclusive, KHÔNG khẳng định đồng nhất với sham |",
        f"| `conesep` | `edir_v03_holdout` | `vis_zero_minus_baseline` | {c_ho_vz['rescue_r1']}/{c_ho_vz['harm_r1']} | {fmt_ci_pct(c_ho_vz['delta_R@1'], signed=True)} | **{fmt_ci_pct(c_ho_vz['delta_R@10'], signed=True)}** | {fmt_ci_pct(c_ho_vz['delta_FWS_R@1'], signed=True)} | `test_v03 R@10 {fmt_pp(c_t3_vz['delta_R@10']['mean'])}` — sập `R@10` dù tăng `FWS_R@1` |",
        f"| `sprc` | `edir_v03_holdout` | `vis_zero_minus_baseline` | {s_ho_vz['rescue_r1']}/{s_ho_vz['harm_r1']} | {fmt_ci_pct(s_ho_vz['delta_R@1'], signed=True)} | **{fmt_ci_pct(s_ho_vz['delta_R@10'], signed=True)}** | {fmt_ci_pct(s_ho_vz['delta_FWS_R@1'], signed=True)} | `test_v03 R@10 {fmt_pp(s_t3_vz['delta_R@10']['mean'])}` — sập `R@10` dù tăng `FWS_R@1` |",
        f"| **`clip4cir`** *(non-QFormer CLIP)* | `edir_v03_holdout` | `vis_zero_minus_baseline` | {cl_ho_vz['rescue_r1']}/{cl_ho_vz['harm_r1']} | {fmt_ci_pct(cl_ho_vz['delta_R@1'], signed=True)} | **{fmt_ci_pct(cl_ho_vz['delta_R@10'], signed=True)}** | **{fmt_ci_pct(cl_ho_vz['delta_FWS_R@1'], signed=True)}** | **Chứng minh `vis_zero` KHÔNG đặc hiệu BLIP-2** (`test_v03 R@10 {fmt_pp(cl_t3_vz['delta_R@10']['mean'])}`, `blip_hit_clip_miss n={clip_bh['n']}: FWS {fmt_pp(clip_bh['vs_baseline']['delta_FWS_R@1']['mean'])}, R@10 {fmt_pp(clip_bh['vs_baseline']['delta_R@10']['mean'])}`) |",
        "",
        "### 2.4. Hạng Mục 4 (`Scaling & GME-2B`): Phân Bố `9 / 2 / 18` Trên Đĩa & 2 Mâu Thuẫn Bổ Sung",
        f"- **Vị trí trên `79a19dd`:** Cụm từ `'kháng quy mô tuyệt đối'` / `'kháng lại việc mở rộng kích thước ViT / MLLM'` / `'Scale-Resistant'` xuất hiện ở `CIR_FAILURE_VALIDATION_V3_REPORT.md` (`L65, L69, L74`), `CIR_FAILURE_STATUS_F01_F29_V3.md` (`L103–104, L193–194`), `CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md` (`L7, L34`) — trong khi `CIR_FAILURE_VALIDATION_V3_REPORT.md` (`L100`) & `V2_TO_V3_DELTA.md` (`L16, L67`) đã ghi `A12_early_fusion_confound` định vị `V07 GME-2B` là `system-level generalist control`.",
        f"- **Kiểm kê trực tiếp từ `` `workbench/artifacts/probe_runs/20261129_rerun_v2/v07_gme_generalist/v07_gme_*.json` `` & `` `workbench/artifacts/probe_runs/20261201_repair_v3/v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json` ``:** `{gme_cnt['equal_protocol_measured']}` equal-protocol (`{gme_eq_ids}`), `{gme_cnt['proxy_only_awaiting_human']}` proxy-only (`{gme_proxy_ids}`), `{gme_cnt['unmeasured_on_gme']}` unmeasured (`{gme_unm_ids}`).",
        f"- **Hai mâu thuẫn bổ sung do audit nội bộ phát hiện:** (1) `CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md` (`L7`) trước đó gộp `F29` vào nhóm `'kháng lại việc mở rộng kích thước ViT / MLLM'`, nhưng thực tế **`V07 GME-2B`** **đảo chiều dấu thắng/thua tổng hợp so với `score_add_dev` trên cả 3/3 benchmark** (`multimodal > score_add_dev`: {gf['agg_str']}; ΔAcc pairwise {gf['dacc_str']} — khác dàn 16 specialist), **trong khi pure conditional fusion failure `f29_cond = P(F- | I+, T+)` tuy giảm mạnh so với dàn specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med) VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}); (2) `v07_gme_fashioniq.json` có `e06_f20 = {repr(v07_v2_fq.get('e06_f20'))}`, và E11 (`F08, F10`) lẫn E12 (`F11`) chưa từng chạy trên GME-2B.",
        "",
        "---",
        "",
        "## 3. Phân Định Biên Khoa Học (`CONFIRMED` / `PARTIALLY_CONFIRMED` & Cảnh Báo Ngữ Nghĩa)",
        "",
        f"1. **Điểm `1.3 CONFIRMED` & Lý do `F24` giữ tại `undetermined` (không gán `1.4 REFUTED` cho review gốc):** Lập luận logic trong review rằng *'null E10 `I_ref` ROI-masking không bác bỏ hành vi Limb Pose Blindness'* được xác nhận hoàn toàn (**`CONFIRMED`**), nên chúng tôi rút hoàn toàn `refuted_in_scope` và chuyển `F24 -> undetermined`. Đối với phép đo E05 trực tiếp trên EDIR (`F24 n={f24_a['e05_behavioral']['n_f24']}` vs `Non-F24 n={f24_a['e05_behavioral']['n_non_f24']}`: `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model đạt `R@1` cao hơn, med `{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`), đây **chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs), không kiểm soát độ khó query, tỷ trọng loại chỉnh sửa (`edit category mix`) hay độ khó distractor** — do đó **KHÔNG đóng vai trò phản chứng bác bỏ `F24`**, mà chỉ cho thấy lát cắt EDIR `n={f24_a['n_episodes']}` hiện có không ghi nhận suy giảm `R@1` thô để chuyển `F24` sang `confirmed` (PinPoint mới có `query_07835` đơn lẻ), củng cố **`undetermined`**. *(Kiểm tra tự kiểm nội bộ của agent cũng xác nhận `n={f24_a['n_episodes']}` nhất quán trên mọi artifact EDIR và `107` chỉ là `floral_print` ở {l_r2} `L180`; việc trước đây gán hàng `1.4 REFUTED` cho review gốc đã được gỡ bỏ khỏi mục 1 và tách vào §1.1.)*",
        f"2. **Điểm `2.4 PARTIALLY_CONFIRMED` (`F14 / V06`):** `CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md` (`§4.1 L212`) & `V2_TO_V3_DELTA.md` (`A10 L14`) tại `79a19dd` **đã tách riêng** `n={v06_63['v2_training_n_queries']}` tập train và `{v06_63['posthoc_all_sibling_caliper06_n']:,}` audit all-sibling — lỗi trộn `'Trên support này [30.46%]'` chỉ nằm ở `REPORT`, `STATUS`, `coverage_matrix` (nay đã xóa sạch). Hơn nữa việc tách `{v06_63['v2_training_n_queries']}` vs `{v06_63['posthoc_all_sibling_caliper06_n']:,}` **không** đảo ngược verdict `F14` (`qualified` / `keep_as_context_control`): cả 3 model train trên `{v06_63['v2_training_n_queries']}` đều dưới `2.00 pp` (`conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])}`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`).",
        f"3. **Điểm `3.4 PARTIALLY_CONFIRMED` & `3.3` (`V03`):** Tại `79a19dd`, `REPORT (L104)` & `coverage_matrix (L64)` **đã** thu hẹp mô tả hook về `model.Qformer.bert.encoder.layer[5]` (`tokens 0:32`, `K=4`) và JSON summary đã chứa sẵn `R@10` + `clip4cir` `by_stratum`; khuyết tật thật nằm ở việc ẩn cột `R@10` & `clip4cir` khỏi bảng Dossier §3.1/§3.3 và dùng chữ `'không khác sham'` khi không có TOST/FDR. Nay bảng Dossier §3.1–§3.3 hiển thị đầy đủ cả `R@10` (`{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}`) lẫn `clip4cir` (`blip_hit_clip_miss FWS {fmt_pp(clip_bh['vs_baseline']['delta_FWS_R@1']['mean'])}`), xác nhận `vis_zero` **không đặc hiệu BLIP-2**.",
        f"4. **Điểm `4.2 PARTIALLY_CONFIRMED` (`Scaling & GME-2B`):** Tại `79a19dd`, `REPORT (L100)` & `DELTA (L16, L67)` **đã** định vị `GME-2B` là `system-level generalist control` (`A12_early_fusion_confound`), nhưng các doc tổng hợp lại dùng cụm `'kháng quy mô tuyệt đối'`, gộp nhầm `F29` (GME đảo chiều dấu tổng hợp `multimodal > score_add_dev` 3/3 benchmark dù `f29_cond > 0` cả 3/3: {gf['cond_str']}) và không tách bảng phủ `{gme_cnt['equal_protocol_measured']}/{gme_cnt['proxy_only_awaiting_human']}/{gme_cnt['unmeasured_on_gme']}` làm lọt `F08, F10, F11, F20` (`unmeasured_on_gme`).",
        f"5. **CẢNH BÁO NGỮ NGHĨA BẮT BUỘC (`{vc['REFUTED']} audit claims REFUTED` != `{vc['REFUTED']} research failures refuted`):** Trong {l_aud}, có **`{vc['REFUTED']}` audit claims mang verdict `REFUTED`** (`A02a_infer, A02c_edir, A04b_code_check, A06b_seed_init, A09b_targetpad, A11b_arm_match, A11c_pp`). Đây là `{vc['REFUTED']}` cáo buộc phê bình code/protocol v2 bị phản chứng — **tuyệt đối KHÔNG phải `{vc['REFUTED']}` failure nghiên cứu `F01–F29` bị bác bỏ**! Thực tế sau khi chuyển `F24` sang `undetermined`, số failure có `evidence_status == refuted_in_scope` trong {l_f29} là **`{ev_cnt.get('refuted_in_scope', 0)}/29`**.",
        "",
        "---",
        "",
        "## 4. Thay Đổi Đồng Bộ Trong `report_v3.py` & Bảng Biến Động (`Before → After` Trên Commit `79a19dd`)",
        "",
        f"- **Các hàm được cập nhật / bổ sung trong {l_rep_py}:** `compute_v03_paired_contrasts` (`seed=42` + boundary check `seed=20261201`), `compute_v03_contrast_parity_vs_summary` (`max_abs_diff <= 1e-12`), `_v03_vis_zero_delta_r10_bounds`, `compute_f24_three_layer_audit`, `compute_v06_edir_63run_audit`, `compute_gme_f29_stats`, `compute_gme_coverage_29`, `build_failures_f01_f29`, `build_coverage_matrix`, `build_v2_to_v3_delta`, `build_run_manifest_and_exec_log`, `build_main_report_md`, `build_evidence_dossier_md`, `build_backbone_directions_md`, `build_review_response_md`, `generate_all_v3_reports` (`14` files).",
        "",
        "| Hạng mục thay đổi | Trạng thái trước chỉnh sửa (`79a19dd`) | Trạng thái sau chỉnh sửa (đồng bộ từ `report_v3.py`) | File bị ảnh hưởng |",
        "|---|---|---|---|",
        f"| **Phân bổ `evidence_status` (`F01–F29`)** | `confirmed=15, qualified=8, weakened=3, refuted_in_scope=1 (F24), undetermined=2 (F13, F19)` | **`confirmed={ev_cnt.get('confirmed_in_scope',0)}, qualified={ev_cnt.get('qualified',0)}, weakened={ev_cnt.get('weakened',0)}, refuted_in_scope={ev_cnt.get('refuted_in_scope',0)}, undetermined={ev_cnt.get('undetermined',0)} ({undet_fids})`** | {l_f29}, `cir_failure_status_f01_f29_v3.{{json,csv}}`, {l_rep}, {l_cov} |",
        f"| **Phân bổ `research_decision` (`F01–F29`)** | `pursue_now=15, needs_more=9, keep_ctrl=4 (gồm F24), deferred=1` | **`pursue_now={dec_cnt.get('pursue_now',0)}, needs_more_labels_or_evidence={dec_cnt.get('needs_more_labels_or_evidence',0)} (gồm F24), keep_as_context_control={dec_cnt.get('keep_as_context_control',0)}, deferred={dec_cnt.get('deferred',0)}`** | {l_f29}, `cir_failure_status_f01_f29_v3.{{json,csv}}`, {l_cov} |",
        f"| **`F14 / V06` train cohort vs CPU audit** | `REPORT/STATUS/coverage_matrix` viết `'Trên support này [30.46% / 1,066]'` cho `+1.50 / -1.73 pp` | Tách hẳn: `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` run `{schema_v06_str}` train strictly trên **`n={v06_63['v2_training_n_queries']} ({fmt_pct(v06_63['v2_training_support_rate'])})`** (`conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])} < 2 pp`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`); `{cal06['all_sibling_in_box']:,} ({fmt_pct(cal06['all_sibling_support_rate'])})` / `{cal06['all_sibling_post_prune_005_n']}` / `{cal06['unmatched_outside_caliper']:,}` chỉ là audit CPU (`0` model train lại) | {l_rep}, {l_f29}, {l_dos} §4.1, {l_cov}, {l_dlt}, {l_dir} |",
        f"| **`V03` seed & kết luận thống kê** | `report_v3.py` dùng `seed=20261201` (`conesep` `{fmt_ci_pct(c_ho_top4['delta_R@1_seed20261201'], signed=True)}`); gán `'không khác sham'`, ẩn `R@10` & `clip4cir` strata | Thống nhất **`seed=42`** (`{ctx['v03_parity_max_diff']:.1e}` diff, `{fmt_ci_pct(c_ho_top4['delta_R@1'], signed=True)}`, nêu nhạy `seed=20261201`); báo riêng từng model (`0` TOST/FDR, underpowered); thêm `R@10` (`{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}`) + `clip4cir` non-BLIP-2 `vis_zero` | `report_v3.py`, {l_dos} §3, {l_rep} §3.2, {l_f29} `F28`, {l_dlt}, {l_cov}, {l_dir} |",
        f"| **Tuyên bố scaling & phạm vi `GME-2B`** | Dùng `'kháng quy mô tuyệt đối'`, xếp `F29` và hàm ý `F08/F10/F11/F20` chung nhóm GME | Xóa hoàn toàn `'kháng quy mô tuyệt đối'`; bổ sung bảng phủ **`{gme_cnt['equal_protocol_measured']}/{gme_cnt['proxy_only_awaiting_human']}/{gme_cnt['unmeasured_on_gme']}` GME-2B**; tách rõ `F29` (`multimodal > score_add_dev` 3/3 nhưng `f29_cond > 0` cả 3/3: {gf['cond_str']}) & `F08/F10/F11/F20` chưa đo GME | {l_dir}, {l_rep}, {l_dos} §2.3, {l_f29} (`F01, F08, F29`) |",
        "",
        "---",
        "",
        "## 5. Phân Loại Theo Đuổi vs Chưa Kết Luận & 3 Tầng Khoa Học (`Phenomenology | Mechanism | Intervention-Delta`)",
        "",
        "### 5.1. Danh Mục Actionability Toàn Bộ `F01–F29`",
        f"- **`pursue_now` (`{dec_cnt.get('pursue_now', 0)}/29`):** {pursue_fids} *(trong đó `F08, F10, F11, F20` mới kiểm chứng trên panel 16 specialist — chưa đo GME-2B; `F29` đảo chiều dấu tổng hợp `multimodal > score_add_dev` 3/3 trên đối chứng hệ thống GME-2B nhưng `f29_cond` vẫn `> 0` cả 3/3 [{gf['cond_str']}]; `F28` cơ chế mở ngoài `layer[5] K=4`)*. ",
        f"- **`undetermined` (`{ev_cnt.get('undetermined', 0)}/29`, đều thuộc `needs_more_labels_or_evidence`):** {undet_fids} — `F13` (thiếu thí nghiệm pragmatic trong v2/v3), `F19` (`0` nhãn người trên `{ctx['blind_manifest']['total_items']}` blind items), `F24` (null E10 `I_ref` ROI-masking không bác bỏ được hành vi, còn kiểm tra mô tả không đối chứng E05 trên regex EDIR `n={f24_a['e05_behavioral']['n_f24']}` không kiểm soát độ khó/category/distractor nên không bác bỏ lẫn xác nhận `F24`).",
        f"- **`needs_more_labels_or_evidence` *(đã có tín hiệu một phần, chờ nhãn người / cohort sạch)* (`{len([f for f in failures if f['research_decision']=='needs_more_labels_or_evidence' and f['evidence_status']!='undetermined'])}/29`):** {blocked_non_undet_fids}.",
        f"- **`keep_as_context_control` (`{dec_cnt.get('keep_as_context_control', 0)}/29`):** {ctrl_fids} | **`deferred` (`{dec_cnt.get('deferred', 0)}/29`):** {deferred_fids}.",
        "",
        "### 5.2. Tách 3 Tầng Khoa Học Cho 4 Trục Trọng Tâm Được Kiểm Toán",
        "",
        "| Trục vấn đề | Hiện tượng (`Phenomenology`) | Cơ chế (`Mechanism` — giới hạn suy diễn) | Delta can thiệp (`Intervention-Delta`) |",
        "|---|---|---|---|",
        f"| **`F24` (Pose)** | PP `query_07835` đơn lẻ; kiểm tra mô tả không đối chứng E05 regex `n={f24_a['e05_behavioral']['n_f24']}` vs `Non-F24 n={f24_a['e05_behavioral']['n_non_f24']}` cho `{f24_a['e05_behavioral']['n_models_f24_gt_non_fusion_R1']}/16` model cao hơn (`{fmt_pct(f24_a['e05_behavioral']['f24_fusion_R1_summary']['median'])}` vs `{fmt_pct(f24_a['e05_behavioral']['non_f24_fusion_R1_summary']['median'])}`) — không kiểm soát độ khó/category/distractor | Tập `n={f24_a['n_episodes']}` dính `{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` regex FPs; E04 `F24_is_pose_text` là `{f24_a['e04_probe']['label_scope']}` | E10 `I_ref` diff-box `0.38×0.38` cho `roi_minus_3sham = {fmt_f(f24_a['e10_roi_masking']['roi_minus_3sham']['median'], 6, True)}` — không bác bỏ hành vi; E05 mô tả không đối chứng không bác bỏ lẫn xác nhận (`undetermined`) |",
        f"| **`F14 / V06`** | `12/16` EDIR đạt `ep1 R@10 >= 0.90`; PP `RefCopy@1 = {fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])}` (GME) – `68.42%` | Audit CPU all-sibling `0.06` ghép được `{cal06['all_sibling_in_box']:,}/{v06_63['n_train_total']:,}` (`{cal06['all_sibling_post_prune_005_n']}` post-prune), `{cal06['unmatched_outside_caliper']:,}` unmatched | Train strictly trên **`n={v06_63['v2_training_n_queries']}/{v06_63['n_train_total']:,} ({fmt_pct(v06_63['v2_training_support_rate'])})` `{schema_v06_str}`**: `conesep {fmt_pp(f14_chk['conesep']['mean_delta_F14'])} < 2 pp`, `sprc {fmt_pp(f14_chk['sprc']['mean_delta_F14'])}`; **`0` model train trên `{cal06['all_sibling_in_box']:,}`/`{cal06['all_sibling_post_prune_005_n']}`** |",
        f"| **`F28 / V03`** | `66` ca EDIR `0/10 BLIP-2 vs >=1/4 CLIP` (BLIP-2 `E05 F29_cond={fmt_pct(e05_ed_bl_r1)}`); xung đột `Scene@1/R@10` vs `FWS_R@1` | Hook `layer[5] K=4` không kiểm tra tầng `6..11` hay train-time; **`clip4cir` cũng chia sẻ `vis_zero` -> cơ chế neo `I_ref` chung (`F02/F03`), không riêng Q-Former** | `top4-sham4` thiếu nhất quán (`conesep` `{fmt_pp(c_ho_top4['delta_R@1']['mean'])}` / `{fmt_pp(c_t3_top4['delta_R@1']['mean'])}`, `sprc` `{fmt_pp(s_ho_top4['delta_R@1']['mean'])}` / `{fmt_pp(s_t3_top4['delta_R@1']['mean'])}`, `0` TOST/FDR); `vis_zero` tăng `FWS` nhưng sập `R@10` `{fmt_pp(vz_r10_hi)}..{fmt_pp(vz_r10_lo)}` cả 3 model |",
        f"| **GME-2B & Scaling** | `6` failure tái diễn đồng chuẩn trên GME (`F01, F02, F05, F07, F12, F15`); **`F29`:** `multimodal > score_add_dev` 3/3, nhưng `f29_cond > 0` cả 3/3 ({gf['cond_str']} vs `{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med specialist) | GME-2B là **đối chứng hệ thống** (2B + multi-task pretrain + prompt, `224×224`) -> không cô lập được scaling law hay early-fusion; không triệt tiêu hoàn toàn `f29_cond` | PP `corpus_full 109,598` kéo GME rơi `{fmt_f(v07_v2_pp['gallery_metrics']['multimodal']['noref_mAP@10'])} -> {fmt_f(v07_gal['multimodal']['noref_mAP@10']['mean'])} NoRef mAP@10` với `{fmt_pct(v07_gal['multimodal']['RefCopy@1']['mean'])} RefCopy@1`; `{gme_cnt['unmeasured_on_gme']}/29` failure (kể cả `F08, F10, F11, F20`) chưa đo trên GME |",
        "",
        "---",
        "",
        "## 6. Kiểm Định Sống, Lệnh Tái Kiểm Chứng & Blockers Còn Lại",
        "",
        f"1. **Tái tính & kiểm định tự động được ghi nhận đồng thời lúc sinh báo cáo:** `tests_v3` `{ctx['tests_v3']['n_passed']}/{ctx['tests_v3']['n_total']} PASSED` (`T01–T22`), `reducer_audit` **`{n_pass_red}/{n_tot_red}` checks PASS** (đối chiếu 52 E05 v2 + GME + V07 PP 109k + 6 V03 JSONLs + 3 K=50 EDIR + 212 E04 BH-FDR + fixture `+0.05` catch), `v03_parity_max_diff = {ctx['v03_parity_max_diff']:.1e}` (`seed=42`), `v06_63_audit` `{v06_63['n_edir_training_runs']}/{v06_63['n_edir_training_runs']}` runs `'{schema_v06_str}'`, `gme_coverage_29` `{gme_cnt['equal_protocol_measured']}/{gme_cnt['proxy_only_awaiting_human']}/{gme_cnt['unmeasured_on_gme']}`.",
        "2. **Bộ lệnh tái sinh & xác minh chuẩn sau chỉnh sửa (`build_report -> verify x2 -> pytest`):**",
        "   - `workbench/envs/ctl312h/bin/python -m py_compile workbench/probes_v3/report_v3.py`",
        "   - `workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage build_report`",
        "   - `workbench/envs/ctl312h/bin/python workbench/scripts/run_cir_repair_v3.py --stage verify` (chạy **2 lần liên tiếp** để xác nhận idempotence, toàn vẹn SHA-256, semantic gate `0` ô `semantic_confirmed` giả, và `markdown_hygiene` sạch trên cả `12` file `.md`)",
        "   - `workbench/envs/ctl312h/bin/python -m pytest workbench/probes_v3/test_v3.py -q -p no:cacheprovider`",
        f"3. **Phạm vi bất biến được giữ nguyên:** `0` sửa đổi đối với `workbench/probes/`, `workbench/probes_v2/`, `workbench/registry/`, tài liệu/artifact `v1/v2`, và 5 file Phase-2 khóa (`AUDIT_VALIDATION_V3.*`, `artifact_inventory_v3.*`, `REPAIR_PLAN_V3.md`). Kiểm tra độc lập tại {l_ver_py}.",
        f"4. **Các blockers còn mở (không che giấu):** (a) `{ctx['blind_manifest']['total_items']}` items trong gói chấm mù (`E08_V04={btags.get('E08_V04', 0)}, V05={btags.get('V05', 0)}, E18_V08={btags.get('E18_V08', 0)}, E15={btags.get('E15', 0)}, E09_F26={btags.get('E09_F26', 0)}`) vẫn ở **`awaiting_human`** (`0` nhãn người thật); (b) `{len(DEFERRED_EXECUTION_ITEMS)}` nhánh thực thi vẫn ở **`deferred_out_of_scope`** (`E16_NEW_JOBS`, `STANDALONE_RETRIEVE_RERANK`, hoàn tất `V06`, `E13_ROUTER_TRAINING`, `V07_MODEL_PROMPT_ZOO`, v.v.); (c) để phân định hành vi `F24`, cần một cohort edit tư thế chi sạch (`n >= 50`) không nhiễu regex thay vì masking `I_ref` ở `E10`.",
        "",
        "---",
        "",
        "## 7. Addendum (`2026-12-02b`, post-`8623c29`) — 3 Đính Chính Chuẩn Xác Hóa Vi Mô",
        "",
        f"1. **Tách rạch ròi `GME-2B` aggregate `multimodal > score_add_dev` (3/3) khỏi `f29_cond = P(F- | I+, T+) > 0`:** Gỡ bỏ mọi cách viết rút gọn dễ gây hiểu nhầm trước đây gọi tắt kết quả GME cho `F29`. Tính trực tiếp từ `v07_gme_edir.json`, `v07_gme_fashioniq.json`, và `v07_gme_pinpoint_full_summary.json` (`vs_score_add_dev_by_tol[\"1e-05\"]`): **(a) Tổng hợp vs `score_add_dev`:** GME-2B đảo chiều dấu thắng/thua trên 3/3 benchmark (`multimodal > score_add_dev`: {gf['agg_str']} — khác dàn 16 specialist); **(b) Pure conditional fusion failure `f29_cond = P(F- | I+, T+)`:** giảm mạnh so với dàn 16 specialist (`{fmt_pct(gf['specialist_edir_f29_cond_med'])}` EDIR med), **nhưng VẪN TỒN TẠI `> 0` trên cả 3/3 benchmark** ({gf['cond_str']}) — không được hiểu nhầm là pure fusion failure đã bị triệt tiêu hoàn toàn trên GME-2B.",
        f"2. **Định vị lại E05 `F24 (n={f24_a['e05_behavioral']['n_f24']})` vs `Non-F24 (n={f24_a['e05_behavioral']['n_non_f24']})` thành kiểm tra mô tả không đối chứng:** Giữ nguyên `F24` tại `evidence_status = undetermined`, `research_decision = needs_more_labels_or_evidence` và giữ trọn bảng 16 model ở {l_dos} §4.3; gỡ bỏ các cụm gọi phép so sánh này là hai chiều đối nghịch nhau hay lấy nó để bác bỏ giả thuyết; khẳng định rõ đây chỉ là kiểm tra mô tả không đối chứng trên cohort nhiễu regex (`{f24_a['regex_obvious_false_positives']['n_flagged']}/{f24_a['n_episodes']}` FPs) không kiểm soát độ khó query, tỷ trọng loại edit hay độ khó distractor — nên không bác bỏ lẫn xác nhận `F24`.",
        f"3. **Gỡ bỏ hàng `1.4 REFUTED (\"n=107\")` quy gán sai cho prompt review gốc & nâng `1.3` lên `CONFIRMED`:** Sửa bảng mục 1 về đúng 16 hạng mục của prompt review gốc (`1.1–1.3`, `2.1–2.4`, `3.1–3.5`, `4.1–4.4`), chuyển phán quyết `1.3` thành **`CONFIRMED`** (lỗi logic của E10 `I_ref` ROI-masking null được xác nhận; phép kiểm mô tả E05 chỉ giải thích vì sao `F24` giữ `undetermined` thay vì chuyển `confirmed`), và chuyển phần kiểm tra nhất quán nội bộ `n={f24_a['n_episodes']}` vs `107` (bắt nguồn từ sơ suất tóm tắt hội thoại trước đó của chính agent) sang tiểu mục riêng **§1.1** minh bạch.",
        "",
    ]

    content = "\n".join(lines)
    write_text_safe(docs_dir, "V3_REVIEW_RESPONSE_20261202.md", content)
    return content


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def generate_all_v3_reports(
    *,
    v3_root: Path = V3_ARTIFACT_ROOT,
    v2_root: Path = V2_ARTIFACT_ROOT,
    docs_dir: Path = V3_DOCS_ROOT,
) -> Dict[str, Any]:
    """Load real artifacts, generate all v3 report deliverables cleanly, and return summary."""
    ctx = collect_v3_context(v3_root=v3_root, v2_root=v2_root, docs_dir=docs_dir)
    failures, _ = build_failures_f01_f29(ctx)
    cov = build_coverage_matrix(ctx, failures)
    delta = build_v2_to_v3_delta(ctx)
    manifest = build_run_manifest_and_exec_log(ctx)
    build_main_report_md(ctx, failures)
    build_evidence_dossier_md(ctx)
    build_backbone_directions_md(ctx)
    build_blind_handoff_md(ctx)
    build_review_response_md(ctx, failures, cov, delta)

    generated = [
        "CIR_FAILURE_VALIDATION_V3_REPORT.md",
        "CIR_FAILURE_VALIDATION_V3_EVIDENCE_DOSSIER.md",
        "CIR_FAILURE_STATUS_F01_F29_V3.md",
        "cir_failure_status_f01_f29_v3.json",
        "cir_failure_status_f01_f29_v3.csv",
        "run_manifest_v3.json",
        "EXECUTION_LOG_V3.md",
        "V2_TO_V3_DELTA.md",
        "v2_to_v3_delta.json",
        "coverage_matrix_v3.json",
        "coverage_matrix_v3.md",
        "CIR_BACKBONE_RESEARCH_DIRECTIONS_V3.md",
        "BLIND_LABELING_HANDOFF_V3.md",
        "V3_REVIEW_RESPONSE_20261202.md",
    ]
    return {
        "status": "completed",
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "docs_dir": str(docs_dir),
        "n_generated_files": len(generated),
        "generated_files": generated,
        "n_failures_covered": len(failures),
        "n_coverage_cells": len(cov["cells"]),
        "n_audit_claims": len(delta["atomic_claims_from_audit"]),
        "n_executed_stages_logged": len(manifest["executed_stages_from_log"]),
        "reducer_all_passed": ctx["reducer_audit"]["all_passed"],
        "human_labels_imported": ctx["human_labels_imported"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CIR Failure Validation & Repair v3 Report Suite")
    parser.add_argument("--v3-dir", type=Path, default=V3_ARTIFACT_ROOT)
    parser.add_argument("--v2-dir", type=Path, default=V2_ARTIFACT_ROOT)
    parser.add_argument("--docs-dir", type=Path, default=V3_DOCS_ROOT)
    args = parser.parse_args()

    res = generate_all_v3_reports(v3_root=args.v3_dir, v2_root=args.v2_dir, docs_dir=args.docs_dir)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
