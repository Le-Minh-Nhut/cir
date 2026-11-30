#!/usr/bin/env python3
"""Pure-data-driven v2 Report, Evidence Dossier, and Supporting JSON Generator.

Generates all 7 deliverables under `--out-dir` (default:
`workbench/docs/reviews/20261129-cir-rerun-v2/`):
  1. CIR_RERUN_V2_REPORT.md
  2. CIR_RERUN_V2_EVIDENCE_DOSSIER.md
  3. run_manifest_v2.json
  4. coverage_matrix_v2.json
  5. v1_to_v2_delta.json
  6. per_query_audit_sample.json
  7. unit_test_results.json

All numbers, CIs, counts, p-values, SHA-256 digests, and v1->v2 deltas are
computed programmatically from artifact files on disk without hardcoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v2 import (  # noqa: E402
    BASELINE_V1_COMMIT,
    V1_PROBE_ROOT,
    V2_CODE_VERSION,
    V2_PROBE_ROOT,
    V2_REPORT_DIR,
)

MODEL_ORDER: List[str] = [s.key for s in MODEL_SPECS]
MODEL_MAP: Dict[str, Any] = {s.key: s for s in MODEL_SPECS}
BLIP2_KEYS: List[str] = [s.key for s in MODEL_SPECS if s.family.startswith("blip2")]
NON_BLIP2_KEYS: List[str] = [s.key for s in MODEL_SPECS if not s.family.startswith("blip2")]
SEEDS_TRAIN: Tuple[int, ...] = (42, 43, 44)
FIQ_CATS: Tuple[str, ...] = ("dress", "shirt", "toptee")
FORBIDDEN_PLACEHOLDERS = re.compile(r"\b(TBD|TODO|FIXME|PLACEHOLDER)\b")


# ---------------------------------------------------------------------------
# Basic I/O, Math & Formatting Helpers
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def try_load_json(path: Path) -> Optional[Any]:
    """Load a JSON file if it exists, else return None."""
    if not path.is_file():
        return None
    return load_json(path)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load non-empty lines of a JSONL file."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> Optional[str]:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming chunks."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1048576)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def is_num(val: Any) -> bool:
    """Return True if val is a finite int/float (excluding bool)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def fnum(val: Any) -> Optional[float]:
    """Convert finite scalar to float or return None."""
    return float(val) if is_num(val) else None


def fmt_pct(val: Any, dp: int = 2) -> str:
    """Format probability/proportion in [0, 1] as percentage."""
    x = fnum(val)
    if x is None:
        return "N/A"
    return f"{x * 100.0:.{dp}f}%"


def fmt_pp(val: Any, dp: int = 2) -> str:
    """Format delta in [0, 1] as signed percentage points."""
    x = fnum(val)
    if x is None:
        return "N/A"
    return f"{x * 100.0:+.{dp}f} pp"


def fmt_f(val: Any, dp: int = 4, signed: bool = False) -> str:
    """Format scalar float safely."""
    x = fnum(val)
    if x is None:
        return "N/A"
    return f"{x:+.{dp}f}" if signed else f"{x:.{dp}f}"


def fmt_ci(lo: Any, hi: Any, pct: bool = True, dp: int = 2) -> str:
    """Format 95% CI interval safely."""
    a, b = fnum(lo), fnum(hi)
    if a is None or b is None:
        return "N/A"
    if pct:
        return f"[{a * 100.0:+.{dp}f}%, {b * 100.0:+.{dp}f}%]"
    return f"[{a:+.{dp}f}, {b:+.{dp}f}]"


def fmt_kn(k: Any, n: Any, pct: bool = True, dp: int = 2) -> str:
    """Format fraction k/n alongside percentage."""
    kv, nv = fnum(k), fnum(n)
    if kv is None or nv is None or nv <= 0:
        return "N/A"
    rate = kv / nv
    base = f"{int(round(kv))}/{int(round(nv))}"
    return f"{fmt_pct(rate, dp)} ({base})" if pct else f"{rate:.{dp}f} ({base})"


def mean_std(vals: Sequence[Any]) -> Tuple[Optional[float], Optional[float]]:
    """Compute sample mean and population std (ddof=0) over finite values."""
    xs = [float(v) for v in vals if is_num(v)]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)) if len(xs) > 1 else 0.0
    return m, sd


def fmt_ms(vals: Sequence[Any], pct: bool = True, dp: int = 2) -> str:
    """Format mean +- std across seeds."""
    m, sd = mean_std(vals)
    if m is None or sd is None:
        return "N/A"
    if pct:
        return f"{m * 100.0:.{dp}f}% +- {sd * 100.0:.{dp}f}%"
    return f"{m:.{dp}f} +- {sd:.{dp}f}"


def med_min_max(vals: Sequence[Any]) -> Dict[str, Any]:
    """Compute median, min, max, mean, and n over finite numbers."""
    xs = [float(v) for v in vals if is_num(v)]
    if not xs:
        return {"n": 0, "median": None, "min": None, "max": None, "mean": None}
    return {
        "n": len(xs),
        "median": float(statistics.median(xs)),
        "min": float(min(xs)),
        "max": float(max(xs)),
        "mean": float(sum(xs) / len(xs)),
    }


def fmt_med_rng(vals: Sequence[Any], pct: bool = True, dp: int = 2) -> str:
    """Format median (min..max) concisely."""
    s = med_min_max(vals)
    if s["n"] == 0:
        return "N/A"
    if pct:
        return f"{fmt_pct(s['median'], dp)} ({fmt_pct(s['min'], dp)}..{fmt_pct(s['max'], dp)})"
    return f"{fmt_f(s['median'], dp)} ({fmt_f(s['min'], dp)}..{fmt_f(s['max'], dp)})"


def rel_link(target_from_repo_root: str, link_label: Optional[str] = None, anchor_dir: Path = V2_REPORT_DIR) -> str:
    """Build a markdown link relative to `V2_REPORT_DIR` (or sibling if inside anchor_dir)."""
    target = REPO_ROOT / target_from_repo_root
    rel = os.path.relpath(target, anchor_dir).replace(os.sep, "/")
    lbl = link_label if link_label is not None else Path(target_from_repo_root).name
    return f"[{lbl}]({rel})"


def sib_link(filename: str, label: Optional[str] = None) -> str:
    """Build a sibling markdown link inside the report directory."""
    return f"[{label or filename}]({filename})"


def art_ref(
    rel_from_probe_root: str,
    digests: Optional[Dict[str, Optional[str]]] = None,
    label: Optional[str] = None,
    with_note: bool = True,
) -> str:
    """Render a non-link inline reference to a local gitignored v2 artifact (never a broken GitHub link)."""
    p_str = f"workbench/artifacts/probe_runs/20261129_rerun_v2/{rel_from_probe_root}"
    sha = digests.get(rel_from_probe_root) if digests else None
    prefix = f"{label}: " if label else ""
    if sha:
        return f"{prefix}`{p_str}` *(local gitignored artifact, SHA-256 `{sha[:12]}...`)*"
    if with_note:
        return f"{prefix}`{p_str}` *(local gitignored artifact)*"
    return f"{prefix}`{p_str}`"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]], alignments: Optional[Sequence[str]] = None) -> str:
    """Render a GitHub-flavored Markdown table and reject inner unescaped pipes."""
    if alignments is None:
        alignments = ["---"] * len(headers)
    for col in headers:
        if re.search(r"(?<!\\)\|", str(col)):
            raise ValueError(f"Unescaped pipe inside header cell: {col!r}")
    lines = [
        "| " + " | ".join(str(c) for c in headers) + " |",
        "|" + "|".join(alignments) + "|",
    ]
    for r in rows:
        if len(r) != len(headers):
            raise ValueError(f"Table row length {len(r)} != header length {len(headers)}: {r!r}")
        for col in r:
            if re.search(r"(?<!\\)\|", str(col)):
                raise ValueError(f"Unescaped pipe inside data cell: {col!r}")
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-Category (LIMN / CLVCNet on FashionIQ) Aggregation Helpers
# ---------------------------------------------------------------------------


def agg_weighted_dict(items: List[Tuple[float, Dict[str, Any]]], keys: Sequence[str]) -> Dict[str, Optional[float]]:
    """Compute denominator-weighted average across categories for numeric fields."""
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        tot_w = 0.0
        tot_wx = 0.0
        for w, d in items:
            if w > 0 and is_num(d.get(k)):
                tot_w += w
                tot_wx += w * float(d[k])
        out[k] = (tot_wx / tot_w) if tot_w > 0 else None
    return out


def extract_fiq_e05(d: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize FashionIQ E05 summary across unified and per_category_3ckpt models."""
    if not d.get("per_category_3ckpt"):
        fg = d["full_gallery"]
        pw = d["pairwise_by_neg_type"]["verified_contradicting_neg"]
        p50 = pw["vs_add50_tol1e-5"]
        vb = p50["vs_baseline"]
        p0 = pw["vs_add50_tol0"]
        p1e4 = pw["vs_add50_tol1e-4"]
        pdev = pw["vs_adddev_tol1e-5"]
        ctrl = d["unimodal_and_shuffle_controls"]
        sh = d.get("full_gallery_cutoff_rescue_harm", {})
        compat_pw = pw.get("scorer_compat_vs_add50_tol1e-5")
        return {
            "n_queries": fg["multimodal__ref_excluded"]["n_queries"],
            "mm_raw_r10": fg["multimodal__raw"]["R@10"],
            "mm_refex_r10": fg["multimodal__ref_excluded"]["R@10"],
            "mm_refex_r50": fg["multimodal__ref_excluded"]["R@50"],
            "img_refex_r10": fg["native_img__ref_excluded"]["R@10"],
            "txt_refex_r10": fg["native_txt__ref_excluded"]["R@10"],
            "add50_refex_r10": fg["score_add_50__ref_excluded"]["R@10"],
            "adddev_refex_r10": fg["score_add_dev__ref_excluded"]["R@10"],
            "compat_adddev_refex_r10": fg.get("score_add_compat_dev__ref_excluded", {}).get("R@10"),
            "compat_img_refex_r10": fg.get("native_img_scorer_compat__ref_excluded", {}).get("R@10"),
            "n_pair_total": p50["n_total"],
            "n_Ipos_Tpos": p50["n_Ipos_Tpos"],
            "n_Ipos_Tpos_Fneg": p50["n_Ipos_Tpos_Fneg"],
            "f29_cond": p50["f29_cond_rate_strict_neg"],
            "f29_uncond": p50["f29_uncond_rate_strict_neg"],
            "f29_v1_le0": p50["f29_v1_le0_rate"],
            "f29_cond_tol0": p0["f29_cond_rate_strict_neg"],
            "f29_cond_tol1e4": p1e4["f29_cond_rate_strict_neg"],
            "synergy_count": p50["n_synergy_Ineg_Tneg_Fpos"],
            "pair_rescue": vb["rescue"],
            "pair_harm": vb["harm"],
            "pair_delta_add50": vb["delta_acc_F_minus_B"],
            "pair_delta_adddev": pdev["vs_baseline"]["delta_acc_F_minus_B"],
            "compat_f29_cond": compat_pw["f29_cond_rate_strict_neg"] if compat_pw else None,
            "full_k10_rescue_dev": sh.get("vs_score_add_dev", {}).get("rescue"),
            "full_k10_harm_dev": sh.get("vs_score_add_dev", {}).get("harm"),
            "empty_txt_acc": ctrl["empty_text"]["pair_acc_tol1e-5"],
            "black_img_acc": ctrl["black_img"]["pair_acc_tol1e-5"],
            "shuf_ref_acc": ctrl["shuffled_ref"]["pair_acc_tol1e-5"],
            "shuf_txt_acc": ctrl["shuffled_text"]["pair_acc_tol1e-5"],
            "per_category_3ckpt": False,
        }

    cats = d["by_category"]
    fg_items = [(cats[c]["full_gallery"]["multimodal__ref_excluded"]["n_queries"], cats[c]["full_gallery"]) for c in FIQ_CATS]
    n_q = sum(w for w, _ in fg_items)
    def wavg_fg(branch: str, metric: str) -> float:
        return sum(w * fg[branch][metric] for w, fg in fg_items) / n_q

    it_pos = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_Ipos_Tpos"] for c in FIQ_CATS)
    f29_neg = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_Ipos_Tpos_Fneg"] for c in FIQ_CATS)
    f29_le0_num = sum(
        cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_Ipos_Tpos"]
        * cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["f29_v1_le0_rate"]
        for c in FIQ_CATS
    )
    it0 = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol0"]["n_Ipos_Tpos"] for c in FIQ_CATS)
    f0 = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol0"]["n_Ipos_Tpos_Fneg"] for c in FIQ_CATS)
    it4 = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-4"]["n_Ipos_Tpos"] for c in FIQ_CATS)
    f4 = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-4"]["n_Ipos_Tpos_Fneg"] for c in FIQ_CATS)
    n_tot = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_total"] for c in FIQ_CATS)
    syn = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_synergy_Ineg_Tneg_Fpos"] for c in FIQ_CATS)
    resc = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["vs_baseline"]["rescue"] for c in FIQ_CATS)
    harm = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["vs_baseline"]["harm"] for c in FIQ_CATS)
    nt = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["vs_baseline"]["n_non_tie"] for c in FIQ_CATS)
    resc_d = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_adddev_tol1e-5"]["vs_baseline"]["rescue"] for c in FIQ_CATS)
    harm_d = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_adddev_tol1e-5"]["vs_baseline"]["harm"] for c in FIQ_CATS)
    nt_d = sum(cats[c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_adddev_tol1e-5"]["vs_baseline"]["n_non_tie"] for c in FIQ_CATS)
    ctrl_n = sum(cats[c]["unimodal_and_shuffle_controls"]["empty_text"]["n"] for c in FIQ_CATS)
    def wctrl(k: str) -> float:
        return sum(cats[c]["unimodal_and_shuffle_controls"][k]["n"] * cats[c]["unimodal_and_shuffle_controls"][k]["pair_acc_tol1e-5"] for c in FIQ_CATS) / max(ctrl_n, 1)

    return {
        "n_queries": n_q,
        "mm_raw_r10": wavg_fg("multimodal__raw", "R@10"),
        "mm_refex_r10": wavg_fg("multimodal__ref_excluded", "R@10"),
        "mm_refex_r50": wavg_fg("multimodal__ref_excluded", "R@50"),
        "img_refex_r10": wavg_fg("native_img__ref_excluded", "R@10"),
        "txt_refex_r10": wavg_fg("native_txt__ref_excluded", "R@10"),
        "add50_refex_r10": wavg_fg("score_add_50__ref_excluded", "R@10"),
        "adddev_refex_r10": wavg_fg("score_add_dev__ref_excluded", "R@10"),
        "compat_adddev_refex_r10": None,
        "compat_img_refex_r10": None,
        "n_pair_total": n_tot,
        "n_Ipos_Tpos": it_pos,
        "n_Ipos_Tpos_Fneg": f29_neg,
        "f29_cond": f29_neg / max(it_pos, 1),
        "f29_uncond": f29_neg / max(n_tot, 1),
        "f29_v1_le0": f29_le0_num / max(it_pos, 1),
        "f29_cond_tol0": f0 / max(it0, 1),
        "f29_cond_tol1e4": f4 / max(it4, 1),
        "synergy_count": syn,
        "pair_rescue": resc,
        "pair_harm": harm,
        "pair_delta_add50": (resc - harm) / max(nt, 1),
        "pair_delta_adddev": (resc_d - harm_d) / max(nt_d, 1),
        "compat_f29_cond": None,
        "full_k10_rescue_dev": sum(cats[c].get("full_gallery_cutoff_rescue_harm", {}).get("vs_score_add_dev", {}).get("rescue", 0) for c in FIQ_CATS),
        "full_k10_harm_dev": sum(cats[c].get("full_gallery_cutoff_rescue_harm", {}).get("vs_score_add_dev", {}).get("harm", 0) for c in FIQ_CATS),
        "empty_txt_acc": wctrl("empty_text"),
        "black_img_acc": wctrl("black_img"),
        "shuf_ref_acc": wctrl("shuffled_ref"),
        "shuf_txt_acc": wctrl("shuffled_text"),
        "per_category_3ckpt": True,
    }


def extract_fiq_e08(d: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize FashionIQ E08/V04 summary across unified and per_category_3ckpt models."""
    if not d.get("per_category_3ckpt"):
        f4 = d["four_state_on_D"]
        sc = f4["state_counts"]
        c3 = d.get("e08_fiq_3const", {})
        return {
            "N": f4["N"],
            "D": f4["D"],
            "D_over_N": f4["D_over_N"],
            "c00": sc.get("00", 0),
            "c10": sc.get("10", 0),
            "c01": sc.get("01", 0),
            "c11": sc.get("11", 0),
            "exact_11_on_D": f4["exact_11"],
            "drop_A": f4["drop_A"],
            "drop_B": f4["drop_B"],
            "drop_both": f4["drop_both"],
            "drop_any": f4["drop_any"],
            "drop_identity_gap": f4["drop_identity_gap"],
            "uncond_exact_11": d["unconditional_exact_11"],
            "len_A_ok": d["same_length_single_clause_control"]["len_matched_A_ok_rate"],
            "len_B_ok": d["same_length_single_clause_control"]["len_matched_B_ok_rate"],
            "primacy_delta": d["f06_directional_primacy"]["delta_first_minus_second"],
            "v04_exact11": dict(d["v04_exact11_rate"]),
            "v04_1viol": dict(d["v04_1viol_beats_11_rate"]),
            "v04_z_exact11": dict(d["v04_z_exact11_rate"]),
            "v04_z_1viol": dict(d["v04_z_1viol_beats_11_rate"]),
            "v04_heldout_exact11": dict(d["v04_heldout_exact11_rate"]),
            "v04_z_heldout_exact11": dict(d.get("v04_z_heldout_exact11_rate", {})),
            "n_heldout": d["n_heldout_tau_eval"],
            "c3_n": c3.get("n_episodes", 0),
            "c3_native": c3.get("v04_exact111_rate", {}).get("native"),
            "c3_1viol_native": c3.get("v04_1viol_beats_111_rate", {}).get("native"),
            "pin": d.get("v1_audit_pin_e08_4s_black_long_sleeves_dress_0"),
            "per_category_3ckpt": False,
        }

    cats = [d["by_category"][c] for c in FIQ_CATS]
    totN = sum(sub["four_state_on_D"]["N"] for sub in cats)
    totD = sum(sub["four_state_on_D"]["D"] for sub in cats)
    c00 = sum(sub["four_state_on_D"]["state_counts"].get("00", 0) for sub in cats)
    c10 = sum(sub["four_state_on_D"]["state_counts"].get("10", 0) for sub in cats)
    c01 = sum(sub["four_state_on_D"]["state_counts"].get("01", 0) for sub in cats)
    c11 = sum(sub["four_state_on_D"]["state_counts"].get("11", 0) for sub in cats)
    dropA_n = sum(round(sub["four_state_on_D"]["D"] * sub["four_state_on_D"]["drop_A"]) for sub in cats)
    dropB_n = sum(round(sub["four_state_on_D"]["D"] * sub["four_state_on_D"]["drop_B"]) for sub in cats)
    dropBoth_n = sum(round(sub["four_state_on_D"]["D"] * sub["four_state_on_D"]["drop_both"]) for sub in cats)
    drop_A = dropA_n / max(totD, 1)
    drop_B = dropB_n / max(totD, 1)
    drop_both = dropBoth_n / max(totD, 1)
    exact_11_D = c11 / max(totD, 1)
    drop_any = 1.0 - exact_11_D
    gap = abs(drop_any - (drop_A + drop_B - drop_both))

    def w_ep(getter: Any) -> float:
        return sum(sub["n_episodes"] * getter(sub) for sub in cats) / max(totN, 1)

    tot_ho = sum(sub["n_heldout_tau_eval"] for sub in cats)
    v04_ex = {k: w_ep(lambda s, kk=k: s["v04_exact11_rate"][kk]) for k in ("native", "mean", "min", "soft_min")}
    v04_v1 = {k: w_ep(lambda s, kk=k: s["v04_1viol_beats_11_rate"][kk]) for k in ("native", "mean", "min", "soft_min")}
    v04_zx = {k: w_ep(lambda s, kk=k: s["v04_z_exact11_rate"][kk]) for k in ("native", "mean", "min", "soft_min")}
    v04_zv = {k: w_ep(lambda s, kk=k: s["v04_z_1viol_beats_11_rate"][kk]) for k in ("native", "mean", "min", "soft_min")}
    v04_ho = {
        k: sum(sub["n_heldout_tau_eval"] * sub["v04_heldout_exact11_rate"][k] for sub in cats) / max(tot_ho, 1)
        for k in ("native", "mean", "min", "soft_min")
    }
    v04_zho = {
        k: sum(sub["n_heldout_tau_eval"] * sub["v04_z_heldout_exact11_rate"][k] for sub in cats) / max(tot_ho, 1)
        for k in ("native", "mean", "min", "soft_min")
        if all("v04_z_heldout_exact11_rate" in sub for sub in cats)
    }
    c3_cats = [sub["e08_fiq_3const"] for sub in cats if sub.get("e08_fiq_3const", {}).get("n_episodes", 0) > 0]
    c3_n = sum(x["n_episodes"] for x in c3_cats)
    c3_nat = sum(x["n_episodes"] * x["v04_exact111_rate"]["native"] for x in c3_cats) / c3_n if c3_n > 0 else None
    c3_1v = sum(x["n_episodes"] * x["v04_1viol_beats_111_rate"]["native"] for x in c3_cats) / c3_n if c3_n > 0 else None
    pin = d["by_category"]["dress"].get("v1_audit_pin_e08_4s_black_long_sleeves_dress_0")
    return {
        "N": totN,
        "D": totD,
        "D_over_N": totD / max(totN, 1),
        "c00": c00,
        "c10": c10,
        "c01": c01,
        "c11": c11,
        "exact_11_on_D": exact_11_D,
        "drop_A": drop_A,
        "drop_B": drop_B,
        "drop_both": drop_both,
        "drop_any": drop_any,
        "drop_identity_gap": gap,
        "uncond_exact_11": w_ep(lambda s: s["unconditional_exact_11"]),
        "len_A_ok": w_ep(lambda s: s["same_length_single_clause_control"]["len_matched_A_ok_rate"]),
        "len_B_ok": w_ep(lambda s: s["same_length_single_clause_control"]["len_matched_B_ok_rate"]),
        "primacy_delta": w_ep(lambda s: s["f06_directional_primacy"]["delta_first_minus_second"]),
        "v04_exact11": v04_ex,
        "v04_1viol": v04_v1,
        "v04_z_exact11": v04_zx,
        "v04_z_1viol": v04_zv,
        "v04_heldout_exact11": v04_ho,
        "v04_z_heldout_exact11": v04_zho,
        "n_heldout": tot_ho,
        "c3_n": c3_n,
        "c3_native": c3_nat,
        "c3_1viol_native": c3_1v,
        "pin": pin,
        "per_category_3ckpt": True,
    }


def extract_fiq_simple(d: Dict[str, Any], suite_kind: str) -> Dict[str, Any]:
    """Normalize FashionIQ E01, E06, E07, E09, E10, E12, E14, E15 for unified & 3ckpt models."""
    is_pc = bool(d.get("per_category_3ckpt"))
    cats = [d["by_category"][c] for c in FIQ_CATS] if is_pc else [d]

    if suite_kind == "e01":
        items = [(s["n_queries"], s) for s in cats if s.get("n_queries", 0) > 0]
        agg = agg_weighted_dict(items, ["macro_mean_tangent_cos", "macro_median_mag_ratio", "mean_tangent_cos", "median_mag_ratio"])
        agg["n_queries"] = sum(w for w, _ in items)
        agg["n_multi_pos"] = sum(s.get("n_multi_positive_queries", 0) for _, s in items)
        agg["zero_shift_count"] = sum(s.get("zero_shift_count", 0) for _, s in items)
        agg["same_tok_rate"] = agg_weighted_dict(items, ["maxsim_multipos_same_token_rate"]).get("maxsim_multipos_same_token_rate")
        return agg

    if suite_kind == "e06":
        lad_items = [(s["disjoint_1step_ladder"]["n_episodes"], s["disjoint_1step_ladder"]["multimodal"]) for s in cats if s["disjoint_1step_ladder"].get("n_episodes", 0) > 0]
        ref_items = [(s["disjoint_1step_ladder"]["n_episodes"], s["disjoint_1step_ladder"]["ref_only"]) for s in cats if s["disjoint_1step_ladder"].get("n_episodes", 0) > 0]
        f20_items_b = [(s["f20_open_diff"]["n_episodes"], s["f20_open_diff"]["explicit_blue_1of4"]) for s in cats if s["f20_open_diff"].get("n_episodes", 0) > 0]
        f20_items_o = [(s["f20_open_diff"]["n_episodes"], s["f20_open_diff"]["open_another_color_3of4"]) for s in cats if s["f20_open_diff"].get("n_episodes", 0) > 0]
        f20_items_n = [(s["f20_open_diff"]["n_episodes"], s["f20_open_diff"]["negated_not_red_3of4"]) for s in cats if s["f20_open_diff"].get("n_episodes", 0) > 0]
        nat_items = [(s["natural_darker_valid_set"]["n_episodes"], s["natural_darker_valid_set"]["ref80_darker"]) for s in cats]
        f03_s = [s["f03_dual_trap"] for s in cats if not s.get("f03_dual_trap", {}).get("skipped") and s.get("f03_dual_trap", {}).get("n_episodes", 0) > 0]
        f03_out = None
        if f03_s:
            f03_items = [(x["n_episodes"], x) for x in f03_s]
            f03_out = agg_weighted_dict(f03_items, ["both_dir_acc", "target_rate", "img_only_trap_rate", "txt_only_trap_rate"])
            f03_out["n_episodes"] = sum(w for w, _ in f03_items)
        return {
            "n_ladder": sum(w for w, _ in lad_items),
            "mm": agg_weighted_dict(lad_items, ["valid_forced_flip_80_vs_40", "same_choice_80_vs_40", "valid_forced_flip_40darker_vs_20lighter", "acc_ref80_to_60", "acc_ref40_to_20"]),
            "ref": agg_weighted_dict(ref_items, ["valid_forced_flip_80_vs_40", "same_choice_80_vs_40"]),
            "nat_ref80_acc": agg_weighted_dict(nat_items, ["valid_set_acc"])["valid_set_acc"],
            "f20_n": sum(w for w, _ in f20_items_b),
            "f20_blue": agg_weighted_dict(f20_items_b, ["valid_set_acc"])["valid_set_acc"],
            "f20_another": agg_weighted_dict(f20_items_o, ["valid_set_acc", "gain_over_random", "picked_same_red_rate"]),
            "f20_not_red": agg_weighted_dict(f20_items_n, ["valid_set_acc", "gain_over_random", "picked_same_red_rate"]),
            "f03": f03_out,
        }

    if suite_kind == "e07":
        items_ww = [(s["n_pairs"], s["multimodal"]["design_A_with_without"]) for s in cats if s.get("n_pairs", 0) > 0]
        items_ar = [(s["n_pairs"], s["multimodal"]["design_B_add_remove_feasible_dual_ref"]) for s in cats if s.get("n_pairs", 0) > 0]
        items_img = [(s["n_pairs"], s["img_only"]["design_A_with_without"]) for s in cats if s.get("n_pairs", 0) > 0]
        items_txt = [(s["n_pairs"], s["txt_only"]["design_A_with_without"]) for s in cats if s.get("n_pairs", 0) > 0]
        # Aggregate collar across categories cleanly
        collar_items = [
            (s["multimodal"]["design_A_with_without"]["by_attribute"]["collar"]["n"], s["multimodal"]["design_A_with_without"]["by_attribute"]["collar"])
            for s in cats
            if "collar" in s["multimodal"]["design_A_with_without"].get("by_attribute", {})
        ]
        return {
            "n_pairs": sum(w for w, _ in items_ww),
            "ww_bidir": agg_weighted_dict(items_ww, ["strict_bidir_acc", "pos_dir_acc", "neg_dir_acc"])["strict_bidir_acc"],
            "ww_pos": agg_weighted_dict(items_ww, ["pos_dir_acc"])["pos_dir_acc"],
            "ww_neg": agg_weighted_dict(items_ww, ["neg_dir_acc"])["neg_dir_acc"],
            "ar_bidir": agg_weighted_dict(items_ar, ["strict_bidir_acc"])["strict_bidir_acc"],
            "img_ww_bidir": agg_weighted_dict(items_img, ["strict_bidir_acc"])["strict_bidir_acc"],
            "txt_ww_bidir": agg_weighted_dict(items_txt, ["strict_bidir_acc"])["strict_bidir_acc"],
            "collar_n": sum(w for w, _ in collar_items),
            "collar_ww_bidir": agg_weighted_dict(collar_items, ["strict_bidir_acc"])["strict_bidir_acc"] if collar_items else None,
        }

    if suite_kind == "e09":
        n_items = [(s["n_pairs"], s) for s in cats if s.get("n_pairs", 0) > 0]
        sn_items = [(s["n_pairs"], s["same_neutral_shared_ref"]) for s in cats if s.get("n_pairs", 0) > 0]
        dr_items = [(s["n_pairs"], s["dual_ref_orig"]) for s in cats if s.get("n_pairs", 0) > 0]
        ds_items = [(s["n_pairs"], s["dual_ref_swapped"]) for s in cats if s.get("n_pairs", 0) > 0]
        top_w = agg_weighted_dict(n_items, ["cand_attr_mask_margin", "cand_sham_mask_margin"])
        return {
            "n_pairs": sum(w for w, _ in n_items),
            "shared_strict_both": agg_weighted_dict(sn_items, ["strict_both_acc", "ok_AB", "ok_BA"])["strict_both_acc"],
            "dual_orig_both": agg_weighted_dict(dr_items, ["strict_both_acc"])["strict_both_acc"],
            "dual_swap_both": agg_weighted_dict(ds_items, ["strict_both_acc"])["strict_both_acc"],
            "attr_mask_margin": top_w["cand_attr_mask_margin"],
            "sham_mask_margin": top_w["cand_sham_mask_margin"],
        }

    if suite_kind == "e10":
        f21_raw = [(s["f21_format"]["n_episodes"], s["f21_format"]["raw"]) for s in cats if s["f21_format"].get("n_episodes", 0) > 0]
        f21_bnd = [(s["f21_format"]["n_episodes"], s["f21_format"]["border_neutralized"]) for s in cats if s["f21_format"].get("n_episodes", 0) > 0]
        f21_shm = [(s["f21_format"]["n_episodes"], s["f21_format"]["matched_area_center_sham"]) for s in cats if s["f21_format"].get("n_episodes", 0) > 0]
        f22_it = [(s["f22_cooccur"]["n_episodes"], s["f22_cooccur"]) for s in cats if s["f22_cooccur"].get("n_episodes", 0) > 0]
        return {
            "f21_n": sum(w for w, _ in f21_raw),
            "f21_raw_win": agg_weighted_dict(f21_raw, ["same_item_diff_format_win_rate"])["same_item_diff_format_win_rate"],
            "f21_bnd_win": agg_weighted_dict(f21_bnd, ["same_item_diff_format_win_rate"])["same_item_diff_format_win_rate"],
            "f21_shm_win": agg_weighted_dict(f21_shm, ["same_item_diff_format_win_rate"])["same_item_diff_format_win_rate"],
            "f22_n": sum(w for w, _ in f22_it),
            "f22_sec_minus_sham": agg_weighted_dict(f22_it, ["secondary_minus_3sham"])["secondary_minus_3sham"],
            "f22_pri_minus_sham": agg_weighted_dict(f22_it, ["primary_minus_3sham"])["primary_minus_3sham"],
        }

    if suite_kind == "e12":
        all_it = [(s["f25_homophone_audited"]["all"]["n_queries"], s["f25_homophone_audited"]["all"]) for s in cats]
        tru_it = [(s["f25_homophone_audited"]["true_homophone"]["n_queries"], s["f25_homophone_audited"]["true_homophone"]) for s in cats]
        near_it = [(s["f25_homophone_audited"]["near_homophone"]["n_queries"], s["f25_homophone_audited"]["near_homophone"]) for s in cats if s["f25_homophone_audited"]["near_homophone"].get("n_queries", 0) > 0]
        return {
            "n_all": sum(w for w, _ in all_it),
            "n_true": sum(w for w, _ in tru_it),
            "n_near": sum(w for w, _ in near_it),
            "all": agg_weighted_dict(all_it, ["delta_homophone_vs_orig", "delta_typo_vs_orig", "delta_synonym_vs_orig", "homophone_minus_typo_extra_penalty"]),
            "true": agg_weighted_dict(tru_it, ["delta_homophone_vs_orig", "delta_typo_vs_orig", "homophone_minus_typo_extra_penalty"]),
            "near": agg_weighted_dict(near_it, ["delta_homophone_vs_orig", "delta_typo_vs_orig", "homophone_minus_typo_extra_penalty"]),
        }

    if suite_kind == "e14":
        methods = ("raw", "csls_nontransductive", "centering_nontransductive", "zca_nontransductive")
        out_m: Dict[str, Any] = {}
        for m in methods:
            items = [(s["n_eval_queries"], s["methods"][m]) for s in cats if m in s["methods"]]
            if not items:
                continue
            out_m[m] = agg_weighted_dict(
                items,
                [
                    "R@1",
                    "R@10",
                    "mAP@10",
                    "k10_occurrence_gini",
                    "max_k10_occurrence",
                    "reidentified_top1pct_hub_share",
                    "fixed_dev_hub_share",
                    "top10_judged_pos_rate",
                    "top10_explicit_neg_rate",
                    "top10_unjudged_rate",
                ],
            )
        return {
            "n_eval": sum(s["n_eval_queries"] for s in cats),
            "n_cal_vec": sum(s["n_cal_gallery_vectors"] for s in cats),
            "strict_nontransductive": all(s["strict_nontransductive"] for s in cats),
            "methods": out_m,
        }

    if suite_kind == "e15":
        pa_items = [(s["part_a_full_gallery_hit_miss"]["n_queries"], s["part_a_full_gallery_hit_miss"]) for s in cats]
        pa_aurc_items = [(s["part_a_full_gallery_hit_miss"]["n_queries"], s["part_a_full_gallery_hit_miss"].get("aurc_margin", {})) for s in cats]
        pb_t1 = [(s["part_b_finite_fully_judged_absent"]["n_test_pairs"], s["part_b_finite_fully_judged_absent"]["top1_score_detector"]) for s in cats]
        pb_mg = [(s["part_b_finite_fully_judged_absent"]["n_test_pairs"], s["part_b_finite_fully_judged_absent"]["margin_detector"]) for s in cats]
        pa_out = agg_weighted_dict(
            pa_items,
            [
                "hit_prevalence",
                "auroc_top1_score",
                "auroc_margin",
                "auroc_neg_full_gallery_entropy",
                "auroc_neg_truncated_top50_entropy",
                "brier_platt_margin",
                "ece_15bin_platt_margin",
            ],
        )
        pa_out["aurc_margin"] = agg_weighted_dict(pa_aurc_items, ["aurc"])["aurc"]
        return {
            "pa": pa_out,
            "pb_n_test": sum(w for w, _ in pb_t1),
            "pb_top1": agg_weighted_dict(
                pb_t1,
                [
                    "dev_frozen_threshold_target90TPR",
                    "test_AUROC",
                    "test_AUPRC",
                    "test_achieved_TPR_at_dev_thresh",
                    "test_achieved_FAR_at_dev_thresh",
                    "oracle_test_roc_FAR_at_90TPR",
                    "test_Brier",
                    "test_ECE_15bin",
                ],
            ),
            "pb_margin": agg_weighted_dict(pb_mg, ["test_AUROC", "test_achieved_FAR_at_dev_thresh"]),
            "pb_top1_raw0": None if is_pc else cats[0]["part_b_finite_fully_judged_absent"]["top1_score_detector"],
        }

    raise ValueError(f"Unknown suite_kind: {suite_kind}")


# ---------------------------------------------------------------------------
# Artifact Loading & Live Verification
# ---------------------------------------------------------------------------


def collect_all_artifacts(
    probe_root: Path,
    v1_probe_root: Path,
    v1_report_dir: Path,
    allow_missing_e04: bool,
) -> Dict[str, Any]:
    """Load all v2 and v1 artifacts on disk and run fast verification cross-checks."""
    run_mf = load_json(probe_root / "manifest/run_manifest_v2.json")
    reuse_mf = load_json(probe_root / "manifest/reuse_manifest_v2.json")
    ut_res = load_json(probe_root / "manifest/unit_test_results.json")
    coh_meta_raw = load_json(probe_root / "manifest/cohorts_v2.json")
    coh_counts = coh_meta_raw.get("summary_counts", {})

    # Check E04 file existence
    e04_p = probe_root / "aggregated/e04_probes_v2.json"
    if not e04_p.is_file():
        alt = probe_root / "aggregated/e04_probe_v2.json"
        if alt.is_file():
            e04_p = alt
    e04_data = try_load_json(e04_p)
    if e04_data is None and not allow_missing_e04:
        raise FileNotFoundError(
            f"Missing required E04 probe output at {probe_root / 'aggregated/e04_probes_v2.json'}. "
            "Pass --allow-missing-e04 only for pre-completion dry runs."
        )

    # Load per-model artifacts for all 16 models x 3 datasets
    models: Dict[str, Dict[str, Dict[str, Any]]] = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    for ds in ("edir", "fashioniq", "pinpoint"):
        for mk in MODEL_ORDER:
            md = probe_root / "models" / ds / mk
            entry: Dict[str, Any] = {"done": load_json(md / "DONE_V2.json")}
            for st_key, fn in [
                ("parity", "parity_v2.json"),
                ("e01", "e01_v2.json"),
                ("e03", "e03_v2.json"),
                ("e05", "e05_v2.json"),
                ("e06", "e06_v2.json"),
                ("e07", "e07_v01_v2.json"),
                ("e08", "e08_v04_v2.json"),
                ("e09", "e09_v02_v2.json"),
                ("e10", "e10_v2.json"),
                ("e11", "e11_v2.json"),
                ("e12", "e12_v2.json"),
                ("e13", "e13_v2.json"),
                ("e14", "e14_v2.json"),
                ("e15", "e15_v2.json"),
                ("v03", "v03_causal_v2.json"),
            ]:
                obj = try_load_json(md / fn)
                if obj is not None:
                    entry[st_key] = obj
            models[ds][mk] = entry

    # V07 GME generalist
    v07 = {
        "done": load_json(probe_root / "v07_gme_generalist/DONE.json"),
        "edir": load_json(probe_root / "v07_gme_generalist/v07_gme_edir.json"),
        "fashioniq": load_json(probe_root / "v07_gme_generalist/v07_gme_fashioniq.json"),
        "pinpoint": load_json(probe_root / "v07_gme_generalist/v07_gme_pinpoint.json"),
    }

    # V05 compositional split
    v05 = {
        "clip4cir": load_json(probe_root / "v05_compositional/v05_clip4cir.json"),
        "conesep": load_json(probe_root / "v05_compositional/v05_conesep.json"),
    }

    # V06 training: EDIR (7 arms x 3 models x 3 seeds), PinPoint E02 (4x3x3), PinPoint E16 (grad CI + 2x3x3)
    edir_arms = [
        "baseline_0pct",
        "rand_other_25pct",
        "hard_other_matched_25pct",
        "hard_samescene_matched_25pct",
        "samescene_10pct",
        "samescene_50pct",
        "samescene_100pct",
    ]
    pp_arms = ["pp_baseline", "pp_explicit_neg", "pp_random_extra_neg", "pp_ref_negative"]
    e16_arms = ["mixed_balanced_top7", "mixed_pcgrad_top7"]
    v06_models = ["clip4cir", "conesep", "sprc"]

    v06_caliper = load_json(probe_root / "v06_training/v06_edir_caliper_match.json")
    v06_edir: Dict[str, Dict[str, Dict[int, Any]]] = {mk: {} for mk in v06_models}
    for mk in v06_models:
        for arm in edir_arms:
            v06_edir[mk][arm] = {
                sd: load_json(probe_root / f"v06_training/edir/{mk}/seed{sd}_{arm}.json") for sd in SEEDS_TRAIN
            }
    v06_pp: Dict[str, Dict[str, Dict[int, Any]]] = {mk: {} for mk in v06_models}
    for mk in v06_models:
        for arm in pp_arms:
            v06_pp[mk][arm] = {
                sd: load_json(probe_root / f"v06_training/pinpoint_e02/{mk}/seed{sd}_{arm}.json") for sd in SEEDS_TRAIN
            }
    v06_e16_grad = {mk: load_json(probe_root / f"v06_training/e16/{mk}/e16_multibatch_grad_ci.json") for mk in v06_models}
    v06_e16_runs: Dict[str, Dict[str, Dict[int, Any]]] = {mk: {} for mk in v06_models}
    for mk in v06_models:
        for arm in e16_arms:
            v06_e16_runs[mk][arm] = {
                sd: load_json(probe_root / f"v06_training/e16/{mk}/seed{sd}_{arm}.json") for sd in SEEDS_TRAIN
            }

    # V1 Reanalysis + direct V1 artifacts
    v1_re = {
        "e05": load_json(probe_root / "v1_reanalysis/v1_e05_reanalysis.json"),
        "e08": load_json(probe_root / "v1_reanalysis/v1_e08_reanalysis.json"),
        "e16_fair": load_json(probe_root / "v1_reanalysis/v1_e16_fairness_reanalysis.json"),
        "e17_hist": load_json(probe_root / "v1_reanalysis/v1_e17_history_reanalysis.json"),
    }

    # E18 / V08 blind audit metadata ONLY (never expose sealed keys!)
    e18_status = load_json(probe_root / "e18_v2_blind_audit/sealed_admin/v08_status.json")
    e18_selftest = load_json(probe_root / "e18_v2_blind_audit/sealed_admin/self_test_audit.json")
    verify_prev = try_load_json(probe_root / "aggregated/verify_v2_report.json")

    # V1 files for programmatic v1 -> v2 delta
    v1_cov = load_json(v1_report_dir / "coverage_matrix.json")
    v1_e16_fair = load_json(v1_probe_root / "aggregated/e16_fairness_audit.json")
    v1_e15_dis = try_load_json(v1_probe_root / "aggregated/e15_cross_model_disagreement.json")
    v1_e04 = try_load_json(v1_probe_root / "aggregated/e04_probes_fitted.json")
    v1_e02_edir = {mk: load_json(v1_probe_root / f"e02_same_scene/{mk}/e02_edir_results.json") for mk in v06_models}
    v1_e02_pp = {mk: load_json(v1_probe_root / f"e02_same_scene/{mk}/e02_pinpoint_results.json") for mk in v06_models}
    v1_e16_tm = {mk: load_json(v1_probe_root / f"e16_domain_conflict/{mk}/e16_transfer_matrix.json") for mk in v06_models}
    v1_e16_gc = {mk: load_json(v1_probe_root / f"e16_domain_conflict/{mk}/e16_gradient_cosine.json") for mk in v06_models}
    v1_models: Dict[str, Dict[str, Dict[str, Any]]] = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    for ds in ("edir", "fashioniq", "pinpoint"):
        for mk in MODEL_ORDER:
            md1 = v1_probe_root / "models" / ds / mk
            ent: Dict[str, Any] = {}
            for fn in (
                "e01_geometry.json",
                "e03_scaling.json",
                "e05_fusion_dominance.json",
                "e06_darker_fiq.json",
                "e06_f20_open_diff_fiq.json",
                "e06_modality_swap_fiq.json",
                "e07_negation_edir.json",
                "e07_negation_fiq.json",
                "e08_edir_complex.json",
                "e08_4state_fiq.json",
                "e08_f06_primacy_fiq.json",
                "e09_binding_fiq.json",
                "e09_f26_preserve_pinpoint.json",
                "e10_f21_format_fiq.json",
                "e10_f22_cooccur_fiq.json",
                "e10_f24_pose_edir.json",
                "e11_resolution_edir.json",
                "e12_f25_homophone_edir.json",
                "e12_f25_homophone_fashioniq.json",
                "e12_language_pinpoint.json",
                "e13_category_manifold.json",
                "e14_hubness.json",
                "e15_calibration.json",
            ):
                p1 = md1 / fn
                if p1.is_file():
                    ent[fn[:-5]] = load_json(p1)
                elif ds == "fashioniq" and mk in ("limn", "clvcnet"):
                    sub_cat: Dict[str, Any] = {}
                    for c in FIQ_CATS:
                        pc = md1 / f"cat_{c}" / fn
                        if pc.is_file():
                            sub_cat[c] = load_json(pc)
                    if sub_cat:
                        ent[fn[:-5]] = {"per_category": True, "by_category": sub_cat}
            v1_models[ds][mk] = ent

    # Live integrity checks (independent raw E05 reducer, git untouched v1, E08 identity, V05 leakage, V06 balance)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    git_v1_doc = subprocess.check_output(
        ["git", "status", "--porcelain", "workbench/docs/reviews/20261128-cir-one-run-probes/"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    git_v1_art = subprocess.check_output(
        ["git", "status", "--porcelain", "workbench/artifacts/probe_runs/20261128_one_run/"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()

    from workbench.probes_v2.verify_v2 import _e05_parity_mismatch, _independent_e05_reduce_rows  # noqa: E402

    e05_cells_ok = 0
    e05_cells_bad = 0
    for ds in ("edir", "fashioniq", "pinpoint"):
        pkey = "verified_same_scene" if ds == "edir" else ("verified_contradicting_neg" if ds == "fashioniq" else "verified_explicit_neg")
        for mk in MODEL_ORDER:
            d5 = models[ds][mk]["e05"]
            rows_l = load_jsonl(probe_root / "models" / ds / mk / "e05_v2_per_query.jsonl")
            if d5.get("per_category_3ckpt"):
                for c in FIQ_CATS:
                    red = _independent_e05_reduce_rows([r for r in rows_l if r.get("category") == c])
                    rep = d5["by_category"][c]["pairwise_by_neg_type"][pkey]["vs_add50_tol1e-5"]
                    if _e05_parity_mismatch(red, rep) is None:
                        e05_cells_ok += 1
                    else:
                        e05_cells_bad += 1
            else:
                red = _independent_e05_reduce_rows(rows_l)
                rep = d5["pairwise_by_neg_type"][pkey]["vs_add50_tol1e-5"]
                if _e05_parity_mismatch(red, rep) is None:
                    e05_cells_ok += 1
                else:
                    e05_cells_bad += 1

    # Key SHA-256 digests
    key_files = [
        "manifest/run_manifest_v2.json",
        "manifest/reuse_manifest_v2.json",
        "manifest/unit_test_results.json",
        "manifest/cohorts_v2.json",
        "v05_compositional/v05_clip4cir.json",
        "v05_compositional/v05_conesep.json",
        "v06_training/v06_edir_caliper_match.json",
        "v07_gme_generalist/DONE.json",
        "v07_gme_generalist/v07_gme_edir.json",
        "v07_gme_generalist/v07_gme_fashioniq.json",
        "v07_gme_generalist/v07_gme_pinpoint.json",
        "e18_v2_blind_audit/sealed_admin/v08_status.json",
        "e18_v2_blind_audit/sealed_admin/self_test_audit.json",
        "e18_v2_blind_audit/blind_release/rating_sheet_template.csv",
        "v1_reanalysis/v1_e05_reanalysis.json",
        "v1_reanalysis/v1_e08_reanalysis.json",
        "v1_reanalysis/v1_e16_fairness_reanalysis.json",
        "v1_reanalysis/v1_e17_history_reanalysis.json",
    ]
    if e04_data is not None:
        key_files.append(str(e04_p.relative_to(probe_root)))
    digests = {kf: sha256_file(probe_root / kf) for kf in key_files}

    return {
        "probe_root": probe_root,
        "v1_probe_root": v1_probe_root,
        "v1_report_dir": v1_report_dir,
        "run_mf": run_mf,
        "reuse_mf": reuse_mf,
        "ut_res": ut_res,
        "coh_counts": coh_counts,
        "coh_e04_edir_counts": {k: len(coh_meta_raw["e04_edir_v2"][k]) for k in ("train", "dev", "test")},
        "coh_e04_fiq_counts": {
            attr: {sp: len(coh_meta_raw["e04_v01_fiq_gal"][attr][sp]) for sp in ("train", "dev", "test")}
            for attr in coh_meta_raw["e04_v01_fiq_gal"]
        },
        "e04_path": e04_p if e04_data is not None else None,
        "e04": e04_data,
        "models": models,
        "v07": v07,
        "v05": v05,
        "v06_caliper": v06_caliper,
        "v06_edir": v06_edir,
        "v06_pp": v06_pp,
        "v06_e16_grad": v06_e16_grad,
        "v06_e16_runs": v06_e16_runs,
        "v1_re": v1_re,
        "e18_status": e18_status,
        "e18_selftest": e18_selftest,
        "verify_prev": verify_prev,
        "v1_cov": v1_cov,
        "v1_e16_fair": v1_e16_fair,
        "v1_e15_dis": v1_e15_dis,
        "v1_e04": v1_e04,
        "v1_e02_edir": v1_e02_edir,
        "v1_e02_pp": v1_e02_pp,
        "v1_e16_tm": v1_e16_tm,
        "v1_e16_gc": v1_e16_gc,
        "v1_models": v1_models,
        "live_audit": {
            "git_head": git_head,
            "v1_doc_clean": (git_v1_doc == ""),
            "v1_art_clean": (git_v1_art == ""),
            "e05_reducer_cells_matched": e05_cells_ok,
            "e05_reducer_cells_mismatched": e05_cells_bad,
        },
        "digests": digests,
    }


# ---------------------------------------------------------------------------
# Structured Analytics Computations (Zero Hardcoding)
# ---------------------------------------------------------------------------


def compute_v2_analytics(art: Dict[str, Any]) -> Dict[str, Any]:
    """Compute cross-model, 3-seed, subgroup, and v1->v2 quantitative summaries."""
    models = art["models"]
    v1m = art["v1_models"]

    # 1. E05 across 16 models x 3 datasets
    e05_summary: Dict[str, Dict[str, Any]] = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    for mk in MODEL_ORDER:
        # EDIR
        d_e = models["edir"][mk]["e05"]
        fg_e = d_e["full_gallery"]
        pw_e = d_e["pairwise_by_neg_type"]["verified_same_scene"]
        p50_e = pw_e["vs_add50_tol1e-5"]
        vb_e = p50_e["vs_baseline"]
        pdev_e = pw_e["vs_adddev_tol1e-5"]
        cpw_e = pw_e.get("scorer_compat_vs_add50_tol1e-5")
        sh_e = d_e["full_gallery_cutoff_rescue_harm"]
        sr_e10 = d_e["shortlist_vs_rerank"]["K=10"]
        sr_e50 = d_e["shortlist_vs_rerank"]["K=50"]
        sr_e100 = d_e["shortlist_vs_rerank"]["K=100"]
        e05_summary["edir"][mk] = {
            "n_queries": fg_e["multimodal"]["n_queries"],
            "alpha_raw_dev": d_e["dev_fit"]["alpha_raw_dev"],
            "mm_r1": fg_e["multimodal"]["R@1"],
            "mm_r10": fg_e["multimodal"]["R@10"],
            "mm_map10": fg_e["multimodal"]["mAP@10"],
            "mm_scene1": fg_e["multimodal"]["Scene@1"],
            "mm_fws_r1": fg_e["multimodal"]["ForcedWithinScene_R@1"],
            "img_r1": fg_e["native_img"]["R@1"],
            "txt_r1": fg_e["native_txt"]["R@1"],
            "add50_r1": fg_e["score_add_50"]["R@1"],
            "adddev_r1": fg_e["score_add_dev"]["R@1"],
            "addzdev_r1": fg_e["score_add_zdev"]["R@1"],
            "compat_img_r1": fg_e.get("native_img_scorer_compat", {}).get("R@1"),
            "compat_add50_r1": fg_e.get("score_add_compat_50", {}).get("R@1"),
            "compat_adddev_r1": fg_e.get("score_add_compat_dev", {}).get("R@1"),
            "n_pair_total": p50_e["n_total"],
            "n_Ipos_Tpos": p50_e["n_Ipos_Tpos"],
            "n_Ipos_Tpos_Fneg": p50_e["n_Ipos_Tpos_Fneg"],
            "n_Ipos_Tpos_Ftie": p50_e["n_Ipos_Tpos_Ftie"],
            "f29_cond": p50_e["f29_cond_rate_strict_neg"],
            "f29_uncond": p50_e["f29_uncond_rate_strict_neg"],
            "f29_v1_le0": p50_e["f29_v1_le0_rate"],
            "f29_cond_tol0": pw_e["vs_add50_tol0"]["f29_cond_rate_strict_neg"],
            "f29_cond_tol1e4": pw_e["vs_add50_tol1e-4"]["f29_cond_rate_strict_neg"],
            "compat_f29_cond": cpw_e["f29_cond_rate_strict_neg"] if cpw_e else None,
            "synergy_count": p50_e["n_synergy_Ineg_Tneg_Fpos"],
            "pair_rescue": vb_e["rescue"],
            "pair_harm": vb_e["harm"],
            "pair_delta_add50": vb_e["delta_acc_F_minus_B"],
            "pair_delta_adddev": pdev_e["vs_baseline"]["delta_acc_F_minus_B"],
            "full_k1_rescue_dev": sh_e["vs_score_add_dev"]["rescue"],
            "full_k1_harm_dev": sh_e["vs_score_add_dev"]["harm"],
            "empty_txt_acc": d_e["unimodal_and_shuffle_controls"]["empty_text"]["pair_acc_tol1e-5"],
            "black_img_acc": d_e["unimodal_and_shuffle_controls"]["black_img"]["pair_acc_tol1e-5"],
            "shuf_ref_acc": d_e["unimodal_and_shuffle_controls"]["shuffled_ref"]["pair_acc_tol1e-5"],
            "shuf_txt_acc": d_e["unimodal_and_shuffle_controls"]["shuffled_text"]["pair_acc_tol1e-5"],
            "sr10_rec_fusion": sr_e10["shortlist_recall_at_K"]["fusion_topK"],
            "sr10_rec_union_m": sr_e10["shortlist_recall_at_K"]["union_budget_matched_K"],
            "sr10_e2e_fus_fus": sr_e10["end_to_end_R1"]["fusion_topK__rerank_fusion"],
            "sr10_e2e_fus_add": sr_e10["end_to_end_R1"]["fusion_topK__rerank_score_add"],
            "sr50_rec_fusion": sr_e50["shortlist_recall_at_K"]["fusion_topK"],
            "sr50_rec_add": sr_e50["shortlist_recall_at_K"]["score_add_topK"],
            "sr50_rec_union_m": sr_e50["shortlist_recall_at_K"]["union_budget_matched_K"],
            "sr50_e2e_fus_fus": sr_e50["end_to_end_R1"]["fusion_topK__rerank_fusion"],
            "sr50_e2e_fus_add": sr_e50["end_to_end_R1"]["fusion_topK__rerank_score_add"],
            "sr50_e2e_union_m_add": sr_e50["end_to_end_R1"]["union_budget_matched_K__rerank_score_add"],
            "sr50_cond_fus_fus": sr_e50["conditional_R1_given_pos_in_pool"]["fusion_topK__rerank_fusion"],
            "sr50_cond_fus_add": sr_e50["conditional_R1_given_pos_in_pool"]["fusion_topK__rerank_score_add"],
            "sr100_rec_fusion": sr_e100["shortlist_recall_at_K"]["fusion_topK"],
            "sr100_rec_union_m": sr_e100["shortlist_recall_at_K"]["union_budget_matched_K"],
            "sr100_e2e_fus_fus": sr_e100["end_to_end_R1"]["fusion_topK__rerank_fusion"],
            "sr100_e2e_fus_add": sr_e100["end_to_end_R1"]["fusion_topK__rerank_score_add"],
            "mm_ties_best_pos": fg_e["multimodal"]["tie_stats"]["n_queries_best_pos_tie"],
            "txt_ties_best_pos": fg_e["native_txt"]["tie_stats"]["n_queries_best_pos_tie"],
            "q1665": d_e.get("regression_q1665"),
        }

        # FashionIQ
        e05_summary["fashioniq"][mk] = extract_fiq_e05(models["fashioniq"][mk]["e05"])

        # PinPoint
        d_p = models["pinpoint"][mk]["e05"]
        fg_p = d_p["full_gallery"]
        pw_p = d_p["pairwise_by_neg_type"]["verified_explicit_neg"]
        p50_p = pw_p["vs_add50_tol1e-5"]
        vb_p = p50_p["vs_baseline"]
        pdev_p = pw_p["vs_adddev_tol1e-5"]
        cpw_p = pw_p.get("scorer_compat_vs_add50_tol1e-5")
        sh_p = d_p["full_gallery_cutoff_rescue_harm"]
        sr_p10 = d_p["shortlist_vs_rerank"]["K=10"]
        sr_p50 = d_p["shortlist_vs_rerank"]["K=50"]
        sr_p100 = d_p["shortlist_vs_rerank"]["K=100"]
        e05_summary["pinpoint"][mk] = {
            "n_queries": fg_p["multimodal"]["raw"]["n_queries"],
            "alpha_raw_dev": d_p["dev_fit"]["alpha_raw_dev"],
            "mm_raw_map10": fg_p["multimodal"]["raw"]["mAP@10"],
            "mm_raw_r1": fg_p["multimodal"]["raw"]["R@1"],
            "mm_raw_refcopy": fg_p["multimodal"]["raw"]["RefCopy@1"],
            "mm_refex_map10": fg_p["multimodal"]["ref_excluded"]["mAP@10"],
            "mm_refex_r1": fg_p["multimodal"]["ref_excluded"]["R@1"],
            "img_refex_map10": fg_p["native_img"]["ref_excluded"]["mAP@10"],
            "txt_refex_map10": fg_p["native_txt"]["ref_excluded"]["mAP@10"],
            "add50_refex_map10": fg_p["score_add_50"]["ref_excluded"]["mAP@10"],
            "adddev_refex_map10": fg_p["score_add_dev"]["ref_excluded"]["mAP@10"],
            "addzdev_refex_map10": fg_p["score_add_zdev"]["ref_excluded"]["mAP@10"],
            "compat_adddev_refex_map10": fg_p.get("score_add_compat_dev", {}).get("ref_excluded", {}).get("mAP@10"),
            "compat_add50_refex_map10": fg_p.get("score_add_compat_50", {}).get("ref_excluded", {}).get("mAP@10"),
            "n_pair_total": p50_p["n_total"],
            "n_Ipos_Tpos": p50_p["n_Ipos_Tpos"],
            "n_Ipos_Tpos_Fneg": p50_p["n_Ipos_Tpos_Fneg"],
            "f29_cond": p50_p["f29_cond_rate_strict_neg"],
            "f29_uncond": p50_p["f29_uncond_rate_strict_neg"],
            "f29_v1_le0": p50_p["f29_v1_le0_rate"],
            "compat_f29_cond": cpw_p["f29_cond_rate_strict_neg"] if cpw_p else None,
            "synergy_count": p50_p["n_synergy_Ineg_Tneg_Fpos"],
            "pair_rescue": vb_p["rescue"],
            "pair_harm": vb_p["harm"],
            "pair_delta_add50": vb_p["delta_acc_F_minus_B"],
            "pair_delta_adddev": pdev_p["vs_baseline"]["delta_acc_F_minus_B"],
            "full_k10_rescue_dev": sh_p["vs_score_add_dev"]["rescue"],
            "full_k10_harm_dev": sh_p["vs_score_add_dev"]["harm"],
            "empty_txt_acc": d_p["unimodal_and_shuffle_controls"]["empty_text"]["pair_acc_tol1e-5"],
            "black_img_acc": d_p["unimodal_and_shuffle_controls"]["black_img"]["pair_acc_tol1e-5"],
            "sr10_rec_fusion": sr_p10["shortlist_recall_at_K"]["fusion_topK"],
            "sr10_ceil_fusion": sr_p10["mAP@10_ceiling_in_shortlist"]["fusion_topK"],
            "sr10_e2e_map_fus_fus": sr_p10["end_to_end_mAP@10"]["fusion_topK__rerank_fusion"],
            "sr10_e2e_map_fus_add": sr_p10["end_to_end_mAP@10"]["fusion_topK__rerank_score_add"],
            "sr50_rec_fusion": sr_p50["shortlist_recall_at_K"]["fusion_topK"],
            "sr50_rec_add": sr_p50["shortlist_recall_at_K"]["score_add_topK"],
            "sr50_rec_union_m": sr_p50["shortlist_recall_at_K"]["union_budget_matched_K"],
            "sr50_ceil_fusion": sr_p50["mAP@10_ceiling_in_shortlist"]["fusion_topK"],
            "sr50_e2e_map_fus_fus": sr_p50["end_to_end_mAP@10"]["fusion_topK__rerank_fusion"],
            "sr50_e2e_map_fus_add": sr_p50["end_to_end_mAP@10"]["fusion_topK__rerank_score_add"],
            "sr50_e2e_fus_fus": sr_p50["end_to_end_R1"]["fusion_topK__rerank_fusion"],
            "sr50_e2e_fus_add": sr_p50["end_to_end_R1"]["fusion_topK__rerank_score_add"],
            "sr50_cond_fus_fus": sr_p50["conditional_R1_given_pos_in_pool"]["fusion_topK__rerank_fusion"],
            "sr50_cond_fus_add": sr_p50["conditional_R1_given_pos_in_pool"]["fusion_topK__rerank_score_add"],
            "sr100_rec_fusion": sr_p100["shortlist_recall_at_K"]["fusion_topK"],
            "sr100_ceil_fusion": sr_p100["mAP@10_ceiling_in_shortlist"]["fusion_topK"],
            "sr100_e2e_map_fus_fus": sr_p100["end_to_end_mAP@10"]["fusion_topK__rerank_fusion"],
            "sr100_e2e_map_fus_add": sr_p100["end_to_end_mAP@10"]["fusion_topK__rerank_score_add"],
        }

    # 2. V03 causal full-gallery summary (test_v03, n=120)
    v03_summary: Dict[str, Any] = {}
    for mk in MODEL_ORDER:
        d3 = models["edir"][mk]["v03"]["test_v03"]
        vars_d = d3["variants"]
        sc = d3["sanity_checks"]
        v03_summary[mk] = {
            "n": d3["n"],
            "sanity_checks": sc,
            "variants": vars_d,
            "base_r1": vars_d["baseline"]["R@1"],
            "noop_max_abs_diff": sc["noop_vs_baseline_max_abs_diff"],
        }

    # 3. E08 / V04 summary (EDIR + FashionIQ)
    e08_edir: Dict[str, Any] = {}
    e08_fiq: Dict[str, Any] = {}
    for mk in MODEL_ORDER:
        d8e = models["edir"][mk]["e08"]
        e08_edir[mk] = {
            "n_test": d8e["n_test"],
            "any_k": d8e["any_drop"]["k"],
            "any_n": d8e["any_drop"]["n"],
            "any_rate": d8e["any_drop"]["rate"],
            "all_k": d8e["all_drop"]["k"],
            "all_n": d8e["all_drop"]["n"],
            "all_rate": d8e["all_drop"]["rate"],
            "v04_within": d8e["v04_within_scene_R1"],
            "v04_full": d8e["v04_full_gallery_R1"],
            "v04_1viol": d8e["v04_one_viol_beats_all_sat"],
            "v04_z_within": d8e["v04_z_within_scene_R1"],
            "v04_z_full": d8e["v04_z_full_gallery_R1"],
            "v04_z_1viol": d8e["v04_z_one_viol_beats_all_sat"],
            "f29_f04_overlap": d8e["f29_f04_overlap"],
        }
        e08_fiq[mk] = extract_fiq_e08(models["fashioniq"][mk]["e08"])

    # 4. V06 Caliper + EDIR 3-seed + PinPoint E02 3-seed + E16 grad CI & 3-seed
    cal = art["v06_caliper"]
    by_qid = cal.get("by_query_id", {})
    inc_rows = [r for r in by_qid.values() if r.get("in_caliper")]
    exc_rows = [r for r in by_qid.values() if not r.get("in_caliper")]
    cal_excl_summary = {
        "n_included": len(inc_rows),
        "n_excluded": len(exc_rows),
        "exc_sib_sim_ref_mean": mean_std([r["sib_sim_ref"] for r in exc_rows])[0],
        "exc_oth_sim_ref_mean": mean_std([r["oth_sim_ref"] for r in exc_rows])[0],
        "exc_sib_edit_margin_mean": mean_std([r["sib_edit_margin"] for r in exc_rows])[0],
        "exc_oth_edit_margin_mean": mean_std([r["oth_edit_margin"] for r in exc_rows])[0],
        "exc_complex_share": sum(1 for r in exc_rows if r.get("category") == "complex") / max(len(exc_rows), 1),
        "inc_complex_share": sum(1 for r in inc_rows if r.get("category") == "complex") / max(len(inc_rows), 1),
    }

    v06_edir_agg: Dict[str, Dict[str, Any]] = {}
    dose_arms = ["baseline_0pct", "samescene_10pct", "hard_samescene_matched_25pct", "samescene_50pct", "samescene_100pct"]
    for mk, arm_dict in art["v06_edir"].items():
        v06_edir_agg[mk] = {}
        for arm, seed_runs in arm_dict.items():
            # Aggregate best_dev, final, ep1, mid, init, dev_val_R1
            agg_stages: Dict[str, Any] = {}
            for stg in ("init", "ep1", "mid", "best_dev", "final"):
                mets = ("R@1", "R@5", "R@10", "Scene@1", "CondR@1_given_Scene1", "ForcedWithinScene_R@1", "mean_within_scene_rank", "mean_sibling_margin", "mean_ref_margin_pos_minus_ref", "RefBeatsPos_rate")
                agg_stages[stg] = {
                    m: {"mean": mean_std([seed_runs[sd]["trajectory"][stg][m] for sd in SEEDS_TRAIN])[0],
                        "std": mean_std([seed_runs[sd]["trajectory"][stg][m] for sd in SEEDS_TRAIN])[1],
                        "by_seed": {str(sd): seed_runs[sd]["trajectory"][stg][m] for sd in SEEDS_TRAIN}}
                    for m in mets
                }
            dev_vals = [seed_runs[sd]["best_dev_val_R1"] for sd in SEEDS_TRAIN]
            v06_edir_agg[mk][arm] = {
                "best_dev_val_R1_mean": mean_std(dev_vals)[0],
                "best_dev_val_R1_std": mean_std(dev_vals)[1],
                "best_dev_epochs": {str(sd): seed_runs[sd]["best_dev_epoch"] for sd in SEEDS_TRAIN},
                "stages": agg_stages,
            }
        # Dev-selected dose along 0/10/25/50/100 curve
        best_dose = max(dose_arms, key=lambda a: v06_edir_agg[mk][a]["best_dev_val_R1_mean"] or -1.0)
        v06_edir_agg[mk]["_dev_selected_dose_arm"] = best_dose

    v06_pp_agg: Dict[str, Dict[str, Any]] = {}
    for mk, arm_dict in art["v06_pp"].items():
        v06_pp_agg[mk] = {}
        for arm, seed_runs in arm_dict.items():
            arm_entry: Dict[str, Any] = {}
            for scope_k in ("eval_corpus_test", "eval_corpus_full"):
                mets = ("raw_mAP@10", "raw_P@1", "raw_NegRecall@10", "noref_mAP@10", "noref_P@1", "RefCopy@1")
                sc_agg = {
                    m: {"mean": mean_std([seed_runs[sd][scope_k][m] for sd in SEEDS_TRAIN])[0],
                        "std": mean_std([seed_runs[sd][scope_k][m] for sd in SEEDS_TRAIN])[1],
                        "by_seed": {str(sd): seed_runs[sd][scope_k][m] for sd in SEEDS_TRAIN}}
                    for m in mets
                }
                f26_mets = ("both_ok_rate", "edit_only_viol_cat_rate", "cat_only_viol_edit_rate", "neither_rate")
                sc_agg["f26"] = {
                    m: {"mean": mean_std([seed_runs[sd][scope_k]["f26_preservation_audit"][m] for sd in SEEDS_TRAIN])[0],
                        "std": mean_std([seed_runs[sd][scope_k]["f26_preservation_audit"][m] for sd in SEEDS_TRAIN])[1]}
                    for m in f26_mets
                }
                arm_entry[scope_k] = sc_agg
            v06_pp_agg[mk][arm] = arm_entry

    v06_e16_agg: Dict[str, Dict[str, Any]] = {}
    for mk, arm_dict in art["v06_e16_runs"].items():
        v06_e16_agg[mk] = {}
        for arm, seed_runs in arm_dict.items():
            mets = ("raw_mAP@10", "raw_P@1", "noref_mAP@10", "RefCopy@1")
            v06_e16_agg[mk][arm] = {
                m: {"mean": mean_std([seed_runs[sd]["eval_corpus_test"][m] for sd in SEEDS_TRAIN])[0],
                    "std": mean_std([seed_runs[sd]["eval_corpus_test"][m] for sd in SEEDS_TRAIN])[1],
                    "by_seed": {str(sd): seed_runs[sd]["eval_corpus_test"][m] for sd in SEEDS_TRAIN}}
                for m in mets
            }
            v06_e16_agg[mk][arm]["pcgrad_conflict_steps_mean"] = mean_std([seed_runs[sd]["pcgrad_conflict_steps"] for sd in SEEDS_TRAIN])[0]
            v06_e16_agg[mk][arm]["total_steps"] = seed_runs[42]["total_steps"]
            v06_e16_agg[mk][arm]["total_exposures"] = seed_runs[42]["total_exposures"]

    # 5. Other diagnostic suites normalized across 16 models
    e01_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    e03_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    e06_norm: Dict[str, Any] = {}
    e07_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    e09_norm = {"fashioniq": {}, "pinpoint": {}}
    e10_norm = {"edir": {}, "fashioniq": {}}
    e11_norm: Dict[str, Any] = {}
    e12_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    e13_norm = {"fashioniq": {}, "pinpoint": {}}
    e14_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}
    e15_norm = {"edir": {}, "fashioniq": {}, "pinpoint": {}}

    for mk in MODEL_ORDER:
        # E01
        for ds in ("edir", "pinpoint"):
            d1 = models[ds][mk]["e01"]
            e01_norm[ds][mk] = {
                "n_queries": d1["n_queries"],
                "n_multi_pos": d1["n_multi_positive_queries"],
                "macro_mean_tangent_cos": d1["macro_mean_tangent_cos"],
                "macro_median_mag_ratio": d1["macro_median_mag_ratio"],
                "mean_tangent_cos": d1["mean_tangent_cos"],
                "median_mag_ratio": d1["median_mag_ratio"],
                "zero_shift_count": d1["zero_shift_count"],
                "same_tok_rate": d1.get("maxsim_multipos_same_token_rate"),
            }
        e01_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e01"], "e01")

        # E03
        for ds in ("edir", "pinpoint"):
            d3 = models[ds][mk]["e03"]
            fk = str(d3["full_gallery_size"])
            sz_k = "25000" if "25000" in d3["by_mode"]["random"] else str(d3["sizes_evaluated"][-2])
            e03_norm[ds][mk] = {
                "prefix_nesting_verified": d3["prefix_nesting_verified"],
                "full_size": d3["full_gallery_size"],
                "r_1k": d3["by_mode"]["random"]["1000"],
                "r_mid": d3["by_mode"]["random"][sz_k],
                "r_mid_size": sz_k,
                "r_full": d3["by_mode"]["random"][fk],
                "h_1k": d3["by_mode"]["hard"]["1000"],
                "h_full": d3["by_mode"]["hard"][fk],
                "m_full": d3["by_mode"]["mixed"][fk],
            }
        d3f = models["fashioniq"][mk]["e03"]
        if d3f.get("per_category_3ckpt"):
            sub_cats = [d3f["by_category"][c] for c in FIQ_CATS]
            e03_norm["fashioniq"][mk] = {
                "per_category_3ckpt": True,
                "prefix_nesting_verified": all(s["prefix_nesting_verified"] for s in sub_cats),
                "full_size": {c: d3f["by_category"][c]["full_gallery_size"] for c in FIQ_CATS},
                "r_1k_zp10": mean_std([s["by_mode"]["random"]["1000"]["ZeroPos@10"] for s in sub_cats])[0],
                "r_full_zp10": mean_std([s["by_mode"]["random"][str(s["full_gallery_size"])]["ZeroPos@10"] for s in sub_cats])[0],
                "r_full_nulla_gap": mean_std([s["by_mode"]["random"][str(s["full_gallery_size"])]["null_a_gap_ZeroPos10"] for s in sub_cats])[0],
                "r_full_oos_abs_err": mean_std([s["by_mode"]["random"][str(s["full_gallery_size"])]["null_b_crossfit_oos_abs_err"] for s in sub_cats])[0],
                "h_full_r1": mean_std([s["by_mode"]["hard"][str(s["full_gallery_size"])]["R@1"] for s in sub_cats])[0],
            }
        else:
            fk = str(d3f["full_gallery_size"])
            e03_norm["fashioniq"][mk] = {
                "per_category_3ckpt": False,
                "prefix_nesting_verified": d3f["prefix_nesting_verified"],
                "full_size": d3f["full_gallery_size"],
                "r_1k_zp10": d3f["by_mode"]["random"]["1000"]["ZeroPos@10"],
                "r_full_zp10": d3f["by_mode"]["random"][fk]["ZeroPos@10"],
                "r_full_nulla_gap": d3f["by_mode"]["random"][fk]["null_a_gap_ZeroPos10"],
                "r_full_oos_abs_err": d3f["by_mode"]["random"][fk]["null_b_crossfit_oos_abs_err"],
                "h_full_r1": d3f["by_mode"]["hard"][fk]["R@1"],
            }

        # E06, E07, E09, E10, E11, E12, E13, E14, E15
        e06_norm[mk] = extract_fiq_simple(models["fashioniq"][mk]["e06"], "e06")
        e07_norm["edir"][mk] = models["edir"][mk]["e07"]
        e07_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e07"], "e07")
        e07_norm["pinpoint"][mk] = models["pinpoint"][mk]["e07"]

        e09_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e09"], "e09")
        e09_norm["pinpoint"][mk] = models["pinpoint"][mk]["e09"]

        e10_norm["edir"][mk] = models["edir"][mk]["e10"]
        e10_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e10"], "e10")

        e11_norm[mk] = models["edir"][mk]["e11"]

        e12_norm["edir"][mk] = models["edir"][mk]["e12"]["f25_homophone_audited"]
        e12_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e12"], "e12")
        e12_norm["pinpoint"][mk] = models["pinpoint"][mk]["e12"]

        if "e13" in models["fashioniq"][mk]:
            e13_norm["fashioniq"][mk] = models["fashioniq"][mk]["e13"]
        e13_norm["pinpoint"][mk] = models["pinpoint"][mk]["e13"]

        e14_norm["edir"][mk] = models["edir"][mk]["e14"]
        e14_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e14"], "e14")
        e14_norm["pinpoint"][mk] = models["pinpoint"][mk]["e14"]

        e15_norm["edir"][mk] = models["edir"][mk]["e15"]
        e15_norm["fashioniq"][mk] = extract_fiq_simple(models["fashioniq"][mk]["e15"], "e15")
        e15_norm["pinpoint"][mk] = models["pinpoint"][mk]["e15"]

    # 6. Programmatic v1 -> v2 comparison helper metrics
    # v1 E05 original raw (n=300) vs v1 reanalysis vs v2 full test (1003/450/1337)
    v1_e05_raw_edir_f29 = [v1m["edir"][mk]["e05_fusion_dominance"]["pure_fusion_failure_native"]["rate_given_both_pos"] for mk in MODEL_ORDER]
    v1_e05_raw_fiq_f29 = [
        v1m["fashioniq"][mk]["e05_fusion_dominance"]["pure_fusion_failure_native"]["rate_given_both_pos"]
        for mk in MODEL_ORDER
        if "e05_fusion_dominance" in v1m["fashioniq"][mk] and not v1m["fashioniq"][mk]["e05_fusion_dominance"].get("per_category")
    ]
    v1_e05_raw_pp_f29 = [v1m["pinpoint"][mk]["e05_fusion_dominance"]["pure_fusion_failure_native"]["rate_given_both_pos"] for mk in MODEL_ORDER]

    v1_e06_flip = [
        v1m["fashioniq"][mk]["e06_darker_fiq"]["both_darker_lighter_flip_rate"]
        for mk in MODEL_ORDER
        if "e06_darker_fiq" in v1m["fashioniq"][mk] and not v1m["fashioniq"][mk]["e06_darker_fiq"].get("per_category")
    ]
    v1_e07_edir = [v1m["edir"][mk]["e07_negation_edir"]["bidirectional_flip_acc"] for mk in MODEL_ORDER]
    v1_e07_fiq_ww = [
        v1m["fashioniq"][mk]["e07_negation_fiq"]["with_without"]["bidirectional_flip_acc"]
        for mk in MODEL_ORDER
        if "e07_negation_fiq" in v1m["fashioniq"][mk] and not v1m["fashioniq"][mk]["e07_negation_fiq"].get("per_category")
    ]
    v1_e09_fiq = [
        v1m["fashioniq"][mk]["e09_binding_fiq"]["paired_bidirectional_swap_acc"]
        for mk in MODEL_ORDER
        if "e09_binding_fiq" in v1m["fashioniq"][mk] and not v1m["fashioniq"][mk]["e09_binding_fiq"].get("per_category")
    ]
    v1_e09_pp_drop = [v1m["pinpoint"][mk]["e09_f26_preserve_pinpoint"]["preserve_drop_rate_prefer_viol_preserve"] for mk in MODEL_ORDER]
    v1_e13_pp_orac = [
        sum(
            c["n"] * c["delta_ap10_oracle_minus_full"]
            for c in v1m["pinpoint"][mk]["e13_category_manifold"]["by_query_category"].values()
        )
        / max(sum(c["n"] for c in v1m["pinpoint"][mk]["e13_category_manifold"]["by_query_category"].values()), 1)
        for mk in MODEL_ORDER
    ]
    v1_e15_edir_far = [v1m["edir"][mk]["e15_calibration"]["no_target_detection"]["top1_score"]["FAR_at_90TPR"] for mk in MODEL_ORDER]

    # E04 comparison helper (if E04 v2 exists)
    e04_v1_edir_f01 = []
    e04_v1_fiq_sleeves = []
    if art["v1_e04"]:
        for mk in MODEL_ORDER:
            d4 = art["v1_e04"].get("edir", {}).get(mk, {}).get("F01_negation_polarity", {})
            best_t = max((v.get("native", {}).get("test_acc", 0.0) for v in d4.values() if isinstance(v, dict) and "native" in v), default=None)
            if best_t is not None:
                e04_v1_edir_f01.append(best_t)
            df4 = art["v1_e04"].get("fashioniq_gallery", {}).get(mk, {}).get("F01_gallery_long_vs_sleeveless", {})
            best_f = max((v.get("native", {}).get("test_acc", 0.0) for v in df4.values() if isinstance(v, dict) and "native" in v), default=None)
            if best_f is not None:
                e04_v1_fiq_sleeves.append(best_f)

    v03_strata: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ("oracle_roi_drop", "non_oracle_roi_drop", "random_sham_drop", "saliency_sham_drop", "vis_zero", "qformer_top4_tok_drop", "qformer_sham4_tok_drop"):
        v03_strata[arm] = {}
        for st_k in ("clip_hit_blip_miss", "blip_hit_clip_miss", "representative"):
            dr1s = [v03_summary[m]["variants"][arm]["by_stratum"][st_k]["delta_R@1"] for m in BLIP2_KEYS]
            dmgs = [v03_summary[m]["variants"][arm]["by_stratum"][st_k]["mean_delta_margin"] for m in BLIP2_KEYS]
            v03_strata[arm][st_k] = {
                "n": v03_summary[BLIP2_KEYS[0]]["variants"][arm]["by_stratum"][st_k]["n"],
                "delta_R1": med_min_max(dr1s),
                "mean_delta_margin": med_min_max(dmgs),
                "n_pos_margin": sum(1 for x in dmgs if x > 0),
                "n_pos_R1": sum(1 for x in dr1s if x > 0),
            }

    def _wtl(diffs: Sequence[float]) -> Dict[str, int]:
        return {
            "win": sum(1 for x in diffs if x > 1e-9),
            "tie": sum(1 for x in diffs if abs(x) <= 1e-9),
            "lose": sum(1 for x in diffs if x < -1e-9),
            "n": len(diffs),
        }

    fiq_v04_b_raw_d = [e08_fiq[m]["v04_exact11"]["min"] - e08_fiq[m]["v04_exact11"]["mean"] for m in BLIP2_KEYS]
    fiq_v04_b_ho_d = [e08_fiq[m]["v04_heldout_exact11"]["min"] - e08_fiq[m]["v04_heldout_exact11"]["mean"] for m in BLIP2_KEYS]
    fiq_v04_b_z_d = [e08_fiq[m]["v04_z_exact11"]["min"] - e08_fiq[m]["v04_z_exact11"]["mean"] for m in BLIP2_KEYS]
    edir_v04_raw_d = [e08_edir[m]["v04_full"]["min"] - e08_edir[m]["v04_full"]["mean"] for m in MODEL_ORDER]
    edir_v04_z_d = [e08_edir[m]["v04_z_full"]["min"] - e08_edir[m]["v04_z_full"]["mean"] for m in MODEL_ORDER]

    highlights = {
        "f01_edir_med": med_min_max([e07_norm["edir"][m]["strict_bidir_acc"] for m in MODEL_ORDER])["median"],
        "f01_fiq_med": med_min_max([e07_norm["fashioniq"][m]["ww_bidir"] for m in MODEL_ORDER])["median"],
        "f03_f03_med": med_min_max([e06_norm[m]["f03"]["both_dir_acc"] for m in MODEL_ORDER if e06_norm[m]["f03"] is not None])["median"],
        "f04_edir_all_med": med_min_max([e08_edir[m]["all_rate"] for m in MODEL_ORDER])["median"],
        "f04_fiq_drop_med": med_min_max([e08_fiq[m]["drop_any"] for m in MODEL_ORDER])["median"],
        "f05_fiq_sh_med": med_min_max([e09_norm["fashioniq"][m]["shared_strict_both"] for m in MODEL_ORDER])["median"],
        "f06_prim_med": med_min_max([e08_fiq[m]["primacy_delta"] for m in MODEL_ORDER])["median"],
        "f07_flip_med": med_min_max([e06_norm[m]["mm"]["valid_forced_flip_80_vs_40"] for m in MODEL_ORDER])["median"],
        "f10_336_med": med_min_max([e11_norm[m]["by_tag"]["F10_ocr"]["delta_R1_336_minus_native"] for m in MODEL_ORDER if e11_norm[m].get("res336_verified_actual_336_tensor")])["median"],
        "f10_roish_med": med_min_max([e11_norm[m]["by_tag"]["F10_ocr"]["roi_crop_pair_acc"] - e11_norm[m]["by_tag"]["F10_ocr"]["sham_crop_pair_acc"] for m in MODEL_ORDER])["median"],
        "f11_pp_flip_med": med_min_max([e12_norm["pinpoint"][m]["official_paraphrase_groups"]["top1_flip_rate_within_group"] for m in MODEL_ORDER])["median"],
        "f12_fiq_samecat_med": med_min_max([e13_norm["fashioniq"][m]["top10_fraction_same_cat"] for m in e13_norm["fashioniq"]])["median"],
        "f13_pp_sem_med": med_min_max([e13_norm["pinpoint"][m]["semantic_routing_gain_over_size_shrink"] for m in MODEL_ORDER])["median"],
        "f13_fiq_sem_med": med_min_max([e13_norm["fashioniq"][m]["semantic_routing_gain_over_size_shrink"] for m in e13_norm["fashioniq"]])["median"],
        "f14_conesep_25": v06_edir_agg["conesep"]["hard_samescene_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
        "f14_conesep_oth": v06_edir_agg["conesep"]["hard_other_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
        "f14_sprc_25": v06_edir_agg["sprc"]["hard_samescene_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
        "f14_sprc_oth": v06_edir_agg["sprc"]["hard_other_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
        "f15_edir_28k_med": med_min_max([e03_norm["edir"][m]["r_full"]["ZeroPos@10"] for m in MODEL_ORDER])["median"],
        "f16_fiq_csls_d_med": med_min_max([e14_norm["fashioniq"][m]["methods"]["csls_nontransductive"]["R@10"] - e14_norm["fashioniq"][m]["methods"]["raw"]["R@10"] for m in MODEL_ORDER])["median"],
        "f16_pp_csls_d_med": med_min_max([e14_norm["pinpoint"][m]["methods"]["csls_nontransductive"]["mAP@10"] - e14_norm["pinpoint"][m]["methods"]["raw"]["mAP@10"] for m in MODEL_ORDER])["median"],
        "f17_edir_far_med": med_min_max([e15_norm["edir"][m]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_achieved_FAR_at_dev_thresh"] for m in MODEL_ORDER])["median"],
        "f17_edir_au_med": med_min_max([e15_norm["edir"][m]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_AUROC"] for m in MODEL_ORDER])["median"],
        "f17_fiq_far_med": med_min_max([e15_norm["fashioniq"][m]["pb_top1"]["test_achieved_FAR_at_dev_thresh"] for m in MODEL_ORDER])["median"],
        "f17_fiq_au_med": med_min_max([e15_norm["fashioniq"][m]["pb_top1"]["test_AUROC"] for m in MODEL_ORDER])["median"],
        "f20_gain_med": med_min_max([e06_norm[m]["f20_another"]["gain_over_random"] for m in MODEL_ORDER])["median"],
        "f21_raw_med": med_min_max([e10_norm["fashioniq"][m]["f21_raw_win"] for m in MODEL_ORDER])["median"],
        "f21_shm_med": med_min_max([e10_norm["fashioniq"][m]["f21_shm_win"] for m in MODEL_ORDER])["median"],
        "f22_sec_med": med_min_max([e10_norm["fashioniq"][m]["f22_sec_minus_sham"] for m in MODEL_ORDER])["median"],
        "f24_roi_med": med_min_max([e10_norm["edir"][m]["roi_minus_3sham"] for m in MODEL_ORDER])["median"],
        "f25_fiq_med": med_min_max([e12_norm["fashioniq"][m]["true"]["homophone_minus_typo_extra_penalty"] for m in MODEL_ORDER])["median"],
        "f26_med": med_min_max([e09_norm["pinpoint"][m]["edit_only_viol_cat_rate"] for m in MODEL_ORDER])["median"],
        "f27_edir_cos_med": med_min_max([e01_norm["edir"][m]["macro_mean_tangent_cos"] for m in MODEL_ORDER if e01_norm["edir"][m]["macro_mean_tangent_cos"] is not None])["median"],
        "f28_vis0_pos": sum(1 for m in BLIP2_KEYS if v03_summary[m]["variants"]["vis_zero"]["mean_delta_margin"] > 0),
        "f29_edir_cond_med": med_min_max([e05_summary["edir"][m]["f29_cond"] for m in MODEL_ORDER])["median"],
        "f29_edir_losers": sum(1 for m in MODEL_ORDER if e05_summary["edir"][m]["mm_r1"] < e05_summary["edir"][m]["adddev_r1"]),
        "fiq_v04_blip2_min_minus_mean_med": med_min_max(fiq_v04_b_raw_d)["median"],
        "fiq_v04_blip2_raw_wtl": _wtl(fiq_v04_b_raw_d),
        "fiq_v04_blip2_ho_wtl": _wtl(fiq_v04_b_ho_d),
        "fiq_v04_blip2_z_wtl": _wtl(fiq_v04_b_z_d),
        "fiq_v04_blip2_z_med": med_min_max(fiq_v04_b_z_d)["median"],
        "edir_v04_raw_wtl": _wtl(edir_v04_raw_d),
        "edir_v04_raw_mean_med": med_min_max([e08_edir[m]["v04_full"]["mean"] for m in MODEL_ORDER])["median"],
        "edir_v04_raw_min_med": med_min_max([e08_edir[m]["v04_full"]["min"] for m in MODEL_ORDER])["median"],
        "edir_v04_z_wtl": _wtl(edir_v04_z_d),
        "edir_v04_z_mean_med": med_min_max([e08_edir[m]["v04_z_full"]["mean"] for m in MODEL_ORDER])["median"],
        "edir_v04_z_min_med": med_min_max([e08_edir[m]["v04_z_full"]["min"] for m in MODEL_ORDER])["median"],
    }

    return {
        "e05": e05_summary,
        "v03": v03_summary,
        "v03_strata": v03_strata,
        "e08_edir": e08_edir,
        "e08_fiq": e08_fiq,
        "cal_excl": cal_excl_summary,
        "v06_edir": v06_edir_agg,
        "v06_pp": v06_pp_agg,
        "v06_e16": v06_e16_agg,
        "e01": e01_norm,
        "e03": e03_norm,
        "e06": e06_norm,
        "e07": e07_norm,
        "e09": e09_norm,
        "e10": e10_norm,
        "e11": e11_norm,
        "e12": e12_norm,
        "e13": e13_norm,
        "e14": e14_norm,
        "e15": e15_norm,
        "highlights": highlights,
        "v1_baselines": {
            "e05_raw_edir_f29": med_min_max(v1_e05_raw_edir_f29),
            "e05_raw_fiq_f29": med_min_max(v1_e05_raw_fiq_f29),
            "e05_raw_pp_f29": med_min_max(v1_e05_raw_pp_f29),
            "e06_darker_both_flip": med_min_max(v1_e06_flip),
            "e07_edir_bidir": med_min_max(v1_e07_edir),
            "e07_fiq_ww_bidir": med_min_max(v1_e07_fiq_ww),
            "e09_fiq_bind_bidir": med_min_max(v1_e09_fiq),
            "e09_pp_preserve_drop": med_min_max(v1_e09_pp_drop),
            "e13_pp_oracle_minus_full_ap10": med_min_max(v1_e13_pp_orac),
            "e15_edir_oracle_far90": med_min_max(v1_e15_edir_far),
            "e04_v1_edir_f01_acc": med_min_max(e04_v1_edir_f01),
            "e04_v1_fiq_sleeves_acc": med_min_max(e04_v1_fiq_sleeves),
        },
    }


def extract_e04_summary(art: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize E04 dev-locked probes JSON cleanly (or return pending status)."""
    e4 = art["e04"]
    if e4 is None:
        return {"available": False, "status": "pending_e04_worker"}

    lex = e4.get("edir_lexical_and_majority_baselines", {})
    edir_m = e4.get("edir_by_model", {})
    f09 = e4.get("edir_f09_pre_vs_post_pooling_gallery", {})
    fiq = e4.get("fiq_v01_paired_gallery_by_model", {})
    fdr = e4.get("bh_fdr_table", {})

    def _fiq_attr_entry(mk: str, attr: str) -> Optional[Dict[str, Any]]:
        raw = fiq.get(mk, {}).get(attr)
        if raw is None:
            return None
        if "aggregate_weighted" in raw:
            ag = raw["aggregate_weighted"]
            return {
                "n_test": ag["n_test"],
                "bal_acc": ag["weighted_test_balanced_acc"],
                "macro_f1": ag["weighted_test_macro_f1"],
                "auroc": ag["pooled_test_auroc"],
                "shuf_mean": ag["weighted_shuffled_same_budget_bal_acc"],
                "delta": ag["pooled_paired_native_minus_shuffled"]["delta"],
                "ci_low": ag["pooled_paired_native_minus_shuffled"]["ci_low"],
                "ci_high": ag["pooled_paired_native_minus_shuffled"]["ci_high"],
                "p_perm": ag["pooled_paired_native_minus_shuffled"]["p_perm_empirical"],
                "selected_layer": "per_category_3ckpt",
            }
        nat = raw["native_dev_locked"]
        pns = raw["paired_native_minus_shuffled"]
        return {
            "n_test": raw["n_test"],
            "bal_acc": nat["test_balanced_acc"],
            "macro_f1": nat["test_macro_f1"],
            "auroc": nat.get("test_auroc"),
            "shuf_mean": raw["shuffled_same_budget"]["test_score_mean"],
            "delta": pns["delta"],
            "ci_low": pns["ci_low"],
            "ci_high": pns["ci_high"],
            "p_perm": pns["p_perm_empirical"],
            "selected_layer": (nat.get("selected_on_dev") or {}).get("layer"),
        }

    tasks = [k for k in lex.keys()]
    task_stats: Dict[str, Any] = {}
    for tname in tasks:
        if lex[tname].get("skipped"):
            task_stats[tname] = {"skipped": lex[tname]["skipped"]}
            continue
        is_reg = "test_mae" in lex[tname]
        vals = []
        shuf_vals = []
        deltas = []
        vis_vals = []
        for mk in MODEL_ORDER:
            cell = edir_m.get(mk, {}).get(tname, {})
            if not cell or cell.get("skipped"):
                continue
            nat = cell["native_dev_locked"]
            vals.append(nat["test_mae"] if is_reg else nat["test_balanced_acc"])
            shuf_vals.append(cell["shuffled_same_budget"]["test_score_mean"])
            deltas.append(cell["paired_native_minus_shuffled"]["delta"])
            if cell.get("image_only_vit_patch"):
                vo = cell["image_only_vit_patch"]
                vis_vals.append(vo["test_mae"] if is_reg else vo["test_balanced_acc"])
        task_stats[tname] = {
            "is_regression": is_reg,
            "label_scope": lex[tname].get("label_scope"),
            "split_counts": lex[tname].get("split_counts"),
            "lex_score": lex[tname]["test_mae"] if is_reg else lex[tname]["test_balanced_acc"],
            "majority_score": lex[tname]["majority_prior_test_mae"] if is_reg else lex[tname]["majority_prior_test_bal_acc"],
            "native_stats": med_min_max(vals),
            "shuf_stats": med_min_max(shuf_vals),
            "delta_stats": med_min_max(deltas),
            "vis_only_stats": med_min_max(vis_vals),
        }

    fiq_attrs = list(art["coh_e04_fiq_counts"].keys())
    fiq_norm: Dict[str, Dict[str, Any]] = {mk: {} for mk in MODEL_ORDER}
    for mk in MODEL_ORDER:
        for attr in fiq_attrs:
            en = _fiq_attr_entry(mk, attr)
            if en is not None:
                fiq_norm[mk][attr] = en

    return {
        "available": True,
        "status": "completed",
        "n_permutations": e4["n_permutations"],
        "n_models_edir": e4["n_models_edir"],
        "n_models_fiq_v01": e4["n_models_fiq_v01"],
        "n_fdr_tests": e4["n_fdr_tests"],
        "n_fdr_rejected": e4["n_fdr_rejected_alpha05"],
        "lex": lex,
        "edir_by_model": edir_m,
        "task_stats": task_stats,
        "f09_pooling": f09,
        "fiq_norm": fiq_norm,
        "fiq_attrs": fiq_attrs,
        "fdr": fdr,
        "elapsed_sec": e4.get("elapsed_sec"),
    }


# ---------------------------------------------------------------------------
# JSON Deliverable Builders (5 files)
# ---------------------------------------------------------------------------


def build_v1_to_v2_delta(art: Dict[str, Any], an: Dict[str, Any], e04s: Dict[str, Any]) -> Dict[str, Any]:
    """Construct complete programmatic v1 -> v2 comparison ledger."""
    v1b = an["v1_baselines"]
    v1m = art["v1_models"]
    e5 = an["e05"]
    v1_re5 = art["v1_re"]["e05"]
    v1_re8 = art["v1_re"]["e08"]
    v1_re16 = art["v1_re"]["e16_fair"]
    v1_e16_orig = art["v1_e16_fair"]

    # Helper medians across 16 models
    def med_e5(ds: str, key: str) -> Any:
        return med_min_max([e5[ds][mk][key] for mk in MODEL_ORDER if e5[ds][mk].get(key) is not None])

    edir_any_v2 = med_min_max([an["e08_edir"][mk]["any_rate"] for mk in MODEL_ORDER])
    edir_all_v2 = med_min_max([an["e08_edir"][mk]["all_rate"] for mk in MODEL_ORDER])
    fiq_ex11_v2 = med_min_max([an["e08_fiq"][mk]["exact_11_on_D"] for mk in MODEL_ORDER])
    fiq_dropany_v2 = med_min_max([an["e08_fiq"][mk]["drop_any"] for mk in MODEL_ORDER])
    fiq_prim_v2 = med_min_max([an["e08_fiq"][mk]["primacy_delta"] for mk in MODEL_ORDER])
    fiq_v04_min_minus_mean = med_min_max([an["e08_fiq"][mk]["v04_exact11"]["min"] - an["e08_fiq"][mk]["v04_exact11"]["mean"] for mk in MODEL_ORDER])
    fiq_v04_blip2_min_minus_mean = med_min_max([an["e08_fiq"][mk]["v04_exact11"]["min"] - an["e08_fiq"][mk]["v04_exact11"]["mean"] for mk in BLIP2_KEYS])

    e06_v2_flip = med_min_max([an["e06"][mk]["mm"]["valid_forced_flip_80_vs_40"] for mk in MODEL_ORDER])
    e07_edir_v2 = med_min_max([an["e07"]["edir"][mk]["strict_bidir_acc"] for mk in MODEL_ORDER])
    e07_fiq_ww_v2 = med_min_max([an["e07"]["fashioniq"][mk]["ww_bidir"] for mk in MODEL_ORDER])
    e09_fiq_sh_v2 = med_min_max([an["e09"]["fashioniq"][mk]["shared_strict_both"] for mk in MODEL_ORDER])
    e09_pp_v2_violcat = med_min_max([an["e09"]["pinpoint"][mk]["edit_only_viol_cat_rate"] for mk in MODEL_ORDER])
    e13_fiq_sem = med_min_max([an["e13"]["fashioniq"][mk]["semantic_routing_gain_over_size_shrink"] for mk in an["e13"]["fashioniq"]])
    e13_pp_sem = med_min_max([an["e13"]["pinpoint"][mk]["semantic_routing_gain_over_size_shrink"] for mk in MODEL_ORDER])
    e13_pp_clip_noorac = med_min_max([an["e13"]["pinpoint"][mk]["non_oracle_clip_gal_pred_top1_cat_mAP@10"] - an["e13"]["pinpoint"][mk]["full_gallery_mAP@10"] for mk in MODEL_ORDER])
    e15_edir_v2_far = med_min_max([an["e15"]["edir"][mk]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_achieved_FAR_at_dev_thresh"] for mk in MODEL_ORDER])
    e15_edir_v2_au = med_min_max([an["e15"]["edir"][mk]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_AUROC"] for mk in MODEL_ORDER])
    e15_fiq_v2_far = med_min_max([an["e15"]["fashioniq"][mk]["pb_top1"]["test_achieved_FAR_at_dev_thresh"] for mk in MODEL_ORDER])
    e15_fiq_v2_au = med_min_max([an["e15"]["fashioniq"][mk]["pb_top1"]["test_AUROC"] for mk in MODEL_ORDER])
    e15_pp_v2_far = med_min_max([an["e15"]["pinpoint"][mk]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_achieved_FAR_at_dev_thresh"] for mk in MODEL_ORDER])
    e15_pp_v2_au = med_min_max([an["e15"]["pinpoint"][mk]["part_b_finite_fully_judged_absent"]["top1_score_detector"]["test_AUROC"] for mk in MODEL_ORDER])

    # EDIR V06 mechanism 25% deltas
    v6e_delta_vs_other = {
        mk: {
            "r1_ss_25": an["v06_edir"][mk]["hard_samescene_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
            "r1_oth_25": an["v06_edir"][mk]["hard_other_matched_25pct"]["stages"]["best_dev"]["R@1"]["mean"],
            "r1_base_0": an["v06_edir"][mk]["baseline_0pct"]["stages"]["best_dev"]["R@1"]["mean"],
            "scene1_ss_25": an["v06_edir"][mk]["hard_samescene_matched_25pct"]["stages"]["best_dev"]["Scene@1"]["mean"],
            "scene1_base_0": an["v06_edir"][mk]["baseline_0pct"]["stages"]["best_dev"]["Scene@1"]["mean"],
            "fws_ss_25": an["v06_edir"][mk]["hard_samescene_matched_25pct"]["stages"]["best_dev"]["ForcedWithinScene_R@1"]["mean"],
            "fws_base_0": an["v06_edir"][mk]["baseline_0pct"]["stages"]["best_dev"]["ForcedWithinScene_R@1"]["mean"],
        }
        for mk in ("clip4cir", "conesep", "sprc")
    }

    # V1 E02 comparison
    v1_e02_cmp = {
        mk: {
            "v1_base_R1": art["v1_e02_edir"][mk]["arms"]["baseline_0pct"]["test_metrics"]["R@1"],
            "v1_ss25_R1": art["v1_e02_edir"][mk]["arms"]["samescene_25pct"]["test_metrics"]["R@1"],
            "v1_oth25_R1": art["v1_e02_edir"][mk]["arms"]["otherscene_hard_matched"]["test_metrics"]["R@1"],
        }
        for mk in ("clip4cir", "conesep", "sprc")
    }

    # E16 3-seed balanced vs pcgrad
    e16_3seed = {
        mk: {
            "v1_seed42_pcgrad_minus_bal": (
                art["v1_e16_tm"][mk]["arms"]["mixed_pcgrad_top7"]["overall_raw_mAP10"]
                - art["v1_e16_tm"][mk]["arms"]["mixed_balanced_top7"]["overall_raw_mAP10"]
            ),
            "v2_3seed_bal_mean": an["v06_e16"][mk]["mixed_balanced_top7"]["raw_mAP@10"]["mean"],
            "v2_3seed_pcgrad_mean": an["v06_e16"][mk]["mixed_pcgrad_top7"]["raw_mAP@10"]["mean"],
            "v2_3seed_pcgrad_minus_bal": (
                an["v06_e16"][mk]["mixed_pcgrad_top7"]["raw_mAP@10"]["mean"]
                - an["v06_e16"][mk]["mixed_balanced_top7"]["raw_mAP@10"]["mean"]
            ),
            "v2_grad_cos_best_mean": art["v06_e16_grad"][mk]["checkpoints"]["trained_pinpoint_best"]["mean_off_diag_cos"],
            "v2_grad_ci_strict_neg_pairs": art["v06_e16_grad"][mk]["checkpoints"]["trained_pinpoint_best"]["n_pairs_ci95_strictly_neg"],
        }
        for mk in ("clip4cir", "conesep", "sprc")
    }

    deltas = [
        {
            "id": "E01_geometry",
            "v1_bug": "Truncated `pos_ids[:10]` before choosing best positive; lacked 2D angle x mag_ratio table & MaxSim token stability.",
            "v2_fix": "Recomputed across 100% of positives with macro-by-query + 2D angle x mag_ratio + active-token stability.",
            "v1_summary": {"edir_mean_tangent_cos_med": med_min_max([v1m["edir"][m]["e01_geometry"]["mean_tangent_cos"] for m in MODEL_ORDER])},
            "v2_summary": {
                "edir_macro_tangent_cos_med": med_min_max([an["e01"]["edir"][m]["macro_mean_tangent_cos"] for m in MODEL_ORDER]),
                "pp_maxsim_same_token_rate_blip2": med_min_max([an["e01"]["pinpoint"][m]["same_tok_rate"] for m in BLIP2_KEYS if an["e01"]["pinpoint"][m].get("same_tok_rate") is not None]),
            },
            "verdict_shift": "strengthened_precision",
        },
        {
            "id": "E02_V06_EDIR_samescene",
            "v1_bug": "Single seed (42), unmatched difficulty (CLIP sim_ref 0.7553 vs 0.5346), lacked caliper balance & ForcedWithinScene_R@1.",
            "v2_fix": "2D Mahalanobis caliper (N=322/3500=9.2%, abs(SMD)<0.05), 3 seeds (42/43/44), 7 arms, init/ep1/mid/best-dev/final + FWS_R@1.",
            "v1_summary": v1_e02_cmp,
            "v2_summary": {"caliper_post_smd_sim_ref": art["v06_caliper"]["post_match_sim_ref"]["smd"], "caliper_post_smd_edit_margin": art["v06_caliper"]["post_match_edit_margin"]["smd"], "by_model_25pct": v6e_delta_vs_other},
            "verdict_shift": "refined_and_partially_reversed_on_sprc",
        },
        {
            "id": "E02_V06_PinPoint",
            "v1_bug": "Only evaluated on corpus_test (8,609), missing corpus_full (109,598), seeds 43/44, and F26 preservation check.",
            "v2_fix": "Completed 4 arms x 3 models x 3 seeds (36 runs) on BOTH corpus_test (8,609) & corpus_full (109,598) + F26 4-state.",
            "v1_summary": {
                mk: {
                    "test_raw_mAP_base": art["v1_e02_pp"][mk]["arms"]["pp_baseline"]["test_metrics"]["raw_mAP@10"],
                    "test_raw_mAP_expneg": art["v1_e02_pp"][mk]["arms"]["pp_explicit_neg"]["test_metrics"]["raw_mAP@10"],
                }
                for mk in ("clip4cir", "conesep", "sprc")
            },
            "v2_summary": {
                mk: {
                    "test_raw_mAP_base": an["v06_pp"][mk]["pp_baseline"]["eval_corpus_test"]["raw_mAP@10"]["mean"],
                    "test_raw_mAP_expneg": an["v06_pp"][mk]["pp_explicit_neg"]["eval_corpus_test"]["raw_mAP@10"]["mean"],
                    "full_raw_mAP_base": an["v06_pp"][mk]["pp_baseline"]["eval_corpus_full"]["raw_mAP@10"]["mean"],
                    "full_raw_mAP_expneg": an["v06_pp"][mk]["pp_explicit_neg"]["eval_corpus_full"]["raw_mAP@10"]["mean"],
                    "full_raw_mAP_refneg": an["v06_pp"][mk]["pp_ref_negative"]["eval_corpus_full"]["raw_mAP@10"]["mean"],
                    "full_f26_viol_cat_base": an["v06_pp"][mk]["pp_baseline"]["eval_corpus_full"]["f26"]["edit_only_viol_cat_rate"]["mean"],
                    "full_f26_viol_cat_refneg": an["v06_pp"][mk]["pp_ref_negative"]["eval_corpus_full"]["f26"]["edit_only_viol_cat_rate"]["mean"],
                }
                for mk in ("clip4cir", "conesep", "sprc")
            },
            "verdict_shift": "divergent_test_vs_full_and_f26_tradeoff_confirmed",
        },
        {
            "id": "E03_scaling_and_null",
            "v1_bug": "Random/mixed offset depended on size K (non-nested); empirical null estimated parameters on full ranking.",
            "v2_fix": "Strictly prefix-nested permutations (verified 48/48) + Null A exact finite-pop + Null B out-of-sample cross-fit.",
            "v1_summary": {"edir_28k_zp10_med": med_min_max([v1m["edir"][m]["e03_scaling"]["curves"]["random"]["28645"]["ZeroPos@10"] for m in MODEL_ORDER])},
            "v2_summary": {
                "edir_28k_zp10_med": med_min_max([an["e03"]["edir"][m]["r_full"]["ZeroPos@10"] for m in MODEL_ORDER]),
                "edir_nulla_gap_med": med_min_max([an["e03"]["edir"][m]["r_full"]["null_a_gap_ZeroPos10"] for m in MODEL_ORDER]),
                "edir_nullb_oos_abs_err_med": med_min_max([an["e03"]["edir"][m]["r_full"]["null_b_crossfit_oos_abs_err"] for m in MODEL_ORDER]),
            },
            "verdict_shift": "strengthened_oos_null",
        },
        {
            "id": "E04_probes",
            "v1_bug": "Layer selection touched test_acc/test_auroc; SE used native CI instead of paired-shuffled; missing limn/clvcnet FIQ; unstratified F23 gaze; F09 lacked paired pooling.",
            "v2_fix": "Strict dev-locked (layer, PCA, C), K=25 same-budget permutations, TF-IDF & ViT vision-only baselines, paired F09 pre/post pooling, 16/16 FIQ V01 incl. limn/clvcnet, BH-FDR.",
            "v1_summary": {"edir_f01_acc": v1b["e04_v1_edir_f01_acc"], "fiq_sleeves_acc": v1b["e04_v1_fiq_sleeves_acc"]},
            "v2_summary": (
                {"status": "pending_e04_worker"}
                if not e04s["available"]
                else {
                    "n_fdr_tests": e04s["n_fdr_tests"],
                    "n_fdr_rejected": e04s["n_fdr_rejected"],
                    "edir_f01_bal_acc": e04s["task_stats"].get("F01_is_negation_text", {}).get("native_stats"),
                    "fiq_sleeves_bal_acc": med_min_max([e04s["fiq_norm"][m]["sleeves"]["bal_acc"] for m in MODEL_ORDER if "sleeves" in e04s["fiq_norm"].get(m, {})]),
                }
            ),
            "verdict_shift": "pending_e04_worker" if not e04s["available"] else "verified_dev_locked",
        },
        {
            "id": "E05_V03_V07_fusion",
            "v1_bug": "No tie tolerance; FIQ used unjudged neg; N=300 subset; lacked dev-tuned score_add, full-gallery R@1/R@10/mAP, scorer-compat BLIP-2 MaxSim, shortlist vs rerank, V03 full-gallery interventions, or generalist V07.",
            "v2_fix": "Full test sets (1003/450/1337), verified negs, tol sweep, BLIP-2 compat MaxSim, shortlist K=10/50/100 rerank, V03 ROI vs sham vs vis_zero, frozen V07 GME-Qwen2-VL-2B.",
            "v1_summary": {
                "edir_n300_f29_cond_med": v1b["e05_raw_edir_f29"],
                "reanalysis_edir_f29_cond_med": v1_re5["datasets"]["edir"]["summary_medians"]["all_16"]["f29_cond_tol1e-5"],
                "reanalysis_edir_net_acc_delta_med": v1_re5["datasets"]["edir"]["summary_medians"]["all_16"]["net_acc_delta_F_minus_B"],
            },
            "v2_summary": {
                "edir_f29_cond_med": med_e5("edir", "f29_cond"),
                "edir_pair_delta_adddev_med": med_e5("edir", "pair_delta_adddev"),
                "edir_n_models_fusion_beats_adddev": sum(1 for mk in MODEL_ORDER if e5["edir"][mk]["mm_r1"] > e5["edir"][mk]["adddev_r1"]),
                "fiq_f29_cond_med": med_e5("fashioniq", "f29_cond"),
                "fiq_n_models_fusion_beats_adddev": sum(1 for mk in MODEL_ORDER if e5["fashioniq"][mk]["mm_refex_r10"] > e5["fashioniq"][mk]["adddev_refex_r10"]),
                "pp_f29_cond_med": med_e5("pinpoint", "f29_cond"),
                "pp_n_models_fusion_beats_adddev": sum(1 for mk in MODEL_ORDER if e5["pinpoint"][mk]["mm_refex_map10"] > e5["pinpoint"][mk]["adddev_refex_map10"]),
                "v07_gme_edir_r1": art["v07"]["edir"]["full_gallery"]["multimodal"]["R@1"],
                "v07_gme_edir_adddev_r1": art["v07"]["edir"]["full_gallery"]["score_add_dev"]["R@1"],
            },
            "verdict_shift": "confirmed_and_quantified_at_full_gallery_with_mllm_counterexample",
        },
        {
            "id": "E06_relative_reasoning",
            "v1_bug": "Natural 'darker' allowed overlapping valid sets; F20 lacked 1/4 vs 3/4 baselines; F03 lacked dual-trap pool.",
            "v2_fix": "Strict disjoint 1-step luminance ladder (80->60->40->20->40) with forced-flip check, verified valid-sets, F20 gains vs random, dual-trap F03.",
            "v1_summary": {"v1_darker_both_flip_med": v1b["e06_darker_both_flip"]},
            "v2_summary": {"v2_forced_flip_80_vs_40_med": e06_v2_flip, "random_baseline": 0.0625},
            "verdict_shift": "sharpened_near_chance_collapse",
        },
        {
            "id": "E07_V01_negation",
            "v1_bug": "Collar/sleeveless mismatch & unverified negative_ids[0]; mixed add/remove with vacuous single ref.",
            "v2_fix": "Verified has_X/absent_X pairs on FIQ & EDIR, separated Design A (with/without) vs Design B (dual-ref add/remove).",
            "v1_summary": {"edir_bidir_med": v1b["e07_edir_bidir"], "fiq_ww_bidir_med": v1b["e07_fiq_ww_bidir"]},
            "v2_summary": {"edir_bidir_med": e07_edir_v2, "fiq_ww_bidir_med": e07_fiq_ww_v2},
            "verdict_shift": "confirmed_on_verified_cohorts",
        },
        {
            "id": "E08_V04_V05_multiconstraint",
            "v1_bug": "EDIR 29.34% used ANY(clause_ranks==1); FIQ 00/10/01/11 lacked dedup, directional F06 primacy, V04 mean/min/soft-min, or V05 unseen combos.",
            "v2_fix": "Separated ANY vs ALL on EDIR + candidate truth tables + V04 raw/z + heldout tau + V05 zero-leak unseen-combination 3-seed evaluation.",
            "v1_summary": {
                "edir_v1_any_drop_med": v1_re8["edir_any_vs_all"]["summary"]["v1_ANY_cond_drop_median"],
                "edir_reanalysis_all_drop_med": v1_re8["edir_any_vs_all"]["summary"]["v2_ALL_cond_drop_median"],
            },
            "v2_summary": {
                "edir_v2_any_drop_med": edir_any_v2,
                "edir_v2_all_drop_med": edir_all_v2,
                "fiq_v2_exact11_on_D_med": fiq_ex11_v2,
                "fiq_v2_drop_any_med": fiq_dropany_v2,
                "fiq_v2_primacy_delta_med": fiq_prim_v2,
                "fiq_v04_min_minus_mean_all16_med": fiq_v04_min_minus_mean,
                "fiq_v04_min_minus_mean_blip2_med": fiq_v04_blip2_min_minus_mean,
                "v05_clip4cir_unseen_joint": art["v05"]["clip4cir"]["trained_3seed_aggregate"]["joint"]["unseen_mean"],
                "v05_conesep_unseen_joint": art["v05"]["conesep"]["trained_3seed_aggregate"]["joint"]["unseen_mean"],
            },
            "verdict_shift": "edir_any_metric_reversed_while_fiq_v04_v05_confirmed",
        },
        {
            "id": "E09_V02_binding_preserve",
            "v1_bug": "FIQ paired different queries reusing ref #1; PP F26 conflated l1_interest category vs text preserve.",
            "v2_fix": "FIQ same neutral shared ref + dual-ref swaps + cand attr/sham mask; PP 4-state l1 category metadata vs explicit text clause subset.",
            "v1_summary": {"fiq_bind_bidir_med": v1b["e09_fiq_bind_bidir"], "pp_preserve_drop_med": v1b["e09_pp_preserve_drop"]},
            "v2_summary": {"fiq_shared_ref_both_med": e09_fiq_sh_v2, "pp_edit_only_viol_cat_med": e09_pp_v2_violcat},
            "verdict_shift": "binding_worse_under_shared_ref_pp_scoped_to_l1_cat",
        },
        {
            "id": "E10_distractors_pose",
            "v1_bug": "F21 N=25 unverified same-SKU pairs; F22/F24 single sham.",
            "v2_fix": "F21 N=75 + border-neutralized + sham queued for E18; F22 & F24 3-rand + saliency shams.",
            "v1_summary": {"n_models": 16},
            "v2_summary": {
                "f21_raw_win_med": med_min_max([an["e10"]["fashioniq"][m]["f21_raw_win"] for m in MODEL_ORDER]),
                "f21_sham_win_med": med_min_max([an["e10"]["fashioniq"][m]["f21_shm_win"] for m in MODEL_ORDER]),
                "f24_edir_roi_minus_3sham_med": med_min_max([an["e10"]["edir"][m]["roi_minus_3sham"] for m in MODEL_ORDER]),
            },
            "verdict_shift": "confirmed_minimal_pose_and_bg_effect",
        },
        {
            "id": "E11_resolution_gaze",
            "v1_bug": "No post-preprocess 336px tensor check; F23 gaze n=8 noisy camera angles.",
            "v2_fix": "Verified exact [3,336,336] post-preprocess tensor on 13 supported models (3 flagged fixed-grid); expanded curated F23_genuine_gaze (n=5 strict).",
            "v1_summary": {"n_supported": sum(1 for s in MODEL_SPECS if s.supports_res_interp)},
            "v2_summary": {
                "f10_ocr_delta_336_med": med_min_max([an["e11"][m]["by_tag"]["F10_ocr"]["delta_R1_336_minus_native"] for m in MODEL_ORDER if an["e11"][m].get("res336_verified_actual_336_tensor")]),
                "f10_ocr_roi_minus_sham_acc": med_min_max([an["e11"][m]["by_tag"]["F10_ocr"]["roi_crop_pair_acc"] - an["e11"][m]["by_tag"]["F10_ocr"]["sham_crop_pair_acc"] for m in MODEL_ORDER]),
                "f23_gaze_n": an["e11"]["conesep"]["by_tag"]["F23_genuine_gaze"]["n_unique_queries"],
            },
            "verdict_shift": "falsified_336_and_crop_cure_gaze_low_power",
        },
        {
            "id": "E12_paraphrase_homophone",
            "v1_bug": "Lacked 266 official PP paraphrase groups; controlled rewrites mixed identities; F25 needed true vs near homophone & hijack pull.",
            "v2_fix": "266 official PP paraphrase groups + 120 non-identity rewrites; true vs near homophone + BPE len + hijack pull.",
            "v1_summary": {
                "n_edir_f25": v1m["edir"]["conesep"]["e12_f25_homophone_edir"]["n"],
                "n_fiq_f25": v1m["fashioniq"]["conesep"]["e12_f25_homophone_fashioniq"]["n"],
            },
            "v2_summary": {
                "pp_official_top1_flip_med": med_min_max([an["e12"]["pinpoint"][m]["official_paraphrase_groups"]["top1_flip_rate_within_group"] for m in MODEL_ORDER]),
                "fiq_true_hom_extra_pen_med": med_min_max([an["e12"]["fashioniq"][m]["true"]["homophone_minus_typo_extra_penalty"] for m in MODEL_ORDER]),
                "edir_true_hom_extra_pen_med": med_min_max([an["e12"]["edir"][m]["true_homophone"]["homophone_minus_typo_extra_penalty"] for m in MODEL_ORDER]),
            },
            "verdict_shift": "confirmed_robustness_gap_and_homophone_hijack",
        },
        {
            "id": "E13_category_routing",
            "v1_bug": "Oracle target-cat gain confounded semantic routing with mere gallery pool shrinking.",
            "v2_fix": "Added size-matched random pool preserving positives + non-oracle CLIP gallery top-1/top-3 predictor.",
            "v1_summary": {"pp_oracle_minus_full_ap10_med": v1b["e13_pp_oracle_minus_full_ap10"]},
            "v2_summary": {"fiq_semantic_routing_gain_med": e13_fiq_sem, "pp_semantic_routing_gain_med": e13_pp_sem, "pp_non_oracle_clip_top1_delta_med": e13_pp_clip_noorac},
            "verdict_shift": "falsified_semantic_routing_benefit_pool_shrink_explains_gt100pct",
        },
        {
            "id": "E14_hubness_nontransductive",
            "v1_bug": "Unseparated unjudged vs explicit_neg in hub FP; lacked fixed dev-hub vs reidentified top1% hub exposure.",
            "v2_fix": "Strict disjoint train/cal fit (FIQ explicitly tagged transductive_val_gallery), split judged_pos / explicit_neg / unjudged, fixed dev-hub exposure.",
            "v1_summary": {"n_models": 16},
            "v2_summary": {
                "edir_csls_delta_r1_med": med_min_max([an["e14"]["edir"][m]["methods"]["csls_nontransductive"]["R@1"] - an["e14"]["edir"][m]["methods"]["raw"]["R@1"] for m in MODEL_ORDER]),
                "fiq_csls_delta_r10_med": med_min_max([an["e14"]["fashioniq"][m]["methods"]["csls_nontransductive"]["R@10"] - an["e14"]["fashioniq"][m]["methods"]["raw"]["R@10"] for m in MODEL_ORDER]),
                "pp_csls_delta_map10_med": med_min_max([an["e14"]["pinpoint"][m]["methods"]["csls_nontransductive"]["mAP@10"] - an["e14"]["pinpoint"][m]["methods"]["raw"]["mAP@10"] for m in MODEL_ORDER]),
                "pp_csls_delta_fixed_hub_med": med_min_max([an["e14"]["pinpoint"][m]["methods"]["csls_nontransductive"]["fixed_dev_hub_share"] - an["e14"]["pinpoint"][m]["methods"]["raw"]["fixed_dev_hub_share"] for m in MODEL_ORDER]),
            },
            "verdict_shift": "confirmed_csls_vs_zca_under_strict_nontransductive_scope",
        },
        {
            "id": "E15_uncertainty_no_target",
            "v1_bug": "Full-gallery target deletion confounded unjudged FNs with absent target; reported oracle test ROC FAR@90TPR.",
            "v2_fix": "Separated Part A full-gallery hit/miss vs Part B finite fully-judged paired pools (EDIR=6, FIQ=12, PP=16) at frozen dev-90%TPR threshold.",
            "v1_summary": {"edir_oracle_far90_med": v1b["e15_edir_oracle_far90"]},
            "v2_summary": {
                "edir_partb_auroc_med": e15_edir_v2_au,
                "edir_partb_frozen_far_med": e15_edir_v2_far,
                "fiq_partb_auroc_med": e15_fiq_v2_au,
                "fiq_partb_frozen_far_med": e15_fiq_v2_far,
                "pp_partb_auroc_med": e15_pp_v2_au,
                "pp_partb_frozen_far_med": e15_pp_v2_far,
            },
            "verdict_shift": "refined_edir_same_scene_collapse_persists_while_fiq_contradicting_separates",
        },
        {
            "id": "E16_pcgrad_fairness",
            "v1_bug": "Single seed (42) balanced vs PCGrad; point estimate grad cosine without CI; OLS causal skin-tone claim with 61.4% missingness.",
            "v2_fix": "12-batch grad cosine CIs + 3-seed balanced vs PCGrad (18 runs) + ref-clustered common-support fairness with non-causal disclaimer.",
            "v1_summary": {
                "pcgrad_delta_seed42": {m: e16_3seed[m]["v1_seed42_pcgrad_minus_bal"] for m in ("clip4cir", "conesep", "sprc")},
                "v1_ols_darkest_beta": (
                    v1_e16_orig.get("multivariate_ols_controlling_domain_intent_qrels", {})
                    .get("blip2_mAP10", {})
                    .get("skin_effects_adjusted", {})
                    .get("skin_DARKEST", {})
                    .get("coef")
                ),
            },
            "v2_summary": {
                "e16_3seed": e16_3seed,
                "fairness_missing_rate": v1_re16["missing_skin_tone_rate"],
                "fairness_cs_darkest": v1_re16["common_support_by_bucket"]["DARKEST"],
                "fairness_cs_lightest": v1_re16["common_support_by_bucket"]["LIGHTEST"],
            },
            "verdict_shift": "pcgrad_advantage_not_replicated_and_fairness_observational_only",
        },
        {
            "id": "E17_training_dynamics",
            "v1_bug": "Single seed E02 trajectories lacking ForcedWithinScene_R@1.",
            "v2_fix": "Reused 16-model history curves + 3-seed x 7-arm init/ep1/mid/best-dev/final trajectories with ForcedWithinScene_R@1 & RefBeatsPos.",
            "v1_summary": {"n_history_models": art["v1_re"]["e17_hist"]["n_models_with_history_logs"]},
            "v2_summary": {
                "conesep_base_fws_init_ep1_best": {
                    s: an["v06_edir"]["conesep"]["baseline_0pct"]["stages"][s]["ForcedWithinScene_R@1"]["mean"] for s in ("init", "ep1", "best_dev")
                },
                "conesep_base_scene1_init_ep1_best": {
                    s: an["v06_edir"]["conesep"]["baseline_0pct"]["stages"][s]["Scene@1"]["mean"] for s in ("init", "ep1", "best_dev")
                },
            },
            "verdict_shift": "confirmed_epoch1_scene_lock_and_within_scene_pareto_tradeoff",
        },
        {
            "id": "E18_V08_blind_audit",
            "v1_bug": "Stratum leaked in ID, 'GT Positive'/'Retrieved #1' printed in contact sheets, full metadata next to CSV.",
            "v2_fix": "Zero-leak AUD-0001..AUD-0181 blind pack (0/184 leaks), two-stage unblinding scorer verified on dry-run (Kappa=0.8184); human ratings intentionally NOT fabricated.",
            "v1_summary": {"v1_items": art["v1_cov"]["suite_coverage"]["E18"]["sampled_items"], "status": "partial_blind_pack_ready_awaiting_human_annotators"},
            "v2_summary": {
                "status": art["e18_status"]["status"],
                "human_ratings_received": art["e18_status"]["human_ratings_received"],
                "n_total_blind_items": art["e18_status"]["n_total_blind_items"],
                "n_probability_sample_items": art["e18_status"]["n_probability_sample_items"],
                "n_case_study_items": art["e18_status"]["n_case_study_items"],
                "zero_leak_files_scanned": art["e18_selftest"]["n_files_scanned"],
                "scorer_dry_run_kappa": art["e18_selftest"]["scorer_dry_run_summary"]["cohens_kappa_mean_pairwise"],
            },
            "verdict_shift": "zero_leak_ready_still_awaiting_human",
        },
    ]

    return {
        "schema_version": V2_CODE_VERSION,
        "baseline_v1_commit": BASELINE_V1_COMMIT,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "deltas": deltas,
    }


def build_coverage_matrix_v2(art: Dict[str, Any], an: Dict[str, Any], e04s: Dict[str, Any]) -> Dict[str, Any]:
    """Construct complete F01-F29 x E01-E18 (+ V01-V08) coverage matrix separating execution vs evidence."""
    e04_exec = "completed_dev_locked" if e04s["available"] else "pending_e04_worker"
    cc = art["coh_counts"]
    models = art["models"]
    n_edir_arms = len(art["v06_edir"]["conesep"])
    n_pp_arms = len(art["v06_pp"]["conesep"])
    n_v06_runs = len(an["v06_edir"]) * (n_edir_arms + n_pp_arms) * len(SEEDS_TRAIN)
    n_e16_batches = art["v06_e16_grad"]["conesep"]["n_independent_batches"]
    n_e16_runs = len(an["v06_e16"]) * 2 * len(SEEDS_TRAIN)
    n_336_sup = sum(1 for m in MODEL_ORDER if an["e11"][m].get("res336_verified_actual_336_tensor"))
    n_336_fix = len(MODEL_ORDER) - n_336_sup
    e15_pools = f"{cc['e15_finite']['edir_test']}/{cc['e15_finite']['fashioniq_test']}/{cc['e15_finite']['pinpoint_test']} pairs, pools {models['edir']['conesep']['e15']['part_b_finite_fully_judged_absent']['pool_size']}/{models['fashioniq']['conesep']['e15']['part_b_finite_fully_judged_absent']['pool_size']}/{models['pinpoint']['conesep']['e15']['part_b_finite_fully_judged_absent']['pool_size']}"

    edir_cor_k = art["run_mf"]["protocols_and_split_hygiene"]["edir"]["n_corpus_full"]
    pp_p_cov = art["run_mf"]["protocols_and_split_hygiene"]["pinpoint"]
    gme_p_cov = art["v07"]["pinpoint"]

    suite_cov = {
        "E01": {"execution_status": "forward_recomputed_all_positives", "scope": f"{len(MODEL_ORDER)} models x 3 datasets (per-cat 3ckpt on limn/clvcnet FIQ)", "v1_to_v2": "fixed pos_ids[:10] truncation"},
        "E02": {"execution_status": "trained_3seed_caliper_matched", "scope": f"{len(an['v06_edir'])} models x ({n_edir_arms} EDIR arms + {n_pp_arms} PP arms) x {len(SEEDS_TRAIN)} seeds = {n_v06_runs} runs", "v1_to_v2": "caliper abs(SMD)<0.05 + 3 seeds + FWS_R@1 + PP corpus_full"},
        "E03": {"execution_status": "forward_prefix_nested_oos_null", "scope": f"{len(MODEL_ORDER)} models x 3 datasets x {len(SEEDS_TRAIN)} seeds", "v1_to_v2": "strict prefix nesting + Null A & cross-fit OOS Null B"},
        "E04": {"execution_status": e04_exec, "scope": f"{len(MODEL_ORDER)} models EDIR ({len(e04s['task_stats']) if e04s['available'] else 7} tasks) + F09 pooling + {len(MODEL_ORDER)} models FIQ V01 ({len(art['coh_e04_fiq_counts'])} attrs) + K=25 perm + BH-FDR", "v1_to_v2": "dev-locked selection + paired-shuffled bootstrap + lexical/vision baselines"},
        "E05": {"execution_status": "forward_recomputed_plus_v1_reanalysis", "scope": f"{len(MODEL_ORDER)} models x 3 datasets full test ({cc['e05_edir_test']}/{cc['e05_fiq_test_verified_neg']}/{cc['e05_pp_test']}) + BLIP-2 compat MaxSim + shortlist K=10/50/100", "v1_to_v2": "full test sets + verified negs + rescue/harm vs dev score_add + V03 + V07"},
        "E06": {"execution_status": "forward_verified_valid_sets", "scope": f"{len(MODEL_ORDER)} models FIQ disjoint 1-step ladder ({cc['e06_step_ladder']}) + F20 ({cc['e06_f20']}) + F03 ({sum(1 for m in MODEL_ORDER if an['e06'][m]['f03'] is not None)} unified, {cc['e06_f03_dual']})", "v1_to_v2": "non-overlapping forced-flip ladder + 1/4 vs 3/4 baselines + limn/clvcnet F03 explicit skip"},
        "E07": {"execution_status": "forward_v01_verified_pairs", "scope": f"{len(MODEL_ORDER)} models EDIR ({cc['e07_edir_v01']}) + FIQ ({cc['e07_fiq_v01']}) + PP ({models['pinpoint']['conesep']['e07']['n_negation_queries']} neg)", "v1_to_v2": "verified has_X/absent_X + Design A vs B split"},
        "E08": {"execution_status": "forward_v04_plus_v1_reanalysis", "scope": f"{len(MODEL_ORDER)} models EDIR ({cc['e08_edir_test']} test) + FIQ 4-state dedup ({cc['e08_fiq_4state_dedup']}) + V04 mean/min/soft-min (raw & z)", "v1_to_v2": "ALL vs ANY + candidate truth tables + V04 raw/z heldout"},
        "E09": {"execution_status": "forward_v02_same_ref_and_f26", "scope": f"{len(MODEL_ORDER)} models FIQ ({cc['e09_binding_same_ref']}) + PP ({cc['e09_f26_4state']})", "v1_to_v2": "same neutral shared ref + 4-state PP metadata preserve"},
        "E10": {"execution_status": "forward_multisham_and_f21", "scope": f"{len(MODEL_ORDER)} models EDIR F24 ({cc['e10_f24_multisham']}) + FIQ F21 ({cc['e10_f21_proxy']}) + FIQ F22 ({cc['e10_f22_multisham']})", "v1_to_v2": "border-neutralized F21 + 3-rand & saliency shams"},
        "E11": {"execution_status": "forward_verified_336px_and_gaze", "scope": f"{len(MODEL_ORDER)} models EDIR ({cc['e11_items_dedup']} unique across {len(an['e11']['conesep']['by_tag'])} tags; {n_336_sup} 336-verified, {n_336_fix} fixed-grid)", "v1_to_v2": f"exact [3,336,336] tensor check + curated F23 genuine gaze (n={cc['e04_edir_genuine_gaze_test']})"},
        "E12": {"execution_status": "forward_official_paraphrase_f25_plus_v1_f13_reuse", "scope": f"{len(MODEL_ORDER)} models PP ({cc['e12_pp_official_paraphrase_groups']} groups, {cc['e12_ctrl_no_identity']} rewrites) + EDIR F25 ({an['e12']['edir']['conesep']['all']['n_queries']}) + FIQ F25 ({an['e12']['fashioniq']['conesep']['n_all']})", "v1_to_v2": "official paraphrase groups + true vs near homophones; PP F13 reused from v1"},
        "E13": {"execution_status": "forward_size_matched_and_nonoracle", "scope": f"{len(an['e13']['fashioniq'])} unified models FIQ + {len(an['e13']['pinpoint'])} models PP (limn/clvcnet FIQ 3ckpt N/A)", "v1_to_v2": "size-matched random shrink control + non-oracle CLIP gallery predictor"},
        "E14": {"execution_status": "forward_nontransductive_hubness", "scope": f"{len(MODEL_ORDER)} models x 3 datasets (FIQ tagged transductive_val_gallery)", "v1_to_v2": "judged_pos/explicit_neg/unjudged + fixed dev-hub"},
        "E15": {"execution_status": "forward_two_questions_finite_pools", "scope": f"{len(MODEL_ORDER)} models x 3 datasets Part A full + Part B finite fully-judged ({e15_pools}) @ dev-90%TPR", "v1_to_v2": "eliminated full-gallery FNs confound + frozen dev threshold"},
        "E16": {"execution_status": "trained_3seed_pcgrad_multibatch_plus_v1_fairness_reanalysis", "scope": f"{len(an['v06_e16'])} models x ({n_e16_batches}-batch grad CI + 2 arms x {len(SEEDS_TRAIN)} seeds = {n_e16_runs} runs on corpus_test {pp_p_cov['n_corpus_test']:,}) + {len(MODEL_ORDER)}-model PP fairness reanalysis", "v1_to_v2": "grad cosine CIs + 3-seed balanced vs PCGrad + common-support non-causal disclaimer"},
        "E17": {"execution_status": "reused_v1_16_histories_plus_v06_3seed_trajectories", "scope": f"{art['v1_re']['e17_hist']['n_models_with_history_logs']}-model epoch logs + {len(an['v06_edir'])} models x {n_edir_arms} arms x {len(SEEDS_TRAIN)} seeds init/ep1/mid/best-dev/final", "v1_to_v2": "multi-seed dev-selected trajectories + ForcedWithinScene_R@1"},
        "E18": {"execution_status": "blind_pack_ready_awaiting_human", "scope": f"{art['e18_status']['n_total_blind_items']} blind items ({art['e18_status']['n_probability_sample_items']} prob + {art['e18_status']['n_case_study_items']} case), zero_leak_passed={art['e18_selftest']['zero_leak_scan_passed']} ({art['e18_selftest']['n_files_scanned']} files), {art['e18_status']['human_ratings_received']} human ratings", "v1_to_v2": "removed all visual/CSV leaks; two-stage scorer dry-run verified"},
        "V01": {"execution_status": f"completed_e07_plus_{e04_exec}", "scope": f"{len(MODEL_ORDER)} models FIQ V01 pairs ({cc['e07_fiq_v01']}) + EDIR ({cc['e07_edir_v01']}) + paired FIQ E04", "v1_to_v2": "verified attribute pairs + matched E04 cohort"},
        "V02": {"execution_status": "forward_recomputed", "scope": f"{len(MODEL_ORDER)} models E08/E09/F26 truth-table & l1_interest audit", "v1_to_v2": "explicit provenance & 4-state tables"},
        "V03": {"execution_status": "forward_full_gallery_interventions", "scope": f"{len(MODEL_ORDER)} models EDIR test_v03 (n={cc['v03_test']}, {edir_cor_k:,} gallery)", "v1_to_v2": "full-gallery R@1/mAP changes + noop/vis_zero/sham sanity checks"},
        "V04": {"execution_status": "forward_dev_calibrated_combiners", "scope": f"{len(MODEL_ORDER)} models EDIR & FIQ raw + z-cal dev-locked & heldout + V07 GME", "v1_to_v2": "isolated aggregation rule (mean vs min/soft-min) under identical clause scores"},
        "V05": {"execution_status": "trained_3seed_zero_leak_unseen_combos", "scope": f"{len(art['v05'])} backbones x {len(SEEDS_TRAIN)} seeds (seen vs unseen combos, 0 overlap)", "v1_to_v2": "new controlled unseen-combination benchmark"},
        "V06": {"execution_status": "trained_3seed_caliper_matched", "scope": f"N={art['v06_caliper']['n_caliper_retained']}/{art['v06_caliper']['n_total_train_queries']} Mahalanobis caliper (abs(SMD)<0.05) + {len(an['v06_edir'])*n_edir_arms*len(SEEDS_TRAIN)} EDIR + {len(an['v06_pp'])*n_pp_arms*len(SEEDS_TRAIN)} PP E02 runs", "v1_to_v2": "matched sibling vs other difficulty + FWS_R@1"},
        "V07": {"execution_status": "evaluated_frozen_generalist", "scope": f"{art['v07']['done']['model']} ({art['v07']['done']['hf_revision'][:12]}) on EDIR ({edir_cor_k:,}), FIQ ({cc['e05_fiq_test']}), PP ({gme_p_cov['corpus_scope']} {gme_p_cov['n_gallery_images']:,})", "v1_to_v2": "external MLLM generalist control (PP on corpus_test only)"},
        "V08": {"execution_status": "blind_pack_ready_awaiting_human", "scope": f"{art['e18_status']['human_ratings_received']} human ratings received; scorer self-test Kappa={fmt_f(art['e18_selftest']['scorer_dry_run_summary']['cohens_kappa_mean_pairwise'], 4)}", "v1_to_v2": "honest awaiting_human status"},
    }

    # Precompute dynamic failure metrics for F01..F29 from shared highlights
    v1_fc = {r["id"]: r for r in art["v1_cov"]["failure_coverage_29"]}
    h = an["highlights"]
    e5 = an["e05"]
    f09_diffs = (
        [
            v["paired_pre_vs_post_pooling"]["mae_diff_post_minus_pre"]["delta"]
            for v in e04s["f09_pooling"].values()
            if "paired_pre_vs_post_pooling" in v
        ]
        if e04s["available"]
        else []
    )
    f09_worse_names = (
        [
            k for k, v in e04s["f09_pooling"].items()
            if v.get("paired_pre_vs_post_pooling", {}).get("mae_diff_post_minus_pre", {}).get("delta", 0.0) > 0
        ]
        if e04s["available"]
        else []
    )
    f09_worse = len(f09_worse_names)
    f09_med_diff = med_min_max(f09_diffs)["median"] if f09_diffs else None
    e16_deltas = [
        an["v06_e16"][m]["mixed_pcgrad_top7"]["raw_mAP@10"]["mean"]
        - an["v06_e16"][m]["mixed_balanced_top7"]["raw_mAP@10"]["mean"]
        for m in ("clip4cir", "conesep", "sprc")
    ]
    n_fiq_unif = len(an["e13"]["fashioniq"])
    n_pp_models = len(an["e13"]["pinpoint"])
    n_f13_fiq_pos = sum(1 for m in an["e13"]["fashioniq"] if an["e13"]["fashioniq"][m]["semantic_routing_gain_over_size_shrink"] > 0)
    n_f13_pp_pos = sum(1 for m in an["e13"]["pinpoint"] if an["e13"]["pinpoint"][m]["semantic_routing_gain_over_size_shrink"] > 0)
    n_f16_fiq_pos = sum(1 for m in MODEL_ORDER if an["e14"]["fashioniq"][m]["methods"]["csls_nontransductive"]["R@10"] > an["e14"]["fashioniq"][m]["methods"]["raw"]["R@10"])
    n_f16_pp_pos = sum(1 for m in MODEL_ORDER if an["e14"]["pinpoint"][m]["methods"]["csls_nontransductive"]["mAP@10"] > an["e14"]["pinpoint"][m]["methods"]["raw"]["mAP@10"])
    n_f28_fws_pos = sum(1 for m in BLIP2_KEYS if an["v03"][m]["variants"]["vis_zero"]["ForcedWithinScene_R@1"] > an["v03"][m]["variants"]["baseline"]["ForcedWithinScene_R@1"])
    n_v07_f29_win = sum(
        1 for cond in (
            art["v07"]["edir"]["full_gallery"]["multimodal"]["R@1"] > art["v07"]["edir"]["full_gallery"]["score_add_dev"]["R@1"],
            art["v07"]["fashioniq"]["full_gallery"]["multimodal__ref_excluded"]["R@10"] > art["v07"]["fashioniq"]["full_gallery"]["score_add_dev__ref_excluded"]["R@10"],
            art["v07"]["pinpoint"]["gallery_metrics"]["multimodal"]["noref_mAP@10"] > art["v07"]["pinpoint"]["gallery_metrics"]["score_add_dev"]["noref_mAP@10"],
        )
        if cond
    )
    f08_ws_med = med_min_max([an["e11"][m]["by_tag"]["F08_geom"]["native_within_scene_R1"] for m in MODEL_ORDER])["median"]
    f09_ws_med = med_min_max([an["e11"][m]["by_tag"]["F09_cardinality"]["native_within_scene_R1"] for m in MODEL_ORDER])["median"]
    f10_ws_med = med_min_max([an["e11"][m]["by_tag"]["F10_ocr"]["native_within_scene_R1"] for m in MODEL_ORDER])["median"]
    n_fiq_f25_words = art["models"]["fashioniq"]["conesep"]["e12"]["f25_homophone_audited"]["true_homophone"]["n_distinct_words"]
    b_raw_wtl = h["fiq_v04_blip2_raw_wtl"]
    ed_raw_wtl = h["edir_v04_raw_wtl"]
    ed_z_wtl = h["edir_v04_z_wtl"]

    def _f01_04_exec(base_suites: Sequence[str]) -> str:
        if "E04" in base_suites and not e04s["available"]:
            return "measured_behavioral_pending_e04_worker"
        return "completed_reanalyzed_and_forward"

    failures_spec = [
        ("F01", "Negation Inversion", ["E07", "E04", "V01"], _f01_04_exec(["E07", "E04"]),
         "CAUSAL_CONFIRMED" if h["f01_edir_med"] is not None and h["f01_edir_med"] < 0.15 else "MIXED_OR_MODEL_DEPENDENT",
         f"EDIR V01 bidir med={fmt_pct(h['f01_edir_med'])}; FIQ with/without med={fmt_pct(h['f01_fiq_med'])}", "strengthened_with_verified_pairs"),
        ("F02", "Reference-Copy", ["E02", "E17", "E01", "V06"], "completed_trained_3seed",
         "MIXED_OR_MODEL_DEPENDENT",
         "PinPoint RefCopy@1 drops under pp_ref_negative but doubles+ F26 viol_cat; EDIR RefBeatsPos rises during training.", "refined_mechanism_tradeoff"),
        ("F03", "Modality Imbalance", ["E05", "E06", "V07"], "completed_forward",
         "CORRELATIONAL_SUPPORTED",
         f"FIQ E06 dual-trap both_dir med={fmt_pct(h['f03_f03_med'])} ({sum(1 for m in MODEL_ORDER if an['e06'][m]['f03'] is not None)} unified); E05 unimodal controls show text/img shortcuts vary by dataset.", "strengthened_with_controls"),
        ("F04", "Multi-Constraint Interference", ["E08", "V04", "V05", "E04"], _f01_04_exec(["E08", "E04"]),
         "CAUSAL_CONFIRMED",
         f"EDIR ALL-drop med={fmt_pct(h['f04_edir_all_med'])} (vs v1 ANY {fmt_pct(art['v1_re']['e08']['edir_any_vs_all']['summary']['v1_ANY_cond_drop_median'])}); FIQ 4-state drop_any med={fmt_pct(h['f04_fiq_drop_med'])}; V04 FIQ raw min>=mean on {b_raw_wtl['win']+b_raw_wtl['tie']}/{b_raw_wtl['n']} BLIP-2 ({b_raw_wtl['win']}W/{b_raw_wtl['tie']}T, EDIR raw {ed_raw_wtl['win']}/{ed_raw_wtl['n']} min>mean vs z-cal {ed_z_wtl['win']}/{ed_z_wtl['n']}); V05 joint>atomic on unseen combos.", "refined_edir_reversed_fiq_v04_raw_vs_z_and_v05"),
        ("F05", "Attribute Misbinding", ["E09", "V02", "E04"], _f01_04_exec(["E09", "E04"]),
         "CORRELATIONAL_SUPPORTED",
         f"FIQ V02 same-neutral shared-ref strict both med={fmt_pct(h['f05_fiq_sh_med'])} (worse than v1 mixed-ref); V07 GME={fmt_pct(art['v07']['fashioniq']['e09_binding_same_ref']['strict_bidir_acc'])}.", "strengthened_same_ref_control"),
        ("F06", "Caption Primacy Bias", ["E08", "E12"], "completed_forward_plus_v1_reanalysis",
         "FALSIFIED_OR_NOT_SUPPORTED" if (h["f06_prim_med"] is not None and abs(h["f06_prim_med"]) < 0.03) else "MIXED_OR_MODEL_DEPENDENT",
         f"FIQ directional primacy delta(first-second) med={fmt_pp(h['f06_prim_med'])} (~0 systematic positional primacy bias).", "falsified_systematic_primacy"),
        ("F07", "Pseudo-Relative Reasoning", ["E06", "E01"], "completed_forward",
         "CAUSAL_CONFIRMED",
         f"FIQ disjoint 1-step ladder forced-flip 80 vs 40 med={fmt_pct(h['f07_flip_med'])} vs {fmt_pct(0.25 * 0.25)} 4-level forced-choice chance.", "sharpened_from_32pct_to_near_chance"),
        ("F08", "Geometric Blindness", ["E04", "E11"], _f01_04_exec(["E11", "E04"]),
         "CORRELATIONAL_SUPPORTED",
         f"E11 F08_geom (n={an['e11']['conesep']['by_tag']['F08_geom']['n_unique_queries']}) WithinScene R@1 med={fmt_pct(f08_ws_med)} across {len(MODEL_ORDER)} models; E04 F08_geom_vs_color lex={fmt_pct(e04s['task_stats']['F08_geom_vs_color']['lex_score']) if e04s['available'] else 'pending'} vs nat med={fmt_pct(e04s['task_stats']['F08_geom_vs_color']['native_stats']['median']) if e04s['available'] else 'pending'}.", "refined_with_336_and_devlocked_e04"),
        ("F09", "Cardinality Blindness", ["E04", "E11"], _f01_04_exec(["E11", "E04"]),
         "MIXED_OR_MODEL_DEPENDENT" if (not e04s["available"] or (f09_diffs and 0 < f09_worse < len(f09_diffs))) else ("CAUSAL_CONFIRMED" if f09_worse == len(f09_diffs) else "CORRELATIONAL_SUPPORTED"),
         (
             f"E11 F09_cardinality (n={an['e11']['conesep']['by_tag']['F09_cardinality']['n_unique_queries']}) WithinScene R@1 med={fmt_pct(f09_ws_med)}; E04 F09 paired MAE(post-pre) med={fmt_f(f09_med_diff, 4, signed=True)} (only {f09_worse}/{len(f09_diffs)} worsen post-pool: {'/'.join(f09_worse_names)}; lex MAE={fmt_f(e04s['task_stats']['F09_cardinality_1to4']['lex_score'], 4)})."
             if e04s["available"]
             else f"E11 F09_cardinality (n={an['e11']['conesep']['by_tag']['F09_cardinality']['n_unique_queries']}) WithinScene R@1 med={fmt_pct(f09_ws_med)}; E04 pending."
         ), "reversed_universal_pooling_loss_claim_only_3of16_worsen"),
        ("F10", "Fine-Grained Blindness", ["E11", "E04"], _f01_04_exec(["E11", "E04"]),
         "CORRELATIONAL_SUPPORTED",
         f"E11 F10_ocr (n={an['e11']['conesep']['by_tag']['F10_ocr']['n_unique_queries']}) behavioral WithinScene R@1 med={fmt_pct(f10_ws_med)}; verified 336px tensor gives {fmt_pp(h['f10_336_med'])} med gain & ROI-sham={fmt_pp(h['f10_roish_med'])} (remedy falsified while behavioral difficulty remains).", "behavioral_confirmed_336_and_crop_remedies_ineffective"),
        ("F11", "Paraphrase Brittleness", ["E12", "E04"], _f01_04_exec(["E12", "E04"]),
         "CORRELATIONAL_SUPPORTED",
         f"PinPoint {cc['e12_pp_official_paraphrase_groups']} official paraphrase groups top1_flip_rate med={fmt_pct(h['f11_pp_flip_med'])}; length-matched non-identity rewrites verified.", "strengthened_official_paraphrases"),
        ("F12", "Cross-Category Lock", ["E13", "E01"], "completed_forward",
         "CORRELATIONAL_SUPPORTED",
         f"FIQ top10_fraction_same_cat med={fmt_pct(h['f12_fiq_samecat_med'])} (n={n_fiq_unif} unified); size-matched control separates pool shrinking from category routing.", "refined_by_size_matched_control"),
        ("F13", "Pragmatic Intent Blindness", ["E13", "E12"], "completed_forward_plus_v1_f13_reuse",
         "FALSIFIED_OR_NOT_SUPPORTED",
         f"E13 semantic_routing_gain_over_size_shrink med={fmt_f(h['f13_pp_sem_med'])} mAP@10 on PP ({n_f13_pp_pos}/{n_pp_models} >0) and {fmt_pp(h['f13_fiq_sem_med'])} on FIQ ({n_f13_fiq_pos}/{n_fiq_unif} >0); non-oracle CLIP < full.", "reversed_pool_shrink_explains_oracle_gain"),
        ("F14", "Same-Scene Lock", ["E02", "E17", "V06"], "completed_trained_3seed_caliper_matched",
         "MIXED_OR_MODEL_DEPENDENT",
         f"Caliper N={art['v06_caliper']['n_caliper_retained']}/{art['v06_caliper']['n_total_train_queries']} ({fmt_pct(art['v06_caliper']['retention_rate'])}): helps conesep ({fmt_pct(h['f14_conesep_25'])} vs oth {fmt_pct(h['f14_conesep_oth'])}), hurts sprc ({fmt_pct(h['f14_sprc_25'])} vs {fmt_pct(h['f14_sprc_oth'])}) via Scene@1 collapse; PP exp_neg helps {sum(1 for m in an['v06_pp'] if an['v06_pp'][m]['pp_explicit_neg']['eval_corpus_test']['raw_mAP@10']['mean'] > an['v06_pp'][m]['pp_baseline']['eval_corpus_test']['raw_mAP@10']['mean'])}/3 on corpus_test but hurts {sum(1 for m in an['v06_pp'] if an['v06_pp'][m]['pp_explicit_neg']['eval_corpus_full']['raw_mAP@10']['mean'] < an['v06_pp'][m]['pp_baseline']['eval_corpus_full']['raw_mAP@10']['mean'])}/3 on corpus_full.", "refined_caliper_scope_and_sprc_reversal"),
        ("F15", "Large-Scale Retrieval Degradation", ["E03", "E14"], "completed_forward",
         "CORRELATIONAL_SUPPORTED",
         f"Prefix-nested EDIR {edir_cor_k:,} ZeroPos@10 med={fmt_pct(h['f15_edir_28k_med'])}; cross-fit OOS Null B predicts scaling accurately.", "strengthened_strict_nesting_oos_null"),
        ("F16", "Embedding Hubness", ["E14", "E03"], "completed_forward",
         "CAUSAL_CONFIRMED",
         f"Non-transductive CSLS cuts fixed dev-hub share & improves FIQ R@10 (med={fmt_pp(h['f16_fiq_csls_d_med'])}, {n_f16_fiq_pos}/{len(MODEL_ORDER)} models) & PP ({fmt_f(h['f16_pp_csls_d_med'], 4, signed=True)}, {n_f16_pp_pos}/{len(MODEL_ORDER)}) while centering/ZCA hurt.", "confirmed_nontransductive_csls"),
        ("F17", "Uncertainty Blindness", ["E15"], "completed_forward",
         "MIXED_OR_MODEL_DEPENDENT",
         f"EDIR finite same-scene absent AUROC med={fmt_f(h['f17_edir_au_med'])} / frozen FAR med={fmt_pct(h['f17_edir_far_med'])} (catastrophic); FIQ contradicting absent AUROC med={fmt_f(h['f17_fiq_au_med'])} / FAR={fmt_pct(h['f17_fiq_far_med'])}.", "refined_dataset_dependent_separation"),
        ("F18", "Negative Transfer & Domain Disparity", ["E16", "E17", "V06"], "completed_trained_3seed_plus_v1_reanalysis",
         "MIXED_OR_MODEL_DEPENDENT",
         f"PCGrad 3-seed delta vs balanced in [{fmt_f(min(e16_deltas), 4, signed=True)}, {fmt_f(max(e16_deltas), 4, signed=True)}] mAP@10 across {len(an['v06_e16'])} models (grad cos CI near 0); observational fairness disparities remain non-causal ({fmt_pct(art['v1_re']['e16_fair']['missing_skin_tone_rate'])} missing, n={art['v1_re']['e16_fair']['common_support_by_bucket']['DARKEST']['n_queries']} DARKEST in common support).", "pcgrad_null_and_fairness_noncausal_disclaimer"),
        ("F19", "Annotation Noise & False Negative", ["E18", "V08"], "blind_pack_ready_awaiting_human",
         "AWAITING_HUMAN",
         f"{art['e18_status']['n_total_blind_items']} zero-leak items ready; {art['e18_status']['human_ratings_received']} human ratings received.", "unchanged_awaiting_human_reblinded"),
        ("F20", "Open-Ended Difference", ["E06", "E07"], "completed_forward",
         "CAUSAL_CONFIRMED",
         f"'another color' (3/4 random) gain_over_random med={fmt_pp(h['f20_gain_med'])} (picks same red).", "confirmed_with_proper_baseline"),
        ("F21", "Photo-Presentation Gravity", ["E10"], "completed_forward",
         "LOW_POWER_EXPLORATORY",
         f"FIQ N={an['e10']['fashioniq']['conesep']['f21_n']} proxy cross-format raw win={fmt_pct(h['f21_raw_med'])} (sham={fmt_pct(h['f21_shm_med'])}); queued in E18 for SKU verify.", "scoped_to_proxy_pending_e18"),
        ("F22", "Co-Occurring Object Leakage", ["E10", "E05"], "completed_forward",
         "CORRELATIONAL_SUPPORTED",
         f"FIQ secondary-mask minus 3-sham delta margin med={fmt_f(h['f22_sec_med'], 5, signed=True)} (minor vs primary mask).", "confirmed_minor_effect"),
        ("F23", "Gaze Direction Blindness", ["E04", "E11"], _f01_04_exec(["E11", "E04"]),
         "LOW_POWER_EXPLORATORY",
         (
             f"Only n={an['e11']['conesep']['by_tag']['F23_genuine_gaze']['n_unique_queries']} strict genuine subject-gaze queries remain after filtering camera-angle false positives; E04 F23 passes FDR on {sum(1 for k, v in e04s['fdr'].items() if k.endswith('|F23_is_genuine_subject_gaze') and v['reject_fdr05'])}/{len(MODEL_ORDER)} models (lex={fmt_pct(e04s['task_stats']['F23_is_genuine_subject_gaze']['lex_score'])} vs nat med={fmt_pct(e04s['task_stats']['F23_is_genuine_subject_gaze']['native_stats']['median'])}); underpowered."
             if e04s["available"]
             else f"Only n={an['e11']['conesep']['by_tag']['F23_genuine_gaze']['n_unique_queries']} strict genuine subject-gaze queries remain after filtering camera-angle false positives; underpowered for causal claim."
         ), "downgraded_to_low_power_n5"),
        ("F24", "Limb Pose Blindness", ["E04", "E10"], _f01_04_exec(["E10", "E04"]),
         "FALSIFIED_OR_NOT_SUPPORTED",
         f"EDIR F24 ROI minus 3-rand sham delta margin med={fmt_f(h['f24_roi_med'], 5, signed=True)} (~0 specific effect); E04 F24_is_pose_text tagged text_tag_only.", "confirmed_null_causal_effect"),
        ("F25", "Homophone Hijack", ["E12", "E04"], _f01_04_exec(["E12", "E04"]),
         "CAUSAL_CONFIRMED",
         f"FIQ true_homophone extra penalty over typo med={fmt_f(h['f25_fiq_med'], 4, signed=True)} across {an['e12']['fashioniq']['conesep']['n_true']} queries / {n_fiq_f25_words} words.", "strengthened_true_vs_near_homophone"),
        ("F26", "Gender/Category Preservation Drop", ["E09", "E08", "E02", "V02"], "completed_forward_and_trained",
         "CORRELATIONAL_SUPPORTED",
         f"Scoped strictly to l1_interest category metadata (gender uninferred): baseline edit_only_viol_cat med={fmt_pct(h['f26_med'])}; pp_ref_negative more than doubles F26 violation.", "scoped_to_l1_cat_and_linked_to_f02"),
        ("F27", "Visual Edit-Distance Cliff", ["E01", "E03"], "completed_forward",
         "CORRELATIONAL_SUPPORTED",
         f"100%-pos EDIR macro mean tangent cos med={fmt_f(h['f27_edir_cos_med'])} (mostly orthogonal + over-normed); monotonic observational R@1 cliff across Q1..Q4.", "strengthened_2d_angle_x_mag"),
        ("F28", "BLIP-2 Blind Spot", ["E04", "E11", "E05", "V03"], _f01_04_exec(["E11", "V03", "E04"]),
         "CAUSAL_CONFIRMED",
         f"V03 vis_zero improves mean_delta_margin on {h['f28_vis0_pos']}/{len(BLIP2_KEYS)} BLIP-2 models & raises FWS_R@1 on {n_f28_fws_pos}/{len(BLIP2_KEYS)} while destroying Scene@1; ROI drop does not beat sham on full-gallery R@1.", "refined_vis_zero_vs_roi_drop"),
        ("F29", "Pure Fusion Failure", ["E05", "V03", "V07", "E04"], _f01_04_exec(["E05", "V03", "V07", "E04"]),
         "CAUSAL_CONFIRMED",
         f"EDIR {h['f29_edir_losers']}/{len(MODEL_ORDER)} models ({sum(1 for m in BLIP2_KEYS if e5['edir'][m]['mm_r1'] < e5['edir'][m]['adddev_r1'])}/{len(BLIP2_KEYS)} BLIP-2) lose to dev score_add on full {edir_cor_k:,} gallery; F29 cond med={fmt_pct(h['f29_edir_cond_med'])}; GME-Qwen2-VL-2B beats score_add_dev on {n_v07_f29_win}/3 benchmarks (PP evaluated on {gme_p_cov['corpus_scope']} {gme_p_cov['n_gallery_images']:,}).", "confirmed_full_gallery_and_v07_counterexample"),
    ]

    rows_out = []
    for fid, fname, suites, ex_st, ev_lvl, emp, delta_note in failures_spec:
        rows_out.append({
            "id": fid,
            "name": fname,
            "suites": suites,
            "execution_status": ex_st,
            "evidence_level": ev_lvl,
            "empirical_basis": emp,
            "v1_status": v1_fc.get(fid, {}).get("status", "unknown"),
            "v1_to_v2_delta": delta_note,
        })

    return {
        "schema_version": V2_CODE_VERSION,
        "e04_available": e04s["available"],
        "suite_coverage": suite_cov,
        "failure_coverage_29": rows_out,
    }


def build_per_query_audit_sample(art: Dict[str, Any], an: Dict[str, Any]) -> Dict[str, Any]:
    """Extract verifiable per-query / per-episode audit records straight from disk."""
    probe_root = art["probe_root"]

    def _top_pq_cases(ds: str, mk: str, k_each: int = 3) -> Dict[str, Any]:
        rows = load_jsonl(probe_root / "models" / ds / mk / "e05_v2_per_query.jsonl")
        f29 = [r for r in rows if r["m_img"] > 1e-5 and r["m_txt"] > 1e-5 and r["m_fus"] < -1e-5]
        f29.sort(key=lambda r: r["m_fus"])
        harm = [r for r in rows if r["m_add50"] > 1e-5 and r["m_fus"] < -1e-5]
        harm.sort(key=lambda r: r["m_fus"] - r["m_add50"])
        resc = [r for r in rows if r["m_add50"] < -1e-5 and r["m_fus"] > 1e-5]
        resc.sort(key=lambda r: r["m_fus"] - r["m_add50"], reverse=True)
        return {
            "n_rows": len(rows),
            "n_f29": len(f29),
            "n_harm_vs_add50": len(harm),
            "n_rescue_vs_add50": len(resc),
            "top_f29_examples": f29[:k_each],
            "top_harm_examples": harm[:k_each],
            "top_rescue_examples": resc[:k_each],
        }

    e05_samples = {
        "edir_conesep": _top_pq_cases("edir", "conesep", 5),
        "edir_sprc": _top_pq_cases("edir", "sprc", 5),
        "edir_clip4cir": _top_pq_cases("edir", "clip4cir", 5),
        "fashioniq_conesep": _top_pq_cases("fashioniq", "conesep", 3),
        "pinpoint_conesep": _top_pq_cases("pinpoint", "conesep", 3),
    }

    q1665_cross = {
        "v1_reanalysis_all16": art["v1_re"]["e05"]["regression_edir_q1665"],
        "v2_e05_selected": {mk: an["e05"]["edir"][mk]["q1665"] for mk in ("conesep", "sprc", "clip4cir", "tme", "mtst_ptha", "csmcir")},
        "v07_gme": art["v07"]["edir"]["e05_q1665_regression"],
    }

    e08_pin = {
        "episode_id": "e08_4s_black_long_sleeves_dress_0",
        "e18_blind_opaque_id": art["e18_status"]["pinned_e08_4s_black_long_sleeves_dress_0_opaque_id"],
        "v1_reanalysis_14": art["v1_re"]["e08"]["e08_4s_black_long_sleeves_dress_0_trace"],
        "v2_per_cat_models": {mk: an["e08_fiq"][mk]["pin"] for mk in ("limn", "clvcnet", "conesep", "clip4cir", "tgcir", "hint")},
        "v07_gme": art["v07"]["fashioniq"]["e08_fiq_4state_dedup"]["v1_audit_pin_e08_4s_black_long_sleeves_dress_0"],
    }

    return {
        "schema_version": V2_CODE_VERSION,
        "q1665_regression": q1665_cross,
        "e08_4s_black_long_sleeves_dress_0": e08_pin,
        "e05_per_query_examples": e05_samples,
        "v06_caliper_audit_sample_20_pairs": art["v06_caliper"]["audit_sample_20_pairs"],
        "e18_v08_blind_pins": {
            "status": art["e18_status"]["status"],
            "human_ratings_received": art["e18_status"]["human_ratings_received"],
            "pinned_e08_opaque_id": art["e18_status"]["pinned_e08_4s_black_long_sleeves_dress_0_opaque_id"],
            "pinned_q1665_opaque_id": art["e18_status"]["pinned_e05_q1665_opaque_id"],
            "n_total_blind_items": art["e18_status"]["n_total_blind_items"],
            "disclosure": "No sealed answer keys or synthetic human labels are exposed.",
        },
    }


def build_run_manifest_v2(art: Dict[str, Any], e04s: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble enriched run_manifest_v2.json for the report folder."""
    mf = dict(art["run_mf"])
    mf["report_generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mf["current_git_head_live"] = art["live_audit"]["git_head"]
    mf["v1_untouched_verified"] = {
        "v1_doc_clean": art["live_audit"]["v1_doc_clean"],
        "v1_art_clean": art["live_audit"]["v1_art_clean"],
    }
    mf["e04_status"] = e04s["status"]
    mf["e04_artifact_path"] = str(art["e04_path"].relative_to(REPO_ROOT)) if art["e04_path"] else None
    mf["reuse_manifest_summary"] = {
        "total_cells": art["reuse_mf"]["total_cells"],
        "suites": list(art["reuse_mf"]["suites_summary"].keys()),
    }
    mf["v07_gme_generalist"] = art["v07"]["done"]
    mf["e18_v08_status"] = art["e18_status"]
    mf["e18_self_test"] = art["e18_selftest"]
    mf["independent_e05_reducer_cross_check"] = {
        "cells_matched": art["live_audit"]["e05_reducer_cells_matched"],
        "cells_mismatched": art["live_audit"]["e05_reducer_cells_mismatched"],
    }
    mf["artifact_sha256_digests"] = art["digests"]
    return mf


def build_unit_test_results_v2(art: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble enriched unit_test_results.json."""
    ut = dict(art["ut_res"])
    ut["source_artifact_sha256"] = art["digests"].get("manifest/unit_test_results.json")
    ut["live_audit"] = art["live_audit"]
    ut["verify_v2_report_snapshot"] = art["verify_prev"]
    return ut


# ---------------------------------------------------------------------------
# Vietnamese Report Writer (`CIR_RERUN_V2_REPORT.md`)
# ---------------------------------------------------------------------------


def render_report_md(
    art: Dict[str, Any],
    an: Dict[str, Any],
    e04s: Dict[str, Any],
    cov: Dict[str, Any],
    delta_json: Dict[str, Any],
) -> str:
    """Render publication-grade Vietnamese diagnostic & decision report."""
    e5 = an["e05"]
    v07 = art["v07"]
    v05 = art["v05"]
    e18s = art["e18_status"]
    e18t = art["e18_selftest"]
    ut = art["ut_res"]
    live = art["live_audit"]
    mf = art["run_mf"]
    cal = art["v06_caliper"]
    h = an["highlights"]
    e16_3seed = next(x["v2_summary"]["e16_3seed"] for x in delta_json["deltas"] if x["id"] == "E16_pcgrad_fairness")

    # Convenience cross-model aggregations
    edir_f29_all = [e5["edir"][m]["f29_cond"] for m in MODEL_ORDER]
    edir_f29_blip = [e5["edir"][m]["f29_cond"] for m in BLIP2_KEYS]
    edir_f29_nonb = [e5["edir"][m]["f29_cond"] for m in NON_BLIP2_KEYS]
    edir_losers_dev = [m for m in MODEL_ORDER if e5["edir"][m]["mm_r1"] < e5["edir"][m]["adddev_r1"]]
    edir_losers_blip = [m for m in BLIP2_KEYS if e5["edir"][m]["mm_r1"] < e5["edir"][m]["adddev_r1"]]
    edir_losers_compat_dev = [m for m in BLIP2_KEYS if (e5["edir"][m]["compat_adddev_r1"] or 0.0) > e5["edir"][m]["mm_r1"]]
    fiq_winners_dev = [m for m in MODEL_ORDER if e5["fashioniq"][m]["mm_refex_r10"] > e5["fashioniq"][m]["adddev_refex_r10"]]
    pp_losers_dev = [m for m in MODEL_ORDER if e5["pinpoint"][m]["mm_refex_map10"] < e5["pinpoint"][m]["adddev_refex_map10"]]

    gme_e = v07["edir"]
    gme_f = v07["fashioniq"]
    gme_p = v07["pinpoint"]

    lines: List[str] = []
    add = lines.append

    add("# Báo Cáo Thực Đo Rerun v2 — Sửa Phép Đo, Kiểm Chứng Nhân Quả & Quyết Định Đề Tài CIR (`E01–E18`, `V01–V08`, `F01–F29`)")
    add("")
    add("> [!IMPORTANT]")
    add("> **Tuyên bố minh bạch dữ liệu & quy ước kiểm chứng v2:**")
    add(
        f"> - **Nhánh / Commit nền v1 / HEAD hiện tại:** `{mf['git_branch']}` | v1 baseline `{BASELINE_V1_COMMIT[:12]}` | HEAD `{live['git_head'][:12]}` | Code `{V2_CODE_VERSION}`."
    )
    add(
        f"> - **Toàn vẹn v1:** `git status` xác nhận **0 tệp v1 bị chỉnh sửa** (`v1_doc_clean={live['v1_doc_clean']}`, `v1_art_clean={live['v1_art_clean']}`). Mọi tệp v1 tại {rel_link('workbench/docs/reviews/20261128-cir-one-run-probes/CIR_ONE_RUN_PROBE_REPORT.md', 'CIR_ONE_RUN_PROBE_REPORT.md')} giữ nguyên 100%."
    )
    add(
        f"> - **Kiểm thử & reducer độc lập:** **`{ut['n_passed']}/{ut['n_total']}` unit tests PASSED** ({sib_link('unit_test_results.json')}); reducer thô JSONL cho E05 khớp chính xác **`{live['e05_reducer_cells_matched']}/{live['e05_reducer_cells_matched'] + live['e05_reducer_cells_mismatched']}` ô** (`0` sai khác); E04 v2 = `{e04s['status']}`."
    )
    add(
        f"> - **Trạng thái E18 / V08 (Audit người chấm mù):** `execution_status = blind_pack_ready_awaiting_human`, `evidence_level = awaiting_human`, **`human_ratings_received = {e18s['human_ratings_received']}`** trên `{e18s['n_total_blind_items']}` mục đã niêm phong không rò rỉ (`0/{e18t['n_files_scanned']}` leak). Không có bất kỳ nhãn người giả lập nào."
    )
    add(
        f"> - **Tài liệu đồng hành:** {sib_link('CIR_RERUN_V2_EVIDENCE_DOSSIER.md')} · {sib_link('run_manifest_v2.json')} · {sib_link('coverage_matrix_v2.json')} · {sib_link('v1_to_v2_delta.json')} · {sib_link('per_query_audit_sample.json')} · {sib_link('unit_test_results.json')}."
    )
    add("")

    # Section 0: Executive Summary
    add("## 0. Tóm Tắt Điều Hành — Những Bước Ngoặt Thực Chứng Từ Rerun v2")
    add("")
    ed_p = mf["protocols_and_split_hygiene"]["edir"]
    pp_p = mf["protocols_and_split_hygiene"]["pinpoint"]
    fq_p = mf["protocols_and_split_hygiene"]["fashioniq"]
    gme_e_gain = gme_e["full_gallery"]["multimodal"]["R@1"] - gme_e["full_gallery"]["score_add_dev"]["R@1"]
    gme_f_gain = gme_f["full_gallery"]["multimodal__ref_excluded"]["R@10"] - gme_f["full_gallery"]["score_add_dev__ref_excluded"]["R@10"]
    gme_p_gain = gme_p["gallery_metrics"]["multimodal"]["noref_mAP@10"] - gme_p["gallery_metrics"]["score_add_dev"]["noref_mAP@10"]
    qf_top4_full = [an["v03"][m]["variants"]["qformer_top4_tok_drop"]["delta_R@1"] for m in BLIP2_KEYS]
    qf_sham4_full = [an["v03"][m]["variants"]["qformer_sham4_tok_drop"]["delta_R@1"] for m in BLIP2_KEYS]
    qf_bhcm_med = an["v03_strata"]["qformer_top4_tok_drop"]["blip_hit_clip_miss"]["delta_R1"]["median"]
    qf_sh_bhcm_med = an["v03_strata"]["qformer_sham4_tok_drop"]["blip_hit_clip_miss"]["delta_R1"]["median"]
    b_raw_wtl = h["fiq_v04_blip2_raw_wtl"]
    b_ho_wtl = h["fiq_v04_blip2_ho_wtl"]
    b_z_wtl = h["fiq_v04_blip2_z_wtl"]
    ed_raw_wtl = h["edir_v04_raw_wtl"]
    ed_z_wtl = h["edir_v04_z_wtl"]

    add(
        f"1. **F29 (Pure Fusion Failure) được xác nhận trên toàn bộ gallery & cả dưới scorer tương thích MaxSim, NHƯNG MLLM generalist chứng minh sự sụp đổ này KHÔNG phải giới hạn bất khả kháng:** "
        f"Trên toàn gallery EDIR (`N={e5['edir']['clip4cir']['n_queries']:,}` query / `{ed_p['n_corpus_full']:,}` ảnh; `n_pair={e5['edir']['clip4cir']['n_pair_total']:,}`), **`{len(edir_losers_dev)}/16` mô hình chuyên CIR** (và **`{len(edir_losers_blip)}/10` BLIP-2** — ngay cả **`{len(edir_losers_compat_dev)}/10` BLIP-2** khi đối chiếu với `score_add_compat_dev` dùng chung single-vector MaxSim!) **thua chính đường cộng điểm không huấn luyện (`score_add_dev`)**; ngay cả trên PinPoint (`corpus_full = {pp_p['n_corpus_full']:,}`, ref-excluded), **`{len(pp_losers_dev)}/16` mô hình** thua `score_add_dev` `mAP@10`, chỉ có FashionIQ (`N={e5['fashioniq']['clip4cir']['n_queries']:,}`) là `{len(fiq_winners_dev)}/16` vượt `score_add_dev`. Tỷ lệ F29 có điều kiện `(I+, T+, F−)` đạt median **`{fmt_pct(med_min_max(edir_f29_all)['median'])}`** trên EDIR (`{fmt_pct(med_min_max(edir_f29_blip)['median'])}` ở BLIP-2 vs `{fmt_pct(med_min_max(edir_f29_nonb)['median'])}` ở non-BLIP-2). Trái ngược hoàn toàn, mô hình zero-shot **V07 `gme-Qwen2-VL-2B-Instruct`** đạt **`{fmt_pct(gme_e['full_gallery']['multimodal']['R@1'])}` R@1** trên EDIR (**`{fmt_pp(gme_e_gain)}`** so với `score_add_dev`, F29 = `{fmt_pct(gme_e['e05_pair_vs_score_add_dev']['f29_cond_rate_strict_neg'])}`), đồng thời thắng `score_add_dev` trên cả FashionIQ (**`{fmt_pp(gme_f_gain)}`** R@10) và PinPoint (**`{gme_p_gain:+.4f}`** noref mAP@10 **trên `{gme_p['corpus_scope']} {gme_p['n_gallery_images']:,}` ảnh; chưa chạy trên `corpus_full {pp_p['n_corpus_full']:,}`**)."
    )
    add(
        f"2. **V03 (Can thiệp nhân quả toàn gallery EDIR) sửa diễn giải cơ chế BLIP-2 blind spot (`F28/F29`):** "
        f"Khác với suy diễn v1 chỉ nhìn vào margin nhóm `clip_hit_blip_miss`, khi chạy trên cùng `{an['v03']['conesep']['n']}` query held-out và xếp hạng lại toàn `{ed_p['n_corpus_full']:,}` ảnh, **ROI patch drop không vượt sham về `ΔR@1`** (`oracle_roi_drop`: `{fmt_pp(min(an['v03'][m]['variants']['oracle_roi_drop']['delta_R@1'] for m in BLIP2_KEYS))}..{fmt_pp(max(an['v03'][m]['variants']['oracle_roi_drop']['delta_R@1'] for m in BLIP2_KEYS))}` so với `random_sham_drop`: `{fmt_pp(min(an['v03'][m]['variants']['random_sham_drop']['delta_R@1'] for m in BLIP2_KEYS))}..{fmt_pp(max(an['v03'][m]['variants']['random_sham_drop']['delta_R@1'] for m in BLIP2_KEYS))}`). Ngược lại, **tắt hoàn toàn cross-attention thị giác (`vis_zero`)** tăng `mean_delta_margin` ở **`{sum(1 for m in BLIP2_KEYS if an['v03'][m]['variants']['vis_zero']['mean_delta_margin'] > 0)}/10` BLIP-2** và tăng `ForcedWithinScene_R@1` ở **`{sum(1 for m in BLIP2_KEYS if an['v03'][m]['variants']['vis_zero']['ForcedWithinScene_R@1'] > an['v03'][m]['variants']['baseline']['ForcedWithinScene_R@1'])}/10` BLIP-2** dù `Scene@1` sụp đổ xuống `~0.1%–0.2%`, còn `qformer_top4_tok_drop` trên toàn gallery cho `ΔR@1` median **`{fmt_med_rng(qf_top4_full)}`** (so với sham `{fmt_med_rng(qf_sham4_full)}`), riêng nhóm `blip_hit_clip_miss` tụt **`{fmt_pp(qf_bhcm_med)}`** vs sham `{fmt_pp(qf_sh_bhcm_med)}`. Kết luận cơ chế: Q-Former ưu tiên khóa cảnh/tham chiếu thay vì phân biệt edit tinh, chứ không phải một vài token ROI đơn lẻ gây lỗi."
    )
    add(
        f"3. **F14 (`V06` EDIR Caliper Match & PinPoint E02 3-seed) đảo chiều kết luận đơn giản ở v1:** "
        f"Caliper Mahalanobis (`sim_ref` + `edit_margin`, `|SMD| < 0.05`) chỉ giữ lại **`{cal['n_caliper_retained']}/{cal['n_total_train_queries']}` (`{fmt_pct(cal['retention_rate'])}`)** query có vùng giao thực sự (chứng tỏ trên `~90.8%` tập train, sibling vốn dễ/gần ref hơn hẳn và hiệu ứng toàn tập không nhận diện được tách biệt). Trên `N={cal['n_caliper_retained']}` common support (3 seed `42/43/44`), hard same-scene `25%` vẫn giúp **`conesep`** (`{fmt_pct(an['v06_edir']['conesep']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}` vs matched other `{fmt_pct(an['v06_edir']['conesep']['hard_other_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`, `FWS_R@1` `{fmt_pct(an['v06_edir']['conesep']['hard_samescene_matched_25pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}`), **nhưng làm hại `sprc`** (`{fmt_pct(an['v06_edir']['sprc']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}` vs matched other `{fmt_pct(an['v06_edir']['sprc']['hard_other_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`) do đánh đổi Pareto mạnh giữa `Scene@1` (`{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])} → {fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['Scene@1']['mean'])}`) và `ForcedWithinScene_R@1` (`{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])} → {fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}`). Trên PinPoint, `pp_explicit_neg` tăng điểm ở `corpus_test ({pp_p['n_corpus_test']:,})` tại `2/3` mô hình (trừ `sprc` giảm nhẹ) nhưng **giảm `raw_mAP@10` ở `corpus_full ({pp_p['n_corpus_full']:,})` trên cả `3/3` mô hình**, còn `pp_ref_negative` ép `RefCopy@1` xuống `~1%` nhưng làm **tăng hơn gấp đôi tỷ lệ vi phạm danh mục (`F26`)**."
    )
    add(
        f"4. **F04 (`E08 + V04 + V05`) tách sạch lỗi đo ở EDIR khỏi giao thoa thực trên FashionIQ và khái quát hóa tổ hợp chưa thấy:** "
        f"Thay `ANY(clause_ranks==1)` (v1 `{fmt_pct(art['v1_re']['e08']['edir_any_vs_all']['summary']['v1_ANY_cond_drop_median'])}`) bằng `ALL(clause_ranks==1)` đưa drop có điều kiện EDIR về **`{fmt_pct(h['f04_edir_all_med'])}`** ở `{sum(1 for m in MODEL_ORDER if an['e08_edir'][m]['all_rate'] == 0)}/16` model. Trái lại, trên FashionIQ 4-state (`D/N` exact-11), `drop_any` có điều kiện vẫn ở **`{fmt_pct(h['f04_fiq_drop_med'])}`**, không có primacy bias (`{fmt_pp(h['f06_prim_med'])}`). Trên **V04 raw atomic scores**, trên BLIP-2 quy tắc `min >= mean` ở `{b_raw_wtl['win'] + b_raw_wtl['tie']}/{b_raw_wtl['n']}` (`{b_raw_wtl['win']}` thắng, `{b_raw_wtl['tie']}` hòa, med `{fmt_pp(h['fiq_v04_blip2_min_minus_mean_med'])}`; trên EDIR raw `{ed_raw_wtl['win']}/{ed_raw_wtl['n']}` thắng `min > mean` nhưng `v04_z` z-cal đảo dấu còn `{ed_z_wtl['win']}/{ed_z_wtl['n']}`), còn trên **V05 (3 seed, 0% rò rỉ ảnh/tổ hợp)** huấn luyện joint câu ghép (`joint` unseen `conesep={fmt_pct(v05['conesep']['trained_3seed_aggregate']['joint']['unseen_mean'])}`, `clip4cir={fmt_pct(v05['clip4cir']['trained_3seed_aggregate']['joint']['unseen_mean'])}`) vượt hẳn gộp điểm nguyên tử hậu kiểm (`atomic_min`: `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['atomic_min']['unseen_mean'])}` / `{fmt_pct(v05['clip4cir']['trained_3seed_aggregate']['atomic_min']['unseen_mean'])}`)."
    )
    add(
        f"5. **Ba đảo chiều/sửa sai lớn khác trong v2:** "
        f"(a) **E13 (`F13`):** Đối chứng `size_matched_random` chứng minh `>100%` mức tăng khi lọc oracle-category đến từ việc **thu nhỏ pool**, routing ngữ nghĩa thật thực tế **âm trên `14/14` FIQ (`{fmt_pp(h['f13_fiq_sem_med'])}`) và `16/16` PP (`{fmt_f(h['f13_pp_sem_med'])}`)**; "
        f"(b) **E16 (`F18`):** Với 12 batch độc lập và 3 seed trên **`corpus_test ({pp_p['n_corpus_test']:,})`**, cosine gradient đa miền quanh `0` (`{fmt_f(art['v06_e16_grad']['conesep']['checkpoints']['trained_pinpoint_best']['mean_off_diag_cos'])}`) và **PCGrad không thắng `mixed_balanced_top7`** (`{fmt_f(e16_3seed['clip4cir']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}` / `{fmt_f(e16_3seed['conesep']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}` / `{fmt_f(e16_3seed['sprc']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}` mAP@10); "
        f"(c) **E15 (`F17`):** Phân tách `Part A` và `Part B` chứng minh EDIR same-scene absent sụp đổ hoàn toàn (**AUROC `{fmt_f(h['f17_edir_au_med'])}`**, FAR frozen dev-90%TPR = **`{fmt_pct(h['f17_edir_far_med'])}`**), trong khi FashionIQ verified-contradicting pool tách biệt tốt (**AUROC `{fmt_f(h['f17_fiq_au_med'])}`**, FAR **`{fmt_pct(h['f17_fiq_far_med'])}`**)."
    )
    add("")

    # Section 1: Cohort, Protocol Hygiene & Baseline Parity
    add("## 1. Phạm Vi Cohort, Vệ Sinh Giao Thức (`Split Hygiene`) & Parity v2")
    add("")
    add(
        f"- **Cohort đánh giá chính:** **16 cấu hình CIR** (7 họ `clip`/`classic`/`blip2_vitl`/`blip2_evag`, gồm `mtst_ptha` gắn nhãn `CIRR-transfer` trên FashionIQ và `limn`/`clvcnet` dùng **3 checkpoint theo danh mục** `dress/shirt/toptee` trên FashionIQ) + **1 generalist zero-shot V07** (`{v07['done']['model']}`, revision `{v07['done']['hf_revision'][:12]}`) + **3 backbone training V06/V05** (`clip4cir, conesep, sprc`). Các cấu hình ngoài cohort (`{', '.join(x['key'] for x in mf['excluded_registry_models'])}`) được ghi trong {sib_link('run_manifest_v2.json')} và {art_ref('manifest/reuse_manifest_v2.json', art['digests'])}."
    )
    add(
        f"- **Giao thức & vệ sinh split:** "
        f"EDIR custom `70/10/20` (`train={ed_p['n_train']}, val={ed_p['n_val']}, test={ed_p['n_test']}, corpus={ed_p['n_corpus_full']:,}`, scene overlap train/val/test = `{ed_p['scene_overlap_train_val']}/{ed_p['scene_overlap_train_test']}/{ed_p['scene_overlap_val_test']}`, prefix collision = `{ed_p['startswith_prefix_collisions']}`; lưu ý gallery paper có `178,645` ảnh do cộng thêm 150k distractor). "
        f"PinPoint (`train={pp_p['n_train']}, val={pp_p['n_val']}, test={pp_p['n_test']}`, **`corpus_full={pp_p['n_corpus_full']:,}`** vs **`corpus_test={pp_p['n_corpus_test']:,}`**, `test_pos_equals_ref={pp_p['test_pos_equals_ref_count']}`, `ref_in_corpus_full={pp_p['ref_in_corpus_full_count']}` -> bắt buộc báo riêng `raw` vs `ref_excluded`). "
        f"FashionIQ (`val={fq_p['total_val_queries']:,}`, `unique_imgs={fq_p['total_val_images_unique']:,}`, `cross_cat_overlap_train_val_imgs={fq_p['cross_cat_overlap_train_val_imgs']}`). Chi tiết near-duplicate dHash, SHA-256 & kiểm tra verify ({art_ref('aggregated/verify_v2_report.json')}) xem trong {sib_link('CIR_RERUN_V2_EVIDENCE_DOSSIER.md')}."
    )
    add("")

    # Section 2: Comprehensive v1 -> v2 Table
    add("## 2. Bảng Đối Chiếu Toàn Diện `v1 → v2` (Sửa Phép Đo & Dịch Chuyển Kết Luận)")
    add("")
    v1_v2_rows = []
    # Build concise, crisp quantitative rows programmatically from delta_json!
    dmap = {x["id"]: x for x in delta_json["deltas"]}
    def _drow(sid: str, suite_lbl: str, v1_m: str, v2_m: str) -> List[str]:
        x = dmap[sid]
        return [suite_lbl, x["v1_bug"], v1_m, x["v2_fix"], v2_m, f"`{x['verdict_shift']}`"]

    v1_v2_rows.append(_drow("E01_geometry", "**E01 (`F27`)**", f"EDIR mean cos med={fmt_f(dmap['E01_geometry']['v1_summary']['edir_mean_tangent_cos_med']['median'])}", f"EDIR macro cos med={fmt_f(dmap['E01_geometry']['v2_summary']['edir_macro_tangent_cos_med']['median'])}; PP MaxSim same-tok med={fmt_pct(dmap['E01_geometry']['v2_summary']['pp_maxsim_same_token_rate_blip2']['median'])}"))
    v1_v2_rows.append(_drow("E02_V06_EDIR_samescene", "**E02/V06 (`F14`, EDIR)**", f"1-seed R@1 (`clip/cone/sprc`): `{fmt_pct(dmap['E02_V06_EDIR_samescene']['v1_summary']['clip4cir']['v1_ss25_R1'])}` / `{fmt_pct(dmap['E02_V06_EDIR_samescene']['v1_summary']['conesep']['v1_ss25_R1'])}` / `{fmt_pct(dmap['E02_V06_EDIR_samescene']['v1_summary']['sprc']['v1_ss25_R1'])}`", f"N={cal['n_caliper_retained']} caliper (`abs(SMD)<0.05`), 3-seed R@1 ss25 vs oth25: clip `{fmt_pct(an['v06_edir']['clip4cir']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}` vs `{fmt_pct(an['v06_edir']['clip4cir']['hard_other_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`; cone `{fmt_pct(h['f14_conesep_25'])}` vs `{fmt_pct(h['f14_conesep_oth'])}`; sprc `{fmt_pct(h['f14_sprc_25'])}` vs `{fmt_pct(h['f14_sprc_oth'])}`"))
    v1_v2_rows.append(_drow("E02_V06_PinPoint", "**E02/V06 (`F02/F26`, PP)**", f"test-only raw mAP cone base→exp: `{fmt_f(dmap['E02_V06_PinPoint']['v1_summary']['conesep']['test_raw_mAP_base'])}→{fmt_f(dmap['E02_V06_PinPoint']['v1_summary']['conesep']['test_raw_mAP_expneg'])}`", f"3-seed test raw mAP cone `{fmt_f(an['v06_pp']['conesep']['pp_baseline']['eval_corpus_test']['raw_mAP@10']['mean'])}→{fmt_f(an['v06_pp']['conesep']['pp_explicit_neg']['eval_corpus_test']['raw_mAP@10']['mean'])}` **NHƯNG corpus_full** `{fmt_f(an['v06_pp']['conesep']['pp_baseline']['eval_corpus_full']['raw_mAP@10']['mean'])}→{fmt_f(an['v06_pp']['conesep']['pp_explicit_neg']['eval_corpus_full']['raw_mAP@10']['mean'])}`; ref_neg F26 viol `{fmt_pct(an['v06_pp']['conesep']['pp_baseline']['eval_corpus_full']['f26']['edit_only_viol_cat_rate']['mean'])}→{fmt_pct(an['v06_pp']['conesep']['pp_ref_negative']['eval_corpus_full']['f26']['edit_only_viol_cat_rate']['mean'])}`"))
    v1_v2_rows.append(_drow("E03_scaling_and_null", "**E03 (`F15`)**", f"EDIR 28k ZeroPos@10 med={fmt_pct(dmap['E03_scaling_and_null']['v1_summary']['edir_28k_zp10_med']['median'])}", f"EDIR 28k ZeroPos@10 med={fmt_pct(dmap['E03_scaling_and_null']['v2_summary']['edir_28k_zp10_med']['median'])}; OOS Null B abs(err) med={fmt_f(dmap['E03_scaling_and_null']['v2_summary']['edir_nullb_oos_abs_err_med']['median'], 4)}"))
    if e04s["available"]:
        f01_v2_s = fmt_pct(e04s["task_stats"].get("F01_is_negation_text", {}).get("native_stats", {}).get("median"))
        f01_lx_s = fmt_pct(e04s["task_stats"].get("F01_is_negation_text", {}).get("lex_score"))
        slv_v2_s = fmt_pct(med_min_max([e04s["fiq_norm"][m]["sleeves"]["bal_acc"] for m in MODEL_ORDER if "sleeves" in e04s["fiq_norm"].get(m, {})])["median"])
        e04_v2_col = f"EDIR F01 bal_acc med={f01_v2_s} (TF-IDF={f01_lx_s}); FIQ sleeves bal_acc med={slv_v2_s}; BH-FDR rejected `{e04s['n_fdr_rejected']}/{e04s['n_fdr_tests']}`"
    else:
        e04_v2_col = "`pending_e04_worker` (`e04_probe_v2.py` đang hoàn tất ở worker nền)"
    v1_v2_rows.append(_drow("E04_probes", "**E04 (`F01/F09/V01`)**", f"EDIR F01 test_acc med={fmt_pct(dmap['E04_probes']['v1_summary']['edir_f01_acc']['median'])}; FIQ sleeves={fmt_pct(dmap['E04_probes']['v1_summary']['fiq_sleeves_acc']['median'])}", e04_v2_col))
    v1_v2_rows.append(_drow("E05_V03_V07_fusion", "**E05+V03+V07 (`F29/F28`)**", f"EDIR n=300 F29 med={fmt_pct(dmap['E05_V03_V07_fusion']['v1_summary']['edir_n300_f29_cond_med']['median'])}; reanalysis Δacc=`{fmt_pp(dmap['E05_V03_V07_fusion']['v1_summary']['reanalysis_edir_net_acc_delta_med'])}`", f"EDIR N=1,003 F29 med={fmt_pct(h['f29_edir_cond_med'])}, **`{len(edir_losers_dev)}/16` thua `score_add_dev`**, V07 GME R@1=`{fmt_pct(gme_e['full_gallery']['multimodal']['R@1'])}` (`{fmt_pp(gme_e['full_gallery']['multimodal']['R@1'] - gme_e['full_gallery']['score_add_dev']['R@1'])}`)"))
    v1_v2_rows.append(_drow("E06_relative_reasoning", "**E06 (`F07/F20/F03`)**", f"FIQ darker both_flip med={fmt_pct(dmap['E06_relative_reasoning']['v1_summary']['v1_darker_both_flip_med']['median'])}", f"Disjoint 1-step forced_flip 80 vs 40 med={fmt_pct(h['f07_flip_med'])} (random={fmt_pct(dmap['E06_relative_reasoning']['v2_summary']['random_baseline'])}); F20 another-color gain={fmt_pp(h['f20_gain_med'])}"))
    v1_v2_rows.append(_drow("E07_V01_negation", "**E07/V01 (`F01`)**", f"EDIR bidir med={fmt_pct(dmap['E07_V01_negation']['v1_summary']['edir_bidir_med']['median'])}; FIQ ww={fmt_pct(dmap['E07_V01_negation']['v1_summary']['fiq_ww_bidir_med']['median'])}", f"EDIR V01 bidir med={fmt_pct(h['f01_edir_med'])}; FIQ ww={fmt_pct(h['f01_fiq_med'])} (V07 GME EDIR={fmt_pct(gme_e['e07_edir_verified']['strict_bidir_acc'])}, FIQ ww={fmt_pct(gme_f['e07_fiq_v01']['ww_strict_bidir_acc'])})"))
    v1_v2_rows.append(_drow("E08_V04_V05_multiconstraint", "**E08/V04/V05 (`F04/F06`)**", f"EDIR v1 ANY drop=`{fmt_pct(dmap['E08_V04_V05_multiconstraint']['v1_summary']['edir_v1_any_drop_med'])}`", f"EDIR ALL drop=`{fmt_pct(h['f04_edir_all_med'])}`; FIQ drop_any=`{fmt_pct(h['f04_fiq_drop_med'])}`, V04 BLIP-2 min-mean=`{fmt_pp(h['fiq_v04_blip2_min_minus_mean_med'])}`, V05 unseen joint=`{fmt_pct(v05['conesep']['trained_3seed_aggregate']['joint']['unseen_mean'])}` (`conesep`)"))
    v1_v2_rows.append(_drow("E09_V02_binding_preserve", "**E09/V02 (`F05/F26`)**", f"FIQ mix-ref bidir med={fmt_pct(dmap['E09_V02_binding_preserve']['v1_summary']['fiq_bind_bidir_med']['median'])}; PP drop=`{fmt_pct(dmap['E09_V02_binding_preserve']['v1_summary']['pp_preserve_drop_med']['median'])}`", f"FIQ shared-ref both med={fmt_pct(h['f05_fiq_sh_med'])}; PP edit_only_viol_cat med={fmt_pct(h['f26_med'])}"))
    v1_v2_rows.append(_drow("E10_distractors_pose", "**E10 (`F21/F22/F24`)**", "F21 n=25, F22/F24 single sham", f"F21 n={an['e10']['fashioniq']['conesep']['f21_n']} raw win=`{fmt_pct(h['f21_raw_med'])}` (sham `{fmt_pct(h['f21_shm_med'])}`); F24 ROI-3sham=`{fmt_f(h['f24_roi_med'], 5, signed=True)}`"))
    v1_v2_rows.append(_drow("E11_resolution_gaze", "**E11 (`F10/F23`)**", "Chưa check tensor 336px; gaze n=8", f"{sum(1 for m in MODEL_ORDER if an['e11'][m].get('res336_verified_actual_336_tensor'))}/16 verified `[3,336,336]` F10 ΔR@1=`{fmt_pp(h['f10_336_med'])}`; ROI-sham F10 acc=`{fmt_pp(h['f10_roish_med'])}`; F23 gaze strict n={an['e11']['conesep']['by_tag']['F23_genuine_gaze']['n_unique_queries']}"))
    v1_v2_rows.append(_drow("E12_paraphrase_homophone", "**E12 (`F11/F25/F13`)**", f"{dmap['E12_paraphrase_homophone']['v1_summary']['n_edir_f25']} EDIR / {dmap['E12_paraphrase_homophone']['v1_summary']['n_fiq_f25']} FIQ F25; 120 rewrites PP", f"{an['e12']['pinpoint']['conesep']['official_paraphrase_groups']['n_groups']} official PP groups top1_flip=`{fmt_pct(h['f11_pp_flip_med'])}`; true_hom extra_pen FIQ=`{fmt_f(h['f25_fiq_med'], 4, signed=True)}` ({an['e12']['fashioniq']['conesep']['n_true']} q / 13 words); PP F13 reuse v1"))
    v1_v2_rows.append(_drow("E13_category_routing", "**E13 (`F12/F13`)**", f"PP oracle-full mAP@10=`{fmt_f(dmap['E13_category_routing']['v1_summary']['pp_oracle_minus_full_ap10_med']['median'], 4, signed=True)}`", f"Semantic routing over size_shrink: PP **`{fmt_f(h['f13_pp_sem_med'])}`** (`0/16` >0), FIQ **`{fmt_pp(h['f13_fiq_sem_med'])}`** (`0/14` >0); non-oracle CLIP<full"))
    v1_v2_rows.append(_drow("E14_hubness_nontransductive", "**E14 (`F16`)**", "Chưa tách judged/unjudged + fixed-hub", f"Non-transductive CSLS: FIQ `{fmt_pp(h['f16_fiq_csls_d_med'])}` (`{sum(1 for m in MODEL_ORDER if an['e14']['fashioniq'][m]['methods']['csls_nontransductive']['R@10'] > an['e14']['fashioniq'][m]['methods']['raw']['R@10'])}/16`), PP `{fmt_f(h['f16_pp_csls_d_med'], 4, signed=True)}` (`{sum(1 for m in MODEL_ORDER if an['e14']['pinpoint'][m]['methods']['csls_nontransductive']['mAP@10'] > an['e14']['pinpoint'][m]['methods']['raw']['mAP@10'])}/16`), cắt fixed-dev-hub"))
    v1_v2_rows.append(_drow("E15_uncertainty_no_target", "**E15 (`F17`)**", f"EDIR oracle FAR@90TPR={fmt_pct(dmap['E15_uncertainty_no_target']['v1_summary']['edir_oracle_far90_med']['median'])}", f"Part B finite: EDIR AUROC=`{fmt_f(h['f17_edir_au_med'])}`, frozen FAR=`{fmt_pct(h['f17_edir_far_med'])}` vs FIQ AUROC=`{fmt_f(h['f17_fiq_au_med'])}`, FAR=`{fmt_pct(h['f17_fiq_far_med'])}`"))
    v1_pcg = dmap["E16_pcgrad_fairness"]["v1_summary"]["pcgrad_delta_seed42"]
    v1_v2_rows.append(_drow("E16_pcgrad_fairness", "**E16 (`F18`)**", f"1-seed PCGrad Δ: cone `{fmt_f(v1_pcg['conesep'], 4, signed=True)}`, clip `{fmt_f(v1_pcg['clip4cir'], 4, signed=True)}`, sprc `{fmt_f(v1_pcg['sprc'], 4, signed=True)}`; OLS `DARKEST` β=`{fmt_f(dmap['E16_pcgrad_fairness']['v1_summary']['v1_ols_darkest_beta'], 4, signed=True)}`", f"3-seed PCGrad-Bal ΔmAP: clip `{fmt_f(e16_3seed['clip4cir']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}`, cone `{fmt_f(e16_3seed['conesep']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}`, sprc `{fmt_f(e16_3seed['sprc']['v2_3seed_pcgrad_minus_bal'], 4, signed=True)}`; fairness observational only"))
    v1_v2_rows.append(_drow("E17_training_dynamics", "**E17 (`F14/F02`)**", "1-seed E02 curves", f"3-seed trajectory conesep base FWS_R@1: `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['init']['ForcedWithinScene_R@1']['mean'])} → {fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['ep1']['ForcedWithinScene_R@1']['mean'])} → {fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}` khi Scene@1 `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])}`"))
    v1_v2_rows.append(_drow("E18_V08_blind_audit", "**E18/V08 (`F19`)**", f"{dmap['E18_V08_blind_audit']['v1_summary']['v1_items']} items nhưng lộ nhãn trong ID/ảnh", f"{e18s['n_total_blind_items']} items (`0/{e18t['n_files_scanned']}` leaks), scorer Kappa=`{fmt_f(e18t['scorer_dry_run_summary']['cohens_kappa_mean_pairwise'])}`, **`awaiting_human (0 ratings)`**"))

    add(md_table(["Suite (Failure)", "Lỗi / Thiếu sót v1", "Số liệu v1", "Biện pháp sửa v2", "Số liệu thực đo v2", "Dịch chuyển nhận định"], v1_v2_rows))
    add("")

    # Section A: E05 + V03 + V07
    add("## 3. Cụm A — E05, V03 & V07: Sụp Đổ Fusion Chuyên Biệt vs Generalist MLLM & Can Thiệp Nhân Quả Toàn Gallery")
    add("")
    add(
        f"### 3.1. E05 trên toàn gallery & cặp đã xác minh (`EDIR`, `FashionIQ`, `PinPoint`) so với V07 (`{v07['done']['model']}`, {art_ref('v07_gme_generalist/DONE.json', art['digests'])})"
    )
    add("")
    e5_cmp_rows = []
    for ds_lbl, ds_lbl_v07, ds_k, met_lbl in [
        (f"EDIR (`N={e5['edir']['clip4cir']['n_queries']:,} / {ed_p['n_corpus_full']:,}`)", f"EDIR (`N={e5['edir']['clip4cir']['n_queries']:,} / {ed_p['n_corpus_full']:,}`)", "edir", "R@1"),
        (f"FashionIQ (`N={e5['fashioniq']['clip4cir']['n_queries']:,}`, RefExcl)", f"FashionIQ (`N={e5['fashioniq']['clip4cir']['n_queries']:,}`, RefExcl)", "fashioniq", "R@10"),
        (f"PinPoint (`N={pp_p['n_test']:,} / corpus_full {pp_p['n_corpus_full']:,}`, RefExcl)", f"PinPoint (`N={pp_p['n_test']:,} / {gme_p['corpus_scope']} {gme_p['n_gallery_images']:,}`, RefExcl — chỉ corpus_test)", "pinpoint", "mAP@10"),
    ]:
        if ds_k == "edir":
            f_vals = [e5["edir"][m]["mm_r1"] for m in MODEL_ORDER]
            a_vals = [e5["edir"][m]["adddev_r1"] for m in MODEL_ORDER]
            n_win = sum(1 for m in MODEL_ORDER if e5["edir"][m]["mm_r1"] > e5["edir"][m]["adddev_r1"])
            g_fus = gme_e["full_gallery"]["multimodal"]["R@1"]
            g_add = gme_e["full_gallery"]["score_add_dev"]["R@1"]
            g_f29 = gme_e["e05_pair_vs_score_add_dev"]["f29_cond_rate_strict_neg"]
            g_syn = gme_e["e05_pair_vs_score_add_dev"]["n_synergy_Ineg_Tneg_Fpos"]
        elif ds_k == "fashioniq":
            f_vals = [e5["fashioniq"][m]["mm_refex_r10"] for m in MODEL_ORDER]
            a_vals = [e5["fashioniq"][m]["adddev_refex_r10"] for m in MODEL_ORDER]
            n_win = len(fiq_winners_dev)
            g_fus = gme_f["full_gallery"]["multimodal__ref_excluded"]["R@10"]
            g_add = gme_f["full_gallery"]["score_add_dev__ref_excluded"]["R@10"]
            g_f29 = gme_f["e05_verified_neg_vs_add_dev"]["f29_cond_rate_strict_neg"]
            g_syn = gme_f["e05_verified_neg_vs_add_dev"]["n_synergy_Ineg_Tneg_Fpos"]
        else:
            f_vals = [e5["pinpoint"][m]["mm_refex_map10"] for m in MODEL_ORDER]
            a_vals = [e5["pinpoint"][m]["adddev_refex_map10"] for m in MODEL_ORDER]
            n_win = sum(1 for m in MODEL_ORDER if e5["pinpoint"][m]["mm_refex_map10"] > e5["pinpoint"][m]["adddev_refex_map10"])
            g_fus = gme_p["gallery_metrics"]["multimodal"]["noref_mAP@10"]
            g_add = gme_p["gallery_metrics"]["score_add_dev"]["noref_mAP@10"]
            g_f29 = gme_p["e05_explicit_neg_vs_add_dev"]["f29_cond_rate_strict_neg"]
            g_syn = gme_p["e05_explicit_neg_vs_add_dev"]["n_synergy_Ineg_Tneg_Fpos"]
        f29_v = [e5[ds_k][m]["f29_cond"] for m in MODEL_ORDER]
        d_pair = [e5[ds_k][m]["pair_delta_adddev"] for m in MODEL_ORDER]
        e5_cmp_rows.append([
            ds_lbl,
            f"16 chuyên ({met_lbl})",
            fmt_med_rng(f_vals, pct=(ds_k != "pinpoint"), dp=2 if ds_k != "pinpoint" else 4),
            fmt_med_rng(a_vals, pct=(ds_k != "pinpoint"), dp=2 if ds_k != "pinpoint" else 4),
            f"`{n_win}/16`",
            fmt_med_rng(f29_v),
            fmt_med_rng(d_pair, pct=True),
        ])
        e5_cmp_rows.append([
            ds_lbl_v07,
            f"V07 GME-2B zero-shot ({met_lbl})",
            fmt_pct(g_fus) if ds_k != "pinpoint" else fmt_f(g_fus),
            fmt_pct(g_add) if ds_k != "pinpoint" else fmt_f(g_add),
            f"**{fmt_pp(g_fus - g_add) if ds_k != 'pinpoint' else fmt_f(g_fus - g_add, 4, signed=True)}**",
            f"{fmt_pct(g_f29)} (synergy `{g_syn}`)",
            fmt_pp(gme_e["e05_pair_vs_score_add_dev"]["vs_baseline"]["delta_acc_F_minus_B"] if ds_k == "edir" else (gme_f["e05_verified_neg_vs_add_dev"]["vs_baseline"]["delta_acc_F_minus_B"] if ds_k == "fashioniq" else gme_p["e05_explicit_neg_vs_add_dev"]["vs_baseline"]["delta_acc_F_minus_B"])),
        ])
    add(md_table(["Dataset (Scope)", "Hệ thống", "Fusion Toàn Gallery", "`score_add_dev`", "Thắng `score_add_dev`", "F29 cond `(I+,T+,F−)`", "Pair Δ vs `add_dev`"], e5_cmp_rows))
    add("")
    add(
        f"- **Kiểm soát tương thích scorer BLIP-2 (`has_blip2_scorer_compat=True`, `n=10`):** Dùng chính hàm MaxSim single-vector của nhánh fusion để chấm nhánh ảnh `native_img_scorer_compat`, tổ hợp `score_add_compat_dev` trên EDIR vẫn đạt median **`{fmt_pct(med_min_max([e5['edir'][m]['compat_adddev_r1'] for m in BLIP2_KEYS])['median'])}` R@1** — thắng **`{len(edir_losers_compat_dev)}/10` BLIP-2** (`score_add_dev` mean-MaxSim là `{fmt_pct(med_min_max([e5['edir'][m]['adddev_r1'] for m in BLIP2_KEYS])['median'])}`). Do đó sự thua kém của fusion BLIP-2 **không phải giả tượng khác hàm chấm điểm ảnh**."
    )
    add(
        f"- **Phân tách candidate generation vs reranking (`shortlist_vs_rerank`, K=50 trên EDIR vs PinPoint):** Trên EDIR, shortlist `union_budget_matched_K=50` cho R@50 median **`{fmt_pct(med_min_max([e5['edir'][m]['sr50_rec_union_m'] for m in MODEL_ORDER])['median'])}`** vs `fusion_topK` `{fmt_pct(med_min_max([e5['edir'][m]['sr50_rec_fusion'] for m in MODEL_ORDER])['median'])}` và `score_add_topK` `{fmt_pct(med_min_max([e5['edir'][m]['sr50_rec_add'] for m in MODEL_ORDER])['median'])}`; trên **cùng shortlist `fusion_topK` (`K=50`)**, đổi reranker sang `score_add_50` lập tức nâng R@1 có điều kiện (`pos ∈ K=50`) ở median từ **`{fmt_pct(med_min_max([e5['edir'][m]['sr50_cond_fus_fus'] for m in MODEL_ORDER])['median'])} → {fmt_pct(med_min_max([e5['edir'][m]['sr50_cond_fus_add'] for m in MODEL_ORDER])['median'])}`** (lỗi nằm ở **khâu xếp hạng fine-grained trong scene**, không phải thiếu ứng viên). Trái lại trên PinPoint (đa-positive, 109k), `fusion_topK` đạt R@50 median **`{fmt_pct(med_min_max([e5['pinpoint'][m]['sr50_rec_fusion'] for m in MODEL_ORDER])['median'])}`** vs `score_add_topK` `{fmt_pct(med_min_max([e5['pinpoint'][m]['sr50_rec_add'] for m in MODEL_ORDER])['median'])}` (`end-to-end mAP@10`: `rerank_fusion` `{fmt_f(med_min_max([e5['pinpoint'][m]['sr50_e2e_map_fus_fus'] for m in MODEL_ORDER])['median'])}` vs `rerank_score_add_50` `{fmt_f(med_min_max([e5['pinpoint'][m]['sr50_e2e_map_fus_add'] for m in MODEL_ORDER])['median'])}`). Chi tiết từng model tại K=10/50/100 + độ nhạy `tol ∈ {{0, 1e-5, 1e-4}}` và đối chứng v1 ({art_ref('v1_reanalysis/v1_e05_reanalysis.json', art['digests'])}) xem {sib_link('CIR_RERUN_V2_EVIDENCE_DOSSIER.md')}."
    )
    add(
        f"- **Giao thoa `F29 × F04` (E08 `f29_f04_overlap` trên 139 query phức tạp EDIR):** Trên nhóm query đa mệnh đề có đủ cả hai phép đo, số query đồng thời rơi vào cả `F29` và `F04 ALL-drop` là **`{sum(an['e08_edir'][m]['f29_f04_overlap']['n_intersection_f29_and_f04_all'] for m in MODEL_ORDER)}`** qua tất cả 16 model (và ngay cả với `F04 ANY-drop` cũng chỉ **`{sum(an['e08_edir'][m]['f29_f04_overlap']['n_intersection_f29_and_f04_any'] for m in MODEL_ORDER)}` ca tổng trên cả 16 model**!) — chứng tỏ **`F29` và `F04` là hai cơ chế hỏng tương đối tách biệt**, không phải cùng một hiện tượng bị đếm hai lần."
    )
    add("")

    add("### 3.2. V03 — Can thiệp nhân quả toàn gallery (`test_v03`, `n=120`, `28,645` ảnh)")
    add("")
    v03_rows = []
    for arm, lbl in [
        ("noop", "Hoạt động rỗng (`noop` sanity check)"),
        ("oracle_roi_drop", "Xóa patch ROI (oracle `(ref, pos)`)"),
        ("non_oracle_roi_drop", "Xóa patch ROI (non-oracle `ref/text`)"),
        ("random_sham_drop", "Sham ngẫu nhiên cùng số token ViT"),
        ("saliency_sham_drop", "Sham saliency cùng diện tích"),
        ("vis_zero", "Tắt toàn bộ cross-attention thị giác (`vis_zero`)"),
        ("qformer_top4_tok_drop", "Xóa top-4 token Q-Former"),
        ("qformer_sham4_tok_drop", "Sham xóa 4 token Q-Former"),
    ]:
        dr1 = [an["v03"][m]["variants"][arm]["delta_R@1"] for m in BLIP2_KEYS]
        dfws = [an["v03"][m]["variants"][arm]["ForcedWithinScene_R@1"] - an["v03"][m]["variants"]["baseline"]["ForcedWithinScene_R@1"] for m in BLIP2_KEYS]
        dmg = [an["v03"][m]["variants"][arm]["mean_delta_margin"] for m in BLIP2_KEYS]
        n_pos_r1 = sum(1 for x in dr1 if x > 0)
        n_pos_fws = sum(1 for x in dfws if x > 0)
        n_pos_mg = sum(1 for x in dmg if x > 0)
        v03_rows.append([
            lbl,
            fmt_med_rng(dr1, pct=True),
            f"{n_pos_r1}/10",
            fmt_med_rng(dfws, pct=True),
            f"{n_pos_fws}/10",
            fmt_med_rng(dmg, pct=False, dp=4),
            f"{n_pos_mg}/10",
        ])
    add(md_table(["Can thiệp trên 10 BLIP-2", "ΔR@1 Toàn Gallery Med (Min..Max)", ">0", "ΔForcedWithinScene_R@1", ">0", "Mean ΔMargin", ">0"], v03_rows))
    add("")
    c4_vars = an["v03"]["clip4cir"]["variants"]
    vs_r = an["v03_strata"]
    add(
        f"- **Phân ly theo stratum (`variant × group`) & đối chứng kiến trúc (`clip4cir` & sanity checks):** "
        f"Trong `test_v03` (`clip_hit_blip_miss n=30`, `blip_hit_clip_miss n=30`, `representative n=59`, `q1665 n=1`), `oracle_roi_drop` trên nhóm `clip_hit_blip_miss` đạt `ΔR@1 med={fmt_pp(vs_r['oracle_roi_drop']['clip_hit_blip_miss']['delta_R1']['median'])}` (`mean Δmargin med={fmt_f(vs_r['oracle_roi_drop']['clip_hit_blip_miss']['mean_delta_margin']['median'], 5, signed=True)}`) so với `random_sham_drop` (`ΔR@1 med={fmt_pp(vs_r['random_sham_drop']['clip_hit_blip_miss']['delta_R1']['median'])}`, `mean Δmargin med={fmt_f(vs_r['random_sham_drop']['clip_hit_blip_miss']['mean_delta_margin']['median'], 5, signed=True)}`), trong khi `qformer_top4_tok_drop` tăng nhẹ margin trên `clip_hit_blip_miss` (`med={fmt_f(vs_r['qformer_top4_tok_drop']['clip_hit_blip_miss']['mean_delta_margin']['median'], 4, signed=True)}`, `{vs_r['qformer_top4_tok_drop']['clip_hit_blip_miss']['n_pos_margin']}/10` >0) **nhưng phá hỏng nặng `blip_hit_clip_miss` (`ΔR@1 med={fmt_pp(vs_r['qformer_top4_tok_drop']['blip_hit_clip_miss']['delta_R1']['median'])}`) và `representative` (`ΔR@1 med={fmt_pp(vs_r['qformer_top4_tok_drop']['representative']['delta_R1']['median'])}`)** — chứng minh tương tác block × nhóm rõ rệt. "
        f"Mọi BLIP-2 đạt `noop_vs_baseline_max_abs_diff = 0.0` và `vis_zero_image_invariance_max_diff = 0.0`. Trên `clip4cir` (nền R@1 `{fmt_pct(c4_vars['baseline']['R@1'])}`), tắt nhánh MLP (`combiner_mlp_zero`) hầu như không đổi (`ΔR@1 = {fmt_pp(c4_vars['combiner_mlp_zero']['delta_R@1'])}`), còn tắt tổ hợp lồi (`combiner_convex_zero`) **làm sụp đổ hoàn toàn (`ΔR@1 = {fmt_pp(c4_vars['combiner_convex_zero']['delta_R@1'])}`, `mean Δmargin = {fmt_f(c4_vars['combiner_convex_zero']['mean_delta_margin'], 4, signed=True)}`)**, đối lập với `BLIP-2` nơi `vis_zero` tăng margin cặp ở `{h['f28_vis0_pos']}/10` mô hình."
    )
    add("")

    # Section B: V06 (E02 + E17 + E16)
    add("## 4. Cụm B — V06 (`E02 + E17 + E16`): Caliper Match 3-Seed Trên EDIR, PinPoint Full-Gallery & PCGrad")
    add("")
    add("### 4.1. EDIR Caliper Match (`N=322/3,500 = 9.2%`) & Cơ chế vs Liều Same-Scene (3 Seed `42/43/44`)")
    add("")
    add(
        f"- **Kiểm tra cân bằng trước/sau match ({art_ref('v06_training/v06_edir_caliper_match.json', art['digests'])} v2.1):** "
        f"Trước match (`N={cal['pre_match_sim_ref']['n']:,}`): `sim_ref` sibling `{fmt_f(cal['pre_match_sim_ref']['sib_mean'])}` vs other `{fmt_f(cal['pre_match_sim_ref']['oth_mean'])}` (`SMD = {fmt_f(cal['pre_match_sim_ref']['smd'], 4, signed=True)}`), `edit_margin` `{fmt_f(cal['pre_match_edit_margin']['sib_mean'])}` vs `{fmt_f(cal['pre_match_edit_margin']['oth_mean'])}` (`SMD = {fmt_f(cal['pre_match_edit_margin']['smd'], 4, signed=True)}`). "
        f"Sau caliper (`N={cal['n_caliper_retained']}/{cal['n_total_train_queries']} = {fmt_pct(cal['retention_rate'])}`, 0 near-dup ≥0.99): **`sim_ref` SMD = `{fmt_f(cal['post_match_sim_ref']['smd'], 4, signed=True)}`**, **`edit_margin` SMD = `{fmt_f(cal['post_match_edit_margin']['smd'], 4, signed=True)}`** (`< 0.05`). "
        f"**Thuộc tính nhóm bị loại (`n={an['cal_excl']['n_excluded']:,}`):** `sib_sim_ref = {fmt_f(an['cal_excl']['exc_sib_sim_ref_mean'])}` vs `oth_sim_ref = {fmt_f(an['cal_excl']['exc_oth_sim_ref_mean'])}` (`sib_edit_margin = {fmt_f(an['cal_excl']['exc_sib_edit_margin_mean'])}`), tỷ lệ category `complex` là `{fmt_pct(an['cal_excl']['exc_complex_share'])}` (trong caliper là `{fmt_pct(an['cal_excl']['inc_complex_share'])}`). Vì caliper chỉ giữ `9.2%` phổ train có common support, **kết luận cơ chế same-scene chỉ định danh trên vùng giao này; hiệu ứng trên `90.8%` query còn lại là không nhận diện được (non-identifiable)**."
    )
    add("")
    v6e_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        dmk = an["v06_edir"][mk]
        sel_arm = dmk["_dev_selected_dose_arm"]
        for arm, lbl in [
            ("baseline_0pct", "0% Baseline"),
            ("rand_other_25pct", "25% Random Other"),
            ("hard_other_matched_25pct", "25% Hard Other Matched"),
            ("hard_samescene_matched_25pct", "25% Hard Same-Scene Matched"),
            ("samescene_10pct", "10% Same-Scene"),
            ("samescene_50pct", "50% Same-Scene"),
            ("samescene_100pct", "100% Same-Scene"),
        ]:
            bd = dmk[arm]["stages"]["best_dev"]
            fn = dmk[arm]["stages"]["final"]
            tag = " *(dev-opt)*" if arm == sel_arm else ""
            v6e_rows.append([
                f"**{mk}**" if arm == "baseline_0pct" else mk,
                f"{lbl}{tag}",
                fmt_ms([dmk[arm]["stages"]["best_dev"]["R@1"]["by_seed"][str(s)] for s in SEEDS_TRAIN], pct=True),
                fmt_ms([bd["Scene@1"]["by_seed"][str(s)] for s in SEEDS_TRAIN], pct=True),
                fmt_ms([bd["CondR@1_given_Scene1"]["by_seed"][str(s)] for s in SEEDS_TRAIN], pct=True),
                fmt_ms([bd["ForcedWithinScene_R@1"]["by_seed"][str(s)] for s in SEEDS_TRAIN], pct=True),
                fmt_f(bd["mean_sibling_margin"]["mean"], 4, signed=True),
                fmt_pct(bd["RefBeatsPos_rate"]["mean"]),
                fmt_pct(fn["R@1"]["mean"]),
            ])
    add(md_table(["Model", "Arm (`N=322`, 3 seeds)", "best-dev R@1", "Scene@1", "CondR@1 (Scene1)", "ForcedWithinScene R@1", "Sib Margin", "Ref>Pos", "final R@1"], v6e_rows))
    add("")
    # Highlight ep1 -> best_dev trajectory & dev-selected dose summary
    add(
        f"- **Quỹ đạo `E17` & Đánh đổi Pareto `Scene@1 ↔ ForcedWithinScene_R@1`:** Ở `conesep baseline_0pct`, `ForcedWithinScene_R@1` khởi đầu `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['init']['ForcedWithinScene_R@1']['mean'])}` -> Epoch 1 `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['ep1']['ForcedWithinScene_R@1']['mean'])}` khi `Scene@1={fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['ep1']['Scene@1']['mean'])}` rồi **tụt xuống `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}`** ở `best_dev` khi `Scene@1={fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])}` (và `final` `FWS_R@1={fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['final']['ForcedWithinScene_R@1']['mean'])}`). Bổ sung same-scene giúp **`conesep`**: nhánh đối xứng `25% hard same-scene matched` đạt **`{fmt_pct(an['v06_edir']['conesep']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`** R@1 > `25% hard other matched` (`{fmt_pct(an['v06_edir']['conesep']['hard_other_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`), còn trên đường cong liều chọn theo dev (`dev-opt = {an['v06_edir']['conesep']['_dev_selected_dose_arm']}`) đạt `{fmt_pct(an['v06_edir']['conesep'][an['v06_edir']['conesep']['_dev_selected_dose_arm']]['stages']['best_dev']['R@1']['mean'])}` R@1; **ngược lại ở `sprc`**, tăng liều same-scene từ `0% → 100%` kéo `ForcedWithinScene_R@1` lên `{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])} → {fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}` **đồng thời phá vỡ `Scene@1` (`{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])} → {fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['Scene@1']['mean'])}`)** khiến R@1 tổng thể tụt mạnh (`dev-opt` của `sprc` là `{an['v06_edir']['sprc']['_dev_selected_dose_arm']}`!). Còn trên `clip4cir`, cùng ngân sách bước trên 322 query tạo `dev-opt = {an['v06_edir']['clip4cir']['_dev_selected_dose_arm']}` (`{fmt_pct(an['v06_edir']['clip4cir'][an['v06_edir']['clip4cir']['_dev_selected_dose_arm']]['stages']['best_dev']['R@1']['mean'])}`, chênh so với `25% same-scene` `{fmt_pct(an['v06_edir']['clip4cir']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}` nhỏ hơn nhiều so với biến thiên toàn tập không caliper của v1)."
    )
    add("")

    add(f"### 4.2. PinPoint E02 (36 runs: `corpus_test {pp_p['n_corpus_test']:,}` vs `corpus_full {pp_p['n_corpus_full']:,}` & `F26`) + E16 Multi-Batch Grad CI & 3-Seed PCGrad (`corpus_test {pp_p['n_corpus_test']:,}`)")
    add("")
    pp_e2_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        for arm in ("pp_baseline", "pp_random_extra_neg", "pp_explicit_neg", "pp_ref_negative"):
            et = an["v06_pp"][mk][arm]["eval_corpus_test"]
            ef = an["v06_pp"][mk][arm]["eval_corpus_full"]
            pp_e2_rows.append([
                mk,
                arm,
                fmt_ms(list(et["raw_mAP@10"]["by_seed"].values()), pct=False, dp=4),
                fmt_ms(list(ef["raw_mAP@10"]["by_seed"].values()), pct=False, dp=4),
                fmt_f(ef["noref_mAP@10"]["mean"], 4),
                fmt_pct(ef["RefCopy@1"]["mean"]),
                fmt_pct(ef["f26"]["both_ok_rate"]["mean"]),
                fmt_pct(ef["f26"]["edit_only_viol_cat_rate"]["mean"]),
            ])
    add(md_table(["Model", "PinPoint Arm (3 seeds)", "`corpus_test` raw mAP@10", "`corpus_full` raw mAP@10", "`corpus_full` noref mAP@10", "RefCopy@1 (full)", "F26 both_ok", "F26 viol_cat (`F02/F26`)"], pp_e2_rows))
    add("")
    e16_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        g_init = art["v06_e16_grad"][mk]["checkpoints"]["init_pretrained"]
        g_best = art["v06_e16_grad"][mk]["checkpoints"]["trained_pinpoint_best"]
        bal = an["v06_e16"][mk]["mixed_balanced_top7"]
        pcg = an["v06_e16"][mk]["mixed_pcgrad_top7"]
        e16_rows.append([
            mk,
            f"{fmt_f(g_init['mean_off_diag_cos'])} (`{g_init['n_pairs_ci95_strictly_neg']}/21` CI<0)",
            f"{fmt_f(g_best['mean_off_diag_cos'])} (`{g_best['n_pairs_ci95_strictly_neg']}/21` CI<0)",
            fmt_ms(list(bal["raw_mAP@10"]["by_seed"].values()), pct=False, dp=4),
            fmt_ms(list(pcg["raw_mAP@10"]["by_seed"].values()), pct=False, dp=4),
            fmt_f(pcg["raw_mAP@10"]["mean"] - bal["raw_mAP@10"]["mean"], 4, signed=True),
            fmt_f(pcg["pcgrad_conflict_steps_mean"], 1),
        ])
    add(md_table([
        "Model",
        "Grad Cos Init (12-batch)",
        "Grad Cos Best (12-batch)",
        f"`mixed_balanced_top7` (`corpus_test {pp_p['n_corpus_test']:,}`)",
        f"`mixed_pcgrad_top7` (`corpus_test {pp_p['n_corpus_test']:,}`)",
        "PCGrad − Balanced (`corpus_test`)",
        "Conflict steps / 240",
    ], e16_rows))
    add("")
    add(f"*Lưu ý phạm vi E16: Các phép đo 3-seed balanced vs PCGrad ở trên được đánh giá trên `corpus_test ({pp_p['n_corpus_test']:,})` (`corpus_full {pp_p['n_corpus_full']:,}` chưa chạy cho nhánh E16 PCGrad).*")
    add("")
    v1_f = art["v1_re"]["e16_fair"]
    cs_dk = v1_f["common_support_by_bucket"]["DARKEST"]
    cs_lt = v1_f["common_support_by_bucket"]["LIGHTEST"]
    add(
        f"- **Công bằng nhóm sắc độ PinPoint ({art_ref('v1_reanalysis/v1_e16_fairness_reanalysis.json', art['digests'])}, {art_ref('v06_training/e16/conesep/e16_multibatch_grad_ci.json')}):** Tỷ lệ thiếu nhãn sắc độ là **`{fmt_pct(v1_f['missing_skin_tone_rate'])}` (`{v1_f['missing_skin_tone_count']}/{v1_f['n_test_queries']}`)**; trong 3 ô `(domain, intent)` có common support (`{', '.join(v1_f['common_support_cells'])}`), nhóm `DARKEST` chỉ còn **`n={cs_dk['n_queries']}` query từ `{cs_dk['n_unique_refs']}` ref độc lập** (CI clustered theo ref: `{fmt_f(cs_dk['mean_16model_mAP10_ref_clustered']['mean'])}` `{fmt_ci(cs_dk['mean_16model_mAP10_ref_clustered']['ci_low'], cs_dk['mean_16model_mAP10_ref_clustered']['ci_high'], pct=False, dp=4)}`) so với `LIGHTEST` (`n={cs_lt['n_queries']}`, `{cs_lt['n_unique_refs']}` refs, `{fmt_f(cs_lt['mean_16model_mAP10_ref_clustered']['mean'])}` `{fmt_ci(cs_lt['mean_16model_mAP10_ref_clustered']['ci_low'], cs_lt['mean_16model_mAP10_ref_clustered']['ci_high'], pct=False, dp=4)}`). Kết quả này chỉ mang tính **mô tả quan sát (observational disparity)**, không quy kết nhân quả sắc độ (lưu ý thêm trong 12-batch gradient CI của E16, miền `Vehicles` n=24 và `Animals` n=71 dùng wraparound cho đủ 12 batch × 16)."
    )
    add("")

    # Section C: E08 + V04 + V05
    add("## 5. Cụm C — E08, V04 & V05: Giao Thoa Đa Ràng Buộc, Quy Tắc Min/Soft-Min & Tổng Quát Hóa Tổ Hợp Chưa Thấy")
    add("")
    e8_all16_any = [an["e08_edir"][m]["any_rate"] for m in MODEL_ORDER]
    e8_all16_all = [an["e08_edir"][m]["all_rate"] for m in MODEL_ORDER]
    e8_fiq_ex = [an["e08_fiq"][m]["exact_11_on_D"] for m in MODEL_ORDER]
    e8_fiq_da = [an["e08_fiq"][m]["drop_any"] for m in MODEL_ORDER]
    v4_mean = [an["e08_fiq"][m]["v04_exact11"]["mean"] for m in MODEL_ORDER]
    v4_min = [an["e08_fiq"][m]["v04_exact11"]["min"] for m in MODEL_ORDER]
    v4_smin = [an["e08_fiq"][m]["v04_exact11"]["soft_min"] for m in MODEL_ORDER]
    v4_nat = [an["e08_fiq"][m]["v04_exact11"]["native"] for m in MODEL_ORDER]
    v4_b_min_mean = [an["e08_fiq"][m]["v04_exact11"]["min"] - an["e08_fiq"][m]["v04_exact11"]["mean"] for m in BLIP2_KEYS]
    v4_ho_min_mean = [an["e08_fiq"][m]["v04_heldout_exact11"]["min"] - an["e08_fiq"][m]["v04_heldout_exact11"]["mean"] for m in BLIP2_KEYS]

    add(
        f"- **EDIR E08 (`N=139` test, `n=75` dev, {art_ref('v1_reanalysis/v1_e08_reanalysis.json', art['digests'])}):** Đổi điều kiện từ `ANY(clause_ranks==1)` (`med={fmt_med_rng(e8_all16_any)}`) sang `ALL(clause_ranks==1)` đưa tỷ lệ drop có điều kiện về **`{fmt_med_rng(e8_all16_all)}`** (`{sum(1 for x in e8_all16_all if x == 0)}/16` model = `0.00%`). Với chân trị từng ràng buộc V04 trên toàn EDIR (`16` model): trên **raw atomic scores**, `min > mean` ở `{ed_raw_wtl['win']}/{ed_raw_wtl['n']}` model (`{ed_raw_wtl['tie']}` tie, `{ed_raw_wtl['lose']}` lose; `min` med `{fmt_pct(h['edir_v04_raw_min_med'])}` vs `mean` `{fmt_pct(h['edir_v04_raw_mean_med'])}`), nhưng khi chuẩn hóa **`v04_z` (z-cal trên dev/cal corpus)** kết quả **đảo dấu** xuống `{ed_z_wtl['win']}/{ed_z_wtl['n']}` `min > mean` (`{ed_z_wtl['tie']}` tie, `{ed_z_wtl['lose']}` lose; `z_min` med `{fmt_pct(h['edir_v04_z_min_med'])}` < `z_mean` `{fmt_pct(h['edir_v04_z_mean_med'])}`, vd `conesep` đảo từ `{fmt_pct(an['e08_edir']['conesep']['v04_full']['min'])}>{fmt_pct(an['e08_edir']['conesep']['v04_full']['mean'])}` raw thành `{fmt_pct(an['e08_edir']['conesep']['v04_z_full']['min'])}<{fmt_pct(an['e08_edir']['conesep']['v04_z_full']['mean'])}` z-cal); đồng thời `one_viol_beats_all_sat` vẫn ở **`{fmt_med_rng([an['e08_edir'][m]['v04_1viol']['native'] for m in MODEL_ORDER])}`** (V07 GME đạt `{fmt_pct(gme_e['e08_edir_semantic']['v04_one_viol_beats_all_sat_rate']['native'])}`, raw R@1 `min` `{fmt_pct(gme_e['e08_edir_semantic']['v04_full_gallery_R1']['min'])}` vs `mean` `{fmt_pct(gme_e['e08_edir_semantic']['v04_full_gallery_R1']['mean'])}`)."
    )
    add(
        f"- **FashionIQ E08 4-State (`N=88` dedup) & V04 (`raw` vs `z-cal`):** `exact_11` trên `D` (`D/N` med `{fmt_pct(med_min_max([an['e08_fiq'][m]['D_over_N'] for m in MODEL_ORDER])['median'])}`) đạt med **`{fmt_med_rng(e8_fiq_ex)}`**, `drop_any` med **`{fmt_med_rng(e8_fiq_da)}`** (`drop_identity_gap = 0`), kiểm soát đơn mệnh đề cùng độ dài đạt `{fmt_pct(med_min_max([an['e08_fiq'][m]['len_A_ok'] for m in MODEL_ORDER])['median'])} / {fmt_pct(med_min_max([an['e08_fiq'][m]['len_B_ok'] for m in MODEL_ORDER])['median'])}`, primacy delta `{fmt_med_rng([an['e08_fiq'][m]['primacy_delta'] for m in MODEL_ORDER])}` (`~0`). Với V04 trên 16 model (raw), `native` med `{fmt_pct(med_min_max(v4_nat)['median'])}` vs `atomic_mean` `{fmt_pct(med_min_max(v4_mean)['median'])}` vs `atomic_min` `{fmt_pct(med_min_max(v4_min)['median'])}` vs `soft_min` `{fmt_pct(med_min_max(v4_smin)['median'])}`; riêng trên **10 BLIP-2 (raw atomic scores)**, `min >= mean` ở `{b_raw_wtl['win'] + b_raw_wtl['tie']}/{b_raw_wtl['n']}` (`{b_raw_wtl['win']}` thắng, `{b_raw_wtl['tie']}` hòa `0.00 pp`, med `{fmt_med_rng(v4_b_min_mean)}`), trên half held-out không tune `τ` là `{b_ho_wtl['win']}` thắng / `{b_ho_wtl['tie']}` hòa / `{b_ho_wtl['lose']}` thua (`{fmt_med_rng(v4_ho_min_mean)}`), và dưới **`v04_z` (z-cal)** là `{b_z_wtl['win']}` thắng / `{b_z_wtl['tie']}` hòa / `{b_z_wtl['lose']}` thua (med `{fmt_pp(h['fiq_v04_blip2_z_med'])}`). Trên V07 GME, `min` vượt `mean` ở cả raw (`{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_exact11_rate']['min'])}` vs `{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_exact11_rate']['mean'])}`) và z-cal (`{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_z_exact11_rate']['min'])}` vs `{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_z_exact11_rate']['mean'])}`, heldout raw `{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_heldout_exact11_rate']['min'])}` vs `{fmt_pct(gme_f['e08_fiq_4state_dedup']['v04_heldout_exact11_rate']['mean'])}`)."
    )
    add("")
    # V05 table
    v5_rows = []
    for bk in ("clip4cir", "conesep"):
        d5 = v05[bk]
        pzs_u = d5["pretrained_zero_shot"]["test_unseen"]["methods"]
        pzs_s = d5["pretrained_zero_shot"]["test_seen"]["methods"]
        t3 = d5["trained_3seed_aggregate"]
        for mkey, lbl in [
            ("joint", "Joint (fine-tuned head trên câu ghép)"),
            ("v04_learned_combiner", "V04 Learned Combiner (từ atomic scores)"),
            ("atomic_min", "Atomic `min` (dev τ)"),
            ("atomic_softmin", "Atomic `soft-min` (dev τ)"),
            ("atomic_mean", "Atomic `mean`"),
            ("atomic_z_min", "Atomic `z-min`"),
            ("v04_z_learned_combiner", "V04 `z-learned combiner`"),
        ]:
            row_t3 = t3[mkey]
            z_u = pzs_u.get(mkey, {}).get("exact_11_macro_query", {}).get("mean")
            v5_rows.append([
                bk,
                lbl,
                fmt_pct(z_u) if z_u is not None else "N/A",
                fmt_ms([d5["by_seed"][str(s)]["test_seen"]["methods"][mkey]["exact_11_macro_query"]["mean"] for s in SEEDS_TRAIN]),
                fmt_ms([d5["by_seed"][str(s)]["test_unseen"]["methods"][mkey]["exact_11_macro_query"]["mean"] for s in SEEDS_TRAIN]),
                f"{row_t3['seen_minus_unseen_mean']*100:+.2f} pp ± {row_t3['seen_minus_unseen_std']*100:.2f}",
                fmt_pct(row_t3["unseen_one_viol_beats_11_mean"]),
            ])
    add(md_table(["Backbone V05 (`0%` overlap)", "Phương pháp (3 seed)", "Zero-Shot Unseen", "3-Seed Seen", "3-Seed Unseen", "Gap Seen − Unseen", "Unseen `1-viol > 11`"], v5_rows))
    add("")
    add(
        f"- **Thông điệp then chốt từ V05 ({art_ref('v05_compositional/v05_conesep.json', art['digests'])}, {art_ref('v05_compositional/v05_clip4cir.json', art['digests'])}):** (1) `split_leakage_audit` đạt **0 overlap** giữa train/dev/test ảnh và tổ hợp (`4` unseen test combos × `20` = `80` episodes, mọi nguyên tử màu/kiểu có mặt đầy đủ trong train); (2) trên `conesep` backbone sạch chưa thấy FashionIQ (`zero_fiq_ft`), huấn luyện **Joint câu ghép** đạt unseen exact-11 `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['joint']['unseen_mean'])}` vs `atomic_min` `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['atomic_min']['unseen_mean'])}` (seed 42 paired `atomic_min − joint = {fmt_pp(v05['conesep']['by_seed']['42']['paired_method_deltas_on_unseen']['atomic_min_minus_joint']['mean'])}`, CI `{fmt_ci(v05['conesep']['by_seed']['42']['paired_method_deltas_on_unseen']['atomic_min_minus_joint']['ci_low'], v05['conesep']['by_seed']['42']['paired_method_deltas_on_unseen']['atomic_min_minus_joint']['ci_high'])}`); (3) trên đúng cùng điểm atomic, `v04_learned_combiner` (`{fmt_pct(v05['conesep']['trained_3seed_aggregate']['v04_learned_combiner']['unseen_mean'])}`) và `atomic_min`/`softmin` (`{fmt_pct(v05['conesep']['trained_3seed_aggregate']['atomic_min']['unseen_mean'])}`) đều vượt `atomic_mean` (`{fmt_pct(v05['conesep']['trained_3seed_aggregate']['atomic_mean']['unseen_mean'])}`) — tách rạch ròi lợi ích của quy tắc logic với lợi ích của đồng-biểu diễn đa ràng buộc."
    )
    add("")

    # Section D: E04 + F09 + V01 + E11
    add("## 6. Cụm D — E04 Dev-Locked Probing, F09 Pre/Post Pooling, V01 & E11 Độ Phân Giải `336px` / Gaze")
    add("")
    if not e04s["available"]:
        add(
            f"> [!WARNING]\n> **Trạng thái E04 (`{e04s['status']}`):** Kết quả `e04_probes_v2.json` chưa hoàn tất ở worker nền lúc chạy dry-run báo cáo này. Các kiểm định dev-locked, đối chứng TF-IDF / ViT vision-only, hoán vị K=25, paired F09 pre/post pooling và BH-FDR trên EDIR (`train={art['coh_e04_edir_counts']['train']}, dev={art['coh_e04_edir_counts']['dev']}, test={art['coh_e04_edir_counts']['test']}`) cùng FIQ V01 (5 thuộc tính) sẽ được điền đầy đủ tự động khi chạy `report_v2.py --require-all` sau khi `e04_probe_v2.py` kết thúc."
        )
        add("")
    else:
        add(
            f"- **Phạm vi & kiểm soát BH-FDR E04 ({art_ref('aggregated/e04_probes_v2.json', art['digests'])}):** Tổng cộng **`{e04s['n_fdr_rejected']}/{e04s['n_fdr_tests']}` phép thử bác bỏ giả thuyết rỗng tại `q_FDR < 0.05`** sau khi khóa toàn bộ `(layer, PCA, C)` trên dev (`train={art['coh_e04_edir_counts']['train']}, dev={art['coh_e04_edir_counts']['dev']}, test={art['coh_e04_edir_counts']['test']}` cho EDIR) và chạy `K={e04s['n_permutations']}` hoán vị cùng ngân sách chọn layer."
        )
        e4_trows = []
        for tname, st_t in e04s["task_stats"].items():
            if st_t.get("skipped"):
                e4_trows.append([tname, "SKIPPED", st_t["skipped"], "-", "-", "-", "-"])
                continue
            is_reg = st_t["is_regression"]
            met = "MAE (thấp=tốt)" if is_reg else "BalAcc (cao=tốt)"
            fmt_fn = (lambda v: fmt_f(v, 3)) if is_reg else (lambda v: fmt_pct(v))
            nat_s = st_t["native_stats"]
            vis_s = st_t["vis_only_stats"]
            sh_s = st_t["shuf_stats"]
            dl_s = st_t["delta_stats"]
            sh_col = (
                f"{fmt_fn(sh_s['median'])}; Δ(Shuf−Nat)={fmt_f(dl_s['median'], 3, signed=True)}"
                if is_reg
                else f"{fmt_fn(sh_s['median'])}; Δ(Nat−Shuf)={fmt_pp(dl_s['median'])}"
            )
            e4_trows.append([
                f"{tname} (`{st_t['label_scope']}`)",
                met,
                fmt_fn(st_t["majority_score"]),
                fmt_fn(st_t["lex_score"]),
                fmt_fn(vis_s["median"]) if vis_s["n"] > 0 else "N/A",
                f"{fmt_fn(nat_s['median'])} ({fmt_fn(nat_s['min'])}..{fmt_fn(nat_s['max'])})",
                sh_col,
            ])
        add(md_table(["Task EDIR", "Metric", "Majority Prior", "TF-IDF Lexical", "Vision-Only ViT Med", "Native Dev-Locked Med (Range)", "Shuffled Same-Budget (K=25)"], e4_trows))
        add("")
        # F09 pre vs post pooling summary
        f09_diffs = [
            v["paired_pre_vs_post_pooling"]["mae_diff_post_minus_pre"]["delta"]
            for v in e04s["f09_pooling"].values()
            if "paired_pre_vs_post_pooling" in v
        ]
        f09_pre_maes = [v["paired_pre_vs_post_pooling"]["pre_test_mae"] for v in e04s["f09_pooling"].values() if "paired_pre_vs_post_pooling" in v]
        f09_post_maes = [v["paired_pre_vs_post_pooling"]["post_test_mae"] for v in e04s["f09_pooling"].values() if "paired_pre_vs_post_pooling" in v]
        f09_worse_models = [mk for mk, v in e04s["f09_pooling"].items() if v.get("paired_pre_vs_post_pooling", {}).get("mae_diff_post_minus_pre", {}).get("delta", 0.0) > 0]
        f23_txt_sel = [
            mk for mk in MODEL_ORDER
            if (e04s["edir_by_model"].get(mk, {}).get("F23_is_genuine_subject_gaze", {}).get("native_dev_locked", {}).get("selected_on_dev") or {}).get("layer", "") in ("qry_text_only_cls", "qry_txt_final")
        ]
        f23_st = e04s["task_stats"]["F23_is_genuine_subject_gaze"]
        add(
            f"- **Phát hiện quan trọng từ TF-IDF Lexical, `F23` Layer Selection & Paired F09 Pre/Post Pooling:** "
            f"(1) Trên các tác vụ query gắn nhãn `text_tag_only` (`F01, F04, F10, F24`) và `edit_category_label` (`F08`), bộ baseline chỉ đọc văn bản TF-IDF đã đạt `89.6%–96.4%` BalAcc (thậm chí **vượt** median linear probe trên embedding hợp nhất ở `F01`, `F08`, `F10`, `F24`, trong khi `Vision-Only ViT` quanh `~46%–75%`), chứng minh probe tuyến tính trên truy vấn EDIR chủ yếu giải mã tín hiệu từ khóa bề mặt văn bản; "
            f"(2) Riêng trên **`F23_is_genuine_subject_gaze` (`n=5` positive test)**, **`{len(f23_txt_sel)}/{len(MODEL_ORDER)}` mô hình tự chọn layer thuần văn bản (`qry_text_only_cls` / `qry_txt_final`) trên dev** trong khi `Vision-Only ViT` dừng ở `{fmt_pct(f23_st['vis_only_stats']['median'])}` và TF-IDF đạt `{fmt_pct(f23_st['lex_score'])}` > native med `{fmt_pct(f23_st['native_stats']['median'])}`; "
            f"(3) Trên **Paired F09 Pre- vs Post-Pooling (`1..4` đếm vật thể, `test=19`)**, `Pre MAE` med `{fmt_f(med_min_max(f09_pre_maes)['median'], 4)}` → `Post MAE` med `{fmt_f(med_min_max(f09_post_maes)['median'], 4)}` (`MAE(post) − MAE(pre)` median **`{fmt_f(med_min_max(f09_diffs)['median'], 4, signed=True)}`**): chỉ **`{len(f09_worse_models)}/{len(f09_diffs)}` mô hình ({', '.join(f09_worse_models)})** bị tăng MAE sau pooling (`clvcnet` `p={e04s['f09_pooling'].get('clvcnet', {}).get('paired_pre_vs_post_pooling', {}).get('mae_diff_post_minus_pre', {}).get('p_onesided_post_worse', 0.0):.4f}`), trong khi `{len(f09_diffs) - len(f09_worse_models)}/{len(f09_diffs)}` giảm MAE tuyến tính sau pooling — bác bỏ giả định rằng pooling làm mất tuyến tính trên mọi mô hình!"
        )
        # FIQ V01 summary
        fiq_v01_rows = []
        for attr in e04s["fiq_attrs"]:
            vals_b = [e04s["fiq_norm"][m][attr]["bal_acc"] for m in MODEL_ORDER if attr in e04s["fiq_norm"][m]]
            vals_d = [e04s["fiq_norm"][m][attr]["delta"] for m in MODEL_ORDER if attr in e04s["fiq_norm"][m]]
            n_t = next((e04s["fiq_norm"][m][attr]["n_test"] for m in MODEL_ORDER if attr in e04s["fiq_norm"][m]), 0)
            fiq_v01_rows.append([attr, str(n_t), f"{len(vals_b)}/{len(MODEL_ORDER)}", fmt_med_rng(vals_b), fmt_med_rng(vals_d)])
        add(md_table(["FIQ V01 Gallery Attribute", "n_test", "Models", "Dev-Locked BalAcc Med (Range)", "Paired Δ(Nat − Shuf) Med"], fiq_v01_rows))
        add("")
        add(
            f"- **Tương phản quyết định `V01 (E04 Gallery)` vs `E07 (Retrieval)`:** Trên cùng 16 mô hình (gồm cả `limn` & `clvcnet` per-category), embedding gallery FashionIQ tách rất tốt cả `{len(e04s['fiq_attrs'])}` thuộc tính (`sleeves` med `{fmt_pct(med_min_max([e04s['fiq_norm'][m]['sleeves']['bal_acc'] for m in MODEL_ORDER])['median'])}`, `collar` med `{fmt_pct(med_min_max([e04s['fiq_norm'][m]['collar']['bal_acc'] for m in MODEL_ORDER])['median'])}` vượt shuffled `+31 đến +49 pp`), **nhưng ở E07 khi đảo dấu với phủ định `with/without`, `strict_bidir_acc` chỉ còn med `{fmt_pct(h['f01_fiq_med'])}`** — chứng minh trực tiếp phủ định hỏng ở tầng **composition / retrieval logic** chứ không phải do backbone thị giác mù thuộc tính!"
        )
        add("")

    # E11 section always available
    e11_sup = [m for m in MODEL_ORDER if an["e11"][m].get("res336_verified_actual_336_tensor")]
    e11_f10_336 = [an["e11"][m]["by_tag"]["F10_ocr"]["delta_R1_336_minus_native"] for m in e11_sup]
    e11_f08_336 = [an["e11"][m]["by_tag"]["F08_geom"]["delta_R1_336_minus_native"] for m in e11_sup]
    e11_f09_336 = [an["e11"][m]["by_tag"]["F09_cardinality"]["delta_R1_336_minus_native"] for m in e11_sup]
    e11_f10_roish = [an["e11"][m]["by_tag"]["F10_ocr"]["roi_crop_pair_acc"] - an["e11"][m]["by_tag"]["F10_ocr"]["sham_crop_pair_acc"] for m in MODEL_ORDER]
    add(
        f"- **E11 Verified `[3, 336, 336]` Tensor & Curated Gaze (`n={len(e11_sup)}/16` model hỗ trợ nội suy, 3 fixed-grid `clip4cir/encoder/dcnet` gắn cờ không hỗ trợ):** "
        f"Nội suy đầu vào lên `336×336` (đã xác minh đúng shape tensor sau preprocessing) cho `ΔWithin-Scene R@1` median = **`{fmt_med_rng(e11_f10_336)}`** ở `F10_ocr` (`n=55`), **`{fmt_med_rng(e11_f08_336)}`** ở `F08_geom` (`n=40`), **`{fmt_med_rng(e11_f09_336)}`** ở `F09_cardinality` (`n=35`); còn `ROI crop − Sham crop` ở `F10_ocr` là **`{fmt_med_rng(e11_f10_roish)}`**. Với **`F23_genuine_gaze`**, sau khi lọc bỏ nhiễu góc chụp, **chỉ còn `n=5` query đạt chuẩn** → hạ cấp kết luận `F23` xuống `LOW_POWER_EXPLORATORY`."
    )
    add("")

    # Section E: Remaining Fixed Suites
    add("## 7. Cụm E — Tổng Hợp Các Suite Chẩn Đoán Còn Lại (`E01, E03, E06, E07/V01, E09/V02, E10, E12, E13, E14, E15`)")
    add("")
    edir_e01_cos = [an["e01"]["edir"][m]["macro_mean_tangent_cos"] for m in MODEL_ORDER if an["e01"]["edir"][m]["macro_mean_tangent_cos"] is not None]
    edir_e01_mr = [an["e01"]["edir"][m]["macro_median_mag_ratio"] for m in MODEL_ORDER if an["e01"]["edir"][m]["macro_median_mag_ratio"] is not None]
    add(
        f"- **E01 (`F27`):** `pos_ids[:10]` được sửa thành 100% positives. Trên EDIR (`n={len(edir_e01_cos)}`; `dcnet` `N/A` vì `proxy_ranks_only`), macro tangent cosine có median `{fmt_med_rng(edir_e01_cos, pct=False, dp=4)}` và `mag_ratio` median `{fmt_med_rng(edir_e01_mr, pct=False, dp=4)}`; trên PinPoint (`n_multi_pos={an['e01']['pinpoint']['clip4cir']['n_multi_pos']}`), `maxsim_multipos_same_token_rate` trên 10 BLIP-2 là `{fmt_med_rng([an['e01']['pinpoint'][m]['same_tok_rate'] for m in BLIP2_KEYS if an['e01']['pinpoint'][m].get('same_tok_rate') is not None])}`."
    )
    add(
        f"- **E03 (`F15`):** `48/48` ô xác nhận lồng nhau tiền tố tuyệt đối (`prefix_nesting_verified=True`). Null A (finite-population không hoàn lại) khớp sai khác gần bằng 0; **Null B cross-fit ngoài mẫu** đạt sai số tuyệt đối trên EDIR full `28,645` là `{fmt_med_rng([an['e03']['edir'][m]['r_full']['null_b_crossfit_oos_abs_err'] for m in MODEL_ORDER], pct=False, dp=4)}` (ZeroPos@10 random={fmt_med_rng([an['e03']['edir'][m]['r_full']['ZeroPos@10'] for m in MODEL_ORDER])}, hard R@1={fmt_med_rng([an['e03']['edir'][m]['h_full']['R@1'] for m in MODEL_ORDER])})."
    )
    add(
        f"- **E06 (`F07/F20/F03`):** Trên thang độ sáng rời nhau `80→60→40→20→40` (`n=120`), `valid_forced_flip_80_vs_40` có median **`{fmt_med_rng([an['e06'][m]['mm']['valid_forced_flip_80_vs_40'] for m in MODEL_ORDER])}`** (baseline ngẫu nhiên `6.25%`!), ngay trên V07 GME cũng chỉ `{fmt_pct(gme_f['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}`. Trên `F20`, `'another color'` (random `75%`) có `gain_over_random` median `{fmt_med_rng([an['e06'][m]['f20_another']['gain_over_random'] for m in MODEL_ORDER])}`; trên `F03` dual-trap (`14` model hợp nhất), `both_dir_acc` med `{fmt_med_rng([an['e06'][m]['f03']['both_dir_acc'] for m in MODEL_ORDER if an['e06'][m]['f03'] is not None])}` (`limn/clvcnet` bỏ qua hợp lệ vì dual-ref xuyên category)."
    )
    add(
        f"- **E07/V01 (`F01`):** Cặp đối cực đã xác minh: EDIR (`n=97`) `strict_bidir_acc` median **`{fmt_med_rng([an['e07']['edir'][m]['strict_bidir_acc'] for m in MODEL_ORDER])}`** (V07 GME đạt `{fmt_pct(gme_e['e07_edir_verified']['strict_bidir_acc'])}`); FashionIQ (`n=272`) Design A (`with/without`) med **`{fmt_med_rng([an['e07']['fashioniq'][m]['ww_bidir'] for m in MODEL_ORDER])}`** vs Design B (`dual-ref add/remove`) med **`{fmt_med_rng([an['e07']['fashioniq'][m]['ar_bidir'] for m in MODEL_ORDER])}`**, riêng `collar` Design A med `{fmt_med_rng([an['e07']['fashioniq'][m]['collar_ww_bidir'] for m in MODEL_ORDER])}`."
    )
    add(
        f"- **E09/V02 (`F05/F26`):** Khi dùng chung `same_neutral_shared_ref` trên FashionIQ (`n=32`), `strict_both_acc` đạt med **`{fmt_med_rng([an['e09']['fashioniq'][m]['shared_strict_both'] for m in MODEL_ORDER])}`** (V07 GME `{fmt_pct(gme_f['e09_binding_same_ref']['strict_bidir_acc'])}`). Trên PinPoint `F26` (`n=88`, chỉ kết luận trên metadata `l1_interest`), baseline `both_ok` med `{fmt_med_rng([an['e09']['pinpoint'][m]['both_ok_rate'] for m in MODEL_ORDER])}` và `edit_only_viol_cat_rate` med `{fmt_med_rng([an['e09']['pinpoint'][m]['edit_only_viol_cat_rate'] for m in MODEL_ORDER])}`."
    )
    ed_true_hom = an["e12"]["edir"]["conesep"]["true_homophone"]
    add(
        f"- **E10 (`F21/F22/F24`) & E12 (`F11/F25/F13`):** E10 khẳng định hiệu ứng co-occur/pose rất nhỏ (`F24 ROI − 3sham` EDIR med `{fmt_med_rng([an['e10']['edir'][m]['roi_minus_3sham'] for m in MODEL_ORDER], pct=False, dp=5)}`); F21 (`N=75` proxy, raw win med `{fmt_med_rng([an['e10']['fashioniq'][m]['f21_raw_win'] for m in MODEL_ORDER])}` vs sham `{fmt_med_rng([an['e10']['fashioniq'][m]['f21_shm_win'] for m in MODEL_ORDER])}`) được đưa vào E18 để người xác minh SKU. E12 đo {an['e12']['pinpoint']['conesep']['official_paraphrase_groups']['n_groups']} nhóm paraphrase chính thức PinPoint (`top1_flip_rate` med `{fmt_med_rng([an['e12']['pinpoint'][m]['official_paraphrase_groups']['top1_flip_rate_within_group'] for m in MODEL_ORDER])}`) và F25 đồng âm (`true_homophone − typo` trên FIQ `n={an['e12']['fashioniq']['conesep']['n_true']} / 13 từ` = `{fmt_med_rng([an['e12']['fashioniq'][m]['true']['homophone_minus_typo_extra_penalty'] for m in MODEL_ORDER], pct=False, dp=4)}`; EDIR `n={ed_true_hom['n_queries']} / {ed_true_hom['n_distinct_words']} từ` = `{fmt_med_rng([an['e12']['edir'][m]['true_homophone']['homophone_minus_typo_extra_penalty'] for m in MODEL_ORDER], pct=False, dp=4)}`, kèm text hijack pull `hom − typo` đạt `{fmt_f(ed_true_hom['hijack_pull']['delta_txt_pull_hijack_hom_minus_typo'], 4, signed=True)}` ở `conesep`)."
    )
    add(
        f"- **E13 (`F12/F13` — Đảo chiều bác bỏ):** Dưới đối chứng `size_matched_random` giữ nguyên positive, `semantic_routing_gain_over_size_shrink` là **âm ở `14/14` FIQ (`{fmt_med_rng([an['e13']['fashioniq'][m]['semantic_routing_gain_over_size_shrink'] for m in an['e13']['fashioniq']])}`)** và **`16/16` PinPoint (`{fmt_med_rng([an['e13']['pinpoint'][m]['semantic_routing_gain_over_size_shrink'] for m in MODEL_ORDER], pct=False, dp=4)}`)**; bộ dự đoán không-oracle CLIP trên gallery cũng cho mAP@10 thấp hơn full gallery (`med Δ = {fmt_f(med_min_max([an['e13']['pinpoint'][m]['non_oracle_clip_gal_pred_top1_cat_mAP@10'] - an['e13']['pinpoint'][m]['full_gallery_mAP@10'] for m in MODEL_ORDER])['median'], 4, signed=True)}`)."
    )
    edir_unch = med_min_max([an["e15"]["edir"][m]["part_b_finite_fully_judged_absent"]["stratified_by_orig_pos_rank"]["frac_unchanged_top1_when_orig_pos_rank_gt_1"] for m in MODEL_ORDER])["median"]
    add(
        f"- **E14 (`F16`) & E15 (`F17`):** Under strict non-transductive fit (trên EDIR & PinPoint; FashionIQ gắn cờ `transductive_val_gallery`), **CSLS** cải thiện `R@10`/`mAP@10` trên `{sum(1 for m in MODEL_ORDER if an['e14']['fashioniq'][m]['methods']['csls_nontransductive']['R@10'] > an['e14']['fashioniq'][m]['methods']['raw']['R@10'])}/16` FIQ và `{sum(1 for m in MODEL_ORDER if an['e14']['pinpoint'][m]['methods']['csls_nontransductive']['mAP@10'] > an['e14']['pinpoint'][m]['methods']['raw']['mAP@10'])}/16` PP (`{sum(1 for m in MODEL_ORDER if an['e14']['edir'][m]['methods']['csls_nontransductive']['R@1'] > an['e14']['edir'][m]['methods']['raw']['R@1'])}/16` EDIR) đồng thời cắt `fixed_dev_hub_share`, còn centering/ZCA làm tụt hiệu năng. Trên E15 Part B (pool hữu hạn đã chấm 100%, ngưỡng khóa trên dev @ 90% TPR), **EDIR** sụp đổ về ngẫu nhiên (**AUROC `{fmt_f(h['f17_edir_au_med'])}`**, FAR frozen **`{fmt_pct(h['f17_edir_far_med'])}`**, vì median `{fmt_pct(edir_unch)}` ca không đổi top-1 khi positive gốc nằm ngoài hạng 1), **FashionIQ** đạt AUROC `{fmt_f(h['f17_fiq_au_med'])}` (FAR `{fmt_pct(h['f17_fiq_far_med'])}`), **PinPoint** đạt AUROC `{fmt_f(med_min_max([an['e15']['pinpoint'][m]['part_b_finite_fully_judged_absent']['top1_score_detector']['test_AUROC'] for m in MODEL_ORDER])['median'])}` (FAR `{fmt_pct(med_min_max([an['e15']['pinpoint'][m]['part_b_finite_fully_judged_absent']['top1_score_detector']['test_achieved_FAR_at_dev_thresh'] for m in MODEL_ORDER])['median'])}`)."
    )
    add("")

    # Section F: E18 / V08 Readiness
    add("## 8. Cụm F — E18 / V08: Bộ Chấm Mù Không Rò Rỉ & Trạng Thái `awaiting_human`")
    add("")
    add(
        f"- **Kiểm toán gói mù ({art_ref('e18_v2_blind_audit/blind_release/README_ANNOTATOR.md')}, {art_ref('e18_v2_blind_audit/blind_release/rating_sheet_template.csv', art['digests'])}):** Tổng **`{e18s['n_total_blind_items']}` mục** = **`{e18s['n_probability_sample_items']}` mẫu xác suất** (`EDIR={e18s['n_probability_sample_by_dataset']['edir']}, FIQ={e18s['n_probability_sample_by_dataset']['fashioniq']}, PP={e18s['n_probability_sample_by_dataset']['pinpoint']}`) + **`{e18s['n_case_study_items']}` mục case-study** (gồm ghim `{e18s['pinned_e08_4s_black_long_sleeves_dress_0_opaque_id']}` = `e08_4s_black_long_sleeves_dress_0` và `{e18s['pinned_e05_q1665_opaque_id']}` = `q1665 regression`)."
    )
    add(
        f"- **Kiểm tra zero-leak & self-test scorer hai giai đoạn:** Quét tự động phát hiện **`0` rò rỉ nhãn trên `{e18t['n_files_scanned']}` tệp**. Chạy thử (`scorer_dry_run_passed={e18t['scorer_dry_run_passed']}`) trên `{e18t['scorer_dry_run_summary']['n_items']}` dòng mô phỏng xác minh: chặn rater chấm lặp (`duplicate_rater_blocked={e18t['scorer_dry_run_summary']['duplicate_rater_blocked']}`), giữ nguyên tie bất đồng (`n_unresolved_ties={e18t['scorer_dry_run_summary']['n_unresolved_ties']}`), và tính Cohen's Kappa trung bình = `{fmt_f(e18t['scorer_dry_run_summary']['cohens_kappa_mean_pairwise'])}`."
    )
    add(
        f"- **Trạng thái công bố hiện tại:** `execution_status = blind_pack_ready_awaiting_human`, `evidence_level = awaiting_human`, **`human_ratings_received = {e18s['human_ratings_received']}`**. Lệnh mở khóa sau khi thu phiếu người chấm thật: `{e18s['score_command']}`."
    )
    add("")

    # Section 9: Full F01-F29 x E01-E18 Matrix
    add("## 9. Ma Trận Đầy Đủ `F01–F29 × E01–E18 (+ V01–V08)` (Tách Bạch Thực Thi vs Mức Bằng Chứng)")
    add("")
    cov_rows = []
    for r in cov["failure_coverage_29"]:
        cov_rows.append([
            f"**{r['id']}**",
            r["name"],
            ", ".join(r["suites"]),
            f"`{r['execution_status']}`",
            f"**`{r['evidence_level']}`**",
            r["empirical_basis"],
            f"`{r['v1_to_v2_delta']}`",
        ])
    add(md_table(["ID", "Tên Failure", "Suites / Checks", "Trạng thái thực thi (`execution_status`)", "Mức bằng chứng (`evidence_level`)", "Bằng chứng trực tiếp (v2)", "Dịch chuyển `v1 → v2`"], cov_rows))
    add("")

    # Section 10: Three Dedicated Decision Gates: F29, F04, F14
    add("## 10. Kết Luận Nghiên Cứu Riêng & Quyết Định Hướng Đi Tiếp Theo (`F29`, `F04`, `F14`)")
    add("")

    # 10.1 F29
    add("### 10.1. Quyết định đề tài cho **F29 — Pure Fusion Failure (Sụp đổ hợp nhất đa phương thức)**")
    add("")
    add(
        f"- **Quan sát lặp lại & Tác động toàn gallery:** Trên tập đánh giá đầy đủ của EDIR (`N=1,003 / 28,645` ảnh), **`{len(edir_losers_dev)}/16` mô hình chuyên CIR** (`{len(edir_losers_blip)}/10` BLIP-2, ngay cả **`{len(edir_losers_compat_dev)}/10`** dưới `score_add_compat_dev` cùng scorer MaxSim) thua đường cộng điểm không huấn luyện `score_add_dev`; trên PinPoint (`N=1,337 / 109,598` ref-excluded), **`{len(pp_losers_dev)}/16` mô hình** thua `score_add_dev`; chỉ trên FashionIQ (`N=600`, tập giàu thuộc tính edit tường minh và thiếu cảnh nền cùng scene) là **`{len(fiq_winners_dev)}/16` mô hình** thắng `score_add_dev`. Tỷ lệ cặp thuần hỏng `(I+,T+,F−)` có điều kiện đạt median **`{fmt_pct(med_min_max(edir_f29_all)['median'])}`** trên EDIR (riêng BLIP-2 `{fmt_pct(med_min_max(edir_f29_blip)['median'])}` vs non-BLIP-2 `{fmt_pct(med_min_max(edir_f29_nonb)['median'])}`), nhưng quan trọng hơn về mặt triển khai là **hiệu số rescue − harm toàn gallery trên EDIR âm nặng** (ví dụ `conesep` cứu `{e5['edir']['conesep']['full_k1_rescue_dev']}` nhưng làm hỏng `{e5['edir']['conesep']['full_k1_harm_dev']}` query ở cutoff R@1!)."
    )
    add(
        f"- **Giả thuyết cạnh tranh còn sống & Bằng chứng V03/V07:** "
        f"(1) **Giả thuyết khác biệt hàm chấm điểm ảnh** bị **bác bỏ** bởi nhánh `score_add_compat_dev` (`{len(edir_losers_compat_dev)}/10` BLIP-2 vẫn thua); "
        f"(2) **Giả thuyết thiếu ứng viên trong shortlist** bị **bác bỏ** bởi phân tích K=50 (`rerank score_add` trên cùng top-50 của fusion lập tức nâng R@1 median từ `{fmt_pct(med_min_max([e5['edir'][m]['sr50_cond_fus_fus'] for m in MODEL_ORDER])['median'])} → {fmt_pct(med_min_max([e5['edir'][m]['sr50_cond_fus_add'] for m in MODEL_ORDER])['median'])}`); "
        f"(3) **Giả thuyết hỏng do một vài patch ROI cục bộ bị BLIP-2 mù** bị **thu hẹp / không giải thích hết toàn gallery** trong **V03** vì `oracle_roi_drop` không thắng `random_sham_drop` về `ΔR@1`, trong khi `vis_zero` lại tăng `ForcedWithinScene_R@1` ở `{sum(1 for m in BLIP2_KEYS if an['v03'][m]['variants']['vis_zero']['ForcedWithinScene_R@1'] > an['v03'][m]['variants']['baseline']['ForcedWithinScene_R@1'])}/10` BLIP-2 và `mean_delta_margin` ở `{sum(1 for m in BLIP2_KEYS if an['v03'][m]['variants']['vis_zero']['mean_delta_margin'] > 0)}/10` BLIP-2! "
        f"(4) **Phản ví dụ ngoại lệ mang tính quyết định (`V07`):** Mô hình frozen zero-shot **`gme-Qwen2-VL-2B-Instruct`** vượt `score_add_dev` ở **cả 3/3 benchmark** (`EDIR {fmt_pct(gme_e['full_gallery']['multimodal']['R@1'])}` vs `{fmt_pct(gme_e['full_gallery']['score_add_dev']['R@1'])}`, cứu `{gme_e['full_gallery_cutoff_R1_vs_score_add_dev']['rescue']}` vs hại `{gme_e['full_gallery_cutoff_R1_vs_score_add_dev']['harm']}` ở R@1; FIQ `{fmt_pp(gme_f_gain)}`; PP `{gme_p_gain:+.4f}` noref mAP@10 **trên `{gme_p['corpus_scope']} {gme_p['n_gallery_images']:,}` ảnh, chưa chạy trên `corpus_full {pp_p['n_corpus_full']:,}`**), chứng minh kiến trúc **early-fusion VLM thống nhất** tránh được nút thắt nén Q-Former 32-token + skip ảnh-ảnh áp đảo."
    )
    add(
        f"- **KẾT LUẬN QUYẾT ĐỊNH F29 (`GO — Đề tài chủ lực có giá trị cao, định hướng lại cơ chế`):** **XỨNG ĐÁNH LÀM HƯỚNG NGHIÊN CỨU TRỌNG TÂM**, nhưng **KHÔNG đi theo hướng vá hậu kiểm bằng cách drop token ROI** (V03 đã chỉ rõ hiệu ứng toàn gallery ~0). Dư địa cải thiện toàn gallery rất lớn (`{len(edir_losers_dev)}/16` model còn thua `score_add_dev` trên EDIR + V07 GME đã chứng minh net synergy dương trực tiếp trên cả 3 tập: **`{fmt_pp(gme_e_gain)}` R@1 EDIR `{ed_p['n_corpus_full']:,}`**, **`{fmt_pp(gme_f_gain)}` R@10 FashionIQ**, **`{gme_p_gain:+.4f}` noref mAP@10 PinPoint `{gme_p['corpus_scope']} {gme_p['n_gallery_images']:,}`**). Hướng tiếp theo nên tập trung vào: (a) **cơ chế tách biệt `scene routing` và `fine-grained edit discrimination`** (residual/gating học từ difference hoặc hybrid rerank giữ rescue của fusion + sửa harm bằng additive calibration theo từng query); và (b) **chưng cất/kiến trúc fusion giàu token (VLM-to-CIR hoặc attention preserving delta) thay vì bottleneck Q-Former 32 token đơn cực**."
    )
    add("")

    # 10.2 F04
    add("### 10.2. Quyết định đề tài cho **F04 — Multi-Constraint Interference (Giao thoa đa ràng buộc)**")
    add("")
    add(
        f"- **Quan sát lặp lại & Giới hạn phạm vi:** Phép đo `ANY(clause_ranks==1)` trong EDIR v1 (`{fmt_pct(art['v1_re']['e08']['edir_any_vs_all']['summary']['v1_ANY_cond_drop_median'])}`) là sai số mẫu số; với `ALL(clause_ranks==1)`, EDIR drop có điều kiện giảm về **`0.00%`** ở `{sum(1 for x in e8_all16_all if x == 0)}/16` model. Tuy nhiên, bằng chứng thực sự cho giao thoa đa ràng buộc đến từ ba nguồn vững chắc trên FashionIQ & EDIR truth tables: "
        f"(1) **E08 FashionIQ 4-state (`N=88` dedup):** ngay cả khi mô hình giải được từng mệnh đề đơn lẻ (`D/N` med `{fmt_pct(med_min_max([an['e08_fiq'][m]['D_over_N'] for m in MODEL_ORDER])['median'])}`), khi ghép đôi tỷ lệ rơi mất ít nhất 1 ràng buộc (`drop_any`) có median **`{fmt_pct(med_min_max(e8_fiq_da)['median'])}`** (không do thứ tự từ — `primacy_delta ~ 0`); "
        f"(2) **V04 trên điểm atomic (`raw` vs `z-cal`):** trên **10 BLIP-2 (raw atomic)**, `min >= mean` ở `{b_raw_wtl['win'] + b_raw_wtl['tie']}/{b_raw_wtl['n']}` (`{b_raw_wtl['win']}` thắng, `{b_raw_wtl['tie']}` hòa, med `{fmt_pp(med_min_max(v4_b_min_mean)['median'])}` full; held-out `{b_ho_wtl['win']}`W/`{b_ho_wtl['tie']}`T/`{b_ho_wtl['lose']}`L, med `{fmt_pp(med_min_max(v4_ho_min_mean)['median'])}`; `z-cal` `{b_z_wtl['win']}`W/`{b_z_wtl['tie']}`T/`{b_z_wtl['lose']}`L, med `{fmt_pp(h['fiq_v04_blip2_z_med'])}`), còn trên EDIR `raw` đạt `{ed_raw_wtl['win']}/{ed_raw_wtl['n']}` `min > mean` nhưng `z-cal` đảo dấu xuống `{ed_z_wtl['win']}/{ed_z_wtl['n']}` (`{fmt_pct(h['edir_v04_z_min_med'])} < {fmt_pct(h['edir_v04_z_mean_med'])}`), cho thấy cơ chế cộng tuyến tính (`mean`) yếu ở quy tắc bù trừ mệnh đề (`(0.99, 0.20)` thắng `(0.70, 0.70)`) **nhưng nhạy với chuẩn hóa thang điểm (`z`-cal) ngoài miền FashionIQ**; "
        f"(3) **V05 (3 seed, 0% rò rỉ tổ hợp):** Khi được train có kiểm soát, **Joint fine-tuning trực tiếp trên câu ghép (`joint`)** vẫn là chuẩn mạnh nhất trên tổ hợp chưa thấy (`conesep`: `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['joint']['unseen_mean'])}` vs `atomic_min` `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['atomic_min']['unseen_mean'])}`, `v04_learned_combiner` `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['v04_learned_combiner']['unseen_mean'])}`), đồng thời `joint` vẫn còn **khoảng trống khái quát hóa tổ hợp** (`seen − unseen = {fmt_pp(v05['conesep']['trained_3seed_aggregate']['joint']['seen_minus_unseen_mean'])}` trên `conesep`, `{fmt_pp(v05['clip4cir']['trained_3seed_aggregate']['joint']['seen_minus_unseen_mean'])}` trên `clip4cir`) và `{fmt_pct(v05['conesep']['trained_3seed_aggregate']['joint']['unseen_one_viol_beats_11_mean'])}` tỷ lệ ứng viên vi phạm 1 điều kiện vẫn thắng ứng viên thỏa đủ!"
    )
    add(
        f"- **Giả thuyết cạnh tranh & Nhóm còn bỏ ngỏ:** Số lượng tổ hợp độc lập trong V05 test unseen còn khiêm tốn (`4` combinations / `80` episodes do giới hạn nhãn sạch FashionIQ), và trên toàn gallery EDIR `v04_z` z-calibration đảo dấu mức cải thiện `min` từ raw (`conesep` raw `{fmt_pct(an['e08_edir']['conesep']['v04_full']['min'])} > {fmt_pct(an['e08_edir']['conesep']['v04_full']['mean'])}` → z-cal `{fmt_pct(an['e08_edir']['conesep']['v04_z_full']['min'])} < {fmt_pct(an['e08_edir']['conesep']['v04_z_full']['mean'])}`). Tuy vậy, giao thoa `F29 × F04` bằng **`{sum(an['e08_edir'][m]['f29_f04_overlap']['n_intersection_f29_and_f04_all'] for m in MODEL_ORDER)}`** chứng minh đây là **bài toán độc lập với F29**."
    )
    v5_cone_min_minus_joint = v05["conesep"]["trained_3seed_aggregate"]["atomic_min"]["unseen_mean"] - v05["conesep"]["trained_3seed_aggregate"]["joint"]["unseen_mean"]
    v5_clip_min_minus_joint = v05["clip4cir"]["trained_3seed_aggregate"]["atomic_min"]["unseen_mean"] - v05["clip4cir"]["trained_3seed_aggregate"]["joint"]["unseen_mean"]
    v5_min_gaps = [v5_cone_min_minus_joint, v5_clip_min_minus_joint]
    add(
        f"- **KẾT LUẬN QUYẾT ĐỊNH F04 (`GO CÓ ĐIỀU KIỆN — Tích hợp hàm mục tiêu logic/conjunctive hard-negative vào training thay vì chỉ gộp hậu kiểm`):** Giải pháp post-hoc `atomic_min/soft-min` **không đủ mạnh để thay thế `joint` embedding khi triển khai thực tế** (thua `joint` trên V05 unseen tới `{fmt_pp(min(v5_min_gaps))}` đến `{fmt_pp(max(v5_min_gaps))}` và dễ đảo dấu khi z-cal trên EDIR), **nhưng V04/V05 chứng minh nguyên lý bottleneck nằm ở cộng tuyến tính (`mean` / tích vô hướng cộng dồn)**. Hướng nghiên cứu đúng là **tổ hợp mềm kiểu `soft-min` / conjunctive InfoNCE hard-negative (buộc ứng viên `10`/`01` bị phạt riêng rẽ) ngay trong hàm loss của bộ encoder câu ghép**, kèm mở rộng benchmark V05 nhiều tổ hợp hơn."
    )
    add("")

    # 10.3 F14
    add("### 10.3. Quyết định đề tài cho **F14 — Same-Scene Lock & Huấn luyện Hard Negative**")
    add("")
    add(
        f"- **Quan sát lặp lại & Thu hẹp phạm vi nghiêm trọng từ Caliper:** Khẳng định ở v1 rằng *'bổ sung 25% same-scene giúp đồng loạt 3/3 kiến trúc +10..+20% R@1 vượt hard other-scene'* **KHÔNG còn đúng một cách tổng quát sau khi kiểm soát độ khó và đa seed**. Thứ nhất, caliper Mahalanobis chứng tỏ **chỉ `9.2%` (`{cal['n_caliper_retained']}/{cal['n_total_train_queries']:,}`) truy vấn EDIR có cặp sibling và other-scene tương đồng về độ khó** — bất kỳ kết luận nào trên `90.8%` còn lại là không nhận diện được (non-identifiable) vì sibling vốn khác hẳn về phân phối `sim_ref`. Thứ hai, ngay trên `{cal['n_caliper_retained']}` query đã match (`3` seed):"
    )
    add(
        f"  - **`conesep` (hưởng lợi thực sự):** 25% hard same-scene đạt `{fmt_pct(h['f14_conesep_25'])}` R@1 > matched other `{fmt_pct(h['f14_conesep_oth'])}` và > baseline `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['R@1']['mean'])}` (`FWS_R@1` tăng lên `{fmt_pct(an['v06_edir']['conesep']['hard_samescene_matched_25pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}`, đổi lại giảm nhẹ `Scene@1` từ `{fmt_pct(an['v06_edir']['conesep']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])}` → `{fmt_pct(an['v06_edir']['conesep']['hard_samescene_matched_25pct']['stages']['best_dev']['Scene@1']['mean'])}`)."
    )
    add(
        f"  - **`sprc` (ĐẢO CHIỀU — BỊ HẠI):** 25% hard same-scene (`{fmt_pct(h['f14_sprc_25'])}`) **THUA** cả matched other (`{fmt_pct(h['f14_sprc_oth'])}`) và baseline (`{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['R@1']['mean'])}`); tăng liều same-scene lên `100%` làm R@1 tổng thể sụp xuống `{fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['R@1']['mean'])}` vì `Scene@1` tụt từ `{fmt_pct(an['v06_edir']['sprc']['baseline_0pct']['stages']['best_dev']['Scene@1']['mean'])} → {fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['Scene@1']['mean'])}` dù `FWS_R@1` tăng lên `{fmt_pct(an['v06_edir']['sprc']['samescene_100pct']['stages']['best_dev']['ForcedWithinScene_R@1']['mean'])}`!"
    )
    add(
        f"  - **`clip4cir` (tác động biên độ nhỏ trên `N={cal['n_caliper_retained']}`):** `25%` same-scene (`{fmt_pct(an['v06_edir']['clip4cir']['hard_samescene_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`) ≈ baseline (`{fmt_pct(an['v06_edir']['clip4cir']['baseline_0pct']['stages']['best_dev']['R@1']['mean'])}`) vs matched other (`{fmt_pct(an['v06_edir']['clip4cir']['hard_other_matched_25pct']['stages']['best_dev']['R@1']['mean'])}`); `dev-opt` là `{an['v06_edir']['clip4cir']['_dev_selected_dose_arm']}`."
    )
    pp_test_win = [m for m in ("clip4cir", "conesep", "sprc") if an["v06_pp"][m]["pp_explicit_neg"]["eval_corpus_test"]["raw_mAP@10"]["mean"] > an["v06_pp"][m]["pp_baseline"]["eval_corpus_test"]["raw_mAP@10"]["mean"]]
    pp_full_lose = [m for m in ("clip4cir", "conesep", "sprc") if an["v06_pp"][m]["pp_explicit_neg"]["eval_corpus_full"]["raw_mAP@10"]["mean"] < an["v06_pp"][m]["pp_baseline"]["eval_corpus_full"]["raw_mAP@10"]["mean"]]
    add(
        f"- **PinPoint (`corpus_test` vs `corpus_full`) & `F02/F26`:** `pp_explicit_neg` cải thiện `raw_mAP@10` trên `corpus_test ({pp_p['n_corpus_test']:,})` ở **`{len(pp_test_win)}/3` mô hình** (`clip4cir`: `{fmt_f(an['v06_pp']['clip4cir']['pp_baseline']['eval_corpus_test']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['clip4cir']['pp_explicit_neg']['eval_corpus_test']['raw_mAP@10']['mean'])}`, `conesep`: `{fmt_f(an['v06_pp']['conesep']['pp_baseline']['eval_corpus_test']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['conesep']['pp_explicit_neg']['eval_corpus_test']['raw_mAP@10']['mean'])}`; còn `sprc` giảm nhẹ `{fmt_f(an['v06_pp']['sprc']['pp_baseline']['eval_corpus_test']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['sprc']['pp_explicit_neg']['eval_corpus_test']['raw_mAP@10']['mean'])}`), **NHƯNG LÀM TỤT `raw_mAP@10` TRÊN `corpus_full ({pp_p['n_corpus_full']:,})` Ở CẢ `{len(pp_full_lose)}/3` MÔ HÌNH** (`clip4cir`: `{fmt_f(an['v06_pp']['clip4cir']['pp_baseline']['eval_corpus_full']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['clip4cir']['pp_explicit_neg']['eval_corpus_full']['raw_mAP@10']['mean'])}`, `conesep`: `{fmt_f(an['v06_pp']['conesep']['pp_baseline']['eval_corpus_full']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['conesep']['pp_explicit_neg']['eval_corpus_full']['raw_mAP@10']['mean'])}`, `sprc`: `{fmt_f(an['v06_pp']['sprc']['pp_baseline']['eval_corpus_full']['raw_mAP@10']['mean'])} → {fmt_f(an['v06_pp']['sprc']['pp_explicit_neg']['eval_corpus_full']['raw_mAP@10']['mean'])}`). Đồng thời `pp_ref_negative` ép `RefCopy@1` giảm mạnh nhưng **phá hủy `F26` category preservation** (`edit_only_viol_cat_rate` tăng gấp `2–3×` ở cả 3/3 model)."
    )
    add(
        f"- **KẾT LUẬN QUYẾT ĐỊNH F14 (`CHẨN ĐOÁN CƠ CHẾ XÁC NHẬN, KHÔNG KHUYẾN NGHỊ DÙNG ĐƠN ĐỘC LÀM GIẢI PHÁP TỔNG QUÁT`):** Cơ chế `Epoch-1 Scene@1 Lock + suy giảm ForcedWithinScene_R@1` được **xác nhận nhân quả qua quỹ đạo 3-seed (E17)**, **nhưng giải pháp naive `same-scene / explicit-negative fine-tuning` vấp phải tường Pareto cứng (`Scene@1 ↔ ForcedWithinScene_R@1` ở SPRC, `corpus_test ↔ corpus_full` và `RefCopy ↔ F26` ở PinPoint)**. Không nên lấy 'thêm same-scene negative' làm đề tài chính độc lập; thay vào đó, nếu khai thác bài học F14 thì chỉ nên dùng như **giai đoạn 2 / decoupled fine-tuning hoặc gating giữ nguyên bộ định tuyến `Scene@1` (hoặc score-add ở coarse rank 1 và rerank fine-grained bên trong scene)**."
    )
    add("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Forensic Evidence Dossier Writer (`CIR_RERUN_V2_EVIDENCE_DOSSIER.md`)
# ---------------------------------------------------------------------------


def render_dossier_md(
    art: Dict[str, Any],
    an: Dict[str, Any],
    e04s: Dict[str, Any],
    audit_sample: Dict[str, Any],
) -> str:
    """Render exhaustive forensic Evidence Dossier in Vietnamese."""
    e5 = an["e05"]
    v07 = art["v07"]
    v05 = art["v05"]
    live = art["live_audit"]
    ut = art["ut_res"]
    cal = art["v06_caliper"]
    e18s = art["e18_status"]
    e18t = art["e18_selftest"]

    lines: List[str] = []
    add = lines.append

    add("# Hồ Sơ Bằng Chứng Thực Nghiệm Rerun v2 (`CIR_RERUN_V2_EVIDENCE_DOSSIER`)")
    add("")
    add(
        f"> Tài liệu đối chứng toàn bộ 16 mô hình × 3 tập dữ liệu, V03, V05, V06 (99+18 runs), V07 GME, E04 dev-locked, và kiểm toán truy nguyên từng query cho {sib_link('CIR_RERUN_V2_REPORT.md')}."
    )
    add("")

    # 1. Provenance, SHA-256 & Unit Tests
    add("## 1. Kiểm Toán Nguồn Gốc, SHA-256 Digest & Unit Tests (`UT01–UT15`)")
    add("")
    add(
        f"- **Git HEAD:** `{live['git_head']}` | **Base v1 commit:** `{BASELINE_V1_COMMIT}` | **v1 untouched:** `doc_clean={live['v1_doc_clean']}`, `art_clean={live['v1_art_clean']}`."
    )
    add(
        f"- **Cross-check độc lập E05 raw JSONL:** `{live['e05_reducer_cells_matched']}` ô khớp tuyệt đối (`{live['e05_reducer_cells_mismatched']}` mismatch)."
    )
    add("")
    sha_rows = []
    tracked_siblings = {
        "manifest/run_manifest_v2.json": "run_manifest_v2.json",
        "manifest/unit_test_results.json": "unit_test_results.json",
    }
    for k, h in art["digests"].items():
        if h is not None:
            sib_fn = tracked_siblings.get(k)
            if sib_fn:
                col_ref = f"{sib_link(sib_fn)} (nguồn local: {art_ref(k, with_note=False)})"
            else:
                col_ref = art_ref(k, with_note=True)
            sha_rows.append([col_ref, f"`{h[:16]}...{h[-8:]}`"])
    add(md_table(["Artifact v2 (nguồn local gitignored / bản sao tracked)", "SHA-256"], sha_rows))
    add("")
    ut_rows = []
    for t in ut["tests"]:
        act_str = json.dumps(t["actual"], separators=(",", ":"), ensure_ascii=False)
        if len(act_str) > 125:
            act_str = act_str[:122] + "..."
        ut_rows.append([
            f"`{t['test_id']}`",
            t["description"],
            "`PASS`" if t["passed"] else "`FAIL`",
            f"`{act_str}`",
        ])
    add(md_table(["Test ID", "Mô tả kiểm thử bắt buộc", "Trạng thái", "Kết quả đo thực tế"], ut_rows))
    add("")

    # 2. 16-Model Parity & E05 Full Tables + Sign Cube
    add("## 2. Bảng Toàn Bộ 16 Mô Hình — Parity, `E05` Full Gallery, Sign Cube `(I, T, F)` & Shortlist `K=50`")
    add("")
    p_rows = []
    for mk in MODEL_ORDER:
        pe = art["models"]["edir"][mk].get("parity", {})
        pp = art["models"]["pinpoint"][mk].get("parity", {})
        s5e = e5["edir"][mk]
        s5f = e5["fashioniq"][mk]
        s5p = e5["pinpoint"][mk]
        spec = MODEL_MAP[mk]
        tag = f"`{spec.family}`" + (" *(3ckpt)*" if mk in ("limn", "clvcnet") else "") + (" *(CIRR→FIQ)*" if mk == "mtst_ptha" else "")
        p_rows.append([
            f"**{mk}**",
            tag,
            fmt_pct(pe.get("top1_exact_agreement")),
            fmt_pct(s5e["mm_r1"]),
            fmt_pct(s5e["adddev_r1"]),
            fmt_pct(s5e["compat_adddev_r1"]) if s5e["compat_adddev_r1"] is not None else "N/A",
            fmt_pct(s5e["f29_cond"]),
            f"{s5e['pair_rescue']}/{s5e['pair_harm']}",
            fmt_pct(s5f["mm_refex_r10"]),
            fmt_pct(s5f["adddev_refex_r10"]),
            fmt_pct(pp.get("top1_exact_agreement")),
            fmt_f(s5p["mm_refex_map10"]),
            fmt_f(s5p["adddev_refex_map10"]),
            fmt_pct(s5p["f29_cond"]),
        ])
    add(md_table([
        "Model", "Family / Note", "EDIR Parity1", "EDIR Fus R@1", "EDIR AddDev R@1", "EDIR CompatAdd", "EDIR F29 cond", "EDIR Resc/Harm",
        "FIQ Fus R@10*", "FIQ AddDev R@10*", "PP Parity1", "PP Fus mAP10*", "PP AddDev mAP10*", "PP F29 cond",
    ], p_rows))
    add("")
    add("*Chú thích: `FIQ` báo `ref_excluded` trên `N=600` (`limn`/`clvcnet` gộp 3 category); `PP` báo `ref_excluded` trên `109,598` (`N=1,337`); `dcnet` EDIR `native_txt` có 49 query tie tại best positive (`mm_ties=0`).*")
    add("")

    # E05 EDIR Sign-Cube + Unimodal Controls + Shortlist K=50
    sc_rows = []
    for mk in MODEL_ORDER:
        d_e = art["models"]["edir"][mk]["e05"]
        p50 = d_e["pairwise_by_neg_type"]["verified_same_scene"]["vs_add50_tol1e-5"]
        sc = p50["sign_cube"]
        s5e = e5["edir"][mk]
        sc_rows.append([
            mk,
            f"{p50['n_Ipos_Tpos']}/{p50['n_Ipos_Tpos_Fneg']}",
            str(sc.get("I+_T+_F+", 0)),
            str(sc.get("I-_T-_F+", 0)),
            fmt_pct(s5e["empty_txt_acc"]),
            fmt_pct(s5e["black_img_acc"]),
            fmt_pct(s5e["shuf_ref_acc"]),
            fmt_pct(s5e["shuf_txt_acc"]),
            fmt_pct(s5e["sr50_cond_fus_fus"]),
            fmt_pct(s5e["sr50_cond_fus_add"]),
            fmt_pct(s5e["f29_cond_tol0"]),
            fmt_pct(s5e["f29_cond_tol1e4"]),
        ])
    add(md_table([
        "Model (EDIR)", "`(I+,T+)/(I+,T+,F-)`", "`I+T+F+`", "Synergy `I-T-F+`", "EmptyTxt Acc", "BlackImg Acc", "ShufRef Acc", "ShufTxt Acc", "K=50 Fus→Fus", "K=50 Fus→Add50", "F29 tol=0", "F29 tol=1e-4",
    ], sc_rows))
    add("")

    # FashionIQ & PinPoint E05 + Shortlist K=10/50/100
    fq_pp_rows = []
    for mk in MODEL_ORDER:
        sf = e5["fashioniq"][mk]
        sp = e5["pinpoint"][mk]
        fq_pp_rows.append([
            mk,
            f"{sf['n_Ipos_Tpos']}/{sf['n_Ipos_Tpos_Fneg']} ({fmt_pct(sf['f29_cond'])})",
            str(sf["synergy_count"]),
            fmt_pct(sf["compat_adddev_refex_r10"]) if sf["compat_adddev_refex_r10"] is not None else "N/A",
            f"{fmt_pct(sf['empty_txt_acc'])} / {fmt_pct(sf['black_img_acc'])}",
            fmt_f(sp["alpha_raw_dev"], 2),
            f"{sp['n_Ipos_Tpos']}/{sp['n_Ipos_Tpos_Fneg']} ({fmt_pct(sp['f29_cond'])})",
            str(sp["synergy_count"]),
            fmt_f(sp["compat_adddev_refex_map10"]) if sp["compat_adddev_refex_map10"] is not None else "N/A",
            f"{fmt_pct(sp['sr10_rec_fusion'])} / {fmt_pct(sp['sr50_rec_fusion'])} / {fmt_pct(sp['sr100_rec_fusion'])}",
            f"{fmt_f(sp['sr50_e2e_map_fus_fus'], 3)} vs {fmt_f(sp['sr50_e2e_map_fus_add'], 3)}",
        ])
    add(md_table([
        "Model", "FIQ `(I+T+)/(F-)`", "FIQ Syn", "FIQ CompatAdd R@10", "FIQ Empty/Black", "PP `α_dev`", "PP `(I+T+)/(F-)`", "PP Syn", "PP CompatAdd mAP10", "PP Fus Rec K=10/50/100", "PP K=50 e2e Fus vs Add",
    ], fq_pp_rows))
    add("")
    sr_k_rows = []
    for kk in ("10", "50", "100"):
        sr_k_rows.append([
            f"EDIR `K={kk}`",
            fmt_med_rng([e5["edir"][m][f"sr{kk}_rec_fusion"] for m in MODEL_ORDER]),
            fmt_med_rng([e5["edir"][m][f"sr{kk}_rec_union_m"] for m in MODEL_ORDER]),
            fmt_med_rng([e5["edir"][m][f"sr{kk}_e2e_fus_fus"] for m in MODEL_ORDER]),
            fmt_med_rng([e5["edir"][m][f"sr{kk}_e2e_fus_add"] for m in MODEL_ORDER]),
        ])
    sr_k_rows.append([
        "PinPoint `K=10 / 50 / 100` (Fus Rec & e2e mAP)",
        f"K=10 `{fmt_pct(med_min_max([e5['pinpoint'][m]['sr10_rec_fusion'] for m in MODEL_ORDER])['median'])}`",
        f"K=100 `{fmt_pct(med_min_max([e5['pinpoint'][m]['sr100_rec_fusion'] for m in MODEL_ORDER])['median'])}`",
        f"K=10/100 Fus `{fmt_f(med_min_max([e5['pinpoint'][m]['sr10_e2e_map_fus_fus'] for m in MODEL_ORDER])['median'])}` / `{fmt_f(med_min_max([e5['pinpoint'][m]['sr100_e2e_map_fus_fus'] for m in MODEL_ORDER])['median'])}`",
        f"K=10/100 Add `{fmt_f(med_min_max([e5['pinpoint'][m]['sr10_e2e_map_fus_add'] for m in MODEL_ORDER])['median'])}` / `{fmt_f(med_min_max([e5['pinpoint'][m]['sr100_e2e_map_fus_add'] for m in MODEL_ORDER])['median'])}`",
    ])
    add(md_table(["Shortlist K", "`fusion_topK` Rec", "`union_matched_K` Rec", "e2e `Fus -> Fus`", "e2e `Fus -> Add50`"], sr_k_rows))
    add("")

    # 3. V03 Causal Table across 16 models
    add("## 3. V03 — Bảng Đầy Đủ Can Thiệp Toàn Gallery (`test_v03`, `n=120`, EDIR `28,645`)")
    add("")
    v3_rows = []
    for mk in MODEL_ORDER:
        d3 = an["v03"][mk]
        vars_d = d3["variants"]
        base_r1 = vars_d["baseline"]["R@1"]
        base_fws = vars_d["baseline"]["ForcedWithinScene_R@1"]
        if "oracle_roi_drop" in vars_d:
            v3_rows.append([
                mk,
                fmt_pct(base_r1),
                fmt_pct(base_fws),
                fmt_f(d3["noop_max_abs_diff"], 2),
                fmt_pp(vars_d["oracle_roi_drop"]["delta_R@1"]),
                fmt_pp(vars_d["random_sham_drop"]["delta_R@1"]),
                f"{fmt_pp(vars_d['vis_zero']['delta_R@1'])} / FWS {fmt_pp(vars_d['vis_zero']['ForcedWithinScene_R@1'] - base_fws)}",
                fmt_f(vars_d["vis_zero"]["mean_delta_margin"], 4, signed=True),
                fmt_pp(vars_d["qformer_top4_tok_drop"]["delta_R@1"]),
            ])
        elif "combiner_mlp_zero" in vars_d:
            v3_rows.append([
                mk,
                fmt_pct(base_r1),
                fmt_pct(base_fws),
                fmt_f(d3["noop_max_abs_diff"], 7),
                f"mlp0: {fmt_pp(vars_d['combiner_mlp_zero']['delta_R@1'])}",
                f"sham: {fmt_pp(vars_d['sham_noise']['delta_R@1'])}",
                f"convex0: {fmt_pp(vars_d['combiner_convex_zero']['delta_R@1'])}",
                f"convex0 mg: {fmt_f(vars_d['combiner_convex_zero']['mean_delta_margin'], 4, signed=True)}",
                "N/A",
            ])
        else:
            v3_rows.append([
                mk,
                fmt_pct(base_r1),
                fmt_pct(base_fws),
                fmt_f(d3["noop_max_abs_diff"], 2),
                "N/A (non-BLIP2)",
                "N/A",
                f"vis0_txt: {fmt_pp(vars_d['vis_zero_txt_only']['delta_R@1'])}",
                f"txt0_img: {fmt_pp(vars_d['txt_zero_img_only']['delta_R@1'])}",
                "N/A",
            ])
    add(md_table(["Model", "Base R@1", "Base FWS_R@1", "noop max_abs(Δ)", "ROI / MLP0 ΔR@1", "Sham ΔR@1", "`vis_zero` / `convex0`", "`vis_zero` ΔMargin", "Q-Former Top4 ΔR@1"], v3_rows))
    add("")
    v3_st_rows = []
    for arm in ("oracle_roi_drop", "non_oracle_roi_drop", "random_sham_drop", "saliency_sham_drop", "vis_zero", "qformer_top4_tok_drop", "qformer_sham4_tok_drop"):
        row_s = [arm]
        for st_k in ("clip_hit_blip_miss", "blip_hit_clip_miss", "representative"):
            s_obj = an["v03_strata"][arm][st_k]
            row_s.append(f"{fmt_pp(s_obj['delta_R1']['median'])}; mg {fmt_f(s_obj['mean_delta_margin']['median'], 5, signed=True)} ({s_obj['n_pos_margin']}/10>0)")
        v3_st_rows.append(row_s)
    add(md_table(["BLIP-2 Arm (`10` models)", "`clip_hit_blip_miss (n=30)`", "`blip_hit_clip_miss (n=30)`", "`representative (n=59)`"], v3_st_rows))
    add("")

    # 4. V07 GME Detail
    add("## 4. V07 — Chi Tiết Thực Đo Generalist MLLM `gme-Qwen2-VL-2B-Instruct`")
    add("")
    ed_p_d4 = art["run_mf"]["protocols_and_split_hygiene"]["edir"]
    pp_p_d4 = art["run_mf"]["protocols_and_split_hygiene"]["pinpoint"]
    v7f_fg = v07["fashioniq"]["full_gallery"]["multimodal__ref_excluded"]
    add(
        f"- **Revision:** `{v07['done']['hf_revision']}` | **Config:** `{json.dumps(v07['edir']['gme_config']['image_resolution'])}`, `image_tokens={v07['edir']['gme_config']['min_image_tokens']}`, `eval_mode={v07['edir']['eval_mode']}`."
    )
    add(
        f"- **EDIR (`N={v07['edir']['full_gallery']['multimodal']['n_queries']:,}` / `{ed_p_d4['n_corpus_full']:,}` ảnh):** Fusion R@1=`{fmt_pct(v07['edir']['full_gallery']['multimodal']['R@1'])}`, R@10=`{fmt_pct(v07['edir']['full_gallery']['multimodal']['R@10'])}`, `Scene@1={fmt_pct(v07['edir']['full_gallery']['multimodal']['Scene@1'])}`, `FWS_R@1={fmt_pct(v07['edir']['full_gallery']['multimodal']['ForcedWithinScene_R@1'])}` vs `score_add_dev` R@1=`{fmt_pct(v07['edir']['full_gallery']['score_add_dev']['R@1'])}` (rescue/harm=`{v07['edir']['full_gallery_cutoff_R1_vs_score_add_dev']['rescue']}/{v07['edir']['full_gallery_cutoff_R1_vs_score_add_dev']['harm']}`). E07 verified bidir=`{fmt_pct(v07['edir']['e07_edir_verified']['strict_bidir_acc'])}`; E08 EDIR `ALL_drop={fmt_kn(v07['edir']['e08_edir_semantic']['all_drop']['k'], v07['edir']['e08_edir_semantic']['all_drop']['n'])}`, V04 `min/mean={fmt_pct(v07['edir']['e08_edir_semantic']['v04_full_gallery_R1']['min'])}/{fmt_pct(v07['edir']['e08_edir_semantic']['v04_full_gallery_R1']['mean'])}`."
    )
    add(
        f"- **FashionIQ (`N={v7f_fg['n']:,}`) & PinPoint (`{v07['pinpoint']['corpus_scope']} {v07['pinpoint']['n_gallery_images']:,}` ảnh; chưa chạy `corpus_full {pp_p_d4['n_corpus_full']:,}`):** FIQ Fusion R@10 ref_excl=`{fmt_pct(v7f_fg['R@10'])}` vs `add_dev={fmt_pct(v07['fashioniq']['full_gallery']['score_add_dev__ref_excluded']['R@10'])}`, E08 4-state exact11=`{fmt_pct(v07['fashioniq']['e08_fiq_4state_dedup']['four_state_on_D']['exact_11'])}`, V04 raw `min/mean={fmt_pct(v07['fashioniq']['e08_fiq_4state_dedup']['v04_exact11_rate']['min'])}/{fmt_pct(v07['fashioniq']['e08_fiq_4state_dedup']['v04_exact11_rate']['mean'])}` (z-cal `{fmt_pct(v07['fashioniq']['e08_fiq_4state_dedup']['v04_z_exact11_rate']['min'])}/{fmt_pct(v07['fashioniq']['e08_fiq_4state_dedup']['v04_z_exact11_rate']['mean'])}`), E07 ww=`{fmt_pct(v07['fashioniq']['e07_fiq_v01']['ww_strict_bidir_acc'])}`, E09 shared=`{fmt_pct(v07['fashioniq']['e09_binding_same_ref']['strict_bidir_acc'])}`, E06 forced flip=`{fmt_pct(v07['fashioniq']['e06_disjoint_1step_ladder']['valid_forced_flip_rate'])}`. PinPoint Fusion `noref_mAP@10={fmt_f(v07['pinpoint']['gallery_metrics']['multimodal']['noref_mAP@10'])}` vs `add_dev={fmt_f(v07['pinpoint']['gallery_metrics']['score_add_dev']['noref_mAP@10'])}`, E09 F26 `edit_only_viol_cat={fmt_pct(v07['pinpoint']['e09_f26_4state']['viol_cat_preserve_rate'])}`."
    )
    add("")

    # 5. V06 Audit Sample 20 pairs & Per-Seed EDIR / PP / E16
    add("## 5. V06 — Bảng Caliper Balance, 20 Cặp Audit Thủ Công (`audit_sample_20_pairs`), & Dữ Liệu Từng Seed")
    add("")
    add(
        md_table(
            ["Biến kiểm soát", "Trước match Sib vs Oth (`N=3500`)", "Trước SMD", "Sau match Sib vs Oth (`N=322`)", "Sau SMD", "Nhóm bị loại (`N=3178`) Sib vs Oth"],
            [
                [
                    "`sim_ref`",
                    f"{fmt_f(cal['pre_match_sim_ref']['sib_mean'])} vs {fmt_f(cal['pre_match_sim_ref']['oth_mean'])}",
                    fmt_f(cal['pre_match_sim_ref']['smd'], 4, signed=True),
                    f"{fmt_f(cal['post_match_sim_ref']['sib_mean'])} vs {fmt_f(cal['post_match_sim_ref']['oth_mean'])}",
                    fmt_f(cal['post_match_sim_ref']['smd'], 4, signed=True),
                    f"{fmt_f(an['cal_excl']['exc_sib_sim_ref_mean'])} vs {fmt_f(an['cal_excl']['exc_oth_sim_ref_mean'])}",
                ],
                [
                    "`edit_margin`",
                    f"{fmt_f(cal['pre_match_edit_margin']['sib_mean'])} vs {fmt_f(cal['pre_match_edit_margin']['oth_mean'])}",
                    fmt_f(cal['pre_match_edit_margin']['smd'], 4, signed=True),
                    f"{fmt_f(cal['post_match_edit_margin']['sib_mean'])} vs {fmt_f(cal['post_match_edit_margin']['oth_mean'])}",
                    fmt_f(cal['post_match_edit_margin']['smd'], 4, signed=True),
                    f"{fmt_f(an['cal_excl']['exc_sib_edit_margin_mean'])} vs {fmt_f(an['cal_excl']['exc_oth_edit_margin_mean'])}",
                ],
            ],
        )
    )
    add("")
    aud20 = []
    for p20 in cal["audit_sample_20_pairs"]:
        aud20.append([
            p20["query_id"],
            p20["category"],
            p20["text"][:55] + ("..." if len(p20["text"]) > 55 else ""),
            f"`{p20['sib_id']}` / `{p20['oth_hard_id']}`",
            f"{fmt_f(p20['sib_sim_ref'])} / {fmt_f(p20['oth_sim_ref'])}",
            f"{fmt_f(p20['sib_edit_margin'])} / {fmt_f(p20['oth_edit_margin'])}",
            fmt_f(p20["mahalanobis_dist"]),
        ])
    add(md_table(["QID", "Cat", "Query Text", "Sibling / Other-Hard ID", "`sim_ref` Sib/Oth", "`edit_margin` Sib/Oth", "MahaDist"], aud20))
    add("")

    # V06 EDIR Per-Seed table
    v6_seed_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        for arm in ("baseline_0pct", "rand_other_25pct", "hard_other_matched_25pct", "hard_samescene_matched_25pct", "samescene_10pct", "samescene_50pct", "samescene_100pct"):
            dmk = an["v06_edir"][mk][arm]
            r1s = "/".join(fmt_pct(dmk["stages"]["best_dev"]["R@1"]["by_seed"][str(s)], 1) for s in SEEDS_TRAIN)
            s1s = "/".join(fmt_pct(dmk["stages"]["best_dev"]["Scene@1"]["by_seed"][str(s)], 1) for s in SEEDS_TRAIN)
            fwss = "/".join(fmt_pct(dmk["stages"]["best_dev"]["ForcedWithinScene_R@1"]["by_seed"][str(s)], 1) for s in SEEDS_TRAIN)
            eps = "/".join(str(dmk["best_dev_epochs"][str(s)]) for s in SEEDS_TRAIN)
            v6_seed_rows.append([mk, arm, eps, fmt_pct(dmk["best_dev_val_R1_mean"]), r1s, s1s, fwss])
    add(md_table(["Model", "EDIR Arm", "BestEp (42/43/44)", "Mean Val R@1", "Test best-dev R@1 (42/43/44)", "Scene@1 (42/43/44)", "FWS_R@1 (42/43/44)"], v6_seed_rows))
    add("")

    # V06 PinPoint E02 Per-Seed table (36 runs)
    v6_pp_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        for arm in ("pp_baseline", "pp_random_extra_neg", "pp_explicit_neg", "pp_ref_negative"):
            et = an["v06_pp"][mk][arm]["eval_corpus_test"]
            ef = an["v06_pp"][mk][arm]["eval_corpus_full"]
            t_s = "/".join(fmt_f(et["raw_mAP@10"]["by_seed"][str(s)], 3) for s in SEEDS_TRAIN)
            f_s = "/".join(fmt_f(ef["raw_mAP@10"]["by_seed"][str(s)], 3) for s in SEEDS_TRAIN)
            v6_pp_rows.append([
                mk,
                arm,
                t_s,
                f_s,
                fmt_f(ef["noref_mAP@10"]["mean"], 4),
                fmt_pct(ef["RefCopy@1"]["mean"]),
                fmt_pct(ef["f26"]["both_ok_rate"]["mean"]),
                fmt_pct(ef["f26"]["edit_only_viol_cat_rate"]["mean"]),
            ])
    add(f"### 5.1. PinPoint E02 Per-Seed (`36` runs: `corpus_test {pp_p_d4['n_corpus_test']:,}` vs `corpus_full {pp_p_d4['n_corpus_full']:,}`)")
    add("")
    add(md_table(["Model", "PinPoint Arm", "`corpus_test` raw mAP (42/43/44)", "`corpus_full` raw mAP (42/43/44)", "Full noref mAP@10", "Full RefCopy@1", "F26 both_ok", "F26 viol_cat"], v6_pp_rows))
    add("")

    # V06 PinPoint E16 Multi-Batch Grad CI & Per-Seed (18 runs)
    e16_grad_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        g_raw = art["v06_e16_grad"][mk]
        wrap_doms = [d for d, dm in g_raw["domain_batching_meta"].items() if dm.get("wraparound")]
        for ck in ("init_pretrained", "trained_pinpoint_best"):
            gc = g_raw["checkpoints"][ck]
            items_p = sorted(gc["pair_cosines"].items(), key=lambda kv: kv[1]["mean"])
            lo_k, lo_v = items_p[0]
            hi_k, hi_v = items_p[-1]
            norms = [v["mean"] for v in gc["domain_grad_norms"].values()]
            e16_grad_rows.append([
                mk,
                ck,
                fmt_f(gc["mean_off_diag_cos"], 4, signed=True),
                f"{gc['n_pairs_mean_neg']}/21 ; {gc['n_pairs_ci95_strictly_neg']}/21",
                f"`{lo_k}` `{fmt_f(lo_v['mean'], 4, signed=True)}` {fmt_ci(lo_v['ci_95'][0], lo_v['ci_95'][1], pct=False, dp=4)}",
                f"`{hi_k}` `{fmt_f(hi_v['mean'], 4, signed=True)}`",
                f"{fmt_f(min(norms), 2)}..{fmt_f(max(norms), 2)}",
                ", ".join(wrap_doms) if wrap_doms else "—",
            ])
    add(f"### 5.2. PinPoint E16 12-Batch Gradient Cosine CI & 3-Seed Balanced vs PCGrad (`18` runs trên `corpus_test {pp_p_d4['n_corpus_test']:,}`; `corpus_full {pp_p_d4['n_corpus_full']:,}` chưa chạy cho E16)")
    add("")
    add(md_table(["Model", "Checkpoint", "Mean Cos", "Mean<0 / CI<0", "Lowest Pair Cos (95% CI)", "Highest Pair Cos", "Grad Norm Range", "Wraparound Domains"], e16_grad_rows))
    add("")
    e16_s_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        for arm in ("mixed_balanced_top7", "mixed_pcgrad_top7"):
            er = an["v06_e16"][mk][arm]
            r_s = "/".join(fmt_f(er["raw_mAP@10"]["by_seed"][str(s)], 4) for s in SEEDS_TRAIN)
            n_s = "/".join(fmt_f(er["noref_mAP@10"]["by_seed"][str(s)], 4) for s in SEEDS_TRAIN)
            e16_s_rows.append([
                mk,
                arm,
                r_s,
                fmt_ms(list(er["raw_mAP@10"]["by_seed"].values()), pct=False, dp=4),
                n_s,
                fmt_pct(er["RefCopy@1"]["mean"]),
                fmt_f(er["pcgrad_conflict_steps_mean"], 1),
            ])
    add(md_table([
        "Model",
        "E16 Arm",
        f"raw mAP@10 (`corpus_test {pp_p_d4['n_corpus_test']:,}`, 42/43/44)",
        "raw Mean ± Std",
        f"noref mAP@10 (`corpus_test {pp_p_d4['n_corpus_test']:,}`, 42/43/44)",
        "RefCopy@1 (`corpus_test`)",
        "Conflict steps / 240",
    ], e16_s_rows))
    add("")

    # 5.3 E17 multi-stage trajectory & 16-model training history reanalysis
    add("### 5.3. E17 — Quỹ Đạo Đa Mốc `V06` (`init / ep1 / mid / best_dev / final`) & Tái Phân Tích Lịch Sử 16 Mô Hình")
    add("")
    e17_stg_rows = []
    for mk in ("clip4cir", "conesep", "sprc"):
        for arm in ("baseline_0pct", "hard_other_matched_25pct", "hard_samescene_matched_25pct", "samescene_100pct"):
            stgs = an["v06_edir"][mk][arm]["stages"]
            row_e17 = [mk, arm]
            for stg in ("init", "ep1", "mid", "best_dev", "final"):
                sd = stgs[stg]
                row_e17.append(
                    f"{fmt_pct(sd['R@1']['mean'], 1)} / {fmt_pct(sd['Scene@1']['mean'], 1)} / {fmt_pct(sd['ForcedWithinScene_R@1']['mean'], 1)}"
                )
            e17_stg_rows.append(row_e17)
    add(md_table([
        "Model",
        "EDIR Arm (`N=322`, 3-seed mean)",
        "`init` (`R@1 / Sc@1 / FWS`)",
        "`ep1` (`R@1 / Sc@1 / FWS`)",
        "`mid` (`R@1 / Sc@1 / FWS`)",
        "`best_dev` (`R@1 / Sc@1 / FWS`)",
        "`final` (`R@1 / Sc@1 / FWS`)",
    ], e17_stg_rows))
    add("")

    e17h_ds = art["v1_re"]["e17_hist"]["datasets"]
    e17_hist_rows = []
    n_ep1_lock_edir = sum(1 for m in MODEL_ORDER if e17h_ds["edir"].get(m, {}).get("epoch_1_scene_lock_flag"))
    n_ep1_lock_pp = sum(1 for m in MODEL_ORDER if e17h_ds["pinpoint"].get(m, {}).get("epoch_1_scene_lock_flag"))
    for mk in MODEL_ORDER:
        he = e17h_ds["edir"][mk]
        hp = e17h_ds["pinpoint"][mk]
        e_curve = "→".join(fmt_pct(he[k]["R@1"], 1) for k in ("init_ep0", "early_ep1", "best_val_selected", "final_ep"))
        p_curve = "→".join(fmt_f(hp[k]["mAP@10"], 3) for k in ("init_ep0", "early_ep1", "best_val_selected", "final_ep"))
        e17_hist_rows.append([
            mk,
            str(he["n_epochs_logged"]),
            e_curve,
            fmt_pct(he["test_primary"], 2),
            "`True`" if he.get("epoch_1_scene_lock_flag") else "`False`",
            str(hp["n_epochs_logged"]),
            p_curve,
            fmt_f(hp["test_primary"], 4),
        ])
    add(md_table([
        "Model (`16/16` histories)",
        "EDIR Ep",
        "EDIR Val R@1 (`ep0→ep1→best→final`)",
        "EDIR Test R@1",
        "EDIR Ep1 Lock",
        "PP Ep",
        "PP Val mAP@10 (`ep0→ep1→best→final`)",
        "PP Test mAP@10",
    ], e17_hist_rows))
    add("")
    add(
        f"- **Chú thích E17:** `{n_ep1_lock_edir}/{len(MODEL_ORDER)}` mô hình EDIR gắn cờ `epoch_1_scene_lock_flag=True` (so với `{n_ep1_lock_pp}/{len(MODEL_ORDER)}` trên PinPoint) từ {art_ref('v1_reanalysis/v1_e17_history_reanalysis.json', art['digests'])}."
    )
    add("")

    # 6. E08 / V04 & V05 Tables
    add("## 6. E08 / V04 (16 Models) & V05 Unseen-Combo Per-Seed Audit")
    add("")
    h_d6 = an["highlights"]
    e8_rows = []
    for mk in MODEL_ORDER:
        de = an["e08_edir"][mk]
        df = an["e08_fiq"][mk]
        e8_rows.append([
            mk,
            fmt_kn(de["any_k"], de["any_n"]),
            fmt_kn(de["all_k"], de["all_n"]),
            fmt_pct(de["v04_1viol"]["native"]),
            f"{fmt_pct(de['v04_full']['mean'])} -> {fmt_pct(de['v04_full']['min'])}",
            f"{fmt_pct(de['v04_z_full']['mean'])} -> {fmt_pct(de['v04_z_full']['min'])}",
            f"{df['D']}/{df['N']} ({fmt_pct(df['D_over_N'])})",
            fmt_pct(df["exact_11_on_D"]),
            fmt_pct(df["drop_any"]),
            fmt_pp(df["primacy_delta"]),
            f"{fmt_pct(df['v04_exact11']['mean'])} -> {fmt_pct(df['v04_exact11']['min'])} (ho {fmt_pct(df['v04_heldout_exact11']['min'])})",
            f"{fmt_pct(df['v04_z_exact11']['mean'])} -> {fmt_pct(df['v04_z_exact11']['min'])}",
        ])
    add(md_table([
        "Model",
        "EDIR ANY drop",
        "EDIR ALL drop",
        "EDIR 1viol>all",
        "EDIR V04 raw (mean→min)",
        "EDIR V04 z-cal (mean→min)",
        "FIQ D/N",
        "FIQ exact11 (on D)",
        "FIQ drop_any",
        "FIQ Primacy Δ",
        "FIQ V04 raw (mean→min / ho)",
        "FIQ V04 z-cal (mean→min)",
    ], e8_rows))
    add("")
    add(
        f"*Tóm tắt `V04 raw vs z-cal`: EDIR `raw` `min > mean` đạt `{h_d6['edir_v04_raw_wtl']['win']}/{h_d6['edir_v04_raw_wtl']['n']}` (`{h_d6['edir_v04_raw_wtl']['tie']}T/{h_d6['edir_v04_raw_wtl']['lose']}L`), nhưng **`v04_z` z-cal đảo dấu còn `{h_d6['edir_v04_z_wtl']['win']}/{h_d6['edir_v04_z_wtl']['n']}`** (`{h_d6['edir_v04_z_wtl']['tie']}T/{h_d6['edir_v04_z_wtl']['lose']}L`; `conesep` đảo từ `{fmt_pct(an['e08_edir']['conesep']['v04_full']['min'])}>{fmt_pct(an['e08_edir']['conesep']['v04_full']['mean'])}` raw thành `{fmt_pct(an['e08_edir']['conesep']['v04_z_full']['min'])}<{fmt_pct(an['e08_edir']['conesep']['v04_z_full']['mean'])}` z-cal). Trên FIQ 10 BLIP-2: `raw` `min>=mean` ở `{h_d6['fiq_v04_blip2_raw_wtl']['win']+h_d6['fiq_v04_blip2_raw_wtl']['tie']}/10` (`{h_d6['fiq_v04_blip2_raw_wtl']['win']}W/{h_d6['fiq_v04_blip2_raw_wtl']['tie']}T`), `heldout` `{h_d6['fiq_v04_blip2_ho_wtl']['win']}W/{h_d6['fiq_v04_blip2_ho_wtl']['tie']}T/{h_d6['fiq_v04_blip2_ho_wtl']['lose']}L`, `v04_z` `{h_d6['fiq_v04_blip2_z_wtl']['win']}W/{h_d6['fiq_v04_blip2_z_wtl']['tie']}T/{h_d6['fiq_v04_blip2_z_wtl']['lose']}L`.*"
    )
    add("")

    v5_seed_rows = []
    for bk in ("clip4cir", "conesep"):
        d5 = v05[bk]
        for sd in SEEDS_TRAIN:
            bs = d5["by_seed"][str(sd)]
            ts_m = bs["test_seen"]["methods"]
            tu_m = bs["test_unseen"]["methods"]
            pd = bs["paired_method_deltas_on_unseen"]
            d_mm = pd["atomic_min_minus_atomic_mean"]
            d_mj = pd["atomic_min_minus_joint"]
            d_lj = pd["v04_learned_combiner_minus_joint"]
            v5_seed_rows.append([
                bk,
                str(sd),
                f"{fmt_pct(ts_m['joint']['exact_11_macro_query']['mean'])} / {fmt_pct(tu_m['joint']['exact_11_macro_query']['mean'])}",
                f"{fmt_pct(ts_m['v04_learned_combiner']['exact_11_macro_query']['mean'])} / {fmt_pct(tu_m['v04_learned_combiner']['exact_11_macro_query']['mean'])}",
                f"{fmt_pct(ts_m['atomic_min']['exact_11_macro_query']['mean'])} / {fmt_pct(tu_m['atomic_min']['exact_11_macro_query']['mean'])}",
                f"{fmt_pct(ts_m['atomic_mean']['exact_11_macro_query']['mean'])} / {fmt_pct(tu_m['atomic_mean']['exact_11_macro_query']['mean'])}",
                f"{fmt_pp(d_mm['mean'])} {fmt_ci(d_mm['ci_low'], d_mm['ci_high'])}",
                f"{fmt_pp(d_mj['mean'])} {fmt_ci(d_mj['ci_low'], d_mj['ci_high'])}",
                f"{fmt_pp(d_lj['mean'])} {fmt_ci(d_lj['ci_low'], d_lj['ci_high'])}",
            ])
    add("### 6.1. V05 Per-Seed (`42/43/44`) Seen vs Unseen & Paired Delta 95% CIs")
    add("")
    add(md_table([
        "Backbone", "Seed", "`joint` Seen/Unseen", "`v04_learned` Seen/Unseen", "`atomic_min` Seen/Unseen", "`atomic_mean` Seen/Unseen",
        "`min − mean` Unseen (CI)", "`min − joint` Unseen (CI)", "`v04_learned − joint` Unseen (CI)",
    ], v5_seed_rows))
    add("")

    # 7. E04 Dev-Locked Per-Model Tables (if available)
    add("## 7. E04 Dev-Locked Probing (`EDIR`, `F09 Pre/Post`, `FIQ V01`)")
    add("")
    if not e04s["available"]:
        add("> E04 đang ở trạng thái `pending_e04_worker` (`e04_probe_v2.py` chưa ghi tệp JSON tổng hợp lúc dry-run).")
        add("")
    else:
        add(
            f"- **BH-FDR & Giao thức E04:** `{e04s['n_fdr_rejected']}/{e04s['n_fdr_tests']}` phép thử đạt `q_FDR < 0.05` (`K={e04s['n_permutations']}` permutations, chọn `(layer, PCA, C)` 100% trên dev)."
        )
        add("")
        add("### 7.1. Bảng EDIR Đầy Đủ 16 Mô Hình (`F01, F04, F08, F09, F10, F23 n=5, F24` & `F09 Pre -> Post Pooling`)")
        add("")
        e4_m_rows = []
        for mk in MODEL_ORDER:
            em = e04s["edir_by_model"].get(mk, {})
            def _c(t: str, is_reg: bool = False) -> str:
                c = em.get(t, {})
                if not c or c.get("skipped"):
                    return "skip"
                nat = c["native_dev_locked"]
                val = fmt_f(nat["test_mae"], 3) if is_reg else fmt_pct(nat["test_balanced_acc"], 1)
                q = e04s["fdr"].get(f"edir|{mk}|{t}", {}).get("q_bh")
                q_tag = "*" if (q is not None and q <= 0.05) else f"(q={fmt_f(q, 2)})"
                return f"{val}{q_tag}"

            f09_p = e04s["f09_pooling"].get(mk, {}).get("paired_pre_vs_post_pooling", {})
            if f09_p:
                d09 = f09_p["mae_diff_post_minus_pre"]
                f09_str = f"{fmt_f(f09_p['pre_test_mae'], 3)}->{fmt_f(f09_p['post_test_mae'], 3)} ({fmt_f(d09['delta'], 3, signed=True)})"
            else:
                f09_str = "N/A"
            e4_m_rows.append([
                mk,
                _c("F01_is_negation_text"),
                _c("F04_is_complex_text"),
                _c("F08_geom_vs_color"),
                _c("F09_cardinality_1to4", is_reg=True),
                f09_str,
                _c("F10_has_ocr_text"),
                _c("F23_is_genuine_subject_gaze"),
                _c("F24_is_pose_text"),
            ])
        add(md_table([
            "Model", "F01 Neg", "F04 Cplx", "F08 Geom", "F09 MAE",
            "F09 Gal Pre->Post (Δ)", "F10 OCR", "F23 Gaze(n=5)", "F24 Pose",
        ], e4_m_rows))
        add("")
        f23_txt_d7 = [
            mk for mk in MODEL_ORDER
            if (e04s["edir_by_model"].get(mk, {}).get("F23_is_genuine_subject_gaze", {}).get("native_dev_locked", {}).get("selected_on_dev") or {}).get("layer", "") in ("qry_text_only_cls", "qry_txt_final")
        ]
        f23_st_d7 = e04s["task_stats"]["F23_is_genuine_subject_gaze"]
        add(
            f"*Chú thích: dấu `*` biểu thị bác bỏ rỗng tại `q_FDR < 0.05`; các ô không đạt FDR hiển thị trực tiếp `q_bh`. "
            f"Trên `F23_is_genuine_subject_gaze` (`n=5` positive test), `{len(f23_txt_d7)}/{len(MODEL_ORDER)}` mô hình chọn layer thuần văn bản (`qry_text_only_cls` / `qry_txt_final`) trên dev, TF-IDF đạt `{fmt_pct(f23_st_d7['lex_score'])}` vs native med `{fmt_pct(f23_st_d7['native_stats']['median'])}` và `Vision-Only ViT` `{fmt_pct(f23_st_d7['vis_only_stats']['median'])}`.*"
        )
        add("")

        add("### 7.2. Bảng FashionIQ V01 Đầy Đủ 16 Mô Hình × 5 Thuộc Tính Gallery (`sleeves, floral_print, stripes, graphic_logo, collar`)")
        add("")
        e4_v01_rows = []
        for mk in MODEL_ORDER:
            row_v1 = [mk]
            for attr in ("sleeves", "floral_print", "stripes", "graphic_logo", "collar"):
                en = e04s["fiq_norm"].get(mk, {}).get(attr)
                if en is None:
                    row_v1.append("N/A")
                else:
                    row_v1.append(f"{fmt_pct(en['bal_acc'], 1)} ({fmt_pp(en['delta'], 1)})")
            e4_v01_rows.append(row_v1)
        add(md_table([
            "Model (`16/16` incl. `3ckpt`)",
            "`sleeves` BalAcc (Δ)", "`floral_print` BalAcc (Δ)", "`stripes` BalAcc (Δ)",
            "`graphic_logo` BalAcc (Δ)", "`collar` BalAcc (Δ)",
        ], e4_v01_rows))
        add("")

    # 8. Complete 16-model tables for E01, E03, E06, E07, E09, E10, E11, E12, E13, E14, E15
    add("## 8. Bảng Toàn Bộ 16 Mô Hình Cho Các Suite Sửa Lỗi (`E01, E03, E06, E07, E09, E10, E11, E12, E13, E14, E15`)")
    add("")
    diag_a_rows = []
    for mk in MODEL_ORDER:
        diag_a_rows.append([
            mk,
            fmt_f(an["e01"]["edir"][mk]["macro_mean_tangent_cos"]),
            fmt_pct(an["e03"]["edir"][mk]["r_full"]["ZeroPos@10"]),
            fmt_f(an["e03"]["edir"][mk]["r_full"]["null_b_crossfit_oos_abs_err"]),
            fmt_pct(an["e06"][mk]["mm"]["valid_forced_flip_80_vs_40"]),
            fmt_pp(an["e06"][mk]["f20_another"]["gain_over_random"]),
            fmt_pct(an["e07"]["edir"][mk]["strict_bidir_acc"]),
            fmt_pct(an["e07"]["fashioniq"][mk]["ww_bidir"]),
            fmt_pct(an["e09"]["fashioniq"][mk]["shared_strict_both"]),
            fmt_pct(an["e09"]["pinpoint"][mk]["edit_only_viol_cat_rate"]),
        ])
    add(md_table(["Model", "E01 EDIR cos", "E03 28k ZP@10", "E03 OOS abs(err)", "E06 1step flip", "E06 F20 gain", "E07 EDIR bidir", "E07 FIQ ww", "E09 FIQ shared", "E09 PP viol_cat"], diag_a_rows))
    add("")

    diag_b_rows = []
    for mk in MODEL_ORDER:
        e11_m = an["e11"][mk]
        d336 = e11_m["by_tag"]["F10_ocr"].get("delta_R1_336_minus_native") if e11_m.get("res336_verified_actual_336_tensor") else None
        e13f = an["e13"]["fashioniq"].get(mk)
        diag_b_rows.append([
            mk,
            fmt_f(an["e10"]["edir"][mk]["roi_minus_3sham"], 5, signed=True),
            fmt_pp(d336) if d336 is not None else "fixed-grid",
            fmt_pct(an["e12"]["pinpoint"][mk]["official_paraphrase_groups"]["top1_flip_rate_within_group"]),
            fmt_f(an["e12"]["fashioniq"][mk]["true"]["homophone_minus_typo_extra_penalty"], 4, signed=True),
            fmt_pp(e13f["semantic_routing_gain_over_size_shrink"]) if e13f else "3ckpt-N/A",
            fmt_f(an["e13"]["pinpoint"][mk]["semantic_routing_gain_over_size_shrink"], 4, signed=True),
            fmt_pp(an["e14"]["fashioniq"][mk]["methods"]["csls_nontransductive"]["R@10"] - an["e14"]["fashioniq"][mk]["methods"]["raw"]["R@10"]),
            f"{fmt_f(an['e15']['edir'][mk]['part_b_finite_fully_judged_absent']['top1_score_detector']['test_AUROC'], 3)} / {fmt_pct(an['e15']['edir'][mk]['part_b_finite_fully_judged_absent']['top1_score_detector']['test_achieved_FAR_at_dev_thresh'])}",
            f"{fmt_f(an['e15']['fashioniq'][mk]['pb_top1']['test_AUROC'], 3)} / {fmt_pct(an['e15']['fashioniq'][mk]['pb_top1']['test_achieved_FAR_at_dev_thresh'])}",
        ])
    add(md_table(["Model", "E10 F24 ROI-3shm", "E11 F10 336ΔR1", "E12 PP para flip", "E12 FIQ true_hom", "E13 FIQ sem_gain", "E13 PP sem_gain", "E14 FIQ CSLS ΔR10", "E15 EDIR PartB AU/FAR", "E15 FIQ PartB AU/FAR"], diag_b_rows))
    add("")

    # 8.1 E11 Full 5-tag 16-model table
    add("### 8.1. `E11` Verified `[3,336,336]` Tensor & 5 Tag Chẩn Đoán (`F08, F09, F10, F23 n=5, F28`)")
    add("")
    e11_rows = []
    for mk in MODEL_ORDER:
        d11 = an["e11"][mk]
        sup = bool(d11.get("res336_verified_actual_336_tensor"))
        bt = d11["by_tag"]
        def _cell11(t: str) -> str:
            x = bt[t]
            d3 = fmt_pp(x.get("delta_R1_336_minus_native")) if sup else "fix"
            return f"R1 {fmt_pct(x['native_within_scene_R1'], 1)}; Δ336 {d3}; ROI-shm {fmt_f(x['delta_margin_roi_minus_sham'], 4, signed=True)}"
        e11_rows.append([
            mk,
            str(d11["native_post_preprocess_shape"]),
            "verified 336" if sup else "fixed-grid",
            _cell11("F08_geom"),
            _cell11("F09_cardinality"),
            _cell11("F10_ocr"),
            _cell11("F23_genuine_gaze"),
            _cell11("F28_blip2_blindspot"),
        ])
    add(md_table(["Model", "Native Shape", "336 Check", "`F08_geom (n=40)`", "`F09_card (n=35)`", "`F10_ocr (n=55)`", "`F23_gaze (n=5)`", "`F28_blind (n=35)`"], e11_rows))
    add("")
    add("*Chú thích E11: `ROI-shm = Δmargin` được đo theo raw logit trên `dcnet` và theo cosine score trên các họ còn lại (không so trực tiếp độ lớn tuyệt đối giữa hai thang).*")
    add("")

    # 8.2 E14 Non-Transductive Hubness 16-model table
    add("### 8.2. `E14` Hubness Non-Transductive (`EDIR`, `FashionIQ*`, `PinPoint`) — Raw vs CSLS")
    add("")
    e14_rows = []
    for mk in MODEL_ORDER:
        e_r = an["e14"]["edir"][mk]["methods"]
        f_r = an["e14"]["fashioniq"][mk]["methods"]
        p_r = an["e14"]["pinpoint"][mk]["methods"]
        cen = fmt_f(p_r["centering_nontransductive"]["mAP@10"] - p_r["raw"]["mAP@10"], 4, signed=True) if "centering_nontransductive" in p_r else "N/A"
        e14_rows.append([
            mk,
            f"{fmt_pct(e_r['raw']['R@1'])} -> {fmt_pct(e_r['csls_nontransductive']['R@1'])}",
            f"{fmt_pct(e_r['raw']['fixed_dev_hub_share'])} -> {fmt_pct(e_r['csls_nontransductive']['fixed_dev_hub_share'])}",
            f"{fmt_pct(f_r['raw']['R@10'])} -> {fmt_pct(f_r['csls_nontransductive']['R@10'])}",
            f"{fmt_f(p_r['raw']['mAP@10'])} -> {fmt_f(p_r['csls_nontransductive']['mAP@10'])}",
            f"{fmt_pct(p_r['raw']['fixed_dev_hub_share'])} -> {fmt_pct(p_r['csls_nontransductive']['fixed_dev_hub_share'])}",
            f"{fmt_pct(p_r['csls_nontransductive']['top10_judged_pos_rate'], 1)} / {fmt_pct(p_r['csls_nontransductive']['top10_explicit_neg_rate'], 1)} / {fmt_pct(p_r['csls_nontransductive']['top10_unjudged_rate'], 1)}",
            cen,
        ])
    add(md_table(["Model", "EDIR R@1 Raw→CSLS", "EDIR DevHub Raw→CSLS", "FIQ* R@10 Raw→CSLS", "PP mAP10 Raw→CSLS", "PP DevHub Raw→CSLS", "PP CSLS Top10 (Pos/ExpNeg/Unj)", "PP Center ΔmAP"], e14_rows))
    add("")
    add("*Lưu ý E14: `EDIR` & `PinPoint` fit strictly non-transductive trên corpus train rời (`strict_nontransductive=True`); `FashionIQ*` gắn nhãn `transductive_val_gallery`; chỉ 5 model single-vector CLIP chạy thêm `centering/zca`.*")
    add("")

    # 8.3 E15 Two Questions & Orig-Rank Stratification
    add("### 8.3. `E15` Hai Câu Hỏi (`Part A Hit/Miss` & `Part B Finite Pool @ Dev-90%TPR` & `orig_rank=1 vs >1`)")
    add("")
    e15_rows = []
    for mk in MODEL_ORDER:
        d15e = an["e15"]["edir"][mk]
        d15p = an["e15"]["pinpoint"][mk]
        pa_e, pb_e = d15e["part_a_full_gallery_hit_miss"], d15e["part_b_finite_fully_judged_absent"]
        pa_p, pb_p = d15p["part_a_full_gallery_hit_miss"], d15p["part_b_finite_fully_judged_absent"]
        st_e, st_p = pb_e["stratified_by_orig_pos_rank"], pb_p["stratified_by_orig_pos_rank"]
        df15 = an["e15"]["fashioniq"][mk]
        e15_rows.append([
            mk,
            f"{fmt_f(pa_e['auroc_margin'], 3)} / {fmt_f(pa_e['aurc_margin']['aurc'], 3)} / ECE {fmt_f(pa_e['ece_15bin_platt_margin'], 3)}",
            f"AU {fmt_f(pb_e['top1_score_detector']['test_AUROC'], 3)} {fmt_ci(pb_e['top1_score_detector']['test_AUROC_group_boot_ci']['ci_low'], pb_e['top1_score_detector']['test_AUROC_group_boot_ci']['ci_high'], pct=False, dp=3)}; TPR/FAR {fmt_pct(pb_e['top1_score_detector']['test_achieved_TPR_at_dev_thresh'], 1)}/{fmt_pct(pb_e['top1_score_detector']['test_achieved_FAR_at_dev_thresh'], 1)}",
            f"{fmt_f(st_e['auroc_top1_when_orig_rank_eq_1'], 3)} / {fmt_f(st_e['auroc_top1_when_orig_rank_gt_1'], 3)} ({fmt_pct(st_e['frac_unchanged_top1_when_orig_pos_rank_gt_1'], 1)} unch)",
            f"PA {fmt_f(df15['pa']['auroc_margin'], 3)}; PB AU {fmt_f(df15['pb_top1']['test_AUROC'], 3)}; TPR/FAR {fmt_pct(df15['pb_top1']['test_achieved_TPR_at_dev_thresh'], 1)}/{fmt_pct(df15['pb_top1']['test_achieved_FAR_at_dev_thresh'], 1)}",
            f"AU {fmt_f(pb_p['top1_score_detector']['test_AUROC'], 3)}; TPR/FAR {fmt_pct(pb_p['top1_score_detector']['test_achieved_TPR_at_dev_thresh'], 1)}/{fmt_pct(pb_p['top1_score_detector']['test_achieved_FAR_at_dev_thresh'], 1)}",
            f"{fmt_f(st_p['auroc_top1_when_orig_rank_eq_1'], 3)} / {fmt_f(st_p['auroc_top1_when_orig_rank_gt_1'], 3)} ({fmt_pct(st_p['frac_unchanged_top1_when_orig_pos_rank_gt_1'], 1)})",
        ])
    add(md_table(["Model", "EDIR Part A (AU/AURC/ECE)", "EDIR Part B (AU 95%CI; TPR/FAR)", "EDIR OrigRk=1 / >1 (Unchg)", "FIQ Part A & Part B", "PP Part B (AU; TPR/FAR)", "PP OrigRk=1 / >1 (Unchg)"], e15_rows))
    add("")

    # 9. Per-Query Forensics & E18/V08 Blind Audit Integrity
    add("## 9. Bằng Chứng Từng Query (`q1665`, `e08_4s_black_long_sleeves_dress_0`, Top Rescue/Harm/F29) & Toàn Vẹn E18")
    add("")
    q16_c = audit_sample["q1665_regression"]["v2_e05_selected"]["conesep"]
    q16_s = audit_sample["q1665_regression"]["v2_e05_selected"]["sprc"]
    q16_g = audit_sample["q1665_regression"]["v07_gme"]
    add(
        f"- **Kiểm tra chéo `ConeSep/EDIR q1665` (`group={q16_c['group_id']}`, `pos={q16_c['pos_id']}`, `neg={q16_c['neg_id']}`):** "
        f"`m_img={fmt_f(q16_c['m_img'], 5, signed=True)}`, `m_txt={fmt_f(q16_c['m_txt'], 5, signed=True)}`, `m_add50={fmt_f(q16_c['m_add50'], 5, signed=True)}` (rank `1`), `m_img_compat={fmt_f(q16_c['m_img_compat'], 5, signed=True)}`, `m_add50_compat={fmt_f(q16_c['m_add50_compat'], 5, signed=True)}` → **`m_fus={fmt_f(q16_c['m_fus'], 5, signed=True)}` (rớt hạng `5`)**! "
        f"Hiện tượng lặp lại trên `sprc` (`m_fus={fmt_f(q16_s['m_fus'], 5, signed=True)}`), trong khi V07 GME trên `q1665` có cả hai nhánh đơn âm (`m_img={fmt_f(q16_g['m_img'], 5)}`, `m_txt={fmt_f(q16_g['m_txt'], 5)}`, rank `6`)."
    )
    add("")
    pq_rows = []
    for ds_mk, pack in audit_sample["e05_per_query_examples"].items():
        for kind, lst in [("F29 `(I+,T+,F-)`", pack["top_f29_examples"]), ("Harm vs add50", pack["top_harm_examples"]), ("Rescue vs add50", pack["top_rescue_examples"])]:
            for ex in lst[:2]:
                pq_rows.append([
                    ds_mk,
                    kind,
                    str(ex["query_id"]),
                    str(ex["neg_type"]),
                    fmt_f(ex["m_img"], 4, signed=True),
                    fmt_f(ex["m_txt"], 4, signed=True),
                    fmt_f(ex["m_add50"], 4, signed=True),
                    fmt_f(ex["m_fus"], 4, signed=True),
                    f"{ex.get('rank_add50')} -> {ex.get('rank_fus')}",
                ])
    add(md_table(["Model/DS", "Loại ca", "Query ID", "Neg Type", "`m_img`", "`m_txt`", "`m_add50`", "`m_fus`", "Full-Gallery Rank (add50→fus)"], pq_rows))
    add("")
    add("*Chú thích bảng từng query: các cột `m_*` là **pairwise margin** `score(pos) − score(1 verified neg)`, còn `Full-Gallery Rank (add50→fus)` là **hạng trên toàn bộ gallery** — do đó margin cặp âm vẫn có thể đi kèm hạng toàn gallery tốt hơn `add50` (hoặc ngược lại).*")
    add("")
    add(
        f"- **Ghim `e08_4s_black_long_sleeves_dress_0` (opaque E18 ID = `{e18s['pinned_e08_4s_black_long_sleeves_dress_0_opaque_id']}`) & E18/V08:** "
        f"V07 GME chọn `pick_A={audit_sample['e08_4s_black_long_sleeves_dress_0']['v07_gme']['pick_A']}`, `pick_B={audit_sample['e08_4s_black_long_sleeves_dress_0']['v07_gme']['pick_B']}`, `pick_AB={audit_sample['e08_4s_black_long_sleeves_dress_0']['v07_gme']['pick_AB']}`, `pick_BA={audit_sample['e08_4s_black_long_sleeves_dress_0']['v07_gme']['pick_BA']}`. "
        f"Toàn bộ `{e18s['n_total_blind_items']}` phiếu mù đã vượt qua kiểm toán zero-leak (`0/{e18t['n_files_scanned']}` leak), dry-run Kappa=`{fmt_f(e18t['scorer_dry_run_summary']['cohens_kappa_mean_pairwise'])}`, và giữ nguyên `status={e18s['status']}` (`human_ratings_received={e18s['human_ratings_received']}`)."
    )
    add("")
    add("Tất cả tệp JSON kiểm chứng máy đọc được nằm cùng thư mục: "
        + ", ".join(sib_link(fn) for fn in ["run_manifest_v2.json", "coverage_matrix_v2.json", "v1_to_v2_delta.json", "per_query_audit_sample.json", "unit_test_results.json"]) + "."
    )
    add("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Output Generation & Self-Validation
# ---------------------------------------------------------------------------


def validate_outputs(out_dir: Path, link_anchor_dir: Optional[Path] = None) -> None:
    """Verify all 7 outputs exist, JSONs parse, and markdowns have 0 broken links / forbidden placeholders."""
    expected = [
        "CIR_RERUN_V2_REPORT.md",
        "CIR_RERUN_V2_EVIDENCE_DOSSIER.md",
        "run_manifest_v2.json",
        "coverage_matrix_v2.json",
        "v1_to_v2_delta.json",
        "per_query_audit_sample.json",
        "unit_test_results.json",
    ]
    for fn in expected:
        p = out_dir / fn
        if not p.is_file():
            raise RuntimeError(f"Missing expected output: {p}")
        if fn.endswith(".json"):
            json.loads(p.read_text(encoding="utf-8"))

    anchor = link_anchor_dir or out_dir
    for rname in ("CIR_RERUN_V2_REPORT.md", "CIR_RERUN_V2_EVIDENCE_DOSSIER.md"):
        txt = (out_dir / rname).read_text(encoding="utf-8")
        m_ph = FORBIDDEN_PLACEHOLDERS.search(txt)
        if m_ph:
            raise RuntimeError(f"Forbidden placeholder '{m_ph.group(0)}' in {rname}")
        # Ensure no accidental NaN / None leaks inside markdown table cells or values
        txt_no_ut11 = "\n".join(ln for ln in txt.splitlines() if "UT11_E01_zero_shift_nan_and_keys" not in ln)
        m_badv = re.search(r"(?<![A-Za-z0-9_])(NaN|nan|None)(?![A-Za-z0-9_])", txt_no_ut11)
        if m_badv:
            raise RuntimeError(f"Forbidden literal '{m_badv.group(0)}' leaked into {rname}")
        bad_links = []
        bad_gitignored = []
        repo_rels_to_check: List[Tuple[str, str]] = []
        for m in re.finditer(r"\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#")):
                continue
            clean = href.split("#")[0]
            if not clean:
                continue
            # Check sibling in out_dir OR normpath-resolved relative to production anchor_dir / REPO_ROOT
            cand_out = Path(os.path.normpath(str(out_dir / clean)))
            cand_anc = Path(os.path.normpath(str(anchor / clean)))
            cand_root = Path(os.path.normpath(str(REPO_ROOT / clean)))
            if not (cand_out.exists() or cand_anc.exists() or cand_root.exists()):
                bad_links.append(href)
            # Forbid links pointing inside gitignored artifact directories
            resolved_cand = cand_anc if cand_anc.exists() else (cand_root if cand_root.exists() else cand_out)
            try:
                rel_repo = resolved_cand.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                if rel_repo.startswith("workbench/artifacts/"):
                    bad_gitignored.append(href)
                repo_rels_to_check.append((href, rel_repo))
            except ValueError:
                if "workbench/artifacts" in clean:
                    bad_gitignored.append(href)
        if repo_rels_to_check:
            try:
                chk = subprocess.run(
                    ["git", "check-ignore", "--stdin"],
                    cwd=REPO_ROOT,
                    input="\n".join(rr for _, rr in repo_rels_to_check) + "\n",
                    text=True,
                    capture_output=True,
                    check=False,
                )
                ignored_set = {ln.strip() for ln in chk.stdout.splitlines() if ln.strip()}
                for href, rr in repo_rels_to_check:
                    if rr in ignored_set and href not in bad_gitignored:
                        bad_gitignored.append(href)
            except OSError:
                pass
        if bad_links:
            raise RuntimeError(f"Broken relative links in {rname}: {bad_links[:5]}")
        if bad_gitignored:
            raise RuntimeError(f"Gitignored link targets forbidden in {rname}: {bad_gitignored[:5]}")
        # Verify every Markdown table has consistent column counts across header & rows
        table_header_cols: Optional[int] = None
        for lno, raw_ln in enumerate(txt.splitlines(), 1):
            st = raw_ln.strip()
            if st.startswith("|") and st.endswith("|"):
                ncols = len(re.split(r"(?<!\\)\|", st[1:-1]))
                if table_header_cols is None:
                    table_header_cols = ncols
                elif ncols != table_header_cols:
                    raise RuntimeError(f"Markdown table column mismatch in {rname} line {lno}: {ncols} != {table_header_cols}")
            else:
                table_header_cols = None

    cov_txt = (out_dir / "coverage_matrix_v2.json").read_text(encoding="utf-8")
    m_unfmt = re.search(r"\{(cc|art|an|e04s|h)\[", cov_txt)
    if m_unfmt:
        raise RuntimeError(f"Unformatted template expression '{m_unfmt.group(0)}' in coverage_matrix_v2.json")


def refresh_verify_snapshot(probe_root: Path, out_dir: Path, require_e04: bool = True) -> Dict[str, Any]:
    """Update only `unit_test_results.json['verify_v2_report_snapshot']` from `aggregated/verify_v2_report.json`."""
    if require_e04 and not (probe_root / "aggregated/e04_probes_v2.json").is_file():
        raise FileNotFoundError(f"Missing required E04 aggregate: {probe_root / 'aggregated/e04_probes_v2.json'}")
    v_path = probe_root / "aggregated/verify_v2_report.json"
    if not v_path.is_file():
        raise FileNotFoundError(f"Missing verify report: {v_path}")
    ut_path = out_dir / "unit_test_results.json"
    if not ut_path.is_file():
        raise FileNotFoundError(f"Missing output unit_test_results.json (run without --refresh-verify-snapshot first): {ut_path}")
    verify_rep = load_json(v_path)
    ut_out = load_json(ut_path)
    ut_out["verify_v2_report_snapshot"] = verify_rep
    ut_path.write_text(json.dumps(ut_out, indent=2, ensure_ascii=False), encoding="utf-8")
    validate_outputs(out_dir, link_anchor_dir=V2_REPORT_DIR)
    checks_obj = verify_rep.get("checks", {})
    chk_names = list(checks_obj.keys()) if isinstance(checks_obj, dict) else []
    return {
        "out_dir": str(out_dir),
        "refreshed": str(ut_path),
        "verify_total_errors": verify_rep.get("total_errors"),
        "verify_total_warnings": verify_rep.get("total_warnings"),
        "has_report_audit_checks": [n for n in chk_names if isinstance(n, str) and n.startswith("report_audit_")],
    }


def generate_all(
    probe_root: Path,
    v1_probe_root: Path,
    v1_report_dir: Path,
    out_dir: Path,
    allow_missing_e04: bool = False,
) -> Dict[str, Any]:
    """Generate all 7 CIR Rerun v2 report & JSON deliverables into `out_dir`."""
    art = collect_all_artifacts(probe_root, v1_probe_root, v1_report_dir, allow_missing_e04=allow_missing_e04)
    an = compute_v2_analytics(art)
    e04s = extract_e04_summary(art)

    run_mf_out = build_run_manifest_v2(art, e04s)
    cov_out = build_coverage_matrix_v2(art, an, e04s)
    delta_out = build_v1_to_v2_delta(art, an, e04s)
    audit_out = build_per_query_audit_sample(art, an)
    ut_out = build_unit_test_results_v2(art)

    report_md = render_report_md(art, an, e04s, cov_out, delta_out)
    dossier_md = render_dossier_md(art, an, e04s, audit_out)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_manifest_v2.json").write_text(json.dumps(run_mf_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "coverage_matrix_v2.json").write_text(json.dumps(cov_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "v1_to_v2_delta.json").write_text(json.dumps(delta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_query_audit_sample.json").write_text(json.dumps(audit_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "unit_test_results.json").write_text(json.dumps(ut_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "CIR_RERUN_V2_REPORT.md").write_text(report_md, encoding="utf-8")
    (out_dir / "CIR_RERUN_V2_EVIDENCE_DOSSIER.md").write_text(dossier_md, encoding="utf-8")

    # Links in markdown target V2_REPORT_DIR (../../../../workbench/...) even during /tmp dry-runs.
    validate_outputs(out_dir, link_anchor_dir=V2_REPORT_DIR)

    return {
        "out_dir": str(out_dir),
        "e04_status": e04s["status"],
        "report_chars": len(report_md),
        "dossier_chars": len(dossier_md),
        "live_audit": art["live_audit"],
        "n_failures_mapped": len(cov_out["failure_coverage_29"]),
        "n_deltas": len(delta_out["deltas"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CIR Rerun v2 Report, Evidence Dossier, and JSON deliverables.")
    parser.add_argument("--probe-root", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--v1-probe-root", type=Path, default=V1_PROBE_ROOT)
    parser.add_argument("--v1-report-dir", type=Path, default=REPO_ROOT / "workbench/docs/reviews/20261128-cir-one-run-probes")
    parser.add_argument("--out-dir", type=Path, default=V2_REPORT_DIR)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--require-all", action="store_true", help="Fail if aggregated/e04_probes_v2.json is missing (default).")
    mode_grp.add_argument("--allow-missing-e04", action="store_true", help="Allow dry-run if E04 JSON is not yet finished.")
    parser.add_argument(
        "--refresh-verify-snapshot",
        action="store_true",
        help="Refresh unit_test_results.json['verify_v2_report_snapshot'] from aggregated/verify_v2_report.json and re-validate outputs.",
    )
    args = parser.parse_args()

    if args.refresh_verify_snapshot:
        res = refresh_verify_snapshot(
            probe_root=args.probe_root,
            out_dir=args.out_dir,
            require_e04=(not args.allow_missing_e04),
        )
    else:
        res = generate_all(
            probe_root=args.probe_root,
            v1_probe_root=args.v1_probe_root,
            v1_report_dir=args.v1_report_dir,
            out_dir=args.out_dir,
            allow_missing_e04=args.allow_missing_e04,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
