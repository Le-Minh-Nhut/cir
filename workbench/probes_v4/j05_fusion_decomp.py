"""J05: Fusion & scorer three-question decomposition (coverage / ranking / conditional F29)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v3 import compute_query_retrieval_metrics  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V2_ROOT,
    V3_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    cluster_bootstrap_ci,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    utc_now_iso,
    wilson_ci,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_edir_bundle  # noqa: E402


def _compute_gme_edir_shortlist(run_root: Path) -> Dict[str, Any]:
    """Compute exact K=50 EDIR shortlist (no positive injection, misses in denom) + same-score control."""
    edir = load_edir_bundle()
    c_ids = edir["corpus_ids"]
    c_idx = {cid: i for i, cid in enumerate(c_ids)}
    low_dir = run_root / "gme_cache/edir_low64"
    gal = np.load(low_dir / "gallery_embs_fp16.npy", mmap_mode="r")
    qf = np.load(low_dir / "edir_test_1003_query_fusion_fp16.npy", mmap_mode="r")
    qi_e = np.load(low_dir / "edir_test_1003_query_img_fp16.npy", mmap_mode="r")
    qt_e = np.load(low_dir / "edir_test_1003_query_txt_fp16.npy", mmap_mode="r")

    v2_gme_ed_p = V2_ROOT / "v07_gme_generalist/v07_gme_edir.json"
    alpha_dev = float(read_json(v2_gme_ed_p).get("alpha_dev", 0.45)) if v2_gme_ed_p.is_file() else 0.45

    s_fus = np.asarray(qf, dtype=np.float32) @ np.asarray(gal, dtype=np.float32).T
    s_img = np.asarray(qi_e, dtype=np.float32) @ np.asarray(gal, dtype=np.float32).T
    s_txt = np.asarray(qt_e, dtype=np.float32) @ np.asarray(gal, dtype=np.float32).T
    s_add_dev = alpha_dev * s_img + (1.0 - alpha_dev) * s_txt

    K = 50
    rows: List[Dict[str, Any]] = []
    max_same_score_diff = 0.0
    n_q = len(edir["test"])
    n_in_fus50 = n_fus_r1 = n_add_r1 = n_fus50_fus_r1 = n_fus50_add_r1 = 0
    n_both_ok = n_cond_fail = n_rescue = n_harm = 0
    r1_fus_l, r1_add_l, gids = [], [], []

    for idx, qr in enumerate(edir["test"]):
        qid = str(qr["query_id"])
        stem = str(qr["metadata"]["stem_base"])
        pos_ids = [str(p) for p in qr["positive_ids"]]
        pos_set = set(pos_ids)
        sf = s_fus[idx]
        sa = s_add_dev[idx]
        si = s_img[idx]
        st = s_txt[idx]

        m_full_f = compute_query_retrieval_metrics(sf, c_ids, pos_ids, ref_id=qr["ref_id"], exclude_ref=False)
        m_full_a = compute_query_retrieval_metrics(sa, c_ids, pos_ids, ref_id=qr["ref_id"], exclude_ref=False)
        m_full_i = compute_query_retrieval_metrics(si, c_ids, pos_ids, ref_id=qr["ref_id"], exclude_ref=False)
        m_full_t = compute_query_retrieval_metrics(st, c_ids, pos_ids, ref_id=qr["ref_id"], exclude_ref=False)

        # True top-50 by fusion without injecting missing positives
        top50_i = np.argpartition(sf, len(sf) - K)[len(sf) - K:]
        top50_i = top50_i[np.argsort(-sf[top50_i], kind="stable")]
        top50_ids = [c_ids[int(x)] for x in top50_i]
        in_50 = bool(pos_set & set(top50_ids))

        fus50_top1 = top50_ids[0]
        add50_top1 = top50_ids[int(np.argmax(sa[top50_i]))]
        same_sc_top1 = top50_ids[int(np.argmax(sf[top50_i]))]
        diff = 0.0 if (same_sc_top1 == m_full_f["top1_id"]) else 1.0
        max_same_score_diff = max(max_same_score_diff, diff)

        full_f_hit = int(m_full_f["r_at_k"][1])
        full_a_hit = int(m_full_a["r_at_k"][1])
        full_i_hit = int(m_full_i["r_at_k"][1])
        full_t_hit = int(m_full_t["r_at_k"][1])
        sl_f_hit = 1 if (in_50 and fus50_top1 in pos_set) else 0
        sl_a_hit = 1 if (in_50 and add50_top1 in pos_set) else 0

        # Also check pairwise / F29 conditional on full-gallery R@1 and pairwise pos vs first neg
        neg0 = str(qr["negative_ids"][0]) if qr.get("negative_ids") else None
        if neg0 and neg0 in c_idx and pos_ids[0] in c_idx:
            pi, ni = c_idx[pos_ids[0]], c_idx[neg0]
            i_ok = float(si[pi] - si[ni]) > 0.0
            t_ok = float(st[pi] - st[ni]) > 0.0
            f_ok = float(sf[pi] - sf[ni]) > 0.0
            if i_ok and t_ok:
                n_both_ok += 1
                if not f_ok:
                    n_cond_fail += 1
        if full_f_hit == 1 and full_i_hit == 0 and full_t_hit == 0:
            n_rescue += 1
        if full_f_hit == 0 and (full_i_hit == 1 or full_t_hit == 1):
            n_harm += 1

        n_in_fus50 += int(in_50)
        n_fus_r1 += full_f_hit
        n_add_r1 += full_a_hit
        n_fus50_fus_r1 += sl_f_hit
        n_fus50_add_r1 += sl_a_hit
        r1_fus_l.append(float(full_f_hit))
        r1_add_l.append(float(full_a_hit))
        gids.append(stem)

        rows.append({
            "query_id": qid,
            "group_id": stem,
            "in_fus_top50": in_50,
            "fus_r1": float(full_f_hit),
            "add_dev_r1": float(full_a_hit),
            "shortlist_fus_r1": float(sl_f_hit),
            "shortlist_add_dev_r1": float(sl_a_hit),
            "img_r1": float(full_i_hit),
            "txt_r1": float(full_t_hit),
        })

    atomic_write_jsonl(run_root / "j05_fusion_decomp/gme_edir_shortlist_k50_per_query.jsonl", rows)
    return {
        "n_queries": n_q,
        "alpha_dev": alpha_dev,
        "coverage_R@50": n_in_fus50 / max(n_q, 1),
        "full_fus_R@1": n_fus_r1 / max(n_q, 1),
        "full_add_dev_R@1": n_add_r1 / max(n_q, 1),
        "shortlist50_rerank_fus_R@1": n_fus50_fus_r1 / max(n_q, 1),
        "shortlist50_rerank_add_dev_R@1": n_fus50_add_r1 / max(n_q, 1),
        "same_score_control_max_top1_diff": max_same_score_diff,
        "fus_minus_add_dev_r1_ci": paired_cluster_bootstrap_ci(r1_fus_l, r1_add_l, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
        "f29_n_both_ok_pairwise": n_both_ok,
        "f29_n_cond_fail_pairwise": n_cond_fail,
        "f29_cond_rate_pairwise": (n_cond_fail / max(n_both_ok, 1)) if n_both_ok else None,
        "full_r1_rescue_count": n_rescue,
        "full_r1_harm_count": n_harm,
    }


def _collect_all16_and_gme() -> Dict[str, Any]:
    cov_rank: Dict[str, Any] = {"edir": {}, "pinpoint": {}, "fashioniq": {}}
    cond_f29: Dict[str, Any] = {"edir": {}, "pinpoint": {}, "fashioniq": {}}

    for ds in ("edir", "pinpoint", "fashioniq"):
        for spec in MODEL_SPECS:
            ep = V2_ROOT / "models" / ds / spec.key / "e05_v2.json"
            pq = V2_ROOT / "models" / ds / spec.key / "e05_v2_per_query.jsonl"
            if not ep.is_file() or not pq.is_file():
                continue
            d = read_json(ep)
            rows = read_jsonl(pq)
            fg = d.get("full_gallery", {})
            rh = d.get("full_gallery_cutoff_rescue_harm", {})
            sl50 = (d.get("shortlist_vs_rerank") or {}).get("K=50", {})
            if ds == "fashioniq":
                mm_raw = fg.get("multimodal__raw")
                mm_nr = fg.get("multimodal__ref_excluded")
                ni_raw = fg.get("native_img__raw")
                nt_raw = fg.get("native_txt__raw")
                s50_raw = fg.get("score_add_50__raw")
                sdv_raw = fg.get("score_add_dev__raw")
            elif ds == "pinpoint":
                mm_blk = fg.get("multimodal") or {}
                mm_raw = mm_blk.get("raw") if isinstance(mm_blk, dict) and "raw" in mm_blk else mm_blk
                mm_nr = mm_blk.get("ref_excluded") if isinstance(mm_blk, dict) else None
                ni_raw = (fg.get("native_img") or {}).get("raw") if isinstance(fg.get("native_img"), dict) and "raw" in fg.get("native_img", {}) else fg.get("native_img")
                nt_raw = (fg.get("native_txt") or {}).get("raw") if isinstance(fg.get("native_txt"), dict) and "raw" in fg.get("native_txt", {}) else fg.get("native_txt")
                s50_raw = (fg.get("score_add_50") or {}).get("raw") if isinstance(fg.get("score_add_50"), dict) and "raw" in fg.get("score_add_50", {}) else fg.get("score_add_50")
                sdv_raw = (fg.get("score_add_dev") or {}).get("raw") if isinstance(fg.get("score_add_dev"), dict) and "raw" in fg.get("score_add_dev", {}) else fg.get("score_add_dev")
            else:
                mm_raw = fg.get("multimodal")
                mm_nr = None
                ni_raw = fg.get("native_img")
                nt_raw = fg.get("native_txt")
                s50_raw = fg.get("score_add_50")
                sdv_raw = fg.get("score_add_dev")

            cov_rank[ds][spec.key] = {
                "multimodal": mm_raw,
                "native_img_tower": ni_raw,
                "native_txt_tower": nt_raw,
                "score_add_50": s50_raw,
                "score_add_dev": sdv_raw,
                "pinpoint_noref": mm_nr if ds == "pinpoint" else None,
                "fashioniq_ref_excluded": mm_nr if ds == "fashioniq" else None,
                "shortlist_k50": sl50,
                "same_score_max_diff": sl50.get("same_score_control_diff"),
            }

            gids = [str(r["group_id"]) for r in rows]
            both = [1 if (float(r["m_img"]) > 0.0 and float(r["m_txt"]) > 0.0) else 0 for r in rows]
            cfail = [1 if (b == 1 and float(r["m_fus"]) <= 0.0) else 0 for b, r in zip(both, rows)]
            n_b = sum(both)
            n_cf = sum(cfail)
            ci_w = list(wilson_ci(n_cf, n_b)) if n_b else [None, None]
            cond_f29[ds][spec.key] = {
                "n_queries": len(rows),
                "n_both_ok": n_b,
                "n_cond_fail": n_cf,
                "cond_f29_rate": (n_cf / n_b) if n_b else None,
                "cond_f29_wilson_ci": ci_w,
                "uncond_f29_rate": n_cf / max(len(rows), 1),
                "rescue_vs_add_dev": (rh.get("vs_score_add_dev") or {}).get("rescue"),
                "harm_vs_add_dev": (rh.get("vs_score_add_dev") or {}).get("harm"),
            }

    # Include v3 K=50 EDIR specialist shortlists (positive_injection=False)
    v3_sl = V3_ROOT / "e05_shortlist_k50/e05_minimal_shortlist_k50_summary.json"
    v3_gme_sl = V3_ROOT / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_shortlist_k50.json"
    return {
        "coverage_and_ranking": {**cov_rank, "v3_edir_k50_strict": read_json(v3_sl) if v3_sl.is_file() else {}, "v3_gme_pp_k50_strict": read_json(v3_gme_sl) if v3_gme_sl.is_file() else {}},
        "conditional_f29_and_rescue_harm": cond_f29,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="J05 Fusion Decomposition")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = run_root / "j05_fusion_decomp"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    write_heartbeat(hb, "j05_fusion_decomp", "gme_edir_shortlist", 0, 2)
    gme_ed = _compute_gme_edir_shortlist(run_root)

    write_heartbeat(hb, "j05_fusion_decomp", "collect_16_plus_gme", 1, 2)
    agg = _collect_all16_and_gme()
    atomic_write_json(out_dir / "j05_fusion_decomp_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "coverage_and_ranking": agg["coverage_and_ranking"],
        "conditional_f29_and_rescue_harm": agg["conditional_f29_and_rescue_harm"],
        "gme_edir_shortlist_k50": gme_ed,
    })
    write_heartbeat(hb, "j05_fusion_decomp", "done", 2, 2)
    print(f"[J05] Fusion decomposition completed (GME EDIR R@50={gme_ed['coverage_R@50']:.4f}).", flush=True)


if __name__ == "__main__":
    main()
