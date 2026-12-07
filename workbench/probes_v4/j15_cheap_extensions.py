"""J15: Cache-based extensions — E13 retention across 16+GME, GME non-transductive CSLS (F16), and F17 dev-calibrated detector."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_edir_bundle, load_pinpoint_bundle  # noqa: E402
from workbench.probes_v4.j07_probes import _auroc, _fit_l2_logreg, _predict_l2_logreg  # noqa: E402


def _f_or_none(x: Any) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _num_val(x: Any) -> Optional[float]:
    if isinstance(x, dict):
        x = x.get("mean")
    return _f_or_none(x)


def _collect_e13_all17() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ds in ("pinpoint", "fashioniq"):
        for spec in MODEL_SPECS:
            ep = V2_ROOT / "models" / ds / spec.key / "e13_v2.json"
            if not ep.is_file():
                continue
            d = read_json(ep)
            if ds == "fashioniq":
                full_m = _num_val(d.get("unified_full_R@10"))
                ora_m = _num_val(d.get("per_cat_R@10"))
                rnd_m = _num_val(d.get("size_matched_random_same_pos_R@10"))
                ret1 = _num_val(d.get("non_oracle_clip_gal_top1_any_pos_retained_rate"))
            else:
                full_m = _num_val(d.get("full_gallery_mAP@10"))
                ora_m = _num_val(d.get("oracle_target_cat_mAP@10"))
                rnd_m = _num_val(d.get("size_matched_random_same_pos_mAP@10"))
                ret1 = _num_val(d.get("non_oracle_clip_gal_top1_any_pos_retained_rate"))
            rows.append({
                "dataset": ds,
                "model": spec.key,
                "full_metric": round(full_m, 6) if full_m is not None else "NA",
                "oracle_metric": round(ora_m, 6) if ora_m is not None else "NA",
                "rand_matched_metric": round(rnd_m, 6) if rnd_m is not None else "NA",
                "oracle_minus_rand": round(ora_m - rnd_m, 6) if (ora_m is not None and rnd_m is not None) else "NA",
                "oracle_pos_retention": round(ret1, 6) if ret1 is not None else "NA",
            })

    # Include GME PinPoint full E13 summary from v3 (`e13_corpus_full.protocols.noref`)
    gme_p = V3_ROOT / "v07_gme_pinpoint_full/v07_gme_pinpoint_full_summary.json"
    if gme_p.is_file():
        gd = read_json(gme_p)
        e13_cf = gd.get("e13_corpus_full", {})
        e13 = (e13_cf.get("protocols") or {}).get("noref") or gd.get("e13_category_routing") or {}
        if e13:
            full_m = _num_val(e13.get("full_mAP@10", e13.get("full_gallery_noref_mAP@10")))
            ora_m = _num_val(e13.get("oracle_pos_preserving_mAP@10", e13.get("oracle_target_cat_noref_mAP@10")))
            rnd_m = _num_val(e13.get("random_pos_preserving_same_size_5seed_mAP@10", e13.get("size_matched_random_noref_mAP@10")))
            ret1 = _num_val(e13.get("any_pos_retained_rate"))
            rows.append({
                "dataset": "pinpoint_full_109k",
                "model": "gme_2b",
                "full_metric": round(full_m, 6) if full_m is not None else "NA",
                "oracle_metric": round(ora_m, 6) if ora_m is not None else "NA",
                "rand_matched_metric": round(rnd_m, 6) if rnd_m is not None else "NA",
                "oracle_minus_rand": round(ora_m - rnd_m, 6) if (ora_m is not None and rnd_m is not None) else "NA",
                "oracle_pos_retention": round(ret1, 6) if ret1 is not None else "NA",
            })

    v3_re = V3_ROOT / "recompute/e13_reanalysis.json"
    return rows, {
        "n_rows": len(rows),
        "v3_e13_reanalysis": read_json(v3_re) if v3_re.is_file() else {},
        "metadata_caveat": "99,081 PinPoint corpus_full images lack l1_interest metadata and are NEVER treated as negative other-category examples; oracle routing is an upper-bound diagnostic only.",
    }


def _compute_csls_modes(
    dev_q_emb: np.ndarray,
    test_q_emb: np.ndarray,
    gal_f32: np.ndarray,
    test_queries: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    group_key: str,
    modes: Sequence[str] = ("raw",),
    k: int = 10,
    hb_path: Optional[str] = None,
    label: str = "csls",
) -> Dict[str, Dict[str, Any]]:
    """Compute non-transductive CSLS `2 * s(q_test, y) - mean_topK(s(q_dev, y))` in a single gallery pass."""
    n_c = gal_f32.shape[0]
    dev_q_f32 = np.asarray(dev_q_emb, dtype=np.float32)
    test_q_f32 = np.asarray(test_q_emb, dtype=np.float32)
    dev_top = np.empty(n_c, dtype=np.float32)
    for cs in range(0, n_c, 8192):
        ce = min(cs + 8192, n_c)
        write_heartbeat(hb_path, "j15_cheap_extensions", f"{label}_devhub_{cs}", cs, max(1, n_c))
        sim_dev = dev_q_f32 @ gal_f32[cs:ce].T
        k_use = min(k, sim_dev.shape[0])
        part = np.partition(sim_dev, sim_dev.shape[0] - k_use, axis=0)[sim_dev.shape[0] - k_use:, :]
        dev_top[cs:ce] = np.mean(part, axis=0)

    acc: Dict[str, Dict[str, List[Any]]] = {
        m: {"r1_cos": [], "r1_csls": [], "ap_cos": [], "ap_csls": [], "gids": []}
        for m in modes
    }
    n_q = len(test_queries)
    for qs in range(0, n_q, 128):
        qe = min(qs + 128, n_q)
        if qs % 512 == 0:
            write_heartbeat(hb_path, "j15_cheap_extensions", f"{label}_score_{qs}", qs, max(1, n_q))
        s_cos = test_q_f32[qs:qe] @ gal_f32.T
        s_csls = 2.0 * s_cos - dev_top[None, :]
        for bi, qr in enumerate(test_queries[qs:qe]):
            gid = str(qr["ref_id"]) if group_key == "ref_id" else str(qr["metadata"]["stem_base"])
            for mode in modes:
                ex_ref = mode == "noref"
                m_c = compute_query_retrieval_metrics(s_cos[bi], c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=ex_ref)
                m_l = compute_query_retrieval_metrics(s_csls[bi], c_ids, qr["positive_ids"], ref_id=qr["ref_id"], exclude_ref=ex_ref)
                acc[mode]["r1_cos"].append(float(m_c["r_at_k"][1]))
                acc[mode]["r1_csls"].append(float(m_l["r_at_k"][1]))
                acc[mode]["ap_cos"].append(float(m_c["ap_at_k"]))
                acc[mode]["ap_csls"].append(float(m_l["ap_at_k"]))
                acc[mode]["gids"].append(gid)

    out: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        d = acc[mode]
        out[mode] = {
            "n_test_queries": n_q,
            "csls_k": k,
            "transductive": False,
            "exclude_ref": mode == "noref",
            "cosine_R@1": float(np.mean(d["r1_cos"])),
            "csls_R@1": float(np.mean(d["r1_csls"])),
            "delta_R@1_csls_minus_cos": paired_cluster_bootstrap_ci(d["r1_csls"], d["r1_cos"], d["gids"], n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "cosine_mAP@10": float(np.mean(d["ap_cos"])),
            "csls_mAP@10": float(np.mean(d["ap_csls"])),
            "delta_mAP@10_csls_minus_cos": paired_cluster_bootstrap_ci(d["ap_csls"], d["ap_cos"], d["gids"], n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
        }
    return out


def _compute_nontransductive_csls_metrics(
    dev_q_emb: np.ndarray,
    test_q_emb: np.ndarray,
    gal_emb: np.ndarray,
    test_queries: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    group_key: str,
    exclude_ref: bool = False,
    k: int = 10,
    hb_path: Optional[str] = None,
) -> Dict[str, Any]:
    mode = "noref" if exclude_ref else "raw"
    return _compute_csls_modes(
        dev_q_emb, test_q_emb, np.asarray(gal_emb, dtype=np.float32),
        test_queries, c_ids, group_key, modes=(mode,), k=k, hb_path=hb_path,
    )[mode]


def _extract_confidence_features(scores_mat: np.ndarray, top_k_ent: int = 50) -> np.ndarray:
    """Compute [top1_score, margin_top1_top2, topk_entropy] per query row without external deps."""
    feats = np.empty((scores_mat.shape[0], 3), dtype=np.float64)
    k_use = min(top_k_ent, scores_mat.shape[1])
    for i in range(scores_mat.shape[0]):
        row = scores_mat[i].astype(np.float64)
        top_vals = np.partition(row, len(row) - k_use)[len(row) - k_use:]
        top_vals = np.sort(top_vals)[::-1]
        t1 = float(top_vals[0])
        t2 = float(top_vals[1]) if len(top_vals) > 1 else t1
        # Temperature-scaled entropy across top-k scores (T=0.05)
        scaled = (top_vals - t1) / 0.05
        probs = np.exp(np.clip(scaled, -40.0, 0.0))
        probs /= max(float(np.sum(probs)), 1e-12)
        ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        feats[i, 0] = t1
        feats[i, 1] = t1 - t2
        feats[i, 2] = ent
    return feats


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_true[order]
    tp = np.cumsum(ys == 1)
    prec = tp / np.arange(1, len(ys) + 1, dtype=np.float64)
    return float(np.sum(prec[ys == 1]) / n_pos)


def _aurc_and_far80(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_true[order]
    # Risk-coverage AURC: risk(k) = fraction of errors in top-k accepted queries
    err_cum = np.cumsum(1 - ys)
    risks = err_cum / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(risks))
    # FAR at 80% recall of true hits (positives)
    n_pos = max(int(np.sum(ys == 1)), 1)
    n_neg = max(int(np.sum(ys == 0)), 1)
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    idx80 = int(np.searchsorted(tp, math.ceil(0.80 * n_pos)))
    idx80 = min(idx80, n - 1)
    far80 = float(fp[idx80] / n_neg)
    return aurc, far80


def _run_f17_detector(
    run_root: Path,
    edir: Dict[str, Any],
    pp: Dict[str, Any],
    pp_gal_f32: Optional[np.ndarray] = None,
    hb_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit dev-calibrated confidence logistic detectors on GME EDIR & PinPoint (raw + noref) + compile E15 AUROCs."""
    results: Dict[str, Any] = {}

    def _fit_eval_block(Xv: np.ndarray, yv: np.ndarray, Xt: np.ndarray, yt: np.ndarray) -> Dict[str, Any]:
        params = _fit_l2_logreg(Xv, yv, C=1.0)
        prob_t = _predict_l2_logreg(Xt, *params)
        aurc, far80 = _aurc_and_far80(yt, prob_t)
        _, far80_m = _aurc_and_far80(yt, Xt[:, 1])
        return {
            "n_dev": int(len(yv)),
            "n_test": int(len(yt)),
            "test_hit_rate": float(np.mean(yt)),
            "logreg_auroc": _f_or_none(_auroc(yt, prob_t)),
            "logreg_auprc": _f_or_none(_auprc(yt, prob_t)),
            "logreg_aurc": _f_or_none(aurc),
            "logreg_far_at_tpr80": _f_or_none(far80),
            "margin_only_auroc": _f_or_none(_auroc(yt, Xt[:, 1])),
            "margin_only_far_at_tpr80": _f_or_none(far80_m),
        }

    # 1. GME EDIR dev->test detector
    low_dir = run_root / "gme_cache/edir_low64"
    if (low_dir / "edir_val_497_query_fusion_fp16.npy").is_file():
        gal = np.load(low_dir / "gallery_embs_fp16.npy", mmap_mode="r")
        qv = np.load(low_dir / "edir_val_497_query_fusion_fp16.npy", mmap_mode="r")
        qt = np.load(low_dir / "edir_test_1003_query_fusion_fp16.npy", mmap_mode="r")
        c_ids = edir["corpus_ids"]
        c2i = {cid: i for i, cid in enumerate(c_ids)}

        sv = np.asarray(qv, dtype=np.float32) @ np.asarray(gal, dtype=np.float32).T
        st = np.asarray(qt, dtype=np.float32) @ np.asarray(gal, dtype=np.float32).T
        yv = np.asarray([1 if int(np.argmax(sv[i])) == c2i[str(qr["positive_ids"][0])] else 0 for i, qr in enumerate(edir["val"])], dtype=np.int32)
        yt = np.asarray([1 if int(np.argmax(st[i])) == c2i[str(qr["positive_ids"][0])] else 0 for i, qr in enumerate(edir["test"])], dtype=np.int32)
        Xv = _extract_confidence_features(sv)
        Xt = _extract_confidence_features(st)
        results["gme_edir"] = _fit_eval_block(Xv, yv, Xt, yt)

    # 2. GME PinPoint corpus_full=109,598 dev->test detector (raw + noref)
    pp_v3 = V3_ROOT / "v07_gme_pinpoint_full"
    if (pp_v3 / "gallery_embs_fp16.npy").is_file():
        gal_f32 = pp_gal_f32 if pp_gal_f32 is not None else np.asarray(np.load(pp_v3 / "gallery_embs_fp16.npy", mmap_mode="r"), dtype=np.float32)
        q_all = np.load(pp_v3 / "query_fusion_embs_fp16.npy", mmap_mode="r")
        qids_meta = read_json(pp_v3 / "query_ids.json")
        all_q = [str(x) for x in qids_meta["all_query_ids"]]
        q2i = {q: i for i, q in enumerate(all_q)}
        c_ids = [str(x) for x in read_json(pp_v3 / "gallery_ids.json")]
        c2i = {cid: i for i, cid in enumerate(c_ids)}

        def _batch_feats_and_hits(qrows: Sequence[Dict[str, Any]], tag: str):
            f_raw_l, f_nr_l, h_raw_l, h_nr_l = [], [], [], []
            for s in range(0, len(qrows), 128):
                if s % 512 == 0:
                    write_heartbeat(hb_path, "j15_cheap_extensions", f"f17_pp_{tag}_{s}", s, max(1, len(qrows)))
                sub = qrows[s:s + 128]
                idx_q = [q2i[str(r["query_id"])] for r in sub]
                sc_raw = np.asarray(q_all[idx_q], dtype=np.float32) @ gal_f32.T
                f_raw_l.append(_extract_confidence_features(sc_raw))
                sc_nr = sc_raw.copy()
                for bi, qr in enumerate(sub):
                    pos_set = {str(p) for p in qr["positive_ids"]}
                    top_raw = c_ids[int(np.argmax(sc_raw[bi]))]
                    h_raw_l.append(1 if top_raw in pos_set else 0)
                    ri = c2i.get(str(qr["ref_id"]))
                    if ri is not None:
                        sc_nr[bi, ri] = -1e9
                    top_nr = c_ids[int(np.argmax(sc_nr[bi]))]
                    h_nr_l.append(1 if top_nr in pos_set else 0)
                f_nr_l.append(_extract_confidence_features(sc_nr))
            return (
                np.concatenate(f_raw_l, axis=0),
                np.asarray(h_raw_l, dtype=np.int32),
                np.concatenate(f_nr_l, axis=0),
                np.asarray(h_nr_l, dtype=np.int32),
            )

        Xv_raw, yv_raw, Xv_nr, yv_nr = _batch_feats_and_hits(pp["val"], "val")
        Xt_raw, yt_raw, Xt_nr, yt_nr = _batch_feats_and_hits(pp["test"], "test")
        results["gme_pinpoint_109k"] = _fit_eval_block(Xv_raw, yv_raw, Xt_raw, yt_raw)
        results["gme_pinpoint_109k_noref"] = _fit_eval_block(Xv_nr, yv_nr, Xt_nr, yt_nr)

    # 3. Reuse E15 Part-A calibration AUROCs across 16 specialists + explicitly note absent-pool gate
    sp_e15: Dict[str, Any] = {}
    for ds in ("edir", "pinpoint", "fashioniq"):
        sp_e15[ds] = {}
        for spec in MODEL_SPECS:
            ep = V2_ROOT / "models" / ds / spec.key / "e15_v2.json"
            if ep.is_file():
                pa = read_json(ep).get("part_a_full_gallery_hit_miss", {})
                sp_e15[ds][spec.key] = {
                    "auroc_top1": pa.get("auroc_top1_score"),
                    "auroc_margin": pa.get("auroc_margin"),
                    "ece": pa.get("ece_15bin_platt_margin"),
                }
    results["specialists_e15_part_a"] = sp_e15
    results["absent_pool_caveat"] = "EDIR/FIQ finite absent-pool semantic certification remains gated on J10 human labels."
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="J15 Cache Extensions")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = run_root / "j15_extensions"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    write_heartbeat(hb, "j15_cheap_extensions", "e13_retention", 0, 3)
    edir = load_edir_bundle()
    pp = load_pinpoint_bundle()
    e13_rows, e13_meta = _collect_e13_all17()
    with (out_dir / "e13_retention_all17.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "model", "full_metric", "oracle_metric", "rand_matched_metric", "oracle_minus_rand", "oracle_pos_retention"])
        w.writeheader()
        w.writerows(e13_rows)

    write_heartbeat(hb, "j15_cheap_extensions", "f16_gme_csls", 1, 3)
    csls_out: Dict[str, Any] = {}
    low_dir = run_root / "gme_cache/edir_low64"
    if (low_dir / "edir_val_497_query_fusion_fp16.npy").is_file():
        ed_gal = np.load(low_dir / "gallery_embs_fp16.npy", mmap_mode="r")
        ed_qv = np.load(low_dir / "edir_val_497_query_fusion_fp16.npy", mmap_mode="r")
        ed_qt = np.load(low_dir / "edir_test_1003_query_fusion_fp16.npy", mmap_mode="r")
        csls_out["edir"] = _compute_nontransductive_csls_metrics(
            ed_qv, ed_qt, ed_gal, edir["test"], edir["corpus_ids"],
            group_key="stem_base", exclude_ref=False, k=10, hb_path=hb,
        )
    pp_v3 = V3_ROOT / "v07_gme_pinpoint_full"
    pp_gal_f32: Optional[np.ndarray] = None
    if (pp_v3 / "gallery_embs_fp16.npy").is_file():
        pp_gal_f32 = np.asarray(np.load(pp_v3 / "gallery_embs_fp16.npy", mmap_mode="r"), dtype=np.float32)
        q_all = np.load(pp_v3 / "query_fusion_embs_fp16.npy", mmap_mode="r")
        qids_meta = read_json(pp_v3 / "query_ids.json")
        all_q = [str(x) for x in qids_meta["all_query_ids"]]
        q2i = {q: i for i, q in enumerate(all_q)}
        dev_idx = [q2i[str(r["query_id"])] for r in pp["val"]]
        te_idx = [q2i[str(r["query_id"])] for r in pp["test"]]
        c_ids = [str(x) for x in read_json(pp_v3 / "gallery_ids.json")]
        csls_out["pinpoint"] = _compute_csls_modes(
            q_all[dev_idx], q_all[te_idx], pp_gal_f32,
            pp["test"], c_ids, group_key="ref_id",
            modes=("raw", "noref"), k=10, hb_path=hb, label="pp_csls",
        )
    atomic_write_json(out_dir / "f16_gme_csls.json", csls_out)

    write_heartbeat(hb, "j15_cheap_extensions", "f17_detector", 2, 3)
    f17 = _run_f17_detector(run_root, edir, pp, pp_gal_f32=pp_gal_f32, hb_path=hb)
    del pp_gal_f32
    atomic_write_json(out_dir / "f17_dev_calibrated_detector.json", {"datasets": f17})

    atomic_write_json(out_dir / "j15_extensions_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "e13": e13_meta,
        "f16_gme_csls": csls_out,
        "f17_detector": f17,
    })
    write_heartbeat(hb, "j15_cheap_extensions", "done", 3, 3)
    print(f"[J15] Completed E13 ({len(e13_rows)} rows), GME non-transductive CSLS, and F17 detector.", flush=True)


if __name__ == "__main__":
    main()
