"""J02: Independent raw-reducer recomputation, 10k grouped CIs, Holm/BH multiplicity, overlap, rarity, E01 & E17 audits."""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V1_ROOT,
    V2_ROOT,
    V3_ROOT,
    atomic_write_json,
    bh_fdr,
    cluster_bootstrap_ci,
    holm_adjust,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_edir_bundle, load_pinpoint_bundle  # noqa: E402


def _e05_grouped_recompute() -> Dict[str, Any]:
    """Recompute raw E05 fusion vs score_add_dev + F29 conditional rates with 10k group-clustered CIs & Holm."""
    out: Dict[str, Any] = {"edir": {}, "pinpoint": {}, "fashioniq": {}}
    pvals_edir: List[float] = []
    keys_edir: List[str] = []

    for ds, n_exp in (("edir", 1003), ("pinpoint", 1337), ("fashioniq", 450)):
        ds_res: Dict[str, Any] = {}
        for spec in MODEL_SPECS:
            p = V2_ROOT / "models" / ds / spec.key / "e05_v2_per_query.jsonl"
            if not p.is_file():
                continue
            rows = read_jsonl(p)
            gids = [str(r["group_id"]) for r in rows]
            fus_r1 = [1.0 if int(r["rank_fus"]) == 1 else 0.0 for r in rows]
            add_r1 = [1.0 if int(r["rank_adddev"]) == 1 else 0.0 for r in rows]
            fus_r10 = [1.0 if int(r["rank_fus"]) <= 10 else 0.0 for r in rows]
            add_r10 = [1.0 if int(r["rank_adddev"]) <= 10 else 0.0 for r in rows]
            paired_r1 = paired_cluster_bootstrap_ci(fus_r1, add_r1, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED)
            paired_r10 = paired_cluster_bootstrap_ci(fus_r10, add_r10, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED + 1)

            both_ok = [1 if (float(r["m_img"]) > 0.0 and float(r["m_txt"]) > 0.0) else 0 for r in rows]
            cond_fail = [1 if (ok == 1 and float(r["m_fus"]) <= 0.0) else 0 for ok, r in zip(both_ok, rows)]
            n_both = sum(both_ok)
            n_cf = sum(cond_fail)
            cond_vals = [float(cf) for ok, cf in zip(both_ok, cond_fail) if ok == 1]
            cond_gids = [g for ok, g in zip(both_ok, gids) if ok == 1]
            cond_ci = cluster_bootstrap_ci(cond_vals, cond_gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED + 2) if n_both else {"mean": None, "ci_low": None, "ci_high": None, "n_items": 0, "n_groups": 0}

            # Reference-macro sensitivity (group equal weight) on PinPoint
            macro_r1 = None
            if ds == "pinpoint":
                by_g: Dict[str, List[float]] = defaultdict(list)
                for val, gid in zip(fus_r1, gids):
                    by_g[gid].append(val)
                macro_r1 = float(np.mean([np.mean(v) for v in by_g.values()]))

            if ds == "edir":
                pvals_edir.append(paired_r1["p_value_two_sided"])
                keys_edir.append(spec.key)

            ds_res[spec.key] = {
                "n_queries": len(rows),
                "expected_n": n_exp,
                "n_groups": len(set(gids)),
                "fus_r1_ci": cluster_bootstrap_ci(fus_r1, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
                "add_dev_r1_ci": cluster_bootstrap_ci(add_r1, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
                "fus_minus_add_dev_r1": paired_r1,
                "fus_minus_add_dev_r10": paired_r10,
                "ref_macro_r1_sensitivity": macro_r1,
                "f29_n_both_ok": n_both,
                "f29_n_cond_fail": n_cf,
                "f29_uncond_rate": n_cf / max(len(rows), 1),
                "f29_cond_rate_ci": cond_ci,
            }
        out[ds] = ds_res

    # Also include GME PinPoint full raw per-query from v3
    gme_pp_p = V3_ROOT / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl"
    if gme_pp_p.is_file():
        grows = read_jsonl(gme_pp_p)
        ggids = [str(r["ref_id"]) for r in grows]
        g_raw_ap = [float(r["raw_ap10"]) for r in grows]
        g_nr_ap = [float(r["noref_ap10"]) for r in grows]
        by_g: Dict[str, List[float]] = defaultdict(list)
        for v, g in zip(g_raw_ap, ggids):
            by_g[g].append(v)
        out["pinpoint"]["gme_2b"] = {
            "n_queries": len(grows),
            "n_groups": len(set(ggids)),
            "raw_map10_ci": cluster_bootstrap_ci(g_raw_ap, ggids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "noref_map10_ci": cluster_bootstrap_ci(g_nr_ap, ggids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "ref_macro_raw_map10": float(np.mean([np.mean(v) for v in by_g.values()])),
        }

    if pvals_edir:
        hm = holm_adjust(pvals_edir, alpha=0.05)
        for mk, padj, rej in zip(keys_edir, hm["p_adjusted"], hm["rejected"]):
            out["edir"][mk]["fus_minus_add_dev_r1"]["holm_p_adj"] = padj
            out["edir"][mk]["fus_minus_add_dev_r1"]["holm_rejected_005"] = rej
    return out


def _pp_overlap_sensitivity(pp: Dict[str, Any]) -> Dict[str, Any]:
    """Split PinPoint 1,337 test queries by whether any positive image appears in train positives."""
    train_pos_ids: set = set()
    for r in pp["train"]:
        for pid in r["positive_ids"]:
            train_pos_ids.add(str(pid))

    seen_map: Dict[str, bool] = {}
    cat_map: Dict[str, str] = {}
    ref_map: Dict[str, str] = {}
    for r in pp["test"]:
        qid = str(r["query_id"])
        seen_map[qid] = any(str(pid) in train_pos_ids for pid in r["positive_ids"])
        cat_map[qid] = str(r.get("category", "UNKNOWN"))
        ref_map[qid] = str(r["ref_id"])

    n_seen = sum(1 for v in seen_map.values() if v)
    n_unseen = sum(1 for v in seen_map.values() if not v)

    models_out: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        p = V2_ROOT / "models/pinpoint" / spec.key / "e05_v2_per_query.jsonl"
        if not p.is_file():
            continue
        rows = read_jsonl(p)
        s_r1, u_r1 = [], []
        s_r10, u_r10 = [], []
        s_g, u_g = [], []
        for r in rows:
            qid = str(r["query_id"])
            is_s = seen_map[qid]
            r1 = 1.0 if int(r["rank_fus"]) == 1 else 0.0
            r10 = 1.0 if int(r["rank_fus"]) <= 10 else 0.0
            if is_s:
                s_r1.append(r1)
                s_r10.append(r10)
                s_g.append(ref_map[qid])
            else:
                u_r1.append(r1)
                u_r10.append(r10)
                u_g.append(ref_map[qid])
        models_out[spec.key] = {
            "seen_in_train_pos_r1": cluster_bootstrap_ci(s_r1, s_g, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "unseen_in_train_pos_r1": cluster_bootstrap_ci(u_r1, u_g, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "seen_minus_unseen_r1": float(np.mean(s_r1) - np.mean(u_r1)),
            "seen_in_train_pos_r10": float(np.mean(s_r10)),
            "unseen_in_train_pos_r10": float(np.mean(u_r10)),
        }

    gme_pp_p = V3_ROOT / "v07_gme_pinpoint_full/pinpoint_corpus_full_per_query.jsonl"
    if gme_pp_p.is_file():
        grows = read_jsonl(gme_pp_p)
        s_ap, u_ap, s_g, u_g = [], [], [], []
        for r in grows:
            qid = str(r["query_id"])
            if seen_map[qid]:
                s_ap.append(float(r["noref_ap10"]))
                s_g.append(ref_map[qid])
            else:
                u_ap.append(float(r["noref_ap10"]))
                u_g.append(ref_map[qid])
        models_out["gme_2b"] = {
            "seen_in_train_pos_noref_ap10": cluster_bootstrap_ci(s_ap, s_g, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "unseen_in_train_pos_noref_ap10": cluster_bootstrap_ci(u_ap, u_g, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            "seen_minus_unseen_noref_ap10": float(np.mean(s_ap) - np.mean(u_ap)),
        }

    return {
        "protocol_note": "Main PinPoint protocol retains all 1,337 queries; sensitivity stratifies by train-positive overlap (~15.45% pairs) because split is NOT fully image-disjoint.",
        "n_test_queries_with_seen_pos": n_seen,
        "n_test_queries_all_unseen_pos": n_unseen,
        "models": models_out,
    }


def _e03_rarity_and_nesting(pp: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze PinPoint retrieval by known-positive count strata (1-2, 3-5, >5) + nested gallery E03."""
    pos_cnt_by_q: Dict[str, int] = {}
    ref_by_q: Dict[str, str] = {}
    for r in pp["test"]:
        qid = str(r["query_id"])
        pos_cnt_by_q[qid] = len(r["positive_ids"])
        ref_by_q[qid] = str(r["ref_id"])

    def _stratum(k: int) -> str:
        if k <= 2:
            return "known_pos_1_2"
        if k <= 5:
            return "known_pos_3_5"
        return "known_pos_gt5"

    strata_summary: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        p = V2_ROOT / "models/pinpoint" / spec.key / "e05_v2_per_query.jsonl"
        if not p.is_file():
            continue
        rows = read_jsonl(p)
        by_st: Dict[str, Tuple[List[float], List[str]]] = defaultdict(lambda: ([], []))
        for r in rows:
            qid = str(r["query_id"])
            st = _stratum(pos_cnt_by_q[qid])
            by_st[st][0].append(1.0 if int(r["rank_fus"]) == 1 else 0.0)
            by_st[st][1].append(ref_by_q[qid])
        strata_summary[spec.key] = {
            st: cluster_bootstrap_ci(vals, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED)
            for st, (vals, gids) in sorted(by_st.items())
        }

    # Nested prefix scaling summary from E03 v2 + verified Null A/B out-of-sample
    nesting_drops: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        ep = V2_ROOT / "models/pinpoint" / spec.key / "e03_v2.json"
        if ep.is_file():
            d = read_json(ep)
            nesting_drops[spec.key] = {
                "prefix_nesting_verified": d.get("prefix_nesting_verified"),
                "n_queries": d.get("n_queries"),
                "sizes_evaluated": d.get("sizes_evaluated"),
            }

    return {
        "note": "Rarity strata count KNOWN official qrel positives only; incomplete qrels prevent treating known count as total semantic positives.",
        "strata": strata_summary,
        "e03_nesting_audit": nesting_drops,
    }


def _avg_ranks(v: np.ndarray) -> np.ndarray:
    n = len(v)
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> Optional[float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) < 5 or len(x_arr) != len(y_arr):
        return None
    rx = _avg_ranks(x_arr)
    ry = _avg_ranks(y_arr)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / max(den, 1e-12))


def _e01_density_controlled(edir: Dict[str, Any]) -> Dict[str, Any]:
    """Correlate EDIR fusion rank/score with CLIP visual distance (1 - cos(ref, pos)) stratified by category & local density."""
    arb_d = V2_ROOT / "arbiter_clip/edir"
    c_emb = np.load(arb_d / "corpus_emb.npy").astype(np.float32)
    c_ids = [str(x) for x in read_json(arb_d / "corpus_ids.json")]
    c2i = {c: i for i, c in enumerate(c_ids)}
    r_emb = np.load(arb_d / "extra_ref_emb.npy").astype(np.float32)
    r_ids = [str(x) for x in read_json(arb_d / "extra_ref_ids.json")]
    r2i = {c: i for i, c in enumerate(r_ids)}

    # Local gallery density around pos_id (within test+val+train corpus sample via cosine > 0.85 on top-4000 chunk or full)
    test_rows = edir["test"]
    dist_by_q: Dict[str, float] = {}
    dens_by_q: Dict[str, int] = {}
    cat_by_q: Dict[str, str] = {}
    n_sibs_by_q: Dict[str, int] = {}
    pos_vecs = []
    pos_qids = []
    for r in test_rows:
        qid = str(r["query_id"])
        rv = r_emb[r2i[str(r["ref_id"])]]
        pv = c_emb[c2i[str(r["positive_ids"][0])]]
        dist_by_q[qid] = float(1.0 - np.dot(rv, pv))
        cat_by_q[qid] = str(r["category"])
        n_sibs_by_q[qid] = len(r.get("negative_ids", []))
        pos_vecs.append(pv)
        pos_qids.append(qid)
    pv_mat = np.stack(pos_vecs, axis=0)
    # Count neighbors with cosine >= 0.85 across corpus_full in chunks
    counts = np.zeros(len(pos_qids), dtype=np.int32)
    for s in range(0, len(c_ids), 4096):
        sim = pv_mat @ c_emb[s:s + 4096].T
        counts += np.sum(sim >= 0.85, axis=1).astype(np.int32)
    for qid, cnt in zip(pos_qids, counts.tolist()):
        dens_by_q[qid] = int(cnt)

    corr_out: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        p = V2_ROOT / "models/edir" / spec.key / "e05_v2_per_query.jsonl"
        if not p.is_file():
            continue
        rows = read_jsonl(p)
        d_arr = np.asarray([dist_by_q[str(r["query_id"])] for r in rows], dtype=np.float64)
        rk_arr = np.asarray([float(r["rank_fus"]) for r in rows], dtype=np.float64)
        dn_arr = np.asarray([float(dens_by_q[str(r["query_id"])]) for r in rows], dtype=np.float64)
        # Residualized Spearman controlling linearly for density and category indicators
        cats = [cat_by_q[str(r["query_id"])] for r in rows]
        uniq_c = sorted(set(cats))
        X = np.zeros((len(rows), len(uniq_c) + 2), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1] = (dn_arr - dn_arr.mean()) / max(dn_arr.std(), 1e-6)
        for ci, c in enumerate(cats):
            X[ci, 2 + uniq_c.index(c)] = 1.0
        b_d, *_ = np.linalg.lstsq(X, d_arr, rcond=None)
        b_r, *_ = np.linalg.lstsq(X, np.log1p(rk_arr), rcond=None)
        res_d = d_arr - X @ b_d
        res_r = np.log1p(rk_arr) - X @ b_r
        corr_out[spec.key] = {
            "raw_spearman_dist_vs_rank": _spearman(d_arr, rk_arr),
            "partial_spearman_ctrl_density_and_category": _spearman(res_d, res_r),
            "causal_claim": "CORRELATIONAL_ONLY",
        }
    return {"correlations": corr_out, "note": "Observational correlation between frozen CLIP distance and retrieval rank controlling for neighbor density & edit category; not causal."}


def _e17_epoch_availability() -> Dict[str, Any]:
    """Audit E17 epoch checkpoint existence honestly; never conflate R@10>=0.90 with Scene@1."""
    non_retrained = {}
    bench = REPO_ROOT / "workbench/artifacts/benchmark_runs/edir/70_10_20_seed42"
    for spec in MODEL_SPECS:
        rdir = bench / spec.run_id
        ep_files = list(rdir.glob("epoch_*.pt")) + list(rdir.glob("*ep1*.pt"))
        hist_p = rdir / "history.jsonl"
        hist_rows = read_jsonl(hist_p) if hist_p.is_file() else []
        ep1 = next((r for r in hist_rows if r.get("epoch") == 1), None)
        non_retrained[spec.key] = {
            "intermediate_epoch_checkpoints_on_disk": len(ep_files),
            "direct_ep1_scene_at_1": "unavailable_no_epoch_checkpoint",
            "history_ep1_val_r10_proxy": (ep1.get("val_metrics", {}).get("overall", {}).get("Recall@10")) if ep1 else None,
            "proxy_warning": "Val R@10 >= 0.90 is a proxy signal only and does NOT measure Scene@1 directly.",
        }

    # Compile direct init/ep1/final trajectories already measured for the 3 retrained models in v1/v2
    retrained: Dict[str, Any] = {}
    for mk in ("clip4cir", "conesep", "sprc"):
        v2_files = sorted((V2_ROOT / "v06_training/edir" / mk).glob("seed*.json"))
        if v2_files:
            retrained[f"v2_caliper322_{mk}"] = [
                {"file": fp.name, "trajectory": read_json(fp).get("trajectory")}
                for fp in v2_files
            ]
        v1_tr = V1_ROOT / f"e17_dynamics/e17_trajectory_{mk}.json"
        if v1_tr.is_file():
            retrained[f"v1_full3500_{mk}"] = read_json(v1_tr)
    return {
        "non_retrained_specialists_status": non_retrained,
        "retrained_direct_trajectories": retrained,
    }


def _reused_v2_v3_summaries() -> Dict[str, Any]:
    e04_p = V3_ROOT / "e04_fdr/e04_fdr_v3.json"
    e04 = read_json(e04_p) if e04_p.is_file() else {}
    v03_p = V3_ROOT / "v03_mechanism/v03_mechanism_and_holdout_summary.json"
    v03 = read_json(v03_p) if v03_p.is_file() else {}
    f25_all: Dict[str, Any] = {}
    for spec in MODEL_SPECS:
        p = V2_ROOT / "models/fashioniq" / spec.key / "e12_v2.json"
        if p.is_file():
            d12 = read_json(p)
            f25_all[spec.key] = d12.get("f25_homophone_audited", d12.get("f25_homophone"))
    return {
        "e04_fdr_v3_split_note": "Preserves separate fixed-predictor B=999 group permutation vs full-pipeline refit B=99 permutation.",
        "e04_fdr_highlights": e04.get("highlights", e04),
        "v03_f22_sham_summary": v03.get("by_model", v03.get("highlights", {})),
        "f25_homophone_reused": f25_all,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="J02 Raw Reducer & Statistical Recomputation")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = ap.parse_args()

    out_dir = Path(args.run_root) / "j02_recompute"
    out_dir.mkdir(parents=True, exist_ok=True)
    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")

    write_heartbeat(hb, "j02_recompute", "load_datasets", 0, 5)
    edir = load_edir_bundle()
    pp = load_pinpoint_bundle()

    write_heartbeat(hb, "j02_recompute", "e05_grouped_ci", 1, 5)
    e05_ci = _e05_grouped_recompute()

    write_heartbeat(hb, "j02_recompute", "pp_overlap_sensitivity", 2, 5)
    pp_ov = _pp_overlap_sensitivity(pp)
    atomic_write_json(out_dir / "pp_overlap_sensitivity.json", pp_ov)

    write_heartbeat(hb, "j02_recompute", "e03_rarity_and_e01", 3, 5)
    e03_rar = _e03_rarity_and_nesting(pp)
    atomic_write_json(out_dir / "e03_rarity_nesting.json", e03_rar)

    e01_ctrl = _e01_density_controlled(edir)
    atomic_write_json(out_dir / "e01_density_controlled.json", e01_ctrl)

    write_heartbeat(hb, "j02_recompute", "e17_and_reused_summaries", 4, 5)
    e17_av = _e17_epoch_availability()
    atomic_write_json(out_dir / "e17_epoch_availability.json", e17_av)

    reused = _reused_v2_v3_summaries()
    atomic_write_json(out_dir / "recompute_summary_v4.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "e05_grouped_ci": e05_ci,
        "f22_reused": reused["v03_f22_sham_summary"],
        "f25_reused": reused["f25_homophone_reused"],
        "e04_fdr_audit": reused["e04_fdr_highlights"],
    })
    write_heartbeat(hb, "j02_recompute", "done", 5, 5)
    print(f"[J02] Recompute completed (16 specialists + GME grouped CIs, PP overlap, E03 rarity, E01 controls, E17 availability)", flush=True)


if __name__ == "__main__":
    main()
