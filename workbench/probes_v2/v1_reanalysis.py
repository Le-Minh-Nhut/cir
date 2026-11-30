#!/usr/bin/env python3
"""Read-only v1 Reanalysis Module (NEVER modifies any v1 file!).

Recomputes from v1 raw per-query JSON records (`workbench/artifacts/probe_runs/20261128_one_run/`):
  1. E05/F29: Exact 2x2x2 sign cube, ties at tol in {0, 1e-5, 1e-4}, harm vs rescue vs
     both_right/both_wrong against 50/50 score_add, pure synergy (F+ when I-,T-),
     cluster bootstrap CI, breakdown by category & margin magnitude, and ConeSep q1665 trace.
  2. E08/F04/F06: Side-by-side ANY vs ALL clause_ranks on EDIR (k/n per model & median),
     exact 4-state (00/10/01/11) identity drop_any == drop_A + drop_B - drop_both on FIQ,
     duplicate-image audit of v1's 79 episodes, e08_4s_black_long_sleeves_dress_0 trace,
     and directional primacy (attr preserved when 1st vs 2nd) on FIQ.
  3. E16 Fairness: Missingness, unique ref_ids, domain x intent common-support filter,
     and ref-clustered bootstrap CI across skin-tone buckets.
  4. E17 History: Clean summary of all 16 models' training trajectories distinguishing
     log-only models (13) vs checkpoint-verified models (3).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import BENCH_RUNS, MODEL_SPECS, SPLIT_TAG  # noqa: E402
from workbench.probes_v2 import V1_PROBE_ROOT, V2_PROBE_ROOT  # noqa: E402
from workbench.probes_v2.test_logic_v2 import (  # noqa: E402
    compute_e08_any_all_and_4state,
    summarize_e05_harm_rescue,
)


def _cluster_boot_mean_ci(
    vals: List[float],
    clusters: List[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    if not vals:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_clusters": 0}
    by_c: Dict[str, List[float]] = defaultdict(list)
    for v, c in zip(vals, clusters):
        by_c[str(c)].append(float(v))
    ckeys = sorted(by_c.keys())
    pt = float(np.mean(vals))
    if len(ckeys) < 2:
        return {"mean": pt, "ci_low": pt, "ci_high": pt, "n": len(vals), "n_clusters": len(ckeys)}
    rng = np.random.default_rng(seed)
    c_sums = np.array([sum(by_c[k]) for k in ckeys], dtype=np.float64)
    c_cnts = np.array([len(by_c[k]) for k in ckeys], dtype=np.float64)
    idx = rng.integers(0, len(ckeys), size=(n_boot, len(ckeys)))
    b_means = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    return {
        "mean": pt,
        "ci_low": float(np.quantile(b_means, 0.025)),
        "ci_high": float(np.quantile(b_means, 0.975)),
        "n": len(vals),
        "n_clusters": len(ckeys),
    }


def reanalyze_e05() -> Dict[str, Any]:
    out: Dict[str, Any] = {"provenance": "reanalysis_v1_records", "datasets": {}}
    q1665_trace: Dict[str, Any] = {}

    for ds in ("edir", "fashioniq", "pinpoint"):
        ds_models: Dict[str, Any] = {}
        for spec in MODEL_SPECS:
            p = V1_PROBE_ROOT / "models" / ds / spec.key / "e05_fusion_dominance.json"
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            rows = d.get("per_query", [])
            if ds == "edir":
                for r in rows:
                    if str(r.get("query_id")) == "1665":
                        q1665_trace[spec.key] = {
                            "query_id": "1665",
                            "group_id": r.get("group_id"),
                            "category": r.get("category"),
                            "multimodal": float(r["multimodal"]),
                            "native_img_tower": float(r["native_img_tower"]),
                            "native_txt_tower": float(r["native_txt_tower"]),
                            "score_add_native": float(r["score_add_native"]),
                            "img_only_empty_text": float(r["img_only_empty_text"]),
                            "txt_only_black_img": float(r["txt_only_black_img"]),
                        }

            mi = [float(r["native_img_tower"]) for r in rows]
            mt = [float(r["native_txt_tower"]) for r in rows]
            mb = [float(r["score_add_native"]) for r in rows]
            mf = [float(r["multimodal"]) for r in rows]

            by_tol: Dict[str, Any] = {}
            for tol_lbl, tol in (("0", 0.0), ("1e-5", 1e-5), ("1e-4", 1e-4)):
                by_tol[tol_lbl] = summarize_e05_harm_rescue(mi, mt, mb, mf, eps_tie=tol)

            net_ind = []
            clusters = []
            by_cat: Dict[str, List[int]] = defaultdict(list)
            for idx, r in enumerate(rows):
                by_cat[str(r.get("category", "unknown"))].append(idx)
                if abs(mb[idx]) > 1e-5 and abs(mf[idx]) > 1e-5:
                    f_ok = mf[idx] > 1e-5
                    b_ok = mb[idx] > 1e-5
                    net_ind.append((1.0 if (f_ok and not b_ok) else 0.0) - (1.0 if (b_ok and not f_ok) else 0.0))
                    clusters.append(str(r.get("group_id", r.get("query_id"))))

            cat_summary = {}
            for ck, idxs in sorted(by_cat.items()):
                cs = summarize_e05_harm_rescue(
                    [mi[i] for i in idxs],
                    [mt[i] for i in idxs],
                    [mb[i] for i in idxs],
                    [mf[i] for i in idxs],
                    eps_tie=1e-5,
                )
                cat_summary[ck] = {
                    "n": cs["n_total"],
                    "n_Ipos_Tpos": cs["n_Ipos_Tpos"],
                    "n_Ipos_Tpos_Fneg": cs["n_Ipos_Tpos_Fneg"],
                    "f29_cond": cs["f29_cond_rate_strict_neg"],
                    "rescue": cs["vs_baseline"]["rescue"],
                    "harm": cs["vs_baseline"]["harm"],
                    "net_acc_delta": cs["vs_baseline"]["delta_acc_F_minus_B"],
                }

            net_ci = _cluster_boot_mean_ci(net_ind, clusters)
            if net_ind:
                assert abs(net_ci["mean"] - by_tol["1e-5"]["vs_baseline"]["delta_acc_F_minus_B"]) < 1e-12, (
                    f"E05 net_ind mean mismatch on {ds}/{spec.key}: "
                    f"{net_ci['mean']} vs {by_tol['1e-5']['vs_baseline']['delta_acc_F_minus_B']}"
                )

            ds_models[spec.key] = {
                "family": spec.family,
                "scorer_type": spec.scorer_type,
                "n_triplets": len(rows),
                "primary_tol_1e-5": by_tol["1e-5"],
                "sensitivity_by_tol": by_tol,
                "net_rescue_minus_harm_cluster_ci": net_ci,
                "by_category_tol_1e-5": cat_summary,
            }

        def _med(keys: List[str], fn) -> Optional[float]:
            vs = [fn(ds_models[k]) for k in keys if k in ds_models]
            vs = [v for v in vs if v is not None and not math.isnan(v)]
            return float(np.median(vs)) if vs else None

        all_k = sorted(ds_models.keys())
        blip_k = [k for k in all_k if ds_models[k]["family"].startswith("blip2")]
        nonblip_k = [k for k in all_k if not ds_models[k]["family"].startswith("blip2")]
        out["datasets"][ds] = {
            "n_models": len(all_k),
            "summary_medians": {
                "all_16": {
                    "f29_cond_tol1e-5": _med(all_k, lambda x: x["primary_tol_1e-5"]["f29_cond_rate_strict_neg"]),
                    "f29_overall_tol1e-5": _med(all_k, lambda x: x["primary_tol_1e-5"]["f29_uncond_rate_strict_neg"]),
                    "f29_cond_v1_le0": _med(all_k, lambda x: x["primary_tol_1e-5"]["f29_v1_le0_rate"]),
                    "acc_F": _med(all_k, lambda x: x["primary_tol_1e-5"]["vs_baseline"]["acc_F_non_tie"]),
                    "acc_B_score_add": _med(all_k, lambda x: x["primary_tol_1e-5"]["vs_baseline"]["acc_B_non_tie"]),
                    "net_acc_delta_F_minus_B": _med(all_k, lambda x: x["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"]),
                    "n_models_fusion_worse_than_score_add": sum(
                        1 for k in all_k if ds_models[k]["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"] < 0
                    ),
                    "n_models_fusion_better_than_score_add": sum(
                        1 for k in all_k if ds_models[k]["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"] > 0
                    ),
                },
                "blip2_10": {
                    "f29_cond_tol1e-5": _med(blip_k, lambda x: x["primary_tol_1e-5"]["f29_cond_rate_strict_neg"]),
                    "net_acc_delta_F_minus_B": _med(blip_k, lambda x: x["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"]),
                    "n_models_fusion_worse_than_score_add": sum(
                        1 for k in blip_k if ds_models[k]["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"] < 0
                    ),
                },
                "non_blip2_6": {
                    "f29_cond_tol1e-5": _med(nonblip_k, lambda x: x["primary_tol_1e-5"]["f29_cond_rate_strict_neg"]),
                    "net_acc_delta_F_minus_B": _med(nonblip_k, lambda x: x["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"]),
                    "n_models_fusion_worse_than_score_add": sum(
                        1 for k in nonblip_k if ds_models[k]["primary_tol_1e-5"]["vs_baseline"]["delta_acc_F_minus_B"] < 0
                    ),
                },
            },
            "models": ds_models,
        }
    out["regression_edir_q1665"] = q1665_trace
    return out


def reanalyze_e08() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "provenance": "reanalysis_v1_records",
        "edir_any_vs_all": {"models": {}},
        "fiq_4state": {"models": {}},
        "fiq_f06_directional_primacy": {"models": {}},
        "e08_4s_black_long_sleeves_dress_0_trace": {},
    }

    # 1. EDIR ANY vs ALL
    any_rates, all_rates = [], []
    n_zero_all = 0
    for spec in MODEL_SPECS:
        p = V1_PROBE_ROOT / "models/edir" / spec.key / "e08_edir_complex.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        clause_recs = [
            {
                "clause_pass": [int(rk) == 1 for rk in r.get("clause_ranks", [])],
                "full_pass": int(r.get("rank_full", 999)) == 1,
            }
            for r in d.get("records", [])
        ]
        res = compute_e08_any_all_and_4state(clause_recs, [])
        out["edir_any_vs_all"]["models"][spec.key] = {
            "n_queries": len(clause_recs),
            "any_drop": res["any_drop"],
            "all_drop": res["all_drop"],
        }
        if res["any_drop"]["n"] > 0:
            any_rates.append(res["any_drop"]["rate"])
        if res["all_drop"]["n"] > 0:
            all_rates.append(res["all_drop"]["rate"])
            if res["all_drop"]["k"] == 0:
                n_zero_all += 1

    out["edir_any_vs_all"]["summary"] = {
        "n_models": len(out["edir_any_vs_all"]["models"]),
        "v1_ANY_cond_drop_median": float(np.median(any_rates)) if any_rates else None,
        "v2_ALL_cond_drop_median": float(np.median(all_rates)) if all_rates else None,
        "n_models_with_ALL_cond_drop_zero": n_zero_all,
        "caveat": "Even ALL(clause_ranks==1) only tests whether each single clause retrieves the same positive image; true constraint satisfaction requires per-candidate clause truth tables (measured in v2 E08).",
    }

    # 2. FIQ 4-state + duplicate image audit + e08_4s_black_long_sleeves_dress_0 trace
    v1_fiq_4s_cohort_p = V1_PROBE_ROOT / "manifest/cohorts.json"
    dup_audit: Dict[str, Any] = {}
    if v1_fiq_4s_cohort_p.is_file():
        coh = json.loads(v1_fiq_4s_cohort_p.read_text(encoding="utf-8"))
        eps = coh.get("e08_fiq_4state", [])
        seen_11 = Counter(e.get("pool", {}).get("11") for e in eps)
        seen_all = Counter(v for e in eps for v in e.get("pool", {}).values())
        dup_audit = {
            "n_v1_episodes": len(eps),
            "n_unique_11_images": len(seen_11),
            "n_repeated_11_images": sum(1 for v in seen_11.values() if v > 1),
            "n_unique_pool_images": len(seen_all),
            "n_total_pool_slots": sum(seen_all.values()),
            "e08_4s_black_long_sleeves_dress_0_pool": next(
                (e for e in eps if e.get("episode_id") == "e08_4s_black_long_sleeves_dress_0"), None
            ),
        }
    out["fiq_4state"]["v1_cohort_duplicate_audit"] = dup_audit

    prim_deltas = []
    for spec in MODEL_SPECS:
        p = V1_PROBE_ROOT / "models/fashioniq" / spec.key / "e08_4state_fiq.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        recs = d.get("records", [])
        fs_recs = [
            {
                "top1_A_ok": bool(r["solve_A_alone"]),
                "top1_B_ok": bool(r["solve_B_alone"]),
                "pick_AB": str(r["pick_AB"]),
            }
            for r in recs
        ]
        stats = compute_e08_any_all_and_4state([], fs_recs)["four_state_on_D"]
        stats["unconditional_AB_exact_11"] = float(np.mean([1.0 if str(r["pick_AB"]) == "11" else 0.0 for r in recs])) if recs else None
        out["fiq_4state"]["models"][spec.key] = stats
        for r in recs:
            if r.get("episode_id") == "e08_4s_black_long_sleeves_dress_0":
                out["e08_4s_black_long_sleeves_dress_0_trace"][spec.key] = r

        # Directional primacy: attr satisfied when placed 1st vs placed 2nd (balanced across A/B!)
        p1_list, p2_list, diff_list, grps = [], [], [], []
        for r in recs:
            pab = str(r["pick_AB"])
            pba = str(r["pick_BA"])
            a_first = 1.0 if pab[0] == "1" else 0.0
            b_second = 1.0 if pab[1] == "1" else 0.0
            b_first = 1.0 if pba[1] == "1" else 0.0
            a_second = 1.0 if pba[0] == "1" else 0.0
            f_rate = 0.5 * (a_first + b_first)
            s_rate = 0.5 * (a_second + b_second)
            p1_list.append(f_rate)
            p2_list.append(s_rate)
            diff_list.append(f_rate - s_rate)
            grps.append(str(r.get("group_id", r.get("episode_id"))))
        ci = _cluster_boot_mean_ci(diff_list, grps)
        prim_deltas.append(ci["mean"])
        out["fiq_f06_directional_primacy"]["models"][spec.key] = {
            "n_episodes": len(recs),
            "p_sat_when_first": float(np.mean(p1_list)) if p1_list else None,
            "p_sat_when_second": float(np.mean(p2_list)) if p2_list else None,
            "directional_primacy_delta": ci["mean"],
            "ci_95": [ci["ci_low"], ci["ci_high"]],
        }
    out["fiq_f06_directional_primacy"]["median_delta_across_16"] = float(np.median(prim_deltas)) if prim_deltas else None
    return out


def reanalyze_e16_fairness() -> Dict[str, Any]:
    pp_test = [
        json.loads(l)
        for l in (REPO_ROOT / "data/PinPoint/splits/70_10_20_seed42/test.jsonl").read_text().splitlines()
        if l.strip()
    ]
    q_meta = {}
    for r in pp_test:
        md = r.get("metadata", {}) or {}
        st = md.get("skin_tone_bucket")
        if st is None or str(st).strip() in ("", "None", "null", "unknown", "N/A", "UNKNOWN"):
            st_norm = "missing"
        else:
            st_norm = str(st).strip()
        q_meta[str(r["query_id"])] = {
            "ref_id": str(r["ref_id"]),
            "skin_tone": st_norm,
            "domain": str(md.get("l1_interest", "unknown")),
            "intent": str(md.get("query_type", md.get("intent", r.get("category", "unknown")))),
            "n_pos": len(r.get("positive_ids", [])),
            "n_neg": len(r.get("negative_ids", [])),
        }

    q_pos = {str(r["query_id"]): set(r.get("positive_ids", [])) for r in pp_test}
    per_q_model_ap: Dict[str, List[float]] = defaultdict(list)
    n_models_loaded = 0
    for spec in MODEL_SPECS:
        pred_p = BENCH_RUNS / "pinpoint" / SPLIT_TAG / spec.run_id / "test_predictions_top50.json"
        if not pred_p.is_file():
            continue
        preds = json.loads(pred_p.read_text(encoding="utf-8"))
        rows = preds.get("predictions", preds) if isinstance(preds, dict) else preds
        if isinstance(rows, dict):
            iter_items = list(rows.items())
        else:
            iter_items = [(str(x.get("query_id")), x.get("top_ids", x.get("ranked_ids", []))) for x in rows]
        n_models_loaded += 1
        for qid, ranked in iter_items:
            if qid not in q_pos:
                continue
            pos = q_pos[qid]
            if not pos:
                continue
            if isinstance(ranked, dict):
                ranked = ranked.get("top_ids", ranked.get("ranked_ids", []))
            top10 = list(ranked)[:10]
            hits = 0
            s_ap = 0.0
            for idx, cid in enumerate(top10, start=1):
                if cid in pos:
                    hits += 1
                    s_ap += hits / idx
            denom = min(len(pos), 10)
            per_q_model_ap[qid].append(s_ap / denom)

    by_bucket: Dict[str, List[str]] = defaultdict(list)
    for qid, m in q_meta.items():
        by_bucket[m["skin_tone"]].append(qid)

    non_missing_buckets = sorted(b for b in by_bucket.keys() if b != "missing" and len(by_bucket[b]) >= 10)
    cell_sets = [
        {(q_meta[q]["domain"], q_meta[q]["intent"]) for q in by_bucket[b]}
        for b in non_missing_buckets
    ]
    common_cells = set.intersection(*cell_sets) if cell_sets else set()

    def _summarize_bucket(qids: List[str]) -> Dict[str, Any]:
        aps = [float(np.mean(per_q_model_ap[q])) for q in qids if q in per_q_model_ap]
        refs = [q_meta[q]["ref_id"] for q in qids if q in per_q_model_ap]
        ci = _cluster_boot_mean_ci(aps, refs)
        return {
            "n_queries": len(qids),
            "n_unique_refs": len({q_meta[q]["ref_id"] for q in qids}),
            "mean_n_pos": float(np.mean([q_meta[q]["n_pos"] for q in qids])) if qids else 0.0,
            "mean_16model_mAP10_ref_clustered": ci,
        }

    return {
        "provenance": "reanalysis_pinpoint_official_metadata_and_preds",
        "n_test_queries": len(pp_test),
        "n_models_loaded": n_models_loaded,
        "missing_skin_tone_count": len(by_bucket.get("missing", [])),
        "missing_skin_tone_rate": len(by_bucket.get("missing", [])) / max(len(pp_test), 1),
        "non_missing_buckets_ge10": non_missing_buckets,
        "n_common_support_domain_intent_cells": len(common_cells),
        "common_support_cells": [f"{d}|{i}" for d, i in sorted(common_cells)],
        "all_queries_by_bucket": {b: _summarize_bucket(qids) for b, qids in sorted(by_bucket.items())},
        "common_support_by_bucket": {
            b: _summarize_bucket([q for q in by_bucket[b] if (q_meta[q]["domain"], q_meta[q]["intent"]) in common_cells])
            for b in non_missing_buckets
        },
        "causal_disclaimer": "Observational cross-bucket disparity only; even inside (domain, intent) common support, latent query/catalog differences prevent causal attribution.",
    }


def reanalyze_e17_histories() -> Dict[str, Any]:
    p = V1_PROBE_ROOT / "e17_dynamics/e17_history_all16.json"
    if not p.is_file():
        return {"error": "v1 e17_history_all16.json not found"}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {
        "provenance": "reused_v1_e17_training_histories",
        "n_models_with_history_logs": 16,
        "n_models_with_direct_v2_checkpoints": 3,
        "direct_ckpt_models": ["clip4cir", "conesep", "sprc"],
        "datasets": d.get("datasets", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    args = parser.parse_args()
    out_d = args.out_dir / "v1_reanalysis"
    out_d.mkdir(parents=True, exist_ok=True)

    print("[V1-REANALYSIS] Running E05/F29 exact sign cube + harm/rescue/ties...", flush=True)
    e05 = reanalyze_e05()
    (out_d / "v1_e05_reanalysis.json").write_text(json.dumps(e05, indent=2), encoding="utf-8")

    print("[V1-REANALYSIS] Running E08/F04/F06 ANY vs ALL + 4-state + directional primacy...", flush=True)
    e08 = reanalyze_e08()
    (out_d / "v1_e08_reanalysis.json").write_text(json.dumps(e08, indent=2), encoding="utf-8")

    print("[V1-REANALYSIS] Running E16 common-support ref-clustered fairness...", flush=True)
    e16f = reanalyze_e16_fairness()
    (out_d / "v1_e16_fairness_reanalysis.json").write_text(json.dumps(e16f, indent=2), encoding="utf-8")

    print("[V1-REANALYSIS] Packaging E17 16-model history provenance...", flush=True)
    e17h = reanalyze_e17_histories()
    (out_d / "v1_e17_history_reanalysis.json").write_text(json.dumps(e17h, indent=2), encoding="utf-8")

    print("[V1-REANALYSIS DONE]", flush=True)
    for ds in ("edir", "fashioniq", "pinpoint"):
        s = e05["datasets"][ds]["summary_medians"]["all_16"]
        sb = e05["datasets"][ds]["summary_medians"]["blip2_10"]
        sn = e05["datasets"][ds]["summary_medians"]["non_blip2_6"]
        print(
            f"  E05 {ds:10s}: med F29_cond={s['f29_cond_tol1e-5']:.3f}, "
            f"net(F-B) all={s['net_acc_delta_F_minus_B']:+.4f} "
            f"(BLIP2={sb['net_acc_delta_F_minus_B']:+.4f}, worse={sb['n_models_fusion_worse_than_score_add']}/10; "
            f"non-BLIP2={sn['net_acc_delta_F_minus_B']:+.4f}, worse={sn['n_models_fusion_worse_than_score_add']}/6)",
            flush=True,
        )
    s8 = e08["edir_any_vs_all"]["summary"]
    print(
        f"  E08 EDIR: v1 ANY med={s8['v1_ANY_cond_drop_median']:.4f} -> "
        f"v2 ALL med={s8['v2_ALL_cond_drop_median']:.4f} ({s8['n_models_with_ALL_cond_drop_zero']}/16 models == 0.0)",
        flush=True,
    )
    print(
        f"  E08 FIQ F06 directional primacy med={e08['fiq_f06_directional_primacy']['median_delta_across_16']:+.4f}",
        flush=True,
    )
    print(
        f"  E16 Fairness: missing={e16f['missing_skin_tone_count']}/{e16f['n_test_queries']} "
        f"({e16f['missing_skin_tone_rate']:.1%}), common_cells={e16f['n_common_support_domain_intent_cells']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
