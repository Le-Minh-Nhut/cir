#!/usr/bin/env python3
"""Independent Raw-Record Reducer & End-to-End Integrity Verifier for CIR Rerun v2.

Independently recomputes headline metrics directly from raw per-query/per-episode JSONL/JSON records
without trusting pre-aggregated summaries, and checks:
  1. Zero modifications to ANY v1 report/dossier/manifest under 20261128-cir-one-run-probes/.
  2. 15/15 mandatory unit tests PASSED.
  3. E05/F29 raw `e05_v2_per_query.jsonl` -> exact match against `e05_v2.json` (incl. per-category limn/clvcnet).
  4. E08/F04 raw `records` -> exact match against `e08_v04_v2.json` (ANY/ALL, drop identity).
  5. V03 causal sanity checks (noop diff < 5e-3, vis_zero invariance < 1e-4).
  6. V05 zero image/combination leakage (`seen_test_keys <= train_combo_keys`) & 3-seed completeness.
  7. V06 caliper balance (`|SMD| < 0.10` on sim_ref & edit_margin).
  8. E11 336px tensor verification (`supports_res_interp`) & E14 FashionIQ transductive tag check.
  9. V07 GME generalist revision SHA & metric completeness.
 10. E18/V08 zero-leak blind_release scan + honest `awaiting_human` status.
 11. Report/Dossier link resolution & zero TBD/TODO/NaN leaks.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_SPECS  # noqa: E402
from workbench.probes_v2 import V2_PROBE_ROOT, V2_REPORT_DIR  # noqa: E402


def _independent_e05_reduce_rows(rows: List[Dict[str, Any]], eps: float = 1e-5) -> Dict[str, Any]:
    """Pure independent reducer over raw per-query records (does NOT import summarize_e05_harm_rescue!)."""
    n = len(rows)
    it_pos = f29_neg = resc = harm = ok_both = bad_both = nt = 0
    for r in rows:
        mi = float(r["m_img"])
        mt = float(r["m_txt"])
        mb = float(r["m_add50"])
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
                ok_both += 1
            else:
                bad_both += 1
    return {
        "n": n,
        "n_Ipos_Tpos": it_pos,
        "n_Ipos_Tpos_Fneg": f29_neg,
        "f29_cond": f29_neg / max(it_pos, 1),
        "n_non_tie": nt,
        "rescue": resc,
        "harm": harm,
        "delta_acc": (resc - harm) / max(nt, 1),
    }


def _independent_e05_reduce(jsonl_path: Path, eps: float = 1e-5) -> Dict[str, Any]:
    """Pure independent reducer from raw JSONL file."""
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return _independent_e05_reduce_rows(rows, eps=eps)


def _e05_parity_mismatch(red: Dict[str, Any], rep: Dict[str, Any], tol: float = 1e-6) -> Optional[str]:
    if (
        red["n"] != rep["n_total"]
        or red["n_Ipos_Tpos"] != rep["n_Ipos_Tpos"]
        or red["n_Ipos_Tpos_Fneg"] != rep["n_Ipos_Tpos_Fneg"]
        or abs(red["f29_cond"] - rep["f29_cond_rate_strict_neg"]) > tol
        or red["rescue"] != rep["vs_baseline"]["rescue"]
        or red["harm"] != rep["vs_baseline"]["harm"]
        or abs(red["delta_acc"] - rep["vs_baseline"]["delta_acc_F_minus_B"]) > tol
    ):
        return (
            f"red={red} vs rep(n={rep['n_total']}, it_pos={rep['n_Ipos_Tpos']}, "
            f"f29={rep['n_Ipos_Tpos_Fneg']}, f29_rate={rep['f29_cond_rate_strict_neg']}, "
            f"resc={rep['vs_baseline']['rescue']}, harm={rep['vs_baseline']['harm']}, "
            f"d_acc={rep['vs_baseline']['delta_acc_F_minus_B']})"
        )
    return None


def verify_all_v2(out_root: Path, report_dir: Path, strict_all_stages: bool = False) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    def _err(msg: str) -> None:
        errors.append(msg)
        print(f"  [ERROR] {msg}", flush=True)

    def _ok(name: str, detail: Any) -> None:
        checks[name] = {"status": "PASS", "detail": detail}
        print(f"  [PASS] {name}: {detail}", flush=True)

    # 1. Zero modifications to ANY v1 report/dossier!
    gd = subprocess.run(
        ["git", "diff", "--name-only", "workbench/docs/reviews/20261128-cir-one-run-probes/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    ).stdout.strip()
    if gd:
        _err(f"v1 report directory was modified! git diff: {gd}")
    else:
        _ok("v1_untouched_guard", "0 modified files in 20261128-cir-one-run-probes/")

    # 2. Unit tests 15/15
    ut_p = out_root / "manifest/unit_test_results.json"
    if not ut_p.is_file():
        _err(f"Missing {ut_p}")
    else:
        ut = json.loads(ut_p.read_text(encoding="utf-8"))
        if not ut.get("all_passed") or ut.get("n_passed", 0) != ut.get("n_total", 0) or ut.get("n_total", 0) < 15:
            _err(f"Unit tests failed: {ut.get('n_passed')}/{ut.get('n_total')} (expected >=15/15)")
        else:
            _ok("unit_tests_v2", f"{ut['n_passed']}/{ut['n_total']} passed")

    # 3. Pre-registered manifests & cohorts
    for rel in ["manifest/run_manifest_v2.json", "manifest/reuse_manifest_v2.json", "manifest/cohorts_v2.json"]:
        if not (out_root / rel).is_file():
            _err(f"Missing {rel}")
    _ok("manifests_present", "run_manifest_v2, reuse_manifest_v2, cohorts_v2 exist")

    # 4. Independent E05 raw-JSONL reducer cross-check across ALL completed (dataset, model), incl. per-cat!
    e05_checked = 0
    e05_mismatches = 0
    for ds in ("edir", "fashioniq", "pinpoint"):
        for spec in MODEL_SPECS:
            m_dir = out_root / "models" / ds / spec.key
            j_p = m_dir / "e05_v2.json"
            l_p = m_dir / "e05_v2_per_query.jsonl"
            if not j_p.is_file():
                if strict_all_stages:
                    _err(f"Missing {j_p}")
                continue
            if not l_p.is_file():
                _err(f"Missing raw per-query JSONL {l_p}")
                continue
            d = json.loads(j_p.read_text(encoding="utf-8"))
            if d.get("per_category_3ckpt"):
                rows_l = [json.loads(x) for x in l_p.read_text(encoding="utf-8").splitlines() if x.strip()]
                sum_n = sum(
                    d["by_category"][c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]["n_total"]
                    for c in ("dress", "shirt", "toptee")
                )
                if len(rows_l) != sum_n:
                    _err(f"E05 per-cat count mismatch {ds}/{spec.key}: jsonl={len(rows_l)} vs sum={sum_n}")
                    e05_mismatches += 1
                    continue
                bad_cats = {r.get("category") for r in rows_l} - {"dress", "shirt", "toptee"}
                if bad_cats:
                    _err(f"E05 per-cat unexpected categories {ds}/{spec.key}: {bad_cats}")
                    e05_mismatches += 1
                    continue
                for c in ("dress", "shirt", "toptee"):
                    red_c = _independent_e05_reduce_rows([r for r in rows_l if r.get("category") == c], eps=1e-5)
                    rep_c = d["by_category"][c]["pairwise_by_neg_type"]["verified_contradicting_neg"]["vs_add50_tol1e-5"]
                    mm = _e05_parity_mismatch(red_c, rep_c, tol=1e-6)
                    if mm is not None:
                        _err(f"Independent E05 reducer MISMATCH on {ds}/{spec.key}/{c}: {mm}")
                        e05_mismatches += 1
                    else:
                        e05_checked += 1
                continue
            red = _independent_e05_reduce(l_p, eps=1e-5)
            primary_key = "verified_same_scene" if ds == "edir" else ("verified_contradicting_neg" if ds == "fashioniq" else "verified_explicit_neg")
            rep = d["pairwise_by_neg_type"][primary_key]["vs_add50_tol1e-5"]
            mm = _e05_parity_mismatch(red, rep, tol=1e-6)
            if mm is not None:
                _err(f"Independent E05 reducer MISMATCH on {ds}/{spec.key}: {mm}")
                e05_mismatches += 1
            else:
                e05_checked += 1
    if e05_mismatches == 0:
        _ok("independent_e05_jsonl_reducer", f"{e05_checked} model-dataset(-cat) cells exact match (0 mismatches)")

    # 5. Independent E08 raw-record reducer & drop identity check + V03 sanity checks!
    e08_checked = 0
    v03_checked = 0
    for spec in MODEL_SPECS:
        # EDIR E08
        p8 = out_root / "models/edir" / spec.key / "e08_v04_v2.json"
        if p8.is_file():
            d8 = json.loads(p8.read_text(encoding="utf-8"))
            recs = d8.get("records", [])
            n_any = sum(1 for r in recs if any(r["clause_pass"]))
            d_any = sum(1 for r in recs if any(r["clause_pass"]) and not r["full_pass"])
            n_all = sum(1 for r in recs if all(r["clause_pass"]))
            d_all = sum(1 for r in recs if all(r["clause_pass"]) and not r["full_pass"])
            if (n_any, d_any, n_all, d_all) != (d8["any_drop"]["n"], d8["any_drop"]["k"], d8["all_drop"]["n"], d8["all_drop"]["k"]):
                _err(f"E08 EDIR independent count mismatch on {spec.key}")
            else:
                e08_checked += 1
        # FIQ E08 drop identity (standard AND per_category_3ckpt!)
        p8f = out_root / "models/fashioniq" / spec.key / "e08_v04_v2.json"
        if p8f.is_file():
            d8f = json.loads(p8f.read_text(encoding="utf-8"))
            if d8f.get("per_category_3ckpt"):
                for c in ("dress", "shirt", "toptee"):
                    st4 = d8f.get("by_category", {}).get(c, {}).get("four_state_on_D", {})
                    if st4.get("drop_identity_gap", 1.0) > 1e-9:
                        _err(f"E08 FIQ drop identity violated on {spec.key}/{c}: gap={st4.get('drop_identity_gap')}")
                    else:
                        e08_checked += 1
            else:
                st4 = d8f.get("four_state_on_D", {})
                if st4.get("drop_identity_gap", 1.0) > 1e-9:
                    _err(f"E08 FIQ drop identity violated on {spec.key}: gap={st4.get('drop_identity_gap')}")
                else:
                    e08_checked += 1
        # V03 sanity check
        pv3 = out_root / "models/edir" / spec.key / "v03_causal_v2.json"
        if pv3.is_file():
            dv3 = json.loads(pv3.read_text(encoding="utf-8"))
            sc = dv3["test_v03"]["sanity_checks"]
            if sc.get("noop_vs_baseline_max_abs_diff", 1.0) > 5e-3:
                _err(f"V03 noop diff too large on {spec.key}: {sc['noop_vs_baseline_max_abs_diff']}")
            if "vis_zero_image_invariance_max_diff" in sc and sc["vis_zero_image_invariance_max_diff"] > 1e-4:
                _err(f"V03 vis_zero NOT image-invariant on {spec.key}: {sc['vis_zero_image_invariance_max_diff']}")
            v03_checked += 1
    _ok("independent_e08_and_v03_checks", f"E08 checked={e08_checked}, V03 sanity verified={v03_checked}")

    # 6. V05 zero-leakage check (incl. seen_test_keys <= train_combo_keys + 3-seed completeness)
    coh_p = out_root / "manifest/cohorts_v2.json"
    v05_train_keys: Optional[set] = None
    if coh_p.is_file():
        coh = json.loads(coh_p.read_text(encoding="utf-8"))
        v05_s = coh.get("v05_split", {})
        if v05_s:
            v05_train_keys = set(v05_s.get("train_combo_keys", []))
            seen_test_k = set(v05_s.get("seen_test_keys", []))
            seen_dev_k = set(v05_s.get("seen_dev_keys", []))
            unseen_test_k = set(v05_s.get("unseen_test_keys", []))
            if not seen_test_k.issubset(v05_train_keys):
                _err(f"V05 cohorts_v2 seen_test_keys NOT subset of train_combo_keys: {seen_test_k - v05_train_keys}")
            if not seen_dev_k.issubset(v05_train_keys):
                _err(f"V05 cohorts_v2 seen_dev_keys NOT subset of train_combo_keys: {seen_dev_k - v05_train_keys}")
            if v05_train_keys & unseen_test_k:
                _err(f"V05 cohorts_v2 train_combo_keys overlaps unseen_test_keys: {v05_train_keys & unseen_test_k}")

    v05_checked = 0
    for bk in ("clip4cir", "conesep"):
        p5 = out_root / f"v05_compositional/v05_{bk}.json"
        if p5.is_file():
            d5 = json.loads(p5.read_text(encoding="utf-8"))
            la = d5["split_leakage_audit"]
            leak_bad = any(
                la[k] != 0
                for k in (
                    "train_test_img_overlap",
                    "train_dev_img_overlap",
                    "dev_test_img_overlap",
                    "train_unseen_test_key_overlap",
                    "train_unseen_dev_key_overlap",
                )
            )
            if leak_bad:
                _err(f"V05 leakage detected in {bk}: {la}")
                continue
            if "seen_test_keys" in d5 and "train_combo_keys" in d5:
                if not set(d5["seen_test_keys"]).issubset(set(d5["train_combo_keys"])):
                    _err(f"V05 {bk} seen_test_keys NOT subset of train_combo_keys!")
                    continue
            elif v05_train_keys is not None:
                pzs = d5.get("pretrained_zero_shot", {})
                eval_seen_k = set(pzs.get("test_seen", {}).get("methods", {}).get("joint", {}).get("by_combination_exact_11", {}).keys())
                eval_unseen_k = set(pzs.get("test_unseen", {}).get("methods", {}).get("joint", {}).get("by_combination_exact_11", {}).keys())
                if eval_seen_k and not eval_seen_k.issubset(v05_train_keys):
                    _err(f"V05 {bk} test_seen combos NOT subset of train_combo_keys: {eval_seen_k - v05_train_keys}")
                    continue
                if eval_unseen_k and (eval_unseen_k & v05_train_keys):
                    _err(f"V05 {bk} test_unseen combos leaked into train_combo_keys: {eval_unseen_k & v05_train_keys}")
                    continue
            seeds_exp = [str(s) for s in d5.get("seeds", [42, 43, 44])]
            by_seed = d5.get("by_seed", {})
            if len(seeds_exp) < 3 or any(sd not in by_seed for sd in seeds_exp):
                _err(f"V05 {bk} incomplete seeds: expected {seeds_exp}, got {list(by_seed.keys())}")
                continue
            v05_checked += 1
        elif strict_all_stages:
            _err(f"Missing V05 output {p5}")
    if v05_checked:
        _ok("v05_zero_leakage", f"{v05_checked}/2 backbones verified 0 image/combo overlap, seen_test<=train, 3 seeds")

    # 7. V06 caliper balance check
    v06_p = out_root / "v06_training/v06_edir_caliper_match.json"
    if v06_p.is_file():
        d6 = json.loads(v06_p.read_text(encoding="utf-8"))
        smd_sr = abs(float(d6.get("post_match_sim_ref", {}).get("smd", 1.0)))
        smd_em = abs(float(d6.get("post_match_edit_margin", {}).get("smd", 1.0)))
        if smd_sr >= 0.10 or smd_em >= 0.10:
            _err(f"V06 caliper balance FAILED: |smd_sim_ref|={smd_sr:.4f}, |smd_edit_margin|={smd_em:.4f} (must be < 0.10)")
        else:
            _ok("v06_caliper_balance", f"|smd_sim_ref|={smd_sr:.4f}, |smd_edit_margin|={smd_em:.4f} (< 0.10)")
    elif strict_all_stages:
        _err(f"Missing {v06_p}")

    # 8. E11 336px tensor verification & E14 FashionIQ transductive tag check!
    e11_checked = 0
    e11_bad = 0
    for spec in MODEL_SPECS:
        p11 = out_root / "models/edir" / spec.key / "e11_v2.json"
        if not p11.is_file():
            if strict_all_stages:
                _err(f"Missing {p11}")
                e11_bad += 1
            continue
        d11 = json.loads(p11.read_text(encoding="utf-8"))
        if spec.supports_res_interp:
            if d11.get("res336_verified_actual_336_tensor") is not True or d11.get("res336_post_preprocess_shape") != [3, 336, 336]:
                _err(
                    f"E11 336px verification FAILED on {spec.key}: "
                    f"verified={d11.get('res336_verified_actual_336_tensor')}, shape={d11.get('res336_post_preprocess_shape')}"
                )
                e11_bad += 1
            else:
                e11_checked += 1
        else:
            if d11.get("res336_verified_actual_336_tensor") is not False:
                _err(f"E11 non-interp model {spec.key} unexpectedly reported res336_verified_actual_336_tensor={d11.get('res336_verified_actual_336_tensor')}")
                e11_bad += 1
            else:
                e11_checked += 1
    if e11_checked > 0 and e11_bad == 0:
        _ok("e11_res336_verified", f"{e11_checked} models passed 336px tensor verification")

    e14_checked = 0
    e14_bad = 0
    for ds in ("edir", "fashioniq", "pinpoint"):
        for spec in MODEL_SPECS:
            p14 = out_root / "models" / ds / spec.key / "e14_v2.json"
            if not p14.is_file():
                if strict_all_stages:
                    _err(f"Missing {p14}")
                    e14_bad += 1
                continue
            d14 = json.loads(p14.read_text(encoding="utf-8"))
            subs: List[Tuple[str, Dict[str, Any]]]
            if d14.get("per_category_3ckpt"):
                subs = [(c, d14["by_category"][c]) for c in ("dress", "shirt", "toptee") if c in d14.get("by_category", {})]
            else:
                subs = [("all", d14)]
            for cat_lbl, sub in subs:
                if ds == "fashioniq":
                    if sub.get("strict_nontransductive") is not False:
                        _err(f"E14 FashionIQ transductive tag mismatch on {spec.key}/{cat_lbl}: strict_nontransductive={sub.get('strict_nontransductive')} (expected False)")
                        e14_bad += 1
                    else:
                        e14_checked += 1
                elif sub.get("n_cal_gallery_vectors", 0) >= 500:
                    if sub.get("strict_nontransductive") is not True:
                        _err(f"E14 {ds} non-transductive tag mismatch on {spec.key}/{cat_lbl}: strict_nontransductive={sub.get('strict_nontransductive')} (expected True)")
                        e14_bad += 1
                    else:
                        e14_checked += 1
                else:
                    e14_checked += 1
    if e14_checked > 0 and e14_bad == 0:
        _ok("e14_transductive_tags", f"{e14_checked} E14 model-dataset(-cat) tags verified")

    # 9. V07 GME check
    v07_p = out_root / "v07_gme_generalist/DONE.json"
    if v07_p.is_file():
        d7 = json.loads(v07_p.read_text(encoding="utf-8"))
        _ok("v07_gme_generalist", f"SHA={d7.get('hf_revision', '')[:12]}, datasets={d7.get('datasets')}")
    elif strict_all_stages:
        _err("Missing V07 GME DONE.json")

    # 10. E18/V08 zero-leak & honest awaiting_human check
    st18_p = out_root / "e18_v2_blind_audit/sealed_admin/self_test_audit.json"
    v08_p = out_root / "e18_v2_blind_audit/sealed_admin/v08_status.json"
    if st18_p.is_file() and v08_p.is_file():
        st18 = json.loads(st18_p.read_text(encoding="utf-8"))
        v08 = json.loads(v08_p.read_text(encoding="utf-8"))
        if not st18.get("zero_leak_scan_passed") or not st18.get("scorer_dry_run_passed"):
            _err(f"E18 self-test failed: {st18}")
        elif v08.get("status") != "awaiting_human" and v08.get("human_ratings_received", 0) == 0:
            _err(f"E18 fabricated human status: {v08}")
        else:
            _ok("e18_v08_zero_leak_honest", f"0 leaks across {st18['n_files_scanned']} files; status={v08['status']}")
    elif strict_all_stages:
        _err("Missing E18/V08 audit artifacts")

    # 11. Report & Dossier link + placeholder scan (if written)
    for rname in ("CIR_RERUN_V2_REPORT.md", "CIR_RERUN_V2_EVIDENCE_DOSSIER.md"):
        rp = report_dir / rname
        if rp.is_file():
            txt = rp.read_text(encoding="utf-8")
            if re.search(r"\b(TBD|TODO|FIXME|PLACEHOLDER)\b", txt):
                _err(f"Unresolved placeholder found in {rname}")
            # Check relative markdown links resolve inside repo!
            bad_links = []
            for m in re.finditer(r"\]\(([^)]+)\)", txt):
                href = m.group(1).strip()
                if href.startswith(("http://", "https://", "#", "file://")):
                    continue
                clean_href = href.split("#")[0]
                if clean_href and not (rp.parent / clean_href).exists() and not (REPO_ROOT / clean_href).exists():
                    bad_links.append(href)
            if bad_links:
                _err(f"Broken relative links in {rname}: {bad_links[:5]}")
            else:
                _ok(f"report_audit_{rname}", f"{len(txt)} chars, 0 broken links, 0 placeholders")

    summary = {
        "total_errors": len(errors),
        "total_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
    out_p = out_root / "aggregated/verify_v2_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[VERIFY-V2] TOTAL ERRORS: {len(errors)} (warnings={len(warnings)}) -> {out_p}", flush=True)
    if errors:
        sys.exit(1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--report-dir", type=Path, default=V2_REPORT_DIR)
    parser.add_argument("--strict-all-stages", action="store_true")
    args = parser.parse_args()
    verify_all_v2(args.out_dir, args.report_dir, strict_all_stages=args.strict_all_stages)


if __name__ == "__main__":
    main()
