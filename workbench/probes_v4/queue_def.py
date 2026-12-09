"""Finite concrete DAG definition expanding J00-J16 for CIR One-Run v4."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from workbench.probes_v4 import (
    CTL_PYTHON,
    EDIR_SPLIT,
    FIQ_DIR,
    GME_LOCAL_SNAPSHOT,
    GME_PYTHON,
    PP_SPLIT,
    PROTOCOL_VERSION,
    REPO_ROOT,
    RUN_ROOT,
    V2_ROOT,
    V3_ROOT,
    sha256_file,
)
from workbench.probes_v4.specs import JobSpec, ResourceSpec

try:
    from workbench.probes.cohort import MODEL_BY_KEY
except Exception:
    MODEL_BY_KEY = {}


def _safe_file_sha(p: Path) -> str:
    if p.is_file():
        return sha256_file(p)[0]
    return "MISSING"


def _core_input_hashes() -> Dict[str, str]:
    return {
        "edir_test_jsonl": _safe_file_sha(EDIR_SPLIT / "test.jsonl"),
        "edir_val_jsonl": _safe_file_sha(EDIR_SPLIT / "val.jsonl"),
        "edir_train_jsonl": _safe_file_sha(EDIR_SPLIT / "train.jsonl"),
        "edir_corpus_full": _safe_file_sha(EDIR_SPLIT / "corpus_full.jsonl"),
        "pp_test_jsonl": _safe_file_sha(PP_SPLIT / "test.jsonl"),
        "pp_val_jsonl": _safe_file_sha(PP_SPLIT / "val.jsonl"),
        "pp_train_jsonl": _safe_file_sha(PP_SPLIT / "train.jsonl"),
        "pp_corpus_full": _safe_file_sha(PP_SPLIT / "corpus_full.jsonl"),
        "v3_manifest": _safe_file_sha(REPO_ROOT / "workbench/docs/reviews/20261201-cir-failure-validation-v3/run_manifest_v3.json"),
        "v2_cohorts": _safe_file_sha(V2_ROOT / "manifest/cohorts_v2.json"),
    }


def _model_py(model_key: str) -> str:
    spec = MODEL_BY_KEY.get(model_key)
    if spec is not None:
        return str(spec.python)
    fallback = {
        "clip4cir": str(REPO_ROOT / "workbench/envs/clip4cir310-sm120-pep610/bin/python"),
        "conesep": str(REPO_ROOT / "workbench/envs/ilearn39-adapted/bin/python"),
        "sprc": str(REPO_ROOT / "workbench/envs/sprc310-sm120/bin/python"),
        "dcnet": str(REPO_ROOT / "workbench/envs/dcnet310-sm120/bin/python"),
    }
    return fallback[model_key]


def build_v4_queue(
    run_root: Path = RUN_ROOT,
    human_labels_path: Optional[Path] = None,
    direct_labels_path: Optional[Path] = None,
) -> List[JobSpec]:
    """Construct the exact expanded finite DAG for J00..J16."""
    r = Path(run_root)
    hl_args = ["--human-labels-path", str(human_labels_path)] if human_labels_path is not None else []
    dl_args = ["--direct-labels-path", str(direct_labels_path)] if direct_labels_path is not None else []
    base_hashes = _core_input_hashes()
    shared_code = [
        str(REPO_ROOT / "workbench/probes_v4/__init__.py"),
        str(REPO_ROOT / "workbench/probes_v4/specs.py"),
        str(REPO_ROOT / "workbench/probes_v4/cache_validator.py"),
        str(REPO_ROOT / "workbench/probes_v4/queue_def.py"),
    ]
    adapter_code = [
        str(REPO_ROOT / "workbench/probes/cohort.py"),
        str(REPO_ROOT / "workbench/probes/model_adapter.py"),
        str(REPO_ROOT / "workbench/probes/train_arms.py"),
    ]
    gme_snap = str(GME_LOCAL_SNAPSHOT)

    jobs: List[JobSpec] = []

    # ------------------------------------------------------------------
    # J00: Preflight, Input/Queue Lock, Smoke & Resource Estimate
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j00_preflight",
            group_id="J00",
            question="Verify local codebase, lock inputs/DAG, validate label gate, run operational smoke benchmarks and estimate runtime/VRAM/disk.",
            F_ids=["F01-F29"],
            priority="P0",
            dependencies=[],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="manifest_inventory",
            config={"skip_smoke": False},
            protocol=PROTOCOL_VERSION,
            cohort="all_splits_and_manifest",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.2, est_minutes=6.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j00_preflight", "--run-root", str(r)],
            timeout_sec=1800,
            heartbeat_sec=300,
            output_paths=[
                str(r / "manifest/preflight.json"),
                str(r / "manifest/available_artifacts.json"),
                str(r / "manifest/missing_inputs.csv"),
                str(r / "manifest/missing_image_axis_labels.csv"),
                str(r / "manifest/queue.lock.json"),
                str(r / "manifest/resource_estimate.md"),
                str(r / "manifest/section_b_audit.json"),
                str(r / "manifest/v06_edir_all_sibling_support.json"),
                str(r / "manifest/j13_domain_lock.json"),
            ],
            output_schema={
                "preflight.json": ["run_id", "git", "status", "smoke"],
                "available_artifacts.json": ["specialists", "gme_2b", "probe_runs", "labels"],
                "missing_inputs.csv": ["artifact_group", "item_id", "status", "reason"],
                "missing_image_axis_labels.csv": ["split", "image_id", "axis", "current_status"],
                "queue.lock.json": ["run_id", "protocol_version", "jobs", "expanded_subrun_counts"],
                "section_b_audit.json": ["findings"],
                "v06_edir_all_sibling_support.json": ["retained_query_ids", "smd_summary"],
                "j13_domain_lock.json": ["domain_a", "domain_b", "train_counts"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"missing_image_axis_labels.csv": 1}},
            primary_metrics=["smoke_ok", "disk_headroom_gb"],
            contrasts=["pre_edit_inventory_vs_actual_disk"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j00_preflight.py")],
        )
    )

    # ------------------------------------------------------------------
    # J01: Parity & Numerical Precision Audit (Native <-> Adapter & GME)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j01_parity",
            group_id="J01",
            question="Verify native vs adapter correctness per checkpoint/dataset, batch/chunk tie swaps, and GME same-config slice vs forward runtime dtype.",
            F_ids=["F15", "F28", "F29"],
            priority="P0",
            dependencies=["j00_preflight"],
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc,dcnet,gme_2b",
            checkpoint="in_domain_and_fiq",
            config={"batch_sizes": [1, 32], "chunk_sizes": [2048, 8192], "tie_tols": [0.0, 1e-5, 1e-4]},
            protocol=PROTOCOL_VERSION,
            cohort="edir_64_pp_64_fiq_64",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.1, est_minutes=12.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j01_parity", "--run-root", str(r)],
            timeout_sec=3600,
            heartbeat_sec=300,
            output_paths=[
                str(r / "j01_parity/parity_summary_v4.json"),
                str(r / "j01_parity/table_a_native_adapter.csv"),
                str(r / "j01_parity/table_b_publisher_v3.csv"),
                str(r / "j01_parity/gme_runtime_audit.json"),
            ],
            output_schema={
                "parity_summary_v4.json": ["table_a", "table_b", "gme_audit"],
                "table_a_native_adapter.csv": ["model", "dataset", "max_abs_diff", "non_tie_swaps", "tie_only_swaps"],
                "table_b_publisher_v3.csv": ["model", "publisher_status"],
                "gme_runtime_audit.json": ["slice_parity", "forward_sample_audit", "v3_pp_full_cache_valid"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"table_a_native_adapter.csv": 4, "table_b_publisher_v3.csv": 15}},
            primary_metrics=["max_abs_score_diff", "non_tie_swaps", "tie_only_swaps"],
            contrasts=["bs1_vs_bs32", "chunk_2048_vs_8192", "fp32_vs_fp64_dot", "v3_gme_slice_vs_v2"],
            code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j01_parity.py")],
        )
    )

    # ------------------------------------------------------------------
    # J02: CPU Raw Recompute, Grouped CI/FDR, Rarity, Overlap, E17 Audit
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j02_recompute",
            group_id="J02",
            question="Recompute from raw per-query JSONLs with 10k group-clustered bootstrap CI, Holm/BH multiplicity, E03 rarity, PinPoint train-pos overlap, E01 controls, and E17 Scene@1 availability.",
            F_ids=["F01", "F02", "F04", "F08", "F11", "F15", "F16", "F17", "F22", "F25", "F27", "F29"],
            priority="P1",
            dependencies=["j00_preflight"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="raw_v1_v2_v3",
            config={"n_boot": 10000, "seed": 20261206},
            protocol=PROTOCOL_VERSION,
            cohort="edir_1003_pp_1337_fiq",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=6, est_disk_gb=0.1, est_minutes=5.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j02_recompute", "--run-root", str(r)],
            timeout_sec=1800,
            heartbeat_sec=240,
            output_paths=[
                str(r / "j02_recompute/recompute_summary_v4.json"),
                str(r / "j02_recompute/pp_overlap_sensitivity.json"),
                str(r / "j02_recompute/e17_epoch_availability.json"),
                str(r / "j02_recompute/e03_rarity_nesting.json"),
                str(r / "j02_recompute/e01_density_controlled.json"),
            ],
            output_schema={
                "recompute_summary_v4.json": ["e05_grouped_ci", "f22_reused", "f25_reused", "e04_fdr_audit"],
                "pp_overlap_sensitivity.json": ["models"],
                "e17_epoch_availability.json": ["non_retrained_specialists_status", "retrained_direct_trajectories"],
                "e03_rarity_nesting.json": ["strata"],
                "e01_density_controlled.json": ["correlations"],
            },
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["cluster_bootstrap_ci", "holm_p", "bh_q"],
            contrasts=["pp_pos_seen_vs_unseen_in_train", "e03_nested_rarity_1_2_vs_3_5_vs_gt5"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j02_recompute.py")],
        )
    )

    # ------------------------------------------------------------------
    # J03: GME-2B Behavior Completion (E11, E12-266, F20, F25, E08/V04 Banks)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j03_gme_behavior",
            group_id="J03",
            question="Measure GME-2B baseline (64 visual tokens) on E11 geom/count/OCR, E12 266 paraphrase groups & homophones, E06 F20 another-color, and E08/V04 float score banks.",
            F_ids=["F04", "F07", "F08", "F09", "F10", "F11", "F20", "F25"],
            priority="P1",
            dependencies=["j01_parity"],
            input_hashes=base_hashes,
            model="gme_2b",
            checkpoint=gme_snap,
            config={"min_image_tokens": 64, "max_image_tokens": 64, "preprocess_policy": "native_smart_resize_tok64", "dtype": "bfloat16", "storage_dtype": "float16", "batch_size": 64, "chunk_size": 2000},
            protocol=PROTOCOL_VERSION,
            cohort="e11_157_e12_266_f20_105_f25_165_e08_214_88",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=6, est_disk_gb=0.3, est_minutes=35.0),
            command_argv=[GME_PYTHON, "-m", "workbench.probes_v4.j03_j04_gme", "--mode", "j03", "--run-root", str(r), "--batch-size", "64", "--chunk-size", "2000"],
            timeout_sec=10800,
            heartbeat_sec=420,
            oom_ladder=[{"batch_size": 32}, {"batch_size": 16}, {"batch_size": 8}],
            output_paths=[
                str(r / "j03_gme/j03_gme_summary.json"),
                str(r / "j03_gme/e11_gme_low64_per_query.jsonl"),
                str(r / "j03_gme/e12_gme_paraphrase_266.jsonl"),
                str(r / "j03_gme/e06_gme_f20_another_color.jsonl"),
                str(r / "j03_gme/e12_gme_f25_homophone.jsonl"),
                str(r / "banks/edir__v07_gme_2b__e08_edir_scores.jsonl"),
                str(r / "banks/fashioniq__v07_gme_2b__e08_fiq_scores.jsonl"),
                str(r / "gme_cache/edir_low64/embedding_cache_manifest.json"),
            ],
            output_schema={
                "j03_gme_summary.json": ["e11", "e12_paraphrase_266", "e06_f20", "e12_f25_homophone", "e08_banks"],
                "e11_gme_low64_per_query.jsonl": ["query_id", "tags", "full_rank", "fws_r1"],
                "e12_gme_paraphrase_266.jsonl": ["group_id", "raw_ap10_mean", "flip_rate", "flip_decomposition"],
                "e06_gme_f20_another_color.jsonl": ["episode_id", "subtype", "valid_hit1", "ref_copy1"],
                "e12_gme_f25_homophone.jsonl": ["item_id", "kind", "delta_homophone"],
                "edir__v07_gme_2b__e08_edir_scores.jsonl": ["query_id", "scores"],
                "fashioniq__v07_gme_2b__e08_fiq_scores.jsonl": ["episode_id", "scores"],
                "embedding_cache_manifest.json": ["encoder_config", "ids_sha256", "emb_sha256"],
            },
            validators=["schema", "finiteness"],
            expected_rows={
                "exact": {
                    "e11_gme_low64_per_query.jsonl": 157,
                    "e12_gme_paraphrase_266.jsonl": 266,
                    "e06_gme_f20_another_color.jsonl": 105,
                    "e12_gme_f25_homophone.jsonl": 165,
                }
            },
            primary_metrics=["R@1", "R@10", "ForcedWithinScene_R@1", "mAP@10", "flip_decomposition"],
            contrasts=["explicit_vs_another_color_f20", "homophone_vs_orig_f25", "same_group_paraphrase_flip"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j03_j04_gme.py")],
        )
    )

    # ------------------------------------------------------------------
    # J04: GME-2B Resolution 2x2 (64 vs max=256 visual tokens on EDIR)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j04_gme_resolution",
            group_id="J04",
            question="Test Query {Low64, High256} x Gallery {Low64, High256} on EDIR E11 (geom/OCR/count) and full EDIR test against full 28,645 gallery with native aspect ratio.",
            F_ids=["F08", "F09", "F10", "F28"],
            priority="P1",
            dependencies=["j03_gme_behavior"],
            input_hashes=base_hashes,
            model="gme_2b",
            checkpoint=gme_snap,
            config={"low_tokens": 64, "high_min_tokens": 64, "high_max_tokens": 256, "preprocess_policy": "native_aspect_no_224_prereduction", "dtype": "bfloat16", "batch_size": 16, "chunk_size": 2000},
            protocol=PROTOCOL_VERSION,
            cohort="edir_test_1003_e11_157_gallery_28645",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=6, est_disk_gb=0.3, est_minutes=60.0),
            command_argv=[GME_PYTHON, "-m", "workbench.probes_v4.j03_j04_gme", "--mode", "j04", "--run-root", str(r), "--batch-size", "16", "--chunk-size", "2000"],
            timeout_sec=14400,
            heartbeat_sec=420,
            oom_ladder=[{"batch_size": 8}, {"batch_size": 4}, {"batch_size": 2}, {"batch_size": 1}],
            output_paths=[
                str(r / "j04_gme_resolution/j04_resolution_2x2_summary.json"),
                str(r / "j04_gme_resolution/j04_resolution_2x2_per_query.jsonl"),
                str(r / "gme_cache/edir_high256/embedding_cache_manifest.json"),
            ],
            output_schema={
                "j04_resolution_2x2_summary.json": ["cells", "token_budget_stats", "paired_contrasts"],
                "j04_resolution_2x2_per_query.jsonl": ["query_id", "cell", "full_rank", "fws_r1", "scene_at_1"],
                "embedding_cache_manifest.json": ["encoder_config", "ids_sha256", "emb_sha256"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"exact": {"j04_resolution_2x2_per_query.jsonl": 4012}},
            primary_metrics=["R@1", "R@10", "Scene@1", "ForcedWithinScene_R@1"],
            contrasts=["high_low_minus_low_low", "low_high_minus_low_low", "high_high_minus_low_low"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j03_j04_gme.py")],
        )
    )

    # ------------------------------------------------------------------
    # J05: Fusion & Scorer Decomposition (Coverage / Ranking / Conditional F29)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j05_fusion_decomp",
            group_id="J05",
            question="Separate Top-50 candidate coverage, shortlist ranking (same-score control, misses in denom), and conditional F29 (F- | I+ & T+) with rescue/harm across 16+GME.",
            F_ids=["F02", "F03", "F29"],
            priority="P1",
            dependencies=["j02_recompute", "j03_gme_behavior"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="e05_raw_and_gme_edir_low64",
            config={"k_shortlist": 50, "alpha_source": "dev_only"},
            protocol=PROTOCOL_VERSION,
            cohort="edir_1003_pp_1337_fiq",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.2, est_minutes=4.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j05_fusion_decomp", "--run-root", str(r)],
            timeout_sec=1800,
            heartbeat_sec=240,
            output_paths=[
                str(r / "j05_fusion_decomp/j05_fusion_decomp_summary.json"),
                str(r / "j05_fusion_decomp/gme_edir_shortlist_k50_per_query.jsonl"),
            ],
            output_schema={
                "j05_fusion_decomp_summary.json": ["coverage_and_ranking", "conditional_f29_and_rescue_harm", "gme_edir_shortlist_k50"],
                "gme_edir_shortlist_k50_per_query.jsonl": ["query_id", "in_fus_top50", "fus_r1", "add_dev_r1"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"exact": {"gme_edir_shortlist_k50_per_query.jsonl": 1003}},
            primary_metrics=["R@50", "cond_f29_rate", "rescue_rate", "harm_rate", "same_score_max_diff"],
            contrasts=["fusion_minus_score_add_dev", "fusion_top50_vs_full_gallery"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j05_fusion_decomp.py")],
        )
    )

    # ------------------------------------------------------------------
    # J06: Multi-Layer Q-Former Perturbation (ConeSep, SPRC) + CLIP4Cir Control
    # ------------------------------------------------------------------
    j06_deps = []
    for mk in ("conesep", "sprc", "clip4cir"):
        jid = f"j06_{mk}"
        j06_deps.append(jid)
        is_qf = mk in ("conesep", "sprc")
        jobs.append(
            JobSpec(
                job_id=jid,
                group_id="J06",
                question=f"Execute exact layer-by-layer Q-Former / CLIP control interventions with noop, top4-norm, and 3-seed random-4 sham on locked EDIR cohorts ({mk}).",
                F_ids=["F03", "F28", "F29"],
                priority="P1",
                dependencies=["j01_parity"],
                input_hashes=base_hashes,
                model=mk,
                checkpoint=f"benchmark_runs/edir/70_10_20_seed42/{mk}",
                config={"layers": "0..L-1 + late_8_11" if is_qf else "vis_zero + combiner_splits", "sham_seeds": [42, 43, 44], "batch_size": 32},
                protocol=PROTOCOL_VERSION,
                cohort="test_v03_120 + edir_v03_holdout_120 + expanded_unique_scene_replication",
                label_gate="none",
                seed=42,
                resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.1, est_minutes=35.0 if is_qf else 10.0),
                command_argv=[_model_py(mk), "-m", "workbench.probes_v4.j06_qformer_multilayer", "--mode", "worker", "--model", mk, "--run-root", str(r), "--batch-size", "32"],
                timeout_sec=10800,
                heartbeat_sec=420,
                oom_ladder=[{"batch_size": 16}, {"batch_size": 8}],
                output_paths=[
                    str(r / "j06_qformer" / f"j06_{mk}_summary.json"),
                    str(r / "j06_qformer" / f"j06_{mk}_per_query.jsonl"),
                ],
                output_schema={
                    f"j06_{mk}_summary.json": ["model", "cohort_tags", "norm_distributions", "layer_results"],
                    f"j06_{mk}_per_query.jsonl": ["query_id", "cohort", "condition", "layer", "seed", "r1", "r10", "scene_at_1", "fws_r1", "margin"],
                },
                validators=["schema", "finiteness"],
                expected_rows={},
                primary_metrics=["R@1", "R@10", "Scene@1", "ForcedWithinScene_R@1", "margin"],
                contrasts=["top4_norm_minus_sham_rand4", "noop_minus_baseline"],
                code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j06_qformer_multilayer.py")],
            )
        )

    jobs.append(
        JobSpec(
            job_id="j06_aggregate",
            group_id="J06",
            question="Aggregate J06 multi-layer Q-Former & CLIP4Cir contrasts with cluster CIs and BH-FDR across layers.",
            F_ids=["F03", "F28", "F29"],
            priority="P1",
            dependencies=j06_deps,
            input_hashes=base_hashes,
            model="conesep,sprc,clip4cir",
            checkpoint="derived_from_j06",
            config={"alpha": 0.05},
            protocol=PROTOCOL_VERSION,
            cohort="j06_locked_cohorts",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.05, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j06_qformer_multilayer", "--mode", "aggregate", "--run-root", str(r)],
            timeout_sec=1200,
            heartbeat_sec=240,
            output_paths=[str(r / "j06_qformer/j06_aggregate_summary.json")],
            output_schema={"j06_aggregate_summary.json": ["models", "fdr_family", "conclusions"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["delta_top4_vs_sham", "bh_q", "ci_low", "ci_high"],
            contrasts=["layer_0_to_11_vs_sham", "late_block_vs_sham"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j06_qformer_multilayer.py")],
        )
    )

    # ------------------------------------------------------------------
    # J07: Pre/Post-Fusion Linear Probes (Single-Pass Capture + Fit)
    # ------------------------------------------------------------------
    j07_caps = []
    for mk in ("clip4cir", "conesep", "sprc"):
        jid = f"j07_capture_{mk}"
        j07_caps.append(jid)
        jobs.append(
            JobSpec(
                job_id=jid,
                group_id="J07",
                question=f"Capture single-pass pre-fusion, intermediate Q-Former/ResNet, and post-fusion representations on EDIR train/val/test ({mk}).",
                F_ids=["F01", "F03", "F08", "F09", "F24", "F28"],
                priority="P2",
                dependencies=["j01_parity"],
                input_hashes=base_hashes,
                model=mk,
                checkpoint=f"benchmark_runs/edir/70_10_20_seed42/{mk}",
                config={"batch_size": 48},
                protocol=PROTOCOL_VERSION,
                cohort="edir_train_val_test",
                label_gate="none",
                seed=20261206,
                resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.5, est_minutes=12.0),
                command_argv=[_model_py(mk), "-m", "workbench.probes_v4.j07_probes", "--mode", "capture", "--model", mk, "--run-root", str(r), "--batch-size", "48"],
                timeout_sec=3600,
                heartbeat_sec=300,
                oom_ladder=[{"batch_size": 24}, {"batch_size": 12}],
                output_paths=[str(r / "j07_probes" / f"{mk}_reps_manifest.json")],
                output_schema={f"{mk}_reps_manifest.json": ["model", "layers", "npz_paths"]},
                validators=["schema", "finiteness"],
                expected_rows={},
                primary_metrics=["n_samples", "dims"],
                contrasts=["pre_fusion_vs_post_fusion"],
                code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j07_probes.py")],
            )
        )

    jobs.append(
        JobSpec(
            job_id="j07_probes_fit",
            group_id="J07",
            question="Fit matched-complexity scene-grouped linear probes with dev-selected C, shuffled-label & TF-IDF lexical controls, strictly separating edit-category vs visual truth probes.",
            F_ids=["F01", "F03", "F08", "F09", "F23", "F24", "F28"],
            priority="P2",
            dependencies=j07_caps,
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc",
            checkpoint="derived_from_j07_capture",
            config={"c_grid": [0.01, 0.1, 1.0, 10.0], "scene_group_split": True},
            protocol=PROTOCOL_VERSION,
            cohort="edir_train_val_test",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=6, est_disk_gb=0.1, est_minutes=10.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j07_probes", "--mode", "fit", "--run-root", str(r)],
            timeout_sec=3600,
            heartbeat_sec=300,
            output_paths=[
                str(r / "j07_probes/j07_probes_summary.json"),
                str(r / "j07_probes/j07_probes_table.csv"),
            ],
            output_schema={
                "j07_probes_summary.json": ["probes", "blocked_visual_truth_probes", "fdr_family"],
                "j07_probes_table.csv": ["model", "layer", "task", "label_nature", "test_score", "shuffled_ctrl", "lexical_ctrl"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"j07_probes_table.csv": 12}},
            primary_metrics=["test_auroc_or_acc", "delta_vs_lexical", "delta_vs_shuffled"],
            contrasts=["pre_fusion_vs_qformer_vs_output", "model_vs_lexical_ctrl"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j07_probes.py")],
        )
    )

    # ------------------------------------------------------------------
    # J08: Composition Controls (F06 OrderxAttr, F05 Binding, F07/F20 Non-Color)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j08_comp_specialists",
            group_id="J08",
            question="Evaluate F06 commutative orderxattribute factorial, F05 entity binding, and F07/F20 relative/open-ended non-color sets on specialists + score banks.",
            F_ids=["F05", "F06", "F07", "F20"],
            priority="P2",
            dependencies=["j01_parity"],
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc",
            checkpoint="fiq_in_domain",
            config={"batch_size": 32},
            protocol=PROTOCOL_VERSION,
            cohort="fiq_e08_4state_88_e09_binding_32_sleeve_pattern",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.1, est_minutes=10.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j08_composition_controls", "--mode", "specialists", "--run-root", str(r)],
            timeout_sec=3600,
            heartbeat_sec=300,
            output_paths=[
                str(r / "j08_composition/j08_specialists_summary.json"),
                str(r / "j08_composition/j08_specialists_per_item.jsonl"),
            ],
            output_schema={
                "j08_specialists_summary.json": ["f06_order_attr", "f05_binding", "f07_f20_non_color"],
                "j08_specialists_per_item.jsonl": ["model", "subtask", "item_id", "scores"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"j08_specialists_per_item.jsonl": 100}},
            primary_metrics=["ab_minus_ba", "binding_acc", "valid_set_hit1"],
            contrasts=["color_first_vs_attr_first", "dual_ref_orig_vs_swapped"],
            code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j08_composition_controls.py")],
        )
    )

    jobs.append(
        JobSpec(
            job_id="j08_comp_gme",
            group_id="J08",
            question="Evaluate F06 commutative orderxattribute, F05 binding, and F07/F20 relative/open-ended non-color controls on GME-2B.",
            F_ids=["F05", "F06", "F07", "F20"],
            priority="P2",
            dependencies=["j03_gme_behavior"],
            input_hashes=base_hashes,
            model="gme_2b",
            checkpoint=gme_snap,
            config={"min_image_tokens": 64, "max_image_tokens": 64, "batch_size": 32},
            protocol=PROTOCOL_VERSION,
            cohort="fiq_e08_4state_88_e09_binding_32_sleeve_pattern",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.1, est_minutes=10.0),
            command_argv=[GME_PYTHON, "-m", "workbench.probes_v4.j08_composition_controls", "--mode", "gme", "--run-root", str(r)],
            timeout_sec=3600,
            heartbeat_sec=300,
            output_paths=[
                str(r / "j08_composition/j08_gme_summary.json"),
                str(r / "j08_composition/j08_gme_per_item.jsonl"),
            ],
            output_schema={
                "j08_gme_summary.json": ["f06_order_attr", "f05_binding", "f07_f20_non_color"],
                "j08_gme_per_item.jsonl": ["model", "subtask", "item_id", "scores"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"j08_gme_per_item.jsonl": 50}},
            primary_metrics=["ab_minus_ba", "binding_acc", "valid_set_hit1"],
            contrasts=["color_first_vs_attr_first", "dual_ref_orig_vs_swapped"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j08_composition_controls.py")],
        )
    )

    jobs.append(
        JobSpec(
            job_id="j08_aggregate",
            group_id="J08",
            question="Aggregate J08 composition asymmetry, binding, and non-color controls across specialists and GME-2B.",
            F_ids=["F05", "F06", "F07", "F20"],
            priority="P2",
            dependencies=["j08_comp_specialists", "j08_comp_gme"],
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc,gme_2b",
            checkpoint="derived_from_j08",
            config={},
            protocol=PROTOCOL_VERSION,
            cohort="j08_locked",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=2, est_disk_gb=0.02, est_minutes=1.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j08_composition_controls", "--mode", "aggregate", "--run-root", str(r)],
            timeout_sec=600,
            heartbeat_sec=120,
            output_paths=[str(r / "j08_composition/j08_aggregate_summary.json")],
            output_schema={"j08_aggregate_summary.json": ["f06_order_attr", "f05_binding", "f07_f20_non_color", "semantic_status"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["ab_minus_ba_by_attr", "binding_swap_acc"],
            contrasts=["color_sleeve_vs_color_pattern", "gme_vs_specialists"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j08_composition_controls.py")],
        )
    )

    # ------------------------------------------------------------------
    # J09 & J10: Score Banks Integrity (51 banks) & Human Label Gate
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j09_banks_audit",
            group_id="J09",
            question="Verify all 49 v3 + 2 new GME EDIR/FIQ score banks (=51 banks) and E15 finite pools; export exact missing-label CSVs so future human import needs zero GPU.",
            F_ids=["F04", "F17", "F19", "F20", "F21", "F26"],
            priority="P1",
            dependencies=["j03_gme_behavior"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="51_locked_candidate_banks",
            config={},
            protocol=PROTOCOL_VERSION,
            cohort="blind_pack_822_items_4688_slots",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.1, est_minutes=3.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j09_j10_banks_labels", "--mode", "j09", "--run-root", str(r)],
            timeout_sec=1200,
            heartbeat_sec=180,
            output_paths=[
                str(r / "j09_j10_labels/j09_banks_audit.json"),
                str(r / "j09_j10_labels/missing_labels_by_suite.csv"),
            ],
            output_schema={
                "j09_banks_audit.json": ["n_banks_verified", "v3_49_ok", "v4_gme_2_ok", "e15_finite_pools_verified"],
                "missing_labels_by_suite.csv": ["suite", "n_items", "n_slots", "human_labeled", "proxy_only", "missing_human"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"missing_labels_by_suite.csv": 4}},
            primary_metrics=["n_banks_verified"],
            contrasts=["v3_49_plus_v4_2"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j09_j10_banks_labels.py")],
        )
    )

    jobs.append(
        JobSpec(
            job_id="j10_label_import",
            group_id="J10",
            question="Import & adjudicate validated human labels if present and recompute E08/V04/F26/E15/E18 on CPU; otherwise mark blocked_labels and isolate VLM proxy annex.",
            F_ids=["F04", "F17", "F19", "F21", "F26"],
            priority="H",
            dependencies=["j09_banks_audit"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="51_locked_candidate_banks",
            config={"strict_human_only": True},
            protocol=PROTOCOL_VERSION,
            cohort="blind_pack_822_items_4688_slots",
            label_gate="human_blind_v3",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.1, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j09_j10_banks_labels", "--mode", "j10", "--run-root", str(r)] + hl_args,
            timeout_sec=1200,
            heartbeat_sec=180,
            output_paths=[
                str(r / "j09_j10_labels/j10_label_status.json"),
                str(r / "j09_j10_labels/proxy_diagnostic_annex.json"),
            ],
            output_schema={
                "j10_label_status.json": ["status", "human_labels_present", "missing_items", "missing_slots"],
                "proxy_diagnostic_annex.json": ["disclaimer", "label_source", "proxy_present"],
            },
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["human_coverage"],
            contrasts=["human_vs_proxy_boundary"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j09_j10_banks_labels.py")],
        )
    )

    # ------------------------------------------------------------------
    # J11: V05 Feature Banks (Eligible) + Official Unseen Training (H Gate)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j11_v05_feature_banks",
            group_id="J11",
            question="Pre-extract and verify frozen V05 feature banks (clip4cir, conesep) over FIQ V05 images so future human-labeled V05 training requires zero encoder forward.",
            F_ids=["F04"],
            priority="P1",
            dependencies=["j01_parity"],
            input_hashes=base_hashes,
            model="clip4cir,conesep",
            checkpoint="fiq_in_domain",
            config={"batch_size": 64},
            protocol=PROTOCOL_VERSION,
            cohort="v05_split_images",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=True, cpu_threads=4, est_disk_gb=0.3, est_minutes=6.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j11_v05_train", "--mode", "extract_features", "--run-root", str(r)],
            timeout_sec=1800,
            heartbeat_sec=240,
            output_paths=[str(r / "j11_v05/v05_feature_banks_manifest.json")],
            output_schema={"v05_feature_banks_manifest.json": ["models", "n_images", "sha256_map"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["n_images_cached"],
            contrasts=["clip4cir_vs_conesep_dims"],
            code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j11_v05_train.py"), str(REPO_ROOT / "workbench/probes_v3/v05_repaired_v3.py")],
        )
    )

    jobs.append(
        JobSpec(
            job_id="j11_v05_train",
            group_id="J11",
            question="Run real multi-positive masked V05 LOO training (clip4cir, conesep x 3 seeds) if full train/dev/test human labels pass audit_v05_split_leakage; otherwise cleanly record blocked_labels.",
            F_ids=["F04"],
            priority="H",
            dependencies=["j10_label_import", "j11_v05_feature_banks"],
            input_hashes=base_hashes,
            model="clip4cir,conesep",
            checkpoint="v05_repaired_heads",
            config={"seeds": [42, 43, 44], "epochs": 25, "tau": 0.07},
            protocol=PROTOCOL_VERSION,
            cohort="v05_split",
            label_gate="human_blind_v3",
            seed=42,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.2, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j11_v05_train", "--mode", "train_official", "--run-root", str(r)] + hl_args,
            timeout_sec=7200,
            heartbeat_sec=300,
            output_paths=[str(r / "j11_v05/v05_official_train_status.json")],
            output_schema={"v05_official_train_status.json": ["status", "zero_leakage_certified"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["exact_11", "seen_minus_unseen"],
            contrasts=["trained_head_vs_fixed_min_softmin"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j11_v05_train.py"), str(REPO_ROOT / "workbench/probes_v3/v05_repaired_v3.py")],
        )
    )

    # ------------------------------------------------------------------
    # J12: V06 New All-Sibling Support Training (3 models x 3 seeds x 3 arms = 27 runs)
    # ------------------------------------------------------------------
    j12_deps = []
    for mk in ("clip4cir", "conesep", "sprc"):
        jid = f"j12_v06_{mk}"
        j12_deps.append(jid)
        jobs.append(
            JobSpec(
                job_id=jid,
                group_id="J12",
                question=f"Train V06 25% dose 3-arm contrast (rand_other, hard_other_matched, hard_samescene_matched) x 3 paired seeds on locked all-sibling caliper-0.06 support ({mk}).",
                F_ids=["F02", "F14", "F17"],
                priority="P2",
                dependencies=["j00_preflight", "j01_parity"],
                input_hashes=base_hashes,
                model=mk,
                checkpoint=f"base_pretrained_{mk}",
                config={"arms": ["rand_other_25pct", "hard_other_matched_25pct", "hard_samescene_matched_25pct"], "seeds": [42, 43, 44], "steps": 200, "effective_batch": 32, "micro_bs": 16, "grad_accum": 2},
                protocol=PROTOCOL_VERSION,
                cohort="edir_train_caliper006_all_sibling",
                label_gate="none",
                seed=42,
                resources=ResourceSpec(gpu=True, cpu_threads=6, est_disk_gb=3.0, est_minutes=55.0),
                command_argv=[_model_py(mk), "-m", "workbench.probes_v4.j12_v06_train", "--mode", "train_model", "--model", mk, "--run-root", str(r), "--micro-bs", "16"],
                timeout_sec=14400,
                heartbeat_sec=420,
                oom_ladder=[],
                output_paths=[
                    str(r / "j12_v06" / f"j12_{mk}_summary.json"),
                    str(r / "j12_v06" / f"j12_{mk}_per_query.jsonl"),
                ],
                output_schema={
                    f"j12_{mk}_summary.json": ["model", "init_hash", "support_n", "runs", "paired_contrast_hard_same_minus_hard_other"],
                    f"j12_{mk}_per_query.jsonl": ["model", "arm", "seed", "checkpoint_stage", "query_id", "best_pos_rank", "scene_at_1", "fws_r1"],
                },
                validators=["schema", "finiteness"],
                expected_rows={},
                primary_metrics=["Scene@1", "FWS_R@1", "R@1", "R@10"],
                contrasts=["hard_samescene_matched_25pct_minus_hard_other_matched_25pct"],
                code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j12_v06_train.py")],
            )
        )

    jobs.append(
        JobSpec(
            job_id="j12_v06_aggregate",
            group_id="J12",
            question="Aggregate J12 27 training runs across clip4cir, conesep, sprc with paired seed stats and full-gallery EDIR cluster CIs.",
            F_ids=["F02", "F14", "F17"],
            priority="P2",
            dependencies=j12_deps,
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc",
            checkpoint="derived_from_j12",
            config={"threshold_pp": 0.02},
            protocol=PROTOCOL_VERSION,
            cohort="edir_test_1003_28645",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.1, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j12_v06_train", "--mode", "aggregate", "--run-root", str(r)],
            timeout_sec=1200,
            heartbeat_sec=240,
            output_paths=[str(r / "j12_v06/j12_v06_aggregate_summary.json")],
            output_schema={"j12_v06_aggregate_summary.json": ["models", "paired_contrasts", "negative_validity_scope"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["Scene@1_delta", "FWS_R@1_delta", "R@1_delta"],
            contrasts=["hard_same_minus_hard_other"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j12_v06_train.py")],
        )
    )

    # ------------------------------------------------------------------
    # J13: Minimal Controlled E16 (2 PP domains x 3 models x 3 seeds x 4 arms = 36 runs)
    # ------------------------------------------------------------------
    j13_deps = []
    for mk in ("clip4cir", "conesep", "sprc"):
        jid = f"j13_e16_{mk}"
        j13_deps.append(jid)
        jobs.append(
            JobSpec(
                job_id=jid,
                group_id="J13",
                question=f"Run minimal E16 2-domain negative transfer test (singleA, singleB, mixedAB, pcgradAB) x 3 paired seeds at matched per-domain exposure on PinPoint 109,598 ({mk}).",
                F_ids=["F18"],
                priority="P2",
                dependencies=["j00_preflight", "j01_parity"],
                input_hashes=base_hashes,
                model=mk,
                checkpoint=f"base_pretrained_{mk}",
                config={"arms": ["single_A", "single_B", "mixed_AB", "pcgrad_AB"], "seeds": [42, 43, 44], "single_steps": 120, "mixed_steps": 240, "batch_size": 32, "micro_bs": 16},
                protocol=PROTOCOL_VERSION,
                cohort="pinpoint_2domains_full_109598",
                label_gate="none",
                seed=42,
                resources=ResourceSpec(gpu=True, cpu_threads=6, est_disk_gb=3.0, est_minutes=85.0),
                command_argv=[_model_py(mk), "-m", "workbench.probes_v4.j13_e16_train", "--mode", "train_model", "--model", mk, "--run-root", str(r), "--micro-bs", "16"],
                timeout_sec=18000,
                heartbeat_sec=420,
                oom_ladder=[],
                output_paths=[
                    str(r / "j13_e16" / f"j13_{mk}_summary.json"),
                    str(r / "j13_e16" / f"j13_{mk}_per_query.jsonl"),
                ],
                output_schema={
                    f"j13_{mk}_summary.json": ["model", "domains", "init_hash", "runs", "grad_cosine_stats", "transfer_contrasts"],
                    f"j13_{mk}_per_query.jsonl": ["model", "arm", "seed", "query_id", "domain", "raw_ap10", "noref_ap10", "ref_copy1"],
                },
                validators=["schema", "finiteness"],
                expected_rows={},
                primary_metrics=["raw_mAP@10", "noref_mAP@10", "P@1", "RefCopy@1", "grad_cosine"],
                contrasts=["mixed_AB_minus_single_A", "mixed_AB_minus_single_B", "pcgrad_AB_minus_mixed_AB"],
                code_paths=shared_code + adapter_code + [str(REPO_ROOT / "workbench/probes_v4/j13_e16_train.py")],
            )
        )

    jobs.append(
        JobSpec(
            job_id="j13_e16_aggregate",
            group_id="J13",
            question="Aggregate J13 36 E16 runs with domain-stratified PinPoint 109,598 paired seed contrasts and gradient cosine stats.",
            F_ids=["F18"],
            priority="P2",
            dependencies=j13_deps,
            input_hashes=base_hashes,
            model="clip4cir,conesep,sprc",
            checkpoint="derived_from_j13",
            config={},
            protocol=PROTOCOL_VERSION,
            cohort="pinpoint_full_109598",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.1, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j13_e16_train", "--mode", "aggregate", "--run-root", str(r)],
            timeout_sec=1200,
            heartbeat_sec=240,
            output_paths=[str(r / "j13_e16/j13_e16_aggregate_summary.json")],
            output_schema={"j13_e16_aggregate_summary.json": ["domains", "models", "contrasts", "scope_note"]},
            validators=["schema", "finiteness"],
            expected_rows={},
            primary_metrics=["delta_mixed_minus_single_A", "delta_mixed_minus_single_B"],
            contrasts=["mixed_vs_single_domain"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j13_e16_train.py")],
        )
    )

    # ------------------------------------------------------------------
    # J14: Weak-Data / Direct-Label Probes (F23, F09, F24, F21, F13)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j14_weak_data_probes",
            group_id="J14",
            question="Compute descriptive PinPoint F13 query-category metrics across 16+GME, audit genuine data counts for F23/F09/F24/F21/F13, refuse regex-as-GT, and log exact blocked_labels/blocked_data requirements.",
            F_ids=["F09", "F13", "F21", "F23", "F24"],
            priority="H",
            dependencies=["j02_recompute", "j03_gme_behavior"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="e05_and_gme_pinpoint",
            config={"refuse_regex_gt": True},
            protocol=PROTOCOL_VERSION,
            cohort="pp_intent_categories_edir_f23_f09_f24_fiq_f21",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.05, est_minutes=2.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(r)] + dl_args,
            timeout_sec=1200,
            heartbeat_sec=180,
            output_paths=[
                str(r / "j14_weak_data/j14_weak_data_summary.json"),
                str(r / "j14_weak_data/j14_pinpoint_f13_descriptive.csv"),
                str(r / "j14_weak_data/j14_missing_direct_labels.csv"),
            ],
            output_schema={
                "j14_weak_data_summary.json": ["f13_descriptive", "failure_gates", "curation_counts"],
                "j14_pinpoint_f13_descriptive.csv": ["model", "category", "n_queries", "raw_map10", "noref_map10"],
                "j14_missing_direct_labels.csv": ["F_id", "status", "available_n", "blocker_reason"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"j14_pinpoint_f13_descriptive.csv": 17, "j14_missing_direct_labels.csv": 5}},
            primary_metrics=["raw_mAP@10", "noref_mAP@10"],
            contrasts=["explore_complement_contextfit_descriptive"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j14_weak_data_probes.py")],
        )
    )

    # ------------------------------------------------------------------
    # J15: Cheap Cache Extensions (E13 retention, F16 GME CSLS, F17 detector)
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j15_cheap_extensions",
            group_id="J15",
            question="Complete cache-based E13 per-query & positive retention (16+GME), GME single dev-selected non-transductive CSLS (F16), and F17 dev-calibrated confidence detector.",
            F_ids=["F12", "F15", "F16", "F17"],
            priority="P2",
            dependencies=["j01_parity", "j02_recompute", "j03_gme_behavior"],
            input_hashes=base_hashes,
            model="panel_all16+gme_2b",
            checkpoint="v2_v3_and_v4_gme_caches",
            config={"csls_k": 10, "f17_detector": "dev_calibrated_logreg"},
            protocol=PROTOCOL_VERSION,
            cohort="pp_109598_edir_28645_fiq",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=6, est_disk_gb=0.2, est_minutes=10.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j15_cheap_extensions", "--run-root", str(r)],
            timeout_sec=3600,
            heartbeat_sec=300,
            output_paths=[
                str(r / "j15_extensions/j15_extensions_summary.json"),
                str(r / "j15_extensions/e13_retention_all17.csv"),
                str(r / "j15_extensions/f16_gme_csls.json"),
                str(r / "j15_extensions/f17_dev_calibrated_detector.json"),
            ],
            output_schema={
                "j15_extensions_summary.json": ["e13", "f16_gme_csls", "f17_detector"],
                "e13_retention_all17.csv": ["dataset", "model", "full_metric", "oracle_metric", "rand_matched_metric", "oracle_pos_retention"],
                "f16_gme_csls.json": ["edir", "pinpoint"],
                "f17_dev_calibrated_detector.json": ["datasets"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"min": {"e13_retention_all17.csv": 16}},
            primary_metrics=["oracle_minus_rand", "csls_minus_cosine", "auroc", "auprc", "far_at_r80"],
            contrasts=["oracle_vs_size_matched_random", "gme_csls_vs_cosine", "logreg_vs_margin_only"],
            code_paths=shared_code + [str(REPO_ROOT / "workbench/probes_v4/j15_cheap_extensions.py")],
        )
    )

    # ------------------------------------------------------------------
    # J16: Always-Run Finalizer, Independent Verifier & Report Suite
    # ------------------------------------------------------------------
    jobs.append(
        JobSpec(
            job_id="j16_finalize",
            group_id="J16",
            question="Verify all digests/gates/invariants and build FINAL_REPORT_V4.md, failure_status_F01_F29_v4.{json,csv,md}, FINAL_STATUS.json, artifact_manifest.json, blocked_items.md, and evidence_export/.",
            F_ids=[f"F{i:02d}" for i in range(1, 30)],
            priority="P0_FINAL",
            dependencies=[],  # Finalizer ALWAYS executes after DAG completion/halt
            input_hashes=base_hashes,
            model="all",
            checkpoint="all_v4_outputs",
            config={"preserve_v1_v2_v3": True},
            protocol=PROTOCOL_VERSION,
            cohort="full_v4_queue",
            label_gate="none",
            seed=20261206,
            resources=ResourceSpec(gpu=False, cpu_threads=4, est_disk_gb=0.05, est_minutes=3.0),
            command_argv=[CTL_PYTHON, "-m", "workbench.probes_v4.j16_finalize", "--run-root", str(r)] + hl_args + dl_args,
            timeout_sec=1800,
            heartbeat_sec=240,
            output_paths=[
                str(r / "report/FINAL_REPORT_V4.md"),
                str(r / "report/FINAL_STATUS.json"),
                str(r / "report/failure_status_F01_F29_v4.json"),
                str(r / "report/failure_status_F01_F29_v4.csv"),
                str(r / "report/failure_status_F01_F29_v4.md"),
                str(r / "report/artifact_manifest.json"),
                str(r / "report/blocked_items.md"),
                str(r / "evidence_export/evidence_index.json"),
            ],
            output_schema={
                "FINAL_STATUS.json": ["run_id", "counts", "job_statuses", "protected_trees_untouched"],
                "failure_status_F01_F29_v4.json": ["failures"],
                "failure_status_F01_F29_v4.csv": ["F_id", "evidence_status", "execution_status", "label_status"],
                "artifact_manifest.json": ["run_id", "files"],
                "evidence_index.json": ["files"],
            },
            validators=["schema", "finiteness"],
            expected_rows={"exact": {"failure_status_F01_F29_v4.csv": 29}},
            primary_metrics=["verified_artifacts", "f01_f29_complete"],
            contrasts=["v3_vs_v4_status_deltas"],
            finalizer=True,
            code_paths=shared_code + [
                str(REPO_ROOT / "workbench/probes_v4/evidence.py"),
                str(REPO_ROOT / "workbench/probes_v4/j16_finalize.py"),
            ],
        )
    )

    return jobs


__all__ = ["build_v4_queue"]
