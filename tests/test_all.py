"""
tests/test_all.py — Unit & Integration tests for the refactored pipeline (v2.1)
================================================================================
Covers:
  Stage 1: Simulator leakage prevention, pre-execution candidate test inventory,
           real bare Git repo C^1 parent extraction, three-valued ground truth
  Stage 3: Feature tokenization and schema audit
  Stage 4: Conformal calibration, input validation, chronological & rolling splits
  Stage 5: Metrics (CMR, Wilson CI, block bootstrap CI, TTFF, Conditional APFDc)
  Stage 6: Experiment filtering (git_parent vs fallback, indeterminate exclusion)

All tests use synthetic data — no RTPTorrent files required.
Run with:  python -m pytest tests/test_all.py -v
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


# ===================================================================
# Helpers
# ===================================================================

def _setup_rtp_project(
    tmp_path: Path,
    project: str,
    job_sha_rows: list,
    patch_rows: list,
    run_rows: list,
) -> None:
    """Create a minimal synthetic RTPTorrent project directory."""
    import simulator
    simulator._GLOBAL_JOB_TO_SHA_CACHE = None

    df_map = pd.DataFrame(job_sha_rows, columns=["tr_job_id", "git_commit_id"])
    df_map.to_csv(tmp_path / "tr_all_built_commits.csv", index=False)

    proj_dir = tmp_path / project
    proj_dir.mkdir(parents=True, exist_ok=True)

    df_patches = pd.DataFrame(patch_rows, columns=["sha", "name"])
    df_patches.to_csv(proj_dir / f"{project}-patches.csv", index=False)

    df_runs = pd.DataFrame(
        run_rows,
        columns=["travisJobId", "testName", "duration", "failures", "errors"],
    )
    df_runs.to_csv(proj_dir / f"{project}.csv", index=False)


# ===================================================================
# Stage 1: Simulator leakage-prevention & candidate inventory tests
# ===================================================================

class TestSimulatorLeakagePrevention:

    def test_late_rerun_does_not_change_earlier_commit(self, tmp_path: Path):
        """
        Scenario: A/job1: fail -> B/job2: fail -> A/job100: pass

        Prove with real CIHistorySimulator and build_features_batch that adding
        late rerun A/job100 does NOT change:
        1. History returned for test 'T' as-of commit B (get_test_history)
        2. Feature vector computed for commit B (build_features_batch)
        3. Ground truth revealed for commit B (reveal_ground_truth)
        """
        from features import FEATURE_COLS, build_features_batch
        from simulator import CIHistorySimulator

        project = "test_proj"

        # 1. Without late rerun
        dir_before = tmp_path / "run_before"
        dir_before.mkdir()
        _setup_rtp_project(
            dir_before,
            project,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "File1.java"), ("B", "File2.java")],
            run_rows=[
                (1, "T", 5.0, 1, 0),
                (2, "T", 3.0, 1, 0),
            ],
        )
        sim_before = CIHistorySimulator(dir_before, project)

        # 2. With late rerun (A/job100: pass)
        dir_after = tmp_path / "run_after"
        dir_after.mkdir()
        _setup_rtp_project(
            dir_after,
            project,
            job_sha_rows=[(1, "A"), (2, "B"), (100, "A")],
            patch_rows=[("A", "File1.java"), ("B", "File2.java")],
            run_rows=[
                (1, "T", 5.0, 1, 0),
                (2, "T", 3.0, 1, 0),
                (100, "T", 4.0, 0, 0),
            ],
        )
        sim_after = CIHistorySimulator(dir_after, project)

        # --- A. Check get_test_history ---
        as_of_B_before = sim_before.get_commit_min_job("B")
        hist_before = sim_before.get_test_history("T", as_of_B_before)

        as_of_B_after = sim_after.get_commit_min_job("B")
        hist_after = sim_after.get_test_history("T", as_of_B_after)

        assert len(hist_before) == len(hist_after) == 1
        assert hist_before[0].job_id == hist_after[0].job_id == 1
        assert hist_before[0].failed == hist_after[0].failed is True
        assert hist_before[0].duration == hist_after[0].duration == 5.0

        # --- B. Check feature vector for commit B ---
        feat_before = build_features_batch(sim_before, ["B"])
        feat_after = build_features_batch(sim_after, ["B"])

        assert len(feat_before) == 1
        assert len(feat_after) == 1
        pd.testing.assert_frame_equal(feat_before[FEATURE_COLS], feat_after[FEATURE_COLS])

        # --- C. Check ground truth for commit B ---
        gt_before = sim_before.reveal_ground_truth("B")
        gt_after = sim_after.reveal_ground_truth("B")

        res_before = gt_before.test_results["T"]
        res_after = gt_after.test_results["T"]

        assert res_before.label == res_after.label
        assert res_before.current_status == res_after.current_status
        assert res_before.parent_status == res_after.parent_status
        assert res_before.label_status == res_after.label_status
        assert res_before.actual_duration == res_after.actual_duration

    def test_actual_duration_not_in_features(self, tmp_path: Path):
        """
        Prove with real CIHistorySimulator and build_features_batch that changing
        actual_duration of a newly introduced test on commit C (1.0 vs 1000.0)
        does NOT change the feature vector submitted to the model.

        Uses 'XTest.java' in patches so pre-execution candidate discovery finds
        'XTest' without inspecting current commit CI results.
        """
        from features import FEATURE_COLS, build_features_batch
        from simulator import CIHistorySimulator

        project = "test_dur_proj"

        # Case 1: duration = 1.0
        dir_1 = tmp_path / "dur_1"
        dir_1.mkdir()
        _setup_rtp_project(
            dir_1,
            project,
            job_sha_rows=[(10, "C")],
            patch_rows=[("C", "XTest.java")],
            run_rows=[(10, "XTest", 1.0, 1, 0)],
        )
        sim_1 = CIHistorySimulator(dir_1, project)

        # Case 2: duration = 1000.0
        dir_2 = tmp_path / "dur_2"
        dir_2.mkdir()
        _setup_rtp_project(
            dir_2,
            project,
            job_sha_rows=[(10, "C")],
            patch_rows=[("C", "XTest.java")],
            run_rows=[(10, "XTest", 1000.0, 1, 0)],
        )
        sim_2 = CIHistorySimulator(dir_2, project)

        feat_1 = build_features_batch(sim_1, ["C"])
        feat_2 = build_features_batch(sim_2, ["C"])

        assert len(feat_1) == 1
        assert len(feat_2) == 1

        # All FEATURE_COLS must be identical
        pd.testing.assert_frame_equal(feat_1[FEATURE_COLS], feat_2[FEATURE_COLS])

        # Verify duration features for newly introduced test with empty history
        assert np.isnan(feat_1["duration_median_20"].iloc[0])
        assert np.isnan(feat_2["duration_median_20"].iloc[0])
        assert np.isnan(feat_1["duration_p90_20"].iloc[0])
        assert np.isnan(feat_2["duration_p90_20"].iloc[0])
        assert feat_1["duration_history_known"].iloc[0] == 0
        assert feat_2["duration_history_known"].iloc[0] == 0

    def test_candidate_tests_independent_of_current_runs(self, tmp_path: Path):
        """
        Prove that get_candidate_tests(commit_sha) depends ONLY on pre-execution
        information (past test history strictly before commit_sha + test files in
        commit_sha's diff), and is completely invariant to which tests actually
        ran or appeared in CI results for commit_sha.
        """
        from simulator import CIHistorySimulator

        project = "cand_proj"

        # Project 1: commit B runs TestAlpha, TestGamma, and an unseen TestSneakyFuture
        dir_1 = tmp_path / "cand_1"
        dir_1.mkdir()
        _setup_rtp_project(
            dir_1,
            project,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "App.java"), ("B", "TestGamma.java")],
            run_rows=[
                (1, "TestAlpha", 1.0, 0, 0),
                (1, "TestBeta", 2.0, 0, 0),
                (2, "TestAlpha", 1.0, 0, 0),
                (2, "TestGamma", 1.0, 1, 0),
                (2, "TestSneakyFuture", 5.0, 1, 0),
            ],
        )
        sim_1 = CIHistorySimulator(dir_1, project)

        # Project 2: identical history on A and identical patch on B,
        # but commit B only recorded TestAlpha in CI results
        dir_2 = tmp_path / "cand_2"
        dir_2.mkdir()
        _setup_rtp_project(
            dir_2,
            project,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "App.java"), ("B", "TestGamma.java")],
            run_rows=[
                (1, "TestAlpha", 1.0, 0, 0),
                (1, "TestBeta", 2.0, 0, 0),
                (2, "TestAlpha", 1.0, 0, 0),
            ],
        )
        sim_2 = CIHistorySimulator(dir_2, project)

        cand_1 = sim_1.get_candidate_tests("B")
        cand_2 = sim_2.get_candidate_tests("B")

        assert cand_1 == cand_2
        assert "TestAlpha" in cand_1
        assert "TestBeta" in cand_1
        assert "TestGamma" in cand_1
        assert "TestSneakyFuture" not in cand_1
        assert sim_1.get_decision_context("B").candidate_tests == cand_1

    def test_unobserved_candidate_handled_without_keyerror(self, tmp_path: Path):
        """
        If get_candidate_tests(commit) includes a test class (e.g. from patch diff
        or prior history) that has no run record in reveal_ground_truth(commit),
        build_project_data must mark it as label=None / label_status='unobserved_candidate'
        instead of raising KeyError, and filter_valid_pairs must exclude it.
        """
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        project = "unobs_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "App.java"), ("B", "GhostTest.java")],
            run_rows=[
                (1, "TestAlpha", 1.0, 0, 0),
                (2, "TestAlpha", 1.0, 0, 0),
                # GhostTest never ran in commit B CI logs
            ],
        )
        sim = CIHistorySimulator(tmp_path, project)

        assert "GhostTest" in sim.get_candidate_tests("B")
        gt_b = sim.reveal_ground_truth("B")
        assert "GhostTest" not in gt_b.test_results

        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        ghost_rows = df_raw[(df_raw["commit"] == "B") & (df_raw["testName"] == "GhostTest")]
        assert len(ghost_rows) == 1
        assert pd.isna(ghost_rows["label"].iloc[0])
        assert ghost_rows["label_status"].iloc[0] == "unobserved_candidate"

        df_clean, _ = filter_valid_pairs(
            df_raw, include_fallback_parents=True, policy="confirmed_new_fail", verbose=False
        )
        ghost_clean = df_clean[(df_clean["commit"] == "B") & (df_clean["testName"] == "GhostTest")]
        assert len(ghost_clean) == 1
        assert pd.isna(ghost_clean["label"].iloc[0])
        assert ghost_clean["label_status"].iloc[0] == "unobserved_candidate"


# ===================================================================
# Stage 4: Conformal calibration tests
# ===================================================================

class TestConformalCalibration:

    def test_conformal_threshold_audit_example(self):
        from conformal import compute_global_threshold

        scores = np.array([0.05, 0.10, 0.15, 0.20, 0.25,
                           0.30, 0.35, 0.40, 0.45, 0.50])
        threshold = compute_global_threshold(scores, 0.10)
        assert threshold == pytest.approx(0.05)

    def test_compute_tau_residual_audit_example(self):
        from conformal import compute_tau_residual

        df = pd.DataFrame({
            "commit_idx": list(range(10)),
            "testName": [f"test_{i}" for i in range(10)],
            "label": [1] * 10,
        })
        probs = np.array([0.05, 0.10, 0.15, 0.20, 0.25,
                          0.30, 0.35, 0.40, 0.45, 0.50])

        tau = compute_tau_residual(df, probs, alpha=0.10)
        assert tau == pytest.approx(0.05)
        assert tau != pytest.approx(0.10)

    def test_empty_prefix(self):
        from conformal import select_tests_residual

        df = pd.DataFrame({
            "commit_idx": [0, 0],
            "testName": ["A", "B"],
            "label": [0, 0],
        })
        selected = select_tests_residual(df, np.array([0.01, 0.01]), tau=0.1)
        assert len(selected) == 0

    def test_tie_breaking_consistency(self):
        from conformal import _deterministic_sort

        df = pd.DataFrame({
            "commit_idx": [0, 0, 0],
            "testName": ["C_test", "A_test", "B_test"],
            "label": [0, 1, 0],
        })
        probs = np.array([0.5, 0.5, 0.5])

        sorted1 = _deterministic_sort(df, probs)
        sorted2 = _deterministic_sort(df.sample(frac=1, random_state=42), probs)

        assert sorted1["testName"].tolist() == ["A_test", "B_test", "C_test"]
        assert sorted2["testName"].tolist() == ["A_test", "B_test", "C_test"]

    def test_global_threshold_computation(self):
        from conformal import compute_global_threshold

        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        assert compute_global_threshold(scores, 0.10) == 0.0
        assert compute_global_threshold(scores, 0.20) == pytest.approx(0.1)
        assert compute_global_threshold(scores, 0.50) == pytest.approx(0.3)

    def test_residual_risk_function(self):
        from conformal import _residual_risk

        probs = np.array([0.9, 0.5, 0.1])
        assert _residual_risk(probs, 0) == pytest.approx(0.955)
        assert _residual_risk(probs, 1) == pytest.approx(0.55)
        assert _residual_risk(probs, 2) == pytest.approx(0.1)
        assert _residual_risk(probs, 3) == pytest.approx(0.0)


# ===================================================================
# Stage 5: Metrics tests
# ===================================================================

class TestMetrics:

    def test_ttff_and_apfdc_controlled(self):
        from evaluate import compute_ttff, compute_apfdc, compute_conditional_apfdc

        df = pd.DataFrame({
            "commit_idx": [0, 0],
            "testName": ["test_A", "test_B"],
            "label": [0, 1],
            "actual_duration": [1000.0, 1.0],
            "_rank": [1, 2],
        })

        assert compute_ttff(df, duration_col="actual_duration") == pytest.approx(1001.0)

        expected = 1.0 - (1001.0 - 0.5) / (1 * 1001.0)
        apfdc = compute_apfdc(df, duration_col="actual_duration")
        cond_apfdc = compute_conditional_apfdc(df, duration_col="actual_duration")
        assert apfdc == pytest.approx(expected, abs=1e-6)
        assert cond_apfdc == pytest.approx(apfdc)
        assert apfdc < 0.001

    def test_ttff_first_test_fails(self):
        from evaluate import compute_ttff, compute_apfdc

        df = pd.DataFrame({
            "commit_idx": [0, 0],
            "testName": ["test_A", "test_B"],
            "label": [1, 0],
            "actual_duration": [5.0, 100.0],
            "_rank": [1, 2],
        })

        assert compute_ttff(df, duration_col="actual_duration") == pytest.approx(5.0)
        expected = 1.0 - (5.0 - 2.5) / (1 * 105.0)
        apfdc = compute_apfdc(df, duration_col="actual_duration")
        assert apfdc == pytest.approx(expected, abs=1e-6)
        assert apfdc > 0.95

    def test_multiple_faults_apfdc(self):
        from evaluate import compute_apfdc

        df = pd.DataFrame({
            "commit_idx": [0, 0, 0],
            "testName": ["A", "B", "C"],
            "label": [0, 1, 1],
            "actual_duration": [10.0, 2.0, 3.0],
            "_rank": [1, 2, 3],
        })

        expected = 1.0 - ((12.0 - 1.0) + (15.0 - 1.5)) / (2 * 15.0)
        assert compute_apfdc(df, duration_col="actual_duration") == pytest.approx(expected, abs=1e-6)

    def test_cmr_all_detected(self):
        from evaluate import compute_cmr

        df = pd.DataFrame({"commit_idx": [0, 0, 1, 1], "label": [0, 1, 1, 0]})
        assert compute_cmr(df, np.array([True, True, True, True])) == pytest.approx(0.0)

    def test_cmr_all_missed(self):
        from evaluate import compute_cmr

        df = pd.DataFrame({"commit_idx": [0, 0, 1, 1], "label": [0, 1, 1, 0]})
        assert compute_cmr(df, np.array([True, False, False, True])) == pytest.approx(1.0)

    def test_cmr_partial(self):
        from evaluate import compute_cmr

        df = pd.DataFrame({"commit_idx": [0, 0, 1, 1], "label": [0, 1, 1, 0]})
        assert compute_cmr(df, np.array([True, True, False, True])) == pytest.approx(0.5)

    def test_metrics_safely_ignore_none_labels(self):
        """Rows with label=None must not break CMR, TTFF, or Conditional APFDc."""
        from evaluate import compute_cmr, compute_ttff, compute_conditional_apfdc

        df = pd.DataFrame({
            "commit_idx": [0, 0, 1, 1],
            "testName": ["a", "b", "c", "d"],
            "label": [None, 1, None, 0],
            "actual_duration": [10.0, 2.0, 5.0, 3.0],
            "_rank": [1, 2, 1, 2],
        })
        selected = np.array([True, True, True, True])
        assert compute_cmr(df, selected) == pytest.approx(0.0)
        # Executed rank-1 test with label=None (10s) contributes to TTFF and APFDc T denominator
        assert compute_ttff(df) == pytest.approx(12.0)
        assert compute_conditional_apfdc(df) == pytest.approx(1.0 / 12.0)


# ===================================================================
# Stage 4 (additional): chrono_split_4 & rolling_time_splits tests
# ===================================================================

class TestChronoSplit:

    def test_4_way_split_no_overlap(self):
        from models import chrono_split_4

        df = pd.DataFrame({
            "commit_idx": np.repeat(np.arange(100), 2),
            "testName": ["A", "B"] * 100,
            "label": np.random.randint(0, 2, 200),
        })

        train, prob_cal, conf_cal, test = chrono_split_4(df)

        train_commits = set(train["commit_idx"])
        prob_commits = set(prob_cal["commit_idx"])
        conf_commits = set(conf_cal["commit_idx"])
        test_commits = set(test["commit_idx"])

        assert len(train_commits & prob_commits) == 0
        assert len(train_commits & conf_commits) == 0
        assert len(train_commits & test_commits) == 0
        assert len(prob_commits & conf_commits) == 0
        assert len(prob_commits & test_commits) == 0
        assert len(conf_commits & test_commits) == 0

        if train_commits and prob_commits:
            assert max(train_commits) < min(prob_commits)
        if prob_commits and conf_commits:
            assert max(prob_commits) < min(conf_commits)
        if conf_commits and test_commits:
            assert max(conf_commits) < min(test_commits)

        assert (train_commits | prob_commits | conf_commits | test_commits) == set(range(100))

    def test_rolling_time_splits_non_overlapping(self):
        """Rolling splits must produce distinct, strictly chronological,
        non-overlapping test windows."""
        from models import rolling_time_splits

        df = pd.DataFrame({
            "commit_idx": np.repeat(np.arange(200), 2),
            "testName": ["A", "B"] * 200,
            "label": np.random.randint(0, 2, 400),
        })
        splits = rolling_time_splits(
            df, n_splits=3, min_train_frac=0.25,
            prob_calib_frac=0.15, conf_calib_frac=0.15, test_frac=0.15,
        )
        assert len(splits) == 3

        test_sets = []
        train_sizes = []
        for train_df, prob_df, conf_df, test_df in splits:
            t_c = set(train_df["commit_idx"])
            p_c = set(prob_df["commit_idx"])
            c_c = set(conf_df["commit_idx"])
            te_c = set(test_df["commit_idx"])
            assert max(t_c) < min(p_c)
            assert max(p_c) < min(c_c)
            assert max(c_c) < min(te_c)
            test_sets.append(te_c)
            train_sizes.append(len(t_c))

        assert train_sizes[0] < train_sizes[1] < train_sizes[2]
        assert len(test_sets[0] & test_sets[1]) == 0
        assert len(test_sets[1] & test_sets[2]) == 0
        assert len(test_sets[0] & test_sets[2]) == 0


# ===================================================================
# Stage 3: Feature tokenization tests
# ===================================================================

class TestTokenization:

    def test_camel_case_split(self):
        from features import _split_camel
        assert _split_camel("FooBarTest") == ["Foo", "Bar", "Test"]
        assert _split_camel("XMLParser") == ["XML", "Parser"]
        assert _split_camel("simple") == ["simple"]

    def test_java_class_tokenize(self):
        from features import _tokenise_java_class
        tokens = _tokenise_java_class("com.example.foo.FooBarTest")
        for tok in ("com", "example", "foo", "bar", "test"):
            assert tok in tokens


# ===================================================================
# Stage 4 & 5: Cost-aware prioritization & Three-valued Label Policy tests
# ===================================================================

class TestCostAwareAndPolicy:

    def test_cost_aware_improves_ttff_and_apfdc(self):
        from evaluate import evaluate_selection

        df = pd.DataFrame({
            "commit_idx": [0, 0],
            "testName": ["slow_pass", "fast_fail"],
            "label": [0, 1],
            "actual_duration": [100.0, 1.0],
            "duration_median_20": [100.0, 1.0],
            "_prob": [0.90, 0.89],
        })
        selected_mask = np.array([True, True])

        res_prob = evaluate_selection(df, selected_mask, "prob_order", alpha=0.10, order_by="prob")
        res_cost = evaluate_selection(df, selected_mask, "cost_order", alpha=0.10, order_by="cost_aware")

        assert res_cost["ttff"] == pytest.approx(1.0)
        assert res_prob["ttff"] == pytest.approx(101.0)
        assert res_cost["apfdc"] > res_prob["apfdc"]
        assert res_cost["conditional_apfdc"] == pytest.approx(res_cost["apfdc"])

    def test_label_policies(self, tmp_path: Path):
        """
        Verify three-valued label policies with real CIHistorySimulator:
        - pass -> fail transition gives label == 1 (confirmed_new_fail)
        - fail -> fail transition gives label == 0 (already_failing)
        - root / no-parent commit gives label is None (unknown_parent)
        - mixed status on current commit gives label is None (ambiguous_current)
        - policy differences for strict_all_fail and any_fail
        """
        from simulator import CIHistorySimulator

        project = "label_test_proj"
        proj_dir = tmp_path / "label_proj"
        proj_dir.mkdir()

        _setup_rtp_project(
            proj_dir,
            project,
            job_sha_rows=[
                (1, "C0"),
                (2, "C1"),
                (3, "C2"),
                (4, "C3"),
                (5, "C3"),
            ],
            patch_rows=[
                ("C0", "File0.java"),
                ("C1", "File1.java"),
                ("C2", "File2.java"),
                ("C3", "File3.java"),
            ],
            run_rows=[
                (1, "test_A", 1.0, 0, 0),          # C0: test_A pass
                (1, "test_root_fail", 1.0, 1, 0),  # C0: test_root_fail fail (no parent)
                (2, "test_A", 1.0, 1, 0),          # C1: test_A fail (pass -> fail)
                (3, "test_A", 1.0, 1, 0),          # C2: test_A fail (fail -> fail)
                (4, "test_flaky", 1.0, 0, 0),      # C3: test_flaky pass
                (5, "test_flaky", 1.0, 1, 0),      # C3: test_flaky fail (mixed)
            ],
        )
        sim = CIHistorySimulator(proj_dir, project)

        # 1. C0: root commit, no parent -> unknown_parent, label is None under confirmed_new_fail
        gt_c0_conf = sim.reveal_ground_truth("C0", policy="confirmed_new_fail")
        res_root = gt_c0_conf.test_results["test_root_fail"]
        assert res_root.parent_status == "unknown"
        assert res_root.label_status == "unknown_parent"
        assert res_root.label is None

        gt_c0_strict = sim.reveal_ground_truth("C0", policy="strict_all_fail")
        assert gt_c0_strict.test_results["test_root_fail"].label == 1

        gt_c0_any = sim.reveal_ground_truth("C0", policy="any_fail")
        assert gt_c0_any.test_results["test_root_fail"].label == 1

        # 2. C1: pass -> fail transition -> confirmed_new_fail, label == 1
        gt_c1_conf = sim.reveal_ground_truth("C1", policy="confirmed_new_fail")
        res_c1 = gt_c1_conf.test_results["test_A"]
        assert res_c1.current_status == "fail"
        assert res_c1.parent_status == "pass"
        assert res_c1.label_status == "confirmed_new_fail"
        assert res_c1.label == 1

        assert sim.reveal_ground_truth("C1", policy="strict_all_fail").test_results["test_A"].label == 1
        assert sim.reveal_ground_truth("C1", policy="any_fail").test_results["test_A"].label == 1

        # 3. C2: fail -> fail transition -> already_failing, label == 0
        gt_c2_conf = sim.reveal_ground_truth("C2", policy="confirmed_new_fail")
        res_c2 = gt_c2_conf.test_results["test_A"]
        assert res_c2.current_status == "fail"
        assert res_c2.parent_status == "fail"
        assert res_c2.label_status == "already_failing"
        assert res_c2.label == 0

        assert sim.reveal_ground_truth("C2", policy="strict_all_fail").test_results["test_A"].label == 1
        assert sim.reveal_ground_truth("C2", policy="any_fail").test_results["test_A"].label == 1

        # 4. C3: mixed status (1 pass, 1 fail on same SHA) -> label is None under confirmed_new_fail
        gt_c3_conf = sim.reveal_ground_truth("C3", policy="confirmed_new_fail")
        res_c3_conf = gt_c3_conf.test_results["test_flaky"]
        assert res_c3_conf.current_status == "mixed"
        ambig = getattr(
            res_c3_conf,
            "ambiguous_outcome_same_sha",
            getattr(res_c3_conf, "mixed_outcomes_same_sha", False),
        )
        assert ambig is True
        assert res_c3_conf.n_pass == 1
        assert res_c3_conf.n_fail == 1
        assert res_c3_conf.label is None
        assert res_c3_conf.label_status == "ambiguous_current"

        assert sim.reveal_ground_truth("C3", policy="strict_all_fail").test_results["test_flaky"].label == 0
        assert sim.reveal_ground_truth("C3", policy="any_fail").test_results["test_flaky"].label == 1

    def test_order_by_modes(self):
        from evaluate import evaluate_selection, baseline_recently_failed

        df = pd.DataFrame({
            "commit_idx": [0, 0, 0],
            "testName": ["z_test", "a_test", "m_test"],
            "label": [1, 0, 0],
            "actual_duration": [10.0, 10.0, 10.0],
            "_prob": [0.1, 0.9, 0.5],
            "fail_rate_20": [0.5, 0.0, 0.2],
            "last_fail_dist": [2, -1, 10],
        })
        selected = np.array([True, True, True])

        res_default = evaluate_selection(df, selected, "default", alpha=0.10, order_by="default")
        assert res_default["ttff"] == pytest.approx(30.0)

        res_prob = evaluate_selection(df, selected, "prob", alpha=0.10, order_by="prob")
        assert res_prob["ttff"] == pytest.approx(30.0)

        res_recent = evaluate_selection(df, selected, "recent", alpha=0.10, order_by="recently_failed")
        assert res_recent["ttff"] == pytest.approx(10.0)
        assert res_recent["apfdc"] > res_default["apfdc"]

        mask_rf = baseline_recently_failed(df)
        assert mask_rf[0] == True
        assert mask_rf[1] == False
        assert mask_rf[2] == True

        res_random_1 = evaluate_selection(
            df, selected, "random", alpha=0.10, order_by="random", rng=np.random.default_rng(42)
        )
        res_random_2 = evaluate_selection(
            df, selected, "random", alpha=0.10, order_by="random", rng=np.random.default_rng(42)
        )
        assert res_random_1["ttff"] == pytest.approx(res_random_2["ttff"])
        assert res_random_1["apfdc"] == pytest.approx(res_random_2["apfdc"])
        assert 10.0 <= res_random_1["ttff"] <= 30.0
        assert 0.0 <= res_random_1["apfdc"] <= 1.0


# ===================================================================
# Audit tests: Git parents, three-valued parent_mixed, filtering
# ===================================================================

class TestParentSource:
    """parent_source tracking, real bare Git repo integration, and parent_mixed."""

    def test_parent_source_git_vs_chronological(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        project = "ps_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "B"), (3, "C")],
            patch_rows=[("A", "F.java"), ("B", "F.java"), ("C", "F.java")],
            run_rows=[
                (1, "t1", 1.0, 0, 0),
                (2, "t1", 1.0, 1, 0),
                (3, "t1", 1.0, 1, 0),
            ],
        )
        sim = CIHistorySimulator(tmp_path, project)

        assert sim.get_parent_source("A") == "none"
        assert sim.get_parent_source("B") == "chronological_fallback"
        assert sim.get_parent_source("C") == "chronological_fallback"

        assert sim.reveal_ground_truth("B").test_results["t1"].parent_source == "chronological_fallback"
        assert sim.reveal_ground_truth("A").test_results["t1"].parent_source == "none"

    @pytest.mark.skipif(shutil.which("git") is None, reason="git executable not available")
    def test_real_bare_git_repo_parents(self, tmp_path: Path):
        """
        Integration test with a real bare Git repository including a merge commit:
            C0 -> C1 (main)
              \\-> C2 (feature)
            M = merge(C2 into C1)  => first parent C^1 of M is C1, NOT C2!

        Even when job_id(C2) > job_id(C1) so C2 is the chronological predecessor
        of M, CIHistorySimulator must resolve M's parent to C1 via `git rev-list`
        with parent_source == 'git_parent'.
        """
        from simulator import CIHistorySimulator

        project = "git_merge_proj"
        work_repo = tmp_path / "work_repo"
        work_repo.mkdir()

        def _git(args, cwd=work_repo):
            return subprocess.run(
                ["git"] + args,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        _git(["init", "-b", "main"])
        _git(["config", "user.email", "test@example.com"])
        _git(["config", "user.name", "Test User"])

        # C0 on main
        (work_repo / "base.java").write_text("class Base {}\n", encoding="utf-8")
        _git(["add", "base.java"])
        _git(["commit", "-m", "C0"])
        sha_c0 = _git(["rev-parse", "HEAD"])

        # C1 on main
        (work_repo / "main.java").write_text("class Main {}\n", encoding="utf-8")
        _git(["add", "main.java"])
        _git(["commit", "-m", "C1"])
        sha_c1 = _git(["rev-parse", "HEAD"])

        # Branch feature from C0 -> C2
        _git(["checkout", "-b", "feature", sha_c0])
        (work_repo / "feat.java").write_text("class Feat {}\n", encoding="utf-8")
        _git(["add", "feat.java"])
        _git(["commit", "-m", "C2"])
        sha_c2 = _git(["rev-parse", "HEAD"])

        # Merge feature into main -> M (first parent C^1 is C1!)
        _git(["checkout", "main"])
        _git(["merge", "--no-ff", "feature", "-m", "Merge feature"])
        sha_m = _git(["rev-parse", "HEAD"])

        # Create bare clone in rtp_dir/repo/{project}
        rtp_dir = tmp_path / "rtp_root"
        bare_dir = rtp_dir / "repo" / project
        bare_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--bare", str(work_repo), str(bare_dir)],
            capture_output=True,
            text=True,
            check=True,
        )

        # Assign job_ids so C2 (job 3) is chronologically right before M (job 4),
        # while C1 (job 2) is the true first parent C^1 of M.
        # C1: T passes; C2: T fails; M: T fails -> relative to C1 (pass), M is confirmed_new_fail!
        _setup_rtp_project(
            rtp_dir,
            project,
            job_sha_rows=[(1, sha_c0), (2, sha_c1), (3, sha_c2), (4, sha_m)],
            patch_rows=[
                (sha_c0, "base.java"),
                (sha_c1, "main.java"),
                (sha_c2, "feat.java"),
                (sha_m, "feat.java"),
            ],
            run_rows=[
                (1, "T", 1.0, 0, 0),  # C0: pass
                (2, "T", 1.0, 0, 0),  # C1: pass (true parent C^1 of M)
                (3, "T", 1.0, 1, 0),  # C2: fail (chronological predecessor of M)
                (4, "T", 1.0, 1, 0),  # M:  fail
            ],
        )

        sim = CIHistorySimulator(rtp_dir, project)

        assert sim.get_parent_source(sha_c1) == "git_parent"
        assert sim.get_parent_source(sha_c2) == "git_parent"
        assert sim.get_parent_source(sha_m) == "git_parent"

        gt_m = sim.reveal_ground_truth(sha_m, policy="confirmed_new_fail")
        res_m = gt_m.test_results["T"]
        assert res_m.parent_sha == sha_c1
        assert res_m.parent_source == "git_parent"
        assert res_m.parent_status == "pass"
        assert res_m.label_status == "confirmed_new_fail"
        assert res_m.label == 1

    def test_parent_mixed_label_status(self, tmp_path: Path):
        """parent=[pass, pass, fail] -> current=[fail] -> label_status='parent_mixed'
        and label is None under confirmed_new_fail (NOT 0 / already_failing)."""
        from simulator import CIHistorySimulator

        project = "pm_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "A"), (3, "A"), (4, "B")],
            patch_rows=[("A", "File.java"), ("B", "File.java")],
            run_rows=[
                (1, "test_X", 1.0, 0, 0),
                (2, "test_X", 1.0, 0, 0),
                (3, "test_X", 1.0, 1, 0),
                (4, "test_X", 1.0, 1, 0),
            ],
        )
        sim = CIHistorySimulator(tmp_path, project)

        gt = sim.reveal_ground_truth("B", policy="confirmed_new_fail")
        res = gt.test_results["test_X"]

        assert res.parent_status == "mixed"
        assert res.label_status == "parent_mixed"
        assert res.label is None

        # Sensitivity policies still treat current fail as 1
        assert sim.reveal_ground_truth("B", policy="strict_all_fail").test_results["test_X"].label == 1
        assert sim.reveal_ground_truth("B", policy="any_fail").test_results["test_X"].label == 1


class TestConformalValidation:
    """Input validation in conformal.py."""

    def test_global_threshold_alpha_zero_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="alpha"):
            compute_global_threshold(np.array([0.1, 0.2]), alpha=0.0)

    def test_global_threshold_alpha_one_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="alpha"):
            compute_global_threshold(np.array([0.1, 0.2]), alpha=1.0)

    def test_global_threshold_alpha_negative_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="alpha"):
            compute_global_threshold(np.array([0.1, 0.2]), alpha=-0.1)

    def test_global_threshold_empty_scores_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="empty"):
            compute_global_threshold(np.array([]), alpha=0.10)

    def test_global_threshold_nan_scores_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="NaN"):
            compute_global_threshold(np.array([0.1, float("nan")]), alpha=0.10)

    def test_global_threshold_inf_scores_raises(self):
        from conformal import compute_global_threshold
        with pytest.raises(ValueError, match="NaN"):
            compute_global_threshold(np.array([0.1, float("inf")]), alpha=0.10)

    def test_tau_residual_alpha_zero_raises(self):
        from conformal import compute_tau_residual
        df = pd.DataFrame({"commit_idx": [0], "testName": ["t"], "label": [1]})
        with pytest.raises(ValueError, match="alpha"):
            compute_tau_residual(df, np.array([0.5]), alpha=0.0)

    def test_tau_residual_alpha_one_raises(self):
        from conformal import compute_tau_residual
        df = pd.DataFrame({"commit_idx": [0], "testName": ["t"], "label": [1]})
        with pytest.raises(ValueError, match="alpha"):
            compute_tau_residual(df, np.array([0.5]), alpha=1.0)

    def test_tau_residual_empty_raises(self):
        from conformal import compute_tau_residual
        df = pd.DataFrame({"commit_idx": [0], "testName": ["t"], "label": [1]})
        with pytest.raises(ValueError, match="empty"):
            compute_tau_residual(df, np.array([]), alpha=0.10)

    def test_tau_residual_nan_raises(self):
        from conformal import compute_tau_residual
        df = pd.DataFrame({"commit_idx": [0], "testName": ["t"], "label": [1]})
        with pytest.raises(ValueError, match="NaN"):
            compute_tau_residual(df, np.array([float("nan")]), alpha=0.10)


class TestBrierScoreAndWilsonCI:
    """Brier score, Wilson CI, and block bootstrap CI for CMR."""

    def test_brier_perfect_prediction(self):
        from models import compute_brier_score
        assert compute_brier_score(np.array([1, 0, 1, 0]), np.array([1.0, 0.0, 1.0, 0.0])) == pytest.approx(0.0)

    def test_brier_worst_prediction(self):
        from models import compute_brier_score
        assert compute_brier_score(np.array([1, 0]), np.array([0.0, 1.0])) == pytest.approx(1.0)

    def test_brier_uninformative(self):
        from models import compute_brier_score
        assert compute_brier_score(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.25)

    def test_brier_empty(self):
        from models import compute_brier_score
        assert np.isnan(compute_brier_score(np.array([]), np.array([])))

    def test_wilson_ci_zero_misses_11_defective(self):
        from evaluate import compute_cmr_wilson_ci

        n = 11
        df = pd.DataFrame({"commit_idx": list(range(n)), "label": [1] * n})
        cmr_val, ci_low, ci_high = compute_cmr_wilson_ci(df, np.ones(n, dtype=bool))
        assert cmr_val == pytest.approx(0.0)
        assert ci_low == pytest.approx(0.0)
        assert 0.20 < ci_high < 0.32

    def test_wilson_ci_all_misses(self):
        from evaluate import compute_cmr_wilson_ci

        n = 5
        df = pd.DataFrame({"commit_idx": list(range(n)), "label": [1] * n})
        cmr_val, ci_low, ci_high = compute_cmr_wilson_ci(df, np.zeros(n, dtype=bool))
        assert cmr_val == pytest.approx(1.0)
        assert ci_low > 0.5
        assert ci_high == pytest.approx(1.0)

    def test_block_bootstrap_ci(self):
        from evaluate import compute_cmr_block_bootstrap_ci

        n = 20
        df = pd.DataFrame({"commit_idx": list(range(n)), "label": [1] * n})
        selected = np.array([i % 5 != 0 for i in range(n)], dtype=bool)
        cmr_val, lo, hi = compute_cmr_block_bootstrap_ci(
            df, selected, block_size=4, n_bootstrap=500, rng=np.random.default_rng(7)
        )
        assert cmr_val == pytest.approx(0.20)
        assert 0.0 <= lo <= cmr_val <= hi <= 1.0

    def test_evaluate_selection_includes_ci(self):
        from evaluate import evaluate_selection

        df = pd.DataFrame({
            "commit_idx": [0, 1],
            "testName": ["t1", "t2"],
            "label": [1, 1],
            "actual_duration": [10.0, 10.0],
            "_prob": [0.9, 0.9],
        })
        res = evaluate_selection(df, np.array([True, True]), "test_method", alpha=0.10)
        assert "cmr_ci_low" in res and "cmr_ci_high" in res
        assert "cmr_boot_ci_low" in res and "cmr_boot_ci_high" in res
        assert "conditional_apfdc" in res
        assert 0.0 <= res["cmr_ci_low"] <= res["cmr_ci_high"] <= 1.0


class TestFeatureColsAudit:
    """Feature schema audit and simulator public API."""

    def test_lines_added_not_in_feature_cols(self):
        from features import FEATURE_COLS
        assert "lines_added" not in FEATURE_COLS

    def test_lines_deleted_not_in_feature_cols(self):
        from features import FEATURE_COLS
        assert "lines_deleted" not in FEATURE_COLS

    def test_public_api_no_private_access_needed(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        project = "pub_api_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(5, "X"), (10, "Y")],
            patch_rows=[("X", "foo.java"), ("X", "bar.java"), ("Y", "baz.java")],
            run_rows=[(5, "t1", 1.0, 0, 0), (10, "t1", 1.0, 1, 0)],
        )
        sim = CIHistorySimulator(tmp_path, project)

        assert sim.get_commit_min_job("X") == sim._commit_min_job["X"]
        assert sim.get_commit_min_job("Y") == sim._commit_min_job["Y"]
        assert set(sim.get_changed_files("X")) == set(sim._patches.get("X", []))
        assert sim.get_changed_files("Y") == sim._patches.get("Y", [])


class TestExperimentFiltering:
    """Verify run_experiment.filter_valid_pairs and threshold minimum helpers."""

    def test_filter_valid_pairs_excludes_none_and_fallback(self):
        from run_experiment import filter_valid_pairs

        df = pd.DataFrame({
            "commit": ["c1", "c2", "c3", "c4", "c5", "c6"],
            "commit_idx": [0, 1, 2, 3, 4, 5],
            "testName": ["t"] * 6,
            "label": [1, 0, None, None, None, 1],
            "label_status": [
                "confirmed_new_fail",
                "no_new_fail",
                "ambiguous_current",
                "parent_mixed",
                "unobserved_candidate",
                "confirmed_new_fail",
            ],
            "parent_source": [
                "git_parent",
                "git_parent",
                "git_parent",
                "git_parent",
                "git_parent",
                "chronological_fallback",
            ],
        })

        # Main experiment: git_parent only, drop fallback (c6), while preserving ALL
        # observed and unobserved candidate rows (c3, c4, c5) for ConfCalib/Test selection & budget
        df_main, stats_main = filter_valid_pairs(
            df, include_fallback_parents=False, policy="confirmed_new_fail", verbose=False
        )
        assert df_main["commit"].tolist() == ["c1", "c2", "c3", "c4", "c5"]
        assert df_main["label"].notna().sum() == 2
        assert "parent_source:chronological_fallback" in stats_main

        # Sensitivity mode: allow chronological_fallback, preserve all candidate rows
        df_sens, _ = filter_valid_pairs(
            df, include_fallback_parents=True, policy="confirmed_new_fail", verbose=False
        )
        assert df_sens["commit"].tolist() == ["c1", "c2", "c3", "c4", "c5", "c6"]

    def test_min_defective_for_nonzero_threshold(self):
        from run_experiment import min_defective_for_nonzero_threshold

        assert min_defective_for_nonzero_threshold(0.05) == 19
        assert min_defective_for_nonzero_threshold(0.10) == 9
        assert min_defective_for_nonzero_threshold(0.15) == 6
        assert min_defective_for_nonzero_threshold(0.20) == 4


class TestAuditThirdRound:
    """Third audit checks: candidate inventory vs full GT and baseline PR-AUC/Brier."""

    def test_missing_candidate_failure_counted_as_miss(self, tmp_path: Path):
        """
        Scenario: on a defective commit, the ONLY failing test has
        in_candidate_inventory == False.

        Verify that:
        1. No selector (even global_conformal at lambda=0.0 or residual_risk at tau=0.0
           or top-k / random_matched / threshold_target_recall) can select it.
        2. The commit is NOT dropped from conformal calibration or evaluation;
           CMR for this commit == 1.0 (counted as miss).
        3. Conformal score S_c and tau score correspond to impossibility of detection (0.0).
        4. pct_tests_selected / pct_duration_saved are computed correctly, and
           build_project_data unions candidate inventory with reveal_ground_truth.
        """
        from conformal import (
            compute_conformal_scores,
            compute_tau_residual,
            select_tests_global,
            select_tests_residual,
        )
        from evaluate import compare_all_methods
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        df = pd.DataFrame({
            "commit_idx": [0, 0],
            "testName": ["T_cand_pass", "T_missing_fail"],
            "label": [0, 1],
            "actual_duration": [10.0, 5.0],
            "duration_median_20": [10.0, np.nan],
            "fail_rate_20": [0.5, np.nan],
            "last_fail_dist": [1, np.nan],
            "in_candidate_inventory": [True, False],
        })
        # Even if raw array had non-zero prob on non-candidate, conformal/evaluate
        # force 0.0 / False on in_candidate_inventory == False
        probs = np.array([0.80, 0.99])

        # 1. Conformal scores reflect impossibility of detecting non-candidate failure
        scores = compute_conformal_scores(df, probs)
        assert len(scores) == 1
        assert scores[0] == pytest.approx(0.0)
        assert compute_tau_residual(df, probs, alpha=0.10) == pytest.approx(0.0)

        # 2. Neither global (threshold=0.0) nor residual (tau=0.0) may select T_missing_fail
        sel_g = select_tests_global(df, np.array([0.80, 0.0]), threshold=0.0)
        assert sel_g["testName"].tolist() == ["T_cand_pass"]
        sel_r = select_tests_residual(df, np.array([0.80, 0.0]), tau=0.0)
        assert sel_r["testName"].tolist() == ["T_cand_pass"]

        # 3. Full evaluation preserves defective commit and assigns CMR == 1.0 to all selectors
        rows = compare_all_methods(
            df_test=df,
            probs_test=np.array([0.80, 0.0]),
            threshold_global=0.0,
            tau_residual=0.0,
            alpha=0.10,
            df_val=df,
            probs_val=np.array([0.80, 0.0]),
        )
        by_method = {r["method"]: r for r in rows}
        for method, r in by_method.items():
            assert r["n_defective_commits"] == 1
            if method in {"retest_all", "qtf", "latest_fail_cc"}:
                # Full-suite CI / TCP baselines run all observed failures (different orderings)
                assert r["cmr"] == pytest.approx(0.0)
                assert r["pct_tests_selected"] == pytest.approx(1.0)
                assert r["pct_duration_saved"] == pytest.approx(0.0)
            else:
                assert r["cmr"] == pytest.approx(1.0), f"{method} must miss non-candidate fail"
                if method == "global_conformal":
                    assert r["n_selected"] == 1
                    assert r["pct_tests_selected"] == pytest.approx(0.5)
                    assert r["pct_duration_saved"] == pytest.approx(5.0 / 15.0)

        # 4. End-to-end build_project_data integration with an explicit manifest omitting T_missing_fail
        project = "inv_union_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java")],
            run_rows=[
                (1, "T_cand_pass", 10.0, 0, 0),
                (1, "T_missing_fail", 5.0, 0, 0),
                (2, "T_cand_pass", 10.0, 0, 0),
                (2, "T_missing_fail", 5.0, 1, 0),
            ],
        )
        sim = CIHistorySimulator(
            tmp_path,
            project,
            test_inventory={"A": ["T_cand_pass"], "B": ["T_cand_pass"]},
        )
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        row_b_miss = df_raw[(df_raw["commit"] == "B") & (df_raw["testName"] == "T_missing_fail")]
        assert len(row_b_miss) == 1
        assert bool(row_b_miss["in_candidate_inventory"].iloc[0]) is False
        assert row_b_miss["label"].iloc[0] == 1

        df_clean, _ = filter_valid_pairs(
            df_raw, include_fallback_parents=True, policy="confirmed_new_fail", verbose=False
        )
        row_b_clean = df_clean[(df_clean["commit"] == "B") & (df_clean["testName"] == "T_missing_fail")]
        assert len(row_b_clean) == 1
        assert bool(row_b_clean["in_candidate_inventory"].iloc[0]) is False
        assert row_b_clean["label"].iloc[0] == 1

    def test_pr_auc_and_brier_baselines(self, tmp_path: Path):
        """
        Verify compute_pr_auc_baseline, compute_brier_baseline, and end-to-end
        run_one + aggregate_results reporting of pr_auc_baseline_test,
        brier_baseline_test, brier_raw_test, and brier_score_test.
        """
        from features import FEATURE_COLS
        from models import compute_brier_baseline, compute_brier_score, compute_pr_auc_baseline
        from run_experiment import aggregate_results, run_one
        from simulator import CIHistorySimulator

        # Direct formula checks
        y_train = np.array([1, 0, 0, 0])  # prior = 0.25
        y_test = np.array([1, 0, 1, 0])   # prevalence = 0.50
        assert compute_pr_auc_baseline(y_test) == pytest.approx(0.50)
        # Brier of predicting 0.25 on [1, 0, 1, 0] = mean([0.5625, 0.0625, 0.5625, 0.0625]) = 0.3125
        assert compute_brier_baseline(y_train, y_test) == pytest.approx(0.3125)
        assert compute_brier_baseline(y_train, y_test) == pytest.approx(
            compute_brier_score(y_test, np.full(4, 0.25))
        )
        assert np.isnan(compute_pr_auc_baseline(np.array([])))
        assert np.isnan(compute_brier_baseline(np.array([]), y_test))

        # End-to-end run_one check with synthetic project DataFrame (80 commits, 3 tests/commit,
        # including an unselectable non-candidate row with NaN features)
        project = "brier_e2e_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "S0")],
            patch_rows=[("S0", "App.java")],
            run_rows=[(1, "t_cand_0", 1.0, 0, 0)],
        )
        sim = CIHistorySimulator(tmp_path, project)

        rng = np.random.default_rng(123)
        records = []
        for cid in range(80):
            # 2 candidate tests per commit (signal in fail_rate_5)
            for ti in range(2):
                lbl = 1 if (ti == 0 and cid % 2 == 0) else 0
                rec = {
                    "commit": f"c_{cid}",
                    "commit_idx": cid,
                    "testName": f"t_cand_{ti}",
                    "label": lbl,
                    "actual_duration": 2.0 + ti,
                    "in_candidate_inventory": True,
                }
                for col in FEATURE_COLS:
                    rec[col] = float(rng.normal(loc=2.0 if lbl == 1 else 0.0, scale=0.5))
                records.append(rec)

            # 1 non-candidate test with NaN features; fails only on odd test commit 79
            noncand_rec = {
                "commit": f"c_{cid}",
                "commit_idx": cid,
                "testName": "t_noncand",
                "label": 1 if cid == 79 else 0,
                "actual_duration": 3.0,
                "in_candidate_inventory": False,
            }
            for col in FEATURE_COLS:
                noncand_rec[col] = np.nan
            records.append(noncand_rec)

        df_synth = pd.DataFrame(records)
        rows = run_one(sim, df_synth, seed=0)
        assert len(rows) > 0
        for r in rows:
            for col in (
                "pr_auc_test",
                "pr_auc_baseline_test",
                "brier_score_test",
                "brier_raw_test",
                "brier_baseline_test",
            ):
                assert col in r
                assert np.isfinite(r[col]), f"{col} should be finite"
            assert 0.0 <= r["pr_auc_baseline_test"] <= 1.0
            # ML metrics are evaluated strictly on in_candidate_inventory == True:
            # 8 positive candidates out of 32 test candidates = 0.25 (not 9/48 = 0.1875)
            assert r["pr_auc_baseline_test"] == pytest.approx(0.25)
            assert r["n_inv_miss_only_defective_commits"] == 1
            assert r["inv_miss_commit_rate_test"] == pytest.approx(1.0 / 9.0)
            # Test split has 9 defective commits (8 from t_cand_0 + commit 79 from t_noncand)
            assert r["n_def_test"] == 9
            if r["method"] == "global_conformal":
                if r.get("calibration_threshold_available", True):
                    assert r["cmr"] >= 1.0 / 9.0
                else:
                    assert np.isnan(r["cmr"])
                    assert r["selection_status"] == "unavailable_threshold"
            elif r["method"] == "retest_all":
                assert r["cmr"] == pytest.approx(0.0)

        table = aggregate_results(rows)
        for col in (
            "pr_auc_baseline_test_mean",
            "brier_raw_test_mean",
            "brier_baseline_test_mean",
            "brier_score_test_mean",
            "worst_seed_M",
            "worst_seed_N",
            "meets_conf_criteria",
            "meets_test_criteria",
        ):
            assert col in table.columns
            assert table[col].notna().all()
        fin_rows = table[table["cmr_mean"].notna()]
        assert len(fin_rows) > 0
        for col in ("worst_seed_exact_ci_high", "worst_seed_upper_95"):
            assert col in table.columns
            assert fin_rows[col].notna().all()


class TestAuditFourthRoundP0:
    """Fourth audit P0 checks: exact binomial CIs, pooled rolling CMR, manifest, split guard."""

    def test_exact_binomial_ci_and_one_sided_bound(self):
        from evaluate import compute_exact_binomial_ci_counts, evaluate_selection

        # 0 misses in 11 commits: exact one-sided 95% upper bound = 1 - 0.05^(1/11) ~= 0.2384
        cmr, lo, hi, up95 = compute_exact_binomial_ci_counts(n_missed=0, n_defective=11)
        assert cmr == pytest.approx(0.0)
        assert lo == pytest.approx(0.0)
        assert up95 == pytest.approx(1.0 - 0.05 ** (1.0 / 11.0))
        assert 0.28 < hi < 0.29  # Clopper-Pearson two-sided upper 95% bound ~= 0.2849

        # 59 commits with 0 misses achieves U_95 < 0.05
        _, _, _, up95_59 = compute_exact_binomial_ci_counts(n_missed=0, n_defective=59)
        assert up95_59 < 0.05

        df = pd.DataFrame({
            "commit_idx": list(range(11)),
            "testName": [f"t{i}" for i in range(11)],
            "label": [1] * 11,
            "actual_duration": [5.0] * 11,
            "_prob": [0.9] * 11,
        })
        res = evaluate_selection(df, np.ones(11, dtype=bool), "global_conformal", alpha=0.05)
        assert res["n_defective_commits"] == 11
        assert res["n_missed_defective_commits"] == 0
        assert res["cmr_exact_ci_low"] == pytest.approx(0.0)
        assert res["cmr_upper_95"] == pytest.approx(1.0 - 0.05 ** (1.0 / 11.0))

    def test_pooled_rolling_cmr_and_manifest(self, tmp_path: Path):
        import json
        from run_experiment import aggregate_rolling_results, write_run_manifest

        rolling_df = pd.DataFrame([
            {
                "project": "p1", "seed": 0, "window": 0, "method": "global_conformal",
                "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True,
                "n_def_test": 20, "n_missed_test": 0, "cmr": 0.0,
                "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
            },
            {
                "project": "p1", "seed": 0, "window": 1, "method": "global_conformal",
                "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True,
                "n_def_test": 20, "n_missed_test": 1, "cmr": 0.05,
                "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
            },
            {
                "project": "p1", "seed": 0, "window": 2, "method": "global_conformal",
                "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": False,
                "n_def_test": 5, "n_missed_test": 2, "cmr": 0.40,
                "pct_tests_selected": 0.3, "pct_duration_saved": 0.7,
            },
            {
                "project": "p1", "seed": 0, "window": 3, "method": "global_conformal",
                "alpha": 0.10, "status": "skipped", "sufficient_for_nonzero_threshold": False,
                "n_def_test": 2, "n_missed_test": 0, "cmr": np.nan,
                "pct_tests_selected": np.nan, "pct_duration_saved": np.nan,
            },
        ])
        pooled = aggregate_rolling_results(rolling_df)
        assert len(pooled) == 1
        row = pooled.iloc[0]
        # Pooled CMR weights by commits: (0 + 1 + 2) / (20 + 20 + 5) = 3/45, NOT unweighted mean 0.15
        assert row["pooled_n_def_test"] == 45
        assert row["pooled_n_missed_test_mean"] == pytest.approx(3.0)
        assert row["pooled_cmr_mean"] == pytest.approx(3.0 / 45.0)
        assert row["mean_window_cmr"] == pytest.approx(0.15)
        assert row["n_windows_insufficient_threshold"] == 1
        assert row["worst_seed_exact_ci_low"] < row["worst_seed_pooled_cmr"] < row["worst_seed_exact_ci_high"]

        mpath = write_run_manifest(
            run_dir=tmp_path,
            run_id="test_run_id",
            target_projects=["p1"],
            num_seeds=1,
            policy="confirmed_new_fail",
            include_fallback_parents=False,
            rolling=True,
            rolling_splits=3,
            strict_min_defective=0,
            completed_projects=["p1"],
        )
        data = json.loads(mpath.read_text(encoding="utf-8"))
        assert data["run_id"] == "test_run_id"
        assert data["completed_projects"] == ["p1"]
        assert "config_hash" in data and len(data["config_hash"]) == 12

    def test_single_class_candidate_split_rejected_cleanly(self, tmp_path: Path):
        from run_experiment import _validate_candidate_training_splits, run_rolling
        from simulator import CIHistorySimulator

        df_single = pd.DataFrame({
            "commit_idx": [0, 1],
            "testName": ["t1", "t1"],
            "label": [0, 0],
            "in_candidate_inventory": [True, True],
        })
        df_both = pd.DataFrame({
            "commit_idx": [0, 1],
            "testName": ["t1", "t1"],
            "label": [0, 1],
            "in_candidate_inventory": [True, True],
        })
        ok1, r1 = _validate_candidate_training_splits(df_single, df_both)
        assert ok1 is False and "train_cand" in r1
        ok2, r2 = _validate_candidate_training_splits(df_both, df_single)
        assert ok2 is False and "prob_cand" in r2

        # Rolling window where candidate training has only 0s (only non-candidate failed in train)
        project = "single_cls_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "S0")],
            patch_rows=[("S0", "App.java")],
            run_rows=[(1, "t1", 1.0, 0, 0)],
        )
        sim = CIHistorySimulator(tmp_path, project)

        recs = []
        for cid in range(40):
            # Candidates fail ONLY after cid >= 20 (so train window [0..9] has only label=0 candidates!)
            recs.append({
                "commit": f"c_{cid}",
                "commit_idx": cid,
                "testName": "t_cand",
                "label": 1 if cid >= 20 else 0,
                "actual_duration": 1.0,
                "in_candidate_inventory": True,
            })
        df_roll = pd.DataFrame(recs)
        rrows = run_rolling(sim, df_roll, seed=0, n_splits=2)
        assert len(rrows) > 0
        win0 = [r for r in rrows if r["window"] == 0]
        assert all(r["status"] == "skipped" for r in win0)
        assert any("train_cand_single_class" in r["skip_reason"] for r in win0)


class TestP1P2Extensions:
    """P1 & P2 verification: Platt vs Isotonic calibration, BSS, duration-weighted savings,
    miss-cause taxonomy, QTF & LatestFail+CC orderings, TTFF median/p90, and BEST_PROJECTS."""

    def test_best_projects_list_and_brier_skill_score(self):
        from models import compute_brier_skill_score
        from run_experiment import BEST_PROJECTS

        assert BEST_PROJECTS == [
            "apache@sling",
            "l0rdn1kk0n@wicket-bootstrap",
            "SonarSource@sonarqube",
            "deeplearning4j@deeplearning4j",
        ]
        assert compute_brier_skill_score(0.01, 0.04) == pytest.approx(0.75)
        assert compute_brier_skill_score(0.04, 0.04) == pytest.approx(0.0)
        assert compute_brier_skill_score(0.06, 0.04) == pytest.approx(-0.5)
        assert np.isnan(compute_brier_skill_score(0.01, 0.0))
        assert np.isnan(compute_brier_skill_score(float("nan"), 0.04))

    def test_platt_calibrator_and_prob_calib_cv_selection(self):
        from features import FEATURE_COLS
        from models import PlattCalibrator, evaluate_and_select_calibrators, train_lgbm

        rng = np.random.default_rng(7)
        rows = []
        for cid in range(60):
            for tid in range(4):
                lbl = 1 if (tid == 0 and cid % 4 == 0) else 0
                rec = {
                    "commit_idx": cid,
                    "testName": f"t_{tid}",
                    "label": lbl,
                    "in_candidate_inventory": True,
                }
                for col in FEATURE_COLS:
                    rec[col] = float(rng.normal(loc=2.5 if lbl == 1 else 0.0, scale=0.6))
                rows.append(rec)
        df = pd.DataFrame(rows)
        train_df = df[df["commit_idx"] < 30].copy()
        prob_df = df[df["commit_idx"] >= 30].copy()

        model = train_lgbm(train_df, FEATURE_COLS, seed=0, n_estimators=30)
        platt = PlattCalibrator().fit(model.predict_proba(prob_df[FEATURE_COLS])[:, 1], prob_df["label"].values)
        p_sig = platt.predict(model.predict_proba(prob_df[FEATURE_COLS])[:, 1])
        assert p_sig.shape == (len(prob_df),)
        assert np.all((p_sig > 0.0) & (p_sig < 1.0))

        cal_info = evaluate_and_select_calibrators(
            model, prob_df, FEATURE_COLS, train_prior=float(train_df["label"].mean()), n_splits=3
        )
        assert cal_info["selected_name"] in {"isotonic", "sigmoid"}
        assert np.isfinite(cal_info["prob_cv_brier_iso"])
        assert np.isfinite(cal_info["prob_cv_brier_sigmoid"])
        expected_winner = (
            "sigmoid"
            if cal_info["prob_cv_brier_sigmoid"] <= cal_info["prob_cv_brier_iso"]
            else "isotonic"
        )
        assert cal_info["selected_name"] == expected_winner

    def test_qtf_latest_fail_cc_and_ttff_quantiles(self):
        from evaluate import compare_all_methods, evaluate_selection

        # Two defective commits so median and p90 differ cleanly
        df = pd.DataFrame([
            # Commit 0: fast failing test t_fast (dur=1s), slow passing t_slow (dur=100s)
            {
                "commit": "c0", "commit_idx": 0, "testName": "t_slow", "label": 0,
                "actual_duration": 100.0, "duration_median_20": 100.0,
                "last_fail_dist": np.nan, "test_file_changed": 0, "same_package_changed": 0,
                "in_candidate_inventory": True, "_prob": 0.6,
            },
            {
                "commit": "c0", "commit_idx": 0, "testName": "t_fast", "label": 1,
                "actual_duration": 1.0, "duration_median_20": 1.0,
                "last_fail_dist": np.nan, "test_file_changed": 1, "same_package_changed": 1,
                "in_candidate_inventory": True, "_prob": 0.4,
            },
            # Commit 1: fast passing (dur=2s), medium failing (dur=20s) with coupling
            {
                "commit": "c1", "commit_idx": 1, "testName": "t_fast_p", "label": 0,
                "actual_duration": 2.0, "duration_median_20": 2.0,
                "last_fail_dist": np.nan, "test_file_changed": 0, "same_package_changed": 0,
                "in_candidate_inventory": True, "_prob": 0.7,
            },
            {
                "commit": "c1", "commit_idx": 1, "testName": "t_med_fail", "label": 1,
                "actual_duration": 20.0, "duration_median_20": 20.0,
                "last_fail_dist": 2.0, "test_file_changed": 1, "same_package_changed": 0,
                "in_candidate_inventory": True, "_prob": 0.5,
            },
        ])
        mask_all = np.ones(len(df), dtype=bool)
        res_qtf = evaluate_selection(df, mask_all, "qtf", alpha=0.10, order_by="qtf")
        # Commit 0 QTF runs t_fast (1s) first -> TTFF=1.0; Commit 1 runs t_fast_p (2s) then t_med_fail (20s) -> TTFF=22.0
        assert res_qtf["ttff"] == pytest.approx(11.5)
        assert res_qtf["ttff_median"] == pytest.approx(11.5)
        assert res_qtf["ttff_p90"] == pytest.approx(np.percentile([1.0, 22.0], 90))

        res_lfcc = evaluate_selection(df, mask_all, "latest_fail_cc", alpha=0.10, order_by="latest_fail_cc")
        # Commit 0 ties on last_fail_dist=NaN, but test_file_changed=1 puts t_fast first -> TTFF=1.0
        # Commit 1 last_fail_dist=2 puts t_med_fail first -> TTFF=20.0
        assert res_lfcc["ttff"] == pytest.approx(10.5)

        all_res = compare_all_methods(df, df["_prob"].values, threshold_global=0.5, tau_residual=0.5, alpha=0.10)
        method_names = {r["method"] for r in all_res}
        assert {"qtf", "latest_fail_cc", "global_conformal_qtf"}.issubset(method_names)

    def test_miss_cause_breakdown_and_duration_weighted_savings(self):
        from evaluate import analyze_miss_causes
        from run_experiment import build_savings_summary

        df = pd.DataFrame([
            # Commit 0: missing_from_inventory
            {"commit": "c0", "commit_idx": 0, "testName": "t0", "label": 0, "in_candidate_inventory": True, "run_count_total": 5},
            {"commit": "c0", "commit_idx": 0, "testName": "t0_noncand", "label": 1, "in_candidate_inventory": False, "run_count_total": np.nan},
            # Commit 1: empty_prefix (cand failure exists, 0 tests selected)
            {"commit": "c1", "commit_idx": 1, "testName": "t1", "label": 1, "in_candidate_inventory": True, "run_count_total": 5},
            # Commit 2: no_prior_history_low_score (other test selected, failing cand has run_count_total==0)
            {"commit": "c2", "commit_idx": 2, "testName": "t2_sel", "label": 0, "in_candidate_inventory": True, "run_count_total": 10},
            {"commit": "c2", "commit_idx": 2, "testName": "t2_fail_new", "label": 1, "in_candidate_inventory": True, "run_count_total": 0},
            # Commit 3: score_below_cutoff (other test selected, failing cand has history run_count_total==8)
            {"commit": "c3", "commit_idx": 3, "testName": "t3_sel", "label": 0, "in_candidate_inventory": True, "run_count_total": 10},
            {"commit": "c3", "commit_idx": 3, "testName": "t3_fail_hist", "label": 1, "in_candidate_inventory": True, "run_count_total": 8},
        ])
        sel_mask = np.array([True, False, False, True, False, True, False], dtype=bool)
        probs = np.array([0.8, 0.0, 0.1, 0.9, 0.05, 0.9, 0.2], dtype=float)
        counts, recs = analyze_miss_causes(df, sel_mask, probs_test=probs)
        assert counts["miss_missing_from_inventory"] == 1
        assert counts["miss_empty_prefix"] == 1
        assert counts["miss_no_prior_history"] == 1
        assert counts["miss_score_below_cutoff"] == 1
        assert counts["miss_total"] == 4
        assert [r["miss_cause"] for r in recs] == [
            "missing_from_inventory",
            "empty_prefix",
            "no_prior_history_low_score",
            "score_below_cutoff",
        ]

        # Duration-weighted savings test: P1 has total=900s (sel=90s -> 90% saved), P2 has total=100s (sel=100s -> 0% saved)
        raw_df = pd.DataFrame([
            {
                "project": "p1", "seed": 0, "method": "global_conformal", "alpha": 0.10,
                "guarantee_type": "conformal_marginal_guarantee",
                "pct_tests_selected": 0.10, "pct_duration_saved": 0.90, "cmr": 0.0,
                "total_test_duration": 900.0, "selected_test_duration": 90.0,
                "n_obs_pairs": 90, "n_selected_obs_pairs": 9,
                "n_defective_commits": 10, "n_missed_defective_commits": 0,
            },
            {
                "project": "p2", "seed": 0, "method": "global_conformal", "alpha": 0.10,
                "guarantee_type": "conformal_marginal_guarantee",
                "pct_tests_selected": 1.00, "pct_duration_saved": 0.00, "cmr": 0.0,
                "total_test_duration": 100.0, "selected_test_duration": 100.0,
                "n_obs_pairs": 10, "n_selected_obs_pairs": 10,
                "n_defective_commits": 10, "n_missed_defective_commits": 0,
            },
        ])
        sav = build_savings_summary(raw_df)
        macro = sav[sav["row_type"] == "macro_mean_across_projects"].iloc[0]
        dw = sav[sav["row_type"] == "duration_weighted_overall"].iloc[0]
        assert macro["pct_duration_saved"] == pytest.approx(0.45)
        # Duration-weighted: 1 - (90 + 100) / (900 + 100) = 0.81
        assert dw["pct_duration_saved"] == pytest.approx(0.81)
        assert dw["pct_tests_selected"] == pytest.approx(19.0 / 100.0)


class TestTask3MethodologyFixes:
    """Tests for skipped parent, label_as_of_job cutoff, label=None in budget/R(j),
    4-window non-overlapping rolling splits, and integer-count per-seed exact CIs."""

    def test_parent_all_skipped_not_confirmed_new_fail(self, tmp_path: Path):
        import simulator
        from simulator import CIHistorySimulator

        simulator._GLOBAL_JOB_TO_SHA_CACHE = None
        project = "skip_parent_proj"
        proj_dir = tmp_path / project
        proj_dir.mkdir(parents=True)
        pd.DataFrame([
            {"tr_job_id": 1, "git_commit_id": "A"},
            {"tr_job_id": 2, "git_commit_id": "B"},
        ]).to_csv(tmp_path / "tr_all_built_commits.csv", index=False)
        pd.DataFrame([
            {"sha": "A", "name": "App.java"},
            {"sha": "B", "name": "App.java"},
        ]).to_csv(proj_dir / f"{project}-patches.csv", index=False)
        pd.DataFrame([
            {"travisJobId": 1, "testName": "T1", "duration": 1.0, "count": 5, "failures": 0, "errors": 0, "skipped": 5},
            {"travisJobId": 2, "testName": "T1", "duration": 1.0, "count": 5, "failures": 1, "errors": 0, "skipped": 0},
        ]).to_csv(proj_dir / f"{project}.csv", index=False)

        sim = CIHistorySimulator(tmp_path, project)
        gt = sim.reveal_ground_truth("B", policy="confirmed_new_fail")
        tr = gt.test_results["T1"]
        assert tr.parent_status == "skipped"
        assert tr.label_status == "parent_skipped"
        assert tr.label is None

    def test_late_rerun_after_cutoff_does_not_change_label(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        project = "cutoff_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "B"), (100, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java")],
            run_rows=[
                (1, "T1", 1.0, 0, 0),    # A: pass
                (2, "T1", 1.0, 1, 0),    # B: initial fail before cutoff=50
                (100, "T1", 1.0, 0, 0),  # B: late rerun pass after cutoff=50
            ],
        )
        sim = CIHistorySimulator(tmp_path, project)
        gt_before = sim.reveal_ground_truth("B", policy="confirmed_new_fail", label_as_of_job=50)
        assert gt_before.test_results["T1"].label == 1
        assert gt_before.test_results["T1"].label_status == "confirmed_new_fail"

        gt_after = sim.reveal_ground_truth("B", policy="confirmed_new_fail", label_as_of_job=None)
        # Without environment metadata, fail->pass across jobs is ambiguous, NOT confirmed_flaky
        assert gt_after.test_results["T1"].flaky is False
        assert gt_after.test_results["T1"].label is None
        assert gt_after.test_results["T1"].label_status == "ambiguous_current_unknown_env"

    def test_label_none_kept_in_budget_and_residual_risk_not_cmr(self):
        from conformal import compute_tau_residual
        from evaluate import evaluate_selection

        df = pd.DataFrame([
            # Commit 0: confirmed defective (label==1)
            {"commit_idx": 0, "testName": "t0", "label": 1, "actual_duration": 10.0, "in_candidate_inventory": True, "_prob": 0.8},
            # Commit 1: indeterminate only (label=None), selected in budget, NOT in CMR denominator
            {"commit_idx": 1, "testName": "t1_none", "label": None, "actual_duration": np.nan, "in_candidate_inventory": True, "_prob": 0.9},
        ])
        tau = compute_tau_residual(df, df["_prob"].values, alpha=0.50)
        assert np.isfinite(tau)

        sel_mask = np.array([True, True], dtype=bool)
        res = evaluate_selection(df, sel_mask, "global_conformal", alpha=0.10)
        assert res["n_defective_commits"] == 1
        assert res["n_indeterminate_commits"] == 1
        assert res["pct_tests_selected"] == pytest.approx(1.0)
        assert res["pct_selected_unknown_duration"] == pytest.approx(0.5)
        assert res["cmr"] == pytest.approx(0.0)

    def test_rolling_time_splits_4_windows_non_overlapping(self):
        from models import rolling_time_splits

        df = pd.DataFrame({
            "commit_idx": list(range(100)),
            "testName": ["T1"] * 100,
            "label": [1 if i % 5 == 0 else 0 for i in range(100)],
        })
        splits = rolling_time_splits(df, n_splits=4)
        assert len(splits) == 4
        seen_test = set()
        for _, _, _, test_df in splits:
            cids = set(test_df["commit_idx"].unique())
            assert len(cids) > 0
            assert not (seen_test & cids)
            seen_test.update(cids)

    def test_exact_binomial_ci_per_seed_integer_counts(self):
        from run_experiment import aggregate_rolling_per_seed, aggregate_rolling_results

        rolling_df = pd.DataFrame([
            {"project": "p1", "seed": 0, "window": 0, "method": "global_conformal", "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True, "n_def_conf": 12, "n_def_test": 15, "n_missed_test": 1, "cmr": 1/15, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6},
            {"project": "p1", "seed": 0, "window": 1, "method": "global_conformal", "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True, "n_def_conf": 12, "n_def_test": 15, "n_missed_test": 1, "cmr": 1/15, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6},
            {"project": "p1", "seed": 1, "window": 0, "method": "global_conformal", "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True, "n_def_conf": 12, "n_def_test": 15, "n_missed_test": 0, "cmr": 0.0, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6},
            {"project": "p1", "seed": 1, "window": 1, "method": "global_conformal", "alpha": 0.10, "status": "ok", "sufficient_for_nonzero_threshold": True, "n_def_conf": 12, "n_def_test": 15, "n_missed_test": 0, "cmr": 0.0, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6},
        ])
        per_seed = aggregate_rolling_per_seed(rolling_df)
        assert len(per_seed) == 2
        assert per_seed.loc[per_seed["seed"] == 0, "pooled_n_missed_test"].iloc[0] == 2
        assert per_seed.loc[per_seed["seed"] == 0, "pooled_n_def_test"].iloc[0] == 30
        assert bool(per_seed.loc[per_seed["seed"] == 0, "meets_conf_criteria"].iloc[0]) is True
        # N=30 satisfies minimum N=29 for zero-miss power, but M=2/30 gives U_95 ~= 0.195 >= 0.10
        assert bool(per_seed.loc[per_seed["seed"] == 0, "meets_min_test_defects_for_zero_miss"].iloc[0]) is True
        assert bool(per_seed.loc[per_seed["seed"] == 0, "meets_test_criteria"].iloc[0]) is False
        # Seed 1 (0/30) gives U_95 ~= 0.095 < 0.10
        assert bool(per_seed.loc[per_seed["seed"] == 1, "meets_test_criteria"].iloc[0]) is True

        summary = aggregate_rolling_results(rolling_df)
        row = summary.iloc[0]
        assert row["worst_seed"] == 0
        assert row["worst_seed_M"] == 2
        assert row["worst_seed_N"] == 30
        assert bool(row["meets_test_criteria"]) is False

    def test_phase_label_cutoff_applied_in_run_one(self, tmp_path: Path):
        from run_experiment import _apply_phase_label_cutoffs
        from simulator import CIHistorySimulator

        project = "phase_cutoff_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "A"), (2, "B"), (10, "C"), (20, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java"), ("C", "App.java")],
            run_rows=[
                (1, "T1", 1.0, 0, 0),   # A: pass
                (2, "T1", 1.0, 1, 0),   # B: fail before C (job 10)
                (10, "T1", 1.0, 0, 0),  # C: next phase starts at job 10
                (20, "T1", 1.0, 0, 0),  # B: late rerun pass after C started
            ],
        )
        sim = CIHistorySimulator(tmp_path, project)
        train_df = pd.DataFrame([{"commit": "B", "commit_idx": 1, "testName": "T1", "label": 0.0, "label_status": "confirmed_flaky", "actual_duration": 1.0}])
        prob_df = pd.DataFrame([{"commit": "C", "commit_idx": 2, "testName": "T1", "label": 0.0, "label_status": "no_new_fail", "actual_duration": 1.0}])
        conf_df = pd.DataFrame(columns=train_df.columns)
        test_df = pd.DataFrame(columns=train_df.columns)

        tr_out, _, _, _ = _apply_phase_label_cutoffs(sim, "confirmed_new_fail", train_df, prob_df, conf_df, test_df)
        assert tr_out["label"].iloc[0] == 1.0
        assert tr_out["label_status"].iloc[0] == "confirmed_new_fail"


class TestReviewBugFixes:
    """Tests for the 5 review bugs fixed before final 4-project run."""

    def test_indeterminate_commits_excludes_unobserved_and_current_skipped(self):
        from evaluate import evaluate_selection

        df = pd.DataFrame([
            # Commit 0: confirmed fail (label==1)
            {"commit_idx": 0, "testName": "t0", "label": 1.0, "label_status": "confirmed_new_fail", "current_status": "fail", "actual_duration": 5.0, "_prob": 0.9},
            # Commit 1: ONLY unobserved_candidate -> NOT indeterminate fail
            {"commit_idx": 1, "testName": "t1", "label": None, "label_status": "unobserved_candidate", "current_status": "unobserved", "actual_duration": np.nan, "_prob": 0.5},
            # Commit 2: ONLY current_skipped -> NOT indeterminate fail
            {"commit_idx": 2, "testName": "t2", "label": None, "label_status": "current_skipped", "current_status": "skipped", "actual_duration": 1.0, "_prob": 0.5},
            # Commit 3: unknown_parent failing test -> IS indeterminate fail (1)
            {"commit_idx": 3, "testName": "t3", "label": None, "label_status": "unknown_parent", "current_status": "fail", "actual_duration": 10.0, "_prob": 0.8},
        ])
        res = evaluate_selection(df, np.ones(len(df), dtype=bool), "global_conformal", alpha=0.10)
        assert res["n_defective_commits"] == 1
        assert res["n_indeterminate_commits"] == 1

    def test_ttff_and_apfdc_include_selected_none_label_durations(self):
        from evaluate import compute_apfdc, compute_ttff_stats

        # Selected rank 1 = 90s test with label=None; rank 2 = 2s confirmed failure (label=1)
        df_sel = pd.DataFrame([
            {"commit_idx": 0, "testName": "t_none", "label": None, "actual_duration": 90.0, "_rank": 1},
            {"commit_idx": 0, "testName": "t_fail", "label": 1.0, "actual_duration": 2.0, "_rank": 2},
        ])
        ttff = compute_ttff_stats(df_sel)
        assert ttff["mean"] == pytest.approx(92.0)
        assert ttff["median"] == pytest.approx(92.0)
        apfdc = compute_apfdc(df_sel)
        # C_1 = 92, t_1 = 2, T = 92 -> 1 - (92 - 1) / (1 * 92) = 1 / 92
        assert apfdc == pytest.approx(1.0 / 92.0)

    def test_get_parent_test_status_all_skipped_returns_unknown(self, tmp_path: Path):
        import simulator
        from simulator import CIHistorySimulator, ParentStatus

        simulator._GLOBAL_JOB_TO_SHA_CACHE = None
        project = "skip_feature_proj"
        proj_dir = tmp_path / project
        proj_dir.mkdir(parents=True)
        pd.DataFrame([
            {"tr_job_id": 1, "git_commit_id": "A"},
            {"tr_job_id": 2, "git_commit_id": "B"},
        ]).to_csv(tmp_path / "tr_all_built_commits.csv", index=False)
        pd.DataFrame([
            {"sha": "A", "name": "App.java"},
            {"sha": "B", "name": "App.java"},
        ]).to_csv(proj_dir / f"{project}-patches.csv", index=False)
        pd.DataFrame([
            {"travisJobId": 1, "testName": "T1", "duration": 1.0, "count": 5, "failures": 0, "errors": 0, "skipped": 5},
            {"travisJobId": 2, "testName": "T1", "duration": 1.0, "count": 5, "failures": 0, "errors": 0, "skipped": 0},
        ]).to_csv(proj_dir / f"{project}.csv", index=False)

        sim = CIHistorySimulator(tmp_path, project)
        p_status = sim.get_parent_test_status("A", "T1", sim.get_commit_min_job("B"))
        assert p_status == ParentStatus.UNKNOWN

    def test_aggregate_results_worst_seed_no_ci_averaging_and_low_def_test(self, tmp_path: Path):
        from evaluate import compute_exact_binomial_ci_counts
        from features import FEATURE_COLS
        from run_experiment import aggregate_results, run_one
        from simulator import CIHistorySimulator

        # 1. Verify aggregate_results uses worst_seed integer M/N instead of averaging CIs
        _, lo0, hi0, up0 = compute_exact_binomial_ci_counts(2, 20)
        _, lo1, hi1, up1 = compute_exact_binomial_ci_counts(0, 20)
        rows = [
            {
                "project": "p1", "method": "global_conformal", "alpha": 0.10, "seed": 0,
                "cmr": 0.10, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
                "pct_duration_selected": 0.4, "ttff": 1.0, "apfdc": 0.8, "pr_auc_test": 0.5,
                "n_defective_commits": 20, "n_missed_defective_commits": 2,
                "n_def_conf_calib": 10, "n_def_test": 20,
                "cmr_exact_ci_low": lo0, "cmr_exact_ci_high": hi0, "cmr_upper_95": up0,
                "meets_conf_criteria": True, "meets_test_criteria": False,
            },
            {
                "project": "p1", "method": "global_conformal", "alpha": 0.10, "seed": 1,
                "cmr": 0.0, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
                "pct_duration_selected": 0.4, "ttff": 1.0, "apfdc": 0.8, "pr_auc_test": 0.5,
                "n_defective_commits": 20, "n_missed_defective_commits": 0,
                "n_def_conf_calib": 10, "n_def_test": 20,
                "cmr_exact_ci_low": lo1, "cmr_exact_ci_high": hi1, "cmr_upper_95": up1,
                "meets_conf_criteria": True, "meets_test_criteria": False,
            },
        ]
        table = aggregate_results(rows)
        assert "cmr_exact_ci_high_mean" not in table.columns
        assert table["worst_seed"].iloc[0] == 0
        assert table["worst_seed_M"].iloc[0] == 2
        assert table["worst_seed_N"].iloc[0] == 20
        assert table["worst_seed_exact_ci_high"].iloc[0] == pytest.approx(hi0)
        assert table["worst_seed_upper_95"].iloc[0] == pytest.approx(up0)
        assert bool(table["meets_conf_criteria"].iloc[0]) is True
        assert bool(table["meets_test_criteria"].iloc[0]) is False

        # 2. Verify run_one() runs cleanly when n_def_test == 4 < 5 (doesn't raise)
        project = "low_test_def_proj"
        _setup_rtp_project(
            tmp_path,
            project,
            job_sha_rows=[(1, "S0")],
            patch_rows=[("S0", "App.java")],
            run_rows=[(1, "t0", 1.0, 0, 0)],
        )
        sim = CIHistorySimulator(tmp_path, project)
        rng = np.random.default_rng(11)
        recs = []
        # 50 commits: 25 train (5 fail), 8 prob (2 fail), 7 conf (4 fail), 10 test (only 4 fail -> n_def_test=4)
        for cid in range(50):
            if cid < 25:
                is_fail = cid < 5
            elif cid < 33:
                is_fail = cid < 27
            elif cid < 40:
                is_fail = cid < 37
            else:
                is_fail = cid < 44
            for ti in range(2):
                lbl = 1 if (ti == 0 and is_fail) else 0
                rec = {
                    "commit": f"c_{cid}", "commit_idx": cid, "testName": f"t_{ti}",
                    "label": lbl, "actual_duration": 2.0, "in_candidate_inventory": True,
                }
                for col in FEATURE_COLS:
                    rec[col] = float(rng.normal(loc=2.0 if lbl == 1 else 0.0, scale=0.5))
                recs.append(rec)
        df_low = pd.DataFrame(recs)
        res_low = run_one(sim, df_low, seed=0)
        assert len(res_low) > 0
        assert res_low[0]["n_def_test"] == 4
        assert res_low[0]["meets_test_criteria"] is False


class TestFlakyHandlingSpec:
    """Comprehensive tests (Scenarios A-I) matching section 1 'Flacky тести' of PROEKTNI RISHENNYA."""

    @staticmethod
    def _build_env_project(tmp_path: Path, project: str, job_sha_rows, patch_rows, run_rows_with_env):
        import simulator
        simulator._GLOBAL_JOB_TO_SHA_CACHE = None
        proj_dir = tmp_path / project
        proj_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"tr_job_id": j, "git_commit_id": s} for j, s in job_sha_rows]).to_csv(
            tmp_path / "tr_all_built_commits.csv", index=False
        )
        pd.DataFrame([{"sha": s, "name": f} for s, f in patch_rows]).to_csv(
            proj_dir / f"{project}-patches.csv", index=False
        )
        recs = []
        for row in run_rows_with_env:
            j, t, d, f, e, env = row
            rec = {
                "travisJobId": j, "testName": t, "duration": d,
                "count": 1, "failures": f, "errors": e, "skipped": 0,
            }
            if env != "__OMIT_COL__":
                rec["environment_id"] = env
            recs.append(rec)
        pd.DataFrame(recs).to_csv(proj_dir / f"{project}.csv", index=False)

    def test_scenario_a_confirmed_flaky_same_env(self, tmp_path: Path):
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        proj = "scen_a_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "A")],
            patch_rows=[("A", "App.java")],
            run_rows_with_env=[
                (1, "T_flaky", 5.0, 1, 0, "linux-jdk11"),  # FAIL
                (2, "T_flaky", 5.0, 0, 0, "linux-jdk11"),  # PASS same env
            ],
        )
        sim = CIHistorySimulator(tmp_path, proj)
        tr = sim.reveal_ground_truth("A").test_results["T_flaky"]
        assert tr.flaky is True
        assert tr.label == 0
        assert tr.label_status == "confirmed_flaky"
        assert tr.environment_consistent is True
        assert tr.attempt_count == 2

        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)
        rows_t = df_clean[df_clean["testName"] == "T_flaky"]
        # One single negative training example for (commit, test), never two separate samples
        assert len(rows_t) == 1
        assert rows_t["label"].iloc[0] == 0.0
        assert bool(rows_t["flaky"].iloc[0]) is True

    def test_scenario_b_different_environments_not_flaky(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        proj = "scen_b_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "A")],
            patch_rows=[("A", "App.java")],
            run_rows_with_env=[
                (1, "T_env", 5.0, 1, 0, "jdk8"),   # FAIL in env1
                (2, "T_env", 5.0, 0, 0, "jdk11"),  # PASS in env2
            ],
        )
        sim = CIHistorySimulator(tmp_path, proj)
        tr = sim.reveal_ground_truth("A").test_results["T_env"]
        assert tr.flaky is False
        assert tr.label is None
        assert tr.label_status == "ambiguous_current_diff_env"
        assert tr.environment_consistent is False

    def test_scenario_c_unknown_environment_not_confirmed_flaky(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        proj = "scen_c_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "A")],
            patch_rows=[("A", "App.java")],
            run_rows_with_env=[
                (1, "T_noenv", 5.0, 1, 0, "__OMIT_COL__"),
                (2, "T_noenv", 5.0, 0, 0, "__OMIT_COL__"),
            ],
        )
        sim = CIHistorySimulator(tmp_path, proj)
        tr = sim.reveal_ground_truth("A").test_results["T_noenv"]
        assert tr.flaky is False
        assert tr.label is None
        assert tr.label_status == "ambiguous_current_unknown_env"
        assert tr.environment_consistent is None

    def test_scenario_d_flaky_duration_total_and_unknown_cost_budget(self, tmp_path: Path):
        from evaluate import evaluate_selection
        from features import build_features
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        proj = "scen_d_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "A"), (3, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java")],
            run_rows_with_env=[
                (1, "T_retry", 10.0, 1, 0, "env1"),  # attempt 1: 10s
                (2, "T_retry", 10.0, 0, 0, "env1"),  # attempt 2: 10s -> total 20s
                (3, "T_retry", 10.0, 0, 0, "env1"),  # B: single 10s run
            ],
        )
        sim = CIHistorySimulator(tmp_path, proj)
        tr_a = sim.reveal_ground_truth("A").test_results["T_retry"]
        assert tr_a.actual_duration == pytest.approx(10.0)
        assert tr_a.actual_duration_total == pytest.approx(20.0)
        assert tr_a.attempt_count == 2

        # Historical per-run duration feature on B must still be 10.0 (not 20.0)
        feat_b = build_features(sim, "B")
        assert feat_b["duration_median_20"].iloc[0] == pytest.approx(10.0)

        df_a = build_project_data(sim, policy="confirmed_new_fail")
        df_a_only = df_a[df_a["commit"] == "A"].copy()
        res_a = evaluate_selection(df_a_only, np.ones(len(df_a_only), dtype=bool), "retest_all", alpha=0.10)
        assert res_a["selected_test_duration"] == pytest.approx(20.0)
        assert res_a["selected_attempts"] == 2
        assert res_a["extra_retry_attempts_selected"] == 1

        # Unknown cost (NaN) must never be replaced with 0.0
        df_unk = pd.DataFrame([
            {"commit_idx": 0, "testName": "t_unk", "label": None, "actual_duration_total": np.nan, "attempt_count": 1},
        ])
        res_unk = evaluate_selection(df_unk, np.array([True]), "global_conformal", alpha=0.10)
        assert res_unk["n_selected"] == 1
        assert res_unk["pct_selected_unknown_duration"] == pytest.approx(1.0)
        assert np.isnan(res_unk["pct_duration_saved"])

    def test_scenario_e_flaky_and_confirmed_regression_same_commit(self, tmp_path: Path):
        from evaluate import compute_cmr
        from simulator import CIHistorySimulator

        proj = "scen_e_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "P"), (2, "C"), (3, "C")],
            patch_rows=[("P", "App.java"), ("C", "App.java")],
            run_rows_with_env=[
                (1, "TestA", 1.0, 0, 0, "env1"),  # parent pass
                (1, "TestB", 1.0, 0, 0, "env1"),  # parent pass
                (2, "TestA", 2.0, 1, 0, "env1"),  # TestA: FAIL -> PASS (flaky)
                (3, "TestA", 2.0, 0, 0, "env1"),
                (2, "TestB", 3.0, 1, 0, "env1"),  # TestB: FAIL (confirmed regression)
                (3, "TestB", 3.0, 1, 0, "env1"),
            ],
        )
        sim = CIHistorySimulator(tmp_path, proj)
        gt = sim.reveal_ground_truth("C")
        assert gt.test_results["TestA"].label == 0
        assert gt.test_results["TestA"].flaky is True
        assert gt.test_results["TestB"].label == 1

        df_c = pd.DataFrame([
            {"commit_idx": 1, "testName": "TestA", "label": gt.test_results["TestA"].label},
            {"commit_idx": 1, "testName": "TestB", "label": gt.test_results["TestB"].label},
        ])
        # Selecting only flaky TestA misses the regression -> CMR = 1.0
        assert compute_cmr(df_c, np.array([True, False])) == pytest.approx(1.0)
        # Selecting TestB detects the regression -> CMR = 0.0
        assert compute_cmr(df_c, np.array([False, True])) == pytest.approx(0.0)

    def test_scenario_f_flaky_only_commit_cmr_budget_conformal(self):
        from conformal import compute_conformal_scores, compute_tau_residual
        from evaluate import evaluate_selection

        # Flaky-only commit 0 + confirmed commit 1 (both with flaky + regression)
        df = pd.DataFrame([
            {"commit_idx": 0, "testName": "A_flaky", "label": 0, "flaky": True, "actual_duration_total": 12.0, "attempt_count": 2, "in_candidate_inventory": True, "_prob": 0.95},
            {"commit_idx": 1, "testName": "A_flaky", "label": 0, "flaky": True, "actual_duration_total": 10.0, "attempt_count": 2, "in_candidate_inventory": True, "_prob": 0.90},
            {"commit_idx": 1, "testName": "B_reg", "label": 1, "flaky": False, "actual_duration_total": 5.0, "attempt_count": 1, "in_candidate_inventory": True, "_prob": 0.40},
        ])
        scores = compute_conformal_scores(df, df["_prob"].values)
        # Commit 0 is flaky-only (no score); Commit 1 score comes ONLY from B_reg (0.40), NOT A_flaky (0.90)
        assert len(scores) == 1
        assert scores[0] == pytest.approx(0.40)

        # Residual risk tau still includes A_flaky probability before hitting B_reg at j*=2:
        # sorted on commit 1: [0.90, 0.40] -> j*=2, R(1) = 1 - (1 - 0.40) = 0.40
        tau = compute_tau_residual(df, df["_prob"].values, alpha=0.50)
        assert tau == pytest.approx(0.40)

        # Flaky-only test dataframe for CMR & budget check
        df_flaky_only = df[df["commit_idx"] == 0].copy()
        res_fo = evaluate_selection(df_flaky_only, np.array([True]), "global_conformal", alpha=0.10)
        assert res_fo["n_defective_commits"] == 0
        assert res_fo["cmr"] == pytest.approx(0.0)
        assert res_fo["pct_tests_selected"] == pytest.approx(1.0)
        assert res_fo["selected_test_duration"] == pytest.approx(12.0)

    def test_scenario_g_unknown_label_excluded_train_included_budget(self):
        from evaluate import evaluate_selection
        from run_experiment import _validate_candidate_training_splits

        df = pd.DataFrame([
            {"commit_idx": 0, "testName": "t_pos", "label": 1.0, "label_status": "confirmed_new_fail", "current_status": "fail", "actual_duration_total": 4.0, "attempt_count": 1, "in_candidate_inventory": True},
            {"commit_idx": 1, "testName": "t_unk", "label": np.nan, "label_status": "unknown_parent", "current_status": "fail", "actual_duration_total": 10.0, "attempt_count": 1, "in_candidate_inventory": True},
            {"commit_idx": 2, "testName": "t_neg", "label": 0.0, "label_status": "no_new_fail", "current_status": "pass", "actual_duration_total": 6.0, "attempt_count": 1, "in_candidate_inventory": True},
        ])
        train_cand = df[df["in_candidate_inventory"] & df["label"].notna()]
        assert len(train_cand) == 2
        ok, _ = _validate_candidate_training_splits(train_cand, train_cand)
        assert ok is True

        # Selecting only t_unk on commit 1 and missing t_pos -> CMR = 1.0, t_unk in budget & indeterminate count
        res = evaluate_selection(df, np.array([False, True, False]), "global_conformal", alpha=0.10)
        assert res["n_defective_commits"] == 1
        assert res["n_indeterminate_commits"] == 1
        assert res["cmr"] == pytest.approx(1.0)
        assert res["selected_test_duration"] == pytest.approx(10.0)
        assert res["n_selected"] == 1

    def test_scenario_h_non_inventory_tests_preserve_flaky_cost_and_cutoff(self, tmp_path: Path):
        from run_experiment import _apply_phase_label_cutoffs, build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        proj = "scen_h_proj"
        self._build_env_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B"), (10, "C"), (20, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java"), ("C", "App.java")],
            run_rows_with_env=[
                (1, "T_cand", 1.0, 0, 0, "env1"),
                (2, "T_cand", 1.0, 0, 0, "env1"),
                (2, "T_extra_flaky", 7.0, 1, 0, "env1"),   # before C starts (job 10)
                (10, "T_cand", 1.0, 0, 0, "env1"),         # phase cutoff = 10
                (20, "T_extra_flaky", 7.0, 0, 0, "env1"),  # late rerun pass after cutoff=10
            ],
        )
        sim = CIHistorySimulator(
            tmp_path, proj,
            test_inventory={"A": ["T_cand"], "B": ["T_cand"], "C": ["T_cand"]},
        )
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)
        extra = df_clean[(df_clean["commit"] == "B") & (df_clean["testName"] == "T_extra_flaky")]
        assert len(extra) == 1
        assert bool(extra["in_candidate_inventory"].iloc[0]) is False
        assert bool(extra["flaky"].iloc[0]) is True
        assert extra["label"].iloc[0] == 0.0
        assert extra["actual_duration_total"].iloc[0] == pytest.approx(14.0)
        assert int(extra["attempt_count"].iloc[0]) == 2

        # Phase cutoff at C's start (job 10) must reset B/T_extra_flaky back to single job 2 fail (non-flaky, 7s, 1 attempt)
        train_df = df_clean[df_clean["commit"] == "B"].copy()
        prob_df = df_clean[df_clean["commit"] == "C"].copy()
        tr_cut, _, _, _ = _apply_phase_label_cutoffs(
            sim, "confirmed_new_fail", train_df, prob_df, pd.DataFrame(columns=train_df.columns), pd.DataFrame(columns=train_df.columns)
        )
        row_cut = tr_cut[tr_cut["testName"] == "T_extra_flaky"].iloc[0]
        assert bool(row_cut["flaky"]) is False
        assert int(row_cut["attempt_count"]) == 1
        assert row_cut["actual_duration_total"] == pytest.approx(7.0)

    def test_scenario_i_no_future_flaky_leakage_into_features_or_selection(self, tmp_path: Path):
        from features import FEATURE_COLS, build_features
        from simulator import CIHistorySimulator

        for col in ("flaky", "flaky_reason", "actual_duration_total", "attempt_count", "environment_consistent"):
            assert col not in FEATURE_COLS

        feats = []
        for idx, b_runs in enumerate([
            [(2, "T1", 3.0, 0, 0, "env1")],                                 # future clean pass
            [(2, "T1", 3.0, 1, 0, "env1"), (3, "T1", 9.0, 0, 0, "env1")],  # future flaky
        ]):
            sub = tmp_path / f"v_{idx}"
            self._build_env_project(
                sub, "leak_proj",
                job_sha_rows=[(1, "A"), (2, "B")] + ([(3, "B")] if len(b_runs) > 1 else []),
                patch_rows=[("A", "App.java"), ("B", "App.java")],
                run_rows_with_env=[(1, "T1", 3.0, 0, 0, "env1")] + b_runs,
            )
            sim = CIHistorySimulator(sub, "leak_proj")
            feats.append(build_features(sim, "B"))

        pd.testing.assert_frame_equal(feats[0], feats[1])


class TestStatisticalIntegrityAndCIs:
    """Verify criteria logic, CI separation, rolling deduplication, and partial durations."""

    def test_meets_test_criteria_requires_upper_95_below_alpha_in_pooled_and_holdout(self):
        from evaluate import compute_exact_binomial_ci_counts
        from run_experiment import (
            aggregate_results,
            aggregate_rolling_per_seed,
            aggregate_rolling_results,
        )

        # Exact scenarios observed in wicket-bootstrap pooled rolling output:
        #   alpha=0.15, M=3, N=49 -> U_95 ~= 0.1507 >= 0.15 -> False
        #   alpha=0.20, M=7, N=49 -> U_95 ~= 0.2516 >= 0.20 -> False
        #   alpha=0.15, M=2, N=49 -> U_95 ~= 0.1230 < 0.15  -> True
        #   alpha=0.10, M=1, N=49 -> U_95 ~= 0.0932 < 0.10  -> True
        #   alpha=0.05, M=0, N=49 -> U_95 ~= 0.0593 >= 0.05 -> False
        cases = [
            ("residual_risk", 0.15, 3, 49, False),
            ("residual_risk", 0.20, 7, 49, False),
            ("global_conformal", 0.15, 2, 49, True),
            ("residual_risk", 0.10, 1, 49, True),
            ("global_conformal", 0.05, 0, 49, False),
        ]
        rolling_rows = []
        holdout_rows = []
        for method, alpha, m, n, expected in cases:
            cmr, ex_lo, ex_hi, up95 = compute_exact_binomial_ci_counts(m, n)
            rolling_rows.append({
                "project": "p1", "seed": 0, "window": 0, "method": method, "alpha": alpha,
                "status": "ok", "sufficient_for_nonzero_threshold": True,
                "n_def_conf": 25, "n_def_test": n, "n_missed_test": m, "cmr": cmr,
                "pct_tests_selected": 0.3, "pct_duration_saved": 0.7,
            })
            holdout_rows.append({
                "project": "p1", "method": method, "alpha": alpha, "seed": 0,
                "cmr": cmr, "pct_tests_selected": 0.3, "pct_duration_saved": 0.7,
                "pct_duration_selected": 0.3, "ttff": 1.0, "apfdc": 0.8, "pr_auc_test": 0.5,
                "n_defective_commits": n, "n_missed_defective_commits": m,
                "n_def_conf_calib": 25, "n_def_test": n,
                "cmr_clopper_pearson_one_sided_upper_95": up95,
                "cmr_clopper_pearson_two_sided_low": ex_lo,
                "cmr_clopper_pearson_two_sided_high": ex_hi,
                "meets_conf_criteria": True,
            })

        per_seed = aggregate_rolling_per_seed(pd.DataFrame(rolling_rows))
        pooled = aggregate_rolling_results(pd.DataFrame(rolling_rows))
        table = aggregate_results(holdout_rows)

        for method, alpha, _, _, expected in cases:
            ps_row = per_seed[(per_seed["method"] == method) & (per_seed["alpha"] == alpha)].iloc[0]
            po_row = pooled[(pooled["method"] == method) & (pooled["alpha"] == alpha)].iloc[0]
            tb_row = table[(table["method"] == method) & (table["alpha"] == alpha)].iloc[0]
            assert bool(ps_row["meets_test_criteria"]) is expected
            assert bool(po_row["meets_test_criteria"]) is expected
            assert bool(tb_row["meets_test_criteria"]) is expected

    def test_ci_bounds_never_conflated_across_per_seed_and_pooled(self):
        from scipy.stats import beta as sp_beta, norm as sp_norm
        from evaluate import evaluate_selection
        from run_experiment import aggregate_rolling_per_seed, aggregate_rolling_results

        # Check all representative M/N pairs (M=0, 1, 2, 3, 7 over N=49; M=0, 6 over N=30)
        z = float(sp_norm.ppf(0.975))
        z2 = z * z
        for m, n in [(0, 49), (1, 49), (2, 49), (3, 49), (7, 49), (0, 30), (6, 30)]:
            rolling_df = pd.DataFrame([
                {
                    "project": "p1", "seed": 0, "window": 0, "method": "global_conformal", "alpha": 0.10,
                    "status": "ok", "sufficient_for_nonzero_threshold": True,
                    "n_def_conf": 25, "n_def_test": n, "n_missed_test": m, "cmr": m / n,
                    "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
                },
            ])
            per_seed = aggregate_rolling_per_seed(rolling_df).iloc[0]
            pooled = aggregate_rolling_results(rolling_df).iloc[0]

            expected_cp_1s = float(1.0 - 0.05 ** (1.0 / n)) if m == 0 else float(sp_beta.ppf(0.95, m + 1, n - m))
            expected_cp_2s_lo = 0.0 if m == 0 else float(sp_beta.ppf(0.025, m, n - m + 1))
            expected_cp_2s_hi = float(sp_beta.ppf(0.975, m + 1, n - m))
            p_hat = m / n
            denom = 1.0 + z2 / n
            centre = (p_hat + z2 / (2.0 * n)) / denom
            spread = z * np.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom
            expected_wilson_lo = float(np.clip(centre - spread, 0.0, 1.0))
            expected_wilson_hi = float(np.clip(centre + spread, 0.0, 1.0))

            assert per_seed["pooled_cmr_clopper_pearson_one_sided_upper_95"] == pytest.approx(expected_cp_1s)
            assert per_seed["pooled_cmr_clopper_pearson_two_sided_low"] == pytest.approx(expected_cp_2s_lo)
            assert per_seed["pooled_cmr_clopper_pearson_two_sided_high"] == pytest.approx(expected_cp_2s_hi)
            assert per_seed["pooled_cmr_wilson_two_sided_low"] == pytest.approx(expected_wilson_lo)
            assert per_seed["pooled_cmr_wilson_two_sided_high"] == pytest.approx(expected_wilson_hi)

            # Pooled summary must match per-seed worst seed cleanly without mixing bounds
            assert pooled["worst_seed_clopper_pearson_one_sided_upper_95"] == pytest.approx(expected_cp_1s)
            assert pooled["worst_seed_clopper_pearson_two_sided_low"] == pytest.approx(expected_cp_2s_lo)
            assert pooled["worst_seed_clopper_pearson_two_sided_high"] == pytest.approx(expected_cp_2s_hi)
            assert pooled["worst_seed_wilson_two_sided_low"] == pytest.approx(expected_wilson_lo)
            assert pooled["worst_seed_wilson_two_sided_high"] == pytest.approx(expected_wilson_hi)

            # One-sided CP upper bound must be strictly below two-sided CP high and distinct from Wilson upper
            assert expected_cp_1s < expected_cp_2s_hi
            assert abs(expected_cp_1s - expected_wilson_hi) > 1e-3

        # Also check evaluate_selection returns all 3 separated CI kinds cleanly
        df_ev = pd.DataFrame({
            "commit_idx": list(range(49)),
            "testName": ["t0"] * 49,
            "label": [1] * 49,
            "actual_duration_total": [1.0] * 49,
            "_prob": [0.9] * 49,
        })
        res = evaluate_selection(df_ev, np.ones(49, dtype=bool), "global_conformal", alpha=0.10)
        assert res["cmr_clopper_pearson_one_sided_upper_95"] == pytest.approx(1.0 - 0.05 ** (1.0 / 49.0))
        assert res["cmr_clopper_pearson_two_sided_high"] == pytest.approx(float(sp_beta.ppf(0.975, 1, 49)))
        assert res["cmr_clopper_pearson_one_sided_upper_95"] < res["cmr_wilson_two_sided_high"]

    def test_rolling_defective_commits_non_overlapping_and_deduplicated(self):
        from models import rolling_time_splits
        from run_experiment import aggregate_rolling_per_seed, aggregate_rolling_results

        # 1. Verify rolling_time_splits produces zero overlapping test commits across varied n and k
        for n_commits in (40, 77, 100, 123, 333):
            df_c = pd.DataFrame({
                "commit_idx": list(range(n_commits)),
                "commit": [f"sha_{i}" for i in range(n_commits)],
                "testName": ["T1"] * n_commits,
                "label": [1 if i % 4 == 0 else 0 for i in range(n_commits)],
            })
            for k_splits in (1, 2, 3, 4, 5):
                splits = rolling_time_splits(df_c, n_splits=k_splits)
                seen_test = set()
                for _, _, _, test_df in splits:
                    cids = set(test_df["commit_idx"].unique())
                    assert not (seen_test & cids)
                    seen_test.update(cids)

        # 2. If rolling_df ever contains overlapping defective commit IDs across windows,
        # aggregate_rolling_per_seed / aggregate_rolling_results must deduplicate them
        dup_rolling = pd.DataFrame([
            {
                "project": "p1", "seed": 0, "window": 0, "method": "global_conformal", "alpha": 0.10,
                "status": "ok", "sufficient_for_nonzero_threshold": True,
                "n_def_conf": 20, "n_def_test": 3, "n_missed_test": 1,
                "defective_test_commit_ids": "sha_10;sha_11;sha_12",
                "missed_test_commit_ids": "sha_11",
                "cmr": 1.0 / 3.0, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
            },
            {
                "project": "p1", "seed": 0, "window": 1, "method": "global_conformal", "alpha": 0.10,
                "status": "ok", "sufficient_for_nonzero_threshold": True,
                "n_def_conf": 20, "n_def_test": 3, "n_missed_test": 1,
                "defective_test_commit_ids": "sha_12;sha_13;sha_14",
                "missed_test_commit_ids": "sha_12",
                "cmr": 1.0 / 3.0, "pct_tests_selected": 0.4, "pct_duration_saved": 0.6,
            },
        ])
        per_seed = aggregate_rolling_per_seed(dup_rolling).iloc[0]
        pooled = aggregate_rolling_results(dup_rolling).iloc[0]
        # Unique defective commits = {sha_10..sha_14} -> 5 (not 6); unique missed = {sha_11, sha_12} -> 2
        assert per_seed["pooled_n_def_test"] == 5
        assert per_seed["pooled_n_missed_test"] == 2
        assert per_seed["pooled_overlap_defective_commits"] == 1
        assert per_seed["pooled_cmr"] == pytest.approx(2.0 / 5.0)
        assert pooled["worst_seed_N"] == 5
        assert pooled["worst_seed_M"] == 2
        assert pooled["pooled_overlap_defective_commits_max"] == 1

    def test_partial_unknown_attempt_duration_never_returns_partial_sum(self, tmp_path: Path):
        import simulator
        from evaluate import compute_budget_saved, evaluate_selection
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        simulator._GLOBAL_JOB_TO_SHA_CACHE = None

        proj = "partial_dur_proj"
        proj_dir = tmp_path / proj
        proj_dir.mkdir(parents=True)
        pd.DataFrame([
            {"tr_job_id": 1, "git_commit_id": "A"},
            {"tr_job_id": 2, "git_commit_id": "A"},
            {"tr_job_id": 3, "git_commit_id": "B"},
        ]).to_csv(tmp_path / "tr_all_built_commits.csv", index=False)
        pd.DataFrame([
            {"sha": "A", "name": "App.java"},
            {"sha": "B", "name": "App.java"},
        ]).to_csv(proj_dir / f"{proj}-patches.csv", index=False)
        pd.DataFrame([
            # T_partial_flaky: attempt 1 = 12.0s fail, attempt 2 = NaN pass (same env1 -> still confirmed_flaky!)
            {"travisJobId": 1, "testName": "T_partial_flaky", "duration": 12.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0, "environment_id": "env1"},
            {"travisJobId": 2, "testName": "T_partial_flaky", "duration": np.nan, "count": 1, "failures": 0, "errors": 0, "skipped": 0, "environment_id": "env1"},
            # T_neg_corrupt: negative duration (-5.0s) treated as unknown + second attempt 4.0s -> partial_unknown
            {"travisJobId": 1, "testName": "T_neg_corrupt", "duration": -5.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0, "environment_id": "env1"},
            {"travisJobId": 2, "testName": "T_neg_corrupt", "duration": 4.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0, "environment_id": "env1"},
            # T_complete_reg: single known run 6.0s -> complete
            {"travisJobId": 3, "testName": "T_complete_reg", "duration": 6.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0, "environment_id": "env1"},
        ]).to_csv(proj_dir / f"{proj}.csv", index=False)

        sim = CIHistorySimulator(tmp_path, proj)
        gt_a = sim.reveal_ground_truth("A")
        tr_pf = gt_a.test_results["T_partial_flaky"]
        # Flaky classification under identical environment_id remains unchanged
        assert tr_pf.flaky is True
        assert tr_pf.label == 0
        assert tr_pf.label_status == "confirmed_flaky"
        # Full actual_duration_total must NOT emit partial 12.0!
        assert np.isnan(tr_pf.actual_duration_total)
        assert tr_pf.duration_total_known is False
        assert tr_pf.duration_total_status == "partial_unknown"
        assert tr_pf.n_unknown_duration_attempts == 1
        assert tr_pf.partial_duration_sum == pytest.approx(12.0)

        tr_nc = gt_a.test_results["T_neg_corrupt"]
        assert np.isnan(tr_nc.actual_duration_total)
        assert tr_nc.duration_total_known is False
        assert tr_nc.duration_total_status == "partial_unknown"
        assert tr_nc.partial_duration_sum == pytest.approx(4.0)

        df_all = build_project_data(sim, policy="confirmed_new_fail")
        df_a = df_all[df_all["commit"] == "A"].copy()
        assert df_a["actual_duration_total"].isna().all()
        assert (~df_a["duration_total_known"].astype(bool)).all()
        assert (df_a["duration_total_status"] == "partial_unknown").all()

        budget_a = compute_budget_saved(df_a, np.ones(len(df_a), dtype=bool), duration_col="actual_duration_total")
        assert np.isnan(budget_a["total_known_duration"])
        assert np.isnan(budget_a["pct_duration_saved"])
        assert budget_a["n_selected_unknown_duration"] == len(df_a)
        assert budget_a["n_selected_partial_unknown_duration"] == len(df_a)
        assert budget_a["pct_selected_unknown_duration"] == pytest.approx(1.0)

        # When mixed with a complete test on commit B, partial sums remain excluded from finite duration sum
        df_mix = df_all[df_all["testName"].isin(["T_partial_flaky", "T_complete_reg"])].copy()
        res_mix = evaluate_selection(df_mix, np.ones(len(df_mix), dtype=bool), "retest_all", alpha=0.10)
        assert res_mix["selected_test_duration"] == pytest.approx(6.0)
        assert res_mix["n_selected_partial_unknown_duration"] >= 1


# ===========================================================================
# Stage 2: CI Job -> Executed SHA Reconciliation & Matrix Provenance Tests
# ===========================================================================


class TestStage2MappingReconciliation:
    """Comprehensive tests for Stage 2 CI job->SHA reconciliation, PR merges,
    conservative unresolved job handling, chronological resplits, and
    same-build matrix sibling separation.
    """

    @staticmethod
    def _init_project(
        root: Path,
        project: str,
        built_rows: list,
        patch_rows: list,
        run_rows: list,
        pr_job_ids: list | None = None,
        tt_rows: list | None = None,
        verified_merges: dict | None = None,
        travis_yml: str | None = None,
    ) -> dict:
        proj_dir = root / project
        proj_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(built_rows, columns=["tr_job_id", "git_commit_id"]).to_csv(
            root / "tr_all_built_commits.csv", index=False
        )
        pd.DataFrame(patch_rows, columns=["sha", "name"]).to_csv(
            proj_dir / f"{project}-patches.csv", index=False
        )
        pd.DataFrame(run_rows).to_csv(proj_dir / f"{project}.csv", index=False)
        if pr_job_ids is not None:
            pd.DataFrame({"tr_job_id": pr_job_ids}).to_csv(
                proj_dir / f"{project}-pr.csv", index=False
            )
        if travis_yml is not None:
            (proj_dir / ".travis.yml").write_text(travis_yml, encoding="utf-8")

        ext_dir = root.parent / "external"
        ext_dir.mkdir(parents=True, exist_ok=True)
        tt_path = None
        if tt_rows is not None:
            tt_path = ext_dir / "travistorrent_extract.csv"
            pd.DataFrame(tt_rows).to_csv(tt_path, index=False)
        vm_path = None
        if verified_merges is not None:
            import json
            vm_path = ext_dir / "verified_merges.json"
            vm_path.write_text(json.dumps({project: verified_merges}), encoding="utf-8")
        return {"tt_path": tt_path, "vm_path": vm_path}

    def test_ambiguous_multi_sha_never_uses_keep_first(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        self._init_project(
            rtp, "ambig_proj",
            built_rows=[
                {"tr_job_id": 100, "git_commit_id": "SHA_FIRST"},
                {"tr_job_id": 100, "git_commit_id": "SHA_SECOND"},
                {"tr_job_id": 101, "git_commit_id": "SHA_OK"},
            ],
            patch_rows=[("SHA_FIRST", "A.java"), ("SHA_SECOND", "A.java"), ("SHA_OK", "B.java")],
            run_rows=[
                {"travisJobId": 100, "testName": "T1", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 101, "testName": "T1", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
        )
        sim = CIHistorySimulator(rtp, "ambig_proj", use_external_metadata=False)
        jm100 = sim.get_job_mapping(100)
        assert jm100.mapping_status == "ambiguous_mapping"
        assert jm100.executed_sha is None
        assert jm100.reported_sha == "SHA_FIRST"
        assert jm100.candidate_shas == ("SHA_FIRST", "SHA_SECOND")
        assert "SHA_FIRST" not in sim.get_all_commits()
        assert "SHA_SECOND" not in sim.get_all_commits()
        assert sim.get_all_commits() == ["SHA_OK"]
        assert [j.job_id for j in sim.get_unresolved_jobs()] == [100]

    def test_pr_without_verified_merge_never_assigns_branch_head(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        self._init_project(
            rtp, "pr_unverified_proj",
            built_rows=[
                {"tr_job_id": 200, "git_commit_id": "SHA_PR_HEAD"},
                {"tr_job_id": 201, "git_commit_id": "SHA_MAIN"},
            ],
            patch_rows=[("SHA_PR_HEAD", "F.java"), ("SHA_MAIN", "M.java")],
            run_rows=[
                {"travisJobId": 200, "testName": "T_pr", "duration": 2.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 201, "testName": "T_pr", "duration": 2.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
            pr_job_ids=[200],
        )
        sim = CIHistorySimulator(rtp, "pr_unverified_proj", use_external_metadata=False)
        jm = sim.get_job_mapping(200)
        assert jm.is_pr is True
        assert jm.mapping_status == "ambiguous_mapping"
        assert jm.executed_sha is None
        assert "SHA_PR_HEAD" not in sim.get_all_commits()
        assert sim.get_all_commits() == ["SHA_MAIN"]

    def test_missing_mapping_never_fabricates_pairs_preserves_counts(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        self._init_project(
            rtp, "miss_proj",
            built_rows=[{"tr_job_id": 10, "git_commit_id": "SHA_VALID"}],
            patch_rows=[("SHA_VALID", "Valid.java")],
            run_rows=[
                {"travisJobId": 10, "testName": "T1", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisJobId": 999, "testName": "T_miss_a", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 999, "testName": "T_miss_b", "duration": 2.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
        )
        sim = CIHistorySimulator(rtp, "miss_proj", use_external_metadata=False)
        jm = sim.get_job_mapping(999)
        assert jm.mapping_status == "missing_mapping"
        assert jm.executed_sha is None
        assert jm.raw_test_rows == 2
        assert jm.raw_failing_classes == 1
        cov = sim.get_mapping_coverage_summary()
        assert cov["total_jobs"] == 2
        assert cov["resolved_jobs"] == 1
        assert cov["missing_mapping_jobs"] == 1
        assert cov["raw_test_rows_unresolved"] == 2
        assert cov["raw_failing_rows_unresolved"] == 1
        assert sim.get_all_commits() == ["SHA_VALID"]

    def test_wicket_pr489_ci_metadata_resolves_already_failing_and_leaves_head_clean(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        p1_sha = "987d9951b2d6af00605aa0a23a922e29a472cc9b"
        head_sha = "8b00ba613de5b4051ffd8267a8c501cb8b53e2d3"
        merge_sha = "cf517e1c67865ca3d4b84492bbd1fa08460c4dfa"
        failing_tests = [f"de.agilecoders.Test{i}" for i in range(29)]
        run_rows = [
            {"travisJobId": 48016419, "testName": t, "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0}
            for t in failing_tests
        ] + [
            {"travisJobId": 48048747, "testName": t, "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0}
            for t in failing_tests
        ]
        paths = self._init_project(
            rtp, "l0rdn1kk0n@wicket-bootstrap",
            built_rows=[
                {"tr_job_id": 48016419, "git_commit_id": p1_sha},
                {"tr_job_id": 48048747, "git_commit_id": head_sha},
            ],
            patch_rows=[(p1_sha, "Base.java")],
            run_rows=run_rows,
            pr_job_ids=[48048747],
            verified_merges={
                merge_sha: {
                    "parents": [p1_sha, head_sha],
                    "changed_files": ["BootstrapLess.java", "BootstrapLessTest.java"],
                    "pr_number": 489,
                    "job_id": 48048747,
                    "head_sha": head_sha,
                    "source": "github_pr489_fetch_and_ci_parent_proof",
                }
            },
        )
        sim = CIHistorySimulator(
            rtp, "l0rdn1kk0n@wicket-bootstrap",
            verified_merges_path=paths["vm_path"],
            travistorrent_path="",
        )
        assert head_sha not in sim.get_all_commits()
        assert merge_sha in sim.get_all_commits()
        jm = sim.get_job_mapping(48048747)
        assert jm.mapping_status == "resolved_from_ci_metadata"
        assert jm.executed_sha == merge_sha
        assert jm.first_parent_sha == p1_sha
        assert jm.second_parent_sha == head_sha
        assert jm.reported_sha == head_sha
        assert sim.get_parent_sha(merge_sha) == p1_sha
        assert sim.get_second_parent_sha(merge_sha) == head_sha

        gt = sim.reveal_ground_truth(merge_sha)
        assert len(gt.test_results) == 29
        for tr in gt.test_results.values():
            assert tr.label == 0
            assert tr.label_status == "already_failing"
            assert tr.parent_status == "fail"
            assert tr.current_status == "fail"

    def test_dl4j_hidden_and_explicit_pr_disentangles_from_branch_push(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        base_sha = "6590bb22"
        branch_head = "895317a3"
        merge_hidden = "98d7c964"
        merge_explicit = "aaaa1111"
        head_only_pr = "bbbb2222"
        paths = self._init_project(
            rtp, "deeplearning4j@deeplearning4j",
            built_rows=[
                {"tr_job_id": 100, "git_commit_id": base_sha},
                # Non-PR push build on branch_head
                {"tr_job_id": 101, "git_commit_id": branch_head},
                # Hidden PR (NOT in -pr.csv, single entry in built_commits on branch_head!)
                {"tr_job_id": 102, "git_commit_id": branch_head},
                # Explicit PR (in -pr.csv on head_only_pr)
                {"tr_job_id": 103, "git_commit_id": head_only_pr},
            ],
            patch_rows=[(base_sha, "Base.java"), (branch_head, "Branch.java")],
            run_rows=[
                {"travisJobId": 100, "testName": "T_dl", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisJobId": 101, "testName": "T_dl", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisJobId": 102, "testName": "T_dl", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 103, "testName": "T_dl", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
            ],
            pr_job_ids=[103],
            tt_rows=[
                {
                    "tr_job_id": 102, "gh_project_name": "deeplearning4j/deeplearning4j",
                    "tr_build_id": 502, "gh_is_pr": True, "gh_pull_req_num": 4,
                    "tr_original_commit": merge_hidden,
                    "tr_virtual_merged_into": base_sha,
                    "git_trigger_commit": branch_head,
                    "tr_jobs": "[102]",
                },
                {
                    "tr_job_id": 103, "gh_project_name": "deeplearning4j/deeplearning4j",
                    "tr_build_id": 503, "gh_is_pr": True, "gh_pull_req_num": 5,
                    "tr_original_commit": merge_explicit,
                    "tr_virtual_merged_into": base_sha,
                    "git_trigger_commit": head_only_pr,
                    "tr_jobs": "[103]",
                },
            ],
            verified_merges={
                merge_hidden: {
                    "parents": [base_sha, branch_head],
                    "changed_files": ["MasterActor.java"],
                    "pr_number": 4,
                    "job_id": 102,
                    "head_sha": branch_head,
                    "source": "final-2017-01-25.csv+github_git_fetch",
                },
                merge_explicit: {
                    "parents": [base_sha, head_only_pr],
                    "changed_files": ["Worker.java"],
                    "pr_number": 5,
                    "job_id": 103,
                    "head_sha": head_only_pr,
                    "source": "final-2017-01-25.csv+github_git_fetch",
                },
            },
        )
        sim = CIHistorySimulator(
            rtp, "deeplearning4j@deeplearning4j",
            travistorrent_path=paths["tt_path"],
            verified_merges_path=paths["vm_path"],
        )
        # branch_head keeps ONLY its non-PR push job (pass), NOT job 102's PR failure!
        assert branch_head in sim.get_all_commits()
        assert head_only_pr not in sim.get_all_commits()
        assert merge_hidden in sim.get_all_commits()
        assert merge_explicit in sim.get_all_commits()

        gt_push = sim.reveal_ground_truth(branch_head)
        assert gt_push.test_results["T_dl"].current_status == "pass"
        assert gt_push.test_results["T_dl"].job_ids == (101,)

        gt_pr4 = sim.reveal_ground_truth(merge_hidden)
        assert gt_pr4.test_results["T_dl"].mapping_status == "resolved_from_travistorrent_pr_and_git_fetch"
        assert gt_pr4.test_results["T_dl"].second_parent_sha == branch_head
        assert gt_pr4.test_results["T_dl"].is_pr is True

    def test_travistorrent_non_pr_resolves_multi_sha_when_verified(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        paths = self._init_project(
            rtp, "multi_nonpr_proj",
            built_rows=[
                {"tr_job_id": 300, "git_commit_id": "SHA_WRONG"},
                {"tr_job_id": 300, "git_commit_id": "SHA_TRUE"},
            ],
            patch_rows=[("SHA_WRONG", "W.java"), ("SHA_TRUE", "T.java")],
            run_rows=[
                {"travisJobId": 300, "testName": "TestX", "duration": 3.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
            tt_rows=[
                {
                    "tr_job_id": 300, "gh_project_name": "multi_nonpr_proj",
                    "tr_build_id": 30, "gh_is_pr": False,
                    "tr_original_commit": "SHA_TRUE",
                    "tr_jobs": "[300]",
                }
            ],
        )
        sim = CIHistorySimulator(rtp, "multi_nonpr_proj", travistorrent_path=paths["tt_path"], verified_merges_path="")
        jm = sim.get_job_mapping(300)
        assert jm.mapping_status == "resolved_from_travistorrent_non_pr"
        assert jm.executed_sha == "SHA_TRUE"
        assert "SHA_WRONG" not in sim.get_all_commits()
        assert sim.get_all_commits() == ["SHA_TRUE"]

    def test_sling_recovery_rebuilds_chrono_splits_without_leakage_or_overlap(self, tmp_path: Path):
        from models import chrono_split_4
        from run_experiment import _apply_phase_label_cutoffs, build_project_data
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        # 6 chronological commits: half previously missing from tr_all_built_commits,
        # interleaved chronologically by job_id (10, 20, 30, 40, 50, 60)
        shas = [f"SHA_{i}" for i in range(1, 7)]
        built_rows = [
            {"tr_job_id": 20, "git_commit_id": shas[1]},
            {"tr_job_id": 50, "git_commit_id": shas[4]},
        ]
        patch_rows = [(s, "App.java") for s in shas]
        run_rows = [
            {"travisJobId": 10 * (i + 1), "testName": "T1", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0}
            for i in range(6)
        ]
        tt_rows = [
            {"tr_job_id": 10 * (i + 1), "gh_project_name": "apache/sling", "tr_build_id": 100 + i, "gh_is_pr": False, "tr_original_commit": shas[i], "tr_jobs": f"[{10 * (i + 1)}]"}
            for i in range(6)
        ]
        paths = self._init_project(
            rtp, "apache@sling", built_rows=built_rows, patch_rows=patch_rows, run_rows=run_rows, tt_rows=tt_rows
        )
        sim = CIHistorySimulator(rtp, "apache@sling", travistorrent_path=paths["tt_path"], verified_merges_path="")
        assert sim.get_all_commits() == shas  # Chronological rebuild by min job_id!

        df = build_project_data(sim, policy="confirmed_new_fail")
        tr_df, pr_df, cf_df, te_df = chrono_split_4(df, 0.50, 0.17, 0.17)
        tr_df, pr_df, cf_df, te_df = _apply_phase_label_cutoffs(
            sim, "confirmed_new_fail", tr_df, pr_df, cf_df, te_df
        )
        phase_sets = [set(x["commit"]) for x in (tr_df, pr_df, cf_df, te_df) if len(x) > 0]
        # Zero cross-phase SHA overlap
        for i in range(len(phase_sets)):
            for j in range(i + 1, len(phase_sets)):
                assert len(phase_sets[i] & phase_sets[j]) == 0
        # Strictly increasing chronological commit_idx across phases
        max_prev = -1
        for x in (tr_df, pr_df, cf_df, te_df):
            if len(x) > 0:
                assert int(x["commit_idx"].min()) > max_prev
                max_prev = int(x["commit_idx"].max())

    def test_conservative_label_none_only_when_executed_sha_confirmed(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        # Job 10 -> SHA_A (confirmed, root -> fail -> unknown_parent -> label=None at (commit, test) level)
        # Job 20 -> multi-SHA ambiguous (NOT confirmed -> ZERO commit pairs generated)
        # Job 30 -> missing (NOT confirmed -> ZERO commit pairs generated)
        self._init_project(
            rtp, "cons_proj",
            built_rows=[
                {"tr_job_id": 10, "git_commit_id": "SHA_A"},
                {"tr_job_id": 20, "git_commit_id": "SHA_B1"},
                {"tr_job_id": 20, "git_commit_id": "SHA_B2"},
            ],
            patch_rows=[("SHA_A", "A.java"), ("SHA_B1", "B.java"), ("SHA_B2", "B.java")],
            run_rows=[
                {"travisJobId": 10, "testName": "T_fail_root", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 20, "testName": "T_ambig", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisJobId": 30, "testName": "T_miss", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
            ],
        )
        sim = CIHistorySimulator(rtp, "cons_proj", use_external_metadata=False)
        assert sim.get_all_commits() == ["SHA_A"]
        tr_a = sim.reveal_ground_truth("SHA_A").test_results["T_fail_root"]
        assert tr_a.label is None
        assert tr_a.label_status == "unknown_parent"
        assert {j.job_id: j.mapping_status for j in sim.get_unresolved_jobs()} == {
            20: "ambiguous_mapping",
            30: "missing_mapping",
        }

    def test_matrix_sibling_same_build_never_counted_as_extra_retry(self, tmp_path: Path):
        from evaluate import compute_budget_saved
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        # Two sibling jobs 101 and 102 share SAME travisBuildId=5000 on SHA_MAT -> 1 build, NOT a retry!
        # Two separate builds 5001 (job 201) and 5002 (job 202) on SHA_REBUILD -> 2 sequential builds -> 1 extra retry.
        self._init_project(
            rtp, "mat_retry_proj",
            built_rows=[
                {"tr_job_id": 101, "git_commit_id": "SHA_MAT"},
                {"tr_job_id": 102, "git_commit_id": "SHA_MAT"},
                {"tr_job_id": 201, "git_commit_id": "SHA_REBUILD"},
                {"tr_job_id": 202, "git_commit_id": "SHA_REBUILD"},
            ],
            patch_rows=[("SHA_MAT", "A.java"), ("SHA_REBUILD", "B.java")],
            run_rows=[
                {"travisBuildId": 5000, "travisJobId": 101, "testName": "T_mat", "duration": 5.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisBuildId": 5000, "travisJobId": 102, "testName": "T_mat", "duration": 6.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisBuildId": 5001, "travisJobId": 201, "testName": "T_reb", "duration": 5.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisBuildId": 5002, "travisJobId": 202, "testName": "T_reb", "duration": 6.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
        )
        sim = CIHistorySimulator(rtp, "mat_retry_proj", use_external_metadata=False)
        tr_mat = sim.reveal_ground_truth("SHA_MAT").test_results["T_mat"]
        assert tr_mat.is_matrix_build is True
        assert tr_mat.n_jobs == 2
        assert tr_mat.n_builds == 1
        assert tr_mat.job_ids == (101, 102)
        assert tr_mat.build_ids == (5000,)
        assert tr_mat.attempt_count == 1
        assert tr_mat.cross_job_provenance == "same_build_matrix_consistent"

        tr_reb = sim.reveal_ground_truth("SHA_REBUILD").test_results["T_reb"]
        assert tr_reb.is_matrix_build is False
        assert tr_reb.n_builds == 2
        assert tr_reb.attempt_count == 2

        df = build_project_data(sim, policy="confirmed_new_fail")
        df_mat = df[df["commit"] == "SHA_MAT"]
        b_mat = compute_budget_saved(df_mat, np.ones(len(df_mat), dtype=bool), duration_col="actual_duration_total")
        assert b_mat["extra_retry_attempts_selected"] == 0

        df_reb = df[df["commit"] == "SHA_REBUILD"]
        b_reb = compute_budget_saved(df_reb, np.ones(len(df_reb), dtype=bool), duration_col="actual_duration_total")
        assert b_reb["extra_retry_attempts_selected"] == 1

    def test_matrix_sibling_mixed_outcomes_never_confirmed_flaky(self, tmp_path: Path):
        from evaluate import evaluate_selection
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        # Even when job 101 FAILS before job 102 PASSES and shares build_id=7000 (even with matching env string!),
        # sibling jobs of the same build MUST NEVER be classified as confirmed_flaky!
        self._init_project(
            rtp, "mat_mix_proj",
            built_rows=[
                {"tr_job_id": 100, "git_commit_id": "SHA_PREV"},
                {"tr_job_id": 101, "git_commit_id": "SHA_MIX"},
                {"tr_job_id": 102, "git_commit_id": "SHA_MIX"},
            ],
            patch_rows=[("SHA_PREV", "A.java"), ("SHA_MIX", "B.java")],
            run_rows=[
                {"travisBuildId": 6999, "travisJobId": 100, "testName": "T_mix", "duration": 2.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0, "environment_id": "e"},
                {"travisBuildId": 7000, "travisJobId": 101, "testName": "T_mix", "duration": 2.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0, "environment_id": "e"},
                {"travisBuildId": 7000, "travisJobId": 102, "testName": "T_mix", "duration": 2.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0, "environment_id": "e"},
            ],
        )
        sim = CIHistorySimulator(rtp, "mat_mix_proj", use_external_metadata=False)
        tr = sim.reveal_ground_truth("SHA_MIX").test_results["T_mix"]
        assert tr.flaky is False
        assert tr.label is None
        assert tr.label_status == "ambiguous_cross_job_matrix"
        assert tr.flaky_reason == "matrix_sibling_jobs_same_build"
        assert tr.cross_job_provenance == "same_build_matrix_mixed"
        assert tr.attempt_count == 1

        df = build_project_data(sim, policy="confirmed_new_fail")
        df_mix = df[df["commit"] == "SHA_MIX"].copy()
        res = evaluate_selection(df_mix, np.zeros(len(df_mix), dtype=bool), "test_mat", alpha=0.10)
        assert res["n_indeterminate_commits"] == 1

    def test_no_travis_yml_environment_inference(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        self._init_project(
            rtp, "yml_proj",
            built_rows=[
                {"tr_job_id": 1, "git_commit_id": "SHA_Y"},
                {"tr_job_id": 2, "git_commit_id": "SHA_Y"},
            ],
            patch_rows=[("SHA_Y", "App.java")],
            run_rows=[
                {"travisBuildId": 900, "travisJobId": 1, "testName": "T_yml", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
                {"travisBuildId": 900, "travisJobId": 2, "testName": "T_yml", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
            ],
            travis_yml="language: java\njdk:\n  - openjdk7\n  - openjdk8\n",
        )
        sim = CIHistorySimulator(rtp, "yml_proj", use_external_metadata=False)
        tr = sim.reveal_ground_truth("SHA_Y").test_results["T_yml"]
        assert tr.environment_consistent is None
        assert tr.flaky is False
        assert tr.label is None

    def test_provenance_columns_propagate_without_entering_features(self, tmp_path: Path):
        from features import FEATURE_COLS
        from run_experiment import _apply_phase_label_cutoffs, build_project_data
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        self._init_project(
            rtp, "prov_proj",
            built_rows=[
                {"tr_job_id": 1, "git_commit_id": "SHA_1"},
                {"tr_job_id": 2, "git_commit_id": "SHA_2"},
            ],
            patch_rows=[("SHA_1", "A.java"), ("SHA_2", "B.java")],
            run_rows=[
                {"travisBuildId": 10, "travisJobId": 1, "testName": "T_seen", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisBuildId": 11, "travisJobId": 2, "testName": "T_extra", "duration": 2.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
            ],
        )
        sim = CIHistorySimulator(rtp, "prov_proj", use_external_metadata=False)
        df = build_project_data(sim, policy="confirmed_new_fail")
        required_cols = [
            "source_version", "mapping_status", "mapping_source", "executed_sha",
            "reported_sha", "second_parent_sha", "is_pr", "pull_request_number",
            "job_ids", "build_ids", "n_jobs", "n_builds", "is_matrix_build",
            "cross_job_provenance",
        ]
        for c in required_cols:
            assert c in df.columns
            assert c not in FEATURE_COLS

        unobs = df[(df["commit"] == "SHA_2") & (df["testName"] == "T_seen")].iloc[0]
        assert unobs["label_status"] == "unobserved_candidate"
        assert unobs["cross_job_provenance"] == "unobserved_candidate"
        assert unobs["executed_sha"] == "SHA_2"

        extra = df[(df["commit"] == "SHA_2") & (df["testName"] == "T_extra")].iloc[0]
        assert extra["in_candidate_inventory"] == False  # noqa: E712
        assert extra["job_ids"] == "2"
        assert extra["build_ids"] == "11"
        assert int(extra["n_jobs"]) == 1
        assert int(extra["n_builds"]) == 1

        # Also exercise cutoff helper preserving columns cleanly
        df1 = df[df["commit"] == "SHA_1"].copy()
        df2 = df[df["commit"] == "SHA_2"].copy()
        empty = df.iloc[0:0].copy()
        out1, out2, _, _ = _apply_phase_label_cutoffs(sim, "confirmed_new_fail", df1, df2, empty, empty)
        assert list(out1.columns) == list(df.columns)
        assert list(out2.columns) == list(df.columns)

    def test_cache_isolation_and_before_after_simulator_contrast(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        # Two separate rtp dirs loaded back-to-back WITHOUT clearing _GLOBAL_JOB_TO_SHA_CACHE manually
        rtp_a = tmp_path / "rtp_a"
        rtp_b = tmp_path / "rtp_b"
        self._init_project(
            rtp_a, "p_a",
            built_rows=[{"tr_job_id": 1, "git_commit_id": "SHA_DIR_A"}],
            patch_rows=[("SHA_DIR_A", "A.java")],
            run_rows=[{"travisJobId": 1, "testName": "TA", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0}],
        )
        self._init_project(
            rtp_b, "p_b",
            built_rows=[{"tr_job_id": 1, "git_commit_id": "SHA_DIR_B"}],
            patch_rows=[("SHA_DIR_B", "B.java")],
            run_rows=[{"travisJobId": 1, "testName": "TB", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0}],
        )
        sim_a = CIHistorySimulator(rtp_a, "p_a", use_external_metadata=False)
        sim_b = CIHistorySimulator(rtp_b, "p_b", use_external_metadata=False)
        assert sim_a.get_all_commits() == ["SHA_DIR_A"]
        assert sim_b.get_all_commits() == ["SHA_DIR_B"]


# ===========================================================================
# Stage 2.2: Temporal Integrity, Fixed Boundaries & Completeness Tests
# ===========================================================================


class TestStage22TemporalIntegrity:
    """Tests ensuring full chronological commit timeline preservation,
    unshifted phase boundaries under unresolved mappings, cascade provenance,
    zero synthetic pairs, and Stage 0 vs Stage 2 transition tracking.
    """

    @staticmethod
    def _build_mixed_timeline(tmp_path: Path, n_commits: int = 20, ambiguous_indices=(2, 4, 7, 11)):
        from simulator import CIHistorySimulator

        rtp = tmp_path / "rtp"
        shas = [f"SHA_{i:02d}" for i in range(n_commits)]
        built_rows = []
        run_rows = []
        patch_rows = [(s, "App.java") for s in shas]
        for i, sha in enumerate(shas):
            jid = 100 + i
            built_rows.append({"tr_job_id": jid, "git_commit_id": sha})
            if i in ambiguous_indices:
                built_rows.append({"tr_job_id": jid, "git_commit_id": f"{sha}_ALT"})
                patch_rows.append((f"{sha}_ALT", "App.java"))
            # Make commit 15 (ConfCalib upper boundary if N=20 -> indices 13,14,15; Test = 16,17,18,19) fail;
            # also make ambiguous index 11 have raw fail and child 12 fail to test cascade.
            fail_flag = 1 if i in (11, 12, 15, 17) else 0
            run_rows.append({
                "travisJobId": jid,
                "testName": "T_core",
                "duration": 1.0,
                "count": 1,
                "failures": fail_flag,
                "errors": 0,
                "skipped": 0,
            })

        TestStage2MappingReconciliation._init_project(
            rtp, "tl_proj",
            built_rows=built_rows,
            patch_rows=patch_rows,
            run_rows=run_rows,
        )
        return CIHistorySimulator(rtp, "tl_proj", use_external_metadata=False), shas

    def test_ambiguous_commit_stays_in_temporal_registry(self, tmp_path: Path):
        sim, shas = self._build_mixed_timeline(tmp_path, n_commits=10, ambiguous_indices=(3, 6))
        full_tl = sim.get_full_timeline_commits()
        evaluable = sim.get_all_commits()
        assert full_tl == shas
        assert "SHA_03" in full_tl and "SHA_06" in full_tl
        assert "SHA_03" not in evaluable and "SHA_06" not in evaluable
        rec3 = sim.get_commit_completeness_record("SHA_03", include_fallback_parents=True)
        assert rec3.commit_evaluation_status == "unresolved_mapping"
        assert rec3.n_confirmed_jobs == 0
        assert rec3.n_ambiguous_jobs == 1

    def test_excluding_ambiguous_mapping_does_not_shift_phase_boundaries(self, tmp_path: Path):
        from models import chrono_split_4
        from run_experiment import build_project_data, filter_valid_pairs

        # Removing 3 Test commits + 1 Train commit (2, 17, 18, 19) drops evaluable commits to 16;
        # without full timeline preservation, floor(16*0.8)=12 -> SHA_13..SHA_15 would falsely shift ConfCalib->Test!
        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=20, ambiguous_indices=(2, 17, 18, 19))
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_use, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        tr, pr, cf, te = chrono_split_4(df_use, 0.50, 0.15, 0.15)
        # SHA_15 (analog of Wicket 4eef44a313) MUST stay in ConfCalib, NOT Test!
        assert "SHA_15" in set(cf["commit"])
        assert "SHA_15" not in set(te["commit"])
        # Test retains only its exact historical evaluable commit (SHA_16)
        assert set(te["commit"]) == {"SHA_16"}

    def test_no_duplicate_sha_across_phases(self, tmp_path: Path):
        from models import chrono_split_4, rolling_time_splits
        from run_experiment import build_project_data, filter_valid_pairs

        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=20, ambiguous_indices=(1, 5, 11))
        pmap = sim.get_commit_phase_map(0.50, 0.15, 0.15, include_fallback_parents=True)
        assert len(pmap) == 20

        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_use, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)
        phases = chrono_split_4(df_use, 0.50, 0.15, 0.15)
        phase_sets = [set(p["commit"]) for p in phases]
        for i in range(4):
            for j in range(i + 1, 4):
                assert len(phase_sets[i] & phase_sets[j]) == 0

        # Rolling windows must also preserve non-overlapping test windows
        wins = rolling_time_splits(df_use, n_splits=2, min_train_frac=0.30, prob_calib_frac=0.15, conf_calib_frac=0.15, test_frac=0.15)
        t0, t1 = set(wins[0][3]["commit"]), set(wins[1][3]["commit"])
        assert len(t0 & t1) == 0

    def test_unknown_parent_never_becomes_negative_label_zero(self, tmp_path: Path):
        from run_experiment import build_project_data

        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=10, ambiguous_indices=(4,))
        # Commit 5 fails right after ambiguous commit 4 (parent_status UNKNOWN) -> label MUST be None!
        # Let's build explicit commit 4 ambiguous & commit 5 failing cleanly
        rtp = tmp_path / "rtp_up"
        TestStage2MappingReconciliation._init_project(
            rtp, "up_proj",
            built_rows=[
                {"tr_job_id": 1, "git_commit_id": "P_AMB1"},
                {"tr_job_id": 1, "git_commit_id": "P_AMB2"},
                {"tr_job_id": 2, "git_commit_id": "CHILD"},
            ],
            patch_rows=[("P_AMB1", "A.java"), ("P_AMB2", "A.java"), ("CHILD", "A.java")],
            run_rows=[
                {"travisJobId": 1, "testName": "T1", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisJobId": 2, "testName": "T1", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
            ],
        )
        from simulator import CIHistorySimulator
        s = CIHistorySimulator(rtp, "up_proj", use_external_metadata=False)
        gt = s.reveal_ground_truth("CHILD")
        tr = gt.test_results["T1"]
        assert tr.label is None
        assert tr.label_status == "unknown_parent"
        df = build_project_data(s)
        row = df[(df["commit"] == "CHILD") & (df["testName"] == "T1")].iloc[0]
        assert pd.isna(row["label"])
        assert row["commit_evaluation_status"] == "unresolved_parent"

    def test_parent_cascade_positive_loss_tracked_in_completeness_audit(self, tmp_path: Path):
        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=20, ambiguous_indices=(11,))
        # SHA_11 is ambiguous (analog of 26c2600790 / 72183f394c), SHA_12 fails right after it -> cascade!
        rec12 = sim.get_commit_completeness_record("SHA_12", include_fallback_parents=True)
        assert rec12.parent_sha == "SHA_11"
        assert rec12.parent_mapping_status == "unresolved_mapping"
        assert rec12.unresolved_due_to_parent_mapping is True
        assert rec12.commit_evaluation_status == "unresolved_parent"
        assert rec12.n_label_none == 1
        assert rec12.n_label_1 == 0

    def test_phase_transition_between_naive_and_preserved_boundaries(self, tmp_path: Path):
        from models import chrono_split_4
        from run_experiment import build_project_data, filter_valid_pairs

        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=20, ambiguous_indices=(2, 17, 18, 19))
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_use, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        # Shifted split (ignoring timeline_indices, as Stage 2 did before Stage 2.2)
        shifted = chrono_split_4(df_use, 0.50, 0.15, 0.15, timeline_indices=sorted(df_use["commit_idx"].unique()))
        # Preserved split (Stage 2.2)
        preserved = chrono_split_4(df_use, 0.50, 0.15, 0.15)
        assert "SHA_15" in set(shifted[3]["commit"])    # Falsely shifted into Test
        assert "SHA_15" in set(preserved[2]["commit"])  # Preserved cleanly in ConfCalib!

    def test_potentially_defective_unresolved_commit_retained_in_coverage_stats(self, tmp_path: Path):
        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=10, ambiguous_indices=(3,))
        # Replace commit 3 run failing count via dedicated fixture with failures=2
        rtp = tmp_path / "rtp_pot"
        TestStage2MappingReconciliation._init_project(
            rtp, "pot_proj",
            built_rows=[
                {"tr_job_id": 1, "git_commit_id": "A"},
                {"tr_job_id": 2, "git_commit_id": "B1"},
                {"tr_job_id": 2, "git_commit_id": "B2"},
            ],
            patch_rows=[("A", "A.java"), ("B1", "B.java"), ("B2", "B.java")],
            run_rows=[
                {"travisJobId": 1, "testName": "T1", "duration": 1.0, "count": 1, "failures": 0, "errors": 0, "skipped": 0},
                {"travisJobId": 2, "testName": "T1", "duration": 1.0, "count": 1, "failures": 1, "errors": 0, "skipped": 0},
            ],
        )
        from simulator import CIHistorySimulator
        s = CIHistorySimulator(rtp, "pot_proj", use_external_metadata=False)
        recs = s.get_commit_completeness_records(include_fallback_parents=True)
        by_sha = {r.commit_sha: r for r in recs}
        assert len(recs) == 2
        assert by_sha["B1"].commit_evaluation_status == "unresolved_mapping"
        assert by_sha["B1"].potentially_defective_raw is True
        assert by_sha["B1"].raw_failing_classes_ambiguous == 1
        assert by_sha["B1"].mapping_coverage == 0.0

    def test_no_synthetic_commit_test_pairs_for_unresolved_commits(self, tmp_path: Path):
        from features import build_features
        from run_experiment import build_project_data

        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=10, ambiguous_indices=(4, 7))
        assert len(build_features(sim, "SHA_04")) == 0
        df = build_project_data(sim, policy="confirmed_new_fail")
        assert "SHA_04" not in set(df["commit"])
        assert "SHA_07" not in set(df["commit"])
        rec4 = sim.get_commit_completeness_record("SHA_04", include_fallback_parents=True)
        assert rec4.n_candidate_tests == 0
        assert rec4.n_observed_tests == 0
        assert rec4.n_label_1 == 0
        assert rec4.n_label_0 == 0

    def test_all_four_projects_have_full_temporal_registry_and_exact_counts(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        # 1. Verify synthetic 4-project registry invariants (Sling recovery, Wicket boundary, SonarQube cascade, DL4J PRs)
        sim_w, _ = self._build_mixed_timeline(tmp_path / "w", n_commits=20, ambiguous_indices=(2, 5, 11))
        recs_w = sim_w.get_commit_completeness_records(include_fallback_parents=True)
        assert len(recs_w) == 20
        assert {r.commit_evaluation_status for r in recs_w}.issubset({
            "fully_observed", "partially_observed", "unresolved_mapping", "unresolved_parent", "no_confirmed_ci_result"
        })

        # 2. If Stage 2.2 real-project output table exists, verify exact timeline sizes for all 4 projects
        tl_csv = Path(__file__).resolve().parent.parent / "outputs" / "runs" / "stage2_2_temporal_integrity" / "full_commit_timeline.csv"
        if tl_csv.exists():
            tl = pd.read_csv(tl_csv, usecols=["project", "phase", "commit_sha", "parent_source"])
            assert tl[tl["project"] == "apache@sling"]["commit_sha"].nunique() == 4933
            assert len(tl[(tl["project"] == "l0rdn1kk0n@wicket-bootstrap") & (tl["parent_source"] == "git_parent")]) == 795
            assert len(tl[(tl["project"] == "SonarSource@sonarqube") & (tl["parent_source"] == "git_parent")]) == 2973
            assert tl[tl["project"] == "deeplearning4j@deeplearning4j"]["commit_sha"].nunique() == 927

    def test_stage0_vs_stage2_sha_level_transition_comparison(self, tmp_path: Path):
        from models import chrono_split_4
        from run_experiment import build_project_data, filter_valid_pairs

        sim, _ = self._build_mixed_timeline(tmp_path, n_commits=20, ambiguous_indices=(2, 4, 7, 11))
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_use, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)
        tr, pr, cf, te = chrono_split_4(df_use, 0.50, 0.15, 0.15)
        phase_of_s22 = {}
        for pname, p_df in (("Train", tr), ("ProbCalib", pr), ("ConfCalib", cf), ("Test", te)):
            for s in p_df["commit"].unique():
                phase_of_s22[s] = pname

        recs = {r.commit_sha: r for r in sim.get_commit_completeness_records(include_fallback_parents=True)}
        # Every evaluable commit gets identical phase from chrono_split_4 and get_commit_phase_map!
        for sha, ph in phase_of_s22.items():
            assert recs[sha].phase == ph
        # Unresolved commits occupy exact expected chronological phase slots
        assert recs["SHA_02"].phase == "Train"
        assert recs["SHA_11"].phase == "ProbCalib"


# (main runner placed at end of file so all suites execute cleanly)



# ===================================================================
# Stage 3: Static Git-Tree & Maven POM Candidate Inventory Tests
# ===================================================================

_ROOT_POM_TMPL = """<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>demo-parent</artifactId>
  <version>1.0.0</version>
  <packaging>{packaging}</packaging>
  {modules_xml}
  {build_xml}
</project>
"""


class TestStage3StaticTestInventory:
    """Verify Stage 3 pre-execution Git+POM inventory, Wicket controls, module identity, and zero leakage."""

    @staticmethod
    def _java_test(pkg: str, cls: str, body: str = "@Test public void ok() {}", extra_imports: str = "") -> str:
        return (
            f"package {pkg};\n"
            f"import org.junit.Test;\n"
            f"{extra_imports}\n"
            f"public class {cls} {{\n    {body}\n}}\n"
        )

    def test_1_unobserved_test_without_history_remains_candidate(self, tmp_path: Path):
        from features import build_features
        from simulator import CIHistorySimulator
        from static_inventory import STATUS_OBSERVED_HISTORICAL, STATUS_UNOBSERVED_CANDIDATE

        proj = "s3_unobs"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "src/main/java/App.java"), ("B", "src/main/java/Service.java")],
            run_rows=[
                (1, "com.example.AlphaTest", 1.5, 0, 0),
                (2, "com.example.AlphaTest", 1.2, 0, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree_files = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/BrandNewNeverRunTest.java": self._java_test("com.example", "BrandNewNeverRunTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_files, "B": tree_files})

        cands_b = sim.get_candidate_tests("B")
        assert cands_b == ["com.example.AlphaTest", "com.example.BrandNewNeverRunTest"]

        detailed_b = {r.fqcn: r for r in sim.get_detailed_candidate_inventory("B")}
        assert detailed_b["com.example.AlphaTest"].inventory_status == STATUS_OBSERVED_HISTORICAL
        new_rec = detailed_b["com.example.BrandNewNeverRunTest"]
        assert new_rec.inventory_status == STATUS_UNOBSERVED_CANDIDATE
        assert new_rec.included_in_inventory is True
        assert new_rec.test_framework == "junit4"
        assert new_rec.changed_in_commit is False

        feat_b = build_features(sim, "B")
        row_new = feat_b[feat_b["testName"] == "com.example.BrandNewNeverRunTest"].iloc[0]
        assert int(row_new["run_count_total"]) == 0
        assert int(row_new["duration_history_known"]) == 0
        assert int(row_new["last_observed_status"]) == -1
        assert int(row_new["last_fail_dist"]) == -1
        assert np.isnan(row_new["duration_median_20"])
        assert np.isnan(row_new["duration_p90_20"])

    def test_2_wicket_rating_config_test_included(self, tmp_path: Path):
        from features import build_features
        from simulator import CIHistorySimulator
        from static_inventory import GitCommitTreeStore, STATUS_UNOBSERVED_CANDIDATE, StaticTestInventoryBuilder

        # A. Synthetic faithful reproduction of Wicket b812dc90
        proj = "wicket_synth"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(10, "C1"), (20, "B812")],
            patch_rows=[
                ("C1", "bootstrap-core/src/main/java/de/agilecoders/Core.java"),
                ("B812", "bootstrap-extensions/src/main/java/de/agilecoders/wicket/extensions/markup/html/bootstrap/form/rating/RatingCssResourceReference.java"),
            ],
            run_rows=[
                (10, "de.agilecoders.wicket.core.AlphaCoreTest", 0.2, 0, 0),
                (20, "de.agilecoders.wicket.core.AlphaCoreTest", 0.2, 0, 0),
            ],
        )
        root_pom = _ROOT_POM_TMPL.format(
            packaging="pom",
            modules_xml="<modules><module>bootstrap-core</module><module>bootstrap-extensions</module></modules>",
            build_xml="",
        )
        core_pom = "<project><modelVersion>4.0.0</modelVersion><groupId>de.agilecoders.wicket</groupId><artifactId>wicket-bootstrap-core</artifactId><version>0.9</version></project>"
        ext_pom = "<project><modelVersion>4.0.0</modelVersion><groupId>de.agilecoders.wicket</groupId><artifactId>wicket-bootstrap-extensions</artifactId><version>0.9</version></project>"
        rating_src = (
            "package de.agilecoders.wicket.extensions.markup.html.bootstrap.form.rating;\n"
            "import org.junit.Assert;\nimport org.junit.Test;\n"
            "public class RatingConfigTest extends Assert {\n"
            "    @Test public void empty() {}\n"
            "    @Test public void initval() {}\n"
            "}\n"
        )
        core_src = self._java_test("de.agilecoders.wicket.core", "AlphaCoreTest")
        tree_b812 = {
            "pom.xml": root_pom,
            ".travis.yml": "language: java\n",
            "bootstrap-core/pom.xml": core_pom,
            "bootstrap-extensions/pom.xml": ext_pom,
            "bootstrap-core/src/test/java/de/agilecoders/wicket/core/AlphaCoreTest.java": core_src,
            "bootstrap-extensions/src/test/java/de/agilecoders/wicket/extensions/markup/html/bootstrap/form/rating/RatingConfigTest.java": rating_src,
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"C1": tree_b812, "B812": tree_b812})
        rfq = "de.agilecoders.wicket.extensions.markup.html.bootstrap.form.rating.RatingConfigTest"
        assert rfq in sim.get_candidate_tests("B812")
        recs = {r.fqcn: r for r in sim.get_detailed_candidate_inventory("B812")}
        assert recs[rfq].module == "bootstrap-extensions"
        assert recs[rfq].inventory_status == STATUS_UNOBSERVED_CANDIDATE
        assert recs[rfq].changed_in_commit is False

        # B. Real bare Git repo verification on commit b812dc909fe6257364dabe8301c45b6d2a7b8264
        real_repo = Path(__file__).resolve().parent.parent / "rtp-torrent" / "repo" / "l0rdn1kk0n@wicket-bootstrap"
        b812_sha = "b812dc909fe6257364dabe8301c45b6d2a7b8264"
        if real_repo.exists():
            store = GitCommitTreeStore(real_repo)
            if store.has_commit(b812_sha):
                inv = StaticTestInventoryBuilder(store).build_static_inventory(
                    b812_sha,
                    changed_files=["bootstrap-extensions/src/main/java/de/agilecoders/wicket/extensions/markup/html/bootstrap/form/rating/RatingCssResourceReference.java"],
                )
                assert rfq in inv.get_candidate_fqcns()
                r_real = inv.fqcn_to_records[rfq][0]
                assert r_real.module == "bootstrap-extensions"
                assert r_real.included_in_inventory is True
                assert r_real.test_framework == "junit4"
                assert r_real.changed_in_commit is False

    def test_3_integration_test_marker_excluded(self, tmp_path: Path):
        from simulator import CIHistorySimulator
        from static_inventory import (
            GitCommitTreeStore,
            STATUS_EXCLUDED_BY_BUILD_CONFIG,
            STATUS_EXCLUDED_MARKER_OR_NON_TEST,
            StaticTestInventoryBuilder,
        )

        proj = "marker_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A")],
            patch_rows=[("A", "pom.xml")],
            run_rows=[(1, "de.agilecoders.wicket.core.UnitOkTest", 0.5, 0, 0)],
        )
        core_pom = """<project xmlns="http://maven.apache.org/POM/4.0.0">
          <modelVersion>4.0.0</modelVersion>
          <groupId>de.agilecoders.wicket</groupId><artifactId>bootstrap-core</artifactId><version>1.0</version>
          <build><plugins>
            <plugin>
              <artifactId>maven-surefire-plugin</artifactId>
              <configuration>
                <includes><include>**/*.class</include></includes>
                <excludedGroups>de.agilecoders.wicket.core.test.IntegrationTest</excludedGroups>
              </configuration>
            </plugin>
          </plugins></build>
        </project>"""
        tree_a = {
            "pom.xml": core_pom,
            ".travis.yml": "language: java\n",
            "src/test/java/de/agilecoders/wicket/core/test/IntegrationTest.java": (
                "package de.agilecoders.wicket.core.test;\npublic interface IntegrationTest {}\n"
            ),
            "src/test/java/de/agilecoders/wicket/core/NavbarTest.java": (
                "package de.agilecoders.wicket.core;\n"
                "import de.agilecoders.wicket.core.test.IntegrationTest;\n"
                "import org.junit.Test;\nimport org.junit.experimental.categories.Category;\n"
                "@Category(IntegrationTest.class)\npublic class NavbarTest { @Test public void nav() {} }\n"
            ),
            "src/test/java/de/agilecoders/wicket/core/AbstractBaseTest.java": (
                "package de.agilecoders.wicket.core;\nimport org.junit.Test;\n"
                "public abstract class AbstractBaseTest { @Test public void base() {} }\n"
            ),
            "src/test/java/de/agilecoders/wicket/core/WicketApplicationTest.java": (
                "package de.agilecoders.wicket.core;\nimport org.junit.Assert;\n"
                "public class WicketApplicationTest extends Assert { public void helper() {} }\n"
            ),
            "src/test/java/de/agilecoders/wicket/core/UnitOkTest.java": self._java_test("de.agilecoders.wicket.core", "UnitOkTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_a})
        cands = sim.get_candidate_tests("A")
        assert cands == ["de.agilecoders.wicket.core.UnitOkTest"]

        diag = sim.get_full_inventory_diagnostics("A")
        ex_map = {r.fqcn: r for r in diag.excluded_records}
        assert ex_map["de.agilecoders.wicket.core.test.IntegrationTest"].static_status == STATUS_EXCLUDED_MARKER_OR_NON_TEST
        assert ex_map["de.agilecoders.wicket.core.test.IntegrationTest"].exclusion_reason == "marker_interface"
        assert ex_map["de.agilecoders.wicket.core.AbstractBaseTest"].exclusion_reason == "abstract_class"
        assert ex_map["de.agilecoders.wicket.core.WicketApplicationTest"].exclusion_reason == "no_runnable_test_methods"
        assert ex_map["de.agilecoders.wicket.core.NavbarTest"].static_status == STATUS_EXCLUDED_BY_BUILD_CONFIG
        assert "excludedGroups:de.agilecoders.wicket.core.test.IntegrationTest" in ex_map["de.agilecoders.wicket.core.NavbarTest"].exclusion_reason

        # Also check real Wicket IntegrationTest marker exclusion on b812dc90
        real_repo = Path(__file__).resolve().parent.parent / "rtp-torrent" / "repo" / "l0rdn1kk0n@wicket-bootstrap"
        b812_sha = "b812dc909fe6257364dabe8301c45b6d2a7b8264"
        if real_repo.exists():
            store = GitCommitTreeStore(real_repo)
            if store.has_commit(b812_sha):
                inv = StaticTestInventoryBuilder(store).build_static_inventory(b812_sha)
                it_fqcn = "de.agilecoders.wicket.core.test.IntegrationTest"
                assert it_fqcn not in inv.get_candidate_fqcns()
                it_rec = inv.fqcn_to_records[it_fqcn][0]
                assert it_rec.static_status == STATUS_EXCLUDED_MARKER_OR_NON_TEST
                assert it_rec.exclusion_reason == "marker_interface"

    def test_4_same_short_name_across_modules_not_merged(self, tmp_path: Path):
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        proj = "multimod_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A")],
            patch_rows=[("A", "module-a/src/main/java/A.java")],
            run_rows=[(1, "com.alpha.UtilTest", 1.0, 0, 0)],
        )
        root_pom = _ROOT_POM_TMPL.format(
            packaging="pom",
            modules_xml="<modules><module>module-a</module><module>module-b</module></modules>",
            build_xml="",
        )
        mod_a_pom = "<project><groupId>com.example</groupId><artifactId>module-a</artifactId><version>1.0</version></project>"
        mod_b_pom = "<project><groupId>com.example</groupId><artifactId>module-b</artifactId><version>1.0</version></project>"
        tree_a = {
            "pom.xml": root_pom,
            "module-a/pom.xml": mod_a_pom,
            "module-b/pom.xml": mod_b_pom,
            "module-a/src/test/java/com/alpha/UtilTest.java": self._java_test("com.alpha", "UtilTest"),
            "module-b/src/test/java/com/beta/UtilTest.java": self._java_test("com.beta", "UtilTest"),
            "module-a/src/test/java/org/shared/DupTest.java": self._java_test("org.shared", "DupTest"),
            "module-b/src/test/java/org/shared/DupTest.java": self._java_test("org.shared", "DupTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_a})

        cid_list = sim.get_candidate_ids("A")
        assert cid_list == [
            "module-a::com.alpha.UtilTest",
            "module-a::org.shared.DupTest",
            "module-b::com.beta.UtilTest",
            "module-b::org.shared.DupTest",
        ]
        detailed = sim.get_detailed_candidate_inventory("A")
        assert len(detailed) == 4
        assert {r.module for r in detailed} == {"module-a", "module-b"}

        df_raw = build_project_data(sim)
        assert {"candidate_id", "test_module", "test_fqcn", "test_framework", "candidate_inventory_status"}.issubset(df_raw.columns)
        assert "com.alpha.UtilTest" in set(df_raw["testName"])
        assert "com.beta.UtilTest" in set(df_raw["testName"])
        mod_map = dict(zip(df_raw["testName"], df_raw["test_module"]))
        assert mod_map["com.alpha.UtilTest"] == "module-a"
        assert mod_map["com.beta.UtilTest"] == "module-b"

    def test_5_deleted_or_config_excluded_test_not_candidate(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        proj = "del_excl_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "src/main/java/X.java"), ("B", "pom.xml")],
            run_rows=[
                (1, "com.example.KeepTest", 1.0, 0, 0),
                (1, "com.example.DeletedTest", 1.0, 0, 0),
                (1, "com.example.PatternExcludedTest", 1.0, 0, 0),
                (2, "com.example.KeepTest", 1.0, 0, 0),
            ],
        )
        pom_a = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        pom_b = _ROOT_POM_TMPL.format(
            packaging="jar", modules_xml="",
            build_xml="""<build><plugins><plugin>
                <artifactId>maven-surefire-plugin</artifactId>
                <configuration><excludes><exclude>**/PatternExcludedTest.java</exclude></excludes></configuration>
            </plugin></plugins></build>""",
        )
        tree_a = {
            "pom.xml": pom_a,
            "src/test/java/com/example/KeepTest.java": self._java_test("com.example", "KeepTest"),
            "src/test/java/com/example/DeletedTest.java": self._java_test("com.example", "DeletedTest"),
            "src/test/java/com/example/PatternExcludedTest.java": self._java_test("com.example", "PatternExcludedTest"),
        }
        tree_b = {
            "pom.xml": pom_b,
            "src/test/java/com/example/KeepTest.java": self._java_test("com.example", "KeepTest"),
            # DeletedTest removed from Git tree in B; PatternExcludedTest still in tree but excluded in pom_b
            "src/test/java/com/example/PatternExcludedTest.java": self._java_test("com.example", "PatternExcludedTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_a, "B": tree_b})

        assert set(sim.get_candidate_tests("A")) == {
            "com.example.DeletedTest", "com.example.KeepTest", "com.example.PatternExcludedTest"
        }
        # Even though DeletedTest & PatternExcludedTest ran on parent A, neither may stay candidate on B!
        assert sim.get_candidate_tests("B") == ["com.example.KeepTest"]
        diag_b = {r.fqcn: r for r in sim.get_full_inventory_diagnostics("B").excluded_records}
        assert diag_b["com.example.DeletedTest"].exclusion_reason == "deleted_or_absent_in_commit_tree"
        assert "excluded_by_pattern" in diag_b["com.example.PatternExcludedTest"].exclusion_reason

    def test_6_inventory_built_before_current_outcome(self, tmp_path: Path, monkeypatch):
        from features import build_features
        from simulator import CIHistorySimulator

        proj = "pre_exec_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "src/main/java/App.java"), ("B", "src/main/java/App.java")],
            run_rows=[
                (1, "com.example.AlphaTest", 1.0, 0, 0),
                (2, "com.example.AlphaTest", 1.0, 1, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/UnseenTest.java": self._java_test("com.example", "UnseenTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree, "B": tree})

        def _forbid(*args, **kwargs):
            raise AssertionError("reveal_ground_truth must NEVER be called while building pre-exec inventory or features")

        monkeypatch.setattr(sim, "reveal_ground_truth", _forbid)
        assert sim.get_candidate_tests("B") == ["com.example.AlphaTest", "com.example.UnseenTest"]
        assert len(sim.get_detailed_candidate_inventory("B")) == 2
        ctx = sim.get_decision_context("B")
        assert len(ctx.candidate_inventory_records) == 2
        feat_b = build_features(sim, "B")
        assert len(feat_b) == 2

    def test_7_new_unobserved_test_gets_none_label_not_zero(self, tmp_path: Path):
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        proj = "none_label_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "src/main/java/App.java"), ("B", "src/main/java/App.java")],
            run_rows=[
                (1, "com.example.AlphaTest", 2.0, 0, 0),
                (2, "com.example.AlphaTest", 2.0, 0, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/NewUnrunTest.java": self._java_test("com.example", "NewUnrunTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree, "B": tree})

        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        row_b = df_raw[(df_raw["commit"] == "B") & (df_raw["testName"] == "com.example.NewUnrunTest")].iloc[0]
        assert bool(row_b["in_candidate_inventory"]) is True
        assert pd.isna(row_b["label"])
        assert row_b["label_status"] == "unobserved_candidate"
        assert row_b["candidate_inventory_status"] == "unobserved_candidate"

        df_valid, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, policy="confirmed_new_fail", verbose=False)
        unrun_clean = df_valid[df_valid["testName"] == "com.example.NewUnrunTest"]
        assert len(unrun_clean) == 2  # kept for indeterminate/cost accounting
        assert unrun_clean["label"].isna().all()
        assert (unrun_clean["label_status"] == "unobserved_candidate").all()
        assert len(df_valid[df_valid["label"].notna() & (df_valid["testName"] == "com.example.NewUnrunTest")]) == 0

    def test_8_unknown_duration_never_replaced_with_zero(self, tmp_path: Path):
        from features import build_features
        from run_experiment import build_project_data
        from simulator import CIHistorySimulator

        proj = "dur_nan_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "src/main/java/App.java"), ("B", "src/main/java/App.java")],
            run_rows=[
                (1, "com.example.MissingDurTest", -1.0, 0, 0),
                (2, "com.example.MissingDurTest", -1.0, 0, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            "pom.xml": pom,
            "src/test/java/com/example/MissingDurTest.java": self._java_test("com.example", "MissingDurTest"),
            "src/test/java/com/example/UnobsDurTest.java": self._java_test("com.example", "UnobsDurTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree, "B": tree})

        feat_b = build_features(sim, "B").set_index("testName")
        for tn in ("com.example.MissingDurTest", "com.example.UnobsDurTest"):
            assert int(feat_b.loc[tn, "duration_history_known"]) == 0
            assert np.isnan(feat_b.loc[tn, "duration_median_20"])
            assert np.isnan(feat_b.loc[tn, "duration_p90_20"])

        df_raw = build_project_data(sim)
        sub_b = df_raw[df_raw["commit"] == "B"].set_index("testName")
        for tn in ("com.example.MissingDurTest", "com.example.UnobsDurTest"):
            assert np.isnan(sub_b.loc[tn, "actual_duration"])
            assert np.isnan(sub_b.loc[tn, "actual_duration_total"])
            assert bool(sub_b.loc[tn, "duration_total_known"]) is False

    def test_9_inventory_differs_per_commit_sha_not_global(self, tmp_path: Path):
        from simulator import CIHistorySimulator, build_per_commit_test_inventory

        proj = "per_sha_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "C1"), (2, "C2"), (3, "C3")],
            patch_rows=[("C1", "A.java"), ("C2", "B.java"), ("C3", "C.java")],
            run_rows=[
                (1, "com.example.T1Test", 1.0, 0, 0),
                (2, "com.example.T1Test", 1.0, 0, 0),
                (3, "com.example.T3Test", 1.0, 0, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        trees = {
            "C1": {"pom.xml": pom, "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test")},
            "C2": {
                "pom.xml": pom,
                "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test"),
                "src/test/java/com/example/T2Test.java": self._java_test("com.example", "T2Test"),
            },
            "C3": {
                "pom.xml": pom,
                "src/test/java/com/example/T2Test.java": self._java_test("com.example", "T2Test"),
                "src/test/java/com/example/T3Test.java": self._java_test("com.example", "T3Test"),
            },
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees=trees)
        per_sha = build_per_commit_test_inventory(sim)
        assert per_sha == {
            "C1": ["com.example.T1Test"],
            "C2": ["com.example.T1Test", "com.example.T2Test"],
            "C3": ["com.example.T2Test", "com.example.T3Test"],
        }

        sim_explicit = CIHistorySimulator(tmp_path, proj, test_inventory=per_sha, source_trees=trees)
        assert sim_explicit.get_candidate_tests("C1") != sim_explicit.get_candidate_tests("C2")
        assert sim_explicit.get_candidate_tests("C2") != sim_explicit.get_candidate_tests("C3")

    def test_10_ci_outcomes_do_not_influence_preexec_inventory(self, tmp_path: Path):
        from simulator import CIHistorySimulator

        proj = "ci_invar_proj"
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/BetaTest.java": self._java_test("com.example", "BetaTest"),
        }
        outputs = []
        for idx, b_runs in enumerate([
            [(2, "com.example.AlphaTest", 1.0, 0, 0)],
            [(2, "com.example.AlphaTest", 1.0, 1, 0), (2, "com.example.UnexpectedDynamicTest", 4.0, 1, 0)],
        ]):
            sub = tmp_path / f"v_{idx}"
            sub.mkdir()
            _setup_rtp_project(
                sub, proj,
                job_sha_rows=[(1, "A"), (2, "B")],
                patch_rows=[("A", "App.java"), ("B", "App.java")],
                run_rows=[(1, "com.example.AlphaTest", 1.0, 0, 0)] + b_runs,
            )
            sim = CIHistorySimulator(sub, proj, source_trees={"A": tree, "B": tree})
            outputs.append((
                sim.get_candidate_tests("B"),
                [(r.candidate_id, r.inventory_status, r.has_prior_history) for r in sim.get_detailed_candidate_inventory("B")],
            ))
        assert outputs[0] == outputs[1]
        assert outputs[0][0] == ["com.example.AlphaTest", "com.example.BetaTest"]

    def test_11_no_future_data_leakage_in_inventory_or_features(self, tmp_path: Path):
        from features import build_features
        from simulator import CIHistorySimulator

        proj = "no_future_proj"
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree_ab = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/LatentTest.java": self._java_test("com.example", "LatentTest"),
        }
        tree_future = {
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
            "src/test/java/com/example/LatentTest.java": self._java_test("com.example", "LatentTest"),
            "src/test/java/com/example/FutureAddedTest.java": self._java_test("com.example", "FutureAddedTest"),
        }

        d1 = tmp_path / "no_future"
        d1.mkdir()
        _setup_rtp_project(
            d1, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java")],
            run_rows=[(1, "com.example.AlphaTest", 1.0, 0, 0), (2, "com.example.AlphaTest", 1.0, 0, 0)],
        )
        sim1 = CIHistorySimulator(d1, proj, source_trees={"A": tree_ab, "B": tree_ab})

        d2 = tmp_path / "with_future"
        d2.mkdir()
        _setup_rtp_project(
            d2, proj,
            job_sha_rows=[(1, "A"), (2, "B"), (3, "C"), (4, "B")],
            patch_rows=[("A", "App.java"), ("B", "App.java"), ("C", "src/test/java/com/example/FutureAddedTest.java")],
            run_rows=[
                (1, "com.example.AlphaTest", 1.0, 0, 0),
                (2, "com.example.AlphaTest", 1.0, 0, 0),
                (3, "com.example.LatentTest", 5.0, 1, 0),
                (3, "com.example.FutureAddedTest", 2.0, 0, 0),
                (4, "com.example.LatentTest", 6.0, 0, 0),
            ],
        )
        sim2 = CIHistorySimulator(d2, proj, source_trees={"A": tree_ab, "B": tree_ab, "C": tree_future})

        assert sim1.get_candidate_tests("B") == sim2.get_candidate_tests("B")
        assert sim1.get_detailed_candidate_inventory("B") == sim2.get_detailed_candidate_inventory("B")
        pd.testing.assert_frame_equal(build_features(sim1, "B"), build_features(sim2, "B"))


# ===================================================================
# Stage 3.2: Targeted Static Inventory Corrections & Edge Cases
# ===================================================================


class TestStage32StaticInventoryFixes:
    """Verify Maven activations, module ownership, depsToScan, JDK ranges, Travis isolation, and missing tree status."""

    @staticmethod
    def _java_test(pkg: str, cls: str, body: str = "@Test public void ok() {}", extra_imports: str = "") -> str:
        return (
            f"package {pkg};\n"
            f"import org.junit.Test;\n"
            f"{extra_imports}\n"
            f"public class {cls} {{\n    {body}\n}}\n"
        )

    def test_12_maven_property_activation_negation_and_cli_override(self, tmp_path: Path):
        from static_inventory import MemoryCommitTreeStore, StaticTestInventoryBuilder

        pom_root = """<project xmlns="http://maven.apache.org/POM/4.0.0">
          <modelVersion>4.0.0</modelVersion>
          <groupId>org.example</groupId><artifactId>root</artifactId><version>1.0</version>
          <packaging>pom</packaging>
          <modules><module>testing</module><module>it-code</module></modules>
          <profiles>
            <profile>
              <id>integrationTesting</id>
              <activation><property><name>!maven.test.skip</name></property></activation>
              <modules><module>extra-it</module></modules>
            </profile>
          </profiles>
        </project>"""
        pom_testing = """<project xmlns="http://maven.apache.org/POM/4.0.0">
          <modelVersion>4.0.0</modelVersion>
          <groupId>org.example</groupId><artifactId>testing</artifactId><version>1.0</version>
          <profiles>
            <profile>
              <id>integrationTesting</id>
              <activation><property><name>!maven.test.skip</name></property></activation>
              <build><plugins><plugin>
                <artifactId>maven-failsafe-plugin</artifactId>
                <executions><execution><goals><goal>integration-test</goal><goal>verify</goal></goals></execution></executions>
                <configuration>
                  <includes><include>**/*Test.java</include></includes>
                  <dependenciesToScan><dependency>org.example:it-code</dependency></dependenciesToScan>
                </configuration>
              </plugin></plugins></build>
            </profile>
          </profiles>
        </project>"""
        pom_it = "<project><modelVersion>4.0.0</modelVersion><groupId>org.example</groupId><artifactId>it-code</artifactId><version>1.0</version></project>"
        pom_extra = "<project><modelVersion>4.0.0</modelVersion><groupId>org.example</groupId><artifactId>extra-it</artifactId><version>1.0</version></project>"

        common_files = {
            "pom.xml": pom_root,
            "testing/pom.xml": pom_testing,
            "it-code/pom.xml": pom_it,
            "extra-it/pom.xml": pom_extra,
            "it-code/src/main/java/org/example/RemoteMappingTest.java": self._java_test("org.example", "RemoteMappingTest"),
            "extra-it/src/test/java/org/example/ExtraModuleTest.java": self._java_test("org.example", "ExtraModuleTest"),
        }
        tree_active = dict(common_files)
        tree_active[".travis.yml"] = "language: java\nscript: mvn clean install\n"
        tree_skipped = dict(common_files)
        tree_skipped[".travis.yml"] = "language: java\nscript: mvn clean install -Dmaven.test.skip=true\n"

        store = MemoryCommitTreeStore({"C_ACTIVE": tree_active, "C_SKIP": tree_skipped})
        builder = StaticTestInventoryBuilder(store)

        inv_active = builder.build_static_inventory("C_ACTIVE")
        assert set(inv_active.get_candidate_fqcns()) == {"org.example.RemoteMappingTest", "org.example.ExtraModuleTest"}
        assert "failsafe:depsToScan" in inv_active.fqcn_to_records["org.example.RemoteMappingTest"][0].plugin_scope

        inv_skip = builder.build_static_inventory("C_SKIP")
        assert inv_skip.get_candidate_fqcns() == []

    def test_13_maven_property_activation_equality_and_multi_condition_and(self):
        from static_inventory import MavenProfileActivation, _is_maven_profile_active

        act_and = MavenProfileActivation(
            jdk="[1.7,)",
            properties=(("ciEnv", "travis", False), ("skipSlow", None, True)),
        )
        assert _is_maven_profile_active("p", act_and, (), (), {"ciEnv": "travis"}, ("1.7",)) is True
        # Missing property fails AND condition
        assert _is_maven_profile_active("p", act_and, (), (), {}, ("1.7",)) is False
        # Wrong value fails AND condition
        assert _is_maven_profile_active("p", act_and, (), (), {"ciEnv": "local"}, ("1.7",)) is False
        # Property !skipSlow present fails AND condition
        assert _is_maven_profile_active("p", act_and, (), (), {"ciEnv": "travis", "skipSlow": "true"}, ("1.7",)) is False
        # Wrong JDK fails AND condition
        assert _is_maven_profile_active("p", act_and, (), (), {"ciEnv": "travis"}, ("1.6",)) is False
        # Explicit -Pp / -P!p override activation rules cleanly
        assert _is_maven_profile_active("p", act_and, ("p",), (), {}, ()) is True
        assert _is_maven_profile_active("p", act_and, ("p",), ("p",), {"ciEnv": "travis"}, ("1.8",)) is False

    def test_14_two_module_duplicate_fqcn_active_module_precedence(self, tmp_path: Path):
        from simulator import CIHistorySimulator
        from static_inventory import STATUS_EXCLUDED_BY_BUILD_CONFIG, STATUS_VERIFIED_CANDIDATE

        proj = "dup_mod_precedence"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A")],
            patch_rows=[("A", "launchpad/integration-tests/src/main/java/org/example/SharedResourceTest.java")],
            run_rows=[(1, "org.example.SharedResourceTest", 1.0, 0, 0)],
        )
        root_pom = _ROOT_POM_TMPL.format(
            packaging="pom",
            modules_xml="<modules><module>launchpad/integration-tests</module><module>launchpad/testing</module></modules>",
            build_xml="",
        )
        pom_lit = "<project><groupId>org.example</groupId><artifactId>lit</artifactId><version>1.0</version></project>"
        pom_lt = """<project><groupId>org.example</groupId><artifactId>lt</artifactId><version>1.0</version>
          <build><plugins><plugin><artifactId>maven-failsafe-plugin</artifactId>
            <executions><execution><goals><goal>integration-test</goal><goal>verify</goal></goals></execution></executions>
            <configuration><dependenciesToScan><dependency>org.example:lit</dependency></dependenciesToScan>
              <includes><include>**/*Test.java</include></includes>
            </configuration>
          </plugin></plugins></build></project>"""
        pom_contrib = "<project><groupId>org.example</groupId><artifactId>contrib-lt</artifactId><version>1.0</version></project>"

        src_test = self._java_test("org.example", "SharedResourceTest")
        tree_a = {
            ".travis.yml": "language: java\nscript: mvn install\n",
            "pom.xml": root_pom,
            "contrib/launchpad/testing/pom.xml": pom_contrib,
            "contrib/launchpad/testing/src/test/java/org/example/SharedResourceTest.java": src_test,
            "launchpad/integration-tests/pom.xml": pom_lit,
            "launchpad/integration-tests/src/main/java/org/example/SharedResourceTest.java": src_test,
            "launchpad/testing/pom.xml": pom_lt,
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_a})
        diag = sim.get_full_inventory_diagnostics("A")

        cids = sim.get_candidate_ids("A")
        assert cids == ["launchpad/integration-tests::org.example.SharedResourceTest"]
        assert "contrib/launchpad/testing::org.example.SharedResourceTest" in diag.candidate_id_to_record
        assert diag.candidate_id_to_record["contrib/launchpad/testing::org.example.SharedResourceTest"].static_status == STATUS_EXCLUDED_BY_BUILD_CONFIG
        assert diag.candidate_id_to_record["launchpad/integration-tests::org.example.SharedResourceTest"].static_status == STATUS_VERIFIED_CANDIDATE
        # Active module must precede inactive module in fqcn_to_records[fqcn]
        ordered = diag.fqcn_to_records["org.example.SharedResourceTest"]
        assert len(ordered) == 2
        assert ordered[0].module == "launchpad/integration-tests"
        assert ordered[0].included_in_inventory is True
        assert ordered[1].module == "contrib/launchpad/testing"
        assert ordered[1].included_in_inventory is False

    def test_15_non_reactor_local_dependencies_to_scan_and_inherited_group_id(self):
        from static_inventory import MemoryCommitTreeStore, StaticTestInventoryBuilder

        root_pom = _ROOT_POM_TMPL.format(
            packaging="pom",
            modules_xml="<modules><module>scanner-mod</module></modules>",
            build_xml="",
        )
        # Child non-reactor module omits <groupId> and inherits <parent><groupId>com.example</groupId>
        non_reactor_pom = """<project>
          <parent><groupId>com.example</groupId><artifactId>demo-parent</artifactId><version>1.0.0</version><relativePath>../pom.xml</relativePath></parent>
          <artifactId>non-reactor-tests</artifactId>
        </project>"""
        scanner_pom = """<project>
          <parent><groupId>com.example</groupId><artifactId>demo-parent</artifactId><version>1.0.0</version><relativePath>../pom.xml</relativePath></parent>
          <artifactId>scanner-mod</artifactId>
          <build><plugins><plugin>
            <artifactId>maven-failsafe-plugin</artifactId>
            <executions><execution><goals><goal>integration-test</goal><goal>verify</goal></goals></execution></executions>
            <configuration>
              <includes><include>**/*Test.java</include></includes>
              <dependenciesToScan><dependency>${project.groupId}:non-reactor-tests</dependency></dependenciesToScan>
            </configuration>
          </plugin></plugins></build>
        </project>"""
        tree = {
            ".travis.yml": "language: java\nscript: mvn verify\n",
            "pom.xml": root_pom,
            "scanner-mod/pom.xml": scanner_pom,
            "non-reactor-tests/pom.xml": non_reactor_pom,
            "non-reactor-tests/src/main/java/com/example/NonReactorTest.java": self._java_test("com.example", "NonReactorTest"),
        }
        inv = StaticTestInventoryBuilder(MemoryCommitTreeStore({"A": tree})).build_static_inventory("A")
        assert inv.get_candidate_fqcns() == ["com.example.NonReactorTest"]
        rec = inv.fqcn_to_records["com.example.NonReactorTest"][0]
        assert rec.module == "non-reactor-tests"
        assert "failsafe:depsToScan" in rec.plugin_scope

    def test_16_external_dependencies_to_scan_marked_unresolved_not_deleted(self, tmp_path: Path):
        from simulator import CIHistorySimulator
        from static_inventory import (
            COMMIT_STATUS_PARTIAL,
            STATUS_EXCLUDED_BY_BUILD_CONFIG,
            STATUS_UNRESOLVED_INVENTORY,
        )

        proj = "ext_deps_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "A"), (2, "B")],
            patch_rows=[("A", "pom.xml"), ("B", "testing/pom.xml")],
            run_rows=[
                (1, "io.sightly.tck.TestsRunner", 2.0, 0, 0),
                (1, "com.example.GoneTest", 1.0, 0, 0),
                (1, "com.example.LocalTest", 1.0, 0, 0),
                (2, "io.sightly.tck.TestsRunner", 2.0, 1, 0),
                (2, "com.example.LocalTest", 1.0, 0, 0),
            ],
        )
        root_pom = _ROOT_POM_TMPL.format(
            packaging="pom",
            modules_xml="<modules><module>testing</module></modules>",
            build_xml="",
        )
        testing_pom = """<project><modelVersion>4.0.0</modelVersion>
          <groupId>org.example</groupId><artifactId>testing</artifactId><version>1.0</version>
          <build><plugins><plugin>
            <artifactId>maven-failsafe-plugin</artifactId>
            <executions><execution><goals><goal>integration-test</goal><goal>verify</goal></goals></execution></executions>
            <configuration>
              <includes><include>%regex[.*TestsRunner.*]</include></includes>
              <dependenciesToScan><dependency>io.sightly:io.sightly.tck</dependency></dependenciesToScan>
            </configuration>
          </plugin></plugins></build>
        </project>"""
        tree_a = {
            ".travis.yml": "language: java\nscript: mvn verify\n",
            "pom.xml": root_pom,
            "testing/pom.xml": testing_pom,
            "testing/src/test/java/com/example/LocalTest.java": self._java_test("com.example", "LocalTest"),
            "testing/src/test/java/com/example/GoneTest.java": self._java_test("com.example", "GoneTest"),
        }
        tree_b = {
            ".travis.yml": "language: java\nscript: mvn verify\n",
            "pom.xml": root_pom,
            "testing/pom.xml": testing_pom,
            "testing/src/test/java/com/example/LocalTest.java": self._java_test("com.example", "LocalTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree_a, "B": tree_b})
        # External dependency class is NOT fabricated as verified candidate
        assert sim.get_candidate_tests("B") == ["com.example.LocalTest"]

        diag_b = sim.get_full_inventory_diagnostics("B")
        assert diag_b.commit_inventory_status == COMMIT_STATUS_PARTIAL
        unr_map = {r.fqcn: r for r in diag_b.unresolved_records}
        exc_map = {r.fqcn: r for r in diag_b.excluded_records}
        assert "io.sightly.tck.TestsRunner" in unr_map
        tr = unr_map["io.sightly.tck.TestsRunner"]
        assert tr.inventory_status == STATUS_UNRESOLVED_INVENTORY
        assert tr.module == "testing"
        assert "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck" in tr.exclusion_reason
        assert "io.sightly.tck.TestsRunner" not in exc_map
        assert exc_map["com.example.GoneTest"].inventory_status == STATUS_EXCLUDED_BY_BUILD_CONFIG
        assert exc_map["com.example.GoneTest"].exclusion_reason == "deleted_or_absent_in_commit_tree"

    def test_17_maven_jdk_version_ranges_and_failsafe_default_includes(self):
        from static_inventory import MemoryCommitTreeStore, StaticTestInventoryBuilder, _jdk_matches_maven_spec

        # Direct range grammar checks
        assert _jdk_matches_maven_spec("[1.6,)", ("1.6",)) is True
        assert _jdk_matches_maven_spec("[1.6,)", ("1.7",)) is True
        assert _jdk_matches_maven_spec("[1.6,)", ("1.8",)) is True
        assert _jdk_matches_maven_spec("[1.6,)", ("11",)) is True
        assert _jdk_matches_maven_spec("[1.6,)", ("1.5",)) is False
        assert _jdk_matches_maven_spec("[1.7,1.8)", ("1.7",)) is True
        assert _jdk_matches_maven_spec("[1.7,1.8)", ("1.8",)) is False
        assert _jdk_matches_maven_spec("[1.5,1.7),(1.7,)", ("1.7",)) is False
        assert _jdk_matches_maven_spec("[1.5,1.7),(1.7,)", ("1.8",)) is True

        pom = """<project xmlns="http://maven.apache.org/POM/4.0.0">
          <modelVersion>4.0.0</modelVersion>
          <groupId>org.apache.sling</groupId><artifactId>classloader</artifactId><version>1.0</version>
          <profiles><profile>
            <id>java6plus</id>
            <activation><jdk>[1.6,)</jdk></activation>
            <build><plugins><plugin>
              <artifactId>maven-failsafe-plugin</artifactId>
              <executions><execution><goals><goal>integration-test</goal><goal>verify</goal></goals></execution></executions>
            </plugin></plugins></build>
          </profile></profiles>
        </project>"""
        tree_jdk7 = {
            ".travis.yml": "language: java\njdk:\n  - openjdk7\nscript: mvn clean install\n",
            "pom.xml": pom,
            "src/test/java/org/example/UnitTest.java": self._java_test("org.example", "UnitTest"),
            "src/test/java/org/example/DynamicClassLoaderIT.java": self._java_test("org.example", "DynamicClassLoaderIT"),
        }
        tree_jdk5 = dict(tree_jdk7)
        tree_jdk5[".travis.yml"] = "language: java\njdk:\n  - openjdk5\nscript: mvn clean install\n"

        builder = StaticTestInventoryBuilder(MemoryCommitTreeStore({"J7": tree_jdk7, "J5": tree_jdk5}))
        assert builder.build_static_inventory("J7").get_candidate_fqcns() == [
            "org.example.DynamicClassLoaderIT",
            "org.example.UnitTest",
        ]
        assert builder.build_static_inventory("J7").fqcn_to_records["org.example.DynamicClassLoaderIT"][0].plugin_scope == "failsafe"
        assert builder.build_static_inventory("J5").get_candidate_fqcns() == ["org.example.UnitTest"]

    def test_18_travis_matrix_isolation_no_global_flag_bleed(self):
        from static_inventory import COMMIT_STATUS_PARTIAL, MemoryCommitTreeStore, StaticTestInventoryBuilder

        travis_yml = """language: java
jdk: oraclejdk7
script: ./travis.sh
env:
  - JOB=H2
  - JOB=WEB
  - JOB=ITS IT_CATEGORY=issue_analysis
"""
        travis_sh = """#!/bin/bash
case "$JOB" in
H2)
  mvn verify -B
  ;;
WEB)
  cd web && npm test
  ;;
ITS)
  CATEGORIES=($(echo "$IT_CATEGORY" | tr '_' '\\n'))
  CATEGORY1=${CATEGORIES[0]:-'NONE'}
  CATEGORY2=${CATEGORIES[1]:-'NONE'}
  mvn install -Pit,dev -DskipTests -Dcategory1="$CATEGORY1" -Dcategory2="$CATEGORY2"
  ;;
esac
"""
        root_pom = """<project><modelVersion>4.0.0</modelVersion>
          <groupId>org.sonarsource</groupId><artifactId>sonar</artifactId><version>5.0</version>
          <packaging>pom</packaging>
          <modules><module>sonar-server</module></modules>
          <profiles><profile><id>it</id><modules><module>it</module></modules></profile></profiles>
        </project>"""
        unit_pom = "<project><groupId>org.sonarsource</groupId><artifactId>sonar-server</artifactId><version>5.0</version></project>"
        it_parent = "<project><groupId>org.sonarsource</groupId><artifactId>sonar-it</artifactId><packaging>pom</packaging><modules><module>it-tests</module></modules></project>"
        it_tests_pom = """<project><groupId>org.sonarsource</groupId><artifactId>it-tests</artifactId><version>5.0</version>
          <properties><skipIts>false</skipIts></properties>
          <build><plugins><plugin>
            <artifactId>maven-surefire-plugin</artifactId>
            <configuration>
              <skipTests>${skipIts}</skipTests>
              <includes>
                <include>${category1}/suite/*TestSuite.java</include>
                <include>${category2}/suite/*TestSuite.java</include>
                <include>${category1}/*Test.java</include>
                <include>${category2}/*Test.java</include>
              </includes>
              <excludes><exclude>*/suite/*Test.java</exclude></excludes>
            </configuration>
          </plugin></plugins></build>
        </project>"""
        tree_matrix = {
            ".travis.yml": travis_yml,
            "travis.sh": travis_sh,
            "pom.xml": root_pom,
            "sonar-server/pom.xml": unit_pom,
            "sonar-server/src/test/java/org/sonar/ServerUnitTest.java": self._java_test("org.sonar", "ServerUnitTest"),
            "it/pom.xml": it_parent,
            "it/it-tests/pom.xml": it_tests_pom,
            "it/it-tests/src/test/java/issue/suite/IssueTestSuite.java": self._java_test("issue.suite", "IssueTestSuite"),
            "it/it-tests/src/test/java/analysis/AnalysisTest.java": self._java_test("analysis", "AnalysisTest"),
            "it/it-tests/src/test/java/server/UnselectedServerTest.java": self._java_test("server", "UnselectedServerTest"),
        }
        # Commit where ONLY H2 exists in travis matrix (no ITS arm activated): -Pit must NEVER bleed!
        tree_h2_only = dict(tree_matrix)
        tree_h2_only[".travis.yml"] = "language: java\nscript: ./travis.sh\nenv:\n  - JOB=H2\n"

        builder = StaticTestInventoryBuilder(MemoryCommitTreeStore({"M": tree_matrix, "H2ONLY": tree_h2_only}))
        inv_m = builder.build_static_inventory("M")
        assert inv_m.commit_inventory_status == COMMIT_STATUS_PARTIAL  # JOB=WEB present
        assert set(inv_m.get_candidate_fqcns()) == {
            "analysis.AnalysisTest",
            "issue.suite.IssueTestSuite",
            "org.sonar.ServerUnitTest",
        }
        # Category filter from ITS arm must exclude unselected category tests
        assert "server.UnselectedServerTest" in {r.fqcn for r in inv_m.excluded_records}

        inv_h2 = builder.build_static_inventory("H2ONLY")
        assert inv_h2.get_candidate_fqcns() == ["org.sonar.ServerUnitTest"]

    def test_19_travis_external_utils_function_sonarqube_its_unresolved(self):
        from static_inventory import COMMIT_STATUS_PARTIAL, MemoryCommitTreeStore, STATUS_UNRESOLVED_INVENTORY, StaticTestInventoryBuilder

        travis_yml = """language: java
script: ./travis.sh
env:
  - JOB=H2
  - JOB=ITS_QUALITYGATE
"""
        travis_sh = """#!/bin/bash
case "$JOB" in
H2)
  mvn verify -B
  ;;
ITS_QUALITYGATE)
  travis_sonarqube_its "qualitygate"
  ;;
esac
"""
        root_pom = """<project><modelVersion>4.0.0</modelVersion>
          <groupId>org.sonarsource</groupId><artifactId>sonar</artifactId><version>5.0</version>
          <packaging>pom</packaging>
          <modules><module>sonar-server</module></modules>
          <profiles><profile><id>it</id><modules><module>it</module></modules></profile></profiles>
        </project>"""
        unit_pom = "<project><groupId>org.sonarsource</groupId><artifactId>sonar-server</artifactId><version>5.0</version></project>"
        it_parent = "<project><groupId>org.sonarsource</groupId><artifactId>sonar-it</artifactId><packaging>pom</packaging><modules><module>it-tests</module></modules></project>"
        it_tests_pom = "<project><groupId>org.sonarsource</groupId><artifactId>it-tests</artifactId><version>5.0</version></project>"

        tree = {
            ".travis.yml": travis_yml,
            "travis.sh": travis_sh,
            "pom.xml": root_pom,
            "sonar-server/pom.xml": unit_pom,
            "sonar-server/src/test/java/org/sonar/ServerUnitTest.java": self._java_test("org.sonar", "ServerUnitTest"),
            "it/pom.xml": it_parent,
            "it/it-tests/pom.xml": it_tests_pom,
            "it/it-tests/src/test/java/qualitygate/QualityGateTest.java": self._java_test("qualitygate", "QualityGateTest"),
        }
        inv = StaticTestInventoryBuilder(MemoryCommitTreeStore({"EXT": tree})).build_static_inventory("EXT")
        assert inv.commit_inventory_status == COMMIT_STATUS_PARTIAL
        assert inv.get_candidate_fqcns() == ["org.sonar.ServerUnitTest"]
        unr = {r.fqcn: r for r in inv.unresolved_records}
        assert "qualitygate.QualityGateTest" in unr
        assert unr["qualitygate.QualityGateTest"].inventory_status == STATUS_UNRESOLVED_INVENTORY
        assert "external_travis_utils_function:travis_sonarqube_its" in unr["qualitygate.QualityGateTest"].uncertainty_reason

    def test_20_run_integration_tests_sh_and_minus_f_reactor(self):
        from static_inventory import MemoryCommitTreeStore, StaticTestInventoryBuilder

        travis_yml = """language: java
script: ./travis.sh
env:
  - TARGET=H2
  - TARGET=IT IT_CATEGORY=Category1
"""
        travis_sh = """#!/bin/bash
case "$TARGET" in
H2)
  mvn test
  ;;
IT)
  ./run-integration-tests.sh "$IT_CATEGORY"
  ;;
esac
"""
        run_it_sh = """#!/bin/bash
CATEGORY=$1
mvn -f it/pom.xml verify -DskipTests=false -Dcategory="$CATEGORY"
"""
        root_pom = "<project><groupId>com.example</groupId><artifactId>root</artifactId><packaging>pom</packaging><modules><module>core</module></modules></project>"
        core_pom = "<project><groupId>com.example</groupId><artifactId>core</artifactId><version>1.0</version></project>"
        it_pom = "<project><groupId>com.example</groupId><artifactId>it</artifactId><packaging>pom</packaging><modules><module>it-tests</module></modules></project>"
        it_tests = """<project><groupId>com.example</groupId><artifactId>it-tests</artifactId><version>1.0</version>
          <build><plugins><plugin><artifactId>maven-surefire-plugin</artifactId>
            <configuration><includes><include>*/${category}Suite.java</include></includes></configuration>
          </plugin></plugins></build></project>"""
        tree = {
            ".travis.yml": travis_yml,
            "travis.sh": travis_sh,
            "run-integration-tests.sh": run_it_sh,
            "pom.xml": root_pom,
            "core/pom.xml": core_pom,
            "core/src/test/java/com/example/CoreTest.java": self._java_test("com.example", "CoreTest"),
            "it/pom.xml": it_pom,
            "it/it-tests/pom.xml": it_tests,
            "it/it-tests/src/test/java/it/Category1Suite.java": self._java_test("it", "Category1Suite"),
            "it/it-tests/src/test/java/it/Category2Suite.java": self._java_test("it", "Category2Suite"),
        }
        inv = StaticTestInventoryBuilder(MemoryCommitTreeStore({"RIT": tree})).build_static_inventory("RIT")
        assert set(inv.get_candidate_fqcns()) == {"com.example.CoreTest", "it.Category1Suite"}

    def test_21_missing_source_tree_honest_unresolved_status_no_fabrication(self, tmp_path: Path):
        from simulator import CIHistorySimulator
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED, STATUS_UNRESOLVED_INVENTORY

        proj = "missing_tree_proj"
        _setup_rtp_project(
            tmp_path, proj,
            job_sha_rows=[(1, "C1"), (2, "C2"), (3, "C3_NO_TREE")],
            patch_rows=[("C1", "A.java"), ("C2", "A.java"), ("C3_NO_TREE", "A.java")],
            run_rows=[
                (1, "com.example.AlphaTest", 1.0, 0, 0),
                (2, "com.example.AlphaTest", 1.0, 0, 0),
                (3, "com.example.AlphaTest", 1.0, 1, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/AlphaTest.java": self._java_test("com.example", "AlphaTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"C1": tree, "C2": tree})

        diag_c2 = sim.get_full_inventory_diagnostics("C2")
        assert diag_c2.source_tree_available is True
        assert diag_c2.commit_inventory_status == COMMIT_STATUS_COMPLETE
        assert sim.get_candidate_tests("C2") == ["com.example.AlphaTest"]

        # C3 has no Git source tree -> NEVER fabricate legacy candidates, NEVER claim deleted_or_absent!
        diag_c3 = sim.get_full_inventory_diagnostics("C3_NO_TREE")
        assert diag_c3.source_tree_available is False
        assert diag_c3.commit_inventory_status == COMMIT_STATUS_UNRESOLVED
        assert diag_c3.build_audit.uncertainty_reasons == ("no_source_tree_available",)
        assert sim.get_candidate_tests("C3_NO_TREE") == []
        assert len(diag_c3.excluded_records) == 0
        assert [r.fqcn for r in diag_c3.unresolved_records] == ["com.example.AlphaTest"]
        assert diag_c3.unresolved_records[0].inventory_status == STATUS_UNRESOLVED_INVENTORY
        assert diag_c3.unresolved_records[0].exclusion_reason == "no_source_tree_available"

    def test_22_zero_future_leakage_across_multi_context_and_missing_tree(self, tmp_path: Path, monkeypatch):
        from simulator import CIHistorySimulator

        proj = "no_future_s32"
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree_a = {
            ".travis.yml": "language: java\nscript: mvn verify\n",
            "pom.xml": pom,
            "src/test/java/com/example/ATest.java": self._java_test("com.example", "ATest"),
        }
        d1 = tmp_path / "d1"
        d1.mkdir()
        _setup_rtp_project(d1, proj, [(1, "A"), (2, "B")], [("A", "X.java"), ("B", "X.java")], [(1, "com.example.ATest", 1.0, 0, 0)])
        sim1 = CIHistorySimulator(d1, proj, source_trees={"A": tree_a, "B": tree_a})

        d2 = tmp_path / "d2"
        d2.mkdir()
        _setup_rtp_project(
            d2, proj,
            [(1, "A"), (2, "B"), (3, "C_FUTURE")],
            [("A", "X.java"), ("B", "X.java"), ("C_FUTURE", "src/test/java/com/example/FutureTest.java")],
            [(1, "com.example.ATest", 1.0, 0, 0), (3, "com.example.FutureTest", 2.0, 1, 0)],
        )
        tree_future = dict(tree_a)
        tree_future["src/test/java/com/example/FutureTest.java"] = self._java_test("com.example", "FutureTest")
        sim2 = CIHistorySimulator(d2, proj, source_trees={"A": tree_a, "B": tree_a, "C_FUTURE": tree_future})

        def _forbid(*args, **kwargs):
            raise AssertionError("reveal_ground_truth forbidden during static inventory construction")

        monkeypatch.setattr(sim1, "reveal_ground_truth", _forbid)
        monkeypatch.setattr(sim2, "reveal_ground_truth", _forbid)
        assert sim1.get_full_inventory_diagnostics("B") == sim2.get_full_inventory_diagnostics("B")

    def test_23_real_repo_stage3_2_control_regression(self):
        from static_inventory import (
            GitCommitTreeStore,
            STATUS_UNRESOLVED_INVENTORY,
            STATUS_VERIFIED_CANDIDATE,
            StaticTestInventoryBuilder,
        )

        sling_repo = Path(__file__).resolve().parent.parent / "rtp-torrent" / "repo" / "apache@sling"
        if sling_repo.exists():
            sl_store = GitCommitTreeStore(sling_repo)
            sl_builder = StaticTestInventoryBuilder(sl_store)
            sha_2c = "2c1b46053fb82d2d5319f8401edec1d928f8b1cb"
            if not sl_store.has_commit(sha_2c):
                sha_2c = subprocess.run(
                    ["git", f"--git-dir={sling_repo}", "rev-parse", "2c1b46053f"],
                    capture_output=True, text=True,
                ).stdout.strip()
            if sha_2c and sl_store.has_commit(sha_2c):
                inv = sl_builder.build_static_inventory(sha_2c)
                rr = inv.fqcn_to_records["org.apache.sling.launchpad.webapp.integrationtest.SlingResourceTypeRenderingTest"]
                assert rr[0].module == "launchpad/integration-tests"
                assert rr[0].static_status == STATUS_VERIFIED_CANDIDATE
                nm = inv.fqcn_to_records["org.apache.sling.launchpad.webapp.integrationtest.NamespaceMappingTest"]
                assert nm[0].static_status == STATUS_VERIFIED_CANDIDATE

            sha_d7 = subprocess.run(
                ["git", f"--git-dir={sling_repo}", "rev-parse", "d7c0c668d6"],
                capture_output=True, text=True,
            ).stdout.strip()
            if sha_d7 and sl_store.has_commit(sha_d7):
                inv_d7 = sl_builder.build_static_inventory(sha_d7)
                dc = inv_d7.fqcn_to_records["org.apache.sling.commons.classloader.it.DynamicClassLoaderIT"]
                assert dc[0].static_status == STATUS_VERIFIED_CANDIDATE
                assert dc[0].plugin_scope == "failsafe"

        sonar_repo = Path(__file__).resolve().parent.parent / "rtp-torrent" / "repo" / "SonarSource@sonarqube"
        if sonar_repo.exists():
            sq_store = GitCommitTreeStore(sonar_repo)
            sq_builder = StaticTestInventoryBuilder(sq_store)
            sha_7b = "7b7fa8b98ad7bb8dd51da02fc304b5ff05e30729"
            if sq_store.has_commit(sha_7b):
                inv_7b = sq_builder.build_static_inventory(sha_7b)
                assert inv_7b.fqcn_to_records["it.Category1Suite"][0].static_status == STATUS_VERIFIED_CANDIDATE
            sha_05 = "0533907055e465dad873e66ef125ac527a11f5d6"
            if sq_store.has_commit(sha_05):
                inv_05 = sq_builder.build_static_inventory(sha_05)
                assert inv_05.fqcn_to_records["qualitygate.QualityGateTest"][0].inventory_status == STATUS_UNRESOLVED_INVENTORY


# ===================================================================
# Stage 3.4: Inventory Applicability, Safe Abstention & Guarantee Scope
# ===================================================================

class TestStage34InventoryApplicability:
    """Verify Stage 3.4 end-to-end metadata propagation, safe abstention, and calibrated scope."""

    @staticmethod
    def _java_test(pkg: str, cls: str) -> str:
        return (
            f"package {pkg};\n"
            f"import org.junit.Test;\n"
            f"public class {cls} {{\n    @Test public void ok() {{}}\n}}\n"
        )

    def test_s34_01_missing_source_tree_never_successful_empty_inventory(self, tmp_path: Path):
        from conformal import select_tests_residual
        from simulator import CIHistorySimulator
        from static_inventory import (
            COMMIT_STATUS_COMPLETE,
            COMMIT_STATUS_UNRESOLVED,
            COMPLETENESS_CONFIRMED_EMPTY,
            COMPLETENESS_UNRESOLVED,
            SCOPE_FULL_CI,
            SCOPE_INAPPLICABLE_MISSING_TREE,
            SELECTION_ABSTAINED,
            SELECTION_CONFIRMED_EMPTY,
        )

        proj = "s34_empty_vs_missing"
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(1, "C_VALID"), (2, "C_EMPTY_POM"), (3, "C_MISSING_TREE")],
            patch_rows=[("C_VALID", "A.java"), ("C_EMPTY_POM", "pom.xml"), ("C_MISSING_TREE", "B.java")],
            run_rows=[
                (1, "com.example.ATest", 2.0, 0, 0),
                (3, "com.example.ATest", 2.0, 0, 0),
            ],
        )
        pom_std = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        pom_excl = _ROOT_POM_TMPL.format(
            packaging="jar",
            modules_xml="",
            build_xml="<build><plugins><plugin><artifactId>maven-surefire-plugin</artifactId><configuration><excludes><exclude>**/*Test.java</exclude></excludes></configuration></plugin></plugins></build>",
        )
        tree_valid = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom_std,
            "src/test/java/com/example/ATest.java": self._java_test("com.example", "ATest"),
        }
        tree_empty = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom_excl,
            "src/test/java/com/example/ATest.java": self._java_test("com.example", "ATest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"C_VALID": tree_valid, "C_EMPTY_POM": tree_empty})

        ctx_miss = sim.get_decision_context("C_MISSING_TREE")
        assert ctx_miss.candidate_tests == []
        assert ctx_miss.source_tree_available is False
        assert ctx_miss.commit_inventory_status == COMMIT_STATUS_UNRESOLVED
        assert ctx_miss.inventory_completeness == COMPLETENESS_UNRESOLVED
        assert ctx_miss.guarantee_scope == SCOPE_INAPPLICABLE_MISSING_TREE
        assert ctx_miss.selection_applicability == "inapplicable"
        assert "no_source_tree_available" in ctx_miss.inventory_unresolved_reason

        df_miss = pd.DataFrame({
            "commit": ["C_MISSING_TREE"],
            "commit_idx": [2],
            "testName": ["com.example.ATest"],
            "label": [0],
            "in_candidate_inventory": [False],
            "source_tree_available": [False],
            "commit_inventory_status": [COMMIT_STATUS_UNRESOLVED],
            "inventory_completeness": [COMPLETENESS_UNRESOLVED],
            "inventory_unresolved_reason": ["no_source_tree_available"],
        })
        sel_miss = select_tests_residual(df_miss, np.array([0.0]), tau=0.10)
        assert len(sel_miss) == 0
        assert sel_miss.attrs["selection_status"] == SELECTION_ABSTAINED
        assert np.isnan(sel_miss.attrs["residual_risk"])

        # Contrast with proven empty POM exclusion when source tree IS available
        ctx_empty = sim.get_decision_context("C_EMPTY_POM")
        assert ctx_empty.candidate_tests == []
        assert ctx_empty.source_tree_available is True
        assert ctx_empty.commit_inventory_status == COMMIT_STATUS_COMPLETE
        assert ctx_empty.inventory_completeness == COMPLETENESS_CONFIRMED_EMPTY
        assert ctx_empty.guarantee_scope == SCOPE_FULL_CI
        assert ctx_empty.selection_applicability == "confirmed_empty_suite"

        # Empty DF carrying complete metadata in row classifies as confirmed_empty
        df_emp_row = pd.DataFrame([{
            "commit": "C_EMPTY_POM",
            "commit_idx": 1,
            "testName": "com.example.ExcludedTest",
            "label": np.nan,
            "in_candidate_inventory": False,
            "source_tree_available": True,
            "commit_inventory_status": COMMIT_STATUS_COMPLETE,
            "inventory_completeness": COMPLETENESS_CONFIRMED_EMPTY,
            "inventory_unresolved_reason": "",
        }])
        sel_emp = select_tests_residual(df_emp_row, np.array([0.0]), tau=0.10)
        assert len(sel_emp) == 0
        assert sel_emp.attrs["selection_status"] == SELECTION_CONFIRMED_EMPTY
        assert sel_emp.attrs["residual_risk"] == pytest.approx(0.0)

    def test_s34_02_missing_source_tree_never_100pct_budget_saving(self):
        from evaluate import compare_all_methods, compute_budget_saved
        from static_inventory import COMMIT_STATUS_UNRESOLVED, COMPLETENESS_UNRESOLVED

        df = pd.DataFrame([
            {
                "commit": "M0", "commit_idx": 0, "testName": "t1",
                "label": 0, "actual_duration": 12.0,
                "in_candidate_inventory": False,
                "source_tree_available": False,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": "no_source_tree_available",
            },
            {
                "commit": "M1", "commit_idx": 1, "testName": "t1",
                "label": 0, "actual_duration": 8.0,
                "in_candidate_inventory": False,
                "source_tree_available": False,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": "no_source_tree_available",
            },
        ])
        b = compute_budget_saved(df, np.array([False, False]), duration_col="actual_duration")
        assert b["valid_selection_commits"] == 0
        assert b["inapplicable_commits"] == 2
        assert b["abstained_commits"] == 2
        assert b["inapplicable_commit_rate"] == pytest.approx(1.0)
        assert b["unknown_full_ci_runtime_count"] == 2
        assert np.isnan(b["pct_duration_saved"])
        assert np.isnan(b["budget_saving_on_applicable"])
        assert np.isnan(b["pct_tests_selected"])

        rows = compare_all_methods(df, np.array([0.0, 0.0]), threshold_global=0.2, tau_residual=0.1, alpha=0.1)
        by_m = {r["method"]: r for r in rows}
        for m in ("global_conformal", "residual_risk", "fixed_0.5"):
            assert by_m[m]["valid_selection_commits"] == 0
            assert by_m[m]["inapplicable_commits"] == 2
            assert np.isnan(by_m[m]["pct_duration_saved"])
            assert np.isnan(by_m[m]["cmr"])

    def test_s34_03_missing_tree_commit_no_artificial_conformal_score_zero(self):
        from conformal import compute_conformal_scores
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED, COMPLETENESS_COMPLETE, COMPLETENESS_UNRESOLVED

        df = pd.DataFrame([
            {"commit": "c0", "commit_idx": 0, "testName": "t1", "label": 1, "in_candidate_inventory": True,
             "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "c1", "commit_idx": 1, "testName": "t1", "label": 1, "in_candidate_inventory": False,
             "source_tree_available": False, "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED,
             "inventory_unresolved_reason": "no_source_tree_available"},
            {"commit": "c2", "commit_idx": 2, "testName": "t1", "label": 1, "in_candidate_inventory": True,
             "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
        ])
        probs = np.array([0.60, 0.0, 0.80])
        scores, meta = compute_conformal_scores(df, probs, return_metadata=True)
        assert scores.tolist() == pytest.approx([0.60, 0.80])
        assert 0.0 not in scores
        assert meta["n_def_conf_calib_total"] == 3
        assert meta["n_def_conf_calib_valid"] == 2
        assert meta["n_def_conf_calib_excluded_unresolved"] == 1
        assert meta["n_def_conf_calib_excluded_missing_tree"] == 1

    def test_s34_04_missing_tree_conf_calib_does_not_shift_threshold(self):
        from conformal import calibrate_global_conformal, calibrate_residual_conformal
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED, COMPLETENESS_COMPLETE, COMPLETENESS_UNRESOLVED

        # Mimic DL4J ConfCalib: 5 valid defective commits + 2 missing-tree defective commits
        rows = []
        probs = []
        valid_probs = [0.50, 0.60, 0.70, 0.80, 0.90]
        for i, p in enumerate(valid_probs):
            rows.append({
                "commit": f"v_{i}", "commit_idx": i, "testName": "T_v", "label": 1,
                "in_candidate_inventory": True, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE,
            })
            probs.append(p)
        df_clean_only = pd.DataFrame(rows)
        probs_clean = np.array(probs)

        rows_with_missing = list(rows)
        probs_with_missing = list(probs)
        for j in range(2):
            rows_with_missing.append({
                "commit": f"miss_{j}", "commit_idx": 10 + j, "testName": "T_miss", "label": 1,
                "in_candidate_inventory": False, "source_tree_available": False,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": "no_source_tree_available",
            })
            probs_with_missing.append(0.0)
        df_mixed = pd.DataFrame(rows_with_missing)

        cal_clean = calibrate_global_conformal(df_clean_only, probs_clean, alpha=0.20)
        cal_mixed = calibrate_global_conformal(df_mixed, np.array(probs_with_missing), alpha=0.20)
        # Missing-tree commits must NOT inject S_c=0.0 or alter lambda at alpha=0.20!
        assert cal_mixed["threshold"] == pytest.approx(cal_clean["threshold"])
        assert cal_mixed["threshold"] == pytest.approx(0.50)
        assert cal_mixed["n_def_conf_calib_total"] == 7
        assert cal_mixed["n_def_conf_calib_valid"] == 5
        assert cal_mixed["n_def_conf_calib_excluded_unresolved"] == 2
        assert cal_mixed["n_def_conf_calib_excluded_missing_tree"] == 2
        assert cal_mixed["calibration_status"] == "ok_with_unresolved_exclusions"

        tau_clean = calibrate_residual_conformal(df_clean_only, probs_clean, alpha=0.20)
        tau_mixed = calibrate_residual_conformal(df_mixed, np.array(probs_with_missing), alpha=0.20)
        assert tau_mixed["threshold"] == pytest.approx(tau_clean["threshold"])

    def test_s34_05_insufficient_valid_calibration_samples_explicit_unavailable(self):
        from conformal import calibrate_global_conformal, calibrate_residual_conformal, select_tests_global, select_tests_residual
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED, COMPLETENESS_COMPLETE, COMPLETENESS_UNRESOLVED, SELECTION_UNAVAILABLE_THRESHOLD

        # Case A: ALL defective calibration commits missing source tree -> n_valid == 0 -> unavailable
        df_all_unres = pd.DataFrame([
            {"commit": "m0", "commit_idx": 0, "testName": "T", "label": 1, "in_candidate_inventory": False,
             "source_tree_available": False, "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED}
        ])
        cg_none = calibrate_global_conformal(df_all_unres, np.array([0.0]), alpha=0.20)
        cr_none = calibrate_residual_conformal(df_all_unres, np.array([0.0]), alpha=0.20)
        assert np.isnan(cg_none["threshold"])
        assert np.isnan(cr_none["threshold"])
        assert cg_none["threshold_available"] is False
        assert cr_none["threshold_available"] is False
        assert cg_none["calibration_status"] == "unavailable_all_unresolved"

        # Case B: After excluding missing-tree commits, n_valid=3 < min_n=4 at alpha=0.20 -> unavailable
        df_few = pd.DataFrame([
            {"commit": f"v_{i}", "commit_idx": i, "testName": "T", "label": 1, "in_candidate_inventory": True,
             "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE}
            for i in range(3)
        ] + [
            {"commit": f"m_{j}", "commit_idx": 10 + j, "testName": "T", "label": 1, "in_candidate_inventory": False,
             "source_tree_available": False, "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED}
            for j in range(2)
        ])
        cg_few = calibrate_global_conformal(df_few, np.array([0.5, 0.6, 0.7, 0.0, 0.0]), alpha=0.20)
        cr_few = calibrate_residual_conformal(df_few, np.array([0.5, 0.6, 0.7, 0.0, 0.0]), alpha=0.20)
        assert cg_few["n_def_conf_calib_valid"] == 3
        assert cg_few["threshold_available"] is False
        assert cg_few["sufficient_for_nonzero_threshold"] is False
        assert np.isnan(cg_few["threshold"])
        assert np.isnan(cr_few["threshold"])
        assert cg_few["calibration_status"] == "unavailable_insufficient_after_unresolved_exclusion"

        from evaluate import compare_all_methods
        sel_g = select_tests_global(df_few.iloc[:3], np.array([0.5, 0.6, 0.7]), cg_few["threshold"])
        assert sel_g.attrs["threshold_available"] is False
        sel_r = select_tests_residual(df_few.iloc[:1], np.array([0.5]), cr_few["threshold"])
        assert sel_r.attrs["selection_status"] == SELECTION_UNAVAILABLE_THRESHOLD
        assert np.isnan(sel_r.attrs["residual_risk"])

        cmp_unavail = compare_all_methods(
            df_few.iloc[:3], np.array([0.5, 0.6, 0.7]),
            threshold_global=cg_few["threshold"], tau_residual=cr_few["threshold"], alpha=0.20,
            threshold_fallback_when_insufficient=0.0,
        )
        by_m = {r["method"]: r for r in cmp_unavail}
        for cm in ("global_conformal", "global_conformal_cost_aware", "global_conformal_qtf", "residual_risk", "residual_risk_cost_aware", "random_matched"):
            assert by_m[cm]["selection_status"] == "unavailable_threshold"
            assert by_m[cm]["threshold_available"] is False
            assert by_m[cm]["fallback_executed"] is False
            assert by_m[cm]["valid_selection_commits"] == 0
            assert np.isnan(by_m[cm]["cmr"])
            assert np.isnan(by_m[cm]["pct_duration_saved"])

    def test_s34_06_partial_inventory_never_claims_full_ci_guarantee(self):
        from evaluate import evaluate_selection
        from static_inventory import COMMIT_STATUS_PARTIAL, COMPLETENESS_PARTIAL, SCOPE_CONDITIONAL_STATIC

        df_partial = pd.DataFrame([
            {"commit": "P0", "commit_idx": 0, "testName": "UnitTest", "label": 1, "actual_duration": 5.0,
             "in_candidate_inventory": True, "source_tree_available": True,
             "commit_inventory_status": COMMIT_STATUS_PARTIAL, "inventory_completeness": COMPLETENESS_PARTIAL,
             "inventory_unresolved_reason": "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck",
             "candidate_inventory_status": "observed_historical_test"},
            {"commit": "P0", "commit_idx": 0, "testName": "io.sightly.tck.TestsRunner", "label": 0, "actual_duration": 3.0,
             "in_candidate_inventory": False, "source_tree_available": True,
             "commit_inventory_status": COMMIT_STATUS_PARTIAL, "inventory_completeness": COMPLETENESS_PARTIAL,
             "inventory_unresolved_reason": "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck",
             "candidate_inventory_status": "unresolved_inventory_status"},
        ])
        ev = evaluate_selection(df_partial, np.array([True, False]), "global_conformal", alpha=0.10)
        assert ev["guarantee_scope"] == SCOPE_CONDITIONAL_STATIC
        assert ev["full_ci_guarantee_eligible"] is False
        assert np.isnan(ev["cmr_full_ci_applicable"])
        assert ev["cmr_conditional_static_subset"] == pytest.approx(0.0)

    def test_s34_07_unresolved_status_propagates_simulator_to_evaluate(self, tmp_path: Path, monkeypatch):
        from conformal import select_tests_global
        from evaluate import evaluate_selection
        from features import FEATURE_COLS
        from models import chrono_split_4
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator, GroundTruth
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED

        proj = "s34_prop_e2e"
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(1, "C1"), (2, "C2"), (3, "C3_NO_TREE_ZERO_CI"), (4, "C4_NO_TREE_FAIL")],
            patch_rows=[("C1", "A.java"), ("C2", "A.java"), ("C3_NO_TREE_ZERO_CI", "A.java"), ("C4_NO_TREE_FAIL", "A.java")],
            run_rows=[
                (1, "com.example.ATest", 1.0, 0, 0),
                (2, "com.example.ATest", 1.0, 0, 0),
                (3, "com.example.ATest", 1.0, 0, 0),
                (4, "com.example.ATest", 2.0, 1, 0),
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/ATest.java": self._java_test("com.example", "ATest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"C1": tree, "C2": tree})
        orig_reveal = sim.reveal_ground_truth

        def _reveal_with_empty_c3(sha: str, *args, **kwargs):
            if sha == "C3_NO_TREE_ZERO_CI":
                return GroundTruth(commit_sha=sha, test_results={})
            return orig_reveal(sha, *args, **kwargs)

        monkeypatch.setattr(sim, "reveal_ground_truth", _reveal_with_empty_c3)
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        for col in ("source_tree_available", "commit_inventory_status", "candidate_inventory_status", "inventory_completeness", "inventory_unresolved_reason"):
            assert col in df_raw.columns
            assert col not in FEATURE_COLS

        c1_row = df_raw[df_raw["commit"] == "C1"].iloc[0]
        assert bool(c1_row["source_tree_available"]) is True
        assert c1_row["commit_inventory_status"] == COMMIT_STATUS_COMPLETE

        c4_row = df_raw[df_raw["commit"] == "C4_NO_TREE_FAIL"].iloc[0]
        assert bool(c4_row["source_tree_available"]) is False
        assert c4_row["commit_inventory_status"] == COMMIT_STATUS_UNRESOLVED
        assert c4_row["candidate_inventory_status"] == "unresolved_inventory_status"
        assert "no_source_tree_available" in str(c4_row["inventory_unresolved_reason"])

        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)
        assert "C3_NO_TREE_ZERO_CI" in df_clean.attrs.get("commit_inventory_metadata", {})

        # Verify 0-row C3 commit stays preserved in evaluate_selection!
        _, _, _, test_df = chrono_split_4(df_clean, 0.25, 0.25, 0.0, timeline_indices=[0, 1, 2, 3])
        assert "C3_NO_TREE_ZERO_CI" in test_df.attrs.get("commit_inventory_metadata", {})
        sel = select_tests_global(test_df, np.zeros(len(test_df)), threshold=0.1)
        ev = evaluate_selection(test_df, test_df.index.isin(sel.index), "global_conformal", alpha=0.10)
        assert ev["inapplicable_commits"] == 2
        assert ev["valid_selection_commits"] == 0

    def test_s34_08_run_all_and_main_do_not_overwrite_explicit_inventory(self, tmp_path: Path, monkeypatch):
        import run_experiment
        from simulator import CIHistorySimulator

        proj = "s34_no_overwrite_proj"
        rtp = tmp_path / "rtp"
        rtp.mkdir(parents=True, exist_ok=True)
        _setup_rtp_project(
            rtp,
            proj,
            job_sha_rows=[(i + 1, f"C{i}") for i in range(60)],
            patch_rows=[(f"C{i}", "src/main/java/App.java") for i in range(60)],
            run_rows=[
                (i + 1, tn, 2.0 if tn == "com.example.T0Test" else 3.0, 1 if (tn == "com.example.T0Test" and i >= 2 and i % 2 == 0) else 0, 0)
                for i in range(60)
                for tn in ("com.example.T0Test", "com.example.T1Test")
            ],
        )
        # Provide bare-like static trees via patched CIHistorySimulator wrapper checking _explicit_inventory stays untouched
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/T0Test.java": self._java_test("com.example", "T0Test"),
            "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test"),
        }
        trees = {f"C{i}": tree for i in range(58)}  # leave C58, C59 missing source tree!
        seen_sims: list = []

        def _sim_factory(root_arg, p_arg, **kwargs):
            s = CIHistorySimulator(rtp, p_arg, source_trees=trees, **kwargs)
            seen_sims.append(s)
            return s

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "figures").mkdir()
        monkeypatch.setattr(run_experiment, "RTP_ROOT", rtp)
        monkeypatch.setattr(run_experiment, "OUT_DIR", out_dir)
        monkeypatch.setattr(run_experiment, "CIHistorySimulator", _sim_factory)

        res = run_experiment.run_all(
            projects=[proj],
            seeds=1,
            out_dir=out_dir,
            include_fallback_parents=True,
        )
        assert len(seen_sims) == 1
        assert seen_sims[0]._explicit_inventory == {}
        assert len(res) > 0
        g_rows = [r for r in res if r["method"] == "global_conformal"]
        g_by_alpha = {round(float(r["alpha"]), 2): r for r in g_rows}
        # alpha=0.05..0.15 only have 4 ConfCalib defects (< min_n=6/9/19), so Stage 3.6 MUST abstain (no fallback 0.0!)
        for a_un in (0.05, 0.10, 0.15):
            assert g_by_alpha[a_un]["calibration_threshold_available"] is False
            assert g_by_alpha[a_un]["selection_status"] == "unavailable_threshold"
            assert g_by_alpha[a_un]["fallback_executed"] is False
            assert g_by_alpha[a_un]["valid_selection_commits"] == 0
            assert g_by_alpha[a_un]["inapplicable_commits"] == 2
            assert np.isnan(g_by_alpha[a_un]["cmr"])
            assert np.isnan(g_by_alpha[a_un]["pct_duration_saved"])
        # alpha=0.20 (min_n=4) calibrates cleanly with _explicit_inventory intact!
        g20 = g_by_alpha[0.20]
        assert g20["calibration_threshold_available"] is True
        assert g20["inapplicable_commits"] == 2
        assert g20["valid_selection_commits"] >= 1

    def test_s34_09_label_none_never_becomes_negative_label_zero(self, tmp_path: Path):
        from models import _filter_candidate_inventory
        from run_experiment import build_project_data, filter_valid_pairs
        from simulator import CIHistorySimulator

        proj = "s34_none_label"
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(1, "A"), (2, "B"), (3, "C_MISS")],
            patch_rows=[("A", "App.java"), ("B", "App.java"), ("C_MISS", "App.java")],
            run_rows=[
                (1, "com.example.KnownTest", 2.0, 0, 0),
                (2, "com.example.KnownTest", 2.0, 0, 0),
                # NewTest is unobserved in B, and ExtUnresTest ran skipped (label=None) on C_MISS
                (3, "com.example.ExtUnresTest", 2.0, 0, 1),  # no skipped=1 here; force label=None via unknown_parent on new test
            ],
        )
        # Adjust skipped=1 cleanly for C_MISS so label is None via current_skipped / unknown_parent
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/KnownTest.java": self._java_test("com.example", "KnownTest"),
            "src/test/java/com/example/UnobsNewTest.java": self._java_test("com.example", "UnobsNewTest"),
        }
        sim = CIHistorySimulator(tmp_path, proj, source_trees={"A": tree, "B": tree})
        df_raw = build_project_data(sim)
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        unobs = df_clean[df_clean["testName"] == "com.example.UnobsNewTest"]
        assert len(unobs) == 2
        assert unobs["label"].isna().all()
        assert (unobs["label_status"] == "unobserved_candidate").all()

        c_miss = df_clean[df_clean["commit"] == "C_MISS"]
        assert c_miss["candidate_inventory_status"].eq("unresolved_inventory_status").all()
        assert (~c_miss["in_candidate_inventory"]).all()
        # Neither unobserved nor unresolved-missing-tree rows can enter train_cand negative class
        train_cand = _filter_candidate_inventory(df_clean)
        train_cand = train_cand[train_cand["label"].notna()]
        assert "com.example.UnobsNewTest" not in train_cand["testName"].values
        assert "C_MISS" not in train_cand["commit"].values

    def test_s34_10_unknown_duration_never_becomes_zero(self):
        from evaluate import compute_budget_saved
        from static_inventory import COMMIT_STATUS_COMPLETE, COMPLETENESS_COMPLETE

        df = pd.DataFrame([
            {"commit": "U0", "commit_idx": 0, "testName": "t_unk", "label": np.nan, "actual_duration": np.nan,
             "current_status": "unobserved", "duration_total_known": False,
             "in_candidate_inventory": True, "source_tree_available": True,
             "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
        ])
        b = compute_budget_saved(df, np.array([True]), duration_col="actual_duration")
        assert np.isnan(b["total_known_duration"])
        assert np.isnan(b["selected_known_duration"])
        assert np.isnan(b["pct_duration_saved"])
        assert b["n_selected_unknown_duration"] == 1
        assert b["pct_selected_unknown_duration"] == pytest.approx(1.0)
        assert b["unknown_full_ci_runtime_count"] == 1

    def test_s34_11_inapplicable_commits_reported_separately_in_aggregated_savings(self):
        from evaluate import evaluate_selection
        from run_experiment import build_savings_summary
        from static_inventory import COMMIT_STATUS_COMPLETE, COMMIT_STATUS_UNRESOLVED, COMPLETENESS_COMPLETE, COMPLETENESS_UNRESOLVED

        # 2 valid complete commits (each 10s total, 5s selected -> 50% true saving)
        # + 2 missing-tree inapplicable commits (0 selected) -> must stay 50% saving on applicable!
        df = pd.DataFrame([
            {"commit": "V0", "commit_idx": 0, "testName": "t0", "label": 0, "actual_duration": 5.0,
             "in_candidate_inventory": True, "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "V0", "commit_idx": 0, "testName": "t1", "label": 0, "actual_duration": 5.0,
             "in_candidate_inventory": True, "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "V1", "commit_idx": 1, "testName": "t0", "label": 0, "actual_duration": 5.0,
             "in_candidate_inventory": True, "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "V1", "commit_idx": 1, "testName": "t1", "label": 0, "actual_duration": 5.0,
             "in_candidate_inventory": True, "source_tree_available": True, "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "M0", "commit_idx": 2, "testName": "t0", "label": 0, "actual_duration": 20.0,
             "in_candidate_inventory": False, "source_tree_available": False, "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED},
            {"commit": "M1", "commit_idx": 3, "testName": "t0", "label": 0, "actual_duration": 20.0,
             "in_candidate_inventory": False, "source_tree_available": False, "commit_inventory_status": COMMIT_STATUS_UNRESOLVED, "inventory_completeness": COMPLETENESS_UNRESOLVED},
        ])
        mask = np.array([True, False, True, False, False, False])
        ev = evaluate_selection(df, mask, "global_conformal", alpha=0.10)
        assert ev["valid_selection_commits"] == 2
        assert ev["inapplicable_commits"] == 2
        assert ev["abstained_commits"] == 2
        assert ev["inapplicable_commit_rate"] == pytest.approx(0.5)
        assert ev["budget_saving_on_applicable"] == pytest.approx(0.5)
        assert ev["pct_duration_saved"] == pytest.approx(0.5)

        ev["project"] = "p_mix"
        ev["seed"] = 0
        sav = build_savings_summary(pd.DataFrame([ev]))
        per_p = sav[sav["row_type"] == "per_project"].iloc[0]
        assert per_p["budget_saving_on_applicable"] == pytest.approx(0.5)
        assert per_p["valid_selection_commits"] == pytest.approx(2.0)
        assert per_p["inapplicable_commits"] == pytest.approx(2.0)

    def test_s34_12_conditional_cmr_never_passed_off_as_full_ci_cmr(self):
        from evaluate import evaluate_selection
        from static_inventory import COMMIT_STATUS_PARTIAL, COMPLETENESS_PARTIAL, SCOPE_CONDITIONAL_STATIC

        rows = []
        # 4 candidate-defective commits (detected -> conditional CMR = 0.0)
        for i in range(4):
            rows.append({
                "commit": f"C{i}", "commit_idx": i, "testName": "T_cand", "label": 1, "actual_duration": 2.0,
                "in_candidate_inventory": True, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_PARTIAL, "inventory_completeness": COMPLETENESS_PARTIAL,
                "inventory_unresolved_reason": "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck",
                "candidate_inventory_status": "observed_historical_test",
            })
        # 2 sole-unresolved external JAR defective commits
        for j in range(4, 6):
            rows.append({
                "commit": f"U{j}", "commit_idx": j, "testName": "T_cand", "label": 0, "actual_duration": 2.0,
                "in_candidate_inventory": True, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_PARTIAL, "inventory_completeness": COMPLETENESS_PARTIAL,
                "inventory_unresolved_reason": "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck",
                "candidate_inventory_status": "observed_historical_test",
            })
            rows.append({
                "commit": f"U{j}", "commit_idx": j, "testName": "io.sightly.tck.TestsRunner", "label": 1, "actual_duration": 3.0,
                "in_candidate_inventory": False, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_PARTIAL, "inventory_completeness": COMPLETENESS_PARTIAL,
                "inventory_unresolved_reason": "external_dependenciesToScan_unresolved:io.sightly:io.sightly.tck",
                "candidate_inventory_status": "unresolved_inventory_status",
            })
        df = pd.DataFrame(rows)
        sel = df["in_candidate_inventory"].values
        ev = evaluate_selection(df, sel, "global_conformal", alpha=0.10)
        assert ev["cmr_conditional_static_subset"] == pytest.approx(0.0)
        assert ev["n_defective_conditional_static"] == 4
        assert ev["cmr_applicable"] == pytest.approx(2.0 / 6.0)
        assert ev["cmr_worst_case_full_ci"] == pytest.approx(2.0 / 6.0)
        assert ev["unresolved_sole_defect_lower_bound"] == pytest.approx(2.0 / 6.0)
        assert np.isnan(ev["cmr_full_ci_applicable"])
        assert ev["guarantee_scope"] == SCOPE_CONDITIONAL_STATIC
        assert ev["full_ci_guarantee_eligible"] is False

    def test_s36_01_run_one_and_compare_all_abstain_without_fallback(self, tmp_path: Path):
        from evaluate import compare_all_methods
        from features import FEATURE_COLS
        from run_experiment import build_project_data, filter_valid_pairs, run_one
        from simulator import CIHistorySimulator

        proj = "s36_run_one_abstain"
        n_c = 70
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(i + 1, f"C{i}") for i in range(n_c)],
            patch_rows=[(f"C{i}", "src/main/java/App.java") for i in range(n_c)],
            run_rows=[
                (i + 1, tn, 4.0 if tn == "com.example.T0Test" else 6.0, 1 if (tn == "com.example.T0Test" and i >= 2 and i % 2 == 0 and i != 54) else 0, 0)
                for i in range(n_c)
                for tn in ("com.example.T0Test", "com.example.T1Test")
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/T0Test.java": self._java_test("com.example", "T0Test"),
            "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test"),
        }
        # ConfCalib (45..55): 46 missing-tree; 48,50,52 valid -> n_valid=3 (<4 even at alpha=0.20!)
        # Test (56..69): 66 missing-tree failing commit, 68 missing-tree passing commit
        trees = {f"C{i}": tree for i in range(n_c) if i not in (46, 66, 68)}
        sim = CIHistorySimulator(tmp_path, proj, source_trees=trees)
        sim.warm_static_inventory()
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        misses_out: list = []
        rows = run_one(sim, df_clean, seed=0, miss_records_out=misses_out)
        assert len(misses_out) == 0  # unavailable threshold never runs selection or logs false misses

        for r in rows:
            m = r["method"]
            if m in {"global_conformal", "global_conformal_cost_aware", "global_conformal_qtf", "residual_risk", "residual_risk_cost_aware", "random_matched"}:
                assert r["threshold_available"] is False
                assert r["calibration_threshold_available"] is False
                assert str(r["calibration_status"]).startswith("unavailable")
                assert r["selection_status"] == "unavailable_threshold"
                assert r["fallback_executed"] is False
                assert np.isnan(r["lambda"]) and np.isnan(r["tau"])
                assert r["valid_selection_commits"] == 0
                assert r["abstained_commits"] == 14
                assert r["inapplicable_commits"] == 2
                assert np.isnan(r["cmr"])
                assert np.isnan(r["cmr_applicable"])
                assert np.isnan(r["cmr_worst_case_full_ci"])
                assert np.isnan(r["pct_duration_saved"])
                assert np.isnan(r["budget_saving_on_applicable"])
                assert r["meets_test_criteria"] is False
                assert r["full_ci_guarantee_claimed"] is False
            elif m in {"retest_all", "fixed_0.5"}:
                assert r["selection_status"] in {"full_ci_reference", "independent_baseline"}
                assert np.isfinite(r["cmr"])

        # Explicit compare_all_methods(threshold_fallback_when_insufficient=0.0) must still abstain cleanly
        sub = df_clean[df_clean["commit_idx"] >= 56].copy()
        cmp_res = compare_all_methods(
            sub, np.full(len(sub), 0.9), threshold_global=float("nan"), tau_residual=float("nan"),
            alpha=0.20, duration_col="actual_duration_total", threshold_fallback_when_insufficient=0.0,
        )
        by_m = {r["method"]: r for r in cmp_res}
        assert by_m["global_conformal"]["selection_status"] == "unavailable_threshold"
        assert np.isnan(by_m["global_conformal"]["cmr"])
        assert np.isnan(by_m["residual_risk"]["pct_duration_saved"])
        assert len(FEATURE_COLS) == 26

    def test_s36_02_run_rolling_abstains_excludes_inapp_and_records_scope(self, tmp_path: Path):
        from run_experiment import aggregate_rolling_results, build_project_data, filter_valid_pairs, run_rolling
        from simulator import CIHistorySimulator

        proj = "s36_rolling_scope"
        n_c = 70
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(i + 1, f"C{i}") for i in range(n_c)],
            patch_rows=[(f"C{i}", "src/main/java/App.java") for i in range(n_c)],
            run_rows=[
                (i + 1, tn, 4.0 if tn == "com.example.T0Test" else 6.0, 1 if (tn == "com.example.T0Test" and i >= 2 and i % 2 == 0 and i != 54) else 0, 0)
                for i in range(n_c)
                for tn in ("com.example.T0Test", "com.example.T1Test")
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/T0Test.java": self._java_test("com.example", "T0Test"),
            "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test"),
        }
        trees = {f"C{i}": tree for i in range(n_c) if i not in (46, 66, 68)}
        sim = CIHistorySimulator(tmp_path, proj, source_trees=trees)
        sim.warm_static_inventory()
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        rrows = run_rolling(sim, df_clean, seed=0, n_splits=3, out_dir=tmp_path)
        assert len(rrows) > 0
        required_cols = {
            "guarantee_scope", "full_ci_guarantee_eligible", "cmr_applicable",
            "cmr_full_ci_applicable", "cmr_conditional_static_subset",
            "cmr_worst_case_full_ci", "inapplicable_commits", "abstained_commits",
            "calibration_status", "threshold_available", "selection_status",
            "unresolved_positive_commits", "n_inapplicable_defective_commits", "fallback_executed",
        }
        for rr in rrows:
            assert required_cols.issubset(rr.keys())
            assert rr["fallback_executed"] is False
            if rr["status"] == "ok" and not rr["threshold_available"]:
                assert rr["selection_status"] == "unavailable_threshold"
                assert np.isnan(rr["cmr"])
                assert np.isnan(rr["cmr_applicable"])
                assert np.isnan(rr["cmr_worst_case_full_ci"])
                assert np.isnan(rr["pct_duration_saved"])
                assert np.isnan(rr["lambda"]) and np.isnan(rr["tau"])

        # Window 0/2 contain missing-tree defective C66 (inapplicable positive excluded from n_def_test!)
        w0_a20 = [r for r in rrows if r["window"] == 0 and r["method"] == "global_conformal" and abs(r["alpha"] - 0.20) < 1e-9][0]
        assert w0_a20["threshold_available"] is True
        assert w0_a20["n_inapplicable_defective_commits"] == 1
        assert w0_a20["unresolved_positive_commits"] == 1
        assert w0_a20["n_def_test"] == w0_a20["n_defective_applicable"]
        assert w0_a20["n_def_test"] < w0_a20["n_defective_full_ci_universe"]
        assert w0_a20["cmr_worst_case_full_ci"] > w0_a20["cmr"]

        # Pooled aggregation on alpha=0.10 (unavailable across all 3 windows) must emit NaN pooled CMR
        pooled = aggregate_rolling_results(pd.DataFrame(rrows))
        p_g10 = pooled[(pooled["method"] == "global_conformal") & (abs(pooled["alpha"] - 0.10) < 1e-9)].iloc[0]
        assert np.isnan(p_g10["pooled_cmr_mean"])
        assert p_g10["meets_test_criteria"] == False

    def test_s36_03_standalone_select_tests_residual_empty_df_attrs(self):
        from conformal import select_tests_residual
        from static_inventory import (
            COMMIT_STATUS_COMPLETE, COMMIT_STATUS_PARTIAL, COMMIT_STATUS_UNRESOLVED,
            COMPLETENESS_CONFIRMED_EMPTY, COMPLETENESS_EXPLICIT_MANIFEST, COMPLETENESS_PARTIAL, COMPLETENESS_UNRESOLVED,
            SCOPE_FULL_CI, SCOPE_INAPPLICABLE_MISSING_TREE, SCOPE_INAPPLICABLE_UNRESOLVED,
            SELECTION_ABSTAINED, SELECTION_CONFIRMED_EMPTY,
        )

        cols = ["commit", "commit_idx", "testName", "label", "actual_duration", "in_candidate_inventory"]

        # 1. Empty DF with missing source tree metadata in .attrs -> MUST abstain, R=NaN
        df_miss = pd.DataFrame(columns=cols)
        df_miss.attrs["commit_inventory_metadata"] = {
            "M0": {
                "commit": "M0", "commit_idx": 0, "source_tree_available": False,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": "no_source_tree_available",
                "n_static_included": 0, "n_unresolved_candidates": 0,
            }
        }
        sel_miss = select_tests_residual(df_miss, np.array([]), tau=0.10)
        assert sel_miss.attrs["selection_status"] == SELECTION_ABSTAINED
        assert np.isnan(sel_miss.attrs["residual_risk"])
        assert sel_miss.attrs["is_applicable"] is False
        assert sel_miss.attrs["guarantee_scope"] == SCOPE_INAPPLICABLE_MISSING_TREE

        # 2. Empty DF with unresolved inventory (tree available) -> MUST abstain, R=NaN
        df_unres = pd.DataFrame(columns=cols)
        df_unres.attrs["commit_inventory_metadata"] = {
            "U0": {
                "commit": "U0", "commit_idx": 0, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": "travis_sonarqube_its",
                "n_static_included": 0, "n_unresolved_candidates": 0,
            }
        }
        sel_unres = select_tests_residual(df_unres, np.array([]), tau=0.10)
        assert sel_unres.attrs["selection_status"] == SELECTION_ABSTAINED
        assert np.isnan(sel_unres.attrs["residual_risk"])
        assert sel_unres.attrs["guarantee_scope"] == SCOPE_INAPPLICABLE_UNRESOLVED

        # 3. Empty DF with partial inventory -> MUST abstain, R=NaN
        df_part = pd.DataFrame(columns=cols)
        df_part.attrs["commit_inventory_metadata"] = {
            "P0": {
                "commit": "P0", "commit_idx": 0, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_PARTIAL,
                "inventory_completeness": COMPLETENESS_PARTIAL,
                "inventory_unresolved_reason": "external_dependenciesToScan_unresolved",
                "n_static_included": 3, "n_unresolved_candidates": 1,
            }
        }
        sel_part = select_tests_residual(df_part, np.array([]), tau=0.10)
        assert sel_part.attrs["selection_status"] == SELECTION_ABSTAINED
        assert np.isnan(sel_part.attrs["residual_risk"])
        assert sel_part.attrs["is_applicable"] is False

        # 4. Empty DF with proven confirmed_empty_suite -> R=0.0, applicable, full_ci
        df_ce = pd.DataFrame(columns=cols)
        df_ce.attrs["commit_inventory_metadata"] = {
            "E0": {
                "commit": "E0", "commit_idx": 0, "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_COMPLETE,
                "inventory_completeness": COMPLETENESS_CONFIRMED_EMPTY,
                "inventory_unresolved_reason": "",
                "n_static_included": 0, "n_unresolved_candidates": 0,
            }
        }
        sel_ce = select_tests_residual(df_ce, np.array([]), tau=0.10)
        assert sel_ce.attrs["selection_status"] == SELECTION_CONFIRMED_EMPTY
        assert sel_ce.attrs["residual_risk"] == pytest.approx(0.0)
        assert sel_ce.attrs["is_applicable"] is True
        assert sel_ce.attrs["guarantee_scope"] == SCOPE_FULL_CI

        # 5. Bare untagged 0-row DF without metadata -> MUST NOT claim selected / R=0.0
        df_bare = pd.DataFrame(columns=cols)
        sel_bare = select_tests_residual(df_bare, np.array([]), tau=0.10)
        assert sel_bare.attrs["selection_status"] == SELECTION_ABSTAINED
        assert np.isnan(sel_bare.attrs["residual_risk"])
        assert sel_bare.attrs["is_applicable"] is False

    def test_s36_04_partial_unknown_duration_exact_vs_partial_budget(self):
        from evaluate import compute_budget_saved, evaluate_selection
        from static_inventory import COMMIT_STATUS_COMPLETE, COMPLETENESS_COMPLETE

        df = pd.DataFrame([
            {"commit": "C0", "commit_idx": 0, "testName": "t_known", "label": 0, "actual_duration": 4.0,
             "duration_total_known": True, "duration_total_status": "complete",
             "in_candidate_inventory": True, "source_tree_available": True,
             "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
            {"commit": "C0", "commit_idx": 0, "testName": "t_unk", "label": 0, "actual_duration": np.nan,
             "duration_total_known": False, "duration_total_status": "partial_unknown",
             "in_candidate_inventory": True, "source_tree_available": True,
             "commit_inventory_status": COMMIT_STATUS_COMPLETE, "inventory_completeness": COMPLETENESS_COMPLETE},
        ])
        b = compute_budget_saved(df, np.array([True, False]), duration_col="actual_duration")
        assert np.isnan(b["exact_budget_saving"])
        assert np.isnan(b["pct_duration_saved"])
        assert np.isnan(b["budget_saving_on_applicable"])
        assert b["partial_observed_budget_saving"] == pytest.approx(0.0)
        assert b["duration_coverage"] == pytest.approx(0.5)
        assert b["unknown_full_ci_runtime_count"] == 1
        assert b["applicable_unknown_runtime_count"] == 1

        ev = evaluate_selection(df, np.array([True, False]), "global_conformal", alpha=0.10)
        assert np.isnan(ev["exact_budget_saving"])
        assert np.isnan(ev["pct_duration_saved"])
        assert ev["partial_observed_budget_saving"] == pytest.approx(0.0)
        assert ev["duration_coverage"] == pytest.approx(0.5)

    def test_s36_05_build_savings_summary_never_mixes_incompatible_scopes(self):
        from run_experiment import build_savings_summary
        from static_inventory import SCOPE_CONDITIONAL_STATIC, SCOPE_FULL_CI, SCOPE_INAPPLICABLE_MISSING_TREE

        raw_df = pd.DataFrame([
            {
                "project": "p_full", "seed": 0, "method": "global_conformal", "alpha": 0.20,
                "guarantee_type": "conformal_marginal_guarantee", "guarantee_scope": SCOPE_FULL_CI,
                "pct_tests_selected": 0.4, "pct_duration_saved": 0.6, "exact_budget_saving": 0.6,
                "partial_observed_budget_saving": 0.6, "duration_coverage": 1.0, "budget_saving_on_applicable": 0.6,
                "valid_selection_commits": 100, "inapplicable_commits": 0, "abstained_commits": 0,
                "inapplicable_commit_rate": 0.0, "unknown_full_ci_runtime_count": 0,
                "cmr": 0.0, "n_defective_commits": 10, "n_missed_defective_commits": 0,
                "total_test_duration": 1000.0, "selected_test_duration": 400.0,
                "n_obs_pairs": 1000, "n_selected_obs_pairs": 400,
            },
            {
                "project": "p_cond", "seed": 0, "method": "global_conformal", "alpha": 0.20,
                "guarantee_type": "conformal_marginal_guarantee", "guarantee_scope": SCOPE_CONDITIONAL_STATIC,
                "pct_tests_selected": 0.5, "pct_duration_saved": 0.5, "exact_budget_saving": 0.5,
                "partial_observed_budget_saving": 0.5, "duration_coverage": 1.0, "budget_saving_on_applicable": 0.5,
                "valid_selection_commits": 122, "inapplicable_commits": 64, "abstained_commits": 64,
                "inapplicable_commit_rate": 64.0 / 186.0, "unknown_full_ci_runtime_count": 64,
                "cmr": 0.25, "n_defective_commits": 4, "n_missed_defective_commits": 1,
                "total_test_duration": 2000.0, "selected_test_duration": 1000.0,
                "n_obs_pairs": 2000, "n_selected_obs_pairs": 1000,
            },
            {
                "project": "p_inapp", "seed": 0, "method": "global_conformal", "alpha": 0.20,
                "guarantee_type": "conformal_marginal_guarantee", "guarantee_scope": SCOPE_INAPPLICABLE_MISSING_TREE,
                "pct_tests_selected": np.nan, "pct_duration_saved": np.nan, "exact_budget_saving": np.nan,
                "partial_observed_budget_saving": np.nan, "duration_coverage": np.nan, "budget_saving_on_applicable": np.nan,
                "valid_selection_commits": 0, "inapplicable_commits": 20, "abstained_commits": 20,
                "inapplicable_commit_rate": 1.0, "unknown_full_ci_runtime_count": 20,
                "cmr": np.nan, "n_defective_commits": 3, "n_missed_defective_commits": 0,
                "total_test_duration": np.nan, "selected_test_duration": np.nan,
                "n_obs_pairs": 0, "n_selected_obs_pairs": 0,
            },
            # Heterogenous scope within same project must resolve to 'mixed' (never .iloc[0]!)
            {
                "project": "p_hetero", "seed": 0, "method": "global_conformal", "alpha": 0.20,
                "guarantee_type": "conformal_marginal_guarantee", "guarantee_scope": SCOPE_FULL_CI,
                "pct_tests_selected": 0.5, "pct_duration_saved": 0.5, "exact_budget_saving": 0.5,
                "partial_observed_budget_saving": 0.5, "duration_coverage": 1.0, "budget_saving_on_applicable": 0.5,
                "valid_selection_commits": 10, "inapplicable_commits": 0, "abstained_commits": 0,
                "inapplicable_commit_rate": 0.0, "unknown_full_ci_runtime_count": 0,
                "cmr": 0.0, "n_defective_commits": 5, "n_missed_defective_commits": 0,
                "total_test_duration": 100.0, "selected_test_duration": 50.0,
                "n_obs_pairs": 100, "n_selected_obs_pairs": 50,
            },
            {
                "project": "p_hetero", "seed": 1, "method": "global_conformal", "alpha": 0.20,
                "guarantee_type": "conformal_marginal_guarantee", "guarantee_scope": SCOPE_CONDITIONAL_STATIC,
                "pct_tests_selected": 0.5, "pct_duration_saved": 0.5, "exact_budget_saving": 0.5,
                "partial_observed_budget_saving": 0.5, "duration_coverage": 1.0, "budget_saving_on_applicable": 0.5,
                "valid_selection_commits": 10, "inapplicable_commits": 0, "abstained_commits": 0,
                "inapplicable_commit_rate": 0.0, "unknown_full_ci_runtime_count": 0,
                "cmr": 0.2, "n_defective_commits": 5, "n_missed_defective_commits": 1,
                "total_test_duration": 100.0, "selected_test_duration": 50.0,
                "n_obs_pairs": 100, "n_selected_obs_pairs": 50,
            },
        ])
        sav = build_savings_summary(raw_df)
        hetero = sav[(sav["row_type"] == "per_project") & (sav["project"] == "p_hetero")].iloc[0]
        assert hetero["guarantee_scope"] == "mixed"
        assert np.isnan(hetero["cmr"])

        macro = sav[sav["row_type"] == "macro_mean_across_projects"].iloc[0]
        assert np.isnan(macro["cmr"])
        assert macro["cmr_aggregation_scope"] == "refused_incompatible_guarantee_scopes"

        dw = sav[sav["row_type"] == "duration_weighted_overall"].iloc[0]
        assert np.isnan(dw["cmr"])
        assert dw["cmr_aggregation_scope"] == "refused_incompatible_guarantee_scopes"

        s_full = sav[(sav["row_type"] == "scope_stratified_duration_weighted") & (sav["guarantee_scope_bucket"] == "full_ci_applicable")].iloc[0]
        assert s_full["cmr"] == pytest.approx(0.0)
        assert s_full["cmr_numerator"] == pytest.approx(0.0)
        assert s_full["cmr_denominator"] == pytest.approx(15.0)

        s_cond = sav[(sav["row_type"] == "scope_stratified_duration_weighted") & (sav["guarantee_scope_bucket"] == "conditional_static_inventory_only")].iloc[0]
        assert s_cond["cmr"] == pytest.approx(0.225)
        assert s_cond["cmr_numerator"] == pytest.approx(1.0)
        assert s_cond["cmr_denominator"] == pytest.approx(4.5)
        assert s_cond["inapplicable_commits"] == pytest.approx(32.0)

        s_inapp = sav[(sav["row_type"] == "scope_stratified_duration_weighted") & (sav["guarantee_scope_bucket"] == "inapplicable")].iloc[0]
        assert np.isnan(s_inapp["cmr"])
        assert s_inapp["inapplicable_commits"] == pytest.approx(20.0)

    def test_s36_06_unavailable_threshold_never_reuses_prior_alpha_or_window(self, tmp_path: Path):
        from run_experiment import build_project_data, filter_valid_pairs, run_one, run_rolling
        from simulator import CIHistorySimulator

        proj = "s36_no_reuse"
        n_c = 80
        _setup_rtp_project(
            tmp_path,
            proj,
            job_sha_rows=[(i + 1, f"C{i}") for i in range(n_c)],
            patch_rows=[(f"C{i}", "src/main/java/App.java") for i in range(n_c)],
            run_rows=[
                (i + 1, tn, 2.0 if tn == "com.example.T0Test" else 3.0, 1 if (tn == "com.example.T0Test" and i >= 2 and i % 2 == 0) else 0, 0)
                for i in range(n_c)
                for tn in ("com.example.T0Test", "com.example.T1Test")
            ],
        )
        pom = _ROOT_POM_TMPL.format(packaging="jar", modules_xml="", build_xml="")
        tree = {
            ".travis.yml": "language: java\nscript: mvn test\n",
            "pom.xml": pom,
            "src/test/java/com/example/T0Test.java": self._java_test("com.example", "T0Test"),
            "src/test/java/com/example/T1Test.java": self._java_test("com.example", "T1Test"),
        }
        trees = {f"C{i}": tree for i in range(n_c)}
        sim = CIHistorySimulator(tmp_path, proj, source_trees=trees)
        sim.warm_static_inventory()
        df_raw = build_project_data(sim, policy="confirmed_new_fail")
        df_clean, _ = filter_valid_pairs(df_raw, include_fallback_parents=True, verbose=False)

        rows = run_one(sim, df_clean, seed=0)
        g_rows = {round(float(r["alpha"]), 2): r for r in rows if r["method"] == "global_conformal"}
        # alpha=0.15/0.20 succeed with finite threshold, while 0.05/0.10 must NEVER borrow or reuse them!
        assert np.isfinite(g_rows[0.15]["lambda"]) and np.isfinite(g_rows[0.20]["lambda"])
        for a_bad in (0.05, 0.10):
            assert np.isnan(g_rows[a_bad]["lambda"]) and np.isnan(g_rows[a_bad]["tau"])
            assert g_rows[a_bad]["selection_status"] == "unavailable_threshold"
            assert g_rows[a_bad]["threshold_available"] is False
            assert np.isnan(g_rows[a_bad]["cmr"])

        rrows = run_rolling(sim, df_clean, seed=0, n_splits=3, out_dir=tmp_path)
        for rr in rrows:
            if rr["status"] == "ok" and float(rr["alpha"]) in (0.05, 0.10):
                assert np.isnan(rr["lambda"]) and np.isnan(rr["tau"])
                assert rr["threshold_available"] is False
                assert rr["selection_status"] == "unavailable_threshold"
                assert np.isnan(rr["cmr"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
