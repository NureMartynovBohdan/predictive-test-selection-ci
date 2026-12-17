"""
src/simulator.py - CIHistorySimulator (Temporal Data Layer v3)
=============================================================
The ONLY interface between raw RTPTorrent data and all downstream
components (features, models, calibration, evaluation).

Key Architecture:
1. No module outside this one may directly read raw aggregated tables
   with labels or future durations.
2. Each record is a single *attempt* (job_id, commit_sha, parent_sha,
   test_name, passed/failed, duration, monotonic job_order).
3. Ground-truth parents extracted from bare Git repos (rtp-torrent/repo/{project})
   via `git rev-list --parents --all` (with C^1 first parent for merge commits).
4. `get_candidate_tests(commit_sha)` builds the pre-execution test inventory
   STRICTLY from information available before running CI on `commit_sha`
   (external manifest if supplied, prior CI runs with job_order < as_of_order,
   and test classes discovered in `commit_sha`'s changed files). It NEVER reads
   `self._runs_by_commit[commit_sha]`.
5. `get_decision_context` never exposes labels or actual_duration.
6. `get_test_history` returns only runs strictly before `as_of_order`.
7. `reveal_ground_truth` is called only AFTER the selector has made
   its decision (or for completed past steps during training).
8. Three-state labeling under `confirmed_new_fail`:
     - label = 1    : confirmed new regression (parent='pass' -> current='fail')
     - label = 0    : confirmed non-regression (current='pass' with non-mixed
                      parent, or parent='fail' -> current='fail')
     - label = None : ambiguous / unknown outcome ('ambiguous_current',
                      'parent_mixed', 'unknown_parent'); excluded from binary
                      training and CMR evaluation rather than coerced to 0.
9. Diagnostic fields: commit_sha, parent_sha, parent_status, current_status,
   label_status, ambiguous_outcome_same_sha (alias: mixed_outcomes_same_sha),
   parent_source ('git_parent' | 'chronological_fallback' | 'none').
10. Sensitivity analysis support:
    label_policy in ('confirmed_new_fail', 'strict_all_fail', 'any_fail').
"""

from __future__ import annotations

import json
from bisect import bisect_left
import logging
import re
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:
    from .static_inventory import (
        ALL_COMMIT_INVENTORY_STATUSES,
        BuildConfigAuditRecord,
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        COMPLETENESS_COMPLETE,
        COMPLETENESS_CONFIRMED_EMPTY,
        COMPLETENESS_EXPLICIT_MANIFEST,
        COMPLETENESS_PARTIAL,
        COMPLETENESS_UNRESOLVED,
        CandidateInventoryRecord,
        DEFAULT_FAILSAFE_INCLUDES,
        GitCommitTreeStore,
        INAPPLICABLE_SCOPES,
        MemoryCommitTreeStore,
        PluginRuleConfig,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        STATUS_EXCLUDED_BY_BUILD_CONFIG,
        STATUS_OBSERVED_HISTORICAL,
        STATUS_UNOBSERVED_CANDIDATE,
        STATUS_UNRESOLVED_INVENTORY,
        STATUS_VERIFIED_CANDIDATE,
        StaticCommitInventory,
        StaticTestInventoryBuilder,
        _matches_any_pattern,
        classify_commit_inventory_applicability,
    )
except ImportError:
    from static_inventory import (
        ALL_COMMIT_INVENTORY_STATUSES,
        BuildConfigAuditRecord,
        COMMIT_STATUS_COMPLETE,
        COMMIT_STATUS_PARTIAL,
        COMMIT_STATUS_UNRESOLVED,
        COMPLETENESS_COMPLETE,
        COMPLETENESS_CONFIRMED_EMPTY,
        COMPLETENESS_EXPLICIT_MANIFEST,
        COMPLETENESS_PARTIAL,
        COMPLETENESS_UNRESOLVED,
        CandidateInventoryRecord,
        DEFAULT_FAILSAFE_INCLUDES,
        GitCommitTreeStore,
        INAPPLICABLE_SCOPES,
        MemoryCommitTreeStore,
        PluginRuleConfig,
        SCOPE_CONDITIONAL_STATIC,
        SCOPE_FULL_CI,
        SCOPE_INAPPLICABLE_MISSING_TREE,
        SCOPE_INAPPLICABLE_UNRESOLVED,
        STATUS_EXCLUDED_BY_BUILD_CONFIG,
        STATUS_OBSERVED_HISTORICAL,
        STATUS_UNOBSERVED_CANDIDATE,
        STATUS_UNRESOLVED_INVENTORY,
        STATUS_VERIFIED_CANDIDATE,
        StaticCommitInventory,
        StaticTestInventoryBuilder,
        _matches_any_pattern,
        classify_commit_inventory_applicability,
    )

logger = logging.getLogger(__name__)

# Valid Stage 2 job->SHA reconciliation statuses
RESOLVED_MAPPING_STATUSES: FrozenSet[str] = frozenset({
    "unique_mapping",
    "resolved_from_travistorrent_non_pr",
    "resolved_from_travistorrent_pr_and_git_fetch",
    "resolved_from_ci_metadata",
})
UNRESOLVED_MAPPING_STATUSES: FrozenSet[str] = frozenset({
    "ambiguous_mapping",
    "missing_mapping",
})

# Global caches to avoid re-reading 295MB tr_all_built_commits.csv repeatedly.
# _GLOBAL_JOB_TO_SHA_CACHE is preserved for test resets (`= None`), while
# _GLOBAL_JOB_CANDIDATES_CACHE keys by resolved file path, mtime_ns, and size
# so separate temporary datasets never collide.
_GLOBAL_JOB_TO_SHA_CACHE: Optional[Dict[int, str]] = None
_GLOBAL_JOB_CANDIDATES_CACHE: Dict[Tuple[str, int, int], Dict[int, Tuple[str, ...]]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_test_class_from_path(path: str) -> Optional[str]:
    """Extract a Java test class name from a changed file path, if it looks
    like a test file (e.g. *Test.java, *Tests.java, *TestCase.java, *IT.java,
    *Spec.java, Test*.java).
    """
    norm = path.replace("\\", "/")
    if not norm.lower().endswith(".java"):
        return None
    stem = Path(norm).stem
    is_test_name = (
        stem.endswith("Test")
        or stem.endswith("Tests")
        or stem.endswith("TestCase")
        or stem.endswith("IT")
        or stem.endswith("Spec")
        or stem == "Test"
        or (stem.startswith("Test") and len(stem) > 4 and (stem[4].isupper() or stem[4] == "_"))
    )
    if not is_test_name:
        return None
    idx = norm.find("/java/")
    if idx >= 0:
        rel = norm[idx + 6:]
    else:
        rel = norm.lstrip("/")
    rel = re.sub(r"\.java$", "", rel, flags=re.I)
    return rel.replace("/", ".")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CommitCompletenessRecord:
    """Chronological timeline and evaluability completeness record per commit."""
    project: str
    phase: str
    timeline_idx: int
    commit_sha: str
    parent_sha: Optional[str]
    parent_source: str
    parent_mapping_status: str
    unresolved_due_to_parent_mapping: bool
    mapping_coverage: float
    n_confirmed_jobs: int
    n_ambiguous_jobs: int
    n_missing_jobs: int
    n_candidate_tests: int
    n_observed_tests: int
    n_unobserved_tests: int
    n_label_1: int
    n_label_0: int
    n_label_none: int
    commit_evaluation_status: str
    min_job_id: Optional[int]
    potentially_defective_raw: bool
    is_evaluable: bool
    raw_test_rows_confirmed: int = 0
    raw_test_rows_ambiguous: int = 0
    raw_failing_classes_confirmed: int = 0
    raw_failing_classes_ambiguous: int = 0
    ambiguous_job_ids: Tuple[int, ...] = ()
    confirmed_job_ids: Tuple[int, ...] = ()
    source_version: str = "stage2_2_temporal_integrity"


@dataclass
class JobMappingRecord:
    """Provenance-preserving mapping decision for a single Travis CI job."""
    project: str
    job_id: int
    reported_sha: Optional[str]
    executed_sha: Optional[str]
    first_parent_sha: Optional[str]
    second_parent_sha: Optional[str]
    mapping_status: str
    mapping_source: str
    is_pr: bool
    pull_request_number: Optional[int] = None
    build_id: Optional[int] = None
    build_job_ids: Tuple[int, ...] = ()
    candidate_shas: Tuple[str, ...] = ()
    checkout_ref: Optional[str] = None
    raw_test_rows: int = 0
    raw_failing_classes: int = 0


@dataclass
class TestRun:
    """A single test-execution attempt."""
    job_id: int
    commit_sha: str
    test_name: str
    passed: bool
    failed: bool
    duration: float
    job_order: int          # monotonic ordering proxy for time
    parent_sha: Optional[str] = None
    all_skipped: bool = False
    environment_id: Optional[str] = None
    build_id: Optional[int] = None
    reported_sha: Optional[str] = None
    executed_sha: Optional[str] = None
    mapping_status: str = "unique_mapping"
    mapping_source: str = ""


class ParentStatus(Enum):
    PASS = "pass"
    FAIL = "fail"
    MIXED = "mixed"
    UNKNOWN = "unknown"


@dataclass
class DecisionContext:
    """Information known BEFORE running tests on a commit.

    Critically, this object contains NO labels, NO ``actual_duration``,
    and NO dependency on the current commit's CI execution results.
    """
    commit_sha: str
    parent_sha: Optional[str]
    changed_files: List[str]
    n_changed_files: int
    candidate_tests: List[str]
    commit_order: int
    candidate_inventory_records: List[CandidateInventoryRecord] = field(default_factory=list)
    source_tree_available: bool = True
    commit_inventory_status: str = COMMIT_STATUS_COMPLETE
    inventory_completeness: str = COMPLETENESS_COMPLETE
    inventory_unresolved_reason: str = ""
    guarantee_scope: str = SCOPE_FULL_CI
    selection_applicability: str = "applicable"
    n_unresolved_candidates: int = 0
    n_excluded_candidates: int = 0


@dataclass
class TestResult:
    """Ground-truth outcome for one (commit, test) pair."""
    label: Optional[int]          # 1 = confirmed regression, 0 = non-regression,
                                  # None = ambiguous / unknown (excluded from binary eval)
    actual_duration: float
    current_status: str           # 'pass' | 'fail' | 'mixed'
    parent_status: str            # 'pass' | 'fail' | 'mixed' | 'unknown'
    label_status: str             # 'confirmed_new_fail' | 'no_new_fail'
                                  # | 'already_failing' | 'unknown_parent'
                                  # | 'parent_mixed' | 'ambiguous_current'
    n_pass: int
    n_fail: int
    n_attempts: int
    mixed_outcomes_same_sha: bool
    parent_sha: Optional[str] = None
    commit_sha: Optional[str] = None
    parent_source: str = "none"   # 'git_parent' | 'chronological_fallback' | 'none'
    flaky: bool = False
    actual_duration_total: float = 0.0
    attempt_count: int = 1
    environment_consistent: Optional[bool] = None
    flaky_reason: str = ""
    duration_total_known: bool = True
    duration_total_status: str = "complete"
    n_unknown_duration_attempts: int = 0
    partial_duration_sum: float = 0.0
    job_ids: Tuple[int, ...] = ()
    build_ids: Tuple[int, ...] = ()
    n_jobs: int = 1
    n_builds: int = 0
    is_matrix_build: bool = False
    cross_job_provenance: str = "single_job_single_run"
    executed_sha: Optional[str] = None
    reported_sha: Optional[str] = None
    second_parent_sha: Optional[str] = None
    mapping_status: str = "unique_mapping"
    mapping_source: str = ""
    is_pr: bool = False
    pull_request_number: Optional[int] = None
    source_version: str = "stage2_reconciled"

    @property
    def ambiguous_outcome_same_sha(self) -> bool:
        """Primary descriptive alias for mixed outcomes within the same SHA
        (without claiming proven flakiness, as OS/JDK environment metadata are absent).
        """
        return self.mixed_outcomes_same_sha

    @property
    def label_attribution(self) -> str:
        """Alias for backward compatibility."""
        return self.label_status


@dataclass
class GroundTruth:
    """Full ground-truth for a commit - available only after decision."""
    commit_sha: str
    test_results: Dict[str, TestResult]


# ---------------------------------------------------------------------------
# CIHistorySimulator
# ---------------------------------------------------------------------------

class CIHistorySimulator:
    """Temporal data layer for one RTPTorrent project.

    Parameters
    ----------
    rtp_dir : str | Path
        Root of the extracted RTPTorrent dataset.
    project : str
        Project identifier, e.g. "apache@sling".
    label_policy : str
        Labeling policy:
          - "confirmed_new_fail": three-state strict pass -> fail transition
            (ambiguous / unknown outcomes receive label=None)
          - "strict_all_fail": binary sensitivity policy (1 iff current == 'fail')
          - "any_fail": binary sensitivity policy (1 iff n_fail > 0)
    inventory_window : int
        Number of preceding commits strictly before ``as_of_order`` used to
        reconstruct the pre-execution active test suite (in addition to
        ``parent_sha`` and changed test files in the diff).
    test_inventory : dict[str, list[str]] | None
        Optional explicit pre-execution test manifest per commit_sha.
    """

    def __init__(
        self,
        rtp_dir: str | Path,
        project: str,
        label_policy: str = "confirmed_new_fail",
        inventory_window: int = 10,
        test_inventory: Optional[Dict[str, List[str]]] = None,
        travistorrent_path: Optional[str | Path] = None,
        verified_merges_path: Optional[str | Path] = None,
        ci_metadata_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
        use_external_metadata: bool = True,
        source_trees: Optional[Dict[str, Dict[str, str]]] = None,
        enable_static_inventory: bool = True,
    ) -> None:
        self.rtp_dir = Path(rtp_dir)
        self.project = project
        self.label_policy = label_policy
        self.inventory_window = max(1, int(inventory_window))
        self._use_external_metadata = bool(use_external_metadata)
        self._explicit_inventory: Dict[str, List[str]] = (
            {k: sorted(set(v)) for k, v in test_inventory.items()}
            if test_inventory is not None else {}
        )

        # --- 1. Load patches (changed files per SHA) ---
        self._patches: Dict[str, List[str]] = self._load_patches()

        # --- 2. Extract TRUE parents from bare Git repo (if available) ---
        self._git_parents_full: Dict[str, List[str]] = {}
        self._git_parents: Dict[str, Optional[str]] = self._load_git_parents()

        # --- 3. Load PR indicators, baseline build IDs, external metadata & candidates ---
        self._pr_jobs: Set[int] = self._load_pr_jobs()
        self._job_to_build: Dict[int, int] = {}
        self._build_to_jobs: Dict[int, Set[int]] = {}
        self._load_baseline_builds()

        self._tt_rows: Dict[int, Dict[str, Any]] = {}
        self._tt_conflicting_jobs: Set[int] = set()
        self._verified_merges_by_job: Dict[int, Dict[str, Any]] = {}
        self._verified_merges_by_sha: Dict[str, Dict[str, Any]] = {}
        if self._use_external_metadata:
            resolved_tt = self._resolve_travistorrent_path(travistorrent_path)
            if resolved_tt is not None:
                self._load_travistorrent_rows(resolved_tt)
            resolved_vm = self._resolve_verified_merges_path(verified_merges_path)
            if resolved_vm is not None:
                self._load_verified_merges(resolved_vm)
        if ci_metadata_overrides:
            self._ingest_ci_metadata_overrides(ci_metadata_overrides)
        self._load_project_ci_metadata_file()

        self._job_candidates: Dict[int, Tuple[str, ...]] = self._load_job_candidates()
        self._job_mappings: Dict[int, JobMappingRecord] = {}
        self._job_to_sha: Dict[int, str] = {}

        # --- 4. Reconcile jobs -> executed SHAs and load verified test runs ---
        self._runs: List[TestRun] = []
        self._load_test_runs()

        # --- 5. Build indexes ---
        self._runs_by_commit: Dict[str, List[TestRun]] = {}
        self._runs_by_test: Dict[str, List[TestRun]] = {}
        self._test_job_orders: Dict[str, List[int]] = {}
        self._commit_test_min_job: Dict[str, Dict[str, int]] = {}
        for r in self._runs:
            self._runs_by_commit.setdefault(r.commit_sha, []).append(r)
            self._runs_by_test.setdefault(r.test_name, []).append(r)
            self._test_job_orders.setdefault(r.test_name, []).append(r.job_order)
            tmap = self._commit_test_min_job.setdefault(r.commit_sha, {})
            if r.test_name not in tmap or r.job_order < tmap[r.test_name]:
                tmap[r.test_name] = r.job_order

        # --- 6. Full chronological timeline & evaluable commit subset ---
        resolved_commit_min_job: Dict[str, int] = {}
        for r in self._runs:
            if r.commit_sha not in resolved_commit_min_job or r.job_id < resolved_commit_min_job[r.commit_sha]:
                resolved_commit_min_job[r.commit_sha] = r.job_id

        # Evaluable commits = confirmed executed SHAs with patch data
        valid_resolved_shas = set(self._patches.keys()) & set(resolved_commit_min_job.keys())

        # Unresolved ambiguous CI commits with patch data (same domain as valid_resolved_shas;
        # never drop from chronological timeline boundaries, never fabricate test pairs)
        ambig_commit_min_job: Dict[str, int] = {}
        for jm in self._job_mappings.values():
            if jm.mapping_status != "ambiguous_mapping":
                continue
            cand_rep = jm.reported_sha
            if not cand_rep or cand_rep in valid_resolved_shas:
                continue
            if cand_rep not in self._patches:
                continue
            if cand_rep not in ambig_commit_min_job or jm.job_id < ambig_commit_min_job[cand_rep]:
                ambig_commit_min_job[cand_rep] = jm.job_id

        timeline_min_job: Dict[str, int] = dict(ambig_commit_min_job)
        for sha in valid_resolved_shas:
            timeline_min_job[sha] = resolved_commit_min_job[sha]

        self._evaluable_set: Set[str] = set(valid_resolved_shas)
        self._timeline_commits: List[str] = sorted(
            timeline_min_job.keys(),
            key=lambda s: (timeline_min_job[s], 0 if s in valid_resolved_shas else 1, s),
        )
        self._timeline_order: Dict[str, int] = {
            sha: idx for idx, sha in enumerate(self._timeline_commits)
        }
        self._timeline_min_job: Dict[str, int] = dict(timeline_min_job)

        # Evaluable commits preserve chronological timeline index as commit_order/commit_idx
        self._commit_list: List[str] = [
            sha for sha in self._timeline_commits if sha in self._evaluable_set
        ]
        self._evaluable_list_pos: Dict[str, int] = {
            sha: idx for idx, sha in enumerate(self._commit_list)
        }
        self._commit_order: Dict[str, int] = {
            sha: self._timeline_order[sha] for sha in self._commit_list
        }
        self._commit_min_job: Dict[str, int] = {
            sha: resolved_commit_min_job[sha] for sha in self._commit_list
        }

        # --- 7. Resolve Parent SHA & Second Parent SHA over full timeline ---
        # Prioritize true Git parent (first parent C^1 for merge commits);
        # root commits in Git (parent is None) receive parent_source='none';
        # commits absent from bare Git repo use chronological_fallback along full timeline.
        self._parent_sha: Dict[str, Optional[str]] = {}
        self._second_parent_sha: Dict[str, Optional[str]] = {}
        self._parent_source: Dict[str, str] = {}  # 'git_parent' | 'chronological_fallback' | 'none'
        for idx, sha in enumerate(self._timeline_commits):
            if sha in self._git_parents:
                git_p = self._git_parents[sha]
                self._parent_sha[sha] = git_p
                self._parent_source[sha] = "git_parent" if git_p is not None else "none"
                full_p = self._git_parents_full.get(sha, [])
                self._second_parent_sha[sha] = full_p[1] if len(full_p) >= 2 else None
            elif idx > 0:
                self._parent_sha[sha] = self._timeline_commits[idx - 1]
                self._parent_source[sha] = "chronological_fallback"
                self._second_parent_sha[sha] = None
            else:
                self._parent_sha[sha] = None
                self._parent_source[sha] = "none"
                self._second_parent_sha[sha] = None

        # Track PR heads that moved onto verified PR merges
        self._moved_pr_head_shas: Set[str] = set()
        for rec in self._job_mappings.values():
            if rec.reported_sha and rec.executed_sha and rec.reported_sha != rec.executed_sha:
                if rec.reported_sha not in self._evaluable_set:
                    self._moved_pr_head_shas.add(rec.reported_sha)

        # Commit-level mapping provenance cache (for observed and unobserved candidates)
        self._commit_mapping_info: Dict[str, Dict[str, Any]] = {}
        commit_jobs: Dict[str, List[JobMappingRecord]] = {}
        for rec in self._job_mappings.values():
            if rec.executed_sha:
                commit_jobs.setdefault(rec.executed_sha, []).append(rec)
        for sha in self._timeline_commits:
            j_recs = sorted(commit_jobs.get(sha, []), key=lambda x: x.job_id)
            if j_recs:
                statuses = list(dict.fromkeys(r.mapping_status for r in j_recs))
                sources = list(dict.fromkeys(r.mapping_source for r in j_recs if r.mapping_source))
                rep_shas = list(dict.fromkeys(r.reported_sha for r in j_recs if r.reported_sha))
                pr_nums = list(dict.fromkeys(r.pull_request_number for r in j_recs if r.pull_request_number is not None))
                p2 = self._second_parent_sha.get(sha)
                if p2 is None:
                    for rec in j_recs:
                        if rec.second_parent_sha:
                            p2 = rec.second_parent_sha
                            self._second_parent_sha[sha] = p2
                            break
                self._commit_mapping_info[sha] = {
                    "executed_sha": sha,
                    "reported_sha": ";".join(rep_shas) if rep_shas else None,
                    "second_parent_sha": p2,
                    "mapping_status": ";".join(statuses) if len(statuses) > 1 else statuses[0],
                    "mapping_source": ";".join(sources) if sources else "",
                    "is_pr": any(r.is_pr for r in j_recs),
                    "pull_request_number": pr_nums[0] if pr_nums else None,
                    "source_version": "stage2_2_temporal_integrity",
                }
            else:
                self._commit_mapping_info[sha] = {
                    "executed_sha": None,
                    "reported_sha": sha,
                    "second_parent_sha": self._second_parent_sha.get(sha),
                    "mapping_status": "ambiguous_mapping",
                    "mapping_source": "unresolved_in_timeline",
                    "is_pr": False,
                    "pull_request_number": None,
                    "source_version": "stage2_2_temporal_integrity",
                }

        # Update parent_sha in test runs
        for r in self._runs:
            r.parent_sha = self._parent_sha.get(r.commit_sha)

        # Fast O(1) pre-execution prior-history lookup: test_name -> min(job_order)
        self._first_job_order_by_test: Dict[str, int] = {}
        for r in self._runs:
            prev_min = self._first_job_order_by_test.get(r.test_name)
            if prev_min is None or r.job_order < prev_min:
                self._first_job_order_by_test[r.test_name] = r.job_order

        # Stage 3: Pre-execution Git-tree / Maven POM static inventory builder
        self._enable_static_inventory = bool(enable_static_inventory)
        self._static_tree_store: Optional[GitCommitTreeStore | MemoryCommitTreeStore] = None
        self._static_inv_builder: Optional[StaticTestInventoryBuilder] = None
        self._static_deltas_warmed = False
        if source_trees is not None:
            self._static_tree_store = MemoryCommitTreeStore(source_trees)
            self._static_inv_builder = StaticTestInventoryBuilder(self._static_tree_store)
            self._static_deltas_warmed = True
        elif self._enable_static_inventory:
            repo_dir = self.rtp_dir / "repo" / self.project
            if repo_dir.exists():
                self._static_tree_store = GitCommitTreeStore(repo_dir)
                self._static_inv_builder = StaticTestInventoryBuilder(self._static_tree_store)

        logger.info(
            "%s: %d timeline commits (%d evaluable, %d unresolved), %d test runs, %d unique tests (Git parents: %d/%d, resolved jobs: %d/%d)",
            project, len(self._timeline_commits), len(self._commit_list),
            len(self._timeline_commits) - len(self._commit_list),
            len(self._runs), len(self._runs_by_test),
            sum(1 for s in self._commit_list if self._parent_source.get(s) == "git_parent"),
            len(self._commit_list),
            sum(1 for rec in self._job_mappings.values() if rec.mapping_status in RESOLVED_MAPPING_STATUSES),
            len(self._job_mappings),
        )

    # ------------------------------------------------------ internal loaders

    def _load_git_parents(self) -> Dict[str, Optional[str]]:
        """Extract real Git parents using `git rev-list --parents --all`.

        For merge commits, the first parent in `--parents` is C^1 and second is C^2.
        """
        repo_dir = self.rtp_dir / "repo" / self.project
        parents: Dict[str, Optional[str]] = {}
        if repo_dir.exists():
            try:
                res = subprocess.run(
                    ["git", f"--git-dir={repo_dir}", "rev-list", "--parents", "--all"],
                    capture_output=True, text=True, check=True
                )
                for line in res.stdout.strip().split("\n"):
                    if not line:
                        continue
                    parts = line.split()
                    commit = parts[0]
                    p_list = parts[1:]
                    p1 = p_list[0] if p_list else None
                    parents[commit] = p1
                    self._git_parents_full[commit] = p_list
                logger.info("%s: loaded %d git parent mappings from bare repo", self.project, len(parents))
            except Exception as e:
                logger.warning("%s: could not extract git parents from bare repo: %s", self.project, e)
        return parents

    def _load_pr_jobs(self) -> Set[int]:
        """Load PR job IDs from `<project>-pr.csv` if present."""
        pr_csv = self.rtp_dir / self.project / f"{self.project}-pr.csv"
        if not pr_csv.exists():
            return set()
        try:
            df = pd.read_csv(pr_csv)
            for col in ("tr_job_id", "travisJobId", "job_id"):
                if col in df.columns:
                    return {int(x) for x in df[col].dropna().astype(int).tolist()}
        except Exception as e:
            logger.warning("%s: could not load PR CSV %s: %s", self.project, pr_csv, e)
        return set()

    def _register_build_job(self, build_id: Optional[int], job_id: int) -> None:
        if build_id is None:
            return
        self._job_to_build.setdefault(int(job_id), int(build_id))
        self._build_to_jobs.setdefault(int(build_id), set()).add(int(job_id))

    def _load_baseline_builds(self) -> None:
        """Load travisBuildId -> travisJobId mappings from baseline CSVs if present."""
        base_dir = self.rtp_dir / self.project / "baseline"
        if not base_dir.exists():
            return
        short = self.project.split("@")[-1]
        cand_files: List[Path] = []
        untreated = base_dir / f"{short}@untreated.csv"
        if untreated.exists():
            cand_files.append(untreated)
        else:
            cand_files.extend(sorted(base_dir.glob("*.csv")))
        for fp in cand_files:
            try:
                cols = set(pd.read_csv(fp, nrows=0).columns)
                if not {"travisBuildId", "travisJobId"}.issubset(cols):
                    continue
                df = pd.read_csv(
                    fp, usecols=["travisBuildId", "travisJobId"]
                ).dropna().drop_duplicates()
                for bid, jid in zip(df["travisBuildId"].astype(int), df["travisJobId"].astype(int)):
                    self._register_build_job(int(bid), int(jid))
                break
            except Exception as e:
                logger.warning("%s: could not load baseline build IDs from %s: %s", self.project, fp, e)

    def _resolve_travistorrent_path(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit is not None:
            s = str(explicit).strip()
            if not s:
                return None
            p = Path(s)
            return p if p.exists() else None
        candidates = [
            self.rtp_dir.parent / "external" / "travistorrent_4proj_extract.csv",
            self.rtp_dir / "external" / "travistorrent_4proj_extract.csv",
            self.rtp_dir.parent / "external" / "final-2017-01-25.csv",
            self.rtp_dir / "external" / "final-2017-01-25.csv",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _resolve_verified_merges_path(self, explicit: Optional[str | Path]) -> Optional[Path]:
        if explicit is not None:
            s = str(explicit).strip()
            if not s:
                return None
            p = Path(s)
            return p if p.exists() else None
        candidates = [
            self.rtp_dir.parent / "external" / "verified_git_merges.json",
            self.rtp_dir / "external" / "verified_git_merges.json",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    @staticmethod
    def _clean_opt_str(val: Any) -> Optional[str]:
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        s = str(val).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return None
        return s

    @staticmethod
    def _clean_opt_int(val: Any) -> Optional[int]:
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
            f = float(val)
            if np.isfinite(f):
                return int(f)
        except Exception:
            pass
        return None

    @staticmethod
    def _parse_bool(val: Any) -> bool:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        s = CIHistorySimulator._clean_opt_str(val)
        if s is None:
            return False
        return s.lower() in {"true", "1", "t", "yes"}

    @staticmethod
    def _parse_tr_jobs(val: Any) -> Tuple[int, ...]:
        s = CIHistorySimulator._clean_opt_str(val)
        if not s:
            return ()
        return tuple(int(x) for x in re.findall(r"\d+", s))

    def _load_travistorrent_rows(self, tt_path: Path) -> None:
        """Load TravisTorrent metadata rows matching this project only."""
        want_cols = {
            "tr_job_id", "gh_project_name", "tr_build_id", "gh_is_pr",
            "gh_pull_req_num", "tr_original_commit", "tr_virtual_merged_into",
            "git_trigger_commit", "tr_jobs",
        }
        try:
            header = list(pd.read_csv(tt_path, nrows=0).columns)
        except Exception as e:
            logger.warning("%s: could not read TravisTorrent header %s: %s", self.project, tt_path, e)
            return
        usecols = [c for c in header if c in want_cols]
        if "tr_job_id" not in usecols or "tr_original_commit" not in usecols:
            return
        valid_proj_names = {self.project, self.project.replace("@", "/")}
        file_size = tt_path.stat().st_size
        chunksize = 200_000 if file_size > 50_000_000 else None

        def _process_chunk(chunk: pd.DataFrame) -> None:
            if "gh_project_name" in chunk.columns:
                chunk = chunk[chunk["gh_project_name"].isin(valid_proj_names)]
            if len(chunk) == 0:
                return
            for row in chunk.to_dict(orient="records"):
                jid = self._clean_opt_int(row.get("tr_job_id"))
                if jid is None:
                    continue
                orig = self._clean_opt_str(row.get("tr_original_commit"))
                bid = self._clean_opt_int(row.get("tr_build_id"))
                sibs = self._parse_tr_jobs(row.get("tr_jobs"))
                if bid is not None:
                    self._register_build_job(bid, jid)
                    for sj in sibs:
                        self._register_build_job(bid, sj)
                if jid in self._tt_rows:
                    prev_orig = self._tt_rows[jid].get("tr_original_commit")
                    if prev_orig != orig:
                        self._tt_conflicting_jobs.add(jid)
                    continue
                self._tt_rows[jid] = {
                    "tr_job_id": jid,
                    "tr_build_id": bid,
                    "gh_is_pr": self._parse_bool(row.get("gh_is_pr")),
                    "gh_pull_req_num": self._clean_opt_int(row.get("gh_pull_req_num")),
                    "tr_original_commit": orig,
                    "tr_virtual_merged_into": self._clean_opt_str(row.get("tr_virtual_merged_into")),
                    "git_trigger_commit": self._clean_opt_str(row.get("git_trigger_commit")),
                    "tr_jobs": sibs,
                }

        try:
            if chunksize is None:
                _process_chunk(pd.read_csv(tt_path, usecols=usecols, low_memory=False))
            else:
                for ch in pd.read_csv(tt_path, usecols=usecols, chunksize=chunksize, low_memory=False):
                    _process_chunk(ch)
        except Exception as e:
            logger.warning("%s: failed reading TravisTorrent file %s: %s", self.project, tt_path, e)

    def _register_verified_merge_entry(self, sha: str, info: Dict[str, Any]) -> None:
        parents = [str(p) for p in info.get("parents", []) if p]
        changed_files = [str(f) for f in info.get("changed_files", []) if f]
        job_ids_raw = info.get("job_ids")
        if job_ids_raw is None and info.get("job_id") is not None:
            job_ids_raw = [info.get("job_id")]
        job_ids = [int(j) for j in (job_ids_raw or []) if j is not None]
        rec = {
            "executed_sha": sha,
            "parents": parents,
            "changed_files": changed_files,
            "pr_number": self._clean_opt_int(info.get("pr_number")),
            "head_sha": self._clean_opt_str(info.get("head_sha")),
            "source": str(info.get("source") or "verified_git_merge"),
            "is_pr": bool(info.get("is_pr", True)),
            "checkout_ref": self._clean_opt_str(info.get("checkout_ref")),
        }
        self._verified_merges_by_sha[sha] = rec
        for jid in job_ids:
            self._verified_merges_by_job[jid] = rec

    def _load_verified_merges(self, vm_path: Path) -> None:
        try:
            raw = json.loads(vm_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("%s: could not load verified merges JSON %s: %s", self.project, vm_path, e)
            return
        proj_map = raw.get(self.project) or raw.get(self.project.replace("@", "/"))
        if not isinstance(proj_map, dict):
            return
        for sha, info in proj_map.items():
            if isinstance(info, dict):
                self._register_verified_merge_entry(str(sha), info)

    def _ingest_ci_metadata_overrides(self, overrides: Dict[int, Dict[str, Any]]) -> None:
        for jid_raw, info in overrides.items():
            jid = int(jid_raw)
            sha = self._clean_opt_str(info.get("executed_sha") or info.get("sha") or info.get("merge_sha"))
            if sha is None:
                continue
            entry = dict(info)
            entry["job_ids"] = [jid]
            self._register_verified_merge_entry(sha, entry)

    def _load_project_ci_metadata_file(self) -> None:
        meta_json = self.rtp_dir / self.project / f"{self.project}-ci-metadata.json"
        if not meta_json.exists():
            return
        try:
            raw = json.loads(meta_json.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                overrides: Dict[int, Dict[str, Any]] = {}
                for k, v in raw.items():
                    if isinstance(v, dict):
                        jid = self._clean_opt_int(k)
                        if jid is not None:
                            overrides[jid] = v
                if overrides:
                    self._ingest_ci_metadata_overrides(overrides)
        except Exception as e:
            logger.warning("%s: could not load %s: %s", self.project, meta_json, e)

    def _inject_verified_merge_git_and_patch(self, sha: str, parents: List[str], changed_files: List[str]) -> None:
        if parents and sha not in self._git_parents_full:
            self._git_parents_full[sha] = list(parents)
            self._git_parents[sha] = parents[0]
        elif parents and sha in self._git_parents_full and not self._git_parents_full[sha]:
            self._git_parents_full[sha] = list(parents)
            self._git_parents[sha] = parents[0]
        if changed_files and sha not in self._patches:
            self._patches[sha] = list(changed_files)

    def _load_job_candidates(self) -> Dict[int, Tuple[str, ...]]:
        """Load ALL candidate SHAs per tr_job_id (preserving order, NEVER drop_duplicates keep='first')."""
        global _GLOBAL_JOB_TO_SHA_CACHE
        if _GLOBAL_JOB_TO_SHA_CACHE is None:
            _GLOBAL_JOB_CANDIDATES_CACHE.clear()

        csv_path = self.rtp_dir / "tr_all_built_commits.csv"
        if not csv_path.exists():
            return {}
        st = csv_path.stat()
        cache_key = (str(csv_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        if cache_key in _GLOBAL_JOB_CANDIDATES_CACHE:
            return _GLOBAL_JOB_CANDIDATES_CACHE[cache_key]

        preview = pd.read_csv(csv_path, nrows=2)
        cols = list(preview.columns)
        sha_col = "tr_original_commit" if "tr_original_commit" in cols else "git_commit_id"

        df = pd.read_csv(
            csv_path,
            usecols=["tr_job_id", sha_col],
            dtype={"tr_job_id": "int64", sha_col: "str"},
        )
        df = df.dropna(subset=[sha_col])
        df[sha_col] = df[sha_col].str.strip()
        df = df[df[sha_col] != ""]
        df = df.drop_duplicates(subset=["tr_job_id", sha_col], keep="first")

        buckets: Dict[int, List[str]] = {}
        for jid, sha in zip(df["tr_job_id"].tolist(), df[sha_col].tolist()):
            buckets.setdefault(int(jid), []).append(str(sha))
        candidates = {jid: tuple(shas) for jid, shas in buckets.items()}
        _GLOBAL_JOB_CANDIDATES_CACHE[cache_key] = candidates
        # Non-None sentinel so subsequent calls preserve cache unless test resets _GLOBAL_JOB_TO_SHA_CACHE = None
        _GLOBAL_JOB_TO_SHA_CACHE = {
            jid: shas[0] for jid, shas in candidates.items() if len(shas) == 1
        }
        return candidates

    def _load_job_to_sha(self) -> Dict[int, str]:
        """Compatibility helper: return ONLY proven/unique resolved job->SHA mappings."""
        return dict(self._job_to_sha)

    def _reconcile_job_mappings(
        self,
        raw_job_stats: Dict[int, Tuple[int, int]],
    ) -> Dict[int, str]:
        """Reconcile every raw job_id in `<project>.csv` deterministically without silent keep='first'."""
        has_local_git = len(self._git_parents_full) > 0
        resolved_map: Dict[int, str] = {}

        for jid in sorted(raw_job_stats.keys()):
            raw_rows, raw_fail_rows = raw_job_stats[jid]
            candidates = self._job_candidates.get(jid, ())
            reported_sha = candidates[0] if candidates else None
            in_pr_csv = jid in self._pr_jobs
            tt_row = self._tt_rows.get(jid)
            tt_conflict = jid in self._tt_conflicting_jobs
            ci_ovr = self._verified_merges_by_job.get(jid)

            tt_is_pr = bool(tt_row and tt_row.get("gh_is_pr"))
            tt_pr_num = tt_row.get("gh_pull_req_num") if tt_row else None
            tt_orig = tt_row.get("tr_original_commit") if tt_row else None
            tt_vmi = tt_row.get("tr_virtual_merged_into") if tt_row else None
            tt_trig = tt_row.get("git_trigger_commit") if tt_row else None
            bid = self._job_to_build.get(jid) or (tt_row.get("tr_build_id") if tt_row else None)
            sibs = tuple(sorted(self._build_to_jobs.get(bid, ()))) if bid is not None else (
                tuple(sorted(tt_row.get("tr_jobs", ()))) if tt_row else ()
            )

            executed_sha: Optional[str] = None
            p1: Optional[str] = None
            p2: Optional[str] = None
            status: str = "missing_mapping"
            source: str = "not_in_tr_all_built_commits"
            is_pr: bool = bool(in_pr_csv or tt_is_pr or (ci_ovr is not None and ci_ovr.get("is_pr", False)))
            pr_num: Optional[int] = tt_pr_num if tt_pr_num is not None else (ci_ovr.get("pr_number") if ci_ovr else None)
            checkout_ref: Optional[str] = ci_ovr.get("checkout_ref") if ci_ovr else None
            if is_pr and checkout_ref is None and pr_num is not None:
                checkout_ref = f"refs/pull/{pr_num}/merge"

            # --- Rule 1: TravisTorrent PR job ---
            if tt_row is not None and tt_is_pr:
                vm = (ci_ovr if (ci_ovr and (tt_orig is None or ci_ovr["executed_sha"] == tt_orig)) else None)
                if vm is None and tt_orig is not None:
                    vm = self._verified_merges_by_sha.get(tt_orig)

                verified_parents: Optional[List[str]] = None
                verified_files: Optional[List[str]] = None
                if tt_orig is not None and not tt_conflict:
                    if vm is not None:
                        vp = list(vm.get("parents", []))
                        vf = list(vm.get("changed_files", []))
                        # Verify against TT merge parent / trigger commit if present
                        vmi_ok = (tt_vmi is None) or (len(vp) >= 1 and vp[0] == tt_vmi)
                        trig_ok = (tt_trig is None) or (len(vp) >= 2 and vp[1] == tt_trig)
                        if len(vp) >= 2 and vmi_ok and trig_ok and (vf or tt_orig in self._patches):
                            verified_parents = vp
                            verified_files = vf
                    elif tt_orig in self._git_parents_full and tt_orig in self._patches:
                        vp = list(self._git_parents_full[tt_orig])
                        vmi_ok = (tt_vmi is None) or (len(vp) >= 1 and vp[0] == tt_vmi)
                        trig_ok = (tt_trig is None) or (len(vp) >= 2 and vp[1] == tt_trig)
                        if len(vp) >= 2 and vmi_ok and trig_ok:
                            verified_parents = vp
                            verified_files = list(self._patches[tt_orig])

                if tt_orig is not None and verified_parents is not None:
                    self._inject_verified_merge_git_and_patch(tt_orig, verified_parents, verified_files or [])
                    executed_sha = tt_orig
                    p1 = verified_parents[0] if len(verified_parents) >= 1 else None
                    p2 = verified_parents[1] if len(verified_parents) >= 2 else None
                    status = "resolved_from_travistorrent_pr_and_git_fetch"
                    source = vm["source"] if vm is not None else "final-2017-01-25.csv+local_git"
                    is_pr = True
                else:
                    status = "ambiguous_mapping"
                    source = "travistorrent_pr_unverified_merge"
                    is_pr = True

            # --- Rule 2: Explicit CI / Git PR metadata override (e.g. Wicket PR #489) ---
            elif ci_ovr is not None:
                cand_orig = ci_ovr["executed_sha"]
                vp = list(ci_ovr.get("parents", []))
                vf = list(ci_ovr.get("changed_files", []))
                # Cross-check against local bare repo if commit already exists locally
                local_vp = self._git_parents_full.get(cand_orig)
                parents_match = (local_vp is None) or (not vp) or (local_vp == vp)
                if parents_match:
                    self._inject_verified_merge_git_and_patch(cand_orig, vp, vf)
                    eff_parents = local_vp if local_vp is not None else vp
                    executed_sha = cand_orig
                    p1 = eff_parents[0] if len(eff_parents) >= 1 else None
                    p2 = eff_parents[1] if len(eff_parents) >= 2 else None
                    status = "resolved_from_ci_metadata"
                    source = str(ci_ovr.get("source") or "ci_metadata")
                    is_pr = bool(in_pr_csv or ci_ovr.get("is_pr", True))
                    checkout_ref = checkout_ref or (f"refs/pull/{pr_num}/merge" if pr_num is not None else None)
                else:
                    status = "ambiguous_mapping"
                    source = "ci_metadata_parent_mismatch"

            # --- Rule 3: Unresolved PR job marked in `<project>-pr.csv` ---
            elif in_pr_csv:
                status = "ambiguous_mapping"
                if len(candidates) > 1:
                    source = "tr_all_built_commits_pr_and_multi_sha_without_checkout"
                elif len(candidates) == 1:
                    source = "tr_all_built_commits_pr_without_checkout_sha"
                else:
                    source = "pr_csv_without_built_commit"
                is_pr = True
                checkout_ref = checkout_ref or "refs/pull/*/merge_unverified"

            # --- Rule 4: Non-PR single candidate in `tr_all_built_commits.csv` ---
            elif len(candidates) == 1:
                cand_sha = candidates[0]
                if tt_row is not None and not tt_conflict and tt_orig is not None:
                    if tt_orig == cand_sha:
                        executed_sha = cand_sha
                        status = "unique_mapping"
                        source = "tr_all_built_commits+final-2017-01-25.csv"
                        checkout_ref = cand_sha
                    else:
                        status = "ambiguous_mapping"
                        source = "tr_all_built_commits_conflict_travistorrent"
                elif tt_conflict:
                    status = "ambiguous_mapping"
                    source = "travistorrent_conflicting_commit"
                else:
                    executed_sha = cand_sha
                    status = "unique_mapping"
                    source = "tr_all_built_commits_unique_non_pr"
                    checkout_ref = cand_sha

            # --- Rule 5: Non-PR multi-SHA ambiguous in `tr_all_built_commits.csv` ---
            elif len(candidates) > 1:
                if tt_row is not None and not tt_conflict and tt_orig is not None and not tt_is_pr:
                    git_verified = (tt_orig in self._git_parents_full) if has_local_git else (tt_orig in candidates or tt_orig in self._patches)
                    if git_verified:
                        executed_sha = tt_orig
                        status = "resolved_from_travistorrent_non_pr"
                        source = "final-2017-01-25.csv+local_git_verified"
                        checkout_ref = tt_orig
                    else:
                        status = "ambiguous_mapping"
                        source = "travistorrent_non_pr_not_in_git"
                else:
                    status = "ambiguous_mapping"
                    source = "tr_all_built_commits_multi_sha_without_checkout_log"
                    checkout_ref = "unknown_multi_sha_checkout_ref"

            # --- Rule 6: Job absent from `tr_all_built_commits.csv` ---
            else:
                if tt_row is not None and not tt_conflict and tt_orig is not None and not tt_is_pr:
                    git_verified = (tt_orig in self._git_parents_full) if has_local_git else (tt_orig in self._patches)
                    if git_verified:
                        executed_sha = tt_orig
                        status = "resolved_from_travistorrent_non_pr"
                        source = "final-2017-01-25.csv+local_git_verified"
                        checkout_ref = tt_orig
                    else:
                        status = "missing_mapping"
                        source = "travistorrent_commit_not_in_git"
                else:
                    status = "missing_mapping"
                    source = "not_in_tr_all_built_commits"

            if executed_sha is not None and p1 is None and executed_sha in self._git_parents_full:
                gp = self._git_parents_full[executed_sha]
                p1 = gp[0] if len(gp) >= 1 else None
                p2 = gp[1] if len(gp) >= 2 else None

            if status in RESOLVED_MAPPING_STATUSES and executed_sha is not None:
                resolved_map[jid] = executed_sha

            self._job_mappings[jid] = JobMappingRecord(
                project=self.project,
                job_id=jid,
                reported_sha=reported_sha,
                executed_sha=executed_sha,
                first_parent_sha=p1,
                second_parent_sha=p2,
                mapping_status=status,
                mapping_source=source,
                is_pr=is_pr,
                pull_request_number=pr_num,
                build_id=bid,
                build_job_ids=sibs,
                candidate_shas=candidates,
                checkout_ref=checkout_ref,
                raw_test_rows=raw_rows,
                raw_failing_classes=raw_fail_rows,
            )

        return resolved_map

    def _load_test_runs(self) -> None:
        """Load raw per-attempt test records, reconciling jobs -> verified SHAs first."""
        proj_dir = self.rtp_dir / self.project
        main_csv = proj_dir / f"{self.project}.csv"
        if not main_csv.exists():
            raise FileNotFoundError(f"Test-run CSV not found: {main_csv}")

        avail_cols = set(pd.read_csv(main_csv, nrows=0).columns)
        usecols = ["travisJobId", "testName", "duration", "failures", "errors"]
        dtype_map = {
            "travisJobId": "int64",
            "duration": "float64",
            "failures": "int64",
            "errors": "int64",
        }
        has_skip_cols = {"count", "skipped"}.issubset(avail_cols)
        if has_skip_cols:
            usecols.extend(["count", "skipped"])
            dtype_map["count"] = "float64"
            dtype_map["skipped"] = "float64"

        build_col: Optional[str] = None
        for cand_b in ("travisBuildId", "buildId", "build_id", "tr_build_id"):
            if cand_b in avail_cols:
                build_col = cand_b
                usecols.append(cand_b)
                break

        env_col: Optional[str] = None
        for cand_env in ("environment_id", "environment", "env", "jdk", "os"):
            if cand_env in avail_cols:
                env_col = cand_env
                usecols.append(cand_env)
                break

        df = pd.read_csv(main_csv, usecols=usecols, dtype=dtype_map)
        if build_col is not None:
            b_pairs = df[["travisJobId", build_col]].dropna().drop_duplicates()
            for jid_raw, bid_raw in zip(b_pairs["travisJobId"].tolist(), b_pairs[build_col].tolist()):
                self._register_build_job(int(float(bid_raw)), int(jid_raw))

        df["failed_flag"] = (df["failures"] + df["errors"]) > 0
        # Vectorized raw per-job summary before dropping unresolved jobs
        df["_fail_int"] = df["failed_flag"].astype("int64")
        job_agg = df.groupby("travisJobId", sort=False)["_fail_int"].agg(["count", "sum"])
        raw_job_stats: Dict[int, Tuple[int, int]] = {
            int(jid): (int(cnt), int(fsum))
            for jid, cnt, fsum in zip(job_agg.index.tolist(), job_agg["count"].tolist(), job_agg["sum"].tolist())
        }

        self._job_to_sha = self._reconcile_job_mappings(raw_job_stats)

        df["commit_sha"] = df["travisJobId"].map(self._job_to_sha)
        df = df.dropna(subset=["commit_sha"])
        if len(df) == 0:
            self._runs = []
            return

        if has_skip_cols:
            cnt = df["count"].fillna(0)
            skp = df["skipped"].fillna(0)
            df["all_skipped_flag"] = ((cnt == 0) | (skp >= cnt)) & (~df["failed_flag"])
        else:
            df["all_skipped_flag"] = False

        for row in df.itertuples(index=False):
            jid = int(row.travisJobId)
            jm = self._job_mappings[jid]
            failed = bool(row.failed_flag)
            all_skipped = bool(row.all_skipped_flag)
            raw_dur = getattr(row, "duration", np.nan)
            if pd.isna(raw_dur):
                dur = float("nan")
            else:
                dur_f = float(raw_dur)
                dur = dur_f if (np.isfinite(dur_f) and dur_f >= 0.0) else float("nan")
            env_val: Optional[str] = None
            if env_col is not None:
                raw_env = getattr(row, env_col, None)
                if raw_env is not None and not pd.isna(raw_env):
                    s_env = str(raw_env).strip()
                    if s_env and s_env.lower() not in {"nan", "none"}:
                        env_val = s_env
            self._runs.append(TestRun(
                job_id=jid,
                commit_sha=str(row.commit_sha),
                test_name=str(row.testName),
                passed=(not failed) and (not all_skipped),
                failed=failed,
                duration=dur,
                job_order=jid,
                all_skipped=all_skipped,
                environment_id=env_val,
                build_id=jm.build_id,
                reported_sha=jm.reported_sha,
                executed_sha=jm.executed_sha,
                mapping_status=jm.mapping_status,
                mapping_source=jm.mapping_source,
            ))

        self._runs.sort(key=lambda r: r.job_order)

    def _load_patches(self) -> Dict[str, List[str]]:
        """Load changed-file manifest per SHA."""
        proj_dir = self.rtp_dir / self.project
        patches_csv = proj_dir / f"{self.project}-patches.csv"
        if not patches_csv.exists():
            logger.warning("%s: patches CSV not found", self.project)
            return {}
        df = pd.read_csv(patches_csv, usecols=["sha", "name"])
        df = df.dropna(subset=["sha", "name"])
        return df.groupby("sha")["name"].apply(list).to_dict()

    # --------------------------------------------------- internal validation

    def _validate_no_future_leak(
        self,
        test_name: str,
        as_of_order: int,
        returned_runs: List[TestRun],
    ) -> None:
        """Assert that no returned run has job_order >= as_of_order."""
        for r in returned_runs:
            assert r.job_order < as_of_order, (
                f"Future leak: test={test_name}, run job_order={r.job_order} "
                f">= as_of_order={as_of_order}"
            )

    # ---------------------------------------------------------- public API

    def iter_decision_points(self) -> Iterator[str]:
        """Yield commit SHAs in chronological order."""
        yield from self._commit_list

    def _has_prior_history(self, test_name: str, as_of_order: int) -> bool:
        """Return True iff test_name has at least one run strictly before as_of_order."""
        if test_name in self._first_job_order_by_test:
            return self._first_job_order_by_test[test_name] < as_of_order
        if "::" in test_name:
            fqcn = test_name.split("::", 1)[1]
            return self._first_job_order_by_test.get(fqcn, 10**18) < as_of_order
        return False

    def _resolve_commit_as_of_order(self, commit_sha: str) -> Tuple[int, int]:
        """Return (as_of_order, commit_order) strictly from pre-execution commit index."""
        if commit_sha in self._commit_min_job:
            return self._commit_min_job[commit_sha], self._commit_order[commit_sha]
        if commit_sha in self._timeline_min_job:
            return self._timeline_min_job[commit_sha], self._timeline_order[commit_sha]
        if self._static_tree_store is not None and self._static_tree_store.has_commit(commit_sha):
            next_job = (max(self._timeline_min_job.values()) + 1) if self._timeline_min_job else 1
            return next_job, len(self._timeline_commits)
        raise KeyError(f"Unknown commit: {commit_sha}")

    def warm_static_inventory(self, commits: Optional[Sequence[str]] = None) -> None:
        """Pre-warm Git commit tree deltas cleanly in batch."""
        if self._static_tree_store is None or self._static_deltas_warmed:
            return
        if isinstance(self._static_tree_store, GitCommitTreeStore):
            target_shas = list(commits) if commits is not None else list(self._timeline_commits)
            self._static_tree_store.warm_deltas(target_shas, self._parent_sha)
        self._static_deltas_warmed = True

    def get_static_inventory(self, commit_sha: str) -> Optional[StaticCommitInventory]:
        """Return raw static Git-tree + POM inventory for commit_sha (pre-execution)."""
        if self._static_inv_builder is None or self._static_tree_store is None:
            return None
        if isinstance(self._static_tree_store, GitCommitTreeStore) and not self._static_deltas_warmed:
            self.warm_static_inventory()
        if not self._static_tree_store.has_commit(commit_sha):
            return self._static_inv_builder.build_missing_tree_inventory(commit_sha)
        changed = self._patches.get(commit_sha, [])
        return self._static_inv_builder.build_static_inventory(commit_sha, changed_files=changed)

    def get_detailed_candidate_inventory(self, commit_sha: str) -> List[CandidateInventoryRecord]:
        """Build full pre-execution candidate inventory preserving module & class identity.

        Sources in priority order:
        1. Explicit per-SHA ``test_inventory[commit_sha]`` if supplied at init.
        2. Static Git-tree + Maven POM + JVM AST inventory for ``commit_sha``
           (strictly pre-execution; overlayed ONLY with history ``< as_of_order``).
        3. Legacy fallback (``parent_sha`` + last ``inventory_window`` prior commits
           + changed test files) ONLY when no static source tree exists for
           ``commit_sha``.
        """
        as_of_order, _ = self._resolve_commit_as_of_order(commit_sha)
        static_inv = self.get_static_inventory(commit_sha)

        if commit_sha in self._explicit_inventory:
            records: List[CandidateInventoryRecord] = []
            for raw_item in self._explicit_inventory[commit_sha]:
                if "::" in raw_item:
                    mod_hint, fqcn = raw_item.split("::", 1)
                else:
                    mod_hint, fqcn = ".", raw_item
                cid = raw_item if "::" in raw_item else f"{mod_hint}::{fqcn}"
                matched_rec: Optional[CandidateInventoryRecord] = None
                if static_inv is not None:
                    if cid in static_inv.candidate_id_to_record:
                        matched_rec = static_inv.candidate_id_to_record[cid]
                    elif fqcn in static_inv.fqcn_to_records:
                        matched_rec = static_inv.fqcn_to_records[fqcn][0]
                has_hist = self._has_prior_history(fqcn, as_of_order)
                inv_stat = STATUS_OBSERVED_HISTORICAL if has_hist else STATUS_UNOBSERVED_CANDIDATE
                if matched_rec is not None:
                    records.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=matched_rec.module if "::" not in raw_item else mod_hint,
                        fqcn=fqcn,
                        short_name=matched_rec.short_name,
                        candidate_id=matched_rec.candidate_id if "::" not in raw_item else cid,
                        source_path=matched_rec.source_path,
                        test_framework=matched_rec.test_framework,
                        plugin_scope=f"explicit_inventory+{matched_rec.plugin_scope}",
                        static_status=matched_rec.static_status,
                        inventory_status=inv_stat,
                        included_in_inventory=True,
                        exclusion_reason="",
                        uncertainty_reason=matched_rec.uncertainty_reason,
                        changed_in_commit=matched_rec.changed_in_commit,
                        has_prior_history=has_hist,
                        categories=matched_rec.categories,
                    ))
                else:
                    records.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=mod_hint,
                        fqcn=fqcn,
                        short_name=fqcn.split(".")[-1],
                        candidate_id=cid,
                        source_path="",
                        test_framework="unknown",
                        plugin_scope="explicit_inventory",
                        static_status=STATUS_VERIFIED_CANDIDATE,
                        inventory_status=inv_stat,
                        included_in_inventory=True,
                        exclusion_reason="",
                        uncertainty_reason="",
                        changed_in_commit=False,
                        has_prior_history=has_hist,
                    ))
            return records

        if static_inv is not None:
            records = []
            for rec in static_inv.included_records:
                has_hist = self._has_prior_history(rec.fqcn, as_of_order)
                inv_stat = STATUS_OBSERVED_HISTORICAL if has_hist else STATUS_UNOBSERVED_CANDIDATE
                records.append(CandidateInventoryRecord(
                    commit_sha=commit_sha,
                    module=rec.module,
                    fqcn=rec.fqcn,
                    short_name=rec.short_name,
                    candidate_id=rec.candidate_id,
                    source_path=rec.source_path,
                    test_framework=rec.test_framework,
                    plugin_scope=rec.plugin_scope,
                    static_status=rec.static_status,
                    inventory_status=inv_stat,
                    included_in_inventory=True,
                    exclusion_reason="",
                    uncertainty_reason=rec.uncertainty_reason,
                    changed_in_commit=rec.changed_in_commit,
                    has_prior_history=has_hist,
                    categories=rec.categories,
                ))
            return records

        # Legacy synthetic fallback (when no bare repo or source_trees exists)
        pos = self._evaluable_list_pos.get(commit_sha)
        candidates: Set[str] = set()
        if pos is not None:
            prior_shas: List[str] = list(
                self._commit_list[max(0, pos - self.inventory_window):pos]
            )
            parent_sha = self._parent_sha.get(commit_sha)
            if parent_sha is not None and parent_sha != commit_sha and parent_sha not in prior_shas:
                prior_shas.append(parent_sha)
            for p_sha in prior_shas:
                tmap = self._commit_test_min_job.get(p_sha)
                if not tmap:
                    continue
                for t_name, min_ord in tmap.items():
                    if min_ord < as_of_order:
                        candidates.add(t_name)

        changed_fqcns: Set[str] = set()
        for fpath in self._patches.get(commit_sha, []):
            cls_name = _extract_test_class_from_path(fpath)
            if cls_name:
                candidates.add(cls_name)
                changed_fqcns.add(cls_name)

        legacy_records: List[CandidateInventoryRecord] = []
        for fqcn in sorted(candidates):
            has_hist = self._has_prior_history(fqcn, as_of_order)
            inv_stat = STATUS_OBSERVED_HISTORICAL if has_hist else STATUS_UNOBSERVED_CANDIDATE
            legacy_records.append(CandidateInventoryRecord(
                commit_sha=commit_sha,
                module=".",
                fqcn=fqcn,
                short_name=fqcn.split(".")[-1],
                candidate_id=f".::{fqcn}",
                source_path="",
                test_framework="unknown",
                plugin_scope="legacy_window_and_patch",
                static_status=STATUS_VERIFIED_CANDIDATE,
                inventory_status=inv_stat,
                included_in_inventory=True,
                exclusion_reason="",
                uncertainty_reason="no_source_tree_legacy_fallback",
                changed_in_commit=(fqcn in changed_fqcns),
                has_prior_history=has_hist,
            ))
        return legacy_records

    @staticmethod
    def _matches_external_deps_rule(fqcn: str, rule: PluginRuleConfig) -> bool:
        """Check whether an absent FQCN matches an active external ``dependenciesToScan`` rule."""
        has_unres_incl = any(u.startswith("unresolved_include:") for u in rule.uncertainty_reasons)
        for ext in (".java", ".scala", ".groovy"):
            rel_p = fqcn.replace(".", "/") + ext
            if rule.excludes and _matches_any_pattern(rel_p, rule.excludes):
                continue
            if rule.includes:
                if _matches_any_pattern(rel_p, rule.includes):
                    return True
            elif has_unres_incl:
                return True
            elif _matches_any_pattern(rel_p, DEFAULT_FAILSAFE_INCLUDES):
                return True
        return False

    def get_full_inventory_diagnostics(self, commit_sha: str) -> StaticCommitInventory:
        """Return included, excluded, and unresolved inventory records (including
        historically observed tests absent/deleted in ``commit_sha``).
        """
        as_of_order, _ = self._resolve_commit_as_of_order(commit_sha)
        included = self.get_detailed_candidate_inventory(commit_sha)
        static_inv = self.get_static_inventory(commit_sha)
        excluded = list(static_inv.excluded_records) if static_inv is not None else []
        unresolved = list(static_inv.unresolved_records) if static_inv is not None else []

        if static_inv is not None:
            seen_static_fqcns = set(static_inv.fqcn_to_records.keys())
            pos = self._evaluable_list_pos.get(commit_sha)
            recent_hist: Set[str] = set()
            if pos is not None:
                prior_shas = list(self._commit_list[max(0, pos - self.inventory_window):pos])
                p_sha = self._parent_sha.get(commit_sha)
                if p_sha is not None and p_sha != commit_sha and p_sha not in prior_shas:
                    prior_shas.append(p_sha)
                for prev_sha in prior_shas:
                    tmap = self._commit_test_min_job.get(prev_sha, {})
                    for t_name, min_ord in tmap.items():
                        if min_ord < as_of_order:
                            recent_hist.add(t_name)

            ext_rules = static_inv.external_deps_rules
            commit_unres_all = (static_inv.commit_inventory_status == COMMIT_STATUS_UNRESOLVED)

            for tname in sorted(recent_hist - seen_static_fqcns):
                if not static_inv.source_tree_available:
                    unresolved.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=".",
                        fqcn=tname,
                        short_name=tname.split(".")[-1],
                        candidate_id=f".::{tname}",
                        source_path="",
                        test_framework="unknown",
                        plugin_scope="unresolved_no_source_tree",
                        static_status=STATUS_UNRESOLVED_INVENTORY,
                        inventory_status=STATUS_UNRESOLVED_INVENTORY,
                        included_in_inventory=False,
                        exclusion_reason="no_source_tree_available",
                        uncertainty_reason="no_source_tree_available",
                        changed_in_commit=False,
                        has_prior_history=True,
                    ))
                    continue

                ext_hit: Optional[Tuple[str, PluginRuleConfig, str]] = None
                if ext_rules:
                    for scanner_mod, sc_rule, ext_ga in ext_rules:
                        if self._matches_external_deps_rule(tname, sc_rule):
                            ext_hit = (scanner_mod, sc_rule, ext_ga)
                            break

                if ext_hit is not None:
                    scanner_mod, sc_rule, ext_ga = ext_hit
                    plg_short = sc_rule.plugin_name.replace("maven-", "").replace("-plugin", "")
                    reason = f"external_dependenciesToScan_unresolved:{ext_ga}"
                    unresolved.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=scanner_mod,
                        fqcn=tname,
                        short_name=tname.split(".")[-1],
                        candidate_id=f"{scanner_mod}::{tname}",
                        source_path="",
                        test_framework="unknown",
                        plugin_scope=f"{plg_short}:external_depsToScan",
                        static_status=STATUS_UNRESOLVED_INVENTORY,
                        inventory_status=STATUS_UNRESOLVED_INVENTORY,
                        included_in_inventory=False,
                        exclusion_reason=reason,
                        uncertainty_reason=reason,
                        changed_in_commit=False,
                        has_prior_history=True,
                    ))
                elif commit_unres_all:
                    reason = ";".join(static_inv.build_audit.uncertainty_reasons) or COMMIT_STATUS_UNRESOLVED
                    unresolved.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=".",
                        fqcn=tname,
                        short_name=tname.split(".")[-1],
                        candidate_id=f".::{tname}",
                        source_path="",
                        test_framework="unknown",
                        plugin_scope="unresolved_commit_build",
                        static_status=STATUS_UNRESOLVED_INVENTORY,
                        inventory_status=STATUS_UNRESOLVED_INVENTORY,
                        included_in_inventory=False,
                        exclusion_reason=reason,
                        uncertainty_reason=reason,
                        changed_in_commit=False,
                        has_prior_history=True,
                    ))
                else:
                    excluded.append(CandidateInventoryRecord(
                        commit_sha=commit_sha,
                        module=".",
                        fqcn=tname,
                        short_name=tname.split(".")[-1],
                        candidate_id=f".::{tname}",
                        source_path="",
                        test_framework="unknown",
                        plugin_scope="excluded",
                        static_status=STATUS_EXCLUDED_BY_BUILD_CONFIG,
                        inventory_status=STATUS_EXCLUDED_BY_BUILD_CONFIG,
                        included_in_inventory=False,
                        exclusion_reason="deleted_or_absent_in_commit_tree",
                        uncertainty_reason="",
                        changed_in_commit=False,
                        has_prior_history=True,
                    ))

        audit = (
            static_inv.build_audit
            if static_inv is not None
            else BuildConfigAuditRecord(
                commit_sha=commit_sha,
                ci_command="legacy_no_source_tree",
                active_profiles=(),
                active_modules=(),
                inactive_modules=(),
                n_poms=0,
                n_surefire_configs=0,
                n_failsafe_configs=0,
                n_excluded_group_rules=0,
                custom_test_source_modules=(),
                custom_test_classes_modules=(),
                uncertainty_reasons=("no_source_tree_available",),
                source_tree_available=False,
                commit_inventory_status=COMMIT_STATUS_UNRESOLVED,
            )
        )
        fqcn_map: Dict[str, List[CandidateInventoryRecord]] = {}
        cid_map: Dict[str, CandidateInventoryRecord] = {}
        for r in included + excluded + unresolved:
            fqcn_map.setdefault(r.fqcn, []).append(r)
            cid_map[r.candidate_id] = r
        for rec_list in fqcn_map.values():
            if len(rec_list) > 1:
                rec_list.sort(
                    key=lambda r: (
                        not r.included_in_inventory,
                        r.inventory_status != STATUS_UNRESOLVED_INVENTORY,
                        r.inventory_status != STATUS_EXCLUDED_BY_BUILD_CONFIG,
                        r.module,
                    )
                )
        return StaticCommitInventory(
            commit_sha=commit_sha,
            included_records=included,
            excluded_records=excluded,
            unresolved_records=unresolved,
            build_audit=audit,
            fqcn_to_records=fqcn_map,
            candidate_id_to_record=cid_map,
            source_tree_available=static_inv.source_tree_available if static_inv is not None else False,
            commit_inventory_status=static_inv.commit_inventory_status if static_inv is not None else COMMIT_STATUS_UNRESOLVED,
            external_deps_rules=static_inv.external_deps_rules if static_inv is not None else (),
        )

    def get_candidate_ids(self, commit_sha: str) -> List[str]:
        """Return unique module-aware candidate IDs (`module::fqcn`) for commit_sha."""
        return sorted(r.candidate_id for r in self.get_detailed_candidate_inventory(commit_sha))

    def get_candidate_tests(self, commit_sha: str) -> List[str]:
        """Return candidate tests known BEFORE running CI on ``commit_sha``.

        NEVER inspects ``self._runs_by_commit[commit_sha]`` or any run with
        ``job_order >= as_of_order``.
        """
        if commit_sha in self._explicit_inventory:
            return list(self._explicit_inventory[commit_sha])
        detailed = self.get_detailed_candidate_inventory(commit_sha)
        return sorted({r.fqcn for r in detailed})

    def get_commit_inventory_metadata(self, commit_sha: str) -> Dict[str, Any]:
        """Return strictly pre-execution commit-level inventory completeness and scope metadata."""
        _, order_idx = self._resolve_commit_as_of_order(commit_sha)
        static_inv = self.get_static_inventory(commit_sha)
        in_explicit = commit_sha in self._explicit_inventory

        if static_inv is not None:
            cand_count = (
                len(self._explicit_inventory[commit_sha])
                if in_explicit
                else len(static_inv.included_records)
            )
            cls = classify_commit_inventory_applicability(
                source_tree_available=static_inv.source_tree_available,
                commit_inventory_status=static_inv.commit_inventory_status,
                n_included_candidates=cand_count,
                uncertainty_reasons=static_inv.build_audit.uncertainty_reasons,
                n_unresolved_records=len(static_inv.unresolved_records),
                is_explicit_manifest=False,
            )
            n_unres = len(static_inv.unresolved_records)
            n_excl = len(static_inv.excluded_records)
        elif in_explicit:
            cand_count = len(self._explicit_inventory[commit_sha])
            cls = classify_commit_inventory_applicability(
                source_tree_available=False,
                commit_inventory_status=COMMIT_STATUS_COMPLETE,
                n_included_candidates=cand_count,
                uncertainty_reasons=(),
                n_unresolved_records=0,
                is_explicit_manifest=True,
            )
            n_unres = 0
            n_excl = 0
        else:
            cand_count = 0
            cls = classify_commit_inventory_applicability(
                source_tree_available=False,
                commit_inventory_status=COMMIT_STATUS_UNRESOLVED,
                n_included_candidates=0,
                uncertainty_reasons=("no_source_tree_available",),
                n_unresolved_records=0,
                is_explicit_manifest=False,
            )
            n_unres = 0
            n_excl = 0

        if cls["is_confirmed_empty"]:
            sel_app = "confirmed_empty_suite"
        elif cls["is_applicable"] and cls["guarantee_scope"] == SCOPE_CONDITIONAL_STATIC:
            sel_app = "conditional_applicable"
        elif cls["is_applicable"]:
            sel_app = "applicable"
        else:
            sel_app = "inapplicable"

        return {
            "commit": commit_sha,
            "commit_idx": int(order_idx),
            "parent_source": self.get_parent_source(commit_sha),
            "is_evaluable": bool(self.is_commit_evaluable(commit_sha)),
            "source_tree_available": bool(cls["source_tree_available"]),
            "commit_inventory_status": str(cls["commit_inventory_status"]),
            "inventory_completeness": str(cls["inventory_completeness"]),
            "inventory_unresolved_reason": str(cls["inventory_unresolved_reason"]),
            "guarantee_scope": str(cls["guarantee_scope"]),
            "selection_applicability": sel_app,
            "is_applicable": bool(cls["is_applicable"]),
            "is_confirmed_empty": bool(cls["is_confirmed_empty"]),
            "default_selection_status": str(cls["default_selection_status"]),
            "n_static_included": int(cand_count),
            "n_unresolved_candidates": int(n_unres),
            "n_excluded_candidates": int(n_excl),
        }

    def get_decision_context(self, commit_sha: str) -> DecisionContext:
        """Return pre-test information for a commit.

        Contains NO labels, NO actual_duration, and builds ``candidate_tests``
        strictly from pre-execution information via ``get_candidate_tests``.
        """
        _, order_idx = self._resolve_commit_as_of_order(commit_sha)
        changed_files = self._patches.get(commit_sha, [])
        detailed = self.get_detailed_candidate_inventory(commit_sha)
        candidate_tests = (
            list(self._explicit_inventory[commit_sha])
            if commit_sha in self._explicit_inventory
            else sorted({r.fqcn for r in detailed})
        )
        meta = self.get_commit_inventory_metadata(commit_sha)

        return DecisionContext(
            commit_sha=commit_sha,
            parent_sha=self._parent_sha.get(commit_sha),
            changed_files=changed_files,
            n_changed_files=len(changed_files),
            candidate_tests=candidate_tests,
            commit_order=order_idx,
            candidate_inventory_records=detailed,
            source_tree_available=bool(meta["source_tree_available"]),
            commit_inventory_status=str(meta["commit_inventory_status"]),
            inventory_completeness=str(meta["inventory_completeness"]),
            inventory_unresolved_reason=str(meta["inventory_unresolved_reason"]),
            guarantee_scope=str(meta["guarantee_scope"]),
            selection_applicability=str(meta["selection_applicability"]),
            n_unresolved_candidates=int(meta["n_unresolved_candidates"]),
            n_excluded_candidates=int(meta["n_excluded_candidates"]),
        )

    def get_test_history(
        self,
        test_name: str,
        as_of_order: int,
    ) -> List[TestRun]:
        """Return runs of test_name strictly before as_of_order."""
        all_runs = self._runs_by_test.get(test_name)
        if not all_runs:
            return []
        orders = self._test_job_orders[test_name]
        cut = bisect_left(orders, as_of_order)
        result = all_runs[:cut]
        self._validate_no_future_leak(test_name, as_of_order, result)
        return result

    def get_parent_test_status(
        self,
        parent_sha: Optional[str],
        test_name: str,
        as_of_order: int,
    ) -> ParentStatus:
        """Status of test_name on parent_sha, if known strictly before as_of_order."""
        if parent_sha is None:
            return ParentStatus.UNKNOWN

        parent_runs = self._runs_by_commit.get(parent_sha, [])
        relevant = [
            r for r in parent_runs
            if r.test_name == test_name and r.job_order < as_of_order
        ]

        if not relevant:
            return ParentStatus.UNKNOWN

        p_pass = sum(1 for r in relevant if r.passed)
        p_fail = sum(1 for r in relevant if r.failed)
        if p_pass == 0 and p_fail == 0:
            # All runs on parent were skipped -> unknown parent status for features
            return ParentStatus.UNKNOWN
        if p_fail == 0:
            return ParentStatus.PASS
        if p_pass == 0:
            return ParentStatus.FAIL
        return ParentStatus.MIXED

    def reveal_ground_truth(
        self,
        commit_sha: str,
        policy: Optional[str] = None,
        label_as_of_job: Optional[int] = None,
    ) -> GroundTruth:
        """Return labels and actual durations for commit_sha.

        Called ONLY after the selector has made its choice.
        If ``label_as_of_job`` is provided, only attempts with
        ``job_order < label_as_of_job`` are aggregated.
        """
        active_policy = policy or self.label_policy

        if commit_sha not in self._commit_order:
            raise KeyError(f"Unknown commit: {commit_sha}")

        runs = self._runs_by_commit.get(commit_sha, [])
        if label_as_of_job is not None:
            runs = [r for r in runs if r.job_order < label_as_of_job]
        parent_sha = self._parent_sha.get(commit_sha)
        second_parent_sha = self._second_parent_sha.get(commit_sha)
        as_of_order = self._commit_min_job[commit_sha]
        commit_info = self._commit_mapping_info.get(commit_sha, {})

        by_test: Dict[str, List[TestRun]] = {}
        for r in runs:
            by_test.setdefault(r.test_name, []).append(r)

        parent_by_test: Dict[str, List[TestRun]] = {}
        if parent_sha is not None:
            for r in self._runs_by_commit.get(parent_sha, []):
                if r.job_order < as_of_order:
                    parent_by_test.setdefault(r.test_name, []).append(r)

        results: Dict[str, TestResult] = {}
        p_source = self._parent_source.get(commit_sha, "none")

        for test_name, test_runs in by_test.items():
            n_pass = sum(1 for r in test_runs if r.passed)
            n_fail = sum(1 for r in test_runs if r.failed)
            n_skipped = sum(1 for r in test_runs if r.all_skipped)
            n_attempts = len(test_runs)

            job_ids = tuple(sorted({r.job_id for r in test_runs}))
            build_ids = tuple(sorted({r.build_id for r in test_runs if r.build_id is not None}))
            n_jobs = len(job_ids)
            jobs_per_build: Dict[int, Set[int]] = {}
            for r in test_runs:
                if r.build_id is not None:
                    jobs_per_build.setdefault(r.build_id, set()).add(r.job_id)
            same_build_multi_job = any(len(jset) > 1 for jset in jobs_per_build.values())
            known_matrix_build = any(len(self._build_to_jobs.get(b, ())) > 1 for b in build_ids)
            is_matrix_build = same_build_multi_job or known_matrix_build
            n_builds = len(build_ids)

            if same_build_multi_job:
                runs_without_bid = {r.job_id for r in test_runs if r.build_id is None}
                attempt_count = len(build_ids) + len(runs_without_bid)
            else:
                attempt_count = n_attempts

            known_durs = [
                float(r.duration) for r in test_runs
                if r.duration is not None and np.isfinite(r.duration) and r.duration >= 0.0
            ]
            n_known_durs = len(known_durs)
            n_unknown_durs = n_attempts - n_known_durs
            # Typical single-attempt duration (NaN if unknown; never substituted with 0.0)
            mean_dur = float(np.mean(known_durs)) if known_durs else float("nan")
            # Total time actually spent across ALL attempts on this SHA:
            # only emit a finite total when EVERY attempt's duration is known.
            if n_attempts > 0 and n_known_durs == n_attempts:
                total_dur = float(np.sum(known_durs))
                dur_total_known = True
                dur_total_status = "complete"
                partial_dur_sum = total_dur
            elif n_known_durs > 0:
                total_dur = float("nan")
                dur_total_known = False
                dur_total_status = "partial_unknown"
                partial_dur_sum = float(np.sum(known_durs))
            else:
                total_dur = float("nan")
                dur_total_known = False
                dur_total_status = "all_unknown"
                partial_dur_sum = float("nan")

            # Current status (all_skipped is distinct from pass)
            if n_skipped == n_attempts:
                current_status = "skipped"
            elif n_fail > 0 and n_pass == 0:
                current_status = "fail"
            elif n_pass > 0 and n_fail == 0:
                current_status = "pass"
            else:
                current_status = "mixed"

            mixed = current_status == "mixed"
            same_build_mixed = False
            if same_build_multi_job and mixed:
                for bid, jset in jobs_per_build.items():
                    if len(jset) > 1:
                        b_runs = [r for r in test_runs if r.build_id == bid and not r.all_skipped]
                        if any(r.failed for r in b_runs) and any(r.passed for r in b_runs):
                            same_build_mixed = True
                            break

            if same_build_multi_job:
                cross_job_prov = "same_build_matrix_mixed" if mixed else "same_build_matrix_consistent"
            elif n_jobs > 1:
                cross_job_prov = "cross_job_distinct_builds_mixed" if mixed else "cross_job_distinct_builds_consistent"
            elif n_attempts > 1:
                cross_job_prov = "same_job_multi_row"
            else:
                cross_job_prov = "single_job_single_run"

            is_flaky = False
            env_consistent: Optional[bool] = None
            flaky_reason = ""
            if mixed:
                active_runs = sorted(
                    [r for r in test_runs if not r.all_skipped],
                    key=lambda r: r.job_order,
                )
                envs = [r.environment_id for r in active_runs]
                if same_build_mixed:
                    # Sibling jobs under the same build_id are matrix configurations,
                    # NEVER sequential retries or confirmed_flaky.
                    if any(e is None or e == "" for e in envs):
                        env_consistent = None
                    elif len(set(envs)) > 1:
                        env_consistent = False
                    else:
                        env_consistent = True
                    is_flaky = False
                    flaky_reason = "matrix_sibling_jobs_same_build"
                else:
                    seen_fail = False
                    fail_to_pass = False
                    for r in active_runs:
                        if r.failed:
                            seen_fail = True
                        elif r.passed and seen_fail:
                            fail_to_pass = True
                            break

                    if not fail_to_pass:
                        flaky_reason = "pass_to_fail_or_non_flaky"
                    else:
                        if any(e is None or e == "" for e in envs):
                            env_consistent = None
                            flaky_reason = "unknown_environment"
                        elif len(set(envs)) > 1:
                            env_consistent = False
                            flaky_reason = "different_environments"
                        else:
                            env_consistent = True
                            is_flaky = True
                            flaky_reason = "confirmed_same_environment"

            # Parent status strictly before as_of_order
            if parent_sha is None:
                p_status_str = "unknown"
            else:
                parent_runs_all = parent_by_test.get(test_name)
                if not parent_runs_all:
                    p_status_str = "unknown"
                else:
                    p_pass = sum(1 for r in parent_runs_all if r.passed)
                    p_fail = sum(1 for r in parent_runs_all if r.failed)
                    p_skip = sum(1 for r in parent_runs_all if r.all_skipped)
                    if p_skip == len(parent_runs_all):
                        p_status_str = "skipped"
                    elif p_fail == 0 and p_pass > 0:
                        p_status_str = "pass"
                    elif p_pass == 0 and p_fail > 0:
                        p_status_str = "fail"
                    else:
                        p_status_str = "mixed"

            # Label status attribution (three-state aware)
            if current_status == "skipped":
                label_status = "current_skipped"
            elif is_flaky:
                label_status = "confirmed_flaky"
            elif current_status == "mixed":
                if same_build_mixed:
                    label_status = "ambiguous_cross_job_matrix"
                elif flaky_reason == "unknown_environment":
                    label_status = "ambiguous_current_unknown_env"
                elif flaky_reason == "different_environments":
                    label_status = "ambiguous_current_diff_env"
                else:
                    label_status = "ambiguous_current"
            elif current_status == "pass":
                label_status = "no_new_fail"
            elif p_status_str == "pass":
                label_status = "confirmed_new_fail"
            elif p_status_str == "fail":
                label_status = "already_failing"
            elif p_status_str == "skipped":
                label_status = "parent_skipped"
            elif p_status_str == "mixed":
                label_status = "parent_mixed"
            else:
                label_status = "unknown_parent"

            # Policy-based label assignment
            label: Optional[int]
            if active_policy == "confirmed_new_fail":
                if label_status == "confirmed_new_fail":
                    label = 1
                elif label_status in ("no_new_fail", "already_failing", "confirmed_flaky"):
                    label = 0
                else:
                    # skipped / ambiguous_* / parent_skipped / parent_mixed / unknown_parent -> None
                    label = None
            elif active_policy == "strict_all_fail":
                label = 1 if current_status == "fail" else (None if current_status == "skipped" else 0)
            elif active_policy == "any_fail":
                label = 1 if n_fail > 0 else (None if current_status == "skipped" else 0)
            else:
                raise ValueError(f"Unknown policy: {active_policy}")

            r_statuses = list(dict.fromkeys(r.mapping_status for r in test_runs))
            r_sources = list(dict.fromkeys(r.mapping_source for r in test_runs if r.mapping_source))
            r_rep_shas = list(dict.fromkeys(r.reported_sha for r in test_runs if r.reported_sha))

            results[test_name] = TestResult(
                label=label,
                actual_duration=mean_dur,
                current_status=current_status,
                parent_status=p_status_str,
                label_status=label_status,
                n_pass=n_pass,
                n_fail=n_fail,
                n_attempts=n_attempts,
                mixed_outcomes_same_sha=mixed,
                parent_sha=parent_sha,
                commit_sha=commit_sha,
                parent_source=p_source,
                flaky=is_flaky,
                actual_duration_total=total_dur,
                attempt_count=attempt_count,
                environment_consistent=env_consistent,
                flaky_reason=flaky_reason,
                duration_total_known=dur_total_known,
                duration_total_status=dur_total_status,
                n_unknown_duration_attempts=n_unknown_durs,
                partial_duration_sum=partial_dur_sum,
                job_ids=job_ids,
                build_ids=build_ids,
                n_jobs=n_jobs,
                n_builds=n_builds,
                is_matrix_build=is_matrix_build,
                cross_job_provenance=cross_job_prov,
                executed_sha=commit_sha,
                reported_sha=";".join(r_rep_shas) if r_rep_shas else commit_info.get("reported_sha"),
                second_parent_sha=second_parent_sha,
                mapping_status=";".join(r_statuses) if len(r_statuses) > 1 else (r_statuses[0] if r_statuses else commit_info.get("mapping_status", "unique_mapping")),
                mapping_source=";".join(r_sources) if r_sources else commit_info.get("mapping_source", ""),
                is_pr=bool(commit_info.get("is_pr", False)),
                pull_request_number=commit_info.get("pull_request_number"),
                source_version="stage2_reconciled",
            )

        return GroundTruth(commit_sha=commit_sha, test_results=results)

    # -------------------------------------------------------- convenience

    def get_commit_order(self, commit_sha: str) -> int:
        return self._commit_order[commit_sha]

    def get_commit_min_job(self, commit_sha: str) -> int:
        """Return the minimum job_id for commit_sha (used as temporal cut-off)."""
        return self._commit_min_job[commit_sha]

    def get_changed_files(self, commit_sha: str) -> List[str]:
        """Return list of changed files for commit_sha."""
        return self._patches.get(commit_sha, [])

    def get_parent_sha(self, commit_sha: str) -> Optional[str]:
        """Return resolved parent SHA for commit_sha (or None)."""
        return self._parent_sha.get(commit_sha)

    def get_second_parent_sha(self, commit_sha: str) -> Optional[str]:
        """Return resolved second parent SHA C^2 for merge commits (or None)."""
        return self._second_parent_sha.get(commit_sha)

    def get_commit_mapping_info(self, commit_sha: str) -> Dict[str, Any]:
        """Return commit-level SHA mapping and provenance metadata."""
        return dict(self._commit_mapping_info.get(commit_sha, {
            "executed_sha": commit_sha,
            "reported_sha": commit_sha,
            "second_parent_sha": self._second_parent_sha.get(commit_sha),
            "mapping_status": "unique_mapping",
            "mapping_source": "",
            "is_pr": False,
            "pull_request_number": None,
            "source_version": "stage2_reconciled",
        }))

    def get_job_mappings(self) -> List[JobMappingRecord]:
        """Return all per-job mapping reconciliation records sorted by job_id."""
        return [self._job_mappings[jid] for jid in sorted(self._job_mappings.keys())]

    def get_job_mapping(self, job_id: int) -> JobMappingRecord:
        """Return reconciliation record for a specific travisJobId."""
        return self._job_mappings[int(job_id)]

    def get_unresolved_jobs(self) -> List[JobMappingRecord]:
        """Return unresolved (ambiguous_mapping or missing_mapping) job records."""
        return [
            self._job_mappings[jid]
            for jid in sorted(self._job_mappings.keys())
            if self._job_mappings[jid].mapping_status in UNRESOLVED_MAPPING_STATUSES
        ]

    def get_mapping_coverage_summary(self) -> Dict[str, Any]:
        """Summarize job-level and row-level reconciliation coverage for the project."""
        records = self.get_job_mappings()
        by_status: Dict[str, int] = {}
        raw_rows_total = 0
        raw_rows_resolved = 0
        raw_fail_total = 0
        raw_fail_resolved = 0
        for rec in records:
            by_status[rec.mapping_status] = by_status.get(rec.mapping_status, 0) + 1
            raw_rows_total += rec.raw_test_rows
            raw_fail_total += rec.raw_failing_classes
            if rec.mapping_status in RESOLVED_MAPPING_STATUSES:
                raw_rows_resolved += rec.raw_test_rows
                raw_fail_resolved += rec.raw_failing_classes
        n_jobs = len(records)
        n_resolved = sum(by_status.get(s, 0) for s in RESOLVED_MAPPING_STATUSES)
        n_unresolved = sum(by_status.get(s, 0) for s in UNRESOLVED_MAPPING_STATUSES)
        return {
            "project": self.project,
            "total_jobs": n_jobs,
            "resolved_jobs": n_resolved,
            "unresolved_jobs": n_unresolved,
            "resolved_job_rate": (n_resolved / n_jobs) if n_jobs > 0 else 0.0,
            "unique_mapping_jobs": by_status.get("unique_mapping", 0),
            "resolved_travistorrent_non_pr_jobs": by_status.get("resolved_from_travistorrent_non_pr", 0),
            "resolved_travistorrent_pr_git_jobs": by_status.get("resolved_from_travistorrent_pr_and_git_fetch", 0),
            "resolved_ci_metadata_jobs": by_status.get("resolved_from_ci_metadata", 0),
            "ambiguous_mapping_jobs": by_status.get("ambiguous_mapping", 0),
            "missing_mapping_jobs": by_status.get("missing_mapping", 0),
            "raw_test_rows_total": raw_rows_total,
            "raw_test_rows_resolved": raw_rows_resolved,
            "raw_test_rows_unresolved": raw_rows_total - raw_rows_resolved,
            "raw_failing_rows_total": raw_fail_total,
            "raw_failing_rows_resolved": raw_fail_resolved,
            "raw_failing_rows_unresolved": raw_fail_total - raw_fail_resolved,
            "n_commits": len(self._commit_list),
            "n_runs": len(self._runs),
        }

    def get_parent_source(self, commit_sha: str) -> str:
        """Return the source of the parent SHA for commit_sha.

        Returns 'git_parent', 'chronological_fallback', or 'none'.
        """
        return self._parent_source.get(commit_sha, "none")

    def get_all_commits(self) -> List[str]:
        """Return evaluable commits (confirmed executed SHAs with patch data) in chronological order."""
        return list(self._commit_list)

    def get_full_timeline_commits(self) -> List[str]:
        """Return ALL known CI-history commits (evaluable + unresolved) in chronological order."""
        return list(self._timeline_commits)

    def get_timeline_order(self, commit_sha: str) -> int:
        """Return deterministic index in the full chronological timeline."""
        return self._timeline_order[commit_sha]

    def get_timeline_min_job(self, commit_sha: str) -> int:
        """Return minimum job_id for any commit in the full timeline."""
        return self._timeline_min_job[commit_sha]

    def get_timeline_indices(self, include_fallback_parents: bool = False) -> List[int]:
        """Return ordered timeline indices for splitting phases without shifting boundaries."""
        if include_fallback_parents:
            return [self._timeline_order[s] for s in self._timeline_commits]
        return [
            self._timeline_order[s]
            for s in self._timeline_commits
            if self._parent_source.get(s) == "git_parent"
        ]

    def is_commit_evaluable(self, commit_sha: str) -> bool:
        """Return True iff commit_sha has confirmed executed CI test runs."""
        return commit_sha in self._evaluable_set

    def get_parent_mapping_status(self, commit_sha: str) -> str:
        """Return parent resolution provenance status for commit_sha."""
        p_sha = self._parent_sha.get(commit_sha)
        if p_sha is None:
            return "root_commit"
        if p_sha in self._evaluable_set:
            return "confirmed"
        if p_sha in self._timeline_order:
            return "unresolved_mapping"
        if p_sha in getattr(self, "_moved_pr_head_shas", set()):
            return "moved_pr_head"
        return "no_ci_history"

    def get_commit_phase_map(
        self,
        train_frac: float = 0.50,
        prob_calib_frac: float = 0.15,
        conf_calib_frac: float = 0.15,
        include_fallback_parents: bool = False,
    ) -> Dict[str, str]:
        """Assign every commit in the full chronological registry to its fixed phase."""
        ordered = [
            s for s in self._timeline_commits
            if (include_fallback_parents or self._parent_source.get(s) == "git_parent")
        ]
        n = len(ordered)
        n_train = int(np.floor(n * train_frac))
        n_prob = int(np.floor(n * (train_frac + prob_calib_frac)))
        n_conf = int(np.floor(n * (train_frac + prob_calib_frac + conf_calib_frac)))

        phase_map: Dict[str, str] = {}
        for pos, sha in enumerate(ordered):
            if pos < n_train:
                phase_map[sha] = "Train"
            elif pos < n_prob:
                phase_map[sha] = "ProbCalib"
            elif pos < n_conf:
                phase_map[sha] = "ConfCalib"
            else:
                phase_map[sha] = "Test"
        for sha in self._timeline_commits:
            if sha not in phase_map:
                phase_map[sha] = "non_git_parent"
        return phase_map

    def get_commit_completeness_records(
        self,
        train_frac: float = 0.50,
        prob_calib_frac: float = 0.15,
        conf_calib_frac: float = 0.15,
        include_fallback_parents: bool = False,
        gt_cache: Optional[Dict[str, GroundTruth]] = None,
    ) -> List[CommitCompletenessRecord]:
        """Return full completeness & evaluation status records for every timeline commit."""
        phase_map = self.get_commit_phase_map(
            train_frac=train_frac,
            prob_calib_frac=prob_calib_frac,
            conf_calib_frac=conf_calib_frac,
            include_fallback_parents=include_fallback_parents,
        )
        conf_jobs_by_sha: Dict[str, List[JobMappingRecord]] = {}
        amb_jobs_by_sha: Dict[str, List[JobMappingRecord]] = {}
        for jm in self._job_mappings.values():
            if jm.mapping_status in RESOLVED_MAPPING_STATUSES and jm.executed_sha:
                conf_jobs_by_sha.setdefault(jm.executed_sha, []).append(jm)
            elif jm.mapping_status == "ambiguous_mapping" and jm.reported_sha:
                amb_jobs_by_sha.setdefault(jm.reported_sha, []).append(jm)

        records: List[CommitCompletenessRecord] = []
        for t_idx, sha in enumerate(self._timeline_commits):
            cj = sorted(conf_jobs_by_sha.get(sha, []), key=lambda x: x.job_id)
            aj = sorted(amb_jobs_by_sha.get(sha, []), key=lambda x: x.job_id)
            n_conf = len(cj)
            n_amb = len(aj)
            n_miss = 0
            cov = (n_conf / (n_conf + n_amb)) if (n_conf + n_amb) > 0 else 0.0

            raw_rows_c = sum(r.raw_test_rows for r in cj)
            raw_fail_c = sum(r.raw_failing_classes for r in cj)
            raw_rows_a = sum(r.raw_test_rows for r in aj)
            raw_fail_a = sum(r.raw_failing_classes for r in aj)

            p_sha = self._parent_sha.get(sha)
            p_src = self._parent_source.get(sha, "none")
            p_map_stat = self.get_parent_mapping_status(sha)

            if sha in self._evaluable_set:
                cands = set(self.get_candidate_tests(sha))
                gt = gt_cache[sha] if (gt_cache is not None and sha in gt_cache) else self.reveal_ground_truth(sha)
                obs_tests = set(gt.test_results.keys())
                n_cand = len(cands)
                n_obs = len(obs_tests)
                n_unobs = len(cands - obs_tests)
                n_l1 = sum(1 for tr in gt.test_results.values() if tr.label == 1)
                n_l0 = sum(1 for tr in gt.test_results.values() if tr.label == 0)
                n_ln = sum(1 for tr in gt.test_results.values() if tr.label is None)
                has_parent_indet = any(
                    tr.label_status in {"unknown_parent", "parent_skipped", "parent_mixed"}
                    for tr in gt.test_results.values()
                )
                unres_parent_cascade = bool(
                    has_parent_indet and p_map_stat in {"unresolved_mapping", "moved_pr_head"}
                )
                if n_conf == 0:
                    eval_stat = "unresolved_mapping"
                elif n_obs == 0:
                    eval_stat = "no_confirmed_ci_result"
                elif has_parent_indet:
                    eval_stat = "unresolved_parent"
                elif n_ln > 0 or n_unobs > 0 or n_amb > 0:
                    eval_stat = "partially_observed"
                else:
                    eval_stat = "fully_observed"
                pot_def = bool(n_l1 > 0 or raw_fail_c > 0 or raw_fail_a > 0)
            else:
                # Unresolved commit: NEVER fabricate candidate/observed/label pairs
                n_cand = 0
                n_obs = 0
                n_unobs = 0
                n_l1 = 0
                n_l0 = 0
                n_ln = 0
                unres_parent_cascade = False
                eval_stat = "unresolved_mapping" if n_amb > 0 else "no_confirmed_ci_result"
                pot_def = bool(raw_fail_a > 0)

            records.append(CommitCompletenessRecord(
                project=self.project,
                phase=phase_map.get(sha, "non_git_parent"),
                timeline_idx=t_idx,
                commit_sha=sha,
                parent_sha=p_sha,
                parent_source=p_src,
                parent_mapping_status=p_map_stat,
                unresolved_due_to_parent_mapping=unres_parent_cascade,
                mapping_coverage=float(cov),
                n_confirmed_jobs=n_conf,
                n_ambiguous_jobs=n_amb,
                n_missing_jobs=n_miss,
                n_candidate_tests=n_cand,
                n_observed_tests=n_obs,
                n_unobserved_tests=n_unobs,
                n_label_1=n_l1,
                n_label_0=n_l0,
                n_label_none=n_ln,
                commit_evaluation_status=eval_stat,
                min_job_id=self._timeline_min_job.get(sha),
                potentially_defective_raw=pot_def,
                is_evaluable=sha in self._evaluable_set,
                raw_test_rows_confirmed=raw_rows_c,
                raw_test_rows_ambiguous=raw_rows_a,
                raw_failing_classes_confirmed=raw_fail_c,
                raw_failing_classes_ambiguous=raw_fail_a,
                ambiguous_job_ids=tuple(r.job_id for r in aj),
                confirmed_job_ids=tuple(r.job_id for r in cj),
                source_version="stage2_2_temporal_integrity",
            ))
        return records

    def get_commit_completeness_record(
        self,
        commit_sha: str,
        include_fallback_parents: bool = False,
    ) -> CommitCompletenessRecord:
        """Return completeness record for a single commit_sha."""
        for rec in self.get_commit_completeness_records(include_fallback_parents=include_fallback_parents):
            if rec.commit_sha == commit_sha:
                return rec
        raise KeyError(f"Unknown timeline commit: {commit_sha}")

    def get_project_stats(self) -> dict:
        n_commits = len(self._commit_list)
        n_runs = len(self._runs)
        n_tests = len(self._runs_by_test)
        n_new_fail_commits = 0
        n_unknown_parent = 0
        n_ambiguous = 0
        n_parent_mixed = 0
        for sha in self._commit_list:
            gt = self.reveal_ground_truth(sha)
            vals = gt.test_results.values()
            if any(tr.label_status == "confirmed_new_fail" for tr in vals):
                n_new_fail_commits += 1
            if any(tr.label_status == "unknown_parent" for tr in vals):
                n_unknown_parent += 1
            if any(tr.label_status == "ambiguous_current" for tr in vals):
                n_ambiguous += 1
            if any(tr.label_status == "parent_mixed" for tr in vals):
                n_parent_mixed += 1

        return {
            "project": self.project,
            "n_commits": n_commits,
            "n_runs": n_runs,
            "n_unique_tests": n_tests,
            "n_confirmed_new_fail_commits": n_new_fail_commits,
            "n_commits_with_unknown_parent": n_unknown_parent,
            "n_commits_with_ambiguous_current": n_ambiguous,
            "n_commits_with_parent_mixed": n_parent_mixed,
        }


def build_per_commit_test_inventory(
    simulator: CIHistorySimulator,
    commits: Optional[Sequence[str]] = None,
) -> Dict[str, List[str]]:
    """Build an explicit per-commit ``test_inventory`` mapping ``{sha: candidates}``.

    Each commit SHA receives its own independent pre-execution inventory list
    (never a shared global list across commits).
    """
    target_shas = list(commits) if commits is not None else list(simulator.get_all_commits())
    simulator.warm_static_inventory(target_shas)
    per_sha: Dict[str, List[str]] = {}
    for sha in target_shas:
        per_sha[sha] = list(simulator.get_candidate_tests(sha))
    return per_sha


def build_per_commit_inventory_metadata(
    simulator: CIHistorySimulator,
    commits: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build per-commit pre-execution completeness, source tree, and scope metadata."""
    target_shas = list(commits) if commits is not None else list(simulator.get_all_commits())
    simulator.warm_static_inventory(target_shas)
    return {sha: simulator.get_commit_inventory_metadata(sha) for sha in target_shas}


def attach_inventory_provenance(
    simulator: CIHistorySimulator,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach non-feature inventory provenance columns to a feature or dataset DataFrame.

    Adds: ``candidate_id``, ``test_module``, ``test_fqcn``, ``test_framework``,
    ``candidate_inventory_status``, ``candidate_plugin_scope``, plus commit-level
    ``source_tree_available``, ``commit_inventory_status``,
    ``inventory_completeness``, ``inventory_unresolved_reason``, ``guarantee_scope``.
    Never mutates ``FEATURE_COLS`` or current-commit outcomes.
    """
    existing_meta = dict(df.attrs.get("commit_inventory_metadata", {})) if df is not None else {}
    if df is None or len(df) == 0:
        out = df.copy() if df is not None else pd.DataFrame()
        for col, dtype in (
            ("candidate_id", object),
            ("test_module", object),
            ("test_fqcn", object),
            ("test_framework", object),
            ("candidate_inventory_status", object),
            ("candidate_plugin_scope", object),
            ("source_tree_available", bool),
            ("commit_inventory_status", object),
            ("inventory_completeness", object),
            ("inventory_unresolved_reason", object),
            ("guarantee_scope", object),
        ):
            if col not in out.columns:
                out[col] = pd.Series(dtype=dtype)
        if existing_meta:
            out.attrs["commit_inventory_metadata"] = existing_meta
        return out

    out = df.copy()
    commits_seen = [str(c) for c in pd.unique(out["commit"].dropna())]
    lookup: Dict[Tuple[str, str], CandidateInventoryRecord] = {}
    diag_lookup: Dict[Tuple[str, str], CandidateInventoryRecord] = {}
    meta_by_sha: Dict[str, Dict[str, Any]] = dict(existing_meta)

    for sha in commits_seen:
        if sha not in meta_by_sha and hasattr(simulator, "get_commit_inventory_metadata"):
            try:
                meta_by_sha[sha] = simulator.get_commit_inventory_metadata(sha)
            except Exception:
                pass
        try:
            detailed = simulator.get_detailed_candidate_inventory(sha)
        except Exception:
            continue
        for rec in detailed:
            lookup[(sha, rec.candidate_id)] = rec
            lookup.setdefault((sha, rec.fqcn), rec)
        static_inv = simulator.get_full_inventory_diagnostics(sha)
        if static_inv is not None:
            for rec in static_inv.excluded_records + static_inv.unresolved_records:
                diag_lookup[(sha, rec.candidate_id)] = rec
                diag_lookup.setdefault((sha, rec.fqcn), rec)

    cids: List[str] = []
    mods: List[str] = []
    fqcns: List[str] = []
    fws: List[str] = []
    statuses: List[str] = []
    scopes: List[str] = []
    src_avails: List[bool] = []
    c_statuses: List[str] = []
    completeness_vals: List[str] = []
    unres_reasons: List[str] = []
    g_scopes: List[str] = []

    has_cid_col = "candidate_id" in out.columns
    for row in out.itertuples(index=False):
        sha = str(getattr(row, "commit"))
        tname = str(getattr(row, "testName"))
        existing_cid = str(getattr(row, "candidate_id")) if has_cid_col else ""
        rec = (
            (lookup.get((sha, existing_cid)) if existing_cid else None)
            or lookup.get((sha, tname))
            or diag_lookup.get((sha, tname))
        )
        cmeta = meta_by_sha.get(sha, {})
        c_src_avail = bool(cmeta.get("source_tree_available", True))
        c_stat = str(cmeta.get("commit_inventory_status", COMMIT_STATUS_COMPLETE))
        c_comp = str(cmeta.get("inventory_completeness", COMPLETENESS_COMPLETE))
        c_reas = str(cmeta.get("inventory_unresolved_reason", ""))
        c_gscope = str(cmeta.get("guarantee_scope", SCOPE_FULL_CI))

        src_avails.append(c_src_avail)
        c_statuses.append(c_stat)
        completeness_vals.append(c_comp)
        unres_reasons.append(c_reas)
        g_scopes.append(c_gscope)

        if rec is not None:
            cids.append(rec.candidate_id)
            mods.append(rec.module)
            fqcns.append(rec.fqcn)
            fws.append(rec.test_framework)
            statuses.append(rec.inventory_status)
            scopes.append(rec.plugin_scope)
        else:
            mod_h, fq_h = (tname.split("::", 1) if "::" in tname else (".", tname))
            cids.append(f"{mod_h}::{fq_h}")
            mods.append(mod_h)
            fqcns.append(fq_h)
            fws.append("unknown")
            in_cand = bool(getattr(row, "in_candidate_inventory", False))
            if in_cand:
                statuses.append(STATUS_OBSERVED_HISTORICAL)
                scopes.append("unknown")
            elif (not c_src_avail) or (c_stat == COMMIT_STATUS_UNRESOLVED):
                statuses.append(STATUS_UNRESOLVED_INVENTORY)
                scopes.append("unresolved_commit_inventory")
            else:
                statuses.append("outside_candidate_inventory")
                scopes.append("none")

    out["candidate_id"] = cids
    out["test_module"] = mods
    out["test_fqcn"] = fqcns
    out["test_framework"] = fws
    out["candidate_inventory_status"] = statuses
    out["candidate_plugin_scope"] = scopes
    out["source_tree_available"] = pd.Series(src_avails, index=out.index, dtype=bool)
    out["commit_inventory_status"] = c_statuses
    out["inventory_completeness"] = completeness_vals
    out["inventory_unresolved_reason"] = unres_reasons
    out["guarantee_scope"] = g_scopes
    out.attrs["commit_inventory_metadata"] = meta_by_sha
    return out
