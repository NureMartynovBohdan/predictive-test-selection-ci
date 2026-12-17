"""
src/static_inventory.py - Pre-Execution Git-Tree & Maven Build Test Inventory
=============================================================================
Builds a deterministic, strictly pre-execution candidate test inventory for a
given commit SHA by combining:
  1. Complete Git tree state at ``commit_sha`` (never future commits or current
     CI run logs).
  2. Maven reactor structure (root ``pom.xml``, nested modules, parent chain,
     ``<profiles>``, ``<properties>``), ``.travis.yml`` / build script profile
     configuration, and ``maven-surefire-plugin`` / ``maven-failsafe-plugin``
     rules (``<includes>``, ``<excludes>``, ``<groups>``, ``<excludedGroups>``,
     ``<skipTests>``, ``<skipITs>``, ``<testSourceDirectory>``,
     ``<testClassesDirectory>``, ``<dependenciesToScan>``).
  3. Static JVM source analysis (Java / Scala / Groovy) to distinguish
     runnable test classes from marker interfaces (e.g. ``IntegrationTest``),
     enums, annotations, abstract base classes, and non-test helper fixtures
     (e.g. files under ``src/test/resources/`` or ``WicketApplicationTest``).

Candidate identity explicitly preserves ``(commit_sha, module, fqcn,
test_framework)`` so identical short class names (or identical FQCNs) across
separate Maven modules are NEVER conflated.

Strict Six-Status Taxonomy
--------------------------
- ``observed_historical_test``   : Active runnable candidate seen in strictly
                                 prior CI runs (``job_order < as_of_order``).
- ``unobserved_candidate``       : Active runnable candidate verified statically
                                 with NO strictly prior CI execution history.
- ``verified_test_candidate``    : Pure static pre-history status for runnable
                                 candidates matching build + source rules.
- ``excluded_marker_or_non_test``: Interface, enum, annotation, abstract class,
                                 resource fixture, or helper without runnable tests.
- ``excluded_by_build_config``   : Excluded by Maven Surefire/Failsafe rules,
                                 ``<excludedGroups>``, inactive profile/module,
                                 ``skipTests``, or deleted/absent in commit tree.
- ``unresolved_inventory_status``: Build or CI selection depends on external/env
                                 matrix properties (e.g. ``${tests.to.run}``,
                                 SonarQube ``travis.sh`` category/matrix), recorded
                                 transparently instead of silently guessing.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import fnmatch
from functools import lru_cache
import logging
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Official 6 Stage-3 Candidate Inventory Statuses
# ---------------------------------------------------------------------------

STATUS_OBSERVED_HISTORICAL = "observed_historical_test"
STATUS_UNOBSERVED_CANDIDATE = "unobserved_candidate"
STATUS_VERIFIED_CANDIDATE = "verified_test_candidate"
STATUS_EXCLUDED_MARKER_OR_NON_TEST = "excluded_marker_or_non_test"
STATUS_EXCLUDED_BY_BUILD_CONFIG = "excluded_by_build_config"
STATUS_UNRESOLVED_INVENTORY = "unresolved_inventory_status"

COMMIT_STATUS_COMPLETE = "complete_static_inventory"
COMMIT_STATUS_PARTIAL = "partial_static_inventory"
COMMIT_STATUS_UNRESOLVED = "commit_inventory_unresolved"

ALL_COMMIT_INVENTORY_STATUSES: FrozenSet[str] = frozenset({
    COMMIT_STATUS_COMPLETE,
    COMMIT_STATUS_PARTIAL,
    COMMIT_STATUS_UNRESOLVED,
})

ALL_INVENTORY_STATUSES: FrozenSet[str] = frozenset({
    STATUS_OBSERVED_HISTORICAL,
    STATUS_UNOBSERVED_CANDIDATE,
    STATUS_VERIFIED_CANDIDATE,
    STATUS_EXCLUDED_MARKER_OR_NON_TEST,
    STATUS_EXCLUDED_BY_BUILD_CONFIG,
    STATUS_UNRESOLVED_INVENTORY,
})

INCLUDED_INVENTORY_STATUSES: FrozenSet[str] = frozenset({
    STATUS_OBSERVED_HISTORICAL,
    STATUS_UNOBSERVED_CANDIDATE,
    STATUS_VERIFIED_CANDIDATE,
})

# Stage 3.4: Applicability, completeness, guarantee scope, and selection status enums
COMPLETENESS_COMPLETE = "complete"
COMPLETENESS_CONFIRMED_EMPTY = "confirmed_empty"
COMPLETENESS_PARTIAL = "partial"
COMPLETENESS_UNRESOLVED = "unresolved"
COMPLETENESS_EXPLICIT_MANIFEST = "explicit_manifest"

SCOPE_FULL_CI = "full_ci_applicable"
SCOPE_CONDITIONAL_STATIC = "conditional_static_inventory_only"
SCOPE_INAPPLICABLE_MISSING_TREE = "inapplicable_missing_source_tree"
SCOPE_INAPPLICABLE_UNRESOLVED = "inapplicable_unresolved_inventory"

ALL_GUARANTEE_SCOPES: FrozenSet[str] = frozenset({
    SCOPE_FULL_CI,
    SCOPE_CONDITIONAL_STATIC,
    SCOPE_INAPPLICABLE_MISSING_TREE,
    SCOPE_INAPPLICABLE_UNRESOLVED,
})

INAPPLICABLE_SCOPES: FrozenSet[str] = frozenset({
    SCOPE_INAPPLICABLE_MISSING_TREE,
    SCOPE_INAPPLICABLE_UNRESOLVED,
})

SELECTION_SELECTED = "selected"
SELECTION_CONDITIONAL = "conditional_selected"
SELECTION_CONFIRMED_EMPTY = "confirmed_empty_suite"
SELECTION_ABSTAINED = "abstained"
SELECTION_INAPPLICABLE = "inapplicable"
SELECTION_UNAVAILABLE_THRESHOLD = "abstained_unavailable_threshold"


def classify_commit_inventory_applicability(
    source_tree_available: Optional[bool],
    commit_inventory_status: Optional[str],
    n_included_candidates: Optional[int] = None,
    uncertainty_reasons: Sequence[str] = (),
    n_unresolved_records: int = 0,
    is_explicit_manifest: bool = False,
) -> Dict[str, Any]:
    """Classify commit-level inventory completeness, applicability, and guarantee scope."""
    reasons = tuple(str(r) for r in uncertainty_reasons if r)
    reason_str = ";".join(dict.fromkeys(reasons))

    # Caller-provided pre-execution manifest in synthetic tests without a static tree store
    if is_explicit_manifest and (source_tree_available is False) and commit_inventory_status != COMMIT_STATUS_UNRESOLVED:
        n_inc = int(n_included_candidates) if n_included_candidates is not None else 0
        if n_inc == 0:
            unres_why = reason_str or "empty_manifest_without_source_tree_proof"
            scope = SCOPE_INAPPLICABLE_MISSING_TREE if "no_source_tree_available" in reasons else SCOPE_INAPPLICABLE_UNRESOLVED
            return {
                "source_tree_available": False,
                "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
                "inventory_completeness": COMPLETENESS_UNRESOLVED,
                "inventory_unresolved_reason": unres_why,
                "guarantee_scope": scope,
                "is_applicable": False,
                "is_confirmed_empty": False,
                "default_selection_status": SELECTION_ABSTAINED,
            }
        return {
            "source_tree_available": False,
            "commit_inventory_status": commit_inventory_status or COMMIT_STATUS_COMPLETE,
            "inventory_completeness": COMPLETENESS_EXPLICIT_MANIFEST,
            "inventory_unresolved_reason": reason_str,
            "guarantee_scope": SCOPE_CONDITIONAL_STATIC,
            "is_applicable": True,
            "is_confirmed_empty": False,
            "default_selection_status": SELECTION_CONDITIONAL,
        }

    src_avail = bool(source_tree_available) if source_tree_available is not None else True
    status = str(commit_inventory_status or "").strip()

    if (not src_avail) or ("no_source_tree_available" in reasons):
        return {
            "source_tree_available": False,
            "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
            "inventory_completeness": COMPLETENESS_UNRESOLVED,
            "inventory_unresolved_reason": reason_str or "no_source_tree_available",
            "guarantee_scope": SCOPE_INAPPLICABLE_MISSING_TREE,
            "is_applicable": False,
            "is_confirmed_empty": False,
            "default_selection_status": SELECTION_ABSTAINED,
        }

    if status == COMMIT_STATUS_UNRESOLVED:
        return {
            "source_tree_available": True,
            "commit_inventory_status": COMMIT_STATUS_UNRESOLVED,
            "inventory_completeness": COMPLETENESS_UNRESOLVED,
            "inventory_unresolved_reason": reason_str or COMMIT_STATUS_UNRESOLVED,
            "guarantee_scope": SCOPE_INAPPLICABLE_UNRESOLVED,
            "is_applicable": False,
            "is_confirmed_empty": False,
            "default_selection_status": SELECTION_ABSTAINED,
        }

    if status == COMMIT_STATUS_PARTIAL:
        n_inc = int(n_included_candidates) if n_included_candidates is not None else 1
        if n_inc == 0:
            # Partial inventory with zero resolved candidates must abstain rather than mimic empty suite
            return {
                "source_tree_available": True,
                "commit_inventory_status": COMMIT_STATUS_PARTIAL,
                "inventory_completeness": COMPLETENESS_PARTIAL,
                "inventory_unresolved_reason": reason_str or "partial_static_inventory_zero_resolved",
                "guarantee_scope": SCOPE_INAPPLICABLE_UNRESOLVED,
                "is_applicable": False,
                "is_confirmed_empty": False,
                "default_selection_status": SELECTION_ABSTAINED,
            }
        return {
            "source_tree_available": True,
            "commit_inventory_status": COMMIT_STATUS_PARTIAL,
            "inventory_completeness": COMPLETENESS_PARTIAL,
            "inventory_unresolved_reason": reason_str,
            "guarantee_scope": SCOPE_CONDITIONAL_STATIC,
            "is_applicable": True,
            "is_confirmed_empty": False,
            "default_selection_status": SELECTION_CONDITIONAL,
        }

    n_inc = int(n_included_candidates) if n_included_candidates is not None else 1
    if n_inc == 0 and n_unresolved_records == 0 and not reason_str:
        return {
            "source_tree_available": True,
            "commit_inventory_status": COMMIT_STATUS_COMPLETE,
            "inventory_completeness": COMPLETENESS_CONFIRMED_EMPTY,
            "inventory_unresolved_reason": "",
            "guarantee_scope": SCOPE_FULL_CI,
            "is_applicable": True,
            "is_confirmed_empty": True,
            "default_selection_status": SELECTION_CONFIRMED_EMPTY,
        }
    return {
        "source_tree_available": True,
        "commit_inventory_status": COMMIT_STATUS_COMPLETE,
        "inventory_completeness": COMPLETENESS_COMPLETE,
        "inventory_unresolved_reason": reason_str,
        "guarantee_scope": SCOPE_FULL_CI,
        "is_applicable": True,
        "is_confirmed_empty": False,
        "default_selection_status": SELECTION_SELECTED,
    }

# Default Maven Surefire / Failsafe filename patterns (Java + Scala/Groovy tests)
DEFAULT_SUREFIRE_INCLUDES: Tuple[str, ...] = (
    "**/Test*.java",
    "**/*Test.java",
    "**/*Tests.java",
    "**/*TestCase.java",
    "**/Test*.scala",
    "**/*Test.scala",
    "**/*Tests.scala",
    "**/*Spec.scala",
    "**/*Suite.scala",
    "**/Test*.groovy",
    "**/*Test.groovy",
    "**/*Spec.groovy",
)
DEFAULT_SUREFIRE_EXCLUDES: Tuple[str, ...] = ("**/*$*",)

DEFAULT_FAILSAFE_INCLUDES: Tuple[str, ...] = (
    "**/IT*.java",
    "**/*IT.java",
    "**/*ITCase.java",
)
DEFAULT_FAILSAFE_EXCLUDES: Tuple[str, ...] = ("**/*$*",)

_SOURCE_EXTENSIONS = (".java", ".scala", ".groovy")
_INTERESTING_TREE_SUFFIXES = (".java", ".scala", ".groovy", "pom.xml", ".travis.yml", ".sh")

# Known non-runnable assertion/framework base classes whose direct subclass
# without @Test/@RunWith/test*() is just a fixture/helper (not runnable).
_NON_TEST_BASE_SHORT = frozenset({
    "object",
    "assert",
    "webapplication",
    "mockwebapplication",
    "wickettester",
    "japexdriverbase",
    "jsonobject",
    "graphvertex",
    "basesubcommand",
    "configurablesentenceiterator",
    "bundle",
    "bundleversioninfo",
})

# ScalaTest base traits / classes
_SCALATEST_BASES = (
    "FunSuite",
    "FlatSpec",
    "WordSpec",
    "FunSpec",
    "FreeSpec",
    "PropSpec",
    "FeatureSpec",
    "Spec",
    "JUnitSuite",
    "TestSuite",
    "Suite",
)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedSourceInfo:
    """Static metadata parsed from a single JVM source blob (cacheable by blob_sha)."""
    fqcn: str
    short_name: str
    package_name: str
    type_kind: str                   # class | interface | annotation | enum | scala | groovy | unknown
    is_abstract: bool
    is_interface_or_enum: bool
    superclass_raw: Optional[str]
    imports: Tuple[str, ...]
    category_groups: Tuple[str, ...]        # Class-level @Category/@Tag annotations
    method_category_groups: Tuple[str, ...] # Method-level @Category/@Tag annotations
    suite_classes: Tuple[str, ...]          # FQCNs from @Suite.SuiteClasses / @SuiteClasses
    has_direct_test_annotations: bool
    has_runwith: bool
    has_junit3_test_methods: bool
    has_scalatest_base: bool
    has_spock_base: bool
    test_framework: str              # junit3 | junit4 | junit5 | testng | scalatest | spock | unknown
    has_class_ignore: bool = False


@dataclass(frozen=True)
class PluginRuleConfig:
    """Surefire or Failsafe plugin rule extracted from a module POM."""
    plugin_name: str                 # maven-surefire-plugin | maven-failsafe-plugin
    configured: bool
    active_in_build: bool
    skip_tests: Optional[bool]
    skip_raw: str
    includes: Tuple[str, ...]
    excludes: Tuple[str, ...]
    groups: Tuple[str, ...]
    excluded_groups: Tuple[str, ...]
    dependencies_to_scan: Tuple[str, ...]
    test_classes_directory_raw: str
    uncertainty_reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ModuleBuildConfig:
    """Resolved Maven configuration for one module at a specific commit."""
    commit_sha: str
    module_path: str                 # "." for root module
    group_id: str
    artifact_id: str
    packaging: str
    active_in_reactor: bool
    module_inactive_reason: str
    test_source_dirs: Tuple[str, ...]          # relative paths under module
    scan_main_source_dir: bool                 # True when testClassesDirectory == build.outputDirectory
    surefire: PluginRuleConfig
    failsafe: PluginRuleConfig
    uncertainty_reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateInventoryRecord:
    """Full provenance record for a candidate (or excluded non-candidate) on a commit."""
    commit_sha: str
    module: str
    fqcn: str
    short_name: str
    candidate_id: str                # f"{module}::{fqcn}" - never collapses cross-module classes
    source_path: str
    test_framework: str
    plugin_scope: str
    static_status: str
    inventory_status: str
    included_in_inventory: bool
    exclusion_reason: str
    uncertainty_reason: str
    changed_in_commit: bool
    has_prior_history: bool
    categories: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildConfigAuditRecord:
    """Summary of CI + Maven build rules detected for a commit."""
    commit_sha: str
    ci_command: str
    active_profiles: Tuple[str, ...]
    active_modules: Tuple[str, ...]
    inactive_modules: Tuple[str, ...]
    n_poms: int
    n_surefire_configs: int
    n_failsafe_configs: int
    n_excluded_group_rules: int
    custom_test_source_modules: Tuple[str, ...]
    custom_test_classes_modules: Tuple[str, ...]
    uncertainty_reasons: Tuple[str, ...]
    source_tree_available: bool = True
    commit_inventory_status: str = COMMIT_STATUS_COMPLETE
    execution_contexts: Tuple[str, ...] = ()


@dataclass
class StaticCommitInventory:
    """Complete pre-execution inventory output for a single commit SHA."""
    commit_sha: str
    included_records: List[CandidateInventoryRecord]
    excluded_records: List[CandidateInventoryRecord]
    unresolved_records: List[CandidateInventoryRecord]
    build_audit: BuildConfigAuditRecord
    fqcn_to_records: Dict[str, List[CandidateInventoryRecord]]
    candidate_id_to_record: Dict[str, CandidateInventoryRecord]
    source_tree_available: bool = True
    commit_inventory_status: str = COMMIT_STATUS_COMPLETE
    external_deps_rules: Tuple[Tuple[str, PluginRuleConfig, str], ...] = ()

    def get_candidate_fqcns(self) -> List[str]:
        return sorted({r.fqcn for r in self.included_records})

    def get_candidate_ids(self) -> List[str]:
        return sorted(r.candidate_id for r in self.included_records)


# ---------------------------------------------------------------------------
# Fast Git Tree & Blob Store (strictly commit-scoped, zero future leakage)
# ---------------------------------------------------------------------------

def _is_interesting_path(path: str) -> bool:
    low = path.lower()
    if low == "pom.xml" or low.endswith("/pom.xml"):
        return True
    if low == ".travis.yml" or low.endswith("/.travis.yml"):
        return True
    if low.endswith((".java", ".scala", ".groovy", "travis.sh", "run-integration-tests.sh")):
        return True
    return False


class GitCommitTreeStore:
    """Fast, strictly commit-isolated Git tree and blob reader.

    Uses content-addressed ``blob_sha`` caching so unchanged source/POM blobs
    are parsed once across the commit timeline without ever reading future
    commits or CI execution logs.
    """

    def __init__(self, repo_dir: Path, max_cached_trees: int = 128) -> None:
        self.repo_dir = Path(repo_dir)
        self.max_cached_trees = max(16, int(max_cached_trees))
        self._deltas: Dict[str, Tuple[Optional[str], Dict[str, Optional[str]]]] = {}
        self._checkpoints: Dict[str, Dict[str, str]] = {}
        self._tree_lru: OrderedDict[str, Dict[str, str]] = OrderedDict()
        self._blob_cache: Dict[str, str] = {}
        self._batch_proc: Optional[subprocess.Popen[bytes]] = None

    def close(self) -> None:
        proc = self._batch_proc
        self._batch_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()

    def __del__(self) -> None:
        self.close()

    def _ensure_batch_proc(self) -> subprocess.Popen[bytes]:
        if self._batch_proc is None or self._batch_proc.poll() is not None:
            self._batch_proc = subprocess.Popen(
                ["git", f"--git-dir={self.repo_dir}", "cat-file", "--batch"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=-1,
            )
        return self._batch_proc

    def has_commit(self, sha: str) -> bool:
        if sha in self._tree_lru or sha in self._deltas or sha in self._checkpoints:
            return True
        res = subprocess.run(
            ["git", f"--git-dir={self.repo_dir}", "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True,
        )
        return res.returncode == 0

    def warm_deltas(
        self,
        commits_in_order: Sequence[str],
        first_parents: Dict[str, Optional[str]],
    ) -> None:
        """Bulk-extract commit file deltas via a single ``git diff-tree --stdin``.

        Chains adjacent commits in ``commits_in_order`` cleanly whenever a
        commit's direct Git parent is not in cache, eliminating thousands of
        per-commit ``ls-tree`` fallbacks on sampled CI timelines.
        """
        ordered_unique: List[str] = []
        seen_known: Set[str] = set(self._deltas.keys()) | set(self._checkpoints.keys())
        seen_in_req: Set[str] = set()
        for sha in commits_in_order:
            if sha in seen_known or sha in seen_in_req:
                continue
            seen_in_req.add(sha)
            ordered_unique.append(sha)

        if not ordered_unique:
            return

        # Verify commit existence in a single git cat-file --batch-check call
        chk_proc = subprocess.run(
            ["git", f"--git-dir={self.repo_dir}", "cat-file", "--batch-check"],
            input="\n".join(ordered_unique) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        valid_shas: List[str] = []
        if chk_proc.returncode == 0:
            for line in chk_proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "commit":
                    valid_shas.append(parts[0])
        else:
            valid_shas = [s for s in ordered_unique if self.has_commit(s)]

        if not valid_shas:
            return

        # Anchor valid_shas[0] with an explicit authoritative ls-tree snapshot
        # so delta reconstruction NEVER walks off the start of a sampled CI timeline.
        if valid_shas[0] not in self._checkpoints and valid_shas[0] not in self._tree_lru:
            self._checkpoints[valid_shas[0]] = self._read_ls_tree(valid_shas[0])

        seen_anchored: Set[str] = set(self._checkpoints.keys()) | set(self._tree_lru.keys()) | {valid_shas[0]}
        lines_in: List[str] = []
        pair_parent_map: Dict[str, Optional[str]] = {}
        prev_valid: str = valid_shas[0]
        for sha in valid_shas[1:]:
            p1 = first_parents.get(sha)
            base_ref = p1 if (p1 and p1 in seen_anchored) else prev_valid
            # IMPORTANT: `git diff-tree --stdin` with two commits diffs FROM the SECOND
            # commit TO the FIRST commit (`<new> <old>`) and prints `<new>` as header!
            lines_in.append(f"{sha} {base_ref}")
            pair_parent_map[sha] = base_ref
            seen_anchored.add(sha)
            prev_valid = sha

        for start in range(0, len(lines_in), 4000):
            chunk = lines_in[start:start + 4000]
            proc = subprocess.run(
                [
                    "git",
                    f"--git-dir={self.repo_dir}",
                    "diff-tree",
                    "-r",
                    "--no-renames",
                    "--no-abbrev",
                    "--stdin",
                ],
                input="\n".join(chunk) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                logger.warning("git diff-tree --stdin failed (rc=%d), falling back to on-demand ls-tree", proc.returncode)
                return

            cur_sha: Optional[str] = None
            cur_changes: Dict[str, Optional[str]] = {}
            for line in proc.stdout.splitlines():
                if not line:
                    continue
                if not line.startswith(":"):
                    if cur_sha is not None:
                        self._deltas[cur_sha] = (pair_parent_map.get(cur_sha), cur_changes)
                    cur_sha = line.split()[0].strip()
                    cur_changes = {}
                    continue
                meta, path = line.split("\t", 1)
                if not _is_interesting_path(path):
                    continue
                parts = meta.split()
                new_blob = parts[3]
                status = parts[4]
                if status.startswith("D") or new_blob == "0" * 40:
                    cur_changes[path] = None
                else:
                    cur_changes[path] = new_blob
            if cur_sha is not None:
                self._deltas[cur_sha] = (pair_parent_map.get(cur_sha), cur_changes)

    def get_tree(self, commit_sha: str) -> Dict[str, str]:
        """Return ``{path: blob_sha}`` for interesting files in ``commit_sha``."""
        if commit_sha in self._tree_lru:
            self._tree_lru.move_to_end(commit_sha)
            return self._tree_lru[commit_sha]

        if commit_sha in self._checkpoints:
            tree = dict(self._checkpoints[commit_sha])
            self._cache_tree(commit_sha, tree)
            return tree

        # Walk parent deltas backward up to 64 hops until an LRU/checkpoint hit
        chain: List[Tuple[str, Dict[str, Optional[str]]]] = []
        cursor: Optional[str] = commit_sha
        base_tree: Optional[Dict[str, str]] = None
        hops = 0
        while cursor is not None and hops < 64:
            if cursor in self._tree_lru:
                base_tree = dict(self._tree_lru[cursor])
                break
            if cursor in self._checkpoints:
                base_tree = dict(self._checkpoints[cursor])
                break
            delta = self._deltas.get(cursor)
            if delta is None:
                break
            p1, chg = delta
            chain.append((cursor, chg))
            cursor = p1
            hops += 1

        if base_tree is None:
            # Direct authoritative ls-tree at the target/ancestor commit
            target = cursor or commit_sha
            base_tree = self._read_ls_tree(target)
            if target == commit_sha:
                self._checkpoints[commit_sha] = base_tree
                self._cache_tree(commit_sha, base_tree)
                return base_tree
            self._checkpoints[target] = dict(base_tree)
            # Note: if cursor broke because delta wasn't fetched, chain ends at child of target
            if chain and chain[-1][0] == cursor:
                chain.pop()

        tree = dict(base_tree)
        for idx, (sha_step, chg) in enumerate(reversed(chain), 1):
            for path, bsha in chg.items():
                if bsha is None:
                    tree.pop(path, None)
                else:
                    tree[path] = bsha
            if idx % 32 == 0 and sha_step not in self._checkpoints:
                self._checkpoints[sha_step] = dict(tree)

        self._cache_tree(commit_sha, tree)
        return tree

    def _read_ls_tree(self, sha: str) -> Dict[str, str]:
        proc = subprocess.run(
            ["git", f"--git-dir={self.repo_dir}", "ls-tree", "-r", "--no-abbrev", sha],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise KeyError(f"Commit {sha} not found in git repo {self.repo_dir}")
        tree: Dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            if not _is_interesting_path(path):
                continue
            parts = meta.split()
            if len(parts) >= 3 and parts[1] == "blob":
                tree[path] = parts[2]
        return tree

    def _cache_tree(self, sha: str, tree: Dict[str, str]) -> None:
        self._tree_lru[sha] = tree
        self._tree_lru.move_to_end(sha)
        while len(self._tree_lru) > self.max_cached_trees:
            self._tree_lru.popitem(last=False)

    def read_blobs(self, blob_shas: Iterable[str]) -> Dict[str, str]:
        """Batch-fetch missing blob contents via persistent ``git cat-file --batch``.

        Writes and reads one object per request/response exchange on the open
        pipe so Windows pipe buffers can never deadlock regardless of blob size.
        """
        blob_list = list(blob_shas)
        missing = sorted({b for b in blob_list if b and b not in self._blob_cache})
        if missing:
            proc = self._ensure_batch_proc()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                for bsha in missing:
                    proc.stdin.write((bsha + "\n").encode("utf-8"))
                    proc.stdin.flush()
                    hdr_line = proc.stdout.readline()
                    if not hdr_line:
                        break
                    hdr = hdr_line.decode("utf-8", errors="replace").strip()
                    if hdr.endswith("missing"):
                        continue
                    parts = hdr.split()
                    if len(parts) < 3:
                        continue
                    size = int(parts[-1])
                    rem = size
                    buf_parts: List[bytes] = []
                    while rem > 0:
                        part = proc.stdout.read(rem)
                        if not part:
                            break
                        buf_parts.append(part)
                        rem -= len(part)
                    proc.stdout.read(1)  # trailing LF after blob payload
                    self._blob_cache[bsha] = b"".join(buf_parts).decode("utf-8", errors="replace")
            except Exception:
                self.close()
                raise
        return {b: self._blob_cache.get(b, "") for b in blob_list}


class MemoryCommitTreeStore:
    """In-memory commit tree store for synthetic unit tests & local workspaces."""

    def __init__(self, trees_by_commit: Dict[str, Dict[str, str]]) -> None:
        self._trees: Dict[str, Dict[str, str]] = {}
        self._blobs: Dict[str, str] = {}
        for sha, files in trees_by_commit.items():
            tmap: Dict[str, str] = {}
            for rel_path, content in files.items():
                norm = rel_path.replace("\\", "/").lstrip("/")
                bkey = f"{sha}::{norm}"
                tmap[norm] = bkey
                self._blobs[bkey] = content
            self._trees[sha] = tmap

    def has_commit(self, sha: str) -> bool:
        return sha in self._trees

    def warm_deltas(
        self,
        commits_in_order: Sequence[str],
        first_parents: Dict[str, Optional[str]],
    ) -> None:
        return

    def get_tree(self, commit_sha: str) -> Dict[str, str]:
        if commit_sha not in self._trees:
            raise KeyError(f"Unknown synthetic source tree for commit {commit_sha}")
        return self._trees[commit_sha]

    def read_blobs(self, blob_shas: Iterable[str]) -> Dict[str, str]:
        blob_list = list(blob_shas)
        return {b: self._blobs.get(b, "") for b in blob_list}


# ---------------------------------------------------------------------------
# Static Java / Scala / Groovy Test Source Analyzer
# ---------------------------------------------------------------------------

_COMMENT_OR_STR_RE = re.compile(
    r'/\*[\s\S]*?\*/'          # block comment
    r'|//[^\n]*'                # line comment
    r'|"""[\s\S]*?"""'          # multi-line string (Scala/Groovy/Java15+)
    r'|"(?:\\.|[^"\\\n])*"'     # normal double-quoted string
    r"|'(?:\\.|[^'\\\n])*'",    # char/single-quoted literal
    re.MULTILINE,
)

def _strip_comments_preserve_strings_for_annotations(src: str) -> str:
    """Remove comments while keeping string literals intact (needed for @Tag(\"...\"))."""
    out: List[str] = []
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*") or tok.startswith("//"):
            return " "
        return tok
    return _COMMENT_OR_STR_RE.sub(_repl, src)


def _strip_comments_and_strings(src: str) -> str:
    """Replace comments and string contents so identifiers inside strings don't match."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("/*") or tok.startswith("//"):
            return " "
        if tok.startswith('"""'):
            return '""'
        return '"STR"' if tok.startswith('"') else "'C'"
    return _COMMENT_OR_STR_RE.sub(_repl, src)


def _resolve_type_name(
    raw_name: str,
    package_name: str,
    imports: Tuple[str, ...],
) -> str:
    clean = raw_name.strip()
    if clean.endswith(".class"):
        clean = clean[:-6]
    if clean.endswith("classOf["):
        clean = clean[8:].rstrip("]")
    if "." in clean:
        return clean
    for imp in imports:
        if imp.endswith("." + clean):
            return imp
    return f"{package_name}.{clean}" if package_name else clean


def analyze_jvm_test_source(path: str, content: str) -> ParsedSourceInfo:
    """Analyze a JVM test source file statically without executing code."""
    norm = path.replace("\\", "/")
    ext = Path(norm).suffix.lower()
    stem = Path(norm).stem

    cleaned_with_str = _strip_comments_preserve_strings_for_annotations(content)
    cleaned = _strip_comments_and_strings(content)

    m_pkg = re.search(r"^\s*package\s+([a-zA-Z_][a-zA-Z0-9_.]*)", cleaned, re.M)
    package_name = m_pkg.group(1) if m_pkg else ""
    fqcn = f"{package_name}.{stem}" if package_name else stem

    imports = tuple(
        m.group(1)
        for m in re.finditer(r"^\s*import\s+(?:static\s+)?([a-zA-Z0-9_.*]+)", cleaned, re.M)
    )

    # Primary type declaration matching filename stem (locate first so we distinguish
    # class-level @Category/@Tag vs method-level @Category/@Tag inside the class body).
    decl_pat = re.compile(
        r"\b(?P<mods>(?:(?:public|protected|private|abstract|final|static|strictfp|sealed|case)\s+)*)"
        r"(?P<kind>@interface|interface|enum|class|trait|object)\s+"
        + re.escape(stem)
        + r"(?:\s*<[^>]*>|\s*\[[^\]]*\])?"
        r"(?P<header>[^{;]*)\{",
        re.MULTILINE,
    )
    m_decl = decl_pat.search(cleaned)
    if m_decl is None:
        # Fallback: first top-level declaration
        m_decl = re.search(
            r"\b(?P<mods>(?:(?:public|protected|private|abstract|final|static|strictfp|sealed|case)\s+)*)"
            r"(?P<kind>@interface|interface|enum|class|trait|object)\s+([A-Za-z_]\w*)(?P<header>[^{;]*)\{",
            cleaned,
        )

    decl_pos = m_decl.start() if m_decl is not None else len(cleaned)
    header_part = cleaned[:decl_pos]
    header_part_str = cleaned_with_str[: min(len(cleaned_with_str), decl_pos)]

    # Parse class-level vs method-level @Category(...) and @Tag("...") groups
    class_cats: List[str] = []
    method_cats: List[str] = []
    for m_cat in re.finditer(r"@(?:[\w.]*\.)?Category\s*\(\s*([^)]+)\)", cleaned):
        arg = m_cat.group(1).strip().strip("{}")
        target_list = class_cats if m_cat.start() < decl_pos else method_cats
        for part in arg.split(","):
            p = part.strip()
            if p:
                target_list.append(_resolve_type_name(p, package_name, imports))
    for m_tag in re.finditer(r'@(?:[\w.]*\.)?Tag\s*\(\s*"([^"]+)"\s*\)', cleaned_with_str):
        target_list = class_cats if m_tag.start() < len(header_part_str) and m_tag.group(0) in header_part_str else method_cats
        target_list.append(m_tag.group(1).strip())
    category_groups = tuple(dict.fromkeys(class_cats))
    method_category_groups = tuple(dict.fromkeys(method_cats))

    # Parse @SuiteClasses / @Suite.SuiteClasses member test classes
    suite_members: List[str] = []
    for m_sc in re.finditer(r"@(?:[\w.]*\.)?(?:Suite\.)?SuiteClasses\s*\(\s*\{?([^})]+)\}?\s*\)", header_part + "\n" + cleaned):
        for part in m_sc.group(1).split(","):
            raw_cls = part.strip()
            if raw_cls:
                suite_members.append(_resolve_type_name(raw_cls, package_name, imports))
    suite_classes = tuple(dict.fromkeys(suite_members))

    has_class_ignore = bool(
        re.search(
            r"@(?:org\.junit\.)?(?:Ignore|Disabled)\b[^{;]*\b(?:class|interface|object)\s+"
            + re.escape(stem)
            + r"\b",
            cleaned,
        )
    )

    is_abstract = False
    is_iface_or_enum = False
    type_kind = "unknown"
    superclass_raw: Optional[str] = None
    if m_decl:
        mods = m_decl.group("mods") or ""
        kind = m_decl.group("kind")
        header = m_decl.group("header") or ""
        if ext == ".scala":
            type_kind = "scala_trait_or_object" if kind in ("trait", "interface") else "scala"
        elif ext == ".groovy":
            type_kind = "groovy" if kind == "class" else kind
        else:
            type_kind = "annotation" if kind == "@interface" else kind
        is_iface_or_enum = kind in ("interface", "@interface", "enum", "trait")
        is_abstract = bool(re.search(r"\babstract\b", mods))
        m_ext = re.search(r"\bextends\s+([A-Za-z_][A-Za-z0-9_.$]*)", header)
        if m_ext:
            superclass_raw = m_ext.group(1)

    has_junit5 = bool(
        re.search(
            r"org\.junit\.jupiter\.|@(?:[\w.]*\.)?(?:ParameterizedTest|RepeatedTest|TestFactory|TestTemplate|ExtendWith)\b",
            cleaned,
        )
    )
    has_testng = bool(re.search(r"org\.testng\.|@org\.testng\.annotations\.Test\b", cleaned))
    has_test_ann = bool(
        re.search(
            r"@(?:[\w.]*\.)?(?:Test|ParameterizedTest|RepeatedTest|TestFactory|TestTemplate)\b",
            cleaned,
        )
    )
    has_runwith = bool(
        re.search(r"@(?:[\w.]*\.)?(?:RunWith|ExtendWith)\b", cleaned)
    )
    has_junit3_methods = bool(
        re.search(r"\bpublic\s+static\s+(?:[\w.]*\.)?Test\s+suite\s*\(", cleaned)
        or (
            superclass_raw is not None
            and superclass_raw.split(".")[-1] in ("TestCase", "JUnitTestCase", "RepositoryTestBase")
        )
    )

    has_scalatest = False
    has_spock = False
    if ext == ".scala":
        has_scalatest = bool(
            (superclass_raw and superclass_raw.split(".")[-1] in _SCALATEST_BASES)
            or re.search(r"org\.scalatest\.", cleaned)
        )
    if ext == ".groovy":
        has_spock = bool(
            (superclass_raw and superclass_raw.split(".")[-1] == "Specification")
            or re.search(r"spock\.lang\.Specification", cleaned)
        )

    framework = "unknown"
    if has_junit5:
        framework = "junit5"
    elif has_testng:
        framework = "testng"
    elif has_scalatest:
        framework = "scalatest"
    elif has_spock:
        framework = "spock"
    elif has_junit3_methods:
        framework = "junit3"
    elif has_test_ann or has_runwith:
        framework = "junit4"

    return ParsedSourceInfo(
        fqcn=fqcn,
        short_name=stem,
        package_name=package_name,
        type_kind=type_kind,
        is_abstract=is_abstract,
        is_interface_or_enum=is_iface_or_enum,
        superclass_raw=superclass_raw,
        imports=imports,
        category_groups=category_groups,
        method_category_groups=method_category_groups,
        suite_classes=suite_classes,
        has_direct_test_annotations=has_test_ann,
        has_runwith=has_runwith,
        has_junit3_test_methods=has_junit3_methods,
        has_scalatest_base=has_scalatest,
        has_spock_base=has_spock,
        test_framework=framework,
        has_class_ignore=has_class_ignore,
    )


# ---------------------------------------------------------------------------
# Maven POM & Travis CI Config Parser (blob_sha cacheable)
# ---------------------------------------------------------------------------

def _strip_xml_ns(root: ET.Element) -> ET.Element:
    for elem in root.iter():
        if isinstance(elem.tag, str) and "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]
    return root


def _xml_text(elem: Optional[ET.Element], default: str = "") -> str:
    if elem is None or elem.text is None:
        return default
    return elem.text.strip()


def _parse_bool_str(val: str) -> Optional[bool]:
    v = val.strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    return None


@dataclass(frozen=True)
class MavenProfileActivation:
    """Structured Maven ``<activation>`` block preserving AND-condition semantics."""
    active_by_default: bool = False
    jdk: str = ""
    # Each entry: (clean_prop_name, expected_val_or_None_if_omitted, name_starts_with_bang)
    properties: Tuple[Tuple[str, Optional[str], bool], ...] = ()
    unsupported_conditions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedPomData:
    """Raw structured metadata parsed from one ``pom.xml`` blob."""
    group_id: str
    artifact_id: str
    packaging: str
    parent_group_id: str
    parent_artifact_id: str
    parent_relative_path: str
    properties: Tuple[Tuple[str, str], ...]
    default_modules: Tuple[str, ...]
    profiles: Tuple[Tuple[str, MavenProfileActivation, Tuple[Tuple[str, str], ...], Tuple[str, ...], Dict[str, Any]], ...]
    test_source_directory: str
    build_plugins: Dict[str, Any]
    plugin_mgmt: Dict[str, Any]


def _extract_plugin_configs_from_build(build_elem: Optional[ET.Element]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plugins: Dict[str, Any] = {}
    mgmt: Dict[str, Any] = {}
    if build_elem is None:
        return plugins, mgmt

    def _read_plugin_list(parent_el: Optional[ET.Element]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if parent_el is None:
            return out
        for pl in parent_el.findall("plugin"):
            aid = _xml_text(pl.find("artifactId"))
            if aid not in ("maven-surefire-plugin", "maven-failsafe-plugin"):
                continue
            cfg_el = pl.find("configuration")
            cfg_dict = _parse_plugin_configuration(cfg_el)
            exec_goals: List[str] = []
            exec_cfgs: List[Dict[str, Any]] = []
            execs_el = pl.find("executions")
            if execs_el is not None:
                for ex in execs_el.findall("execution"):
                    goals_el = ex.find("goals")
                    if goals_el is not None:
                        exec_goals.extend(_xml_text(g) for g in goals_el.findall("goal") if _xml_text(g))
                    ex_cfg = ex.find("configuration")
                    if ex_cfg is not None:
                        exec_cfgs.append(_parse_plugin_configuration(ex_cfg))
            out[aid] = {
                "config": cfg_dict,
                "goals": tuple(exec_goals),
                "exec_configs": tuple(exec_cfgs),
            }
        return out

    plugins = _read_plugin_list(build_elem.find("plugins"))
    pm_el = build_elem.find("pluginManagement")
    if pm_el is not None:
        mgmt = _read_plugin_list(pm_el.find("plugins"))
    return plugins, mgmt


def _parse_plugin_configuration(cfg_el: Optional[ET.Element]) -> Dict[str, Any]:
    if cfg_el is None:
        return {}
    out: Dict[str, Any] = {}
    for tag in ("skipTests", "skip", "skipITs", "test", "testClassesDirectory"):
        el = cfg_el.find(tag)
        if el is not None:
            out[tag] = _xml_text(el)
    for tag, child_tag in (
        ("includes", "include"),
        ("excludes", "exclude"),
        ("dependenciesToScan", "dependency"),
    ):
        parent = cfg_el.find(tag)
        if parent is not None:
            vals = [_xml_text(c) for c in parent.findall(child_tag) if _xml_text(c)]
            out[tag] = tuple(vals)
    for tag in ("groups", "excludedGroups"):
        el = cfg_el.find(tag)
        if el is not None:
            txt = _xml_text(el)
            out[tag] = tuple(x.strip() for x in re.split(r"[,\s]+", txt) if x.strip()) if txt else ()
    return out


def parse_pom_xml(content: str) -> Optional[ParsedPomData]:
    """Parse one ``pom.xml`` into immutable metadata."""
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return None
    _strip_xml_ns(root)

    parent_el = root.find("parent")
    p_gid = _xml_text(parent_el.find("groupId")) if parent_el is not None else ""
    p_aid = _xml_text(parent_el.find("artifactId")) if parent_el is not None else ""
    p_rel = _xml_text(parent_el.find("relativePath"), "../pom.xml") if parent_el is not None else "../pom.xml"

    gid = _xml_text(root.find("groupId")) or p_gid
    aid = _xml_text(root.find("artifactId"))
    pkg = _xml_text(root.find("packaging"), "jar")

    props: List[Tuple[str, str]] = []
    props_el = root.find("properties")
    if props_el is not None:
        for ch in list(props_el):
            if isinstance(ch.tag, str):
                props.append((ch.tag, _xml_text(ch)))

    mods_el = root.find("modules")
    mods = tuple(_xml_text(m) for m in mods_el.findall("module") if _xml_text(m)) if mods_el is not None else ()

    build_el = root.find("build")
    test_src_dir = _xml_text(build_el.find("testSourceDirectory")) if build_el is not None else ""
    b_plugs, b_mgmt = _extract_plugin_configs_from_build(build_el)

    profiles_list = []
    profs_el = root.find("profiles")
    if profs_el is not None:
        for prof in profs_el.findall("profile"):
            pid = _xml_text(prof.find("id"))
            act_el = prof.find("activation")
            act_default = False
            act_jdk = ""
            act_props: List[Tuple[str, Optional[str], bool]] = []
            act_unsupported: List[str] = []
            if act_el is not None:
                act_default = _xml_text(act_el.find("activeByDefault")).lower() == "true"
                act_jdk = _xml_text(act_el.find("jdk"))
                for pr_el in act_el.findall("property"):
                    raw_pname = _xml_text(pr_el.find("name"))
                    if not raw_pname:
                        continue
                    pneg = raw_pname.startswith("!")
                    clean_pname = raw_pname[1:].strip() if pneg else raw_pname
                    val_el = pr_el.find("value")
                    pval: Optional[str] = _xml_text(val_el) if val_el is not None else None
                    act_props.append((clean_pname, pval, pneg))
                if act_el.find("os") is not None:
                    act_unsupported.append("os")
                if act_el.find("file") is not None:
                    act_unsupported.append("file")
            activation = MavenProfileActivation(
                active_by_default=act_default,
                jdk=act_jdk,
                properties=tuple(act_props),
                unsupported_conditions=tuple(act_unsupported),
            )
            p_props: List[Tuple[str, str]] = []
            pp_el = prof.find("properties")
            if pp_el is not None:
                for ch in list(pp_el):
                    if isinstance(ch.tag, str):
                        p_props.append((ch.tag, _xml_text(ch)))
            pm_el = prof.find("modules")
            p_mods = tuple(_xml_text(m) for m in pm_el.findall("module") if _xml_text(m)) if pm_el is not None else ()
            pb_plugs, _ = _extract_plugin_configs_from_build(prof.find("build"))
            profiles_list.append((pid, activation, tuple(p_props), p_mods, pb_plugs))

    return ParsedPomData(
        group_id=gid,
        artifact_id=aid,
        packaging=pkg,
        parent_group_id=p_gid,
        parent_artifact_id=p_aid,
        parent_relative_path=p_rel,
        properties=tuple(props),
        default_modules=mods,
        profiles=tuple(profiles_list),
        test_source_directory=test_src_dir,
        build_plugins=b_plugs,
        plugin_mgmt=b_mgmt,
    )


def _substitute_props(val: str, props: Dict[str, str]) -> Tuple[str, List[str]]:
    """Substitute ``${key}`` Maven properties, recording unresolved tokens."""
    unresolved: List[str] = []

    def _repl(m: re.Match[str]) -> str:
        key = m.group(1)
        if key in props:
            return props[key]
        unresolved.append(f"${{{key}}}")
        return m.group(0)

    prev = val
    for _ in range(4):
        nxt = re.sub(r"\$\{([^}]+)\}", _repl, prev)
        if nxt == prev:
            break
        prev = nxt
    return prev, unresolved


def _normalize_jdk_version_tuple(raw: str) -> Optional[Tuple[int, ...]]:
    """Normalize JDK version strings like 'openjdk7', '1.6.0_45', '8', '11' into comparable tuples."""
    clean = raw.strip().lower()
    if not clean:
        return None
    clean = re.sub(r"^(?:openjdk|oraclejdk|ibmjdk|zulu|temurin|corretto|java|jdk)[-_ ]*", "", clean)
    nums = [int(x) for x in re.findall(r"\d+", clean)]
    if not nums:
        return None
    # Align Maven Java <= 8 1.X notation (e.g. '1.6' and '6' -> (6, ...)) while keeping Java 9+ as (9, ...)
    if nums[0] == 1 and len(nums) >= 2 and nums[1] <= 8:
        nums = nums[1:]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:4])


def _split_top_level_commas(spec: str) -> List[str]:
    """Split Maven version-range comma alternatives while preserving commas inside brackets/parens."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in spec:
        if ch in "[(":
            depth += 1
        elif ch in "])" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                parts.append(tok)
            buf = []
        else:
            buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        parts.append(tok)
    return parts


def _jdk_matches_maven_spec(spec: str, jdk_versions: Sequence[str]) -> bool:
    """Evaluate Maven ``<activation><jdk>...</jdk></activation>`` including version ranges."""
    raw_spec = spec.strip()
    if not raw_spec or not jdk_versions:
        return False

    neg_spec = False
    if raw_spec.startswith("!") and "[" not in raw_spec and "(" not in raw_spec:
        neg_spec = True
        raw_spec = raw_spec[1:].strip()

    alternatives = _split_top_level_commas(raw_spec)
    if not alternatives:
        return False

    def _single_ver_matches(cand_raw: str) -> bool:
        cand_tup = _normalize_jdk_version_tuple(cand_raw)
        if cand_tup is None:
            return False
        cand_clean = cand_raw.strip().lower()
        for alt in alternatives:
            if (alt.startswith("[") or alt.startswith("(")) and (alt.endswith("]") or alt.endswith(")")):
                inc_left = alt.startswith("[")
                inc_right = alt.endswith("]")
                inner = alt[1:-1].strip()
                if "," in inner:
                    low_s, high_s = [p.strip() for p in inner.split(",", 1)]
                else:
                    # Exact singleton range e.g. [1.7]
                    low_s, high_s = inner, inner
                    if not (inc_left and inc_right):
                        continue
                ok_low = True
                if low_s:
                    low_t = _normalize_jdk_version_tuple(low_s)
                    if low_t is None:
                        continue
                    ok_low = (cand_tup >= low_t) if inc_left else (cand_tup > low_t)
                ok_high = True
                if high_s:
                    high_t = _normalize_jdk_version_tuple(high_s)
                    if high_t is None:
                        continue
                    ok_high = (cand_tup <= high_t) if inc_right else (cand_tup < high_t)
                if ok_low and ok_high:
                    return True
            else:
                alt_norm = _normalize_jdk_version_tuple(alt)
                if cand_clean == alt.lower() or cand_clean.startswith(alt.lower()) or (
                    alt_norm is not None and cand_tup == alt_norm
                ):
                    return True
        return False

    matched_any = any(_single_ver_matches(jv) for jv in jdk_versions)
    return (not matched_any) if neg_spec else matched_any


def _is_maven_profile_active(
    pid: str,
    act: MavenProfileActivation,
    active_profiles: Sequence[str],
    deactivated_profiles: Sequence[str],
    activation_props: Dict[str, str],
    jdk_versions: Sequence[str],
) -> bool:
    """Evaluate explicit CLI profiles and structured Maven ``<activation>`` rules (AND semantics)."""
    if pid in deactivated_profiles or f"!{pid}" in active_profiles:
        return False
    if pid in active_profiles:
        return True

    has_cond = bool(act.jdk or act.properties or act.unsupported_conditions)
    if not has_cond:
        return bool(act.active_by_default)

    if act.unsupported_conditions:
        return False

    if act.jdk and not _jdk_matches_maven_spec(act.jdk, jdk_versions):
        return False

    for pname, pval, pneg in act.properties:
        sys_val = activation_props.get(pname)
        is_set = sys_val is not None and str(sys_val).strip() != ""
        if pval is None:
            # Maven PropertyProfileActivator: !name active iff property not set/empty
            ok = (not is_set) if pneg else is_set
        elif pval.startswith("!"):
            expected_not = pval[1:]
            ok = (sys_val is None or str(sys_val).strip() != expected_not)
            if pneg:
                ok = not ok
        else:
            ok = (sys_val is not None and str(sys_val).strip() == pval)
            if pneg:
                ok = not ok
        if not ok:
            return False

    return True


@dataclass(frozen=True)
class TravisExecutionContext:
    """One resolved CI build/matrix execution context (never bleeds flags across matrix jobs)."""
    label: str
    is_maven: bool
    ci_command: str
    active_profiles: Tuple[str, ...] = ()
    deactivated_profiles: Tuple[str, ...] = ()
    cli_properties: Tuple[Tuple[str, str], ...] = ()
    root_workdir: str = "."
    runs_failsafe: bool = False
    unresolved_reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TravisBuildProfile:
    """CI command & active Maven profile context inferred from ``.travis.yml``."""
    ci_command: str
    active_profiles: Tuple[str, ...]
    cli_properties: Tuple[Tuple[str, str], ...]
    root_workdir: str                # "." normally, or "deeplearning4j-parent" if cd'd
    runs_failsafe: bool
    uncertainty_reasons: Tuple[str, ...]
    extra_reactors: Tuple[str, ...] = ()  # e.g. SonarQube's separate ./it reactor
    jdk_versions: Tuple[str, ...] = ()    # normalized Java versions e.g. ("1.6", "1.7")
    execution_contexts: Tuple[TravisExecutionContext, ...] = ()


def _parse_env_assignments(expr: str) -> Dict[str, str]:
    """Parse ``KEY=VAL KEY2="VAL 2"`` assignments cleanly from a Travis env line."""
    out: Dict[str, str] = {}
    for m in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)=("([^"]*)"|\'([^\']*)\'|([^\s]+))', expr):
        k = m.group(1)
        v = m.group(3) if m.group(3) is not None else (m.group(4) if m.group(4) is not None else m.group(5))
        out[k] = v
    return out


def _expand_shell_vars(cmd: str, env_vars: Dict[str, str]) -> str:
    """Expand ``$VAR``, ``${VAR}``, and ``${VAR:-default}`` using current context env_vars."""
    def _repl(m: re.Match[str]) -> str:
        braced_name = m.group(1)
        braced_def = m.group(2)
        plain_name = m.group(3)
        if braced_name:
            if braced_name in env_vars:
                return env_vars[braced_name]
            if braced_def is not None:
                return braced_def.strip("'\"")
            return m.group(0)
        if plain_name and plain_name in env_vars:
            return env_vars[plain_name]
        return m.group(0)

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)", _repl, cmd)


def _extract_mvn_flags(cmd: str) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[Tuple[str, str], ...], bool]:
    """Extract Maven ``-P`` profiles, ``-P!`` deactivations, ``-D`` properties, and lifecycle."""
    profiles: List[str] = []
    deactivated: List[str] = []
    cli_props: Dict[str, str] = {}
    for m_p in re.finditer(r"(?:^|\s)-P\s*([A-Za-z0-9_,.\-!]+)", cmd):
        for p in m_p.group(1).split(","):
            p_clean = p.strip()
            if not p_clean:
                continue
            if p_clean.startswith("!"):
                dp = p_clean[1:].strip()
                if dp and dp not in deactivated:
                    deactivated.append(dp)
            elif p_clean not in profiles:
                profiles.append(p_clean)
    for m_d in re.finditer(r'(?:^|\s)-D([A-Za-z0-9_.-]+)(?:=("([^"]*)"|\'([^\']*)\'|([^\s]+)))?', cmd):
        k = m_d.group(1)
        if m_d.group(2) is None:
            v = "true"
        else:
            v = m_d.group(3) if m_d.group(3) is not None else (m_d.group(4) if m_d.group(4) is not None else m_d.group(5))
        cli_props[k] = v
    runs_failsafe = any(tok in cmd for tok in ("verify", "install", "failsafe", "integration-test", "deploy"))
    return tuple(profiles), tuple(deactivated), tuple(sorted(cli_props.items())), runs_failsafe


def _eval_shell_if_condition(cond_str: str, env_vars: Dict[str, str]) -> Optional[bool]:
    """Evaluate simple deterministic ``[ "$VAR" == "val" ]`` clauses; None if runtime-dependent."""
    clauses = [c.strip() for c in cond_str.split("&&")]
    results: List[Optional[bool]] = []
    for cl in clauses:
        # Ignore runtime CI secret/PR guards like [ -n "$GITHUB_TOKEN" ] when matrix checks need to pass
        if any(rt in cl for rt in ("GITHUB_TOKEN", "SONAR_GITHUB_OAUTH", "SONAR_TOKEN", "TRAVIS_PULL_REQUEST")):
            results.append(None)
            continue
        m_eq = re.search(r'"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?"\s*(==|=|!=)\s*"([^"]*)"', cl)
        if m_eq:
            var, op, lit = m_eq.group(1), m_eq.group(2), m_eq.group(3)
            if var not in env_vars:
                results.append(None)
            else:
                eq = env_vars[var] == lit
                results.append(eq if op in ("=", "==") else (not eq))
            continue
        results.append(None)
    if any(r is False for r in results):
        return False
    if all(r is True for r in results):
        return True
    return None


def _select_shell_case_lines(script_text: str, env_vars: Dict[str, str]) -> Tuple[List[str], Set[str]]:
    """Return top-level + ONLY matching ``case ... esac`` & non-contradicted ``if`` lines for ``env_vars``."""
    joined = re.sub(r"\\\r?\n", " ", script_text)
    raw_lines = joined.splitlines()

    # Collect local bash helper functions so local helper calls inline cleanly
    # instead of being misclassified as unknown external travis-utils functions.
    local_funcs: Set[str] = set()
    local_func_bodies: Dict[str, List[str]] = {}
    cur_fn_name: Optional[str] = None
    func_depth = 0
    for ln in raw_lines:
        s_fn = ln.strip()
        if cur_fn_name is None:
            mf = re.match(r"^(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*\))?\s*\{(.*)$", s_fn)
            if mf:
                fname = mf.group(1)
                local_funcs.add(fname)
                local_func_bodies[fname] = []
                cur_fn_name = fname
                func_depth = s_fn.count("{") - s_fn.count("}")
                rest_fn = mf.group(2).strip()
                if func_depth <= 0:
                    body_line = rest_fn.rstrip("}").strip()
                    if body_line:
                        local_func_bodies[fname].append(body_line)
                    cur_fn_name = None
                    func_depth = 0
                elif rest_fn:
                    local_func_bodies[fname].append(rest_fn)
        else:
            func_depth += s_fn.count("{") - s_fn.count("}")
            if func_depth <= 0:
                body_line = s_fn.rstrip("}").strip()
                if body_line:
                    local_func_bodies[cur_fn_name].append(body_line)
                cur_fn_name = None
                func_depth = 0
            elif s_fn and not s_fn.startswith("#"):
                local_func_bodies[cur_fn_name].append(s_fn)

    # First pass: extract top-level statements (outside function definitions) + matching case lines
    out_lines: List[str] = []
    func_depth = 0
    in_case = False
    case_var = ""
    case_matched_already = False
    cur_arm_active = False

    candidate_lines: List[str] = []
    for raw in raw_lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if not in_case and re.match(r"^(?:function\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(?:\(\s*\))?\s*\{", s):
            func_depth = s.count("{") - s.count("}")
            continue
        if func_depth > 0:
            func_depth += s.count("{") - s.count("}")
            continue

        m_case = re.match(r'^case\s+"?\$([A-Za-z_][A-Za-z0-9_]*)"?\s+in\b', s)
        if m_case:
            in_case = True
            case_var = m_case.group(1)
            case_matched_already = False
            cur_arm_active = False
            continue
        if in_case:
            if s == "esac":
                in_case = False
                cur_arm_active = False
                continue
            if s == ";;":
                cur_arm_active = False
                continue
            m_arm = re.match(r"^([^()]+)\)\s*(.*)$", s)
            if m_arm and not cur_arm_active and not s.startswith(("if ", "mvn ", "./", "export ")):
                pats = [p.strip().strip("'\"") for p in m_arm.group(1).split("|")]
                var_val = env_vars.get(case_var, "")
                if not case_matched_already and (var_val in pats or ("*" in pats)):
                    cur_arm_active = True
                    case_matched_already = True
                    rest = m_arm.group(2).strip()
                    if rest.endswith(";;"):
                        rest_body = rest[:-2].strip()
                        if rest_body:
                            candidate_lines.append(rest_body)
                        cur_arm_active = False
                    elif rest and rest != ";;":
                        candidate_lines.append(rest)
                continue
            if cur_arm_active:
                if s.endswith(";;"):
                    s_body = s[:-2].strip()
                    if s_body:
                        candidate_lines.append(s_body)
                    cur_arm_active = False
                else:
                    candidate_lines.append(s)
        else:
            candidate_lines.append(s)

    # Filter deterministic `if / else / fi` branches cleanly and expand local helper calls
    if_stack: List[Optional[bool]] = []  # True=take branch, False=skip branch, None=runtime uncertain
    for s in candidate_lines:
        if s.startswith("if "):
            res = _eval_shell_if_condition(s, env_vars)
            if_stack.append(res)
            continue
        if s.startswith("elif "):
            if if_stack:
                prev = if_stack[-1]
                if prev is True:
                    if_stack[-1] = False
                else:
                    if_stack[-1] = _eval_shell_if_condition(s, env_vars)
            continue
        if s == "else":
            if if_stack:
                prev = if_stack[-1]
                if prev is False:
                    if_stack[-1] = True
                elif prev is True:
                    if_stack[-1] = False
                else:
                    if_stack[-1] = True
            continue
        if s == "fi":
            if if_stack:
                if_stack.pop()
            continue

        if any(st is False for st in if_stack):
            continue
        first_tok = s.split()[0] if s.split() else ""
        if first_tok in local_func_bodies and local_func_bodies[first_tok]:
            out_lines.extend(local_func_bodies[first_tok])
        else:
            out_lines.append(s)
    return out_lines, local_funcs


def parse_travis_ci_config(
    travis_yml: Optional[str],
    travis_sh: Optional[str] = None,
    run_it_sh: Optional[str] = None,
    available_poms: Optional[Set[str]] = None,
) -> TravisBuildProfile:
    """Parse ``.travis.yml`` + referenced CI shell scripts cleanly with per-matrix context isolation."""
    available_poms = available_poms or set()
    uncertainty: List[str] = []
    extra_reactors: List[str] = []

    if not travis_yml:
        default_ctx = TravisExecutionContext(
            label="default",
            is_maven=True,
            ci_command="mvn test (default)",
            root_workdir=".",
            runs_failsafe=False,
        )
        return TravisBuildProfile(
            ci_command="mvn test (default)",
            active_profiles=(),
            cli_properties=(),
            root_workdir=".",
            runs_failsafe=False,
            uncertainty_reasons=("missing_travis_yml",),
            execution_contexts=(default_ctx,),
        )

    # Extract script / before_script / jdk / env sections without requiring PyYAML
    script_lines: List[str] = []
    before_lines: List[str] = []
    jdk_lines: List[str] = []
    env_global: Dict[str, str] = {}
    env_matrix_raw: List[str] = []
    section: Optional[str] = None
    env_sub: Optional[str] = None
    for raw in travis_yml.splitlines():
        line = re.sub(r"(?:^|\s)#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        m_top = re.match(r"^([a-zA-Z0-9_]+)\s*:\s*(.*)$", line)
        if m_top and not line.startswith(" "):
            section = m_top.group(1)
            env_sub = None
            val = m_top.group(2).strip()
            if val:
                if section == "script":
                    script_lines.append(val)
                elif section == "before_script":
                    before_lines.append(val)
                elif section == "jdk":
                    jdk_lines.append(val)
                elif section == "env":
                    env_matrix_raw.append(val)
        elif section in ("script", "before_script", "jdk"):
            item = line.strip().lstrip("-").strip()
            if section == "script":
                script_lines.append(item)
            elif section == "before_script":
                before_lines.append(item)
            elif section == "jdk":
                jdk_lines.append(item)
        elif section == "env":
            stripped = line.strip()
            if stripped.startswith("global:"):
                env_sub = "global"
            elif stripped.startswith("matrix:"):
                env_sub = "matrix"
            elif stripped.startswith("-"):
                item = stripped.lstrip("-").strip()
                if item.startswith("secure:"):
                    continue
                if env_sub == "global":
                    env_global.update(_parse_env_assignments(item))
                else:
                    env_matrix_raw.append(item)

    default_workdir = "."
    for b in before_lines:
        m_cd = re.search(r"\bcd\s+([A-Za-z0-9_./-]+)", b)
        if m_cd:
            cand_dir = m_cd.group(1).rstrip("/")
            if f"{cand_dir}/pom.xml" in available_poms:
                default_workdir = cand_dir

    norm_jdks: List[str] = []
    for j in jdk_lines:
        m_j = re.search(r"(?:1\.)?(\d+(?:\.\d+)*)", j)
        if m_j:
            d = m_j.group(1)
            norm_jdks.append(f"1.{d}" if d in ("5", "6", "7", "8") else d)
    jdk_tuple = tuple(dict.fromkeys(norm_jdks))

    combined_script = " ; ".join(script_lines) if script_lines else ""
    matrix_rows: List[Tuple[str, Dict[str, str]]] = []
    for raw_env in env_matrix_raw:
        parsed_m = _parse_env_assignments(raw_env)
        merged_m = dict(env_global)
        merged_m.update(parsed_m)
        lbl = ";".join(f"{k}={v}" for k, v in sorted(parsed_m.items())) if parsed_m else raw_env
        matrix_rows.append((lbl or "default", merged_m))
    if not matrix_rows:
        matrix_rows.append(("default", dict(env_global)))

    contexts: List[TravisExecutionContext] = []

    if "./travis.sh" in combined_script or "travis.sh" in combined_script:
        if not travis_sh:
            uncertainty.append("delegates_to_external_travis_sh")
            contexts.append(TravisExecutionContext(
                label="travis_sh_missing",
                is_maven=True,
                ci_command=combined_script,
                root_workdir=default_workdir,
                unresolved_reasons=("delegates_to_external_travis_sh",),
            ))
        else:
            has_web_job = any(
                env_m.get("JOB") == "WEB" or env_m.get("TARGET") == "WEB"
                for _, env_m in matrix_rows
            )
            if has_web_job or ("TARGET" in travis_yml and "WEB" in travis_yml):
                uncertainty.append("travis_matrix_has_non_java_web_job")

            for row_lbl, env_vars in matrix_rows:
                selected_lines, local_funcs = _select_shell_case_lines(travis_sh, env_vars)
                local_env = dict(env_vars)
                cur_dir = default_workdir
                ctx_has_mvn = False
                ctx_idx = 0

                # Simulate array splits inside selected arm (e.g. CATEGORIES=($(echo "$IT_CATEGORY" | tr '_' '\n')))
                for ln in selected_lines:
                    m_arr = re.search(r'([A-Za-z_]\w*)=\(\$\(echo\s+"?\$([A-Za-z_]\w*)"?\s*\|\s*tr\s+[\'"]_[\'"]\s+[\'"]\\n[\'"]\)\)', ln)
                    if m_arr:
                        arr_name, src_var = m_arr.group(1), m_arr.group(2)
                        parts_a = [x for x in local_env.get(src_var, "").split("_") if x]
                        local_env[f"__ARR_{arr_name}__0"] = parts_a[0] if len(parts_a) > 0 else ""
                        local_env[f"__ARR_{arr_name}__1"] = parts_a[1] if len(parts_a) > 1 else ""
                        continue
                    m_idx_assign = re.match(r'^([A-Za-z_]\w*)=\$\{([A-Za-z_]\w*)\[(\d+)\]:-([^}]+)\}$', ln.strip())
                    if m_idx_assign:
                        lhs, arr_n, idx_s, dflt = m_idx_assign.groups()
                        val_a = local_env.get(f"__ARR_{arr_n}__{idx_s}", "")
                        local_env[lhs] = val_a if val_a else dflt.strip("'\"")
                        continue

                    expanded = _expand_shell_vars(ln, local_env)
                    m_cd = re.match(r"^\s*cd\s+([A-Za-z0-9_./-]+)", expanded)
                    if m_cd:
                        cand_d = m_cd.group(1).rstrip("/")
                        if f"{cand_d}/pom.xml" in available_poms:
                            cur_dir = cand_d
                            if cand_d != "." and cand_d not in extra_reactors:
                                extra_reactors.append(cand_d)
                        continue

                    if re.search(r"\bmvn\b", expanded):
                        ctx_has_mvn = True
                        profs, deact, cprops, rfs = _extract_mvn_flags(expanded)
                        cmd_root = cur_dir
                        m_f = re.search(r"(?:^|\s)-f\s+([^\s]+)", expanded)
                        if m_f:
                            f_arg = m_f.group(1).strip().strip("'\"").replace("\\", "/").rstrip("/")
                            if f_arg.endswith("/pom.xml"):
                                f_dir = f_arg[:-len("/pom.xml")] or "."
                            elif f_arg == "pom.xml":
                                f_dir = "."
                            else:
                                f_dir = f_arg
                            if f_dir == "." and "pom.xml" in available_poms:
                                cmd_root = "."
                            elif f"{f_dir}/pom.xml" in available_poms:
                                cmd_root = f_dir
                                if f_dir not in extra_reactors:
                                    extra_reactors.append(f_dir)
                        ctx_idx += 1
                        contexts.append(TravisExecutionContext(
                            label=f"{row_lbl}#{ctx_idx}",
                            is_maven=True,
                            ci_command=expanded,
                            active_profiles=profs,
                            deactivated_profiles=deact,
                            cli_properties=cprops,
                            root_workdir=cmd_root,
                            runs_failsafe=rfs,
                        ))
                        continue

                    m_rit = re.search(r'run-integration-tests\.sh\s+(.*)', expanded)
                    if m_rit:
                        args = re.findall(r'"([^"]*)"|\'([^\']*)\'|([^\s]+)', m_rit.group(1))
                        pos_args = [a[0] or a[1] or a[2] for a in args]
                        if run_it_sh:
                            ctx_has_mvn = True
                            rit_dir = "it" if "it/pom.xml" in available_poms else cur_dir
                            if "it" in available_poms or "it/pom.xml" in available_poms:
                                if "it" not in extra_reactors:
                                    extra_reactors.append("it")
                            rit_expanded = run_it_sh
                            rit_joined = re.sub(r"\\\r?\n", " ", rit_expanded)
                            # Map simple $1, $2, CATEGORY=$1
                            rit_env = dict(local_env)
                            if len(pos_args) >= 1:
                                rit_env["CATEGORY"] = pos_args[0]
                            if len(pos_args) >= 2:
                                rit_env["ORCHESTRATOR_CONFIG_URL"] = pos_args[1]
                            rit_cmd = " ; ".join(_expand_shell_vars(x.strip(), rit_env) for x in rit_joined.splitlines() if re.search(r"\bmvn\b", x) or "-D" in x)
                            for rl in rit_joined.splitlines():
                                rls = rl.strip()
                                if rls.startswith("cd "):
                                    cd_arg = rls[3:].strip().rstrip("/")
                                    if f"{cd_arg}/pom.xml" in available_poms:
                                        rit_dir = cd_arg
                                        if cd_arg != "." and cd_arg not in extra_reactors:
                                            extra_reactors.append(cd_arg)
                            profs, deact, cprops, rfs = _extract_mvn_flags(rit_cmd)
                            if len(pos_args) >= 1 and pos_args[0] and not pos_args[0].startswith("$"):
                                cprops_dict = dict(cprops)
                                cprops_dict.setdefault("category", pos_args[0])
                                cprops = tuple(sorted(cprops_dict.items()))
                            ctx_idx += 1
                            contexts.append(TravisExecutionContext(
                                label=f"{row_lbl}:run-it#{ctx_idx}",
                                is_maven=True,
                                ci_command=f"./run-integration-tests.sh {' '.join(pos_args)}",
                                active_profiles=profs,
                                deactivated_profiles=deact,
                                cli_properties=cprops,
                                root_workdir=rit_dir,
                                runs_failsafe=rfs or ("verify" in rit_joined),
                            ))
                        else:
                            uncertainty.append("travis_sh_dynamic_it_category_filter")
                        continue

                    # Detect external curl-fetched helper calls without resolved mvn command
                    m_ext_fn = re.match(r"^(travis_[A-Za-z0-9_]+|runDatabaseCI)\b(.*)$", expanded)
                    if m_ext_fn and m_ext_fn.group(1) not in local_funcs:
                        fn_name = m_ext_fn.group(1)
                        reason = f"external_travis_utils_function:{fn_name}"
                        uncertainty.append(reason)
                        if "its" in fn_name.lower() or "IT" in row_lbl:
                            uncertainty.append("travis_sh_dynamic_it_category_filter")
                        ctx_idx += 1
                        ctx_has_mvn = True
                        contexts.append(TravisExecutionContext(
                            label=f"{row_lbl}:{fn_name}",
                            is_maven=True,
                            ci_command=expanded,
                            root_workdir=cur_dir,
                            runs_failsafe=False,
                            unresolved_reasons=(reason,),
                        ))

                if not ctx_has_mvn:
                    if row_lbl.endswith("WEB") or "npm test" in " ".join(selected_lines):
                        contexts.append(TravisExecutionContext(
                            label=row_lbl,
                            is_maven=False,
                            ci_command=" ; ".join(selected_lines)[:200] or "non_java_web_job",
                            root_workdir=default_workdir,
                        ))
    elif combined_script:
        for row_lbl, env_vars in matrix_rows:
            exp_script = _expand_shell_vars(combined_script, env_vars)
            profs, deact, cprops, rfs = _extract_mvn_flags(exp_script)
            contexts.append(TravisExecutionContext(
                label=row_lbl,
                is_maven=True,
                ci_command=exp_script,
                active_profiles=profs,
                deactivated_profiles=deact,
                cli_properties=cprops,
                root_workdir=default_workdir,
                runs_failsafe=rfs,
            ))
    else:
        contexts.append(TravisExecutionContext(
            label="default",
            is_maven=True,
            ci_command="mvn test (travis default)",
            root_workdir=default_workdir,
            runs_failsafe=False,
        ))

    # Deduplicate identical contexts while preserving encounter order
    dedup_ctx: List[TravisExecutionContext] = []
    seen_ctx_keys: Set[Tuple[Any, ...]] = set()
    for c in contexts:
        k = (c.is_maven, c.active_profiles, c.deactivated_profiles, c.cli_properties, c.root_workdir, c.runs_failsafe, c.unresolved_reasons)
        if k not in seen_ctx_keys:
            seen_ctx_keys.add(k)
            dedup_ctx.append(c)

    # Summary fields reflect union across resolved contexts (without falsely propagating -DskipTests!)
    maven_ctxs = [c for c in dedup_ctx if c.is_maven]
    sum_profiles = tuple(dict.fromkeys(p for c in maven_ctxs for p in c.active_profiles))
    # Only include CLI properties that are common across ALL Maven contexts in top-level cli_properties
    common_props: Dict[str, str] = {}
    if len(maven_ctxs) == 1:
        common_props = dict(maven_ctxs[0].cli_properties)
    runs_fs_any = any(c.runs_failsafe for c in maven_ctxs)
    for c in dedup_ctx:
        for u in c.unresolved_reasons:
            if u not in uncertainty:
                uncertainty.append(u)

    if "./travis.sh" in combined_script and "IT_CATEGORY" in travis_yml and not any(
        c.active_profiles or ("category" in dict(c.cli_properties)) or ("category1" in dict(c.cli_properties))
        for c in maven_ctxs
    ):
        uncertainty.append("travis_sh_dynamic_it_category_filter")

    return TravisBuildProfile(
        ci_command=combined_script or "mvn test (travis default)",
        active_profiles=sum_profiles,
        cli_properties=tuple(sorted(common_props.items())),
        root_workdir=default_workdir,
        runs_failsafe=runs_fs_any,
        uncertainty_reasons=tuple(dict.fromkeys(uncertainty)),
        extra_reactors=tuple(dict.fromkeys(extra_reactors)),
        jdk_versions=jdk_tuple,
        execution_contexts=tuple(dedup_ctx),
    )


# ---------------------------------------------------------------------------
# Glob / Regex Matching Helpers (Maven Surefire / Failsafe semantics)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1024)
def _maven_pattern_to_regex(pattern: str) -> Optional[re.Pattern[str]]:
    """Compile a Maven Surefire/Failsafe glob or ``%regex[...]`` expression."""
    pat = pattern.strip().replace("\\", "/")
    if not pat or pat.startswith("${"):
        return None
    if pat.startswith("%regex[") and pat.endswith("]"):
        inner = pat[len("%regex["):-1]
        try:
            return re.compile(inner)
        except re.error:
            return None

    # Normalize .class rules to match source files when evaluating static tree
    # e.g. "**/*.class" -> match relative test path ending with source ext
    if pat.endswith(".class"):
        pat = pat[:-6] + ".{java,scala,groovy}"

    # Convert Ant/Maven path glob (`**/`, `*`, `?`, `{a,b}`) cleanly to regex
    pat = pat.lstrip("/")
    regex_parts: List[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat.startswith("**/", i):
            regex_parts.append("(?:.*/)?")
            i += 3
        elif pat.startswith("**", i):
            regex_parts.append(".*")
            i += 2
        elif pat[i] == "*":
            regex_parts.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            regex_parts.append("[^/]")
            i += 1
        elif pat[i] == "{":
            close = pat.find("}", i)
            if close > i:
                alts = [re.escape(a.strip()) for a in pat[i + 1:close].split(",")]
                regex_parts.append("(?:" + "|".join(alts) + ")")
                i = close + 1
            else:
                regex_parts.append(re.escape("{"))
                i += 1
        else:
            regex_parts.append(re.escape(pat[i]))
            i += 1
    regex_parts.append("$")
    try:
        return re.compile("".join(regex_parts))
    except re.error:
        return None


def _matches_any_pattern(rel_test_path: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        rx = _maven_pattern_to_regex(pat)
        if rx is not None and rx.search(rel_test_path):
            return True
    return False


# ---------------------------------------------------------------------------
# Commit-Level Static Test Inventory Builder
# ---------------------------------------------------------------------------

class _ResolvedContextBundle:
    """Internal per-``TravisExecutionContext`` POM resolution cached per ``pom_sig``."""

    __slots__ = (
        "ctx",
        "mod_configs",
        "active_modules",
        "deps_scanned_map",
        "external_deps_list",
    )

    def __init__(
        self,
        ctx: TravisExecutionContext,
        mod_configs: Dict[str, ModuleBuildConfig],
        active_modules: Set[str],
        deps_scanned_map: Dict[str, List[Tuple[str, PluginRuleConfig, ModuleBuildConfig]]],
        external_deps_list: List[Tuple[str, PluginRuleConfig, str]],
    ) -> None:
        self.ctx = ctx
        self.mod_configs = mod_configs
        self.active_modules = active_modules
        self.deps_scanned_map = deps_scanned_map
        self.external_deps_list = external_deps_list


class StaticTestInventoryBuilder:
    """Deterministically constructs per-SHA pre-execution test inventories."""

    def __init__(self, tree_store: GitCommitTreeStore | MemoryCommitTreeStore) -> None:
        self.tree_store = tree_store
        self._source_cache: Dict[str, ParsedSourceInfo] = {}
        self._pom_cache: Dict[str, Optional[ParsedPomData]] = {}
        self._commit_cache: OrderedDict[str, StaticCommitInventory] = OrderedDict()
        self._pom_sig_cache: OrderedDict[Tuple[Any, ...], Tuple[Any, ...]] = OrderedDict()
        self._tree_sig_cache: OrderedDict[Tuple[Any, ...], StaticCommitInventory] = OrderedDict()

    def build_missing_tree_inventory(self, commit_sha: str) -> StaticCommitInventory:
        """Build an honest ``commit_inventory_unresolved`` record when Git lacks ``commit_sha``."""
        if commit_sha in self._commit_cache:
            return self._commit_cache[commit_sha]
        audit = BuildConfigAuditRecord(
            commit_sha=commit_sha,
            ci_command="no_source_tree_available",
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
            execution_contexts=(),
        )
        inv = StaticCommitInventory(
            commit_sha=commit_sha,
            included_records=[],
            excluded_records=[],
            unresolved_records=[],
            build_audit=audit,
            fqcn_to_records={},
            candidate_id_to_record={},
            source_tree_available=False,
            commit_inventory_status=COMMIT_STATUS_UNRESOLVED,
            external_deps_rules=(),
        )
        self._commit_cache[commit_sha] = inv
        if len(self._commit_cache) > 64:
            self._commit_cache.popitem(last=False)
        return inv

    def _get_parsed_poms(
        self,
        pom_blobs: Dict[str, str],
    ) -> Dict[str, Optional[ParsedPomData]]:
        missing = [b for b in pom_blobs.values() if b not in self._pom_cache]
        if missing:
            raw = self.tree_store.read_blobs(missing)
            for b, txt in raw.items():
                self._pom_cache[b] = parse_pom_xml(txt)
        return {p: self._pom_cache.get(b) for p, b in pom_blobs.items()}

    def _get_parsed_sources(
        self,
        src_blobs: Dict[str, str],
    ) -> Dict[str, ParsedSourceInfo]:
        missing_paths = [(p, b) for p, b in src_blobs.items() if b not in self._source_cache]
        if missing_paths:
            raw = self.tree_store.read_blobs(b for _, b in missing_paths)
            for p, b in missing_paths:
                self._source_cache[b] = analyze_jvm_test_source(p, raw.get(b, ""))
        return {p: self._source_cache[b] for p, b in src_blobs.items()}

    def _resolve_context_configs(
        self,
        commit_sha: str,
        parsed_poms: Dict[str, Optional[ParsedPomData]],
        pom_dir_to_rel: Dict[str, str],
        ctx: TravisExecutionContext,
        travis_cfg: TravisBuildProfile,
        include_extra_reactors: bool = False,
    ) -> _ResolvedContextBundle:
        """Walk Maven reactor + parent POMs + Surefire/Failsafe rules for one isolated CI context."""
        active_modules: Set[str] = set()
        cli_props_dict = dict(ctx.cli_properties)

        def _is_profile_active_in_ctx(
            pid: str,
            act: MavenProfileActivation,
            activation_props: Dict[str, str],
        ) -> bool:
            return _is_maven_profile_active(
                pid=pid,
                act=act,
                active_profiles=ctx.active_profiles,
                deactivated_profiles=ctx.deactivated_profiles,
                activation_props=activation_props,
                jdk_versions=travis_cfg.jdk_versions,
            )

        def _walk_reactor(mod_dir: str, inherited_props: Dict[str, str]) -> None:
            if mod_dir in active_modules:
                return
            pom_key = f"{mod_dir}/pom.xml" if mod_dir != "." else "pom.xml"
            pom = parsed_poms.get(pom_key)
            if pom is None:
                return
            active_modules.add(mod_dir)
            local_props = dict(inherited_props)
            local_props.update(pom.properties)
            # In Maven, property profile activators consult system/CLI -D properties cleanly
            act_props = dict(cli_props_dict)
            submods: List[str] = list(pom.default_modules)
            for pid, act, p_props, p_mods, _ in pom.profiles:
                if _is_profile_active_in_ctx(pid, act, act_props):
                    local_props.update(p_props)
                    submods.extend(p_mods)
            local_props.update(cli_props_dict)
            for sm in submods:
                norm_sm = str(PurePosixPath(mod_dir) / sm) if mod_dir != "." else sm
                norm_sm = str(PurePosixPath(norm_sm))
                if f"{norm_sm}/pom.xml" in parsed_poms or (norm_sm == "." and "pom.xml" in parsed_poms):
                    _walk_reactor(norm_sm, local_props)

        root_dir = ctx.root_workdir if ctx.root_workdir in pom_dir_to_rel else "."
        _walk_reactor(root_dir, dict(cli_props_dict))
        if include_extra_reactors:
            for ex_r in travis_cfg.extra_reactors:
                if ex_r in pom_dir_to_rel:
                    _walk_reactor(ex_r, dict(cli_props_dict))

        # Single-module / no-<modules> fallback
        root_pom = parsed_poms.get("pom.xml" if root_dir == "." else f"{root_dir}/pom.xml")
        if root_pom and not (root_pom.default_modules or any(pm for _, _, _, pm, _ in root_pom.profiles)):
            active_modules = set(pom_dir_to_rel.keys())

        def _resolve_parent_chain(mod_dir: str) -> List[Tuple[str, ParsedPomData]]:
            chain: List[Tuple[str, ParsedPomData]] = []
            seen: Set[str] = set()
            cur: Optional[str] = mod_dir
            while cur is not None and cur not in seen:
                seen.add(cur)
                pom_key = "pom.xml" if cur == "." else f"{cur}/pom.xml"
                pom = parsed_poms.get(pom_key)
                if pom is None:
                    break
                chain.append((cur, pom))
                rel_p = pom.parent_relative_path.strip()
                if not rel_p:
                    break
                parent_cand = str(PurePosixPath(cur) / rel_p) if cur != "." else rel_p
                parts: List[str] = []
                for tok in parent_cand.replace("\\", "/").split("/"):
                    if tok in ("", "."):
                        continue
                    if tok == ".." and parts:
                        parts.pop()
                    elif tok != "..":
                        parts.append(tok)
                norm_cand = "/".join(parts) if parts else "pom.xml"
                if norm_cand.endswith("/pom.xml"):
                    nxt_dir = norm_cand[:-len("/pom.xml")] or "."
                elif norm_cand == "pom.xml":
                    nxt_dir = "."
                else:
                    nxt_dir = norm_cand
                if nxt_dir != cur and nxt_dir in pom_dir_to_rel:
                    cur = nxt_dir
                else:
                    break
            return list(reversed(chain))  # root ancestor -> child

        configs: Dict[str, ModuleBuildConfig] = {}
        eff_props_by_mod: Dict[str, Dict[str, str]] = {}

        for mod_dir in sorted(pom_dir_to_rel.keys()):
            chain = _resolve_parent_chain(mod_dir)
            if not chain:
                continue
            leaf_pom = chain[-1][1]
            eff_group_id = leaf_pom.group_id or leaf_pom.parent_group_id
            if not eff_group_id:
                for _, anc_p in reversed(chain):
                    if anc_p.group_id:
                        eff_group_id = anc_p.group_id
                        break

            eff_props: Dict[str, str] = {}
            eff_plugs: Dict[str, Any] = {
                "maven-surefire-plugin": {},
                "maven-failsafe-plugin": {},
            }
            act_props = dict(cli_props_dict)
            unsupported_profile_unc: List[str] = []

            for _, anc in chain:
                eff_props.update(anc.properties)
                for pid, act, p_props, p_mods, pb_plugs in anc.profiles:
                    if act.unsupported_conditions and (
                        p_mods
                        or "maven-surefire-plugin" in pb_plugs
                        or "maven-failsafe-plugin" in pb_plugs
                    ):
                        unsupported_profile_unc.append(
                            f"unsupported_profile_activation:{pid}:{'+'.join(act.unsupported_conditions)}"
                        )
                    if _is_profile_active_in_ctx(pid, act, act_props):
                        eff_props.update(p_props)
                for plg_name in ("maven-surefire-plugin", "maven-failsafe-plugin"):
                    for container in (anc.plugin_mgmt, anc.build_plugins):
                        if plg_name in container:
                            merged = dict(eff_plugs[plg_name])
                            sub_cfg = dict(merged.get("config", {}))
                            sub_cfg.update(container[plg_name].get("config", {}))
                            merged["config"] = sub_cfg
                            if container[plg_name].get("goals"):
                                merged["goals"] = container[plg_name]["goals"]
                            if container[plg_name].get("exec_configs"):
                                merged["exec_configs"] = container[plg_name]["exec_configs"]
                            eff_plugs[plg_name] = merged
                # Profile build plugin overrides
                for pid, act, _, _, pb_plugs in anc.profiles:
                    if _is_profile_active_in_ctx(pid, act, act_props):
                        for plg_name in ("maven-surefire-plugin", "maven-failsafe-plugin"):
                            if plg_name in pb_plugs:
                                merged = dict(eff_plugs[plg_name])
                                sub_cfg = dict(merged.get("config", {}))
                                sub_cfg.update(pb_plugs[plg_name].get("config", {}))
                                merged["config"] = sub_cfg
                                if pb_plugs[plg_name].get("goals"):
                                    merged["goals"] = pb_plugs[plg_name]["goals"]
                                if pb_plugs[plg_name].get("exec_configs"):
                                    merged["exec_configs"] = pb_plugs[plg_name]["exec_configs"]
                                eff_plugs[plg_name] = merged

            eff_props.update(cli_props_dict)
            if eff_group_id:
                eff_props.setdefault("project.groupId", eff_group_id)
                eff_props.setdefault("project.parent.groupId", leaf_pom.parent_group_id or eff_group_id)
            if leaf_pom.artifact_id:
                eff_props.setdefault("project.artifactId", leaf_pom.artifact_id)
            eff_props_by_mod[mod_dir] = eff_props

            def _build_plugin_rule(plg_name: str, default_active: bool) -> PluginRuleConfig:
                info = eff_plugs.get(plg_name, {})
                cfg = dict(info.get("config", {}))
                goals = info.get("goals", ())
                for ex_cfg in info.get("exec_configs", ()):
                    for k, v in ex_cfg.items():
                        if k not in cfg:
                            cfg[k] = v

                uncertainties: List[str] = []
                # Maven skip resolution: explicit <configuration> parameters override
                # default CLI property bindings (e.g. <skipTests>${skipIts}</skipTests> ignores -DskipTests).
                skip_candidates: List[str] = []
                skip_raw_tokens: List[str] = []
                for k_cfg in ("skipTests", "skip", "skipITs"):
                    if k_cfg in cfg:
                        v_cfg = str(cfg.get(k_cfg, "")).strip()
                        if v_cfg:
                            skip_candidates.append(v_cfg)
                            skip_raw_tokens.append(v_cfg)
                if "skipTests" not in cfg and "skipTests" in eff_props:
                    skip_candidates.append(str(eff_props["skipTests"]).strip())
                    skip_raw_tokens.append("${skipTests}")
                if "skip" not in cfg and "maven.test.skip" in eff_props:
                    skip_candidates.append(str(eff_props["maven.test.skip"]).strip())
                    skip_raw_tokens.append("${maven.test.skip}")
                if plg_name == "maven-failsafe-plugin" and "skipITs" not in cfg and "skipITs" in eff_props:
                    skip_candidates.append(str(eff_props["skipITs"]).strip())
                    skip_raw_tokens.append("${skipITs}")

                skip_val: Optional[bool] = None
                for raw_cand in skip_candidates:
                    sub_s, unres_s = _substitute_props(raw_cand, eff_props)
                    if unres_s:
                        uncertainties.append(f"unresolved_skip_prop:{raw_cand}")
                    else:
                        parsed_b = _parse_bool_str(sub_s)
                        if parsed_b is True:
                            skip_val = True
                            break
                        if parsed_b is False and skip_val is None:
                            skip_val = False
                        elif parsed_b is None:
                            uncertainties.append(f"non_boolean_skip:{sub_s}")

                raw_inc = cfg.get("includes", ())
                inc_resolved: List[str] = []
                for pat in raw_inc:
                    sub_p, unres_p = _substitute_props(pat, eff_props)
                    if unres_p:
                        uncertainties.append(f"unresolved_include:{pat}")
                    elif sub_p.strip():
                        inc_resolved.append(sub_p.strip())
                if not raw_inc:
                    inc_tuple = DEFAULT_SUREFIRE_INCLUDES if plg_name == "maven-surefire-plugin" else DEFAULT_FAILSAFE_INCLUDES
                else:
                    inc_tuple = tuple(inc_resolved)

                raw_exc = cfg.get("excludes", ())
                exc_resolved: List[str] = list(
                    DEFAULT_SUREFIRE_EXCLUDES if plg_name == "maven-surefire-plugin" else DEFAULT_FAILSAFE_EXCLUDES
                )
                for pat in raw_exc:
                    sub_p, unres_p = _substitute_props(pat, eff_props)
                    if unres_p:
                        uncertainties.append(f"unresolved_exclude:{pat}")
                    elif sub_p.strip():
                        exc_resolved.append(sub_p.strip())

                grp_resolved: List[str] = []
                for g in cfg.get("groups", ()):
                    sub_g, unres_g = _substitute_props(g, eff_props)
                    if unres_g:
                        uncertainties.append(f"unresolved_groups:{g}")
                    elif sub_g.strip():
                        grp_resolved.extend(x.strip() for x in re.split(r"[,\s]+", sub_g) if x.strip())

                ex_grp_resolved: List[str] = []
                for g in cfg.get("excludedGroups", ()):
                    sub_g, unres_g = _substitute_props(g, eff_props)
                    if unres_g:
                        uncertainties.append(f"unresolved_excludedGroups:{g}")
                    elif sub_g.strip():
                        ex_grp_resolved.extend(x.strip() for x in re.split(r"[,\s]+", sub_g) if x.strip())

                deps_resolved: List[str] = []
                for raw_dep in cfg.get("dependenciesToScan", ()):
                    sub_dep, unres_dep = _substitute_props(raw_dep, eff_props)
                    deps_resolved.append(sub_dep.strip() if not unres_dep else raw_dep.strip())
                deps_scan = tuple(deps_resolved)

                t_cls_dir = str(cfg.get("testClassesDirectory", "")).strip()
                configured = bool(cfg or goals or plg_name in (leaf_pom.build_plugins or {}))
                active_in_build = default_active
                if plg_name == "maven-failsafe-plugin":
                    has_exec = ("integration-test" in goals or "verify" in goals)
                    active_in_build = bool(ctx.runs_failsafe and has_exec)

                return PluginRuleConfig(
                    plugin_name=plg_name,
                    configured=configured,
                    active_in_build=active_in_build,
                    skip_tests=skip_val,
                    skip_raw=";".join(skip_raw_tokens),
                    includes=inc_tuple,
                    excludes=tuple(dict.fromkeys(exc_resolved)),
                    groups=tuple(grp_resolved),
                    excluded_groups=tuple(ex_grp_resolved),
                    dependencies_to_scan=deps_scan,
                    test_classes_directory_raw=t_cls_dir,
                    uncertainty_reasons=tuple(dict.fromkeys(uncertainties)),
                )

            sf_rule = _build_plugin_rule("maven-surefire-plugin", default_active=True)
            fs_rule = _build_plugin_rule("maven-failsafe-plugin", default_active=False)

            test_dirs = ["src/test/java", "src/test/scala", "src/test/groovy"]
            custom_tsd = leaf_pom.test_source_directory.strip()
            if custom_tsd:
                sub_tsd, _ = _substitute_props(custom_tsd, eff_props)
                sub_tsd = sub_tsd.replace("\\", "/").strip("/")
                if sub_tsd and "${" not in sub_tsd:
                    test_dirs.append(sub_tsd)

            scan_main = False
            for r in (sf_rule, fs_rule):
                if "${project.build.outputDirectory}" in r.test_classes_directory_raw:
                    scan_main = True

            is_active = mod_dir in active_modules
            inact_reason = "" if is_active else f"module_inactive_in_reactor_profile:{mod_dir}"

            mod_unc_list: List[str] = list(ctx.unresolved_reasons) + unsupported_profile_unc
            if is_active:
                if sf_rule.active_in_build:
                    mod_unc_list.extend(sf_rule.uncertainty_reasons)
                if fs_rule.active_in_build:
                    mod_unc_list.extend(fs_rule.uncertainty_reasons)

            configs[mod_dir] = ModuleBuildConfig(
                commit_sha=commit_sha,
                module_path=mod_dir,
                group_id=eff_group_id,
                artifact_id=leaf_pom.artifact_id,
                packaging=leaf_pom.packaging,
                active_in_reactor=is_active,
                module_inactive_reason=inact_reason,
                test_source_dirs=tuple(dict.fromkeys(test_dirs)),
                scan_main_source_dir=scan_main,
                surefire=sf_rule,
                failsafe=fs_rule,
                uncertainty_reasons=tuple(dict.fromkeys(mod_unc_list)),
            )

        # Resolve dependenciesToScan across ALL parsed_poms (both active & non-reactor modules)
        # and explicitly separate external artifacts not built in the commit Git tree.
        all_ga_to_mods: Dict[str, List[str]] = {}
        for mod_dir, mc in configs.items():
            if mc.group_id and mc.artifact_id:
                ga_key = f"{mc.group_id}:{mc.artifact_id}"
                all_ga_to_mods.setdefault(ga_key, []).append(mod_dir)

        deps_scanned_map: Dict[str, List[Tuple[str, PluginRuleConfig, ModuleBuildConfig]]] = {}
        external_deps_list: List[Tuple[str, PluginRuleConfig, str]] = []
        extra_unc_by_mod: Dict[str, List[str]] = {}

        for mod_dir, mc in configs.items():
            if not mc.active_in_reactor:
                continue
            for r in (mc.surefire, mc.failsafe):
                if not (r.active_in_build and r.skip_tests is not True and r.dependencies_to_scan):
                    continue
                for raw_ga in r.dependencies_to_scan:
                    sub_ga, unres_ga = _substitute_props(raw_ga, eff_props_by_mod.get(mod_dir, {}))
                    ga_clean = sub_ga.strip()
                    if unres_ga or not ga_clean:
                        extra_unc_by_mod.setdefault(mod_dir, []).append(f"unresolved_depsToScan:{raw_ga}")
                        continue
                    targets = all_ga_to_mods.get(ga_clean)
                    if targets:
                        for tmod in targets:
                            deps_scanned_map.setdefault(tmod, []).append((mod_dir, r, mc))
                    elif ":" in ga_clean:
                        external_deps_list.append((mod_dir, r, ga_clean))
                        extra_unc_by_mod.setdefault(mod_dir, []).append(
                            f"external_dependenciesToScan_unresolved:{ga_clean}"
                        )

        if extra_unc_by_mod:
            for mod_dir, euncs in extra_unc_by_mod.items():
                old = configs[mod_dir]
                configs[mod_dir] = ModuleBuildConfig(
                    commit_sha=old.commit_sha,
                    module_path=old.module_path,
                    group_id=old.group_id,
                    artifact_id=old.artifact_id,
                    packaging=old.packaging,
                    active_in_reactor=old.active_in_reactor,
                    module_inactive_reason=old.module_inactive_reason,
                    test_source_dirs=old.test_source_dirs,
                    scan_main_source_dir=old.scan_main_source_dir,
                    surefire=old.surefire,
                    failsafe=old.failsafe,
                    uncertainty_reasons=tuple(dict.fromkeys(list(old.uncertainty_reasons) + euncs)),
                )

        return _ResolvedContextBundle(
            ctx=ctx,
            mod_configs=configs,
            active_modules=active_modules,
            deps_scanned_map=deps_scanned_map,
            external_deps_list=external_deps_list,
        )

    @staticmethod
    def _find_profile_gated_modules(
        parsed_poms: Dict[str, Optional[ParsedPomData]],
        pom_dir_to_rel: Dict[str, str],
        already_active: Set[str],
    ) -> Set[str]:
        """Identify modules reachable only through an inactive optional POM ``<profile>``."""
        if not parsed_poms:
            return set()
        # Walk all POMs treating BOTH default_modules and profile modules as reachable
        all_reachable: Set[str] = set()
        profile_gated: Set[str] = set()
        stack: List[Tuple[str, bool]] = []
        for root_cand in (".",):
            if root_cand in pom_dir_to_rel:
                stack.append((root_cand, False))
        visited_states: Set[Tuple[str, bool]] = set()
        while stack:
            cur_dir, via_prof = stack.pop()
            if (cur_dir, via_prof) in visited_states:
                continue
            visited_states.add((cur_dir, via_prof))
            pom_key = "pom.xml" if cur_dir == "." else f"{cur_dir}/pom.xml"
            pom = parsed_poms.get(pom_key)
            if pom is None:
                continue
            all_reachable.add(cur_dir)
            if via_prof and cur_dir not in already_active:
                profile_gated.add(cur_dir)
            for sm in pom.default_modules:
                norm_sm = str(PurePosixPath(cur_dir) / sm) if cur_dir != "." else sm
                norm_sm = str(PurePosixPath(norm_sm))
                if norm_sm in pom_dir_to_rel:
                    stack.append((norm_sm, via_prof))
            for _, _, _, p_mods, _ in pom.profiles:
                for sm in p_mods:
                    norm_sm = str(PurePosixPath(cur_dir) / sm) if cur_dir != "." else sm
                    norm_sm = str(PurePosixPath(norm_sm))
                    if norm_sm in pom_dir_to_rel:
                        stack.append((norm_sm, True))
        return profile_gated

    def build_static_inventory(
        self,
        commit_sha: str,
        changed_files: Optional[Sequence[str]] = None,
    ) -> StaticCommitInventory:
        """Build pure static pre-execution test inventory for ``commit_sha``.

        Does NOT inspect CI run logs or future commits.
        """
        if commit_sha in self._commit_cache:
            return self._commit_cache[commit_sha]

        if not self.tree_store.has_commit(commit_sha):
            return self.build_missing_tree_inventory(commit_sha)

        tree = self.tree_store.get_tree(commit_sha)
        changed_set = {f.replace("\\", "/").lstrip("/") for f in (changed_files or ())}

        pom_items = tuple(sorted((p, b) for p, b in tree.items() if p == "pom.xml" or p.endswith("/pom.xml")))
        aux_items = tuple((k, tree[k]) for k in (".travis.yml", "travis.sh", "run-integration-tests.sh") if k in tree)
        pom_sig = (pom_items, aux_items)
        pom_paths = dict(pom_items)

        if pom_sig in self._pom_sig_cache:
            self._pom_sig_cache.move_to_end(pom_sig)
            (
                travis_cfg,
                ctx_bundles,
                all_mod_dirs,
                union_active_modules,
                primary_mod_configs,
                main_scan_mods,
                unresolved_profile_mods,
                external_deps_rules,
                all_pom_uncertainties,
            ) = self._pom_sig_cache[pom_sig]
        else:
            aux_blobs = dict(aux_items)
            aux_texts = self.tree_store.read_blobs(aux_blobs.values()) if aux_blobs else {}
            pom_dirs_set = {
                (p.rsplit("/", 1)[0] if "/" in p else ".") + "/pom.xml"
                if "/" in p else "pom.xml"
                for p in pom_paths
            }

            travis_cfg = parse_travis_ci_config(
                travis_yml=aux_texts.get(aux_blobs.get(".travis.yml", "")),
                travis_sh=aux_texts.get(aux_blobs.get("travis.sh", "")),
                run_it_sh=aux_texts.get(aux_blobs.get("run-integration-tests.sh", "")),
                available_poms=pom_dirs_set | set(pom_paths.keys()),
            )

            parsed_poms = self._get_parsed_poms(pom_paths)
            pom_dir_to_rel: Dict[str, str] = {}
            for p_rel in parsed_poms:
                d_rel = str(PurePosixPath(p_rel).parent)
                pom_dir_to_rel[d_rel if d_rel != "." else "."] = p_rel

            all_ctxs = list(travis_cfg.execution_contexts)
            if not all_ctxs:
                all_ctxs = [
                    TravisExecutionContext(
                        label="default",
                        is_maven=True,
                        ci_command=travis_cfg.ci_command,
                        active_profiles=travis_cfg.active_profiles,
                        cli_properties=travis_cfg.cli_properties,
                        root_workdir=travis_cfg.root_workdir,
                        runs_failsafe=travis_cfg.runs_failsafe,
                        unresolved_reasons=travis_cfg.uncertainty_reasons,
                    )
                ]

            resolved_maven_ctxs = [c for c in all_ctxs if c.is_maven]
            if not resolved_maven_ctxs:
                # Non-Java only matrix or all non-maven; keep fallback minimal context so POM mods are parsed
                resolved_maven_ctxs = [
                    TravisExecutionContext(
                        label="fallback_default",
                        is_maven=True,
                        ci_command=travis_cfg.ci_command,
                        root_workdir=travis_cfg.root_workdir,
                        runs_failsafe=travis_cfg.runs_failsafe,
                    )
                ]

            include_extra = (len(resolved_maven_ctxs) == 1)
            ctx_bundles = [
                self._resolve_context_configs(
                    commit_sha=commit_sha,
                    parsed_poms=parsed_poms,
                    pom_dir_to_rel=pom_dir_to_rel,
                    ctx=c,
                    travis_cfg=travis_cfg,
                    include_extra_reactors=include_extra,
                )
                for c in resolved_maven_ctxs
            ]

            all_mod_dirs = set(pom_dir_to_rel.keys())
            union_active_modules = set()
            main_scan_mods = set()
            primary_mod_configs: Dict[str, ModuleBuildConfig] = {}
            ext_rules_seen: Set[Tuple[str, str, Tuple[str, ...], Tuple[str, ...]]] = set()
            external_deps_list_all: List[Tuple[str, PluginRuleConfig, str]] = []
            pom_unc_list: List[str] = list(travis_cfg.uncertainty_reasons)

            for bdl in ctx_bundles:
                union_active_modules.update(bdl.active_modules)
                main_scan_mods.update(bdl.deps_scanned_map.keys())
                for m, mc in bdl.mod_configs.items():
                    if m not in primary_mod_configs or (mc.active_in_reactor and not primary_mod_configs[m].active_in_reactor):
                        primary_mod_configs[m] = mc
                    if mc.scan_main_source_dir:
                        main_scan_mods.add(m)
                    if mc.active_in_reactor:
                        pom_unc_list.extend(mc.uncertainty_reasons)
                for smod, srule, sga in bdl.external_deps_list:
                    ek = (smod, sga, srule.includes, srule.excludes)
                    if ek not in ext_rules_seen:
                        ext_rules_seen.add(ek)
                        external_deps_list_all.append((smod, srule, sga))
                    pom_unc_list.append(f"external_dependenciesToScan_unresolved:{sga}")

            # When an external CI script helper hides IT/profile invocation (e.g. travis_sonarqube_its),
            # modules gated behind inactive optional profiles must become unresolved, NOT confirmed excluded.
            unresolved_profile_mods: Dict[str, str] = {}
            ext_it_reasons = [
                u
                for c in all_ctxs
                for u in c.unresolved_reasons
                if (u.startswith("external_travis_utils_function:") and ("its" in u.lower() or "IT" in c.label))
                or u == "delegates_to_external_travis_sh"
            ]
            if ext_it_reasons:
                gated = self._find_profile_gated_modules(parsed_poms, pom_dir_to_rel, union_active_modules)
                reason_str = ext_it_reasons[0]
                for gm in gated:
                    unresolved_profile_mods[gm] = reason_str

            external_deps_rules = tuple(external_deps_list_all)
            all_pom_uncertainties = tuple(dict.fromkeys(pom_unc_list))
            self._pom_sig_cache[pom_sig] = (
                travis_cfg,
                ctx_bundles,
                all_mod_dirs,
                union_active_modules,
                primary_mod_configs,
                main_scan_mods,
                unresolved_profile_mods,
                external_deps_rules,
                all_pom_uncertainties,
            )
            if len(self._pom_sig_cache) > 64:
                self._pom_sig_cache.popitem(last=False)

        # Fast O(depth) owning-module lookup across ALL modules in pom_dir_to_rel
        dir_to_mod_cache: Dict[str, str] = {}

        def _find_owning_module(rel_path: str) -> str:
            parent_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else "."
            cached = dir_to_mod_cache.get(parent_dir)
            if cached is not None:
                return cached
            cur = parent_dir
            found = "."
            while cur and cur != ".":
                if cur in all_mod_dirs:
                    found = cur
                    break
                cur = cur.rsplit("/", 1)[0] if "/" in cur else "."
            dir_to_mod_cache[parent_dir] = found
            return found

        relevant_src_items = tuple(
            sorted(
                (p, b) for p, b in tree.items()
                if p.endswith(_SOURCE_EXTENSIONS)
                and (
                    "/src/test/" in ("/" + p)
                    or "/test/" in ("/" + p)
                    or p.endswith(("Base.java", "Test.java", "IT.java"))
                    or (main_scan_mods and _find_owning_module(p) in main_scan_mods)
                )
            )
        )
        tree_sig = (pom_sig, relevant_src_items)
        if tree_sig in self._tree_sig_cache:
            base = self._tree_sig_cache[tree_sig]
            self._tree_sig_cache.move_to_end(tree_sig)

            def _update_changed_only(recs: List[CandidateInventoryRecord]) -> List[CandidateInventoryRecord]:
                if not changed_set:
                    return recs
                return [
                    CandidateInventoryRecord(
                        commit_sha=commit_sha, module=r.module, fqcn=r.fqcn, short_name=r.short_name,
                        candidate_id=r.candidate_id, source_path=r.source_path, test_framework=r.test_framework,
                        plugin_scope=r.plugin_scope, static_status=r.static_status, inventory_status=r.inventory_status,
                        included_in_inventory=r.included_in_inventory, exclusion_reason=r.exclusion_reason,
                        uncertainty_reason=r.uncertainty_reason, changed_in_commit=True,
                        has_prior_history=r.has_prior_history, categories=r.categories,
                    ) if r.source_path in changed_set else r
                    for r in recs
                ]

            inc_recs = _update_changed_only(base.included_records)
            exc_recs = _update_changed_only(base.excluded_records)
            unr_recs = _update_changed_only(base.unresolved_records)
            if not changed_set:
                fqcn_map = base.fqcn_to_records
                cid_map = base.candidate_id_to_record
            else:
                fqcn_map = {}
                cid_map = {}
                for r in inc_recs + exc_recs + unr_recs:
                    fqcn_map.setdefault(r.fqcn, []).append(r)
                    cid_map[r.candidate_id] = r
                for lst in fqcn_map.values():
                    if len(lst) > 1:
                        lst.sort(
                            key=lambda r: (
                                not r.included_in_inventory,
                                r.inventory_status != STATUS_UNRESOLVED_INVENTORY,
                                r.inventory_status != STATUS_EXCLUDED_BY_BUILD_CONFIG,
                                r.module,
                            )
                        )
            audit_copy = BuildConfigAuditRecord(
                commit_sha=commit_sha,
                ci_command=base.build_audit.ci_command,
                active_profiles=base.build_audit.active_profiles,
                active_modules=base.build_audit.active_modules,
                inactive_modules=base.build_audit.inactive_modules,
                n_poms=base.build_audit.n_poms,
                n_surefire_configs=base.build_audit.n_surefire_configs,
                n_failsafe_configs=base.build_audit.n_failsafe_configs,
                n_excluded_group_rules=base.build_audit.n_excluded_group_rules,
                custom_test_source_modules=base.build_audit.custom_test_source_modules,
                custom_test_classes_modules=base.build_audit.custom_test_classes_modules,
                uncertainty_reasons=base.build_audit.uncertainty_reasons,
                source_tree_available=base.build_audit.source_tree_available,
                commit_inventory_status=base.build_audit.commit_inventory_status,
                execution_contexts=base.build_audit.execution_contexts,
            )
            cloned = StaticCommitInventory(
                commit_sha=commit_sha,
                included_records=inc_recs,
                excluded_records=exc_recs,
                unresolved_records=unr_recs,
                build_audit=audit_copy,
                fqcn_to_records=fqcn_map,
                candidate_id_to_record=cid_map,
                source_tree_available=base.source_tree_available,
                commit_inventory_status=base.commit_inventory_status,
                external_deps_rules=base.external_deps_rules,
            )
            self._commit_cache[commit_sha] = cloned
            if len(self._commit_cache) > 64:
                self._commit_cache.popitem(last=False)
            return cloned

        # 2. Identify candidate source files inside owning module test directories
        test_file_records: Dict[str, Tuple[str, str, bool]] = {}
        extra_main_base_blobs: Dict[str, str] = {}

        for p, bsha in tree.items():
            if not p.endswith(_SOURCE_EXTENSIONS):
                continue
            mod = _find_owning_module(p)
            mc_prim = primary_mod_configs.get(mod)
            rel_in_mod = p if mod == "." else p[len(mod) + 1:]

            if rel_in_mod.startswith(("src/test/resources/", "src/test/projects/")):
                test_file_records[p] = (mod, "__RESOURCE_FIXTURE__/" + rel_in_mod, False)
                continue

            matched_root: Optional[str] = None
            in_main = False
            if mc_prim is not None:
                # Union of test_source_dirs across contexts for this module
                tdirs_union: List[str] = list(mc_prim.test_source_dirs)
                for bdl in ctx_bundles:
                    mc_c = bdl.mod_configs.get(mod)
                    if mc_c is not None:
                        for td in mc_c.test_source_dirs:
                            if td not in tdirs_union:
                                tdirs_union.append(td)
                for tdir in tdirs_union:
                    prefix = tdir.rstrip("/") + "/"
                    if rel_in_mod.startswith(prefix):
                        matched_root = rel_in_mod[len(prefix):]
                        break
                if matched_root is None and rel_in_mod.startswith("src/main/java/"):
                    if mod in main_scan_mods:
                        matched_root = rel_in_mod[len("src/main/java/"):]
                        in_main = True
                    else:
                        extra_main_base_blobs[p] = bsha
            else:
                for tdir in ("src/test/java/", "src/test/scala/", "src/test/groovy/", "test/java/"):
                    if rel_in_mod.startswith(tdir):
                        matched_root = rel_in_mod[len(tdir):]
                        break

            if matched_root is not None:
                test_file_records[p] = (mod, matched_root, in_main)

        src_blobs_needed = {p: tree[p] for p in test_file_records}
        parsed_sources = self._get_parsed_sources(src_blobs_needed)

        fqcn_info: Dict[str, ParsedSourceInfo] = {}
        short_info: Dict[str, List[ParsedSourceInfo]] = {}
        for p, info in parsed_sources.items():
            fqcn_info[info.fqcn] = info
            short_info.setdefault(info.short_name, []).append(info)

        referenced_supers = {
            info.superclass_raw.split(".")[-1]
            for info in parsed_sources.values()
            if info.superclass_raw
        }
        main_super_blobs: Dict[str, str] = {}
        for p, bsha in extra_main_base_blobs.items():
            fn = p.rsplit("/", 1)[-1]
            stem = fn.rsplit(".", 1)[0] if "." in fn else fn
            if stem in referenced_supers:
                main_super_blobs[p] = bsha
        if main_super_blobs:
            parsed_main = self._get_parsed_sources(main_super_blobs)
            for info in parsed_main.values():
                fqcn_info.setdefault(info.fqcn, info)
                short_info.setdefault(info.short_name, []).append(info)

        def _resolve_super(info: ParsedSourceInfo) -> Optional[ParsedSourceInfo]:
            if not info.superclass_raw:
                return None
            raw = info.superclass_raw.strip()
            if raw in fqcn_info:
                return fqcn_info[raw]
            for imp in info.imports:
                if imp.endswith("." + raw) and imp in fqcn_info:
                    return fqcn_info[imp]
            same_pkg = f"{info.package_name}.{raw}" if info.package_name else raw
            if same_pkg in fqcn_info:
                return fqcn_info[same_pkg]
            cands = short_info.get(raw)
            if cands and len(cands) == 1:
                return cands[0]
            return None

        def _effective_test_traits(info: ParsedSourceInfo) -> Tuple[bool, str, Tuple[str, ...]]:
            has_tests = (
                info.has_direct_test_annotations
                or info.has_runwith
                or info.has_junit3_test_methods
                or info.has_scalatest_base
                or info.has_spock_base
            )
            fw = info.test_framework
            cats: List[str] = list(info.category_groups)
            cur: Optional[ParsedSourceInfo] = info
            seen: Set[str] = {info.fqcn}
            for _ in range(12):
                if cur is None:
                    break
                nxt = _resolve_super(cur)
                if nxt is None or nxt.fqcn in seen:
                    break
                seen.add(nxt.fqcn)
                cats.extend(nxt.category_groups)
                if (
                    nxt.has_direct_test_annotations
                    or nxt.has_runwith
                    or nxt.has_junit3_test_methods
                    or nxt.has_scalatest_base
                    or nxt.has_spock_base
                ):
                    has_tests = True
                    if fw == "unknown" and nxt.test_framework != "unknown":
                        fw = nxt.test_framework
                cur = nxt
            return has_tests, fw, tuple(dict.fromkeys(cats))

        def _eval_plugin(rule: PluginRuleConfig, check_cats: Tuple[str, ...], rel_test_path: str) -> Tuple[bool, str]:
            if not rule.active_in_build:
                return False, f"{rule.plugin_name}_inactive_in_ci_lifecycle"
            if rule.skip_tests is True:
                return False, f"{rule.plugin_name}_skipTests_true"
            if rule.excludes and _matches_any_pattern(rel_test_path, rule.excludes):
                return False, f"{rule.plugin_name}_excluded_by_pattern"
            if rule.includes and not _matches_any_pattern(rel_test_path, rule.includes):
                return False, f"{rule.plugin_name}_not_matched_by_includes"
            if not rule.includes and not _matches_any_pattern(rel_test_path, DEFAULT_SUREFIRE_INCLUDES):
                return False, f"{rule.plugin_name}_not_matched_by_includes"
            if rule.excluded_groups and any(g in rule.excluded_groups for g in check_cats):
                hit = [g for g in check_cats if g in rule.excluded_groups]
                return False, f"{rule.plugin_name}_excludedGroups:{','.join(hit)}"
            if rule.groups and not any(g in rule.groups for g in check_cats):
                return False, f"{rule.plugin_name}_not_in_required_groups:{','.join(rule.groups)}"
            return True, ""

        # 3. Classify every test file cleanly against AST + isolated per-context POM/Travis rules
        included_records: List[CandidateInventoryRecord] = []
        excluded_records: List[CandidateInventoryRecord] = []
        unresolved_records: List[CandidateInventoryRecord] = []
        fqcn_to_records: Dict[str, List[CandidateInventoryRecord]] = {}
        candidate_id_to_record: Dict[str, CandidateInventoryRecord] = {}

        # Track per-context evaluations so @SuiteClasses promotions stay strictly within their own context
        n_ctxs = len(ctx_bundles)
        runnable_items: List[Tuple[str, str, str, bool, ParsedSourceInfo, str, Tuple[str, ...], List[List[str]], List[List[str]], List[bool], List[str], List[bool]]] = []

        for p in sorted(test_file_records.keys()):
            mod, rel_test_path, in_main = test_file_records[p]
            changed = p in changed_set

            if rel_test_path.startswith("__RESOURCE_FIXTURE__/"):
                stem = Path(p).stem
                rec = CandidateInventoryRecord(
                    commit_sha=commit_sha,
                    module=mod,
                    fqcn=stem,
                    short_name=stem,
                    candidate_id=f"{mod}::{stem}",
                    source_path=p,
                    test_framework="unknown",
                    plugin_scope="none",
                    static_status=STATUS_EXCLUDED_MARKER_OR_NON_TEST,
                    inventory_status=STATUS_EXCLUDED_MARKER_OR_NON_TEST,
                    included_in_inventory=False,
                    exclusion_reason="test_resource_fixture_not_source",
                    uncertainty_reason="",
                    changed_in_commit=changed,
                    has_prior_history=False,
                )
                excluded_records.append(rec)
                candidate_id_to_record[rec.candidate_id] = rec
                fqcn_to_records.setdefault(rec.fqcn, []).append(rec)
                continue

            info = parsed_sources[p]
            has_runnable_tests, eff_fw, eff_cats = _effective_test_traits(info)
            cid = f"{mod}::{info.fqcn}"

            ast_excl_reason = ""
            if info.is_interface_or_enum:
                ast_excl_reason = "marker_interface" if info.type_kind == "interface" else f"non_class_{info.type_kind}"
            elif info.is_abstract:
                ast_excl_reason = "abstract_class"
            elif not has_runnable_tests:
                if in_main:
                    continue
                ast_excl_reason = "no_runnable_test_methods"

            if ast_excl_reason:
                rec = CandidateInventoryRecord(
                    commit_sha=commit_sha,
                    module=mod,
                    fqcn=info.fqcn,
                    short_name=info.short_name,
                    candidate_id=cid,
                    source_path=p,
                    test_framework=eff_fw,
                    plugin_scope="excluded",
                    static_status=STATUS_EXCLUDED_MARKER_OR_NON_TEST,
                    inventory_status=STATUS_EXCLUDED_MARKER_OR_NON_TEST,
                    included_in_inventory=False,
                    exclusion_reason=ast_excl_reason,
                    uncertainty_reason="",
                    changed_in_commit=changed,
                    has_prior_history=False,
                    categories=eff_cats,
                )
                excluded_records.append(rec)
                candidate_id_to_record[cid] = rec
                fqcn_to_records.setdefault(info.fqcn, []).append(rec)
                continue

            if not primary_mod_configs or mod not in primary_mod_configs:
                inc_ok = _matches_any_pattern(rel_test_path, DEFAULT_SUREFIRE_INCLUDES)
                stat = STATUS_VERIFIED_CANDIDATE if inc_ok else STATUS_EXCLUDED_BY_BUILD_CONFIG
                rec = CandidateInventoryRecord(
                    commit_sha=commit_sha,
                    module=mod,
                    fqcn=info.fqcn,
                    short_name=info.short_name,
                    candidate_id=cid,
                    source_path=p,
                    test_framework=eff_fw,
                    plugin_scope="surefire" if inc_ok else "excluded",
                    static_status=stat,
                    inventory_status=stat,
                    included_in_inventory=inc_ok,
                    exclusion_reason="" if inc_ok else "default_surefire_filename_pattern_mismatch",
                    uncertainty_reason="no_pom_xml_found",
                    changed_in_commit=changed,
                    has_prior_history=False,
                    categories=eff_cats,
                )
                (included_records if inc_ok else excluded_records).append(rec)
                candidate_id_to_record[cid] = rec
                fqcn_to_records.setdefault(info.fqcn, []).append(rec)
                continue

            ctx_matches: List[List[str]] = [[] for _ in range(n_ctxs)]
            ctx_excls: List[List[str]] = [[] for _ in range(n_ctxs)]
            ctx_unres_flags: List[bool] = [False] * n_ctxs
            ctx_active_mod_flags: List[bool] = [False] * n_ctxs
            all_uncs: List[str] = []
            any_local_scanner_for_main = False

            for k_idx, bdl in enumerate(ctx_bundles):
                mc_k = bdl.mod_configs.get(mod)
                if mc_k is None:
                    continue
                if mc_k.active_in_reactor:
                    ctx_active_mod_flags[k_idx] = True
                all_uncs.extend(mc_k.uncertainty_reasons)
                deps_scanners = bdl.deps_scanned_map.get(mod, ())
                if in_main and (mc_k.scan_main_source_dir or deps_scanners):
                    any_local_scanner_for_main = True

                if not mc_k.active_in_reactor and not deps_scanners:
                    ctx_excls[k_idx].append(mc_k.module_inactive_reason)
                    continue

                if mc_k.active_in_reactor and (not in_main or mc_k.scan_main_source_dir):
                    sf_ok, sf_reason = _eval_plugin(mc_k.surefire, eff_cats, rel_test_path)
                    if sf_ok:
                        ctx_matches[k_idx].append("surefire")
                    elif sf_reason:
                        ctx_excls[k_idx].append(sf_reason)

                    fs_ok, fs_reason = _eval_plugin(mc_k.failsafe, eff_cats, rel_test_path)
                    if fs_ok:
                        ctx_matches[k_idx].append("failsafe")
                    elif fs_reason and mc_k.failsafe.configured:
                        ctx_excls[k_idx].append(fs_reason)

                for _, sc_rule, _ in deps_scanners:
                    sc_ok, sc_reason = _eval_plugin(sc_rule, eff_cats, rel_test_path)
                    if sc_ok:
                        scope_tag = sc_rule.plugin_name.replace("maven-", "").replace("-plugin", "") + ":depsToScan"
                        ctx_matches[k_idx].append(scope_tag)
                    elif sc_reason:
                        ctx_excls[k_idx].append(sc_reason)

                if not ctx_matches[k_idx]:
                    has_unres_incl = any(
                        u.startswith(("unresolved_include:", "unresolved_groups:"))
                        for u in (list(mc_k.surefire.uncertainty_reasons) + list(mc_k.failsafe.uncertainty_reasons))
                    )
                    if has_unres_incl and not any(
                        "excludedGroups:" in r or "skipTests_true" in r or "_excluded_by_pattern" in r
                        for r in ctx_excls[k_idx]
                    ):
                        ctx_unres_flags[k_idx] = True

            if in_main and not any_local_scanner_for_main:
                continue

            runnable_items.append((
                p, mod, rel_test_path, in_main, info, eff_fw, eff_cats,
                ctx_matches, ctx_excls, ctx_unres_flags, all_uncs, ctx_active_mod_flags,
            ))

        # Per-context @SuiteClasses promotion (only promotes member classes inside the same active context)
        for k_idx in range(n_ctxs):
            promos_k: Set[str] = set()
            for item in runnable_items:
                if item[7][k_idx]:  # ctx_matches[k_idx] non-empty
                    for mem_fqcn in item[4].suite_classes:
                        promos_k.add(mem_fqcn)
            if not promos_k:
                continue
            for item in runnable_items:
                if not item[7][k_idx] and item[11][k_idx] and item[4].fqcn in promos_k:
                    ex_k = item[8][k_idx]
                    if ex_k and all("not_matched_by_includes" in r or "inactive_in_ci_lifecycle" in r for r in ex_k):
                        if not any("skipTests_true" in r or "_excluded_by_pattern" in r or "excludedGroups:" in r for r in ex_k):
                            item[7][k_idx].append("surefire:suite_member")

        # Materialize final CandidateInventoryRecord per module::fqcn across contexts
        for (
            p, mod, _rel_test_path, _in_main, info, eff_fw, eff_cats,
            ctx_matches, ctx_excls, ctx_unres_flags, all_uncs, _ctx_active_mod_flags,
        ) in runnable_items:
            changed = p in changed_set
            cid = f"{mod}::{info.fqcn}"
            matched_scopes_all: List[str] = []
            for mlist in ctx_matches:
                matched_scopes_all.extend(mlist)

            if matched_scopes_all:
                static_stat = STATUS_VERIFIED_CANDIDATE
                inc_flag = True
                excl_str = ""
                plg_scope = "+".join(dict.fromkeys(matched_scopes_all))
            elif mod in unresolved_profile_mods:
                static_stat = STATUS_UNRESOLVED_INVENTORY
                inc_flag = False
                excl_str = f"module_inactive_in_reactor_profile:{mod}"
                plg_scope = "unresolved_external_ci_profile"
                all_uncs.append(unresolved_profile_mods[mod])
            elif any(ctx_unres_flags):
                flat_excls = [r for el in ctx_excls for r in el]
                static_stat = STATUS_UNRESOLVED_INVENTORY
                inc_flag = False
                excl_str = ";".join(dict.fromkeys(flat_excls))
                plg_scope = "unresolved_property"
            else:
                flat_excls = [r for el in ctx_excls for r in el]
                static_stat = STATUS_EXCLUDED_BY_BUILD_CONFIG
                inc_flag = False
                excl_str = ";".join(dict.fromkeys(flat_excls)) if flat_excls else "excluded_by_build_config"
                plg_scope = "excluded"

            rec = CandidateInventoryRecord(
                commit_sha=commit_sha,
                module=mod,
                fqcn=info.fqcn,
                short_name=info.short_name,
                candidate_id=cid,
                source_path=p,
                test_framework=eff_fw,
                plugin_scope=plg_scope,
                static_status=static_stat,
                inventory_status=static_stat,
                included_in_inventory=inc_flag,
                exclusion_reason=excl_str,
                uncertainty_reason=";".join(dict.fromkeys(all_uncs)),
                changed_in_commit=changed,
                has_prior_history=False,
                categories=eff_cats,
            )
            if inc_flag:
                included_records.append(rec)
            elif static_stat == STATUS_UNRESOLVED_INVENTORY:
                unresolved_records.append(rec)
            else:
                excluded_records.append(rec)

            candidate_id_to_record[cid] = rec
            fqcn_to_records.setdefault(info.fqcn, []).append(rec)

        # Deterministic precedence sorting: active/verified module precedes inactive module
        # for identical FQCNs without merging separate module identities.
        for rec_list in fqcn_to_records.values():
            if len(rec_list) > 1:
                rec_list.sort(
                    key=lambda r: (
                        not r.included_in_inventory,
                        r.inventory_status != STATUS_UNRESOLVED_INVENTORY,
                        r.inventory_status != STATUS_EXCLUDED_BY_BUILD_CONFIG,
                        r.module,
                    )
                )

        # Compute commit_inventory_status strictly without obscuring unresolved boundaries
        has_delegated_no_mvn = any(
            u == "delegates_to_external_travis_sh" for u in all_pom_uncertainties
        ) and not any(bdl.ctx.ci_command and "mvn" in bdl.ctx.ci_command for bdl in ctx_bundles)
        has_partial_boundary = bool(
            external_deps_rules
            or unresolved_records
            or unresolved_profile_mods
            or any(
                u.startswith((
                    "external_travis_utils_function:",
                    "external_dependenciesToScan_unresolved:",
                    "travis_sh_dynamic_it_category_filter",
                    "travis_matrix_has_non_java_web_job",
                    "unresolved_groups:",
                    "unresolved_include:",
                    "unresolved_depsToScan:",
                    "unsupported_profile_activation:",
                ))
                for u in all_pom_uncertainties
            )
        )
        if has_delegated_no_mvn:
            commit_status = COMMIT_STATUS_UNRESOLVED
        elif has_partial_boundary:
            commit_status = COMMIT_STATUS_PARTIAL
        else:
            commit_status = COMMIT_STATUS_COMPLETE

        custom_tsd_mods = tuple(
            sorted(
                m for m in all_mod_dirs
                if any(
                    m in bdl.mod_configs and len(bdl.mod_configs[m].test_source_dirs) > 3
                    for bdl in ctx_bundles
                )
            )
        )
        custom_tcls_mods = tuple(
            sorted(
                m for m in all_mod_dirs
                if any(
                    m in bdl.mod_configs and bdl.mod_configs[m].scan_main_source_dir
                    for bdl in ctx_bundles
                )
            )
        )

        audit = BuildConfigAuditRecord(
            commit_sha=commit_sha,
            ci_command=travis_cfg.ci_command,
            active_profiles=travis_cfg.active_profiles,
            active_modules=tuple(sorted(union_active_modules)),
            inactive_modules=tuple(sorted(all_mod_dirs - union_active_modules)),
            n_poms=len(pom_paths),
            n_surefire_configs=sum(1 for mc in primary_mod_configs.values() if mc.surefire.configured),
            n_failsafe_configs=sum(1 for mc in primary_mod_configs.values() if mc.failsafe.configured),
            n_excluded_group_rules=sum(
                1 for mc in primary_mod_configs.values()
                if mc.surefire.excluded_groups or mc.failsafe.excluded_groups
            ),
            custom_test_source_modules=custom_tsd_mods,
            custom_test_classes_modules=custom_tcls_mods,
            uncertainty_reasons=all_pom_uncertainties,
            source_tree_available=True,
            commit_inventory_status=commit_status,
            execution_contexts=tuple(c.label for c in travis_cfg.execution_contexts),
        )

        res = StaticCommitInventory(
            commit_sha=commit_sha,
            included_records=included_records,
            excluded_records=excluded_records,
            unresolved_records=unresolved_records,
            build_audit=audit,
            fqcn_to_records=fqcn_to_records,
            candidate_id_to_record=candidate_id_to_record,
            source_tree_available=True,
            commit_inventory_status=commit_status,
            external_deps_rules=external_deps_rules,
        )
        self._commit_cache[commit_sha] = res
        if len(self._commit_cache) > 64:
            self._commit_cache.popitem(last=False)
        self._tree_sig_cache[tree_sig] = res
        if len(self._tree_sig_cache) > 64:
            self._tree_sig_cache.popitem(last=False)
        return res
