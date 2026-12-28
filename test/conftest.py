"""Shared fixtures."""

import collections
import importlib.util
import os
import re

import pytest

# The tests pin volumes computed with FPS's link search. Since 2026-12-01 the
# default is the fast search unless IMP_BFF_AV_LINK_SEARCH says otherwise
# (owner: "fps compat not really needed, ctrl via ENV read by BFF"); the suite
# keeps FPS's so its pins keep their meaning. test_av_link_search.py checks
# the default itself with the variable cleared.
os.environ.setdefault("IMP_BFF_AV_LINK_SEARCH", "fps")


# --- the standalone lane -----------------------------------------------------
# The core builds without IMP (PRD-137). Under that build `import IMP.bff`
# works and nothing else of IMP exists, so a test file that names another IMP
# module -- IMP.atom, IMP.Model, IMP.test -- cannot even be imported. Those
# files are the connection layer's tests; they are deselected here, not
# forked, so the one suite serves both builds. Two rules, both cheap: any
# `IMP.<something other than bff>` in the text, or a `from IMP.bff import`
# of a name the standalone module does not have (a layer function).
_STANDALONE = importlib.util.find_spec("IMP.atom") is None
_NEEDS_IMP = re.compile(r"\bIMP\.(?!bff\b)[A-Za-z_]")
_FROM_BFF = re.compile(r"^\s*from IMP\.bff import \(?([^)\n]*(?:\n[^)]*)?)\)?", re.M)


_BFF_ALIAS = re.compile(r"^\s*(?:import IMP\.bff as (\w+)|from IMP import bff(?: as (\w+))?)", re.M)


def _uses_a_layer_name(text):
    """True when the file names something IMP.bff only has under IMP: a
    `from IMP.bff import x`, or an attribute `IMP.bff.x` / `bff.x` through
    any alias the file declares, where x is not in the standalone module."""
    import IMP.bff
    for m in _FROM_BFF.finditer(text):
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m.group(1).split("#")[0]):
            if name != "as" and not hasattr(IMP.bff, name):
                return True
    aliases = {"IMP.bff"}
    for m in _BFF_ALIAS.finditer(text):
        aliases.add(m.group(1) or m.group(2) or "bff")
    for alias in aliases:
        for name in set(re.findall(r"\b" + re.escape(alias) + r"\.([A-Za-z_]\w*)", text)):
            if not hasattr(IMP.bff, name):
                return True
    return False


def pytest_ignore_collect(collection_path, config):
    if not _STANDALONE or collection_path.suffix != ".py":
        return None
    try:
        text = collection_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if _NEEDS_IMP.search(text) or _uses_a_layer_name(text):
        return True
    return None


def pytest_report_header(config):
    if _STANDALONE:
        return "IMP.bff lane: standalone (no IMP; files naming other IMP modules are not collected)"
    return "IMP.bff lane: IMP build"


# --- what was not run --------------------------------------------------------
def _skip_reasons(reports):
    """Skipped tests counted by reason, most frequent first: [(reason, tests, whole files)]."""
    tests, files = collections.Counter(), collections.Counter()
    for report in reports:
        where = report.longrepr
        reason = where[2] if isinstance(where, tuple) else str(where)
        reason = reason[len("Skipped: "):] if reason.startswith("Skipped: ") else reason
        # a file skipped while it is read never says how many tests it holds
        (files if report.when == "collect" else tests)[" ".join(reason.split())] += 1
    return sorted(((r, tests[r], files[r]) for r in tests.keys() | files.keys()), key=lambda x: (-x[1], -x[2], x[0]))


def pytest_terminal_summary(terminalreporter):
    """Say why tests were skipped and how many, in every run.

    A folder or package that is missing can switch off a large part of the suite,
    and the run stays green. On GitHub a missing folder is a warning on the page of
    the run as well.
    """
    reasons = _skip_reasons(terminalreporter.stats.get("skipped", []))
    if not reasons:
        return
    terminalreporter.section("not run: tests (and whole files) by reason")
    for reason, tests, files in reasons:
        terminalreporter.write_line(f"{tests:5d} {f'(+{files} files)' if files else '':12s} {reason}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for reason, tests, files in reasons:
            if "not checked out" in reason:
                terminalreporter.write_line(f"::warning title=Tests not run::{tests} tests, {files} whole files: {reason}")
