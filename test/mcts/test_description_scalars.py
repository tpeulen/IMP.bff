"""The scalars of the descriptions in ``data/model_search``.

A scalar is a number an application sets: a switch, a dead time, the ends of the
fit range. One that no rule reads is offered to the user and does nothing. Two
names for one quantity, and an application sets the one it knows and not the
other.
"""

import collections
import json
import pathlib
import re

import pytest

import IMP.bff as bff

FOLDER = pathlib.Path(bff.get_data_path("model_search/index.json")).parent
#: Where a scalar is declared or labelled, not read.
DECLARED = ("scalars", "optional_scalars", "presentation")


def _descriptions():
    found = {}
    for path in sorted(FOLDER.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict):
            found[path.stem] = document
    return found


DESCRIPTIONS = _descriptions()


def _scalars(document):
    return set(document.get("scalars", [])) | set(document.get("optional_scalars", {}))


def _words(value):
    """The names used in the expressions below *value*."""
    if isinstance(value, dict):
        return {w for k, v in value.items() if k != "_comment" for w in _words(v)}
    if isinstance(value, list):
        return {w for v in value for w in _words(v)}
    return set(re.findall(r"[A-Za-z_]\w*", value)) if isinstance(value, str) else set()


@pytest.mark.parametrize("name", DESCRIPTIONS)
def test_every_scalar_is_read_by_a_rule(name):
    document = DESCRIPTIONS[name]
    rules = {k: v for k, v in document.items() if k not in DECLARED}
    assert _scalars(document) - _words(rules) == set()
    shown = set(document.get("presentation", {}).get("scalars", {}))
    assert shown - _scalars(document) == set()


def test_a_label_belongs_to_one_scalar():
    names = collections.defaultdict(set)
    for document in DESCRIPTIONS.values():
        for name, shown in document.get("presentation", {}).get("scalars", {}).items():
            names[shown["label"]].add(name)
    assert {k: sorted(v) for k, v in names.items() if len(v) > 1} == {}
