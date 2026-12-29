"""One version in every place that names it.

The wheel takes its version from the git tag. The conda recipes and the build
of the core without pip (``standalone/CMakeLists.txt``) name it in a file, and
the release notes carry it in their file name.
"""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _recipe_version(name):
    path = ROOT / "conda-recipe" / name
    if not path.exists():
        pytest.skip("the conda recipes are not in this source tree")
    text = path.read_text(encoding="utf-8")
    return re.search(r'^\s*version:\s*"([^"]+)"', text, re.M).group(1)


def test_the_two_recipes_of_this_library_name_one_version():
    assert _recipe_version("recipe.yaml") == _recipe_version("recipe-core.yaml")


def test_the_core_built_without_pip_names_the_version_of_its_recipe():
    text = (ROOT / "standalone" / "CMakeLists.txt").read_text(encoding="utf-8")
    module = re.search(r'set\(_imp_bff_module_version "([0-9][^"]*)"\)', text).group(1)
    project = re.search(r'set\(_imp_bff_version "([0-9][^"]*)"\)', text).group(1)
    assert module == _recipe_version("recipe-core.yaml")
    # project() takes digits and dots only: the same version without "a2"
    assert re.match(r"^[0-9]+(\.[0-9]+)*", module).group(0) == project


def test_the_release_notes_of_this_version_exist():
    version = _recipe_version("recipe-core.yaml")
    notes = ROOT / "doc" / "whats_new"
    if not notes.exists():
        pytest.skip("the documentation is not in this source tree")
    assert (notes / f"v{version}.rst").exists()
    assert f"v{version}" in (ROOT / "doc" / "whats_new.rst").read_text(encoding="utf-8")
