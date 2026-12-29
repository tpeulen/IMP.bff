"""Every place that states IMP.bff's licence states the same one: LGPL-2.1-or-later.

IMP.bff is an IMP module, and IMP licenses its LGPL modules under the GNU Lesser
GPL, version 2.1 or later; ``COPYING.LGPL`` is that text. The pip package once
declared ``MPL-2.0`` while shipping ``COPYING.LGPL``, and the Sphinx docs said
LGPL-3 -- three licences for one library, which is what a downstream package
(ChiSurf's installer, the labelizer site) then has to guess between. This test
ties every declaration to the one text the repository ships.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPDX = "LGPL-2.1-or-later"


def test_the_shipped_text_is_lgpl_2_1():
    head = (ROOT / "COPYING.LGPL").read_text(encoding="utf-8")[:400]
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in head
    assert "Version 2.1" in head


def test_pyproject_declares_lgpl():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^license\s*=\s*(.+)$', text, re.M)
    assert match, "pyproject.toml declares no licence"
    assert SPDX in match.group(1)


def test_recipes_declare_lgpl():
    for name in ("recipe.yaml", "recipe-core.yaml"):
        text = (ROOT / "conda-recipe" / name).read_text(encoding="utf-8")
        assert re.search(r"^\s*license:\s*" + re.escape(SPDX) + r"\s*$", text, re.M), name
        assert "COPYING.LGPL" in text, name


def test_no_document_names_another_licence_for_the_module():
    for rel in ("README.md", "doc/about.rst", "pyproject.toml",
                "conda-recipe/recipe.yaml", "conda-recipe/recipe-core.yaml"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "MPL-2.0" not in text, rel
        assert "LGPL-3" not in text, rel
        assert "lgpl-3.0" not in text, rel


# --------------------------------------------------------------------------
# Code and data of other projects: NOTICE and licenses/
# --------------------------------------------------------------------------

def _notice():
    return (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_every_licence_text_that_notice_names_is_there():
    named = set(re.findall(r"licenses/[A-Za-z0-9_.+-]+\.txt", _notice()))
    assert len(named) >= 20
    for rel in sorted(named):
        assert (ROOT / rel).is_file(), rel


def test_every_licence_text_is_named_in_notice():
    notice = _notice()
    for path in sorted((ROOT / "licenses").iterdir()):
        assert "licenses/" + path.name in notice, path.name


def test_notice_names_every_file_with_a_foreign_licence_line():
    """A source file with an SPDX line of another licence, or one that says
    it is vendored or ported, is in NOTICE by its name."""
    notice = _notice()
    for rel in ("include/internal/pcg_random.h", "include/internal/json.h",
                "include/internal/CLI11.h", "gpu/webgpu.h",
                "include/internal/ptolib.h", "pyext/include/numpy.i",
                "src/internal/ProteinSidechainFaspr.h",
                "src/internal/Lbfgsb.cpp", "src/internal/Lsoda.cpp",
                "include/internal/MlpMath.h", "include/internal/GgufIo.h",
                "src/fit/FitMinimizer.cpp",
                "src/spectroscopy/KineticNetwork.cpp",
                "include/internal/AVLatticeKernel.h",
                "src/structure/TrajectoryIO.cpp",
                "data/olga_vdw_radii.csv", "data/dyes.mmfdb.pto"):
        assert (ROOT / rel).exists(), rel
        assert rel in notice or rel.rsplit("/", 1)[1] in notice, rel
    for path in sorted((ROOT / "include" / "internal").iterdir()):
        head = path.read_text(encoding="utf-8", errors="replace")[:600]
        if "SPDX-License-Identifier" in head:
            assert path.name in notice, path.name


def test_packages_carry_notice_and_the_licence_texts():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    files = re.search(r"wheel\.license-files\s*=\s*\[(.*?)\]", text, re.S).group(1)
    assert '"NOTICE"' in files and '"licenses/*"' in files
    for name in ("recipe.yaml", "recipe-core.yaml"):
        recipe = (ROOT / "conda-recipe" / name).read_text(encoding="utf-8")
        assert re.search(r"^\s*- NOTICE\s*$", recipe, re.M), name
        assert re.search(r"^\s*- licenses/\*\s*$", recipe, re.M), name
