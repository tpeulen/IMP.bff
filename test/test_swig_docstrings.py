"""Docstrings of the package without IMP: signature first, then the text of the header.

utility/swig_docstrings.py merges two runs of SWIG at build time. The first
tests use the script on small sources. The last one reads docstrings of the
built module; it applies to the build without IMP, where the script runs.
"""

import ast
import importlib.util
import pathlib
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "utility" / "swig_docstrings.py"


def _script():
    if not SCRIPT.is_file():
        pytest.skip("utility/swig_docstrings.py is not beside the tests")
    spec = importlib.util.spec_from_file_location("swig_docstrings", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _docstrings(source):
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = ast.get_docstring(node)
    return found


def test_a_formula_survives_as_one_word():
    sd = _script()
    comment = r"Efficiency \f$E = 1/(1 + (r/R_0)^6)\f$ with \f$\kappa^2\f$, and \f[ \langle R \rangle" "\n" r" = \sum_i w_i r_i \f]"
    encoded, n = sd.encode_formulas(comment)
    assert n == 3
    # nothing is left that a Doxygen parser reads as a command
    assert "\\" not in encoded
    decoded = sd.decode_formulas(encoded)
    assert r":math:`E = 1/(1 + (r/R_0)^6)`" in decoded
    assert r":math:`\kappa^2`" in decoded
    assert ".. math::\n\n    \\langle R \\rangle = \\sum_i w_i r_i" in decoded


def test_headers_are_copied_with_encoded_formulas(tmp_path):
    sd = _script()
    src = tmp_path / "src" / "IMP" / "bff"
    src.mkdir(parents=True)
    (src / "a.h").write_text("//! Width \\f$\\sigma\\f$ in angstrom\ndouble f();\n", encoding="utf-8")
    (src / "b.txt").write_text("\\f$x\\f$", encoding="utf-8")
    assert sd.encode_headers(str(tmp_path / "src"), str(tmp_path / "dst")) == 1
    header = (tmp_path / "dst" / "IMP" / "bff" / "a.h").read_text(encoding="utf-8")
    assert "\\f$" not in header and "double f();" in header
    # only headers are changed
    assert (tmp_path / "dst" / "IMP" / "bff" / "b.txt").read_text(encoding="utf-8") == "\\f$x\\f$"


PLAIN = textwrap.dedent('''
    def mean_distance(p1, p2, n=5):
        r"""mean_distance(std::vector< double,std::allocator< double > > const & p1, std::vector< double,std::allocator< double > > const & p2, int n=5) -> double"""
        return 0

    def undocumented(x):
        r"""undocumented(double x) -> double"""
        return 0

    def written_by_hand(x):
        """A Python helper with its own text."""
        return 0

    class Volume(object):
        r"""Proxy of C++ IMP::bff::Volume class."""

        def get_points(self):
            r"""get_points(Volume self) -> std::vector< double,std::allocator< double > >"""
            return 0

        def no_text(self):
            return 0
''')

DOXYGEN = textwrap.dedent('''
    def mean_distance(p1, p2, n=5):
        r"""
        Mean distance %s between two clouds.
           Uses #IMP::bff::get_av and "quotes". :rtype: float
           :return: the distance (angstrom), NaN for an empty cloud
           :type p1: std::vector< double,std::allocator< double > >, in
           :param p1: points of the first cloud (angstrom)
           :type n: int, in, optional
           :param n: number of samples
        """
        return 0

    def undocumented(x):
        return 0

    def written_by_hand(x):
        """A Python helper with its own text."""
        return 0

    class Volume(object):
        r"""The space a dye reaches, in \u00c5."""

        def get_points(self):
            r"""Coordinates of the grid points (angstrom)."""
            return 0

        def no_text(self):
            return 0
''')


def test_the_text_of_the_header_follows_the_signature():
    sd = _script()
    word, _ = sd.encode_formulas(r"\f$\langle R_{DA}\rangle\f$")
    merged, n = sd.merge_sources(PLAIN, DOXYGEN % word)
    assert n == 3
    doc = _docstrings(merged)
    lines = doc["mean_distance"].split("\n")
    # the signature stays the first line, with the short form of a vector
    assert lines[0] == "mean_distance(std::vector<double> const & p1, std::vector<double> const & p2, int n=5) -> double"
    assert lines[1] == ""
    assert lines[2] == r"Mean distance :math:`\langle R_{DA}\rangle` between two clouds."
    assert lines[3] == 'Uses ``get_av`` and "quotes".'
    # the fields start their own lines, after one empty line
    assert lines[4] == ""
    assert lines[5] == ":rtype: float"
    assert ":type p1: std::vector<double>" in lines
    assert ":type n: int, optional" in lines
    assert ":param p1: points of the first cloud (angstrom)" in lines
    # a class has no signature: its text replaces SWIG's placeholder
    assert doc["Volume"] == "The space a dye reaches, in \u00c5."
    assert doc["get_points"] == "get_points(Volume self) -> std::vector<double>\n\nCoordinates of the grid points (angstrom)."
    # nothing is invented where the header says nothing
    assert doc["undocumented"] == "undocumented(double x) -> double"
    assert doc["written_by_hand"] == "A Python helper with its own text."
    assert doc["no_text"] is None


def test_three_quotes_or_a_last_backslash_do_not_end_the_docstring():
    sd = _script()
    text = 'Returns """x""" as it is.\nA path ends with a backslash \\'
    literal = sd._literal(text, 4)
    value = ast.literal_eval(literal)
    assert value.strip() == "Returns \'\'\'x\'\'\' as it is.\n    A path ends with a backslash \\"


def test_a_merged_module_is_python():
    sd = _script()
    merged, _ = sd.merge_sources(PLAIN, DOXYGEN % "x")
    namespace = {}
    exec(compile(merged, "merged", "exec"), namespace)
    assert namespace["mean_distance"](1, 2) == 0
    assert namespace["Volume"]().get_points() == 0


def test_the_built_module_describes_its_functions():
    bff = pytest.importorskip("IMP.bff")
    if bff.get_build() != "core":
        pytest.skip("the IMP module takes its docstrings from IMP's build tools")
    doc = bff.fret_efficiency.__doc__
    first = doc.strip().split("\n")[0]
    assert first.startswith("fret_efficiency(") and "forster_radius=52.0" in first
    assert "FRET efficiency" in doc
    doc = bff.get_av_from_pdb.__doc__
    assert doc.strip().startswith("get_av_from_pdb(")
    assert ":param grid_resolution:" in doc
    # a formula is LaTeX, not what is left of it after a Doxygen parser
    assert r":math:`\langle R_{DA}\rangle_E`" in bff.mean_fret_distance.__doc__
    assert not bff.ProbeAccessibleVolume.__doc__.startswith("Proxy of C++")
