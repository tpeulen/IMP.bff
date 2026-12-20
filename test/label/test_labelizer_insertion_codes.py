"""Residues with insertion codes: 52, 52A, 52B and 53 are four residues.

The fixture is 1OMP with residues 53 and 54 renumbered 52A and 52B and every
later residue moved down by two (55 -> 53, ...): the same atoms in the same
order, so every per-residue quantity of the renumbered file must equal the
original's residue for residue. Before 2026-12-20 the labelizer reader merged
52, 52A and 52B into one residue, the ConSurf readers kept one grade for the
three (the first from a PDB, the last from a .grades table), a labelling site
took the insertion code of the first record with its number, and an fps.json
site could not name 52A at all.
"""

import json
import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")
ONE_OMP = os.path.join(DATA, "1OMP.pdb")


def _renumbered(number):
    """1OMP's residue number -> (number, insertion code) in the fixture."""
    if number <= 52:
        return number, ""
    if number in (53, 54):
        return 52, "AB"[number - 53]
    return number - 2, ""


def _key(chain, number):
    n, icode = _renumbered(number)
    return f"{chain}{n}{icode}"


def _write_fixture(path, bfactor=None):
    """1OMP renumbered; \\p bfactor(chain, number) replaces the B-factor."""
    out = []
    for line in open(ONE_OMP):
        if line.startswith(("ATOM  ", "HETATM")) and line[21] == "A":
            number = int(line[22:26])
            n, icode = _renumbered(number) if line.startswith("ATOM") else (number, "")
            line = f"{line[:22]}{n:4d}{icode or ' '}{line[27:]}"
            if bfactor is not None:
                line = f"{line[:60]}{bfactor(number):6.2f}{line[66:]}"
        elif line.startswith(("ATOM  ", "HETATM", "TER")):
            continue
        out.append(line)
    path.write_text("".join(out))
    return str(path)


def _write_original(path, bfactor=None):
    """1OMP's chain A as it is (\\p bfactor as in #_write_fixture)."""
    out = []
    for line in open(ONE_OMP):
        if line.startswith(("ATOM  ", "HETATM")) and line[21] == "A":
            if bfactor is not None:
                line = f"{line[:60]}{bfactor(int(line[22:26])):6.2f}{line[66:]}"
        elif line.startswith(("ATOM  ", "HETATM", "TER")):
            continue
        out.append(line)
    path.write_text("".join(out))
    return str(path)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("icodes")
    return _write_fixture(d / "icode.pdb"), _write_original(d / "plain.pdb")


def test_the_residue_key_carries_the_insertion_code():
    assert bff.labelizer_residue_key("A", 52) == "A52"
    assert bff.labelizer_residue_key("A", 52, "") == "A52"
    assert bff.labelizer_residue_key("A", 52, "A") == "A52A"
    assert bff.labelizer_residue_key("H", -3, "B") == "H-3B"


def test_52_52A_52B_and_53_are_four_residues(files):
    icode, plain = files
    a = bff.labelizer_read_structure(icode)
    b = bff.labelizer_read_structure(plain)
    assert len(a.residues) == len(b.residues)
    got = [(r.seq_id, r.insertion_code, r.comp_id, len(r.atoms)) for r in a.residues]
    assert got[50:54] == [(51, "", "ALA", 5), (52, "", "ALA", 5), (52, "A", "THR", 7),
                          (52, "B", "GLY", 4)]
    assert got[54][:2] == (53, "")
    for ra, rb in zip(a.residues, b.residues):
        assert (ra.chain, ra.comp_id, list(ra.atoms), ra.n, ra.ca, ra.c, ra.o, ra.cb) == \
               (rb.chain, rb.comp_id, list(rb.atoms), rb.n, rb.ca, rb.c, rb.o, rb.cb)
        assert bff.labelizer_residue_key(ra.chain, ra.seq_id, ra.insertion_code) == \
               _key(rb.chain, rb.seq_id)
    np.testing.assert_array_equal(np.asarray(a.xyz), np.asarray(b.xyz))


def test_a_residue_follows_its_predecessor_through_insertion_codes(files):
    icode, _ = files
    s = bff.labelizer_read_structure(icode)
    r = {(x.seq_id, x.insertion_code): x for x in s.residues}
    follows = bff.labelizer_residue_follows
    assert follows(r[(51, "")], r[(52, "")])
    assert follows(r[(52, "")], r[(52, "A")])
    assert follows(r[(52, "A")], r[(52, "B")])
    assert follows(r[(52, "B")], r[(53, "")])
    assert not follows(r[(52, "A")], r[(52, "")])
    assert not follows(r[(51, "")], r[(53, "")])


def test_every_parameter_score_is_the_original_residue_s(files, tmp_path):
    """Secondary structure, exposure, depth, charge, tryptophan, conservation
    and the combination: residue for residue the plain file's, under the
    renumbered keys."""
    grade = lambda number: (number % 17) / 4.0 - 2.0   # one grade per residue
    icode = _write_fixture(tmp_path / "icode_cs.pdb", grade)
    plain = _write_original(tmp_path / "plain_cs.pdb", grade)
    model = bff.labelizer_model_paper()
    options = bff.LabelizerOptions()
    a = bff.labelizer_score_structure(files[0], model, options, icode)
    b = bff.labelizer_score_structure(files[1], model, options, plain)
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):
        assert (x.score_type, x.status, x.comp_id) == (y.score_type, y.status, y.comp_id)
        assert x.value == y.value
        assert bff.labelizer_residue_key(x.asym_id, x.seq_id, x.insertion_code) == \
               _key(y.asym_id, y.seq_id)
    combined = dict(bff.labelizer_combined_by_key(a))
    assert {"A52", "A52A", "A52B", "A53"} <= set(combined)
    assert combined == {_key("A", int(k[1:])): v
                        for k, v in dict(bff.labelizer_combined_by_key(b)).items()}


def test_conservation_from_a_pdb_one_grade_per_residue(files, tmp_path):
    grade = lambda number: number / 100.0
    pdb = _write_fixture(tmp_path / "cs.pdb", grade)
    got = dict(bff.labelizer_read_consurf(pdb))
    assert got["A52"] == pytest.approx(0.52)
    assert got["A52A"] == pytest.approx(0.53)
    assert got["A52B"] == pytest.approx(0.54)
    assert got["A53"] == pytest.approx(0.55)
    records = dict(bff.labelizer_read_consurf_records(pdb))
    assert records["A52A"].score == pytest.approx(0.53)


GRADES_HEADER = "header\n" * 13 + (
    " POS\t SEQ\t    3LATOM\tSCORE\t\tCOLOR\tCONFIDENCE INTERVAL\tCONFIDENCE INTERVAL COLORS"
    "\tMSA DATA\tRESIDUE VARIETY\n    \t    \t        \t(normalized)\t        \t               \n")


def _grades_row(pos, letter, label, score, grade):
    return (f"{pos:4d}\t   {letter}\t{label:>10}\t{score:6.3f}\t\t  {grade}\t-0.500, 0.500\t\t\t"
            f"    {grade},{grade}\t\t\t   10/12\t{letter}\n")


def test_conservation_from_a_grades_table_one_row_per_residue(tmp_path):
    """ConSurf names the residue THR52A:A; the last of 52, 52A, 52B was the
    grade of all three."""
    rows = [("A", "ALA52:A", -0.5, 7), ("T", "THR52A:A", 0.25, 4), ("G", "GLY52B:A", 1.5, 1),
            ("D", "ASP53:A", 0.75, 3), ("A", "ALA60:A", 0.1, 5)]
    p = tmp_path / "chain.grades"
    p.write_text(GRADES_HEADER + "".join(_grades_row(i, *r) for i, r in enumerate(rows, 1)))
    scores = dict(bff.labelizer_read_consurf(str(p)))
    assert scores == {"A52": pytest.approx(-0.5), "A52A": pytest.approx(0.25),
                      "A52B": pytest.approx(1.5), "A53": pytest.approx(0.75),
                      "A60": pytest.approx(0.1)}
    records = dict(bff.labelizer_read_consurf_records(str(p)))
    assert sorted(records) == ["A52", "A52A", "A52B", "A53", "A60"]
    assert (records["A52A"].score, records["A52A"].grade) == (pytest.approx(0.25), 4)
    assert records["A52B"].grade == 1


def test_a_model_boundary_is_not_an_insertion_code(tmp_path):
    """Models are split where the first atom recurs: residue 52A's N is not a
    second model of residue 52's."""
    lines = [l for l in open(_write_fixture(tmp_path / "x.pdb")) if l.startswith("ATOM")]
    first = [l for l in lines if l[22:27] in ("  52 ", "  52A")]
    p = tmp_path / "two.pdb"
    p.write_text("MODEL        1\n" + "".join(first) + "ENDMDL\nMODEL        2\n"
                 + "".join(first) + "ENDMDL\n")
    s = bff.labelizer_read_structure(str(p), True, 1)
    assert [(r.seq_id, r.insertion_code) for r in s.residues] == [(52, ""), (52, "A")]


def test_the_obstacles_of_a_site_strip_only_that_residue(files):
    icode, plain = files
    rows, plain_rows = bff.read_pdb_records(icode), bff.read_pdb_records(plain)
    for site, original in (((52, ""), 52), ((52, "A"), 53), ((52, "B"), 54)):
        kept = bff.labelling_site_obstacles(rows, "A", site[0], site[1])
        want = bff.labelling_site_obstacles(plain_rows, "A", original)
        assert [(r.x, r.y, r.z, r.atom_name) for r in kept] == \
               [(r.x, r.y, r.z, r.atom_name) for r in want]
    # 52A's side chain (THR: OG1, CG2) is gone at 52A, kept at 52
    names = lambda kept, code: [r.atom_name for r in kept
                                if r.resseq == 52 and r.insertion_code == code]
    assert names(bff.labelling_site_obstacles(rows, "A", 52, "A"), "A") == \
        ["N", "CA", "C", "O", "CB"]
    assert "OG1" in names(bff.labelling_site_obstacles(rows, "A", 52), "A")


def _points(av):
    return np.asarray(av.get_points()).reshape(-1, 4)


def test_a_labelizer_site_volume_is_placed_on_its_own_residue(files):
    icode, plain = files
    o = bff.LabelizerFRETOptions()
    o.grid_resolution = 1.2
    for site, original in (((52, ""), 52), ((52, "A"), 53), ((52, "B"), 54)):
        a = bff.labelizer_site_av(icode, "A", site[0], o, site[1])
        b = bff.labelizer_site_av(plain, "A", original, o)
        assert _points(a).shape[0] > 100
        np.testing.assert_array_equal(_points(a), _points(b))


def _position(number, insertion_code=None, **extra):
    p = {"chain_identifier": "A", "residue_seq_number": number, "atom_name": "CB",
         "linker_length": 20.0, "linker_width": 4.5, "radius1": 3.5,
         "simulation_type": "AV1", "simulation_grid_resolution": 1.0}
    if insertion_code is not None:
        p["insertion_code"] = insertion_code
    p.update(extra)
    return json.dumps(p)


def test_an_fps_position_with_an_insertion_code_is_placed_on_that_residue(files):
    """fps.json's `insertion_code` (StructureTable's name): A52A is placed on
    52A, A52 on 52 -- each equal to the original residue's volume."""
    icode, plain = files
    for (number, code), original in (((52, None), 52), ((52, ""), 52), ((52, "A"), 53)):
        a = bff.get_av_from_structure(icode, _position(number, code), 1.0)
        b = bff.get_av_from_structure(plain, _position(original), 1.0)
        assert _points(a).shape[0] > 100
        np.testing.assert_array_equal(np.asarray(a.get_attachment_point()),
                                      np.asarray(b.get_attachment_point()))
        np.testing.assert_array_equal(_points(a), _points(b))
    cb = np.asarray(bff.get_attachment_point(icode, "A", 52, "CB", "A"))
    cb_plain = np.asarray(bff.get_attachment_point(plain, "A", 53, "CB"))
    np.testing.assert_array_equal(cb, cb_plain)
    assert len(bff.get_attachment_point(icode, "A", 52, "CB", "C")) == 0   # no 52C


def test_without_insertion_codes_an_empty_code_changes_nothing():
    """A file without insertion codes: an empty `insertion_code`, or none, is
    the volume and the strip mask it always was."""
    pdb = ONE_OMP
    a = bff.get_av_from_structure(pdb, _position(53), 1.0)
    b = bff.get_av_from_structure(pdb, _position(53, ""), 1.0)
    np.testing.assert_array_equal(_points(a), _points(b))
    assert bff.default_strip_mask("A", 36, "CB") == bff.default_strip_mask("A", 36, "CB", "") \
        == "chain A and resid 36 and not name N+CA+C+O+CB"
    assert bff.default_strip_mask("A", 52, "CB", "A") == \
        "chain A and resid 52A and not name N+CA+C+O+CB"


def test_resid_52_is_not_52A(files):
    """`resid 52` names residue 52 without an insertion code (PyMOL's reading);
    `resid 52A` names 52A, and a range takes both."""
    icode, _ = files
    lines = [l for l in open(icode) if l.startswith("ATOM")]
    def residues(mask):
        kept = set(bff.strip_pdb_lines(lines, mask))
        return sorted({l[22:27].strip() for l in lines if l not in kept})
    assert residues("chain A and resid 52") == ["52"]
    assert residues("chain A and resid 52A") == ["52A"]
    assert residues("chain A and resid 52a+52B") == ["52A", "52B"]
    assert residues("chain A and resid 51-53") == ["51", "52", "52A", "52B", "53"]


def test_the_label_container_keeps_insertion_codes(files, tmp_path):
    icode, _ = files
    model = bff.LabelizerParameterList()
    model.append(bff.LabelizerParameter("cr", "C_CR1_Name", 1))
    scores = bff.labelizer_score_structure(icode, model, bff.LabelizerOptions())
    pair = bff.LabelizerFRETPairScore()
    pair.asym_id_1, pair.seq_id_1, pair.insertion_code_1 = "A", 52, "A"
    pair.asym_id_2, pair.seq_id_2 = "A", 100
    pairs = bff.LabelizerPairScoreList()
    pairs.append(pair)
    out = str(tmp_path / "s.mmfdb.pto")
    bff.labelizer_write_pto(out, icode, scores, pairs, "{}")
    back = bff.labelizer_read_pto_scores(out)
    assert [(r.seq_id, r.insertion_code) for r in back] == \
           [(r.seq_id, r.insertion_code) for r in scores]
    assert sum(r.insertion_code == "A" for r in back) == 2   # cr and combined
    (p,) = bff.labelizer_read_pto_pairs(out)
    assert (p.seq_id_1, p.insertion_code_1, p.seq_id_2, p.insertion_code_2) == (52, "A", 100, "")
