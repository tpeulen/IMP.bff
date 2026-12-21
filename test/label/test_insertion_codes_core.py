"""Insertion codes in the core's residue-keyed paths: 52, 52A, 52B, 53.

The fixture is test_labelizer_insertion_codes.py's: 1OMP chain A with
residues 53 and 54 renumbered 52A and 52B and every later residue moved down
by two -- the same atoms in the same order. So a site on 52A of the fixture
must give what a site on 53 of the original gives, number for number, and a
site on 52 what 52 gives. Before 2026-12-21 the rotamer site, its steric
mask, the quencher rotamers, the fps rotamer positions and the legacy FPS
converter named a residue by (chain, number) only: 52A could not be named,
and a site on 52 masked 52A and 52B out of its own obstacles.

Files without insertion codes write exactly what they wrote before; the
identity tests below hold that.
"""

import json
import os

import numpy as np
import pytest

import IMP.bff as bff

from test_labelizer_insertion_codes import _write_fixture, _write_original

LIBRARY = "AlexaFluor 594 C1R cutoff30"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("icodes_core")
    return _write_fixture(d / "icode.pdb"), _write_original(d / "plain.pdb")


# ------------------------------------------------------------------ frames --

def test_a_frame_carries_the_insertion_codes(files):
    icode, plain = files
    frame = bff.load_protein_frames(icode, 1)[0]
    codes = list(frame.insertion_codes)
    assert len(codes) == frame.n_atoms
    by_residue = {(r, c) for r, c in zip(frame.residue_indices, codes)}
    assert {(52, ""), (52, "A"), (52, "B"), (53, "")} <= by_residue
    # a file without any: every code is empty
    assert set(bff.load_protein_frames(plain, 1)[0].insertion_codes) == {""}


def _backbone(frame, residue, code=None):
    kwargs = {} if code is None else {
        "insertion_codes": frame.insertion_codes, "insertion_code": code}
    return np.asarray(bff.resolve_backbone_site(
        frame.coords, frame.atom_names, frame.chain_ids,
        frame.residue_indices, "A", residue, **kwargs))


def test_the_backbone_site_names_52A(files):
    icode, plain = files
    f = bff.load_protein_frames(icode, 1)[0]
    g = bff.load_protein_frames(plain, 1)[0]
    np.testing.assert_array_equal(_backbone(f, 52, "A"), _backbone(g, 53))
    np.testing.assert_array_equal(_backbone(f, 52, "B"), _backbone(g, 54))
    np.testing.assert_array_equal(_backbone(f, 52, ""), _backbone(g, 52))
    with pytest.raises(ValueError):
        _backbone(f, 52, "C")
    # no codes given: the first residue numbered 52, as before
    np.testing.assert_array_equal(_backbone(f, 52), _backbone(g, 52))


def test_the_site_mask_is_one_residue(files):
    icode, _ = files
    f = bff.load_protein_frames(icode, 1)[0]
    names, res, chains = f.atom_names, f.residue_indices, f.chain_ids
    codes = list(f.insertion_codes)
    mask = np.asarray(bff.site_mask(names, res, 52, "A", chains, False,
                                    codes, "A"))
    picked = {(r, c) for r, c, m in zip(res, codes, mask) if m}
    assert picked == {(52, "A")}
    # without codes the number alone, as before: 52, 52A and 52B
    old = np.asarray(bff.site_mask(names, res, 52, "A", chains, False))
    assert {(r, c) for r, c, m in zip(res, codes, old) if m} == {
        (52, ""), (52, "A"), (52, "B")}


# ---------------------------------------------------------- rotamer sites --

def _ensemble(path, residue, code=""):
    return bff.ProbeRotamerEnsemble.from_site(
        path, "A", residue, LIBRARY, insertion_code=code)


def test_a_rotamer_site_on_52A_is_the_original_53(files):
    icode, plain = files
    site = _ensemble(icode, 52, "A")
    ref = _ensemble(plain, 53)
    assert site.insertion_code == "A" and site.residue == 52
    assert site.position_name == "A52A"
    assert site.params["insertion_code"] == "A"
    np.testing.assert_array_equal(np.asarray(site.get_weights()),
                                  np.asarray(ref.get_weights()))
    np.testing.assert_array_equal(np.asarray(site.get_centres()),
                                  np.asarray(ref.get_centres()))


def test_a_rotamer_site_on_52_sees_52A_as_an_obstacle(files):
    """Before, a site on 52 masked 52A and 52B as its own residue."""
    icode, plain = files
    site = _ensemble(icode, 52)
    ref = _ensemble(plain, 52)
    assert site.insertion_code == "" and site.position_name == "A52"
    assert "insertion_code" not in site.params
    np.testing.assert_array_equal(np.asarray(site.get_weights()),
                                  np.asarray(ref.get_weights()))
    np.testing.assert_array_equal(np.asarray(site.get_energies()),
                                  np.asarray(ref.get_energies()))


# -------------------------------------------------------- fps rotamer file --

def test_the_rotamer_payload_writes_the_code_only_where_there_is_one():
    plain = bff.fps_rotamer_position_payload("A", 52, LIBRARY)
    assert "insertion_code" not in json.loads(plain)
    assert plain == bff.fps_rotamer_position_payload("A", 52, LIBRARY,
                                                     insertion_code="")
    coded = json.loads(bff.fps_rotamer_position_payload(
        "A", 52, LIBRARY, insertion_code="A"))
    assert coded["insertion_code"] == "A"
    back = bff.fps_rotamer_position_from_payload("s", json.dumps(coded))
    assert (back.chain, back.residue, back.insertion_code) == ("A", 52, "A")
    # a residue written with its code
    spelled = bff.fps_rotamer_position_from_payload(
        "s", json.dumps({"chain_identifier": "A", "resid": "52A"}))
    assert (spelled.residue, spelled.insertion_code) == (52, "A")


# -------------------------------------------------------------- fps.json --

def test_the_schema_names_the_insertion_code():
    fields = {f.name: f for f in bff.fps_position_fields()}
    assert "insertion_code" in fields
    report = bff.validate_position(json.dumps(
        {"chain_identifier": "A", "residue_seq_number": 52,
         "insertion_code": "A", "atom_name": "CB"}), "A52A")
    assert not report.errors and not report.warnings


def _lps(tmp_path, icode):
    pdb = tmp_path / "mol.pdb"
    pdb.write_text(
        f"ATOM      1  CA  ALA A  52{icode or ' '}     11.000  12.000  13.000  1.00  0.00\n"
        f"ATOM      2  CB  ALA A  52{icode or ' '}     14.000  15.000  16.000  1.00  0.00\n"
        "END\n")
    lps = tmp_path / "LPs.txt"
    lps.write_text("site1 mol Alexa488 AV1 20.0 4.5 3.5 2\n")
    return json.loads(bff.read_fps_json(str(lps), pdb_paths=[str(pdb)]).positions)


def test_the_legacy_converter_carries_the_code(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    coded = _lps(tmp_path / "a", "A")["site1"]
    plain = _lps(tmp_path / "b", "")["site1"]
    assert coded["insertion_code"] == "A"
    assert coded["residue_seq_number"] == 52 == plain["residue_seq_number"]
    assert "insertion_code" not in plain
    coded.pop("insertion_code")
    assert coded == plain


# ------------------------------------------------------- quencher rotamers --

def _library():
    from pathlib import Path
    path = Path(bff.get_data_path("rotamer_library")) / "sidechains.drot.pto"
    if not path.exists():
        pytest.skip("IMP.bff's side-chain library is not installed")
    return str(path)


def _columns(path):
    t = bff.parse_structure_table(path)
    return (list(t.chain), list(np.asarray(t.res_id)), list(t.res_name),
            list(t.atom_name), np.asarray(t.xyz).ravel().tolist(),
            list(t.insertion_code))


def test_a_quencher_rotamer_on_52A_is_the_original_53(files):
    library = _library()
    icode, plain = files
    chains, res, names, atoms, xyz, codes = _columns(icode)
    on = bff.quencher_rotamer_ensemble(chains, res, names, atoms, xyz, "A", 52,
                                       library, ["OG1"], 2.8, codes, "A")
    p_chains, p_res, p_names, p_atoms, p_xyz, _ = _columns(plain)
    ref = bff.quencher_rotamer_ensemble(p_chains, p_res, p_names, p_atoms, p_xyz,
                                        "A", 53, library, ["OG1"])
    assert (on.res_name, on.res_id, on.insertion_code) == ("THR", 52, "A")
    assert ref.insertion_code == ""
    np.testing.assert_array_equal(np.asarray(on.get_centres()),
                                  np.asarray(ref.get_centres()))
    np.testing.assert_array_equal(np.asarray(on.get_probabilities()),
                                  np.asarray(ref.get_probabilities()))
    # 52 is the ALA, which has no OG1
    with pytest.raises(ValueError):
        bff.quencher_rotamer_ensemble(chains, res, names, atoms, xyz, "A", 52,
                                      library, ["OG1"], 2.8, codes, "")


def test_a_quencher_names_its_insertion_code():
    trp = bff.Quencher("TRP", ["NE1"])
    located = trp.at("A", 52, "A")
    assert (located.asym_id, located.seq_id, located.insertion_code) == ("A", 52, "A")
    assert trp.at("A", 52).insertion_code == ""
