"""Insertion codes in the IMP connection layer: 52, 52A, 52B, 53.

The fixture of test_labelizer_insertion_codes.py (1OMP with 53/54 renumbered
52A/52B, the rest moved down by two). A probe position, a backbone frame, a
stripped site, a FlexFit reference and a docking reference atom name 52A
exactly; 52 is the residue without an insertion code. Before 2026-12-21 they
named a residue by (chain, number) and took whichever of 52, 52A and 52B an
IMP Selection returned first. Positions without a code write what they did.
"""

import json

import pytest

import IMP
import IMP.atom
import IMP.core
import IMP.bff as bff

from test_labelizer_insertion_codes import _write_fixture, _write_original


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("icodes_imp")
    return _write_fixture(d / "icode.pdb"), _write_original(d / "plain.pdb")


_MODELS = []


def _read(path):
    m = IMP.Model()
    _MODELS.append(m)      # a hierarchy does not keep its model alive
    return IMP.atom.read_pdb(path, m, IMP.atom.NonWaterPDBSelector())


def _xyz(particles):
    return [tuple(IMP.core.XYZ(p).get_coordinates()) for p in particles]


# ----------------------------------------------------------- ProbePosition --

def test_a_probe_position_names_its_insertion_code():
    p = bff.ProbePosition("A", 52, "CB", "", "unspecified", "A")
    assert p.insertion_code == "A"
    assert p.key == "A:52A:CB"
    info = json.loads(p.source_info)
    assert info["insertion_code"] == "A"
    assert bff.probe_position_from_source_info(p.source_info) == p
    assert p != bff.ProbePosition("A", 52, "CB")


def test_a_position_without_a_code_writes_what_it_did():
    p = bff.ProbePosition("A", 52, "CB")
    assert p.key == "A:52:CB"
    assert set(json.loads(p.source_info)) == {
        "chain_identifier", "residue_seq_number", "atom_name"}


def test_the_insertion_code_is_a_dictionary_item():
    items = json.loads(bff.probe_position_flrcif_items())
    assert items["insertion_code"] == "_flr_poly_probe_position.pdbx_PDB_ins_code"
    assert json.loads(bff.quencher_flrcif_items())["insertion_code"] == \
        "_flr_poly_probe_position.pdbx_PDB_ins_code"


# ---------------------------------------------------------- the site frame --

def test_the_probe_site_on_52A_is_the_original_53(files):
    icode, plain = files
    h, g = _read(icode), _read(plain)
    assert _xyz(bff.resolve_probe_site(h, "A", 52, "A")) == \
        _xyz(bff.resolve_probe_site(g, "A", 53))
    assert _xyz(bff.resolve_probe_site(h, "A", 52, "B")) == \
        _xyz(bff.resolve_probe_site(g, "A", 54))
    assert _xyz(bff.resolve_probe_site(h, "A", 52)) == \
        _xyz(bff.resolve_probe_site(g, "A", 52))
    with pytest.raises(ValueError):
        bff.resolve_probe_site(h, "A", 52, "C")


def test_the_side_chain_strip_takes_one_residue(files):
    icode, plain = files
    h, g = _read(icode), _read(plain)
    assert bff.strip_sidechain_at_site(h, "A", 52, [], "A") == \
        bff.strip_sidechain_at_site(g, "A", 53, [])
    # 52A's side chain is gone, 52B's (a glycine) and 52's are untouched
    left = bff.select_insertion_code(
        IMP.atom.Selection(h, chain_id="A", residue_index=52).get_selected_particles(), "A")
    names = {IMP.atom.Atom(p).get_atom_type().get_string() for p in left}
    assert names <= {"N", "CA", "C", "O", "OXT"}
    assert bff.residue_insertion_code(left[0]) == "A"


def test_the_anchor_cbeta_names_52A(files):
    icode, plain = files
    on = bff.get_anchor_cb_position(_read(icode), "A", 52, "", 0.01, "A")
    ref = bff.get_anchor_cb_position(_read(plain), "A", 53)
    assert tuple(on) == tuple(ref)


# ------------------------------------------------- frames and hierarchies --

def test_a_frame_round_trips_its_insertion_codes(files):
    icode, _ = files
    frame = bff.protein_frame_from_hierarchy(_read(icode))
    codes = set(zip(frame.residue_indices, frame.insertion_codes))
    assert {(52, ""), (52, "A"), (52, "B")} <= codes
    m = IMP.Model()
    back = bff.protein_frame_from_hierarchy(bff.hierarchy_from_protein_frame(frame, m))
    assert list(back.insertion_codes) == list(frame.insertion_codes)
    assert list(back.residue_indices) == list(frame.residue_indices)


# ------------------------------------------------------------------ FlexFit --

def test_a_flexfit_block_names_52A(files):
    icode, _ = files
    h = _read(icode)
    block = {"Flexible residues": [
                 {"chain_identifier": "A", "residue_seq_number": 52,
                  "insertion_code": "A"}],
             "Bonds": [[{"chain_identifier": "A", "residue_seq_number": 52,
                         "insertion_code": "A", "atom_name": "CA"},
                        {"chain_identifier": "A", "residue_seq_number": 52,
                         "insertion_code": "A", "atom_name": "CB"}]]}
    sel = bff.read_angle_file(h, json.dumps(block))
    assert [bff.residue_insertion_code(p) for p in sel.get_residues()] == ["A"]
    assert len(sel.get_bonds()) == 1
    refs = [bff.AtomReference("A", 52, "", "A")]
    (pi,) = bff.select_flexible_residues(h, refs)
    r = IMP.atom.Residue(h.get_model(), pi)
    assert r.get_index() == 52 and bff.residue_insertion_code(r.get_particle()) == "A"
