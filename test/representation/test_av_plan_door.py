"""One door for the accessible volumes of a labelling plan (fps.json).

`get_avs_for_structure` computes the volumes of a whole `Positions` section
and `get_av_from_structure` that of one position. A program that hands its
positions over as they are gets every field applied; a program that reads a
list of fields of its own forgets some, and nobody sees it: a plan with a
contact volume gave distances 2.2 A off that way.

Each field is checked by what it must do to the volume. The comparison with
the restraint of a docking run, which needs IMP, is in
`test/test_av_structure_door.py`.
"""

import glob
import json
import os
import tempfile

import numpy as np
import pytest

import IMP.bff as bff

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "input", "av_structure_door")
PDB = os.path.join(_DATA, "t4l_3gun.pdb")
STEP = 1.5


def position(**fields):
    p = {"chain_identifier": "A", "residue_seq_number": 132, "atom_name": "CB",
         "linker_length": 20.0, "linker_width": 4.5, "radius1": 3.5,
         "simulation_type": "AV1", "simulation_grid_resolution": STEP}
    p.update(fields)
    return p


def volume(pdb=PDB, **fields):
    return bff.get_avs_for_structure(json.dumps({"P": position(**fields)}), str(pdb))["P"]


def points(av):
    return np.asarray(av.get_points(), dtype=float).reshape(-1, 4)


def cells(av):
    """The reached grid points, as a set."""
    return {tuple(row) for row in np.round(points(av)[:, :3], 3)}


@pytest.fixture(scope="module")
def plain():
    return volume()


def test_a_plan_gives_the_volumes_of_its_positions():
    with open(os.path.join(_DATA, "t4l_network.fps.json"), encoding="utf-8") as fh:
        positions = json.load(fh)["Positions"]
    avs = bff.get_avs_for_structure(json.dumps(positions), PDB)
    assert sorted(avs) == sorted(positions) and len(avs) == 17
    for name, p in positions.items():
        one = bff.get_av_from_structure(PDB, json.dumps(p), p["simulation_grid_resolution"])
        np.testing.assert_array_equal(points(avs[name]), points(one))
        np.testing.assert_array_equal(np.asarray(avs[name].get_density()), np.asarray(one.get_density()))
        assert avs[name].get_position_name() == name


def test_the_contact_volume_weights_the_cloud(plain):
    contact = volume(contact_volume_thickness=3.0, contact_volume_trapped_fraction=0.6)
    a, b = points(plain), points(contact)
    np.testing.assert_array_equal(a[:, :3], b[:, :3])
    assert np.all(a[:, 3] == 1.0)
    low, high = np.unique(np.round(b[:, 3], 9))
    trapped = b[np.isclose(b[:, 3], high), 3].sum() / b[:, 3].sum()
    assert low < high and trapped == pytest.approx(0.6, abs=1e-6)
    shift = np.linalg.norm(np.average(a[:, :3], axis=0) - np.average(b[:, :3], axis=0, weights=b[:, 3]))
    assert shift > 0.5


def test_the_chain_weighting_follows_the_table_of_path_lengths(plain):
    """For a dye linker the shipped table grows with the path length and is 0 on
    short paths (okf/validation/chain_weighting.md): the outer shell is left."""
    weighted = volume(chain_weighting=True)
    a, b = points(plain), points(weighted)
    assert cells(weighted) < cells(plain)
    assert np.unique(b[:, 3]).size > 10
    origin = np.asarray(plain.get_attachment_point())
    far = lambda p: np.average(np.linalg.norm(p[:, :3] - origin, axis=1), weights=p[:, 3])
    assert far(b) > far(a) + 1.0
    # the search keeps its arrays for the next volume, which must not be weighted
    np.testing.assert_array_equal(points(volume()), a)


def test_the_link_search_is_the_positions_own(plain):
    fps, fast = volume(link_search="fps"), volume(link_search="fast")
    assert cells(fast) < cells(fps)
    assert cells(plain) == cells(volume(link_search=bff.av_default_link_search()))
    with pytest.raises(Exception, match="link_search"):
        volume(link_search="olga")


def test_larger_radii_leave_less_room(plain):
    n = [len(cells(volume(radius_scale=s))) for s in (0.7, bff.AV_DEFAULT_RADIUS_SCALE, 1.0)]
    assert n[0] > n[1] > n[2] and n[1] == len(cells(plain))


def test_olgas_radii_are_used_where_a_position_asks_for_them(plain):
    olga = volume(radii_source="olga")
    assert cells(olga) != cells(plain)
    # Olga's table is used as published
    assert cells(olga) == cells(volume(radii_source="olga", radius_scale=0.5))
    with pytest.raises(Exception):
        volume(radii_source="bondi")


def test_the_strip_mask_removes_what_it_names(plain):
    side_chain = "chain A and resid 132 and not name N+CA+C+O+CB"
    assert cells(volume(strip_mask=side_chain)) == cells(plain)          # the default strip
    assert cells(volume(strip_mask="none")) < cells(plain)               # the side chain blocks
    # without the residue there are more ways out; the attachment atom stays, whatever the mask names
    residue = volume(strip_mask="chain A and resid 132")
    assert cells(residue) >= cells(plain)
    np.testing.assert_array_equal(np.asarray(residue.get_attachment_point()),
                                  np.asarray(plain.get_attachment_point()))


def test_a_whole_document_brings_its_own_mask(plain):
    """The document's mask adds to the position's, also to the default one."""
    document = {"Positions": {"P": position()}, "Distances": {}, "strip_mask": "chain A and resid 135"}
    av = bff.get_avs_for_structure(json.dumps(document), PDB)["P"]
    side_chain = "chain A and resid 132 and not name N+CA+C+O+CB"
    assert cells(av) == cells(volume(strip_mask="(chain A and resid 135) or (" + side_chain + ")"))
    assert cells(av) > cells(plain)
    del document["strip_mask"]
    assert cells(bff.get_avs_for_structure(json.dumps(document), PDB)["P"]) == cells(plain)


def test_the_allowed_sphere_and_the_grid_are_the_positions_own(plain):
    assert cells(volume(allowed_sphere_radius=2.25)) == cells(plain)     # 0.5 x linker width
    assert len(cells(volume(allowed_sphere_radius=6.0))) > len(cells(plain))
    assert volume(simulation_grid_resolution=2.0).get_grid_step() == pytest.approx(2.0)
    asked = json.dumps({"P": position()})
    with pytest.raises(Exception, match="disagrees"):
        bff.get_avs_for_structure(asked, PDB, 2.0)


def test_each_body_has_its_own_structure(tmp_path):
    moved = tmp_path / "moved.pdb"
    with open(PDB, encoding="utf-8") as fh:
        lines = [l[:30] + "%8.3f" % (float(l[30:38]) + 30.0) + l[38:] if l.startswith(("ATOM", "HETATM")) else l
                 for l in fh]
    moved.write_text("".join(lines), encoding="utf-8")
    plan = json.dumps({"a": position(body_id=0), "b": position(body_id=1), "c": position(body_id=7), "d": position()})
    avs = bff.get_avs_for_structure(plan, json.dumps([PDB, str(moved)]))
    at = {k: np.asarray(v.get_attachment_point()) for k, v in avs.items()}
    np.testing.assert_allclose(at["b"] - at["a"], [30.0, 0.0, 0.0], atol=2e-3)
    np.testing.assert_array_equal(at["c"], at["a"])      # past the end: the first
    np.testing.assert_array_equal(at["d"], at["a"])
    assert len(points(avs["a"])) == len(points(avs["b"]))      # 30 A are 20 grid steps


def test_a_site_that_is_not_there_is_empty_and_the_others_are_not():
    plan = {"gone": position(residue_seq_number=9999), "chain": position(chain_identifier="Q"), "there": position()}
    avs = bff.get_avs_for_structure(json.dumps(plan), PDB)
    assert len(points(avs["gone"])) == len(points(avs["chain"])) == 0
    assert len(points(avs["there"])) > 100
    with pytest.raises(Exception, match="not found"):
        bff.get_av_from_structure(PDB, json.dumps(plan["gone"]), STEP)


@pytest.mark.parametrize("kind", ["XYZ", "ATOM", "R1"])
def test_a_position_without_a_volume_is_empty_and_said_so(kind):
    """It used to get the volume of a default dye at its atom."""
    p = position(simulation_type=kind)
    avs = bff.get_avs_for_structure(json.dumps({"P": p, "Q": position()}), PDB)
    assert len(points(avs["P"])) == 0 and len(points(avs["Q"])) > 100
    assert list(bff.get_av_position_unused_fields(json.dumps(p))) == ["simulation_type"]
    with pytest.raises(Exception, match="no accessible volume"):
        bff.get_av_from_structure(PDB, json.dumps(p), STEP)


def test_a_field_that_cannot_be_read_names_its_position():
    with pytest.raises(Exception, match="position 'P'.*link_search"):
        volume(link_search="olga")
    with pytest.raises(Exception, match="position 'P'"):
        volume(linker_length="long")
    with pytest.raises(Exception, match="position 'P'"):
        volume(strip_mask="resid 1 and")


def test_a_file_written_again_is_read_again(tmp_path):
    pdb = tmp_path / "s.pdb"
    with open(PDB, encoding="utf-8") as fh:
        text = fh.read()
    pdb.write_text(text, encoding="utf-8")
    first = len(points(volume(pdb)))
    site = [l for l in text.splitlines(True) if l[17:26] == "ASN A 132"]
    pdb.write_text("".join(site), encoding="utf-8")            # another size
    assert len(points(volume(pdb))) > 1.2 * first


def test_no_copies_of_the_structure_are_left_behind(tmp_path, monkeypatch):
    """Each volume used to leave a stripped copy of its structure in the
    temporary folder: one per position and structure of a screening."""
    pdb = tmp_path / "s.pdb"
    with open(PDB, encoding="utf-8") as fh:
        pdb.write_text(fh.read(), encoding="utf-8")
    pattern = os.path.join("/tmp" if os.name == "posix" else tempfile.gettempdir(), "bff_av_*")
    before = set(glob.glob(pattern))
    volume(pdb)
    new = [f for f in set(glob.glob(pattern)) - before if os.path.getsize(f) and "ASN A 132" in open(f, encoding="utf-8").read()]
    assert not new


def test_fields_without_an_effect_are_named():
    unused = lambda **f: list(bff.get_av_position_unused_fields(json.dumps(position(**f))))
    assert unused() == []
    assert unused(contact_volume_thickness=3.0, link_search="fps", radius_scale=0.9, strip_mask="resid 1",
                  body_id=1, insertion_code="A", residue_name="ASN", chain_weighting=True) == []
    # a known field that asks for nothing, and one that asks for something
    assert unused(anchor_atoms="", min_sphere_volume_fraction=0) == []
    assert unused(anchor_atoms="CA,CB", min_sphere_volume_fraction=0.125) == ["anchor_atoms", "min_sphere_volume_fraction"]
    # a misspelled one
    assert unused(contact_volume_thicknes=3.0) == ["contact_volume_thicknes"]


def test_the_fields_the_door_reads_are_the_dictionarys():
    """A field added to the dictionary has to be read or named: this list is
    what neither reads as a volume's nor names."""
    known = {f.name for f in bff.fps_position_fields()}
    named = set()
    for name in known:
        named |= set(bff.get_av_position_unused_fields(json.dumps({name: "something else"})))
    assert known - named == {
        "chain_identifier", "residue_seq_number", "insertion_code", "atom_name", "linker_length",
        "linker_width", "radius1", "radius2", "radius3",
        "simulation_grid_resolution", "allowed_sphere_radius", "contact_volume_thickness",
        "contact_volume_trapped_fraction", "strip_mask", "chain_weighting", "radii_source",
        "radius_scale", "link_search", "body_id", "residue_name", "dye_name"}
