"""The labelizer FRET path: screen, refine, rank.

A measurement against labelizer's production refinement and an FPS-definition
reference (``okf/validation/labelizer_fret_path.md``) found the defects these
tests guard against:

* the two-state screen never refined, whatever ``n_refine`` said;
* a site's accessible volume collided with crystal waters and every alternate
  location, kept the labelled residue's own side chain, and (in the IMP module
  build) flattened the AV3 weights to one;
* a glycine's dye was tied to its C-alpha instead of the ideal Cbeta;
* a site with no volume was paired by its attachment point and ranked with
  the volume rows (``test_labelizer_fret.py``);
* the lattice was absolute, so where a site fell inside its voxel -- which
  changes with a rigid motion of the structure -- moved its volume.
"""

import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")


def _path(name):
    return os.path.join(DATA, name)


def _coordinate_only_model():
    model = bff.LabelizerParameterList()
    for tag, table in (("se", "N_SE11_MEAN_SURFACE_DIST"),
                       ("cr", "C_CR1_Name"),
                       ("ss", "C_SS1_SS")):
        model.append(bff.LabelizerParameter(tag, table, 1))
    return model


@pytest.fixture(scope="module")
def mbp_scores():
    model = _coordinate_only_model()
    options = bff.LabelizerOptions()
    apo = bff.labelizer_combined_by_key(
        bff.labelizer_score_structure(_path("1OMP.pdb"), model, options, ""))
    holo = bff.labelizer_combined_by_key(
        bff.labelizer_score_structure(_path("1anf.pdb"), model, options, ""))
    return apo, holo


def _fret(n_refine):
    o = bff.LabelizerFRETOptions()
    o.n_refine = n_refine
    o.grid_resolution = 1.0     # coarse: these tests are about bookkeeping
    return o


def test_the_two_state_screen_refines_its_best_pairs(mbp_scores):
    """``n_refine`` rebuilds the best pairs with accessible volumes in both states.

    Before the fix the two-state screen returned the alpha-cone distances for
    every row whatever ``n_refine`` said; only the single-state screen refined.
    """
    apo, holo = mbp_scores
    n = 12
    screened = list(bff.labelizer_pair_scores_two_states(
        _path("1OMP.pdb"), _path("1anf.pdb"), apo, holo, _fret(0)))
    refined = list(bff.labelizer_pair_scores_two_states(
        _path("1OMP.pdb"), _path("1anf.pdb"), apo, holo, _fret(n)))
    assert len(refined) == len(screened)
    assert all(p.probe_model == bff.PROBE_MODEL_ALPHA_CONE for p in screened)

    by_pair = {(p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2): p for p in screened}
    rows = [p for p in refined if p.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME]
    # the top n screened pairs are the ones rebuilt (some may lose their volume)
    assert 0 < len(rows) <= n
    top = {(p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2) for p in screened[:n]}
    for p in rows:
        key = (p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2)
        assert key in top
        before = by_pair[key]
        # both conformations are re-measured, and the score follows them
        assert p.distance != before.distance and p.distance_2 != before.distance_2
        assert p.value == pytest.approx(bff.labelizer_pair_score_double(
            p.joined_label_score, p.distance, p.distance_2, 52.0))
    assert all(refined[i].value >= refined[i + 1].value for i in range(len(refined) - 1))


def test_a_refined_structure_paired_with_itself_still_reports_nothing(mbp_scores):
    """Both states of a refined row are measured the same way, so a structure
    paired with itself still scores exactly zero after refinement."""
    _, holo = mbp_scores
    pairs = list(bff.labelizer_pair_scores_two_states(
        _path("1anf.pdb"), _path("1anf.pdb"), holo, holo, _fret(8)))
    refined = [p for p in pairs if p.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME]
    assert refined
    assert all(p.distance == p.distance_2 for p in refined)
    assert max(p.value for p in pairs) == 0.0


def _atom(serial, name, res, chain, resseq, xyz, alt=" ", occ=1.0, het=False, icode=" "):
    record = "HETATM" if het else "ATOM  "
    return ("%-6s%5d %-4s%1s%3s %1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f\n"
            % (record, serial, " " + name if len(name) < 4 else name, alt, res, chain,
               resseq, icode, xyz[0], xyz[1], xyz[2], occ, 20.0))


@pytest.fixture
def site_file(tmp_path):
    """A lysine to label (A10), a neighbour with two conformers, a ligand, a water."""
    rows = [
        ("N", "LYS", 10, (0.0, 0.0, 0.0)), ("CA", "LYS", 10, (1.46, 0.0, 0.0)),
        ("C", "LYS", 10, (2.0, 1.4, 0.0)), ("O", "LYS", 10, (1.3, 2.4, 0.0)),
        ("CB", "LYS", 10, (2.0, -0.8, 1.2)), ("CG", "LYS", 10, (3.5, -0.8, 1.3)),
        ("CD", "LYS", 10, (4.0, -1.6, 2.5)), ("NZ", "LYS", 10, (5.5, -1.6, 2.6)),
    ]
    lines = [_atom(i + 1, n, r, "A", q, x) for i, (n, r, q, x) in enumerate(rows)]
    serial = len(lines)
    # SER 11: OG in two conformers, B more occupied; CB in two at equal occupancy
    for name, alt, occ, x in (("CA", " ", 1.0, (3.0, 2.0, 0.0)),
                              ("CB", "A", 0.5, (3.5, 3.0, 1.0)),
                              ("CB", "B", 0.5, (3.6, 3.1, 1.1)),
                              ("OG", "A", 0.4, (4.5, 3.5, 1.5)),
                              ("OG", "B", 0.6, (4.0, 4.0, 2.0))):
        serial += 1
        lines.append(_atom(serial, name, "SER", "A", 11, x, alt=alt, occ=occ))
    serial += 1
    lines.append(_atom(serial, "C1", "LIG", "A", 101, (-6.0, 0.0, 0.0), het=True))
    serial += 1
    lines.append(_atom(serial, "O", "HOH", "A", 201, (-3.0, 3.0, 3.0), het=True))
    path = tmp_path / "site.pdb"
    path.write_text("".join(lines) + "END\n")
    return str(path)


def test_the_obstacles_of_a_site_follow_fps(site_file):
    kept = bff.labelling_site_obstacles(bff.read_pdb_records(site_file), "A", 10)
    names = [(r.resseq, r.atom_name, r.alt_loc) for r in kept]
    # the labelled lysine keeps its backbone and Cbeta, nothing beyond
    assert [n for q, n, _ in names if q == 10] == ["N", "CA", "C", "O", "CB"]
    # one conformer per atom: OG's better occupied B, CB's first on a tie
    assert (11, "OG", "B") in names and (11, "OG", "A") not in names
    assert (11, "CB", "A") in names and (11, "CB", "B") not in names
    # the ligand is an obstacle, the water is not
    assert (101, "C1", "") in names
    assert not any(q == 201 for q, _, _ in names)
    # another residue's side chain is untouched
    kept_11 = bff.labelling_site_obstacles(bff.read_pdb_records(site_file), "A", 11)
    assert [r.atom_name for r in kept_11 if r.resseq == 10] == ["N", "CA", "C", "O", "CB", "CG", "CD", "NZ"]


def test_the_record_reader_reads_occupancy_and_insertion_code(tmp_path):
    path = tmp_path / "icode.pdb"
    path.write_text(_atom(1, "CA", "GLY", "H", 52, (0, 0, 0), occ=0.35)
                    + _atom(2, "CA", "GLY", "H", 52, (3.8, 0, 0), icode="A") + "END\n")
    rows = bff.read_pdb_records(str(path))
    assert [r.insertion_code for r in rows] == ["", "A"]
    assert rows[0].occupancy == pytest.approx(0.35) and rows[1].occupancy == 1.0


def _xyzr(records, scale):
    return np.array([[r.x, r.y, r.z, bff.imp_atom_radius(r.res_name, r.atom_name) * scale]
                     for r in records], dtype=float)


def test_a_site_volume_is_the_av_of_the_site_obstacles():
    """``labelizer_site_av`` is ``get_av`` over ``labelling_site_obstacles``,
    with FPS's allowed sphere and the AV3 weights kept."""
    pdb = _path("1DDB-39.pdb")
    o = bff.LabelizerFRETOptions()
    o.grid_resolution = 1.0
    structure = bff.labelizer_read_structure(pdb)
    residue = next(r for r in structure.residues if r.comp_id == "LYS" and r.cb >= 0)
    av = bff.labelizer_site_av(pdb, residue.chain, residue.seq_id, o)
    kept = bff.labelling_site_obstacles(bff.read_pdb_records(pdb), residue.chain,
                                        residue.seq_id)
    cb = next(r for r in kept if r.resseq == residue.seq_id and r.atom_name == "CB"
              and r.chain == residue.chain)
    expected = bff.get_av(np.ascontiguousarray(_xyzr(kept, o.radius_scale)),
                          [cb.x, cb.y, cb.z], o.linker_length, o.linker_width,
                          o.r1, o.r2, o.r3, o.grid_resolution,
                          0.5 * o.linker_width, 0, True)
    got = np.asarray(av.get_points()).reshape(-1, 4)
    want = np.asarray(expected.get_points()).reshape(-1, 4)
    assert got.shape[0] > 100
    np.testing.assert_array_equal(got, want)
    # AV3 weights: a voxel reached by k of the three dye spheres weighs k/3
    weights = set(np.round(got[:, 3], 6))
    assert len(weights) > 1 and max(weights) == pytest.approx(1.0)


def test_a_glycine_is_labelled_at_its_ideal_cbeta():
    """A glycine's attachment point is the virtual Cbeta built from N, CA and C,
    as for the alpha-cone screen and labelizer's production refinement; it was
    the C-alpha."""
    pdb = _path("1anf.pdb")
    structure = bff.labelizer_read_structure(pdb)
    o = bff.LabelizerFRETOptions()
    o.grid_resolution = 1.0
    checked = 0
    for i, r in enumerate(structure.residues):
        if r.comp_id not in ("GLY", "ALA") or checked >= 4:
            continue
        av = bff.labelizer_site_av(pdb, r.chain, r.seq_id, o)
        anchor = np.asarray(av.get_attachment_point(), dtype=float)
        cb = np.asarray(bff.labelizer_cbeta_position(structure, i), dtype=float)
        np.testing.assert_allclose(anchor, cb, atol=1e-9)
        ca = np.asarray(structure.xyz[3 * r.ca:3 * r.ca + 3], dtype=float)
        assert 1.3 < np.linalg.norm(anchor - ca) < 1.6   # a bond away, not on CA
        checked += 1
    assert checked == 4


def _site_array():
    pdb = _path("1DDB-39.pdb")
    structure = bff.labelizer_read_structure(pdb)
    r = next(r for r in structure.residues if r.comp_id == "LYS" and r.cb >= 0)
    kept = bff.labelling_site_obstacles(bff.read_pdb_records(pdb), r.chain, r.seq_id)
    cb = next(a for a in kept if a.resseq == r.seq_id and a.atom_name == "CB")
    return _xyzr(kept, 0.84), np.array([cb.x, cb.y, cb.z])


def _cloud(atoms, source, on_source, step=0.8):
    av = bff.get_av(np.ascontiguousarray(atoms), [float(x) for x in source], 20.5, 4.5,
                    8.1, 4.2, 1.5, step, 2.25, 0, on_source)
    return av, np.asarray(av.get_points(), dtype=float).reshape(-1, 4)


def test_the_lattice_on_the_source_has_a_node_there():
    atoms, source = _site_array()
    av, pts = _cloud(atoms, source, True)
    offsets = (pts[:, :3] - source) / 0.8
    np.testing.assert_allclose(offsets, np.rint(offsets), atol=1e-9)
    np.testing.assert_allclose(av.get_attachment_point(), source)
    assert av.get_params()["lattice_on_source"] == "1"


def test_the_lattice_on_the_source_moves_with_the_structure():
    """A rigid translation of the structure translates the volume exactly; on
    the absolute lattice it does not (the voxels stay where they were)."""
    atoms, source = _site_array()
    shift = np.array([0.317, -0.211, 0.533])
    moved = atoms.copy()
    moved[:, :3] += shift
    _, a = _cloud(atoms, source, True)
    _, b = _cloud(moved, source + shift, True)
    assert a.shape == b.shape
    np.testing.assert_allclose(b[:, :3], a[:, :3] + shift, atol=1e-6)
    np.testing.assert_array_equal(b[:, 3], a[:, 3])
    _, c = _cloud(atoms, source, False)
    _, d = _cloud(moved, source + shift, False)
    assert c.shape != d.shape or not np.allclose(d[:, :3], c[:, :3] + shift)


def test_the_absolute_lattice_is_still_the_array_doors_default():
    atoms, source = _site_array()
    plain = bff.get_av(np.ascontiguousarray(atoms), [float(x) for x in source], 20.5, 4.5,
                       8.1, 4.2, 1.5, 0.8, 2.25, 0)
    _, off = _cloud(atoms, source, False)
    np.testing.assert_array_equal(np.asarray(plain.get_points()).reshape(-1, 4), off)
    assert "lattice_on_source" not in plain.get_params()
