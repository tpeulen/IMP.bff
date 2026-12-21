"""The opt-in settings of the parameter scores that labelizer.org runs with
(owner, 2026-12-21): the solvent-excluded-surface depth with an environment,
the excluded residue in every model, mkdssp's codes passed in, residues
without a C-alpha, and ConSurf's blank B-factors.

Each is off by default, and the default run's numbers are those of the
probe-sphere depth, methionine and the native DSSP -- the published pins.
"""

import math
import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")
MODEL = [bff.LabelizerParameter("se", "N_SE11_MEAN_SURFACE_DIST", 1),
         bff.LabelizerParameter("cr", "C_CR1_Name", 1),
         bff.LabelizerParameter("ss", "C_SS1_SS", 1),
         bff.LabelizerParameter("me", "", 1)]


def _path(name):
    return os.path.join(DATA, name)


def _rows(rows):
    return [(r.asym_id, r.seq_id, r.insertion_code, r.score_type, r.status,
             r.value if r.status == "scored" else None) for r in rows]


@pytest.fixture(scope="module")
def mbp():
    return bff.labelizer_read_structure(_path("1anf.pdb"))


def test_defaults_are_the_published_settings():
    o = bff.LabelizerOptions()
    assert o.depth == bff.LABELIZER_DEPTH_PROBE
    assert o.exclusion_residue == "MET"
    assert o.score_without_ca is False
    assert o.depth_environment and o.exclusion_environment


def test_the_new_structure_fields_do_not_touch_the_default_run(mbp):
    """An environment, surface radii and depth points are read by the
    solvent-excluded depth only: the default (probe-sphere) run is the same
    with and without them."""
    o = bff.LabelizerOptions()
    before = _rows(bff.labelizer_parameter_scores(mbp, MODEL, o, {}))
    s = bff.labelizer_read_structure(_path("1anf.pdb"))
    s.environment_xyz = [0.0, 0.0, 0.0]
    s.environment_radius = [1.6]
    s.environment_comp_id = ["HOH"]
    s.ses_radius = [1.7] * len(s.vdw)
    s.depth_xyz = list(s.xyz)[:3]
    s.depth_residue = [0]
    assert _rows(bff.labelizer_parameter_scores(s, MODEL, o, {})) == before


def test_dssp_codes_passed_in_are_the_ones_scored(mbp):
    """Codes from a DSSP program the caller ran; one the table does not know
    ('?': DSSP gave none) leaves the position unavailable."""
    n = len(mbp.residues)
    o = bff.LabelizerOptions()
    native = bff.labelizer_dssp(mbp)
    ss = [bff.LabelizerParameter("ss", "C_SS1_SS", 1)]
    same = bff.labelizer_parameter_scores(mbp, ss, o, {}, native)
    assert _rows(same) == _rows(bff.labelizer_parameter_scores(mbp, ss, o, {}))
    codes = "T" * (n - 1) + "?"
    rows = bff.labelizer_parameter_scores(mbp, ss, o, {}, codes)
    table = bff.labelizer_load_table("C_SS1_SS")
    assert all(r.status == "scored" and r.value == bff.labelizer_lookup_key(table, "T")
               for r in rows[:-1])
    assert rows[-1].status == "unavailable"
    with pytest.raises(ValueError):
        bff.labelizer_parameter_scores(mbp, ss, o, {}, "H")


def test_the_excluded_residue_is_honoured_in_every_model(mbp):
    """Decoupled from LABELIZER_MODEL_PUBLISHED, which forced methionine."""
    me = [bff.LabelizerParameter("me", "", 1)]
    for model in (bff.LABELIZER_MODEL_PUBLISHED, bff.LABELIZER_MODEL_CORRECTED):
        o = bff.LabelizerOptions()
        o.model = model
        o.exclusion_distance, o.exclusion_exposure = 10.0, 0.0
        met = [r.value for r in bff.labelizer_parameter_scores(mbp, me, o, {})]
        o.exclusion_residue = "TRP"
        trp = [r.value for r in bff.labelizer_parameter_scores(mbp, me, o, {})]
        assert met != trp
        # the residue next to a tryptophan, within 10 A of its C-alpha
        w = [i for i, r in enumerate(mbp.residues) if r.comp_id == "TRP"][0]
        assert trp[w + 1] == 0.001


def test_ses_depth_is_the_solvent_excluded_surface(mbp):
    """labelizer_ses_depth: the mean distance of a residue's atoms to
    SolventExcludedSurface on the atoms with MSMS's radii."""
    d = np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, False, True))
    assert d.shape == (len(mbp.residues),)
    surf = bff.SolventExcludedSurface(list(mbp.xyz), list(mbp.ses_radius), 1.5, 590)
    groups = [i for i, r in enumerate(mbp.residues) for _ in r.atoms]
    pts = [c for r in mbp.residues for a in r.atoms for c in mbp.xyz[3 * a:3 * a + 3]]
    ref = np.asarray(surf.get_mean_distances(pts, groups))
    assert np.array_equal(d, ref)
    assert np.all(d > 0)


def test_an_environment_buries_what_it_covers(mbp):
    """A ligand on the surface: the residues it covers get deeper when the
    environment is part of the surface, and only then; the exclusion term
    reads its own setting."""
    s = bff.labelizer_read_structure(_path("1anf.pdb"))
    i = 100
    ca = np.array(s.xyz[3 * s.residues[i].ca:3 * s.residues[i].ca + 3])
    centre = np.mean(np.reshape(s.xyz, (-1, 3)), axis=0)
    out = ca + 4.0 * (ca - centre) / np.linalg.norm(ca - centre)
    s.environment_xyz = [float(x) for x in out]   # in place of the reader's
    s.environment_radius = [3.0]
    s.environment_comp_id = ["LIG"]
    with_env = np.asarray(bff.labelizer_ses_depth(s, 1.5, 590, True, True))
    without = np.asarray(bff.labelizer_ses_depth(s, 1.5, 590, False, True))
    assert with_env[i] > without[i]
    assert np.array_equal(without, np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, False, True)))

    o = bff.LabelizerOptions()
    o.depth = bff.LABELIZER_DEPTH_SES
    o.probe_radius = 1.5
    se = [bff.LabelizerParameter("se", "N_SE11_MEAN_SURFACE_DIST", 1)]
    table = bff.labelizer_load_table("N_SE11_MEAN_SURFACE_DIST")
    o.depth_environment = True
    v = bff.labelizer_parameter_scores(s, se, o, {})[i].value
    assert v == bff.labelizer_lookup(table, min(with_env[i], 4.0))
    o.depth_environment = False
    v = bff.labelizer_parameter_scores(s, se, o, {})[i].value
    assert v == bff.labelizer_lookup(table, min(without[i], 4.0))


def test_depth_points_replace_the_atoms():
    """Depth points (every alternate location, say) are what a residue's
    depth averages over; the surface stays the atoms'."""
    s = bff.labelizer_read_structure(_path("1anf.pdb"))
    d0 = np.asarray(bff.labelizer_ses_depth(s, 1.5, 590, False, True))
    # residue 0's points twice over, the first one moved by 0.3 A
    pts, grp = [], []
    for i, r in enumerate(s.residues):
        for a in r.atoms:
            pts.extend(s.xyz[3 * a:3 * a + 3])
            grp.append(i)
    extra = list(s.xyz[3 * s.residues[0].atoms[0]:3 * s.residues[0].atoms[0] + 3])
    extra[0] += 0.3
    s.depth_xyz = pts + extra
    s.depth_residue = grp + [0]
    d1 = np.asarray(bff.labelizer_ses_depth(s, 1.5, 590, False, True))
    assert np.array_equal(d0[1:], d1[1:])
    assert d0[0] != d1[0]


def test_a_residue_without_a_calpha_can_be_scored(tmp_path):
    """Off: unresolved. On: the terms that need no C-alpha score it (cr, se
    by mean depth, ss, cs); the exclusion term cannot."""
    lines = [l for l in open(_path("1anf.pdb")) if l.startswith("ATOM")]
    target = lines[400][22:26]
    pdb = tmp_path / "noca.pdb"
    pdb.write_text("".join(l for l in lines if not (l[22:26] == target and l[12:16] == " CA "))
                   + "END\n")
    s = bff.labelizer_read_structure(str(pdb))
    k = [i for i, r in enumerate(s.residues) if r.ca < 0]
    assert len(k) == 1
    k = k[0]
    o = bff.LabelizerOptions()
    n = len(s.residues)
    rows = bff.labelizer_parameter_scores(s, MODEL, o, {})
    assert {rows[p * n + k].status for p in range(len(MODEL))} == {"unresolved"}
    o.score_without_ca = True
    rows = bff.labelizer_parameter_scores(s, MODEL, o, {})
    got = {rows[p * n + k].score_type: rows[p * n + k].status for p in range(len(MODEL))}
    assert got == {"solvent_exposure": "scored", "cysteine_resemblance": "scored",
                   "secondary_structure": got["secondary_structure"],
                   "methionine_exclusion": "unresolved"}


def test_consurf_blank_bfactors_are_unscored_on_request(tmp_path):
    """ConSurf leaves the B-factor blank for residues it did not grade; read
    as 0.0 by default, left out with blank_unscored. The first ATOM record of
    a residue decides."""
    rec = "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00{b}           N\n"
    p = tmp_path / "cs.pdb"
    p.write_text(rec.format(b="  0.50").replace("A   1", "A   1")
                 + rec.format(b="      ").replace("A   1", "A   2")
                 + rec.format(b="  0.70").replace("A   1", "A   2")
                 + "END\n")
    assert dict(bff.labelizer_read_consurf(str(p))) == {"A1": 0.5, "A2": 0.0}
    assert dict(bff.labelizer_read_consurf(str(p), True)) == {"A1": 0.5}


def test_the_reader_keeps_what_it_leaves_out_as_environment(mbp):
    """1anf's maltose (GLC, 23 atoms) and 104 waters are not residues but the
    environment, with MSMS's radii (a water oxygen 1.60 A united-atom)."""
    assert len(mbp.environment_comp_id) == 127
    assert len(mbp.environment_xyz) == 3 * 127
    assert sorted(set(mbp.environment_comp_id)) == ["GLC", "HOH"]
    radius = dict(zip(mbp.environment_comp_id, mbp.environment_radius))
    assert radius["HOH"] == pytest.approx(1.6)
    assert len(mbp.ses_radius) == len(mbp.vdw)


def test_the_maltose_buries_its_binding_site(mbp):
    """With the environment in the surface (the SES depth's default), the
    residues around the maltose lie deeper; without it, as before."""
    with_env = np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, True, True))
    without = np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, False, True))
    glc = np.reshape(mbp.environment_xyz, (-1, 3))[
        [i for i, c in enumerate(mbp.environment_comp_id) if c == "GLC"]]
    near = [i for i, r in enumerate(mbp.residues)
            if np.min(np.linalg.norm(glc - np.asarray(mbp.xyz[3 * r.ca:3 * r.ca + 3]), axis=1)) < 6]
    assert near
    assert np.all(with_env[near] >= without[near] - 1e-12)
    assert np.mean(with_env[near] - without[near]) > 0.1
