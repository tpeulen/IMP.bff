"""Distance to the solvent-excluded surface (SolventExcludedSurface) and the
MSMS radius table (msms_atom_radius, atom_radii).

The kernel answers the exact identity d_SES(x) = min_c |x - c| - r_probe over
the accessible probe centres c, kept only where the probe reaches them from
outside. The analytic cases below pin the identity (one sphere: the contact
surface; two overlapping spheres: the reentrant torus between them), the
exterior test (a sealed cavity is dropped, an opened one is kept, a coarse
grid does not close a narrow mouth, separate bodies each keep their own
surface, a body inside a sealed cavity does not), and the comparison with
MSMS 2.6.1 on crambin and on the labelizer reference's own 1DDB output.
"""
import math
import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")


def _surface(xyz, radii, probe=1.5, n=590, exterior_only=True, grid_spacing=0.5):
    # positional: the overloaded constructor takes no keywords in SWIG
    return bff.SolventExcludedSurface(np.asarray(xyz, float).ravel(),
                                      np.asarray(radii, float), probe, n,
                                      exterior_only, grid_spacing)


def _fibonacci(n, radius):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = math.pi * (1 + 5 ** 0.5) * k
    return radius * np.stack([np.cos(theta) * np.sin(phi),
                              np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


#: A closed shell: 400 spheres of radius 2 on a sphere of radius 8, so tight
#: that no 1.5 A probe passes between them; the probe fits inside.
SHELL = _fibonacci(400, 8.0)


# --------------------------------------------------------------------------
# the identity
# --------------------------------------------------------------------------

def test_single_sphere_depth_is_the_distance_to_its_surface():
    s = _surface([[0, 0, 0]], [2.0])
    assert s.get_number_of_probe_centres() == 590
    q = np.array([[0, 0, 0], [1.0, 0, 0], [0, 0.3, 1.2], [0, -1.9, 0]])
    d = np.asarray(s.get_distances(q.ravel()))
    expected = 2.0 - np.linalg.norm(q, axis=1)
    # the probe centres are a sample: the distance is an upper bound, close
    assert np.all(d >= expected - 1e-9)
    assert np.allclose(d, expected, atol=0.02)
    centres = np.asarray(s.get_probe_centres()).reshape(-1, 3)
    assert np.allclose(np.linalg.norm(centres, axis=1), 3.5)


def test_two_spheres_reentrant_torus():
    """Two overlapping spheres (r 2, centres 3.5 A apart, probe 1.5): the
    probe touching both rolls on a circle of radius rho in the midplane, and
    a midplane point at y from the axis is rho - y - r_p from the SES. At
    y = 1.2 the point is outside both atoms (2.12 A from each centre) but
    inside the molecular surface -- a contact-only surface misses it."""
    s = _surface([[-1.75, 0, 0], [1.75, 0, 0]], [2.0, 2.0], n=2000)
    rho = math.sqrt(3.5 ** 2 - 1.75 ** 2)
    for y in (0.0, 0.6, 1.2):
        d = s.get_distances([0.0, y, 0.0])[0]
        assert d == pytest.approx(rho - y - 1.5, abs=0.03)
    assert s.get_number_of_sheets() == 1


def test_probe_radius_zero_is_the_van_der_waals_surface():
    s = _surface([[0, 0, 0], [3.0, 0, 0]], [2.0, 2.0], probe=0.0, n=2000)
    # on the axis, inside the first atom only
    assert s.get_distances([-1.0, 0, 0])[0] == pytest.approx(1.0, abs=0.02)


# --------------------------------------------------------------------------
# exterior
# --------------------------------------------------------------------------

def test_sealed_cavity_is_not_surface():
    ext = _surface(SHELL, [2.0] * len(SHELL))
    every = _surface(SHELL, [2.0] * len(SHELL), exterior_only=False)
    assert ext.get_number_of_sheets() == 2
    assert ext.get_number_of_exterior_sheets() == 1
    assert ext.get_number_of_unresolved_probe_centres() == 0
    c = np.linalg.norm(np.asarray(ext.get_probe_centres()).reshape(-1, 3), axis=1)
    assert c.min() > 8.0, "only the outer sheet is kept"
    c_all = np.linalg.norm(np.asarray(every.get_probe_centres()).reshape(-1, 3), axis=1)
    assert c_all.min() < 8.0 and len(c_all) > len(c)
    assert ext.get_number_of_accessible_probe_centres() == len(c_all)
    # an atom of the shell: its depth from the outside is its radius; with
    # the cavity counted as surface it would be the same from the inside
    atom = SHELL[0]
    assert ext.get_distances(atom)[0] == pytest.approx(2.0, abs=0.05)


def _opened_shell(cap_degrees):
    keep = SHELL[:, 2] < 8.0 * math.cos(math.radians(cap_degrees))
    return SHELL[keep]


def test_opened_cavity_is_surface():
    shell = _opened_shell(30.0)
    s = _surface(shell, [2.0] * len(shell))
    assert s.get_number_of_sheets() == 1
    assert s.get_number_of_probe_centres() == s.get_number_of_accessible_probe_centres()


def test_a_coarse_grid_does_not_close_a_narrow_mouth():
    """The grid only says which side a sheet faces; connectivity is the
    sheets'. The mouth leaves the probe centre a neck about 0.55 A in radius
    (measured along the axis), which a 3 A grid step does not resolve; the
    sheet through the mouth keeps the inside exterior anyway."""
    shell = _opened_shell(30.0)
    fine = _surface(shell, [2.0] * len(shell), grid_spacing=0.5)
    coarse = _surface(shell, [2.0] * len(shell), grid_spacing=3.0)
    assert coarse.get_grid_spacing() == pytest.approx(3.0)
    assert coarse.get_number_of_probe_centres() == fine.get_number_of_probe_centres()


def test_separate_bodies_each_keep_their_own_surface():
    s = _surface([[0, 0, 0], [20.0, 0, 0], [0, 25.0, 3.0]], [2.0, 1.6, 1.0])
    assert s.get_number_of_sheets() == 3
    assert s.get_number_of_exterior_sheets() == 3
    d = np.asarray(s.get_distances([0, 0, 0, 20.0, 0, 0, 0, 25.0, 3.0]))
    assert np.allclose(d, [2.0, 1.6, 1.0], atol=0.01)


def test_a_body_inside_a_sealed_cavity_is_not_surface():
    xyz = np.vstack([SHELL, [[0.0, 0.0, 0.0]]])
    s = _surface(xyz, [2.0] * len(SHELL) + [1.0])
    assert s.get_number_of_sheets() == 3
    assert s.get_number_of_exterior_sheets() == 1
    atoms = np.asarray(s.get_probe_centre_atoms())
    assert len(SHELL) not in set(atoms.tolist())
    # the inner atom's depth is measured to the outer surface
    assert s.get_distances([0.0, 0.0, 0.0])[0] > 7.0


# --------------------------------------------------------------------------
# grouping, edges and errors
# --------------------------------------------------------------------------

def test_mean_distances_over_groups():
    s = _surface([[0, 0, 0]], [2.0])
    q = [0, 0, 0, 1.0, 0, 0, 0, 1.5, 0, 0, 0, 0]
    mean = np.asarray(s.get_mean_distances(q, [1, 1, 3, -1]))
    assert len(mean) == 4
    assert math.isnan(mean[0]) and math.isnan(mean[2])
    assert mean[1] == pytest.approx(1.5, abs=0.02)
    assert mean[3] == pytest.approx(0.5, abs=0.02)


def test_empty_surface_gives_nan():
    s = bff.SolventExcludedSurface()
    assert s.get_number_of_probe_centres() == 0
    assert math.isnan(s.get_distances([0.0, 0.0, 0.0])[0])
    s = _surface(np.zeros((0, 3)), [])
    assert math.isnan(s.get_distances([1.0, 2.0, 3.0])[0])


def test_far_query_points_find_the_surface():
    s = _surface([[0, 0, 0]], [2.0])
    assert s.get_distances([0.0, 0.0, 40.0])[0] == pytest.approx(40.0 - 3.5 - 1.5, abs=0.01)


@pytest.mark.parametrize("kwargs", [
    dict(xyz=[0, 0, 0, 1], radii=[1.0]),
    dict(xyz=[0, 0, 0], radii=[-1.0]),
    dict(xyz=[0, 0, 0], radii=[1.0], probe=-0.1),
    dict(xyz=[0, 0, 0], radii=[1.0], n=3),
])
def test_bad_input_raises(kwargs):
    with pytest.raises(ValueError):
        bff.SolventExcludedSurface(kwargs["xyz"], kwargs["radii"],
                                   kwargs.get("probe", 1.5), kwargs.get("n", 590))


def test_group_length_mismatch_raises():
    s = _surface([[0, 0, 0]], [2.0])
    with pytest.raises(ValueError):
        s.get_mean_distances([0.0, 0.0, 0.0], [0, 0])


# --------------------------------------------------------------------------
# MSMS's radii
# --------------------------------------------------------------------------

@pytest.mark.parametrize("res, atom, element, het, radius", [
    ("ALA", "N", "N", " ", 1.70),
    ("ALA", "CA", "C", " ", 2.00),
    ("ALA", "C", "C", " ", 1.74),
    ("ALA", "O", "O", " ", 1.40),
    ("ALA", "CB", "C", " ", 2.00),
    ("PHE", "CG", "C", " ", 1.74),
    ("PHE", "CE1", "C", " ", 1.86),
    ("MET", "SD", "S", " ", 1.80),
    ("LYS", "NZ", "N", " ", 2.00),
    ("SER", "OG", "O", " ", 1.60),
    ("GLU", "OE1", "O", " ", 1.40),
    ("HIS", "ND1", "N", " ", 1.54),
    ("HIS", "NE2", "N", " ", 1.70),
    ("ALA", "HA", "H", " ", 1.20),
    ("HOH", "O", "O", "W", 1.60),
    ("CA", "CA", "CA", "H_CA", 1.97),   # calcium, not an alpha carbon
    ("ZN", "ZN", "ZN", "H_ZN", 1.40),
    ("MG", "MG", "MG", "H_MG", 1.60),
    ("HEM", "FE", "FE", "H_HEM", 1.30),
    ("SO4", "S", "S", "H_SO4", 1.80),
    ("ALA", "OXT", "O", " ", 1.40),
    ("UNK", "XX", "X", "H_UNK", 0.01),  # no rule: MSMS's fallback
])
def test_msms_united_radii(res, atom, element, het, radius):
    assert bff.msms_atom_radius(res, atom, element, het) == pytest.approx(radius)


def test_msms_explicit_column_and_fallback():
    assert bff.msms_atom_radius("ALA", "CA", "C", " ", False) == pytest.approx(1.74)
    assert bff.msms_atom_type("UNK", "XX", "X", "H_UNK") == 0
    assert bff.get_msms_fallback_radius() == pytest.approx(0.01)


def test_atom_radii_sets():
    res, atoms, elements = ["ALA", "ALA"], ["CA", "O"], ["C", "O"]
    assert np.allclose(bff.atom_radii("msms_united", res, atoms, elements), [2.0, 1.4])
    assert np.allclose(bff.atom_radii("msms_explicit", res, atoms, elements), [1.74, 1.4])
    assert np.allclose(bff.atom_radii("bondi", [], atoms, elements),
                       [bff.vdw_radius("C"), bff.vdw_radius("O")])
    assert np.allclose(bff.atom_radii("olga", [], atoms, []),
                       [bff.olga_vdw_radius("CA"), bff.olga_vdw_radius("O")])
    assert np.allclose(bff.atom_radii("imp", res, atoms, []),
                       [bff.imp_atom_radius("ALA", "CA"), bff.imp_atom_radius("ALA", "O")])
    with pytest.raises(ValueError):
        bff.atom_radii("vdw", res, atoms, elements)
    with pytest.raises(ValueError):
        bff.atom_radii("msms_united", ["ALA"], atoms, elements)


# --------------------------------------------------------------------------
# against MSMS
# --------------------------------------------------------------------------

def test_crambin_against_msms():
    """1CRN as MSMS ships it (`1crn.xyzr`, MSMS's own radii), probe 1.5:
    each atom's distance to the nearest MSMS vertex at density 1 (what
    labelizer runs) and 3. The kernel is as close to MSMS at density 1 as
    MSMS at density 1 is to MSMS at density 3 (sd 0.061 A), and closer to
    the finer MSMS surface when it samples finer itself."""
    a = np.loadtxt(os.path.join(DATA, "1crn_msms_depth.csv"), delimiter=",",
                   comments="#")
    xyz, r, d1, d3 = a[:, :3], a[:, 3], a[:, 4], a[:, 5]
    s = bff.SolventExcludedSurface(xyz.ravel(), r, 1.5, 590)
    assert s.get_number_of_exterior_sheets() == 1
    d = np.asarray(s.get_distances(xyz.ravel()))
    e1 = d - d1
    assert abs(e1.mean()) < 0.03 and e1.std() < 0.08
    fine = bff.SolventExcludedSurface(xyz.ravel(), r, 1.5, 1500)
    e3 = np.asarray(fine.get_distances(xyz.ravel())) - d3
    assert abs(e3.mean()) < 0.02 and e3.std() < 0.05


def _read_pdb_atoms(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[16] not in " A":
                continue
            name = line[12:16].strip()
            element = line[76:78].strip().upper() or name[0]
            rows.append((line[21], int(line[22:26]), line[17:20].strip(), name, element,
                         float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return rows


def test_1ddb_solvent_exposure_scores_against_the_reference():
    """The labelizer reference's own SE output for 1DDB (MSMS, probe 1.5,
    united radii, `N_SE11_MEAN_SURFACE_DIST` at min(depth, 4)): the score is a
    table bin, so most residues land in exactly the reference's bin: 187 of
    195 (95.9 %) on 2026-12-20, where the contact-surface
    labelizer_residue_depth (Bondi radii, probe 1.4) lands 146 (74.9 %)."""
    rows = _read_pdb_atoms(os.path.join(DATA, "1DDB-39.pdb"))
    xyz = np.array([r[5:8] for r in rows])
    radii = bff.atom_radii("msms_united", [r[2] for r in rows], [r[3] for r in rows],
                           [r[4] for r in rows])
    keys, group = [], []
    for r in rows:
        key = "%s%d" % (r[0], r[1])
        if not keys or keys[-1] != key:
            keys.append(key)
        group.append(len(keys) - 1)
    s = bff.SolventExcludedSurface(xyz.ravel(), radii, 1.5, 590)
    depth = np.asarray(s.get_mean_distances(xyz.ravel(), group))
    table = bff.labelizer_load_table("N_SE11_MEAN_SURFACE_DIST")
    reference = {}
    with open(os.path.join(DATA, "1DDB-39_se.csv")) as fh:
        next(fh)
        for line in fh:
            k, v = line.strip().split(",")
            reference[k] = float(v)
    same = [abs(bff.labelizer_lookup(table, float(min(d, 4.0))) - reference[k]) < 1e-9
            for k, d in zip(keys, depth) if k in reference]
    assert len(same) == len(reference)
    assert np.mean(same) > 0.93, "bin-exact fraction %.3f" % np.mean(same)
