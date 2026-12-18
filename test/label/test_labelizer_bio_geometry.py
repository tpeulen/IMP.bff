"""The two Biopython-compatible kernels labelizer.org calls instead of Biopython.

* `labelizer_half_sphere_exposure_cb` must give Biopython 1.84's
  `HSExposureCB` counts and residue set exactly (integers: equal or wrong).
* `labelizer_neighbour_mean` must find `NeighborSearch.search`'s atom set
  (boundary included) and average it in float64, ascending atom index.

The Bio-free tests pin the rules on small constructed cases. The parity tests
run Biopython itself on the module's structures and on edited copies of them
(gaps, glycine, missing atoms, hetero residues, alternate locations, insertion
codes, several chains); they are skipped where Biopython is not installed.
"""

import math
import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")
STRUCTURES = ["1anf.pdb", "1OMP.pdb", "1DDB-39.pdb", "3j0e.pdb"]

NAN3 = (math.nan, math.nan, math.nan)


def _no_alt():
    return np.zeros((0, 3)), np.zeros(0, dtype=np.int32)


def _hse(chains, names, rows, radius=12.0, alt=None):
    alt_xyz, alt_res = alt if alt is not None else _no_alt()
    return bff.labelizer_half_sphere_exposure_cb(
        list(chains), list(names), np.asarray(rows, dtype=np.float64),
        np.asarray(alt_xyz, dtype=np.float64), np.asarray(alt_res, dtype=np.int32),
        radius)


def _row(n=NAN3, ca=NAN3, c=NAN3, cb=NAN3):
    return list(n) + list(ca) + list(c) + list(cb)


# ---------------------------------------------------------------------------
# Half-sphere exposure: the rules, without Biopython
# ---------------------------------------------------------------------------

def _line(n, names=None, spacing=3.8, chain="A"):
    """A straight chain along x, CB pointing +y."""
    names = names or ["ALA"] * n
    rows = [_row(ca=(spacing * i, 0, 0), cb=(spacing * i, 1.5, 0),
                 n=(spacing * i - 1.2, -0.5, 0.3), c=(spacing * i + 1.2, -0.5, -0.3))
            for i in range(n)]
    return [chain] * n, names, rows


def test_hse_shape_and_dtype():
    out = _hse(*_line(4))
    assert out.shape == (4, 2)
    assert out.dtype == np.int32


def test_hse_counts_other_polypeptide_cas_strictly_inside_the_radius():
    chains, names, rows = _line(5, spacing=3.75)
    # radius 7.5 is exactly two spacings: the CA two residues away is not inside
    out = _hse(chains, names, rows, radius=7.5)
    # perpendicular neighbours (angle exactly pi/2) are 'down'
    assert out.tolist() == [[0, 1], [0, 2], [0, 2], [0, 2], [0, 1]]
    out = _hse(chains, names, rows, radius=7.51)
    assert out.tolist() == [[0, 2], [0, 3], [0, 4], [0, 3], [0, 2]]


def test_hse_up_is_the_side_the_cb_points_to():
    chains, names, rows = _line(3)
    rows.append(_row(ca=(3.8, 5.0, 0), cb=(3.8, 6.5, 0)))  # above the middle CA
    chains.append("B"); names.append("ALA")
    rows.append(_row(ca=(3.8 + 3.8, 5.0, 0), cb=(7.6, 6.5, 0)))
    chains.append("B"); names.append("ALA")
    out = _hse(chains, names, rows, radius=6.0)
    assert out[1].tolist() == [1, 2]  # B1 above, A0/A2 down
    assert out[3][0] == 0 and out[3][1] >= 1


def test_hse_a_ca_gap_breaks_the_polypeptide_and_lone_residues_drop_out():
    chains, names, rows = _line(4)
    # residue 3 moved 4.4 A away from residue 2: not connected (> 4.3)
    rows[3] = _row(ca=(3.8 * 2 + 4.4, 0, 0), cb=(3.8 * 2 + 4.4, 1.5, 0))
    out = _hse(chains, names, rows, radius=20.0)
    assert out[3].tolist() == [-1, -1], "a lone residue has no value"
    assert out[0].tolist() == [0, 2], "and is no one's neighbour"


def test_hse_non_standard_and_missing_cb():
    chains, names, rows = _line(5, names=["ALA", "ALA", "MSE", "ALA", "ALA"])
    rows[1] = _row(ca=(3.8, 0, 0))  # no CB, no N/C
    out = _hse(chains, names, rows, radius=20.0)
    # MSE splits the chain into two dimers; residue 1 is a member without value
    assert out[2].tolist() == [-1, -1]
    assert out[1].tolist() == [-1, -1]
    assert out[0].tolist() == [0, 3]


def test_hse_glycine_uses_the_pseudo_cb_and_raises_like_biopython_without_n():
    chains, names, rows = _line(3, names=["ALA", "GLY", "ALA"])
    rows[1][9:12] = [100.0, 100.0, 100.0]  # a CB on a glycine is ignored
    out = _hse(chains, names, rows, radius=20.0)
    assert out[1].sum() == 2
    rows[1][0:3] = NAN3
    with pytest.raises(Exception):
        _hse(chains, names, rows, radius=20.0)
    # ... but only when it has a neighbour
    out = _hse(chains, names, rows, radius=1.0)
    assert out[1].tolist() == [0, 0]


def test_hse_alternate_ca_positions_connect():
    chains, names, rows = _line(3)
    rows[2] = _row(ca=(3.8 + 5.0, 0, 0), cb=(8.8, 1.5, 0))  # 5 A: broken
    assert _hse(chains, names, rows, radius=20.0)[2].tolist() == [-1, -1]
    alt = (np.array([[8.8, 0, 0], [3.8 + 4.0, 0, 0]]), np.array([2, 2], dtype=np.int32))
    assert _hse(chains, names, rows, radius=20.0, alt=alt)[2].tolist() == [0, 2]


def test_hse_rejects_bad_shapes():
    with pytest.raises(Exception):
        bff.labelizer_half_sphere_exposure_cb(
            ["A"], ["ALA"], np.zeros((1, 9)), *_no_alt(), 12.0)
    with pytest.raises(Exception):
        bff.labelizer_half_sphere_exposure_cb(
            ["A", "A"], ["ALA"], np.zeros((2, 12)), *_no_alt(), 12.0)


# ---------------------------------------------------------------------------
# Neighbour mean
# ---------------------------------------------------------------------------

def test_neighbour_mean_includes_the_boundary_and_sums_in_index_order():
    xyz = np.array([[20.0, 0, 0], [0, 0, 0], [0, 20.000001, 0], [-3, 4, 0]])
    mean, count = bff.labelizer_neighbour_mean(xyz, np.zeros((1, 3)), 20.0)
    assert mean.shape == (1, 3) and count.tolist() == [3]
    expect = (xyz[0] + xyz[1] + xyz[3]) / 3.0  # index order, float64
    assert mean[0].tolist() == expect.tolist()


def test_neighbour_mean_empty_is_nan_with_count_zero():
    xyz = np.array([[50.0, 0, 0]])
    mean, count = bff.labelizer_neighbour_mean(xyz, np.zeros((2, 3)), 20.0)
    assert count.tolist() == [0, 0]
    assert np.isnan(mean).all()


def test_neighbour_mean_matches_brute_force_on_a_structure():
    s = bff.labelizer_read_structure(os.path.join(DATA, "1anf.pdb"))
    xyz = np.asarray(s.xyz, dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(7)
    pts = xyz[rng.choice(len(xyz), 50, replace=False)] + rng.normal(0, 2, (50, 3))
    mean, count = bff.labelizer_neighbour_mean(xyz, pts, 20.0)
    for p, m, c in zip(pts, mean, count):
        d = p - xyz
        sel = np.nonzero(((d[:, 0] ** 2 + d[:, 1] ** 2) + d[:, 2] ** 2) <= 400.0)[0]
        assert c == len(sel)
        acc = np.zeros(3)
        for i in sel:
            acc = acc + xyz[i]
        assert m.tolist() == (acc / len(sel)).tolist()


# ---------------------------------------------------------------------------
# Parity with Biopython
# ---------------------------------------------------------------------------

def hse_arrays(model):
    """What a caller hands over: Biopython's model walked in its own order."""
    chains, names, rows, keys, alt_xyz, alt_res = [], [], [], [], [], []
    for chain in model:
        for res in chain:
            i = len(names)
            chains.append(chain.id)
            names.append(res.get_resname())
            keys.append((chain.id, res.id))
            row = []
            for a in ("N", "CA", "C", "CB"):
                row.extend(res[a].get_coord().tolist() if a in res else NAN3)
            rows.append(row)
            if "CA" in res and res["CA"].is_disordered():
                for at in res["CA"].disordered_get_list():
                    alt_xyz.append(at.get_coord().tolist())
                    alt_res.append(i)
    alt = (np.array(alt_xyz, dtype=np.float64).reshape(-1, 3),
           np.array(alt_res, dtype=np.int32))
    return chains, names, rows, keys, alt


def _bio_model(path):
    PDBParser = pytest.importorskip("Bio.PDB").PDBParser
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PDBParser(PERMISSIVE=1, QUIET=True).get_structure("x", path)[0]


def _assert_hse_parity(model, radius):
    from Bio.PDB import HSExposure
    import warnings
    chains, names, rows, keys, alt = hse_arrays(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bio = HSExposure.HSExposureCB(model, radius)
    ours = _hse(chains, names, rows, radius, alt)
    got = {k: tuple(v) for k, v in zip(keys, ours.tolist()) if v[0] >= 0}
    want = {k: tuple(bio[k][0:2]) for k in bio.keys()}
    assert set(got) == set(want)
    assert got == want
    return len(want)


def _remove_hetatoms(model):
    """labelizer's pdbhelper.remove_hetatoms."""
    for chain in model:
        for rid in sorted([r.id for r in chain if r.id[0] != " "],
                          key=lambda x: x[1], reverse=True):
            chain.detach_child(rid)


@pytest.mark.parametrize("name", STRUCTURES)
@pytest.mark.parametrize("radius", [10, 13.0])
def test_hse_parity_with_biopython(name, radius):
    model = _bio_model(os.path.join(DATA, name))
    assert _assert_hse_parity(model, radius) > 100
    _remove_hetatoms(model)
    _assert_hse_parity(model, radius)


def _edit(src, dst, rng):
    """Damage a structure the ways real files are damaged."""
    out = []
    lines = [l for l in open(src) if l.startswith(("ATOM", "HETATM", "TER", "END", "MODEL", "ENDMDL"))]
    resids = sorted({(l[21], int(l[22:26])) for l in lines if l.startswith("ATOM")})
    pick = lambda k: {resids[i] for i in rng.choice(len(resids), k, replace=False)}
    gap = pick(12)
    no_cb = pick(10)
    no_n = pick(4)
    to_mse = pick(4)
    to_gly = pick(8)
    alt_ca = pick(10)
    icode = pick(3)
    for l in lines:
        if not l.startswith(("ATOM", "HETATM")):
            out.append(l)
            continue
        key = (l[21], int(l[22:26]))
        name = l[12:16].strip()
        if key in gap:
            continue
        if key in no_cb and name == "CB":
            continue
        if key in no_n and name == "N":
            continue
        if key in to_mse:
            l = "HETATM" + l[6:17] + "MSE" + l[20:]
        if key in to_gly:
            l = l[:17] + "GLY" + l[20:]
        if key in icode:
            l = l[:26] + "A" + l[27:]
        if key in alt_ca and name == "CA":
            x = float(l[30:38])
            a = l[:16] + "A" + l[17:54] + "  0.60" + l[60:]
            b = l[:16] + "B" + l[17:30] + "%8.3f" % (x + rng.normal(0, 1.5)) + l[38:54] + "  0.40" + l[60:]
            out.extend([a, b])
            continue
        out.append(l)
    with open(dst, "w") as f:
        f.writelines(out)


@pytest.mark.parametrize("name", STRUCTURES)
@pytest.mark.parametrize("seed", [1, 2])
def test_hse_parity_with_biopython_on_damaged_structures(name, seed, tmp_path):
    pytest.importorskip("Bio.PDB")
    path = str(tmp_path / ("damaged_" + name))
    _edit(os.path.join(DATA, name), path, np.random.default_rng(seed))
    model = _bio_model(path)
    for radius in (10,):  # labelizer.org's I_SE4_HSE1_10A
        for strip in (False, True):
            if strip:
                _remove_hetatoms(model)
            try:
                _assert_hse_parity(model, radius)
            except AttributeError:
                # Biopython raised on a glycine without N: so must we
                chains, names, rows, keys, alt = hse_arrays(model)
                with pytest.raises(Exception):
                    _hse(chains, names, rows, radius, alt)


@pytest.mark.parametrize("name", STRUCTURES)
def test_neighbour_mean_atom_set_is_neighborsearchs(name):
    NeighborSearch = pytest.importorskip("Bio.PDB").NeighborSearch
    model = _bio_model(os.path.join(DATA, name))
    atoms = list(model.get_atoms())
    xyz = np.array([a.get_coord() for a in atoms], dtype=np.float64)
    ns = NeighborSearch(atoms)
    # query at atom positions (boundary ties are likeliest there) and between
    rng = np.random.default_rng(11)
    pts = np.vstack([xyz[rng.choice(len(xyz), 40, replace=False)],
                     xyz[rng.choice(len(xyz), 40, replace=False)] + rng.normal(0, 3, (40, 3))])
    mean, count = bff.labelizer_neighbour_mean(xyz, pts, 20.0)
    index = {id(a): i for i, a in enumerate(atoms)}
    for p, m, c in zip(pts, mean, count):
        found = sorted(index[id(a)] for a in ns.search(p, 20.0, level="A"))
        assert c == len(found)
        # what labelizer computed before: float32, summed in KD-tree order;
        # the float64 index-order mean moves by that sum's rounding only
        old = np.mean([a.get_coord() for a in ns.search(p, 20.0, level="A")], axis=0)
        assert np.allclose(m, old, rtol=5e-6, atol=1e-5)  # 3j0e: 1.1e-6
        assert m.tolist() == _sequential_mean(xyz, found).tolist()


def _sequential_mean(xyz, idx):
    acc = np.zeros(3)
    for i in idx:
        acc = acc + xyz[i]
    return acc / len(idx)
