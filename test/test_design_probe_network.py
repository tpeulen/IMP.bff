"""design_probe_network: one door to every probe-network selector (Olga's pair
greedy, the site greedy, ProbeNetworkSelection's terms) on fps.json positions
and an ensemble, checked against the selectors called directly."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

import IMP
import IMP.bff

HERE = pathlib.Path(__file__).parent
DOOR = HERE / "input" / "av_structure_door"
PDB, FPS = DOOR / "t4l_3gun.pdb", DOOR / "t4l_network.fps.json"


def _ensemble(tmp_path, n=4):
    """T4L and copies with its C-terminal domain (residues > 75) moved: a
    hinge-like ensemble, frames of one multi-model file."""
    atoms = [ln for ln in PDB.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    out = []
    for m in range(n):
        shift = np.array([1.5, -1.0, 2.0]) * m
        out.append(f"MODEL     {m + 1:4d}")
        for ln in atoms:
            xyz = np.array([float(ln[30 + 8 * k:38 + 8 * k]) for k in range(3)])
            if ln.startswith("ATOM") and int(ln[22:26]) > 75:
                xyz = xyz + shift
            out.append(f"{ln[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{ln[54:]}")
        out.append("ENDMDL")
    path = tmp_path / "t4l_ens.pdb"
    path.write_text("\n".join(out) + "\nEND\n")
    return str(path)


def _design(path, **options):
    options.setdefault("n_samples", 4000)
    return IMP.bff.design_probe_network(FPS.read_text(), [path], "", json.dumps(options))


def _kept(d):
    p = np.asarray(d.get_predictions())
    keep = [c for c in range(p.shape[1]) if c not in set(d.get_dropped())]
    return p[:, keep], keep


def test_candidates_auto_is_chisurfs_rule(tmp_path):
    d = _design(_ensemble(tmp_path), method="olga", max_pairs=3)
    n = len(json.loads(FPS.read_text())["Positions"])
    # the document's distances are measured, not placeholders: all position pairs
    assert d.get_n_candidates() == n * (n - 1) // 2
    assert d.get_n_frames() == 4
    r = np.asarray(d.get_rmsd())
    assert r.shape == (4, 4) and np.allclose(r, r.T) and r[0, 3] > r[0, 1] > 0


def test_olga_is_select_probe_pairs(tmp_path):
    d = _design(_ensemble(tmp_path), method="olga", max_pairs=5, error=0.03)
    p, keep = _kept(d)
    pairs, decay = IMP.bff.select_probe_pairs(np.ascontiguousarray(p), np.asarray(d.get_rmsd()),
                                              0.03, 5, True, 0.99)
    assert list(d.get_selected()) == [keep[k] for k in pairs]
    assert np.allclose(d.get_expected_rmsd(), decay)
    assert d.get_expected_rmsd()[-1] < d.get_initial_rmsd()


def test_sites_is_select_probe_positions(tmp_path):
    d = _design(_ensemble(tmp_path), method="sites", max_sites=4, error=0.03)
    p, keep = _kept(d)
    ps = np.array([[d.get_pair_position1()[c], d.get_pair_position2()[c]] for c in keep], np.int32)
    sites, decay = IMP.bff.select_probe_positions(np.ascontiguousarray(p), np.asarray(d.get_rmsd()),
                                                  ps, 0.03, 4, 0.99)
    assert list(d.get_selected_sites()) == list(sites)
    assert np.allclose(d.get_expected_rmsd(), decay)
    chosen = set(sites)
    assert all(d.get_pair_position1()[c] in chosen and d.get_pair_position2()[c] in chosen
               for c in d.get_selected())


def test_network_resolution_alone_is_olga(tmp_path):
    path = _ensemble(tmp_path)
    olga = _design(path, method="olga", max_pairs=4, error=0.03)
    net = _design(path, method="network", max_pairs=4, error=0.03, weights={"resolution": 1.0},
                  weighting="olga")
    assert list(net.get_selected()) == list(olga.get_selected())
    assert list(net.get_term_names()) == ["resolution"]
    assert np.allclose(net.get_expected_rmsd(), olga.get_expected_rmsd(), rtol=1e-6)


def test_network_terms(tmp_path):
    path = _ensemble(tmp_path, n=3)
    doc = json.loads(FPS.read_text())
    scores = {name: (5.0 if k % 2 == 0 else 0.2) for k, name in enumerate(sorted(doc["Positions"]))}
    d = _design(path, method="network", max_pairs=3, error=0.03, label_scores=scores,
                weights={"resolution": 1.0, "labelling": 0.5, "confidence": 0.1, "kinetics": 0.5},
                min_confidence=-1.0, kinetics_molecules=40)
    assert list(d.get_term_names()) == ["resolution", "labelling", "confidence", "kinetics"]
    assert np.asarray(d.get_term_losses()).shape == (3, 4)
    assert len(d.get_selected()) == 3


def test_kinetics_needs_two_to_four_states(tmp_path):
    d = _design(_ensemble(tmp_path, n=5), method="network", max_pairs=2,
                weights={"resolution": 1.0, "kinetics": 1.0})
    assert any("kinetics" in n for n in d.get_notes())
    assert list(d.get_term_names()) == ["resolution"]


def test_measures(tmp_path):
    path = _ensemble(tmp_path, n=2)
    rmp = np.asarray(_design(path, method="olga", max_pairs=1, measure="Rmp").get_predictions())
    emp = np.asarray(_design(path, method="olga", max_pairs=1, measure="Emp").get_predictions())
    ok = np.isfinite(rmp)
    assert np.allclose(emp[ok], 1.0 / (1.0 + (rmp[ok] / 52.0) ** 6))


def test_the_plan_screens(tmp_path):
    path = _ensemble(tmp_path)
    d = _design(path, method="olga", max_pairs=4)
    plan = json.loads(d.get_fps_json())
    assert list(plan["χ²"]) == ["selected"] and len(plan["Distances"]) == 4
    assert all(v["error_neg"] < 0 for v in plan["Distances"].values())
    s = IMP.bff.screen_fps_network(d.get_fps_json(), [path])
    assert s.get_n_frames() == 4
    assert np.isfinite(np.asarray(s.get_model())).all()


def test_bad_options(tmp_path):
    path = _ensemble(tmp_path, n=2)
    with pytest.raises(Exception):
        _design(path, method="dimura")
    with pytest.raises(Exception):
        _design(path, measure="E2")
    with pytest.raises(Exception):
        IMP.bff.design_probe_network(FPS.read_text(), [str(PDB)], "", "{}")   # one frame


def test_epr_deer_on_distances(tmp_path):
    """A probe network for EPR/DEER: the spin-label volumes' mean distance,
    the error in Angstrom; the plan declares RDAMean distances."""
    d = _design(_ensemble(tmp_path), method="network", measure="RDAMean", error=1.5, max_pairs=3)
    p = np.asarray(d.get_predictions())
    assert np.nanmin(p) > 5.0   # Angstrom, not efficiencies
    assert len(d.get_selected()) == 3 and d.get_expected_rmsd()[-1] < d.get_initial_rmsd()
    plan = json.loads(d.get_fps_json())
    assert {v["distance_type"] for v in plan["Distances"].values()} == {"RDAMean"}


def test_likelihood_weighting_never_rises(tmp_path):
    """On a one-coordinate ensemble (one domain moving along a line) Olga's
    chi-squared tail buys a degree of freedom with every pair and its expected
    RMSD rises again after the first pairs -- a network stops at one pair. The
    likelihood weighting (the expected posterior RMSD) does not rise."""
    path = _ensemble(tmp_path, n=8)
    olga = _design(path, method="olga", max_pairs=6, error=0.05)
    like = _design(path, method="network", max_pairs=6, error=0.05, weights={"resolution": 1.0})
    o, l = np.asarray(olga.get_expected_rmsd()), np.asarray(like.get_expected_rmsd())
    assert np.all(np.diff(l) <= 1e-12), l
    assert l[-1] <= o.min() + 1e-9
    assert like.get_initial_rmsd() == pytest.approx(olga.get_initial_rmsd())
