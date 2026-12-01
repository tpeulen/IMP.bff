"""screen_fps_network: the IMP-free screening of structures and trajectories
against an fps.json (what the browser labelizer runs), checked against the
IMP-layer screen_structures and against itself on a rigidly moved copy."""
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


@pytest.fixture(scope="module")
def screened():
    return IMP.bff.screen_fps_network(FPS.read_text(), [str(PDB)], "", 1000000)


def _two_models(tmp_path, shift=(10.0, -6.0, 4.0)):
    atoms = [ln for ln in PDB.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]
    out = []
    for m, d in enumerate([(0.0, 0.0, 0.0), shift], 1):
        out.append(f"MODEL     {m:4d}")
        for ln in atoms:
            x, y, z = (float(ln[30 + 8 * k:38 + 8 * k]) + d[k] for k in range(3))
            out.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
        out.append("ENDMDL")
    path = tmp_path / "two.pdb"
    path.write_text("\n".join(out) + "\nEND\n")
    return path


def test_shape(screened):
    doc = json.loads(FPS.read_text())
    assert screened.get_n_frames() == 1
    assert list(screened.get_frame_names()) == ["t4l_3gun.pdb"]
    assert len(screened.get_distance_names()) == len(doc["Distances"])
    assert list(screened.get_set_names()) == sorted(doc["χ²"]) or \
        sorted(screened.get_set_names()) == sorted(doc["χ²"])
    assert screened.get_model().shape == (1, len(doc["Distances"]))
    assert list(screened.get_failed()) == [""]
    assert list(screened.get_warnings()) == []


def test_agrees_with_the_imp_layer(screened):
    """Same distances as screen_structures within sampling noise (both draw
    pairs; ACV weights make RDAMean noisy), the same reduced chi2 to 1 %."""
    IMP.set_log_level(IMP.SILENT)
    mine = dict(zip(screened.get_distance_names(), screened.get_model()[0]))
    sets = list(screened.get_set_names())
    for j, st in enumerate(sets):
        ref = list(IMP.bff.screen_structures([str(PDB)], str(FPS), st, "", False))[0]
        for p in ref.pairs:
            if math.isfinite(p.distance_model):
                assert abs(p.distance_model - mine[p.name]) < 0.15, (st, p.name)
        assert screened.get_chi2r()[0][j] == pytest.approx(ref.chi2_r, rel=0.02, abs=0.01)


def test_models_and_a_rigid_move(tmp_path):
    """The lattice is absolute (grid-aligned mode): a move by whole grid steps
    (2 A here) changes no bit; any other move changes the volumes by up to a
    grid cell -- the anchor-centred grid is the translation-invariant one."""
    s = IMP.bff.screen_fps_network(FPS.read_text(), [str(_two_models(tmp_path))])
    assert list(s.get_frame_names()) == ["two.pdb #1", "two.pdb #2"]
    m = s.get_model()
    assert np.allclose(m[0], m[1], atol=1e-6, equal_nan=True)
    assert np.allclose(s.get_chi2()[0], s.get_chi2()[1])


def test_max_frames(tmp_path):
    s = IMP.bff.screen_fps_network(FPS.read_text(), [str(_two_models(tmp_path))], "", 50000, 1)
    assert s.get_n_frames() == 1


def test_a_stale_score_set_entry_is_a_warning(tmp_path):
    doc = json.loads(FPS.read_text())
    first = next(iter(doc["χ²"]))
    doc["χ²"][first]["distances"].append("no-such-distance")
    s = IMP.bff.screen_fps_network(json.dumps(doc), [str(PDB)])
    assert any("no-such-distance" in w for w in s.get_warnings())
    assert s.get_n_frames() == 1


def test_a_missing_attachment_is_nan_not_an_abort(tmp_path):
    doc = json.loads(FPS.read_text())
    name = next(iter(doc["Positions"]))
    doc["Positions"][name]["residue_seq_number"] = 9999
    s = IMP.bff.screen_fps_network(json.dumps(doc), [str(PDB)])
    assert name in s.get_failed()[0]
    k = [i for i, d in enumerate(s.get_distance_names())
         if doc["Distances"][d]["position1_name"] == name or doc["Distances"][d]["position2_name"] == name]
    assert k and all(math.isnan(s.get_model()[0][i]) for i in k)


def test_table(screened):
    t = screened.get_table("\t").splitlines()
    assert len(t) == 2 and t[1].startswith("t4l_3gun.pdb")
