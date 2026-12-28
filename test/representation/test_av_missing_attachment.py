"""A labelling site whose attachment atom does not exist (a glycine's CB).

Before 2026-12-01 the site lookup attached such a position "at residue
resolution" -- the residue particle of an atomic model, which has no
coordinates -- the anchor fell outside every window, and the search's usage
check fired inside a worker thread of ProbeNetworkRestraint: nothing caught it
and std::terminate took the Python process with it. Now the lookup refuses the
site with a ValueError (as it refuses a residue the structure lacks, which
screen_structures records as a NaN), and an exception in any pool task is
rethrown on the calling thread.
"""
import json
import math
import os
import tempfile

import IMP
import IMP.atom
import IMP.bff
import pytest

PDB = IMP.bff.get_example_path("structure/T4L/3GUN.pdb")


def _network(gly_site=12, other_site=44):
    pos = {f"A{r}": {"chain_identifier": "A", "residue_seq_number": r, "atom_name": "CB",
                     "simulation_type": "AV1", "linker_length": 20.0, "linker_width": 4.5,
                     "radius1": 3.5, "simulation_grid_resolution": 0.9}
           for r in (gly_site, other_site)}
    dist = {"d": {"position1_name": f"A{gly_site}", "position2_name": f"A{other_site}",
                  "distance": 40.0, "error_neg": 4.0, "error_pos": 4.0,
                  "distance_type": "RDAMean", "Forster_radius": 52.0}}
    fd, path = tempfile.mkstemp(suffix=".fps.json")
    with os.fdopen(fd, "w") as f:
        json.dump({"Positions": pos, "Distances": dist}, f)
    return path


def test_a_glycine_cb_is_refused_not_fatal():
    IMP.set_log_level(IMP.SILENT)
    path = _network()
    try:
        m = IMP.Model()
        h = IMP.atom.read_pdb(PDB, m)
        with pytest.raises(ValueError, match="no atom CB"):
            rs = IMP.bff.probe_network_restraint_set(h, path)
            rs.evaluate(False)
    finally:
        os.remove(path)


def test_screening_records_the_structure_and_goes_on():
    IMP.set_log_level(IMP.SILENT)
    path = _network()
    try:
        res = IMP.bff.screen_structures([PDB], path, "", "")
        assert len(res) == 1   # the run finished; the structure is there
        # In the docking assembly the residue has coordinates (its centre), and
        # the label was attached there: a score for a label that has no place.
        assert math.isnan(res[0].score)
        assert "no atom CB" in res[0].error
    finally:
        os.remove(path)


def test_screening_says_why_a_structure_has_no_score():
    IMP.set_log_level(IMP.SILENT)
    good, path = _network(gly_site=60), _network(gly_site=999)
    try:
        scored, = IMP.bff.screen_structures([PDB], good, "", "")
        assert math.isfinite(scored.score) and scored.error == ""
        failed, = IMP.bff.screen_structures([PDB], path, "", "")
        assert math.isnan(failed.score)
        assert "no labelling site A:999" in failed.error
    finally:
        os.remove(good)
        os.remove(path)
