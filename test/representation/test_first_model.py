"""The models of a PDB are alternatives: an accessible volume meets the atoms of the first.

All of them together had been the obstacles, so an NMR entry left the dye less room than
any of its models.
"""
import numpy as np
import pytest

import IMP.bff

PDB = IMP.bff.get_example_path("structure/T4L/3GUN.pdb")
SITE = dict(chain="A", resseq=44, atom_name="CB", linker_length=20.0, linker_width=4.5, r1=3.5)


def atom_lines():
    with open(PDB, encoding="utf-8") as f:
        return [line for line in f if line.startswith(("ATOM  ", "HETATM"))]


def moved(lines, by):
    return [f"{line[:30]}{float(line[30:38]) + by:8.3f}{line[38:]}" for line in lines]


def records(rows):
    return [(r.serial, r.chain, r.resseq, r.insertion_code, r.atom_name, r.res_name, r.x, r.y, r.z,
             r.vdw_radius, r.bfactor, r.occupancy, r.element, r.hetatm, r.alt_loc) for r in rows]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """The same atoms alone, as one model, and as the first of two with and without ENDMDL."""
    folder, one = tmp_path_factory.mktemp("models"), atom_lines()
    two = moved(one, 6.0)
    texts = {
        "alone": one + ["END\n"],
        "one": ["MODEL        1\n"] + one + ["ENDMDL\n", "END\n"],
        "two": ["MODEL        1\n"] + one + ["ENDMDL\n", "MODEL        2\n"] + two + ["ENDMDL\n", "END\n"],
        "no_endmdl": ["MODEL        1\n"] + one + ["MODEL        2\n"] + two + ["END\n"],
    }
    paths = {}
    for name, lines in texts.items():
        path = folder / f"{name}.pdb"
        path.write_text("".join(lines), encoding="utf-8")
        paths[name] = str(path)
    return paths


@pytest.mark.parametrize("name", ["one", "two", "no_endmdl"])
def test_the_obstacles_are_those_of_the_first_model(files, name):
    alone, other = (np.asarray(IMP.bff.load_structure_with_vdw(files[k])) for k in ("alone", name))
    np.testing.assert_array_equal(other, alone)
    assert records(IMP.bff.read_pdb_records(files[name])) == records(IMP.bff.read_pdb_records(files["alone"]))


@pytest.mark.parametrize("name", ["one", "two", "no_endmdl"])
def test_the_volume_is_that_of_the_first_model(files, name):
    alone, other = (IMP.bff.get_av_from_pdb(files[k], *SITE.values(), 0.0, 0.0, 0.9) for k in ("alone", name))
    assert len(np.asarray(alone.points)) > 1000
    np.testing.assert_array_equal(np.asarray(other.points), np.asarray(alone.points))


def test_every_model_on_request(files):
    n = len(IMP.bff.read_pdb_records(files["alone"]))
    rows = IMP.bff.read_pdb_records(files["two"], False)
    assert len(rows) == 2 * n
    assert [r.model for r in rows] == [1] * n + [2] * n
    # and not from the other cache
    assert len(IMP.bff.read_pdb_records(files["two"])) == n


def test_the_labelizer_still_takes_the_model_it_is_asked_for(files):
    first, second = (IMP.bff.labelizer_read_structure(files["two"], True, k) for k in (0, 1))
    assert len(first.vdw) == len(second.vdw)
    shift = np.asarray(second.xyz).reshape(-1, 3) - np.asarray(first.xyz).reshape(-1, 3)
    np.testing.assert_allclose(shift, np.tile([6.0, 0.0, 0.0], (len(shift), 1)), atol=2e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
