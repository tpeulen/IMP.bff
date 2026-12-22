"""labelizer.org's "Additional obstacles" switch, the parts IMP.bff computes
(owner, 2026-12-22):

* rotamer screening with the HETATM atoms as obstacles
  (ProbeRotamerSiteOptions.hetatm_obstacles, probe_frame_hetatm_names): read
  the way IMP reads a PDB every HETATM atom was named `HET:`, which the steric
  term took for a hydrogen, so ligands and MSE were no obstacle. Default off:
  as before;
* rotamer screening against the protein residues alone
  (ProbeRotamerSiteOptions.protein_only, probe_protein_only_frame): the amino
  acids and the modified residues of the sequence (MSE as MET) stay; ligands,
  ions, nucleic acids and waters go. Default off;
* the alpha cone's neighbour centroid with the environment, never its waters
  (LabelizerFRETOptions.alpha_cone_environment). Default off: as before.
"""

import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
MBP = os.path.join(HERE, "..", "input", "labelizer", "1anf.pdb")   # maltose (GLC) and waters
LIBRARY = "AlexaFluor 594 C1R cutoff30"


def _mse_file(tmp_path):
    """1anf with MET A148 deposited as selenomethionine (HETATM MSE) and a
    MODRES record naming its parent."""
    out = ["MODRES 1ANF MSE A  148  MET  SELENOMETHIONINE\n"]
    with open(MBP) as f:
        for line in f:
            if line.startswith("ATOM") and line[17:20] == "MET" and line[21:26] == "A 148":
                line = "HETATM" + line[6:17] + "MSE" + line[20:]
            out.append(line)
    p = tmp_path / "1anf_mse.pdb"
    p.write_text("".join(out))
    return str(p)


def _atom_only_file(tmp_path):
    p = tmp_path / "1anf_atom.pdb"
    with open(MBP) as f:
        p.write_text("".join(ln for ln in f if not ln.startswith("HETATM")))
    return str(p)


def _residues(frame):
    return {(c, r, n) for c, r, n in zip(frame.chain_ids, frame.residue_indices, frame.resnames)}


def _site_near_maltose():
    """The residue whose CA is nearest to the maltose."""
    frame = bff.load_protein_frames(MBP, 1)[0]
    xyz = np.asarray(frame.coords).reshape(-1, 3)
    names = np.asarray(frame.resnames)
    glc = xyz[names == "GLC"]
    ca = [(i, r) for i, (a, r) in enumerate(zip(frame.atom_names, frame.residue_indices))
          if a.strip() == "CA" and names[i] not in ("GLC", "HOH")]
    d = [np.min(np.linalg.norm(glc - xyz[i], axis=1)) for i, _ in ca]
    return ca[int(np.argmin(d))][1]


def test_protein_only_frame_drops_the_environment():
    frame = bff.load_protein_frames(MBP, 1)[0]
    names = set(frame.resnames)
    assert "GLC" in names                   # the reader keeps ligands, not waters
    assert "HOH" not in names
    protein = bff.probe_protein_only_frame(frame, MBP)
    assert set(protein.resnames) <= set(bff.labelizer_standard_residues())
    n_glc = sum(1 for n in frame.resnames if n == "GLC")
    assert protein.get_n_atoms() == frame.get_n_atoms() - n_glc
    # the atoms keep their order and their fields
    keep = [i for i, n in enumerate(frame.resnames) if n != "GLC"]
    np.testing.assert_array_equal(np.asarray(protein.coords).reshape(-1, 3),
                                  np.asarray(frame.coords).reshape(-1, 3)[keep])
    assert list(protein.atom_names) == [frame.atom_names[i] for i in keep]
    assert list(protein.insertion_codes) == [frame.insertion_codes[i] for i in keep]


def test_protein_only_frame_keeps_modified_residues(tmp_path):
    path = _mse_file(tmp_path)
    frame = bff.load_protein_frames(path, 1)[0]
    assert ("A", 148, "MSE") in _residues(frame)
    # by the file's MODRES record
    assert ("A", 148, "MSE") in _residues(bff.probe_protein_only_frame(frame, path))
    # without a file: by its peptide bonds
    protein = bff.probe_protein_only_frame(frame, "")
    assert ("A", 148, "MSE") in _residues(protein)
    assert "GLC" not in set(protein.resnames)


def test_protein_only_frame_of_a_protein_is_the_frame(tmp_path):
    path = _atom_only_file(tmp_path)
    frame = bff.load_protein_frames(path, 1)[0]
    protein = bff.probe_protein_only_frame(frame, path)
    np.testing.assert_array_equal(protein.coords, frame.coords)
    assert list(protein.resnames) == list(frame.resnames)


def test_hetatm_names():
    frame = bff.load_protein_frames(MBP, 1)[0]
    glc = [i for i, n in enumerate(frame.resnames) if n == "GLC"]
    assert {frame.atom_names[i] for i in glc} == {"HET:"}          # IMP's naming
    named = bff.probe_frame_hetatm_names(frame)
    with open(MBP) as f:
        file_names = [ln[12:16].strip() for ln in f if ln.startswith("HETATM") and ln[17:20] == "GLC"]
    assert [named.atom_names[i] for i in glc] == file_names
    atoms = [i for i, n in enumerate(frame.resnames) if n != "GLC"]
    assert [named.atom_names[i] for i in atoms] == [frame.atom_names[i] for i in atoms]


def test_hetatm_names_leave_waters_unnamed(tmp_path):
    p = tmp_path / "wat.pdb"
    with open(MBP) as f:
        p.write_text("".join(ln.replace("HOH", "WAT") if ln.startswith("HETATM") else ln for ln in f))
    frame = bff.probe_frame_hetatm_names(bff.load_protein_frames(str(p), 1)[0])
    wat = [frame.atom_names[i] for i, n in enumerate(frame.resnames) if n == "WAT"]
    assert wat and set(wat) == {"HET:"}


SITE = 14   # 1ANF ASP A14, beside the maltose


def _ens(path, **options):
    return bff.ProbeRotamerEnsemble.from_site(path, "A", SITE, LIBRARY,
                                              bff.ProbeRotamerSiteOptions(**options))


def _ligand_as_atom(tmp_path):
    """The maltose written as ATOM records: an obstacle for the IMP-named reader too."""
    p = tmp_path / "1anf_glc_atom.pdb"
    with open(MBP) as f:
        p.write_text("".join(("ATOM  " + ln[6:]) if ln.startswith("HETATM") and ln[17:20] == "GLC"
                             else ln for ln in f))
    return str(p)


def test_rotamer_site_defaults_are_unchanged(tmp_path):
    default = bff.ProbeRotamerEnsemble.from_site(MBP, "A", SITE, LIBRARY)
    off = _ens(MBP, protein_only=False, hetatm_obstacles=False)
    np.testing.assert_array_equal(default.points, off.points)
    assert "protein_only" not in default.params and "hetatm_obstacles" not in default.params
    # as before: the maltose is no obstacle, the file without it screens the same
    np.testing.assert_array_equal(default.points, _ens(_atom_only_file(tmp_path)).points)


def test_hetatm_obstacles_make_the_ligand_an_obstacle(tmp_path):
    on = _ens(MBP, hetatm_obstacles=True)
    assert on.params["hetatm_obstacles"] == "True"
    assert on.partition != bff.ProbeRotamerEnsemble.from_site(MBP, "A", SITE, LIBRARY).partition
    # the same as the maltose written as ATOM records
    np.testing.assert_allclose(np.asarray(on.points), np.asarray(_ens(_ligand_as_atom(tmp_path)).points),
                               rtol=0, atol=1e-12)


def test_protein_only_drops_the_ligand(tmp_path):
    protein = _ens(MBP, protein_only=True, hetatm_obstacles=True)
    assert protein.params["protein_only"] == "True"
    bare = _ens(_atom_only_file(tmp_path))
    np.testing.assert_allclose(np.asarray(protein.points), np.asarray(bare.points), rtol=0, atol=1e-12)


def test_protein_only_keeps_a_modified_residue_as_obstacle_and_site(tmp_path):
    path = _mse_file(tmp_path)
    # MET A148 as MSE: with its names it is an obstacle, and of the protein
    frame = bff.load_protein_frames(path, 1)[0]
    assert ("A", 148, "MSE") in _residues(bff.probe_protein_only_frame(frame, path))
    # a site on the MSE itself has a backbone only with the names
    with pytest.raises(Exception):
        bff.ProbeRotamerEnsemble.from_site(path, "A", 148, LIBRARY)
    ens = bff.ProbeRotamerEnsemble.from_site(path, "A", 148, LIBRARY,
                                             bff.ProbeRotamerSiteOptions(protein_only=True,
                                                                         hetatm_obstacles=True))
    assert ens.get_n_rotamers() > 0


def test_rotamer_site_from_frame_honours_the_options(tmp_path):
    frame = bff.load_protein_frames(MBP, 1)[0]
    library = bff.load_probe_rotamer_library(LIBRARY)
    for options in (dict(protein_only=True, hetatm_obstacles=True), dict(hetatm_obstacles=True)):
        a = bff.ProbeRotamerEnsemble.from_frame(frame, "A", SITE, library,
                                                bff.ProbeRotamerSiteOptions(**options))
        np.testing.assert_allclose(np.asarray(a.points), np.asarray(_ens(MBP, **options).points),
                                   rtol=0, atol=1e-12)


def _cone(path, site, environment):
    s = bff.labelizer_read_structure(path)
    i = next(k for k, r in enumerate(s.residues) if r.chain == "A" and r.seq_id == site)
    o = bff.LabelizerFRETOptions()
    o.alpha_cone_environment = environment
    return np.asarray(bff.labelizer_alpha_cone_mean_position(s, i, o))


def test_alpha_cone_environment(tmp_path):
    assert bff.LabelizerFRETOptions().alpha_cone_environment is False
    site = _site_near_maltose()
    # the maltose moves the cone's centroid
    assert not np.allclose(_cone(MBP, site, False), _cone(MBP, site, True))
    # off: the residues alone, whatever else the file holds
    bare = _atom_only_file(tmp_path)
    np.testing.assert_array_equal(_cone(MBP, site, False), _cone(bare, site, False))
    np.testing.assert_array_equal(_cone(bare, site, False), _cone(bare, site, True))


def test_alpha_cone_environment_never_counts_waters(tmp_path):
    # the file without the maltose: its environment is waters alone
    p = tmp_path / "1anf_waters.pdb"
    with open(MBP) as f:
        p.write_text("".join(ln for ln in f if not (ln.startswith("HETATM") and ln[17:20] == "GLC")))
    site = _site_near_maltose()
    s = bff.labelizer_read_structure(str(p))
    assert set(s.environment_comp_id) == {"HOH"}
    np.testing.assert_array_equal(_cone(str(p), site, False), _cone(str(p), site, True))
