"""Which HETATM residues are part of the polymer chain (owner, 2026-12-21):
a modified residue of the sequence (MSE, SEP, MLY, ...) is a protein residue
with its parent's identity; any other HETATM residue is environment. The
file's records decide (PDB MODRES / SEQRES, mmCIF pdbx_struct_mod_residue /
entity_poly_seq), the peptide bond where it has none.

And the `me` term's surface without the environment's waters
(LabelizerOptions.exclusion_waters).
"""

import os

import numpy as np
import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
MBP = os.path.join(HERE, "..", "input", "labelizer", "1anf.pdb")


def _mse_file(tmp_path, name, header="keep", modres=False):
    """1anf with MET A148 deposited as selenomethionine (HETATM MSE)."""
    out = []
    with open(MBP) as f:
        for line in f:
            if line.startswith(("SEQRES", "MODRES", "HEADER", "REMARK", "HELIX", "SHEET",
                                "SSBOND", "HET", "FORMUL", "CRYST", "ORIGX", "SCALE",
                                "COMPND", "SOURCE", "TITLE", "KEYWDS", "EXPDTA", "AUTHOR",
                                "REVDAT", "JRNL", "DBREF", "SEQADV", "SITE", "LINK",
                                "CISPEP")) and not line.startswith("HETATM"):
                if header == "none":
                    continue
                if line.startswith("SEQRES") and header == "mse":
                    line = line[:19] + line[19:].replace("MET", "MSE")
            if line.startswith("ATOM") and line[17:20] == "MET" and line[21:26] == "A 148":
                line = "HETATM" + line[6:17] + "MSE" + line[20:]
            out.append(line)
    if modres:
        out.insert(0, "MODRES 1ANF MSE A  148  MET  SELENOMETHIONINE\n")
    p = tmp_path / name
    p.write_text("".join(out))
    return str(p)


def _decide(path, names=("MSE", "GLC")):
    s = bff.labelizer_read_structure(path, False)
    s.residues = [r for r in s.residues if not bff.labelizer_is_water(r.comp_id)]
    candidates = [i for i, r in enumerate(s.residues) if r.comp_id in names]
    out = bff.labelizer_polymer_residues(s, candidates, path)
    return {(p.chain, p.seq_id, p.comp_id): (p.polymer, p.parent_comp_id, p.rule) for p in out}


def test_water_names():
    assert all(bff.labelizer_is_water(n) for n in ("HOH", "WAT", "DOD", " HOH"))
    assert not any(bff.labelizer_is_water(n) for n in ("MSE", "GLC", "NA", ""))


def test_parent_table():
    assert bff.labelizer_modified_residue_parent("MSE") == "MET"
    assert bff.labelizer_modified_residue_parent("SEP") == "SER"
    assert bff.labelizer_modified_residue_parent("PCA") == "GLN"
    assert bff.labelizer_modified_residue_parent("MLY") == "LYS"
    assert bff.labelizer_modified_residue_parent("ALA") == "ALA"
    assert bff.labelizer_modified_residue_parent("CRO") == ""   # three parents
    assert bff.labelizer_modified_residue_parent("GLC") == ""


def test_modres_decides(tmp_path):
    d = _decide(_mse_file(tmp_path, "modres.pdb", modres=True))
    assert d[("A", 148, "MSE")] == (True, "MET", "MODRES")
    # the maltose: chain B has no SEQRES and no peptide bond
    assert d[("B", 1, "GLC")] == (False, "", "not in peptide bond")


def test_seqres_decides_without_modres(tmp_path):
    """SEQRES naming MSE: part of the chain, MET from the table. SEQRES
    naming MET (the residue's own name absent): not part of it."""
    d = _decide(_mse_file(tmp_path, "seqres.pdb", header="mse"))
    assert d[("A", 148, "MSE")] == (True, "MET", "SEQRES")
    d = _decide(_mse_file(tmp_path, "seqres_met.pdb"))
    assert d[("A", 148, "MSE")] == (False, "", "not in SEQRES")


def test_peptide_bond_decides_without_records(tmp_path):
    d = _decide(_mse_file(tmp_path, "coordinates.pdb", header="none"))
    assert d[("A", 148, "MSE")] == (True, "MET", "peptide bond")
    assert d[("B", 1, "GLC")][0] is False


def test_peptide_bond_tolerance(tmp_path):
    """Moved 2 A away from its neighbours, the residue is bonded to none."""
    path = _mse_file(tmp_path, "coordinates.pdb", header="none")
    s = bff.labelizer_read_structure(path, False)
    i = [k for k, r in enumerate(s.residues) if r.comp_id == "MSE"][0]
    xyz = np.reshape(np.array(s.xyz), (-1, 3))
    xyz[list(s.residues[i].atoms)] += [2.0, 0.0, 0.0]
    s.xyz = [float(v) for v in xyz.ravel()]
    p = bff.labelizer_polymer_residues(s, [i], "")[0]
    assert not p.polymer and p.rule == "not in peptide bond"
    assert bff.labelizer_polymer_residues(s, [i], "", 2.5)[0].polymer


def test_several_parents_leave_the_parent_open(tmp_path):
    """As 1EMA's chromophore CRO 66, three MODRES lines (GLY, TYR, GLY)."""
    path = _mse_file(tmp_path, "cro.pdb")
    lines = ["MODRES 1ANF MSE A  148  GLY\n", "MODRES 1ANF MSE A  148  TYR\n",
             "MODRES 1ANF MSE A  148  GLY\n"]
    (tmp_path / "cro.pdb").write_text("".join(lines) + open(path).read())
    d = _decide(path)
    assert d[("A", 148, "MSE")] == (True, "", "MODRES (parents GLY TYR)")


def test_mmcif_records(tmp_path):
    """mmCIF: pdbx_struct_mod_residue by author numbering, entity_poly_seq
    for the chains entity_poly.pdbx_strand_id names."""
    coords = _mse_file(tmp_path, "coordinates.pdb", header="none")
    s = bff.labelizer_read_structure(coords, False)
    s.residues = [r for r in s.residues if not bff.labelizer_is_water(r.comp_id)]
    candidates = [i for i, r in enumerate(s.residues) if r.comp_id in ("MSE", "GLC")]
    cif = tmp_path / "x.cif"
    cif.write_text(
        "data_X\n"
        "loop_\n_entity_poly.entity_id\n_entity_poly.pdbx_strand_id\n1 A\n2 C\n"
        "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
        "1 1 LYS\n1 2 MSE\n2 1 GLC\n"
        "loop_\n_pdbx_struct_mod_residue.id\n_pdbx_struct_mod_residue.auth_asym_id\n"
        "_pdbx_struct_mod_residue.auth_seq_id\n_pdbx_struct_mod_residue.PDB_ins_code\n"
        "_pdbx_struct_mod_residue.auth_comp_id\n_pdbx_struct_mod_residue.parent_comp_id\n"
        "1 A 148 ? MSE MET\n")
    out = bff.labelizer_polymer_residues(s, candidates, str(cif))
    d = {(p.chain, p.comp_id): (p.polymer, p.parent_comp_id, p.rule) for p in out}
    assert d[("A", "MSE")] == (True, "MET", "pdbx_struct_mod_residue")
    assert d[("B", "GLC")] == (False, "", "not in peptide bond")
    cif.write_text(cif.read_text().replace("1 A 148 ? MSE MET\n", "1 Z 1 ? MSE MET\n"))
    out = bff.labelizer_polymer_residues(s, candidates, str(cif))
    d = {(p.chain, p.comp_id): (p.polymer, p.parent_comp_id, p.rule) for p in out}
    assert d[("A", "MSE")] == (True, "MET", "entity_poly_seq")


def test_candidate_out_of_range():
    s = bff.labelizer_read_structure(MBP)
    with pytest.raises(Exception):
        bff.labelizer_polymer_residues(s, [len(s.residues)], "")


# -- the me term's surface without waters ------------------------------------

@pytest.fixture(scope="module")
def mbp():
    return bff.labelizer_read_structure(MBP)


def test_ses_depth_without_the_waters(mbp):
    """1anf: maltose and 104 waters. Leaving the waters out is the surface of
    the residues and the maltose alone."""
    everything = np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, True, True))
    no_waters = np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, True, False))
    s = bff.labelizer_read_structure(MBP)
    keep = [i for i, c in enumerate(s.environment_comp_id) if not bff.labelizer_is_water(c)]
    xyz = np.reshape(s.environment_xyz, (-1, 3))
    s.environment_xyz = [float(v) for v in xyz[keep].ravel()]
    s.environment_radius = [s.environment_radius[i] for i in keep]
    s.environment_comp_id = [s.environment_comp_id[i] for i in keep]
    glc_only = np.asarray(bff.labelizer_ses_depth(s, 1.5, 590, True, True))
    assert np.array_equal(no_waters, glc_only)
    assert not np.array_equal(no_waters, everything)
    # without the environment the flag does nothing
    assert np.array_equal(np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, False, False)),
                          np.asarray(bff.labelizer_ses_depth(mbp, 1.5, 590, False, True)))


def test_exclusion_waters_option(mbp):
    o = bff.LabelizerOptions()
    assert o.exclusion_waters is True        # default: as before
    o.depth = bff.LABELIZER_DEPTH_SES
    o.probe_radius = 1.5
    o.exclusion_distance = 7.0
    o.exclusion_exposure = 0.35
    model = [bff.LabelizerParameter("se", "N_SE11_MEAN_SURFACE_DIST", 1),
             bff.LabelizerParameter("me", "", 1)]

    def me(options):
        rows = bff.labelizer_parameter_scores(mbp, model, options, {}, "")
        return [r.value for r in rows if r.score_type == bff.labelizer_score_type("me")
                and r.status == "scored"]

    with_waters = me(o)
    o.exclusion_waters = False
    without = me(o)
    assert len(with_waters) == len(without) == len(mbp.residues)
    # the se term is unchanged by the flag
    rows_a = bff.labelizer_parameter_scores(mbp, model[:1], o, {}, "")
    o.exclusion_waters = True
    rows_b = bff.labelizer_parameter_scores(mbp, model[:1], o, {}, "")
    assert [r.value for r in rows_a] == [r.value for r in rows_b]
