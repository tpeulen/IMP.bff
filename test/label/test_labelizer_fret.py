"""A pair is measured between two clouds, or not at all.

A pair is scored from the two sites' accessible volumes. When one of them
came back empty the screen measured between the two attachment points
instead and ranked that row with the volume rows (flagged since 2026-09 as a
Cbeta row; on BmrA's closed state 1422 of 7750 rows). Since 2026-12-20 a site
with no volume -- no dye fits there -- pairs with nothing.
"""

import os

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")


def _path(name):
    return os.path.join(DATA, name)


def _volume(pdb, chain, seq_id, options):
    """The screen builds every site's volume with `labelizer_site_av`."""
    return bff.labelizer_site_av(pdb, chain, seq_id, options)


def test_a_site_without_a_volume_pairs_with_nothing():
    pdb = _path("1DDB-39.pdb")
    structure = bff.labelizer_read_structure(pdb)

    # A slice of the structure: the screen is quadratic in the site count and
    # this test rebuilds every volume it checks.
    residues = [r for r in structure.residues if 20 <= r.seq_id <= 44]
    scores = {bff.labelizer_residue_key(r.chain, r.seq_id): 2.0 for r in residues}

    options = bff.LabelizerFRETOptions()
    options.probe_model = bff.PROBE_MODEL_ACCESSIBLE_VOLUME
    options.n_refine = 0
    pairs = list(bff.labelizer_fret_pair_scores(pdb, scores, options))
    assert pairs

    has_volume = {}
    for r in residues:
        volume = _volume(pdb, r.chain, r.seq_id, options)
        has_volume[(r.chain, r.seq_id)] = volume.get_n_points() > 0

    # The slice has to contain both kinds of site, or the test proves nothing.
    assert any(has_volume.values()) and not all(has_volume.values())

    paired = set()
    for pair in pairs:
        assert pair.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME
        paired.add((pair.asym_id_1, pair.seq_id_1))
        paired.add((pair.asym_id_2, pair.seq_id_2))
    # every site with a volume pairs with every other, and no other site appears
    with_volume = {k for k, v in has_volume.items() if v}
    assert paired == with_volume
    assert len(pairs) == len(with_volume) * (len(with_volume) - 1) // 2


def test_a_refined_pair_without_a_volume_is_dropped():
    """The alpha cone places a dye at every site; the refinement finds that
    some have no volume. Those top pairs leave the result rather than keep
    their screened distance or fall back to the attachment points."""
    pdb = _path("1DDB-39.pdb")
    structure = bff.labelizer_read_structure(pdb)
    residues = [r for r in structure.residues if 20 <= r.seq_id <= 44]
    scores = {bff.labelizer_residue_key(r.chain, r.seq_id): 2.0 for r in residues}
    options = bff.LabelizerFRETOptions()
    options.n_refine = 0
    screened = list(bff.labelizer_fret_pair_scores(pdb, scores, options))
    options.n_refine = len(screened)          # refine everything
    refined = list(bff.labelizer_fret_pair_scores(pdb, scores, options))

    empty = {(r.chain, r.seq_id) for r in residues
             if _volume(pdb, r.chain, r.seq_id, options)
             .get_n_points() == 0}
    assert empty
    expected = [p for p in screened
                if (p.asym_id_1, p.seq_id_1) not in empty
                and (p.asym_id_2, p.seq_id_2) not in empty]
    assert len(refined) == len(expected) < len(screened)
    assert all(p.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME for p in refined)
