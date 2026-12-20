"""The labelizer FRET path: screen, refine, rank.

A measurement against labelizer's production refinement and an FPS-definition
reference (``okf/validation/labelizer_fret_path.md``) found the defects these
tests guard against:

* the two-state screen never refined, whatever ``n_refine`` said;
"""

import os

import pytest

import IMP.bff as bff

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "input", "labelizer")


def _path(name):
    return os.path.join(DATA, name)


def _coordinate_only_model():
    model = bff.LabelizerParameterList()
    for tag, table in (("se", "N_SE11_MEAN_SURFACE_DIST"),
                       ("cr", "C_CR1_Name"),
                       ("ss", "C_SS1_SS")):
        model.append(bff.LabelizerParameter(tag, table, 1))
    return model


@pytest.fixture(scope="module")
def mbp_scores():
    model = _coordinate_only_model()
    options = bff.LabelizerOptions()
    apo = bff.labelizer_combined_by_key(
        bff.labelizer_score_structure(_path("1OMP.pdb"), model, options, ""))
    holo = bff.labelizer_combined_by_key(
        bff.labelizer_score_structure(_path("1anf.pdb"), model, options, ""))
    return apo, holo


def _fret(n_refine):
    o = bff.LabelizerFRETOptions()
    o.n_refine = n_refine
    o.grid_resolution = 1.0     # coarse: these tests are about bookkeeping
    return o


def test_the_two_state_screen_refines_its_best_pairs(mbp_scores):
    """``n_refine`` rebuilds the best pairs with accessible volumes in both states.

    Before the fix the two-state screen returned the alpha-cone distances for
    every row whatever ``n_refine`` said; only the single-state screen refined.
    """
    apo, holo = mbp_scores
    n = 12
    screened = list(bff.labelizer_pair_scores_two_states(
        _path("1OMP.pdb"), _path("1anf.pdb"), apo, holo, _fret(0)))
    refined = list(bff.labelizer_pair_scores_two_states(
        _path("1OMP.pdb"), _path("1anf.pdb"), apo, holo, _fret(n)))
    assert len(refined) == len(screened)
    assert all(p.probe_model == bff.PROBE_MODEL_ALPHA_CONE for p in screened)

    by_pair = {(p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2): p for p in screened}
    rows = [p for p in refined if p.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME]
    # the top n screened pairs are the ones rebuilt (some may lose their volume)
    assert 0 < len(rows) <= n
    top = {(p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2) for p in screened[:n]}
    for p in rows:
        key = (p.asym_id_1, p.seq_id_1, p.asym_id_2, p.seq_id_2)
        assert key in top
        before = by_pair[key]
        # both conformations are re-measured, and the score follows them
        assert p.distance != before.distance and p.distance_2 != before.distance_2
        assert p.value == pytest.approx(bff.labelizer_pair_score_double(
            p.joined_label_score, p.distance, p.distance_2, 52.0))
    assert all(refined[i].value >= refined[i + 1].value for i in range(len(refined) - 1))


def test_a_refined_structure_paired_with_itself_still_reports_nothing(mbp_scores):
    """Both states of a refined row are measured the same way, so a structure
    paired with itself still scores exactly zero after refinement."""
    _, holo = mbp_scores
    pairs = list(bff.labelizer_pair_scores_two_states(
        _path("1anf.pdb"), _path("1anf.pdb"), holo, holo, _fret(8)))
    refined = [p for p in pairs if p.probe_model == bff.PROBE_MODEL_ACCESSIBLE_VOLUME]
    assert refined
    assert all(p.distance == p.distance_2 for p in refined)
    assert max(p.value for p in pairs) == 0.0
