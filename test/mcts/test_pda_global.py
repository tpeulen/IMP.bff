"""`pda_global`: structural states shared over constructs and conditions.

Synthetic two-colour PDA data: two labelling constructs (each sees its own
distance per state) in two conditions (each holds its own state populations,
the same for every construct), made from two states by drawing windows --
a photon number from P(N), a state by the condition's populations, a distance
from that state's Gaussian, a binomial green/red split. The search over the
global family has to say "two states", and the fit recover the distances
of every construct and the populations of every condition.
"""

import numpy as np
import pytest

import IMP.bff as bff

tttrlib = pytest.importorskip("tttrlib")

pytestmark = pytest.mark.skipif(
    not bff.PDAHistogram.get_available(), reason="bff is not linked with TTTRLib")

R0 = 52.0
N_MAX = 60
TRUE_R = {0: (42.0, 62.0), 1: (58.0, 38.0)}  # construct -> state distances
TRUE_SIGMA = 4.0
TRUE_X = {0: (0.7, 0.3), 1: (0.25, 0.75)}  # condition -> state populations


def _simulate(construct, condition, windows, rng):
    n = rng.normal(32.0, 9.0, windows).round().astype(int)
    n = n[(n >= 5) & (n <= N_MAX)]
    state = rng.random(n.size) < TRUE_X[condition][1]
    mean = np.where(state, TRUE_R[construct][1], TRUE_R[construct][0])
    r = rng.normal(mean, TRUE_SIGMA)
    green_p = 1.0 - 1.0 / (1.0 + (np.abs(r) / R0) ** 6)
    green = rng.binomial(n, green_p)
    s1s2 = np.zeros((N_MAX + 1, N_MAX + 1))
    np.add.at(s1s2, (green, n - green), 1.0)
    p_n = np.bincount(n, minlength=N_MAX + 1)[: N_MAX + 1].astype(float)
    return s1s2, p_n / p_n.sum()


def _datasets(windows=20000, seed=11):
    rng = np.random.default_rng(seed)
    pda = tttrlib.Pda(hist2d_nmax=N_MAX, hist2d_nmin=5)
    pda.histogram_function = lambda ch1, ch2: ch1 / max(1, ch1 + ch2)
    out = {}
    for c in (0, 1):
        for k in (0, 1):
            s1s2, p_n = _simulate(c, k, windows, rng)
            x, y = pda.get_1dhistogram(s1s2=s1s2.ravel(), x_min=0.0, x_max=1.0, n_bins=81,
                                       log_x=False, n_min=10)
            hist = bff.FitDataset()
            hist.set_values_array(np.ascontiguousarray(np.asarray(y, dtype=float)))
            hist.set_coordinate_array(0, "x", np.ascontiguousarray(np.asarray(x, dtype=float)))
            pn = bff.FitDataset()
            pn.set_values_array(np.ascontiguousarray(p_n))
            out[f"pda_{c}_{k}"] = hist
            out[f"pn_{c}_{k}"] = pn
    return out


def _spec(datasets, max_states=3):
    spec = bff.ModelSearchSpec.from_name("pda_global")
    spec.set_scalar("n_constructs", 2)
    spec.set_scalar("n_conditions", 2)
    spec.set_scalar("max_states", max_states)
    for slot, dataset in datasets.items():
        spec.set_dataset(slot, dataset)
    spec.set_parameter_value("forster_radius", R0, False)
    for c in (0, 1):
        for k in (0, 1):
            spec.set_parameter_value(f"x_donly.{c}.{k}", 0.0, False)
    return spec


def test_the_family_repeats_its_measurements_over_the_counts():
    spec = bff.ModelSearchSpec.from_name("pda_global")
    assert set(spec.get_dataset_names()) == {"pda_0_0", "pn_0_0"}
    spec.set_scalar("n_constructs", 2)
    spec.set_scalar("n_conditions", 3)
    ids = set(spec.get_parameter_ids())
    assert {"R.1.0", "sigma.1", "x.2.3", "gR.1.2", "x_donly.0.2"} <= ids
    assert "R.2.0" not in ids and "x.3.0" not in ids


def test_an_unmeasured_combination_drops_out():
    datasets = _datasets(windows=3000)
    del datasets["pda_1_1"], datasets["pn_1_1"]
    model = _spec(datasets).get_model()
    model.select_structure("pda_global.states.2")
    residual = np.asarray(model.get_active_residual())
    # Three histograms of 81 bins, and a finite misfit.
    assert residual.size == 3 * 81
    assert np.all(np.isfinite(residual))


def test_the_search_finds_two_states_and_their_global_parameters():
    # States are unlabelled, and construct 1's distances run opposite to
    # construct 0's: from one start shared by every construct a local fit
    # pairs them the wrong way round and no population can then fit both.
    # Starting distances per construct -- a structure prediction, single-
    # dataset fits -- are what tells the global model which state is which.
    spec = _spec(_datasets())
    for c, starts in {0: (45.0, 60.0, 70.0), 1: (60.0, 40.0, 50.0)}.items():
        for s, value in enumerate(starts):
            spec.set_parameter_value(f"R.{c}.{s}", value, True)
    problem = spec.build()
    search = bff.ModelSearch(problem)
    config = bff.ModelSearchConfig()
    config.set_number_of_simulations(20)
    config.set_dirichlet_fraction(0.0)
    config.set_seed(3)
    search.set_config(config)
    result = search.run()
    best = result.get_best_state()
    assert best.get_structure_key() == "pda_global.states.2"
    problem.activate_state(best)
    value = lambda canonical: problem.get_parameter(canonical).value  # noqa: E731
    # States are unlabelled: order them by construct 0's distance.
    order = np.argsort([value("R.0.0"), value("R.0.1")])
    truth_order = np.argsort(TRUE_R[0])
    for c in (0, 1):
        fitted = np.asarray([value(f"R.{c}.{s}") for s in range(2)])[order]
        np.testing.assert_allclose(fitted, np.asarray(TRUE_R[c])[truth_order], atol=1.5)
    for k in (0, 1):
        x = np.abs([value(f"x.{k}.{s}") for s in range(2)])
        x = (x / x.sum())[order]
        np.testing.assert_allclose(x, np.asarray(TRUE_X[k])[truth_order], atol=0.04)
