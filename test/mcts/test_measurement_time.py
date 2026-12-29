"""One measurement time for a decay: the scalar ``t_decay`` of a description.

The time a decay was measured for scales the measured background *and* gives
the number of excitation pulses in the Coates pile-up correction. The
descriptions used to carry it twice, ``t_decay`` for the one and
``measurement_time`` for the other. An application that set the time it knew
corrected pile-up for one second, whatever the measurement took.
"""

import contextlib
import json
import pathlib
import sys

import numpy as np
import pytest

import IMP.bff as bff

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import test_lifetime_mixture  # noqa: E402

N, DT, PERIOD = 256, 0.05, 12.8
PHOTONS, DEAD_TIME = 353000, 85.0
FOLDER = pathlib.Path(bff.get_data_path("model_search/index.json")).parent


def _documents():
    for path in sorted(FOLDER.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(document, dict):
            yield path.stem, document


WITH_PILE_UP = [name for name, d in _documents() if "pile_up" in d.get("optional_scalars", {})]


def _data():
    """A decay of 353 000 counts and its response."""
    x = np.arange(N) * DT
    irf = np.exp(-0.5 * ((x - 0.8) / 0.08) ** 2)
    decay = np.convolve(np.exp(-x / 2.5), irf / irf.sum())[:N]
    return x, irf, np.round(decay * PHOTONS / decay.sum())


@contextlib.contextmanager
def _model(family, mask=None, **scalars):
    """The model of *family* at its start values, without a constant background."""
    x, irf, y = _data()
    data = bff.FitDataset()
    data.set_values_array(np.ascontiguousarray(y))
    data.set_coordinate_array(0, "x", np.ascontiguousarray(x))
    data.set_noise_family(bff.FIT_NOISE_FAMILY_POISSON)
    if mask is not None:
        data.set_mask_array(np.ascontiguousarray(mask))
    response = bff.FitDataset()
    response.set_values_array(np.ascontiguousarray(irf))
    spec = bff.ModelSearchSpec.from_name(family)
    source = None  # what a description reads from outside; kept alive to the end
    if family == "equations_convolved":
        spec.set_equations(json.dumps({"one": {
            "equation": "a1*exp(-x/tau1)", "initial": {"a1": 1000.0, "tau1": 2.0}}}))
    else:
        spec.set_scalar("dt", DT)
    if family == "tcspc_mixture":
        source = test_lifetime_mixture._lifetime_model([2.0])
        spec.set_port("lifetime_spectrum.0", source[1].get_output_port("lifetime_spectrum"))
    if family == "tcspc_fret_tabulated":
        axis = np.linspace(20.0, 90.0, 71)
        source = (bff.GraphPort(list(axis)),
                  bff.GraphPort(list(np.exp(-0.5 * ((axis - 50.0) / 6.0) ** 2))))
        spec.set_port("distance_axis", source[0])
        spec.set_port("distance_distribution.0", source[1])
    spec.set_dataset("decay", data)
    spec.set_dataset("response", response)
    spec.set_scalar("period", PERIOD)
    for name, value in scalars.items():
        spec.set_scalar(name, float(value))
    model = spec.get_model()
    port = model.get_parameter("instrument.background")
    port.fixed = False
    port.value = 0.0
    yield model
    del source


def _curve(family, mask=None, **scalars):
    with _model(family, mask, **scalars) as model:
        active = model.get_active_structure()
        return np.array(model.get_structure_output(
            active, model.get_structure_curve_node(active, "decay")), dtype=float)


def _coates(y, seconds):
    """Coates (1968), J. Phys. E 1, 878, eqs. 2 and 4: factors on the model, mean 1.

    ``d_i`` counts in channel i came from ``M_i = M - sum_{j<i} d_j`` pulses
    that had not yet given a photon; without pile-up the channel would hold
    ``-M_i ln(1 - d_i / M_i)``.
    """
    pulses = (seconds - y.sum() * DEAD_TIME * 1e-9) * 1e9 / PERIOD
    free = pulses - (np.cumsum(y) - y)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(y > 0, y / -np.log1p(-y / free), free)
    return factor / factor.mean()


def test_every_description_with_pile_up_is_covered():
    assert len(WITH_PILE_UP) == 12


@pytest.mark.parametrize("name", [n for n, _ in _documents()])
def test_no_description_names_a_second_measurement_time(name):
    assert "measurement_time" not in (FOLDER / f"{name}.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("family", WITH_PILE_UP)
def test_the_measurement_time_sets_the_pile_up_of_the_model(family):
    plain = _curve(family, pile_up=0, t_decay=1.0)
    assert plain.max() > 0.0
    # Without pile-up and without a measured background the time is not used.
    np.testing.assert_array_equal(_curve(family, pile_up=0, t_decay=0.02), plain)

    _, _, y = _data()
    long, short = (_curve(family, pile_up=1, dead_time=DEAD_TIME, t_decay=t) for t in (1.0, 0.05))
    assert np.max(np.abs(short / long - 1.0)[plain > 1e-3 * plain.max()]) > 0.05
    for seconds, curve in ((1.0, long), (0.05, short)):
        np.testing.assert_allclose(curve, plain * _coates(y, seconds), rtol=1e-9,
                                   atol=1e-9 * plain.max())


@pytest.mark.parametrize("family", WITH_PILE_UP)
def test_two_hundredths_of_a_second_differ_from_one_second(family):
    """0.02 s at 78 MHz: 1.4 million live pulses for 353 000 photons (5 ns dead time each)."""
    long, short = (_curve(family, pile_up=1, dead_time=5.0, t_decay=t) for t in (1.0, 0.02))
    assert np.max(np.abs(short - long)) > 0.05 * np.max(long)
