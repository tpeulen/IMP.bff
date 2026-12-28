"""An autoscaled decay is scaled over the fit range.

Counts outside it -- an afterpulse, channels the electronics cut off -- are not
fitted and must not move the amplitude of the model.
"""

import pathlib
import sys

import numpy as np
import pytest

import IMP.bff as bff

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import _fixtures  # noqa: E402
import test_measurement_time as decays  # noqa: E402

START, STOP = 20, 190
CHANNELS = {"smfret_mfd": ("decay_dd", "decay_da", "decay_aa"),
            "pie_alex": ("prompt_dd", "prompt_da", "delayed_aa")}
AUTOSCALED = [name for name, d in decays._documents() if "autoscale" in d.get("optional_scalars", {})]


def _curve(monkeypatch, family, counts, mask=None, **fit_range):
    x, irf, _ = decays._data()
    monkeypatch.setattr(decays, "_data", lambda: (x, irf, counts))
    curve = decays._curve(family, mask=mask, autoscale=1, **fit_range)
    monkeypatch.undo()
    return curve


def test_the_families_that_autoscale():
    assert len(AUTOSCALED) == 12


@pytest.mark.parametrize("family", AUTOSCALED)
def test_counts_outside_the_fit_range_do_not_move_the_scale(monkeypatch, family):
    counts = decays._data()[2]
    fitted = {"fit_start": START, "fit_stop": STOP}
    expected = _curve(monkeypatch, family, counts, **fitted)
    assert expected.max() > 0.0
    for value in (0.0, 50000.0):
        wrong = counts.copy()
        wrong[STOP:] = value
        np.testing.assert_array_equal(_curve(monkeypatch, family, wrong, **fitted), expected)
    # ... and those inside do.
    inside = counts.copy()
    inside[START:STOP] *= 2.0
    assert _curve(monkeypatch, family, inside, **fitted).sum() > 1.5 * expected.sum()


@pytest.mark.parametrize("family", AUTOSCALED)
def test_masked_counts_do_not_move_the_scale(monkeypatch, family):
    """The mask of the data is the fit range, with holes where a user cut some."""
    counts = decays._data()[2]
    mask = np.zeros(counts.size)
    mask[START:STOP] = 1.0
    mask[60:70] = 0.0
    expected = _curve(monkeypatch, family, counts, mask)
    wrong = np.where(mask > 0.0, counts, 50000.0)
    np.testing.assert_array_equal(_curve(monkeypatch, family, wrong, mask), expected)
    assert not np.array_equal(_curve(monkeypatch, family, wrong), expected)


@pytest.mark.parametrize("game", ["smfret_mfd", "pie_alex"])
def test_the_burst_models_scale_over_the_mask(game):
    """Their decays always autoscale and have no scalar for the fit range."""
    def curves(spoiled):
        channels, response, dt, period = _fixtures._fret_channels(*CHANNELS[game])
        spec = bff.ModelSearchSpec.from_name(game)
        for name, data in channels.items():
            values = np.array(data.get_values(), dtype=float)
            mask = np.ones(values.size)
            mask[150:] = 0.0
            if spoiled:
                values[150:] = 50000.0
            data.set_values_array(np.ascontiguousarray(values))
            data.set_mask_array(np.ascontiguousarray(mask))
            spec.set_dataset(name, data)
        spec.set_dataset("response", response)
        spec.set_scalar("dt", dt)
        spec.set_scalar("period", period)
        problem = spec.build()
        key = problem.get_structure_keys()[0]
        return np.concatenate([np.array(problem.get_structure_output(key, f"{key}.{node}"))
                               for node in ("dd", "da", "aa")])

    np.testing.assert_array_equal(curves(True), curves(False))
