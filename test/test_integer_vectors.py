"""Vectors of numbers crossing into and out of C++, the same in both builds.

The build without IMP refused a numpy array where C++ takes a
`std::vector<int>`: the conversion for arrays was declared before the vector
was instantiated, which replaced it. And a returned `IMP::Ints` or `IMP::Floats`
was a tuple there, a numpy array with IMP; an array indexed by a tuple is not indexed by
its rows.
"""

import numpy as np
import pytest

import IMP.bff

N = 7


def _walk(density):
    walk = IMP.bff.simulate_probe_diffusion(density, [], 0.5, 1.0, 0.01, 4.0, [], 3)
    return np.asarray(walk.get_xyz(), dtype=float)


@pytest.fixture(scope="module")
def reference():
    return _walk([1] * N ** 3)


@pytest.mark.parametrize("make", [
    tuple,
    lambda x: np.array(x, dtype=np.int32),
    lambda x: np.array(x, dtype=np.int64),
    lambda x: np.array(x, dtype=np.uint8),
    lambda x: np.array(x, dtype=np.float32),
    lambda x: np.array(x, dtype=np.int32).reshape(N, N, N),
    lambda x: np.repeat(np.array(x, dtype=np.int32), 2)[::2],
], ids=["tuple", "int32", "int64", "uint8", "float32", "grid", "strided"])
def test_a_grid_of_integers_goes_in_as_a_list_does(reference, make):
    np.testing.assert_array_equal(_walk(make([1] * N ** 3)), reference)


def test_what_is_not_numbers_is_refused():
    with pytest.raises((TypeError, ValueError)):
        _walk("density")


def test_ints_and_floats_come_back_as_arrays(tmp_path):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 8)).astype(np.float32)
    np.save(tmp_path / "v.npy", vectors)
    out = str(tmp_path / "index.pto")
    IMP.bff.create_embedding_index([str(tmp_path / "v.npy")], out, "", 4, 300, 3)
    index, query = IMP.bff.EmbeddingIndex(out), [float(x) for x in vectors[0]]
    rows, scores = index.get_nearest(query, 5), index.get_nearest_scores(query, 5)
    assert isinstance(rows, np.ndarray) and rows.dtype == np.int32
    assert isinstance(scores, np.ndarray) and scores.dtype == np.float64
    assert rows.shape == scores.shape == (5,)
    assert vectors[rows].shape == (5, 8)
