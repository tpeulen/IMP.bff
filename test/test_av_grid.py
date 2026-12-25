"""The anchor-centred accessible volume (PRD-158): `AVGrid`, `get_av_grid` & co.

One grid centred on the anchor, one linker path search, one dye exclusion --
the lean single-volume mode next to the grid-aligned `get_av`. Checked here:
the grid's layout (flat, x fastest; `get_points()` is the occupied cells as
(4, n)), the physics (the cloud clears the obstacles, unreachable cells are
negative, the volume lies within the linker length), the observables, and --
wherever the external reference implementation of the same algorithm is
importable -- that the grids are identical to it cell for cell.
"""

import unittest

import numpy as np

import IMP.bff

try:  # the external reference of the algorithm, if installed
    import LabelLib as _reference
except ImportError:
    _reference = None

# five atoms (N, 4): x, y, z, radius
ATOMS = np.array([[0.0, 0.0, 0.0, 1.5],
                  [5.0, 0.0, 0.0, 1.5],
                  [0.0, 5.0, 0.0, 1.5],
                  [-4.0, -3.0, 2.0, 1.7],
                  [2.0, -6.0, 1.0, 1.6]])
SOURCE = [0.0, 0.0, 3.0]
FAR_SOURCE = [12.0, 0.0, 3.0]
L, W, R, STEP = 10.0, 2.0, 3.5, 1.0


def av(source=SOURCE, radii=(R,), clearance=0.0):
    return IMP.bff.get_av_grid(ATOMS, source, L, W, list(radii), STEP, clearance)


class TestTheGrid(unittest.TestCase):

    def setUp(self):
        self.g = av()

    def test_shape_origin_step(self):
        self.assertEqual(len(self.g.get_shape()), 3)
        self.assertEqual(len(self.g.get_origin()), 3)
        self.assertEqual(self.g.get_disc_step(), STEP)
        sh = self.g.get_shape()
        self.assertEqual(len(self.g.get_grid()), sh[0] * sh[1] * sh[2])

    def test_points_are_four_by_n_and_agree_with_the_grid(self):
        p = self.g.get_points()
        self.assertEqual(p.shape[0], 4)
        self.assertGreater(p.shape[1], 0)
        # x fastest: rebuilding the coordinates from the cube reproduces them
        cube = np.asarray(self.g.get_grid()).reshape(self.g.get_shape(), order="F")
        idx = np.argwhere(cube > 0)
        xyz = np.asarray(self.g.get_origin()) + idx * self.g.get_disc_step()
        self.assertEqual(sorted(map(tuple, np.round(xyz, 4))),
                         sorted(map(tuple, np.round(p[:3].T, 4))))

    def test_the_cloud_clears_the_obstacles(self):
        p = self.g.get_points()[:3].T
        for x, y, z, r in ATOMS:
            d = np.linalg.norm(p - np.array([x, y, z]), axis=1)
            self.assertGreater(d.min(), r, "a point sits inside an atom")

    def test_a_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            IMP.bff.get_av_grid(np.zeros((5, 7)), SOURCE, L, W, [R], STEP)
        with self.assertRaises(ValueError):
            av(radii=(3.5, 4.0))

    def test_av3_takes_three_radii(self):
        g = av(radii=(3.5, 4.0, 2.0))
        self.assertGreater((np.asarray(g.get_grid()) > 0).sum(), 0)

    def test_the_clearance_frees_a_buried_anchor(self):
        # an anchor between atoms 1.6 A away: walled in without, open with
        cage = np.array([[1.6, 0, 0, 1.7], [-1.6, 0, 0, 1.7], [0, 1.6, 0, 1.7],
                         [0, -1.6, 0, 1.7], [0, 0, -1.6, 1.7]])
        shut = IMP.bff.get_av_grid(cage, [0, 0, 0], 20.0, 4.5, [3.5], 0.9)
        open_ = IMP.bff.get_av_grid(cage, [0, 0, 0], 20.0, 4.5, [3.5], 0.9, 4.95)
        self.assertEqual((np.asarray(shut.get_grid()) > 0).sum(), 0)
        self.assertGreater((np.asarray(open_.get_grid()) > 0).sum(), 1000)


class TestThePathLengths(unittest.TestCase):

    def test_reaches_and_refuses(self):
        g = av()
        m = IMP.bff.get_av_grid_path_lengths(ATOMS, SOURCE, L, W, R, STEP)
        v = np.asarray(m.get_grid())
        self.assertEqual(list(m.get_shape()), list(g.get_shape()))
        self.assertGreater((v > 0).sum(), 0)
        self.assertGreater((v < 0).sum(), 0, "unreachable cells are negative")
        cube_av = np.asarray(g.get_grid()).reshape(g.get_shape(), order="F")
        cube_ml = v.reshape(m.get_shape(), order="F")
        # every cell of the volume is reached, within the linker length; a cell
        # off the volume may carry a longer detour
        self.assertTrue((cube_ml[cube_av > 0] >= 0).all())
        self.assertLessEqual(cube_ml[cube_av > 0].max(), L)


class TestTheObservables(unittest.TestCase):

    def setUp(self):
        self.g1, self.g2 = av(), av(FAR_SOURCE)

    def test_mean_distance_is_between_the_extremes(self):
        d = IMP.bff.get_av_grid_mean_distance(self.g1, self.g2, 200000)
        p1, p2 = self.g1.get_points()[:3].T, self.g2.get_points()[:3].T
        alld = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2)
        self.assertGreater(d, alld.min())
        self.assertLess(d, alld.max())

    def test_efficiency_falls_with_the_forster_radius(self):
        e_near = IMP.bff.get_av_grid_mean_efficiency(self.g1, self.g2, 60.0)
        e_far = IMP.bff.get_av_grid_mean_efficiency(self.g1, self.g2, 20.0)
        self.assertGreater(e_near, e_far)
        for e in (e_near, e_far):
            self.assertGreaterEqual(e, 0.0)
            self.assertLessEqual(e, 1.0)

    def test_samples_are_distances(self):
        s = np.asarray(IMP.bff.get_av_grid_distance_samples(self.g1, self.g2, 5000))
        self.assertEqual(s.shape, (5000,))
        self.assertGreaterEqual(s.min(), 0.0)
        self.assertGreater(s.max(), 0.0)

    def test_an_empty_volume_has_no_distance(self):
        # the anchor lies on an atom, so no cell of the grid can be reached
        empty = av(source=list(ATOMS[0, :3]))
        self.assertEqual(empty.get_points().shape[1], 0)
        for pair in ((empty, self.g2), (self.g1, empty), (empty, empty)):
            self.assertTrue(np.isnan(IMP.bff.get_av_grid_mean_distance(*pair, 100)))
            self.assertTrue(np.isnan(IMP.bff.get_av_grid_mean_efficiency(*pair, 50.0, 100)))
            samples = np.asarray(IMP.bff.get_av_grid_distance_samples(*pair, 100))
            self.assertEqual(samples.size, 0)

    def test_add_weights_raises_the_weights_it_covers(self):
        before = np.asarray(self.g1.get_grid())
        after = np.asarray(IMP.bff.add_av_grid_weights(
            self.g1, np.array([[0.0, -5.0, -5.0, 6.0, 2.0]])).get_grid())
        changed = after != before
        self.assertGreater(changed.sum(), 0)
        np.testing.assert_allclose(after[changed] - before[changed], 2.0)
        self.assertTrue((before[changed] > 0).all())


@unittest.skipIf(_reference is None, "the external reference is not installed here")
class TestAgainstTheReference(unittest.TestCase):
    """Cell for cell against the external implementation of the algorithm."""

    def test_the_grids_are_identical(self):
        a = np.ascontiguousarray(ATOMS.T, dtype=np.float32)
        for src in (SOURCE, FAR_SOURCE):
            s = np.asarray(src, dtype=np.float32)
            for ours, theirs in (
                    (av(src), _reference.dyeDensityAV1(a, s, L, W, R, STEP)),
                    (av(src, (3.5, 4.0, 2.0)),
                     _reference.dyeDensityAV3(a, s, L, W, [3.5, 4.0, 2.0], STEP)),
                    (IMP.bff.get_av_grid_path_lengths(ATOMS, src, L, W, R, STEP),
                     _reference.minLinkerLength(a, s, L, W, R, STEP))):
                self.assertEqual(list(ours.get_shape()), list(theirs.shape))
                np.testing.assert_array_equal(
                    np.asarray(ours.get_grid(), dtype=np.float32),
                    np.asarray(theirs.grid, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
