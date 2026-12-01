/*
 * LabelLib's interface, name for name (PRD-137 step 6d).
 *
 * LabelLib (https://github.com/Fluorescence-Tools/LabelLib) is the small
 * library that computes an accessible volume and the observables read off
 * one. bff computes the same volumes -- and the rest of the fluorescence
 * stack besides -- so a caller should not have to install both, nor rewrite
 * a working script to move over. `IMP.bff.labellib` is therefore LabelLib's
 * API exactly: the same seven functions, the same argument order, the same
 * array conventions ((4, N) or (N, 4) atoms, (3,) source), and a `Grid3D`
 * with LabelLib's `shape`, `originXYZ`, `discStep`, `grid` (flat, x fastest)
 * and `points()` ((4, n): x, y, z, weight).
 *
 *     import LabelLib as ll        ->    from IMP.bff import labellib as ll
 *
 * The numbers are LabelLib's, cell for cell: since PRD-158 (2026-12-01) this
 * is IMP.bff's LabelLib mode, a port of LabelLib's algorithm in the core
 * (`internal/AVLatticeKernel.h`, `get_av_grid` & co. in
 * ProbeAccessibleVolumeBuilder.h) -- one grid centred on the anchor, no path
 * map, no occupancy raster -- at least as fast as LabelLib itself. IMP.bff does
 * not depend on LabelLib. `IMP.bff.get_av` stays the grid-aligned door.
 */
%pythoncode %{
import sys as _ll_sys
import types as _ll_types

_labellib = _ll_types.ModuleType(
    __name__ + ".labellib",
    """LabelLib's API, computed by bff.

Drop-in for `import LabelLib`: same names, same signatures, same array
conventions, and LabelLib's volumes cell for cell -- IMP.bff's own port of
LabelLib's algorithm (internal/AVLatticeKernel.h, PRD-158); IMP.bff does not
depend on LabelLib.
""")


def _ll_atoms(atoms_xyzr):
    """LabelLib takes (4, N) and its `_arr` twins take (N, 4) too. bff's
    get_av wants (N, 4), so this settles the orientation once. A (4, 4) is
    read as (4, N), which is LabelLib's own reading."""
    import numpy as np
    a = np.ascontiguousarray(atoms_xyzr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("atomsXyzr must be 2-dimensional, (4, N) or (N, 4)")
    if a.shape[0] == 4:
        return np.ascontiguousarray(a.T)
    if a.shape[1] == 4:
        return a
    raise ValueError("atomsXyzr must be (4, N) or (N, 4), got %r" % (a.shape,))


def _ll_vec3(v, name):
    import numpy as np
    a = np.asarray(v, dtype=np.float64).ravel()
    if a.size != 3:
        raise ValueError("%s must have three components" % name)
    return [float(a[0]), float(a[1]), float(a[2])]


class Grid3D(object):
    """LabelLib's Grid3D: a scalar cube with an origin and a spacing.

    Backed by IMP.bff's `AVGrid` (C++). `grid` is flat with **x
    fastest** (LabelLib's order, numpy's "F"), so
    `numpy.array(g.grid).reshape(g.shape, order="F")` indexes as [ix, iy, iz];
    it can be assigned, as LabelLib's can.
    """

    def __init__(self, shape, originXYZ, discStep, grid=None, _grid=None):
        if _grid is None:
            _grid = AVGrid([int(s) for s in shape],
                                 [float(o) for o in originXYZ], float(discStep))
            if grid is not None:
                _grid.set_grid([float(v) for v in grid])
        self._g = _grid

    @property
    def shape(self):
        return list(self._g.get_shape())

    @property
    def originXYZ(self):
        return list(self._g.get_origin())

    @property
    def discStep(self):
        return self._g.get_disc_step()

    @property
    def grid(self):
        return self._g.get_grid()

    @grid.setter
    def grid(self, values):
        import numpy as np
        self._g.set_grid([float(v) for v in np.asarray(values, dtype=np.float64).ravel()])

    def grid_arr(self):
        """The cube as a numpy array (LabelLib 1!1.1's `grid_arr`)."""
        return self._g.get_grid()

    def points(self):
        """The occupied voxels as (4, n): x, y, z, weight."""
        return self._g.get_points()

    def __repr__(self):
        return "Grid3D(shape=%r, originXYZ=%r, discStep=%r)" % (
            self.shape, self.originXYZ, self.discStep)


def _ll_wrap(g):
    return Grid3D(None, None, None, _grid=g)


def dyeDensityAV1(atomsXyzr, sourceXyz, linkerLength, linkerDiameter,
                  dyeRadius, discStep, sourceClearRadius=0.0):
    """Accessible volume of a spherical probe (LabelLib's AV1)."""
    return _ll_wrap(get_av_grid(
        _ll_atoms(atomsXyzr), _ll_vec3(sourceXyz, "sourceXyz"),
        float(linkerLength), float(linkerDiameter), [float(dyeRadius)],
        float(discStep), float(sourceClearRadius)))


def dyeDensityAV3(atomsXyzr, sourceXyz, linkerLength, linkerDiameter,
                  dyeRadii, discStep, sourceClearRadius=0.0):
    """Accessible volume of a three-radius probe (LabelLib's AV3)."""
    import numpy as np
    r = np.asarray(dyeRadii, dtype=np.float64).ravel()
    if r.size != 3:
        raise ValueError("dyeRadii must have three components")
    return _ll_wrap(get_av_grid(
        _ll_atoms(atomsXyzr), _ll_vec3(sourceXyz, "sourceXyz"),
        float(linkerLength), float(linkerDiameter), [float(v) for v in r],
        float(discStep), float(sourceClearRadius)))


def minLinkerLength(atomsXyzr, sourceXyz, linkerLength, linkerDiameter,
                    dyeRadius, discStep, sourceClearRadius=0.0):
    """The shortest obstacle-free linker path to every voxel; unreachable
    voxels are negative."""
    return _ll_wrap(get_av_grid_path_lengths(
        _ll_atoms(atomsXyzr), _ll_vec3(sourceXyz, "sourceXyz"),
        float(linkerLength), float(linkerDiameter), float(dyeRadius),
        float(discStep), float(sourceClearRadius)))


def addWeights(grid, xyzRQ):
    """Add a local weight Q to every occupied voxel within R of (x, y, z).

    `xyzRQ` is (5, N) or (N, 5): x, y, z, radius, weight."""
    import numpy as np
    a = np.ascontiguousarray(xyzRQ, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("xyzRQ must be 2-dimensional, (5, N) or (N, 5)")
    if a.shape[0] == 5:
        a = np.ascontiguousarray(a.T)
    elif a.shape[1] != 5:
        raise ValueError("xyzRQ must be (5, N) or (N, 5), got %r" % (a.shape,))
    return _ll_wrap(add_av_grid_weights(grid._g, a))


def meanDistance(g1, g2, nsamples=100000):
    """The mean distance between two clouds."""
    return get_av_grid_mean_distance(g1._g, g2._g, int(nsamples))


def meanEfficiency(g1, g2, R0, nsamples=100000):
    """The mean FRET efficiency between two clouds."""
    return get_av_grid_mean_efficiency(g1._g, g2._g, float(R0), int(nsamples))


def sampleDistanceDistInv(g1, g2, nsamples=1000000):
    """Distance samples drawn from the two clouds."""
    return get_av_grid_distance_samples(g1._g, g2._g, int(nsamples))


# LabelLib's `_arr` twins take the same arrays either way round, which the
# functions above already do; the names exist so that a script written
# against either spelling runs unchanged.
dyeDensityAV1_arr = dyeDensityAV1
dyeDensityAV3_arr = dyeDensityAV3
minLinkerLength_arr = minLinkerLength
addWeights_arr = addWeights
meanDistance_arr = meanDistance
meanEfficiency_arr = meanEfficiency
sampleDistanceDistInv_arr = sampleDistanceDistInv

for _n in ("Grid3D", "dyeDensityAV1", "dyeDensityAV3", "minLinkerLength",
           "addWeights", "meanDistance", "meanEfficiency",
           "sampleDistanceDistInv", "dyeDensityAV1_arr", "dyeDensityAV3_arr",
           "minLinkerLength_arr", "addWeights_arr", "meanDistance_arr",
           "meanEfficiency_arr", "sampleDistanceDistInv_arr"):
    setattr(_labellib, _n, locals()[_n])
del _n

labellib = _labellib
_ll_sys.modules[__name__ + ".labellib"] = _labellib
%}
