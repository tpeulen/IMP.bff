"""The GPU backend, where there is one.

`libimp_bff_wgpu` is a plugin: found at import, used if it loads, and silently
absent otherwise. So these tests skip rather than fail where no GPU is
reachable, which is most of CI -- but where one *is* reachable they are the
only thing standing between a wrong kernel and a plausible-looking answer.

The tolerance is not roundoff. The GPU runs the stencil in f32 with f16
weights where that is sound, against the CPU's f64, so the two agree to about
1e-6 on the trace and 3e-6 on the density. See
okf/validation/gpu_diffusion_is_worth_it.md for where those numbers come from
and `use_f16_for` in the plugin for why one flux form gets f16 and the other
does not.
"""

import subprocess
import sys

import numpy as np
import pytest

import IMP.bff

pytestmark = pytest.mark.skipif(
    IMP.bff.get_compute_backend_name() == "cpu",
    reason="no GPU backend loaded (%s)" % (IMP.bff.get_compute_backend_error() or "none found"))


@pytest.fixture(autouse=True, scope="module")
def _diffusion_on_the_gpu():
    """Asked for here, and given back: the import leaves diffusion on the CPU."""
    IMP.bff.enable_gpu(quiet=True)
    yield
    IMP.bff.enable_gpu(quiet=True, diffusion=False)


TRACE_TOL = 5e-6
DENSITY_TOL = 2e-5


def _fields(ng, seed=3):
    rng = np.random.default_rng(seed)
    i = np.arange(ng) - ng // 2
    X, Y, Z = np.meshgrid(i, i, i, indexing="ij")
    inside = (X**2 + Y**2 + Z**2) <= (ng // 2 - 2) ** 2
    cur = (inside / inside.sum()).astype(float)
    d = (0.10 + 0.05 * rng.random((ng, ng, ng))) * inside
    decay = np.exp(-(0.02 + 0.20 * (X**2 + Y**2 + Z**2) / ng**2) * 0.005) * inside + (~inside)
    return [a.ravel().tolist() for a in (cur, d, decay, inside.astype(float))]


def _both(fields, ng, flux, n_steps, n_out):
    """The same call on the GPU and then on the CPU."""
    gpu = IMP.bff.diffusion_propagate(*fields, ng, flux, n_steps, n_out)
    IMP.bff.reset_compute_backend()
    try:
        cpu = IMP.bff.diffusion_propagate(*fields, ng, flux, n_steps, n_out)
    finally:
        IMP.bff.enable_gpu(quiet=True)
    return [np.asarray(x) for x in gpu], [np.asarray(x) for x in cpu]


def test_the_backend_names_the_adapter():
    """A backend that answered must say so, or somebody measures a CPU and
    reports a GPU."""
    name = IMP.bff.get_compute_backend_name()
    assert name.startswith("wgpu:"), name
    assert name.count(":") >= 2, "the name carries backend and adapter: %s" % name


@pytest.mark.parametrize("flux", [IMP.bff.FLUX_SMOLUCHOWSKI, IMP.bff.FLUX_ITO])
def test_it_agrees_with_the_cpu(flux):
    ng = 25
    fields = _fields(ng)
    (fl_g, dn_g), (fl_c, dn_c) = _both(fields, ng, flux, 1000, 100)
    assert len(fl_g) == 11
    assert np.abs(fl_g - fl_c).max() / np.abs(fl_c).max() < TRACE_TOL
    assert np.abs(dn_g - dn_c).max() / np.abs(dn_c).max() < DENSITY_TOL


def test_it_declines_a_grid_too_small_to_be_worth_the_transfer():
    """Below the size where the transfer pays, the backend returns non-zero
    and the CPU runs -- so the answer is the CPU's, bit for bit."""
    ng = 9
    fields = _fields(ng)
    (fl_g, dn_g), (fl_c, dn_c) = _both(fields, ng, IMP.bff.FLUX_SMOLUCHOWSKI, 200, 50)
    np.testing.assert_array_equal(fl_g, fl_c)
    np.testing.assert_array_equal(dn_g, dn_c)


def test_the_cpu_can_be_taken_back_and_returned():
    IMP.bff.reset_compute_backend()
    try:
        assert IMP.bff.get_compute_backend_name() == "cpu"
    finally:
        IMP.bff.enable_gpu(quiet=True)
    assert IMP.bff.get_compute_backend_name().startswith("wgpu:")


def test_diffusion_goes_to_the_gpu_only_when_asked():
    """Whether `wgpu` is installed must not change a solver's numbers."""
    fields, ng = _fields(25), 25
    (fl_g, _), (fl_c, dn_c) = _both(fields, ng, IMP.bff.FLUX_SMOLUCHOWSKI, 1000, 100)
    assert IMP.bff.get_compute_backend_propagation()
    assert (fl_g != fl_c).any()
    IMP.bff.enable_gpu(quiet=True, diffusion=False)       # what the import does
    try:
        assert IMP.bff.get_compute_backend_name() != "cpu"
        assert not IMP.bff.get_compute_backend_propagation()
        fl, dn = IMP.bff.diffusion_propagate(*fields, ng, IMP.bff.FLUX_SMOLUCHOWSKI, 1000, 100)
    finally:
        IMP.bff.enable_gpu(quiet=True)
    np.testing.assert_array_equal(np.asarray(fl), fl_c)
    np.testing.assert_array_equal(np.asarray(dn), dn_c)
    out = subprocess.run([sys.executable, "-c", "import IMP.bff as b; "
                          "print(b.get_compute_backend_propagation())"],
                         capture_output=True, text=True)
    assert out.stdout.split()[-1:] == ["False"], out.stderr


def test_the_density_outside_the_domain_stays_zero():
    """The GPU writes only the active voxels, so anything left outside would
    live for ever -- the CPU sweep clears the whole grid every step."""
    ng = 25
    cur, d, decay, bounds = _fields(ng)
    b = np.asarray(bounds)
    _, dn = IMP.bff.diffusion_propagate(cur, d, decay, bounds, ng,
                                        IMP.bff.FLUX_SMOLUCHOWSKI, 500, 100)
    assert np.abs(np.asarray(dn)[b == 0.0]).max() == 0.0


def test_the_detailed_balance_form_agrees_with_the_cpu():
    """The weight reaches the plugin (ABI 4) and builds the same stencil.

    Through GridDiffusionSolver, the only caller that carries a weight; a
    weight spanning a decade makes the sweep unsymmetric, so the plugin runs
    it in f32 as it does Ito."""
    ng = 25
    cur, d, decay, bounds = (np.asarray(a) for a in _fields(ng))
    rng = np.random.default_rng(4)
    w = 10.0 ** (rng.random(ng ** 3) - 0.5)
    dg, dt = 1.0, 0.01 * 0.25

    def run():
        s = IMP.bff.GridDiffusionSolver(d / dt * dg * dg * 0.25, bounds, cur * w,
                                        -np.log(decay) / dt, dg, dt,
                                        "detailed_balance", True, w)
        r = s.run(1000, 100)
        return np.asarray(r.get_fluorescence()), np.asarray(r.get_density())

    fl_g, dn_g = run()
    IMP.bff.reset_compute_backend()
    try:
        fl_c, dn_c = run()
    finally:
        IMP.bff.enable_gpu(quiet=True)
    assert np.abs(fl_g - fl_c).max() / np.abs(fl_c).max() < TRACE_TOL
    assert np.abs(dn_g - dn_c).max() / np.abs(dn_c).max() < DENSITY_TOL
    # and the weight field stays put on the device too
    p = w * bounds / (w * bounds).sum()
    s = IMP.bff.GridDiffusionSolver(d / dt * 0.25, bounds, p, np.zeros(ng ** 3), dg, dt,
                                    "detailed_balance", True, w)
    dn = np.asarray(s.run(500, 500).get_density())
    assert np.abs(dn - p).max() / p.max() < 1e-5
