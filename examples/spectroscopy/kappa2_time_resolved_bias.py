"""Bias of the static, dynamic and one-window kappa^2 approximations against the time-resolved
donor decay, with restricted dye motion (PRD-161 step 7; paper Figs. 7 and 8).

Setup shared with ucfret's free-rotation study (ucfret/investigation/kappa2_time_resolved/
s01_kappa2_window_bias.py, commit 3b7658a) so the numbers compare: Gaussian p(R) 50 +- 4 A,
R0 52 A, tau0 4 ns, 400 TCSPC bins of 64 ps, 13 values of rho/tau0 in [0.03, 30], each
approximation fitted (mean and width of p(R), Poisson deviance at 1e6 counts) to the exact
time-resolved decay, noise-free (the asymptotic bias) and as Poisson realisations (--reps). What this adds: restricted rotation,
S = <P2> in {0, 0.3, 0.5, 0.7} (S^(2), r_inf/r0 = S^2; random axes), and the one-window
T = tau0 approximation. Here rho is the local wobbling time phi_w of both dyes,
D = wobbling_diffusion_coefficient(phi_w, S). The S = 0 curves are recomputed with the same
settings (not read from ucfret's npz: its static model is the network at D = 1e-9, ours the
exact isotropic density); the script prints both for comparison when ucfret's tsv is found.

All decays come from IMP.bff (time_resolved_transfer_kernel: C++, network source); Python only
fits and plots.

    python kappa2_time_resolved_bias.py [--out DIR] [--quick]

writes DIR/kappa2_tr_decays.png (a), kappa2_tr_bias.png (b), kappa2_tr_regime_map.png (c)
and kappa2_tr_bias.tsv; default DIR ~/dev/probepredict/paper/fig.
"""
import argparse
import pathlib

import numpy as np
from scipy.optimize import minimize

import IMP.bff as bff

TAU0, R0 = 4.0, 52.0
R_MEAN, R_SD = 50.0, 4.0
DT, NBINS = 0.064, 400
N_PHOTONS = 1_000_000
RHO_OVER_TAU0 = np.logspace(np.log10(0.03), np.log10(30.0), 13)
R_GRID = np.arange(20.0, 90.0 + 1e-9, 0.5)
SD_MIN = 0.5
S_VALUES = (0.0, 0.3, 0.5, 0.7)
APPROX = ("static", "dynamic", "window", "time_resolved")
LABEL = {"static": "static", "dynamic": "dynamic", "window": "one window T = τ0",
         "time_resolved": "time-resolved (exact)"}
COLOR = {"static": "C0", "dynamic": "C3", "window": "C2", "time_resolved": "k"}
t = (np.arange(NBINS) + 0.5) * DT


def motion(rho, s):
    d = bff.wobbling_diffusion_coefficient(rho, s)
    return bff.Kappa2Motion(d, d, s, s)


def settings(approx):
    st = bff.Kappa2DecaySettings()
    st.approximation = approx
    st.window = TAU0
    return st


def kernel(rho, s, approx, times=t, grid=R_GRID):
    k = bff.time_resolved_transfer_kernel(times.tolist(), grid.tolist(), R0, TAU0, motion(rho, s), settings(approx))
    return np.asarray(k, float).reshape(times.size, grid.size)


def p_r(mean, sd):
    w = np.exp(-0.5 * ((R_GRID - mean) / sd) ** 2)
    return w / w.sum()


def shape(K, mean, sd):
    y = np.exp(-t / TAU0) * (K @ p_r(mean, sd))
    return y / y.sum()


def deviance(y, mu):
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * np.sum(term - (y - mu))


def fit(K, y, start=None):
    n = y.sum()

    def f(x):
        m, sd = np.clip(x[0], 25.0, 85.0), np.clip(x[1], SD_MIN, 20.0)
        return deviance(y, n * shape(K, m, sd))

    best = None
    starts = [(m0, s0) for m0 in (45.0, 50.0, 56.0) for s0 in (1.5, 4.0, 9.0)]
    if start is not None:
        starts = [tuple(start)]
    for m0, s0 in starts:
        r = minimize(f, [m0, s0], method="L-BFGS-B", bounds=[(25.0, 85.0), (SD_MIN, 20.0)])
        r = minimize(f, r.x, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-9, maxiter=3000))
        r.x = np.array([np.clip(r.x[0], 25.0, 85.0), np.clip(r.x[1], SD_MIN, 20.0)])
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun / (NBINS - 3)


def bias(rho, s, approxs=APPROX, reps=0, seed=0):
    """Fitted (mean, sd) minus the truth for each approximation; deviance/dof at 1e6 counts
    (noise-free data, so this is the excess deviance per bin); E of the truth. With reps,
    also the mean and SD of the mean-R bias over Poisson realisations at 1e6 counts."""
    y = N_PHOTONS * shape(kernel(rho, s, "time_resolved"), R_MEAN, R_SD)
    rng = np.random.default_rng(seed)
    out = {}
    for a in approxs:
        K = kernel(rho, s, a)
        x, dev = fit(K, y)
        dm = [fit(K, rng.poisson(y).astype(float), start=x)[0][0] - R_MEAN for _ in range(reps)]
        out[a] = (x[0] - R_MEAN, x[1] - R_SD, dev, x[1] <= SD_MIN + 1e-6,
                  float(np.mean(dm)) if reps else np.nan, float(np.std(dm, ddof=1)) if reps > 1 else np.nan)
    e = bff.time_resolved_fret_efficiency([1.0, TAU0], np.column_stack([p_r(R_MEAN, R_SD), R_GRID]).ravel().tolist(),
                                          R0, TAU0, motion(rho, s), settings("time_resolved"))
    return out, e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(pathlib.Path.home() / "dev/probepredict/paper/fig"))
    ap.add_argument("--quick", action="store_true", help="coarse grids (pipeline check)")
    ap.add_argument("--reps", type=int, default=5, help="Poisson realisations per point at 1e6 counts")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rhos = RHO_OVER_TAU0 * TAU0 if not a.quick else RHO_OVER_TAU0[::4] * TAU0
    s_values = S_VALUES if not a.quick else (0.0, 0.5)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- (a) decays at rho/tau0 = 1 and E vs rho/tau0 for a few R/R0 -----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    tt = np.linspace(0, 16, 801)
    for axis, s in zip(ax[:2], (0.0, 0.5)):
        for ap_ in APPROX:
            K = kernel(TAU0, s, ap_, times=tt)
            f = np.exp(-tt / TAU0) * (K @ p_r(R_MEAN, R_SD))
            axis.semilogy(tt, f, color=COLOR[ap_], lw=2.2 if ap_ == "time_resolved" else 1.3,
                          ls="-" if ap_ == "time_resolved" else "--", label=LABEL[ap_])
        axis.semilogy(tt, np.exp(-tt / TAU0), color="0.7", lw=1, label="donor only")
        axis.set_ylim(1e-4, 1.1)
        axis.set_xlabel("t / ns")
        axis.set_title(f"f_DA(t), ρ = τ0 = 4 ns, S = {s}, p(R) 50 ± 4 Å")
    ax[0].set_ylabel("f_DA(t)")
    ax[0].legend(fontsize=8)
    rq = np.logspace(np.log10(0.03), np.log10(30), 13 if not a.quick else 4)
    for rr, ls in ((0.8, ":"), (1.0, "-"), (1.2, "--")):
        dist = [1.0, rr * R0]
        for ap_ in ("static", "time_resolved", "dynamic"):
            for s, mk in ((0.0, "o"), (0.5, "s")):
                es = [bff.time_resolved_fret_efficiency([1.0, TAU0], dist, R0, TAU0, motion(q * TAU0, s), settings(ap_))
                      for q in rq]
                ax[2].semilogx(rq, es, ls=ls, marker=mk, ms=3, color=COLOR[ap_],
                               label=f"{LABEL[ap_]}, S={s}" if rr == 1.0 else None)
    ax[2].set_xlabel("ρ / τ0")
    ax[2].set_ylabel("E")
    ax[2].set_title("E vs ρ/τ0; R/R0 = 0.8 (:), 1 (–), 1.2 (--)")
    ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "kappa2_tr_decays.png", dpi=150)
    plt.close(fig)

    # ---- (b) bias in mean R and in the width of p(R) ---------------------------------
    rows = []
    res = {}
    for s in s_values:
        for rho in rhos:
            b, e = bias(rho, s, reps=a.reps, seed=int(1000 * s + rho * 10))
            res[(s, rho)] = b
            for ap_, (dm, dsd, dev, at_bound, dm_rep, dm_rep_sd) in b.items():
                rows.append((rho / TAU0, s, ap_, e, dm, dsd, dev, at_bound, dm_rep, dm_rep_sd))
            print(f"S {s:.1f} rho/tau0 {rho / TAU0:7.3f}  E {e:.4f}  " +
                  "  ".join(f"{ap_[:6]} {b[ap_][0]:+.2f}/{b[ap_][1]:+.2f}" for ap_ in APPROX), flush=True)
    with open(out / "kappa2_tr_bias.tsv", "w") as fh:
        fh.write("rho_over_tau0\tS\tmodel\tE_true\tdR_mean\tdR_sd\tdev_per_bin_1e6\twidth_at_bound"
                 "\tdR_mean_poisson\tdR_mean_poisson_sd\n")
        for r in rows:
            fh.write("%.5g\t%.2f\t%s\t%.5f\t%.4f\t%.4f\t%.5g\t%d\t%.4f\t%.4f\n" % r)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for s, ls in zip(s_values, ("-", "--", "-.", ":")):
        for ap_ in ("static", "dynamic", "window"):
            dm = np.array([res[(s, r)][ap_][0] for r in rhos])
            dsd = np.array([res[(s, r)][ap_][1] for r in rhos])
            bound = np.array([res[(s, r)][ap_][3] for r in rhos])
            ax[0].semilogx(rhos / TAU0, dm, ls=ls, color=COLOR[ap_], label=f"{LABEL[ap_]}, S = {s}")
            ax[1].semilogx(rhos / TAU0, dsd, ls=ls, color=COLOR[ap_])
            ax[1].semilogx((rhos / TAU0)[bound], dsd[bound], "x", color=COLOR[ap_], ms=5)
    for axis in ax:
        axis.axhline(0, color="0.6", lw=0.8)
        axis.set_xlabel("φ_w / τ0  (ρ/τ0, local)")
    ax[0].set_ylabel("bias of mean R / Å")
    ax[1].set_ylabel("bias of the width of p(R) / Å  (x: width at its 0.5 Å bound)")
    ax[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Fitting the time-resolved decay with one κ² regime (p(R) 50 ± 4 Å, R0 52 Å, τ0 4 ns; noise-free, 1e6-count deviance)")
    fig.tight_layout()
    fig.savefig(out / "kappa2_tr_bias.png", dpi=150)
    plt.close(fig)

    # ---- (c) regime map ---------------------------------------------------------------
    xs = np.logspace(np.log10(0.03), np.log10(30), 13 if not a.quick else 4)
    ys = np.linspace(0.0, 0.9, 10 if not a.quick else 3)
    maps = {ap_: np.zeros((ys.size, xs.size)) for ap_ in ("static", "dynamic")}
    for i, s in enumerate(ys):
        for j, x in enumerate(xs):
            hit = res.get((round(s, 10), x * TAU0))
            b = hit if hit is not None else bias(x * TAU0, s, approxs=("static", "dynamic"))[0]
            for ap_ in maps:
                maps[ap_][i, j] = b[ap_][0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    vmax = max(np.abs(m).max() for m in maps.values())
    for axis, ap_ in zip(ax, ("static", "dynamic")):
        im = axis.pcolormesh(xs, ys, maps[ap_], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest")
        cs = axis.contour(xs, ys, np.abs(maps[ap_]), levels=[0.5, 1, 2], colors="k", linewidths=0.6)
        axis.clabel(cs, fmt="%g Å", fontsize=7)
        axis.set_xscale("log")
        axis.set_xlabel("φ_w / τ0")
        axis.set_title(f"bias of mean R, {LABEL[ap_]} κ²")
        for (x0, x1, y0, y1, txt) in ((0.3 / TAU0, 1.0 / TAU0, 0.0, 0.4, "free dyes\n(Alexa, Atto)"),
                                      (1.0 / TAU0, 5.0 / TAU0, 0.6, 0.85, "sticking dyes"),
                                      (4.0, 30.0, 0.75, 0.9, "fluorescent\nproteins")):
            axis.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", lw=1.2, ls="--"))
            axis.text(x0 * 1.05, y1 - 0.02, txt, fontsize=7, va="top")
    ax[0].set_ylabel("S = ⟨P2⟩ (order parameter, r∞/r0 = S²)")
    fig.colorbar(im, ax=ax, label="mean-R bias / Å")
    fig.savefig(out / "kappa2_tr_regime_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    ucfret = sorted((pathlib.Path.home() / "dev/ucfret/investigation/kappa2_time_resolved/data").glob("*_s01.tsv"))
    if ucfret:
        import csv
        ref = {}
        with open(ucfret[-1]) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                ref[(round(float(r["rho_over_tau0"]), 4), r["model"])] = float(r["dR_mean_asym"])
        print(f"S = 0 against ucfret {ucfret[-1].name} (dR_mean, here vs there):")
        for rho in rhos:
            q = round(rho / TAU0, 4)
            here = res[(0.0, rho)]
            print(f"  rho/tau0 {q:7.3f}  static {here['static'][0]:+.2f} vs {ref.get((q, 'static'), np.nan):+.2f}"
                  f"  dynamic {here['dynamic'][0]:+.2f} vs {ref.get((q, 'dynamic'), np.nan):+.2f}")
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
