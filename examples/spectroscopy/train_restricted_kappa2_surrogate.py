"""Train the order-parameter kappa^2 surrogate shipped as data/kappa2/restricted_kappa2.msgpack.

PRD-161 step 5. Two dyes diffuse in wobbling potentials of order parameters S_D, S_A about
isotropically random axes (IMP.bff.Kappa2Motion); kappa^2 is averaged over a window T. With
x = log10(T / phi_w(S, D)) per dye the distribution depends on (x_1, x_2, S_1, S_2) only
(IMP.bff.restricted_kappa2_inputs builds them, ordered and clamped, with the same code that
evaluates the network). The surrogate is a bff NeuralNet, 4 -> 96 tanh -> 96 tanh -> 120
logits, whose softmax is the histogram over kappa^2 in [0, 4]; its S = 0 slice is the
shipped free-rotation network of PRD-157.

The data are lines: one simulation of (S_slow, S_fast, Delta = log10(phi_slow/phi_fast))
with phi_fast = 1 ns, read at many windows at once (IMP.bff.simulate_kappa2_windows), so a
trajectory set gives every T along the line x_slow = x_fast - Delta. Lines on a grid of
(S_slow, S_fast, Delta) plus random ones; held-out lines random, with a second independent
simulation for the sampling floor.

Everything is bff: the simulator (C++), the warm start (train_neural_net on centred
log-probabilities) and the cross-entropy fit by Adam through NeuralNet.backward.

    python train_restricted_kappa2_surrogate.py --out DIR [--workers N] [--quick] [--install]
    python train_restricted_kappa2_surrogate.py      # a quick run into a temporary folder

writes DIR/restricted_kappa2.msgpack, DIR/report.json and DIR/validation.png; --install
copies the network into the source tree's data/kappa2/.
"""
import argparse
import json
import pathlib
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N_BINS = 120


def line(job):
    """One line: (s_slow, s_fast, delta, xs, n, seed, max_step) -> (inputs (k, 4), probs (k, 120))."""
    import IMP.bff as bff
    s_slow, s_fast, delta, xs, n, seed, max_step = job
    phi_fast, phi_slow = 1.0, 10.0 ** delta
    m = bff.Kappa2Motion(bff.wobbling_diffusion_coefficient(phi_slow, s_slow),
                         bff.wobbling_diffusion_coefficient(phi_fast, s_fast), s_slow, s_fast)
    windows = np.sort(10.0 ** np.asarray(xs))  # T = 10^x_fast phi_fast
    v = np.asarray(bff.simulate_kappa2_windows(windows.tolist(), m, int(n), int(seed), float(max_step)),
                   float).reshape(int(n), windows.size)
    X, P = [], []
    for j, w in enumerate(windows):
        X.append(np.asarray(bff.restricted_kappa2_inputs(float(w), m), float))
        h = np.histogram(v[:, j], bins=N_BINS, range=(0.0, 4.0))[0].astype(float)
        P.append(h / h.sum())
    return np.array(X), np.array(P)


def simulate(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(line, jobs, chunksize=1))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logits(net, X):
    return np.asarray(net.predict(np.ascontiguousarray(X.ravel()).tolist(), X.shape[0]), float).reshape(
        X.shape[0], -1)


def cross_entropy(net, X, P):
    q = softmax(logits(net, X))
    return float(-np.mean(np.sum(P * np.log(q + 1e-300), axis=1)) + np.mean(np.sum(P * np.log(P + 1e-300), axis=1)))


def gradient(net, X, P):
    q = softmax(logits(net, X))
    dparams, _ = net.backward(np.ascontiguousarray(X), np.ascontiguousarray((q - P) / X.shape[0]))
    return np.asarray(dparams, float).ravel()


def total_variation(P, Q):
    return 0.5 * np.abs(P - Q).sum(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--s-grid", type=int, default=7, help="S values per dye on [0, S_max]")
    ap.add_argument("--deltas", default="0,0.25,0.5,0.75,1,1.5,2,2.5,3,4,5")
    ap.add_argument("--n-windows", type=int, default=26, help="windows per line, x_fast on [x_min, x_max]")
    ap.add_argument("--n-random", type=int, default=150)
    ap.add_argument("--n-heldout", type=int, default=60)
    ap.add_argument("--n-traj", type=int, default=40000)
    ap.add_argument("--max-step", type=float, default=0.02)
    ap.add_argument("--hidden", default="96,96")
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    if a.out is None:
        import tempfile
        a.out, a.quick = tempfile.mkdtemp(prefix="restricted_kappa2_"), True
    if a.quick:
        a.s_grid, a.deltas, a.n_windows, a.n_random, a.n_heldout = 3, "0,1,3", 8, 4, 3
        a.n_traj, a.epochs = 2000, 200
    import IMP.bff as bff

    x_min, x_max, s_max = bff.restricted_kappa2_range()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    s_vals = np.linspace(0.0, s_max, a.s_grid)
    deltas = [float(x) for x in a.deltas.split(",")]
    xs_grid = np.linspace(x_min, x_max, a.n_windows)
    jobs, seed = [], a.seed
    for ss in s_vals:
        for sf in s_vals:
            for d in deltas:
                jobs.append((ss, sf, d, xs_grid, a.n_traj, seed, a.max_step)); seed += 1
    for _ in range(a.n_random):
        off = rng.uniform(0, xs_grid[1] - xs_grid[0])
        xs = np.clip(xs_grid + off, x_min, x_max)
        jobs.append((rng.uniform(0, s_max), rng.uniform(0, s_max), rng.uniform(0, 5), xs, a.n_traj, seed,
                     a.max_step)); seed += 1
    held = []
    for _ in range(a.n_heldout):
        held.append((rng.uniform(0, s_max), rng.uniform(0, s_max), rng.uniform(0, 5),
                     np.sort(rng.uniform(x_min, x_max, 6))))
    t0 = time.time()
    X, P = simulate(jobs, a.workers)
    Xh, Ph = simulate([(h[0], h[1], h[2], h[3], a.n_traj, 10 ** 7 + i, a.max_step) for i, h in enumerate(held)],
                      a.workers)
    _, Ph2 = simulate([(h[0], h[1], h[2], h[3], a.n_traj, 2 * 10 ** 7 + i, a.max_step) for i, h in enumerate(held)],
                      a.workers)
    t_sim = time.time() - t0
    print(f"simulated {len(jobs)} lines ({len(X)} cases) + {len(held)} held-out lines ({len(Xh)} cases) "
          f"in {t_sim:.0f} s", flush=True)

    L = np.log(P + 1e-4)
    L -= L.mean(axis=1, keepdims=True)
    opts = bff.NeuralNetTrainOptions()
    opts.hidden_layer_sizes = [int(h) for h in a.hidden.split(",")]
    opts.activation = "tanh"
    opts.max_iter = 2000 if not a.quick else 100
    opts.batch_size = 128
    opts.learning_rate = 2e-3
    opts.alpha = 0.0
    opts.early_stopping = False
    opts.seed = a.seed % (2 ** 31)
    net = bff.NeuralNet(bff.train_neural_net(np.ascontiguousarray(X.ravel()).tolist(), len(X), 4,
                                             np.ascontiguousarray(L.ravel()).tolist(), N_BINS, opts))
    warm = cross_entropy(net, X, P)
    print(f"warm start: excess cross-entropy {warm:.4f}", flush=True)

    theta = np.asarray(net.get_parameters(), float).copy()
    m = np.zeros_like(theta); v = np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history, best = [], (np.inf, theta.copy())
    for ep in range(1, a.epochs + 1):
        lr = a.lr * 0.5 * (1 + np.cos(np.pi * ep / a.epochs)) + 1e-5
        net.set_parameters(theta)
        gr = gradient(net, X, P)
        m = b1 * m + (1 - b1) * gr; v = b2 * v + (1 - b2) * gr * gr
        theta = theta - lr * (m / (1 - b1 ** ep)) / (np.sqrt(v / (1 - b2 ** ep)) + eps)
        if ep % 100 == 0 or ep == a.epochs:
            net.set_parameters(theta)
            tr, he = cross_entropy(net, X, P), cross_entropy(net, Xh, Ph)
            history.append((ep, tr, he))
            if he < best[0]:
                best = (he, theta.copy())
            if ep % 1000 == 0:
                print(f"epoch {ep:5d}  train {tr:.5f}  held-out {he:.5f}", flush=True)
    net.set_parameters(best[1])

    Q = softmax(logits(net, Xh))
    tv, tv_noise = total_variation(Ph, Q), total_variation(Ph, Ph2)
    # the S = 0 slice against the shipped free-rotation network
    s0 = []
    for x in np.linspace(x_min + 0.2, 2.7, 12):
        for dx in (0.0, 0.7, 1.5):
            T = 10.0 ** x
            dd, da = 1 / 6.0, 10 ** (-dx) / 6.0
            if np.log10(T * max(dd, da)) > bff.time_averaged_kappa2_range()[1]:
                continue
            p_old = np.asarray(bff.time_averaged_kappa2_distribution(T, dd, da).hist, float)
            xin = np.asarray(bff.restricted_kappa2_inputs(T, bff.Kappa2Motion(dd, da, 0.0, 0.0)), float)
            s0.append(float(total_variation(p_old[None], softmax(logits(net, xin[None])))[0]))
    s0 = np.array(s0)
    doc = net.to_msgpack()
    (out / "restricted_kappa2.msgpack").write_bytes(doc if isinstance(doc, bytes) else doc.encode("latin-1"))
    report = {"prd": "PRD-161", "inputs": "x1, x2, S1, S2 (restricted_kappa2_inputs)",
              "range": {"x": [x_min, x_max], "s_max": s_max}, "bins": N_BINS,
              "hidden": opts.hidden_layer_sizes, "activation": "tanh", "settings": vars(a),
              "n_lines": len(jobs), "n_train": int(len(X)), "n_heldout": int(len(Xh)), "simulation_s": t_sim,
              "warm_start_excess_ce": warm, "history": history, "best_heldout_excess_ce": best[0],
              "heldout_tv": {"mean": float(tv.mean()), "max": float(tv.max())},
              "sampling_tv": {"mean": float(tv_noise.mean()), "max": float(tv_noise.max())},
              "s0_slice_vs_free_network_tv": {"mean": float(s0.mean()), "max": float(s0.max())}}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"held-out TV mean {tv.mean():.4f} max {tv.max():.4f}; sampling floor mean {tv_noise.mean():.4f} "
          f"max {tv_noise.max():.4f}; S=0 slice vs free network TV mean {s0.mean():.4f} max {s0.max():.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    centres = (np.arange(N_BINS) + 0.5) * 4.0 / N_BINS
    order = np.argsort(Xh[:, 1])
    pick = order[np.linspace(0, len(order) - 1, 6).astype(int)]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    w = 4.0 / N_BINS
    for axis, k in zip(ax.ravel(), pick):
        axis.step(centres, Ph[k] / w, where="mid", color="0.4", label="simulated")
        axis.plot(centres, Q[k] / w, "C3", label="surrogate")
        axis.set_title("x = %.2f, %.2f  S = %.2f, %.2f  TV %.3f" % (*Xh[k], tv[k]), fontsize=9)
        axis.set_ylim(0, min(12, 1.15 * max((Ph[k] / w).max(), (Q[k] / w).max())))
    ax[0, 0].legend()
    for axis in ax[1]:
        axis.set_xlabel("time-averaged κ²")
    fig.suptitle(f"restricted κ² surrogate vs held-out simulations (mean TV {tv.mean():.3f}, "
                 f"sampling floor {tv_noise.mean():.3f})")
    fig.tight_layout()
    fig.savefig(out / "validation.png", dpi=120)

    if a.install:
        dest = pathlib.Path(__file__).resolve().parents[2] / "data" / "kappa2"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "restricted_kappa2.msgpack", dest / "restricted_kappa2.msgpack")
        shutil.copy(out / "report.json", dest / "restricted_kappa2.report.json")
        print(f"installed in {dest}")


if __name__ == "__main__":
    main()
