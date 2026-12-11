"""Train the time-averaged kappa^2 surrogate shipped as data/kappa2/time_averaged_kappa2.msgpack.

PRD-157. Two dyes rotate freely (rotational diffusion coefficients D_D, D_A); kappa^2 is
averaged over a window T. The distribution of that average depends on T*D_D and T*D_A only,
and IMP.bff.simulate_time_averaged_kappa2 simulates it. The surrogate is a bff NeuralNet,
(log10 T*D_min, log10 T*D_max) -> 64 tanh -> 64 tanh -> 120 logits, whose softmax is the
histogram over kappa^2 in [0, 4]; IMP.bff.time_averaged_kappa2_distribution evaluates it.

Everything is bff: the simulator (C++), the warm start (train_neural_net, squared loss on
centred log-probabilities) and the fit itself -- the cross-entropy between simulated and
predicted histograms, its gradient through NeuralNet.backward, Adam.

    python train_kappa2_surrogate.py --out DIR [--quick] [--install]
    python train_kappa2_surrogate.py              # a quick run into a temporary folder (the examples test)

writes DIR/time_averaged_kappa2.msgpack, DIR/report.json (losses, held-out total-variation
distances, settings) and DIR/validation.png; --install copies the network into the source
tree's data/kappa2/. The default settings are the ones the shipped network was trained with.
"""
import argparse
import json
import pathlib
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N_BINS = 120
LOG_MIN, LOG_MAX = -3.0, 2.0


def simulate(job):
    """One case: (x0, x1, n_traj, seed) -> probabilities over the 120 bins (T = 1 ns)."""
    import IMP.bff as bff
    x0, x1, n_traj, seed, max_step = job
    d = bff.simulate_time_averaged_kappa2(1.0, 10.0 ** x0, 10.0 ** x1, int(n_traj), N_BINS + 1, int(seed),
                                          float(max_step))
    h = np.asarray(d.hist, float)
    return h / h.sum()


def dataset(xs, n_traj, seed, max_step, workers):
    jobs = [(a, b, n_traj, seed + i, max_step) for i, (a, b) in enumerate(xs)]
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(simulate, jobs, chunksize=1)))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logits(net, X):
    return np.asarray(net.predict(np.ascontiguousarray(X.ravel()).tolist(), X.shape[0]), float).reshape(
        X.shape[0], -1)


def cross_entropy(net, X, P):
    q = softmax(logits(net, X))
    return float(-np.mean(np.sum(P * np.log(q + 1e-300), axis=1)) - (-np.mean(np.sum(P * np.log(P + 1e-300), axis=1))))


def gradient(net, X, P):
    """d(mean cross-entropy)/d(parameters), through bff's reverse pass."""
    q = softmax(logits(net, X))
    dy = (q - P) / X.shape[0]
    dparams, _ = net.backward(np.ascontiguousarray(X), np.ascontiguousarray(dy))
    return np.asarray(dparams, float).ravel()


def check_gradient(net, X, P, rng, h=1e-5):
    """Central differences against the reverse pass: the six largest gradient components and
    four random ones, the error relative to the largest component (dividing by a tiny
    component measures rounding, not the gradient). The fit is only as right as this."""
    theta = np.asarray(net.get_parameters(), float).copy()
    g = gradient(net, X, P)
    picks = list(np.argsort(-np.abs(g))[:6]) + list(rng.choice(theta.size, 4, replace=False))
    worst = 0.0
    for k in picks:
        t = theta.copy(); t[k] += h; net.set_parameters(t); up = cross_entropy(net, X, P)
        t = theta.copy(); t[k] -= h; net.set_parameters(t); down = cross_entropy(net, X, P)
        net.set_parameters(theta)
        worst = max(worst, abs((up - down) / (2 * h) - g[k]) / np.abs(g).max())
    return worst


def total_variation(P, Q):
    return 0.5 * np.abs(P - Q).sum(axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="output folder; without it, a --quick run into a temporary folder")
    ap.add_argument("--grid", type=int, default=26, help="points per axis of log10(T D) on [-3, 2]")
    ap.add_argument("--n-traj", type=int, default=40000)
    ap.add_argument("--n-random", type=int, default=150, help="extra random training cases")
    ap.add_argument("--n-heldout", type=int, default=60)
    ap.add_argument("--max-step", type=float, default=0.02,
                    help="bound on D dt (converged: test_time_averaged_kappa2.py, okf log)")
    ap.add_argument("--epochs", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="a small run to check the pipeline")
    ap.add_argument("--install", action="store_true", help="copy the network into data/kappa2/")
    a = ap.parse_args()
    if a.out is None:
        import tempfile
        a.out, a.quick = tempfile.mkdtemp(prefix="kappa2_surrogate_"), True
    if a.quick:
        a.grid, a.n_traj, a.n_random, a.n_heldout, a.epochs = 8, 4000, 10, 8, 300
    import IMP.bff as bff

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    g = np.linspace(LOG_MIN, LOG_MAX, a.grid)
    xs = [(x0, x1) for i, x0 in enumerate(g) for x1 in g[i:]]
    rnd = np.sort(rng.uniform(LOG_MIN, LOG_MAX, size=(a.n_random + a.n_heldout, 2)), axis=1)
    train_x = np.array(xs + [tuple(r) for r in rnd[:a.n_random]])
    held_x = rnd[a.n_random:]
    t0 = time.time()
    P = dataset(train_x, a.n_traj, a.seed, a.max_step, a.workers)
    Ph = dataset(held_x, a.n_traj, a.seed + 10 ** 6, a.max_step, a.workers)
    t_sim = time.time() - t0
    print(f"simulated {len(train_x)} + {len(held_x)} cases in {t_sim:.0f} s")

    # warm start: bff's own trainer on centred log-probabilities (squared loss)
    L = np.log(P + 1e-4)
    L -= L.mean(axis=1, keepdims=True)
    opts = bff.NeuralNetTrainOptions()
    opts.hidden_layer_sizes = [64, 64]
    opts.activation = "tanh"
    opts.max_iter = 2000
    opts.batch_size = 64
    opts.learning_rate = 2e-3
    opts.alpha = 0.0
    opts.early_stopping = False
    opts.seed = a.seed % (2 ** 31)
    net = bff.NeuralNet(bff.train_neural_net(np.ascontiguousarray(train_x.ravel()).tolist(), len(train_x), 2,
                                             np.ascontiguousarray(L.ravel()).tolist(), N_BINS, opts))
    warm = cross_entropy(net, train_x, P)
    grad_err = check_gradient(net, train_x, P, rng)
    print(f"warm start: excess cross-entropy {warm:.4f}; gradient check rel. error {grad_err:.1e}")
    if grad_err > 1e-6:
        raise SystemExit("the reverse-pass gradient disagrees with finite differences")

    # the fit: cross-entropy, full batch, Adam
    theta = np.asarray(net.get_parameters(), float).copy()
    m = np.zeros_like(theta); v = np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = []
    best = (np.inf, theta.copy())
    for ep in range(1, a.epochs + 1):
        lr = a.lr * 0.5 * (1 + np.cos(np.pi * ep / a.epochs)) + 1e-5
        net.set_parameters(theta)
        gr = gradient(net, train_x, P)
        m = b1 * m + (1 - b1) * gr; v = b2 * v + (1 - b2) * gr * gr
        theta = theta - lr * (m / (1 - b1 ** ep)) / (np.sqrt(v / (1 - b2 ** ep)) + eps)
        if ep % 100 == 0 or ep == a.epochs:
            net.set_parameters(theta)
            tr, he = cross_entropy(net, train_x, P), cross_entropy(net, held_x, Ph)
            history.append((ep, tr, he))
            if he < best[0]:
                best = (he, theta.copy())
            if ep % 1000 == 0:
                print(f"epoch {ep:5d}  train {tr:.5f}  held-out {he:.5f}")
    net.set_parameters(best[1])

    Q = softmax(logits(net, held_x))
    tv = total_variation(Ph, Q)
    # the sampling floor: two independent simulations of the same held-out cases
    Ph2 = dataset(held_x, a.n_traj, a.seed + 2 * 10 ** 6, a.max_step, a.workers)
    tv_noise = total_variation(Ph, Ph2)
    doc = net.to_msgpack()
    (out / "time_averaged_kappa2.msgpack").write_bytes(doc if isinstance(doc, bytes) else doc.encode("latin-1"))
    report = {"prd": "PRD-157", "inputs": "log10(T*D_min), log10(T*D_max)", "range": [LOG_MIN, LOG_MAX],
              "bins": N_BINS, "hidden": [64, 64], "activation": "tanh", "settings": vars(a),
              "n_train": len(train_x), "n_heldout": len(held_x), "simulation_s": t_sim,
              "warm_start_excess_ce": warm, "gradient_check_rel_error": grad_err,
              "history": history, "best_heldout_excess_ce": best[0],
              "heldout_tv": {"mean": float(tv.mean()), "max": float(tv.max())},
              "sampling_tv": {"mean": float(tv_noise.mean()), "max": float(tv_noise.max())},
              "imp_bff": str(getattr(bff, "get_module_version", lambda: "?")())}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"held-out total variation: mean {tv.mean():.4f} max {tv.max():.4f} "
          f"(sampling floor mean {tv_noise.mean():.4f} max {tv_noise.max():.4f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    centres = (np.arange(N_BINS) + 0.5) * 4.0 / N_BINS
    order = np.argsort(held_x.sum(axis=1))
    pick = order[np.linspace(0, len(order) - 1, 6).astype(int)]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for axis, k in zip(ax.ravel(), pick):
        w = 4.0 / N_BINS
        axis.step(centres, Ph[k] / w, where="mid", color="0.4", label="simulated")
        axis.plot(centres, Q[k] / w, "C3", label="surrogate")
        axis.set_title(f"T·D = {10 ** held_x[k, 0]:.3g}, {10 ** held_x[k, 1]:.3g}   TV {tv[k]:.3f}", fontsize=9)
        axis.set_ylim(0, min(12, 1.15 * max((Ph[k] / w).max(), (Q[k] / w).max())))
    ax[0, 0].legend()
    for axis in ax[1]:
        axis.set_xlabel("time-averaged κ²")
    fig.suptitle(f"κ² surrogate vs held-out simulations (mean TV {tv.mean():.3f}, sampling floor {tv_noise.mean():.3f})")
    fig.tight_layout()
    fig.savefig(out / "validation.png", dpi=120)

    if a.install:
        dest = pathlib.Path(__file__).resolve().parents[2] / "data" / "kappa2"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "time_averaged_kappa2.msgpack", dest / "time_averaged_kappa2.msgpack")
        shutil.copy(out / "report.json", dest / "time_averaged_kappa2.report.json")
        print(f"installed in {dest}")


if __name__ == "__main__":
    main()
