"""
benchmark_iterative.py — Head-to-head comparison of iterative synchronization methods.

Benchmarks the four iterative variants against each other across the same
experimental axes as benchmark.py, with an additional convergence-speed
experiment that is unique to iterative methods.

Methods
-------
  Plain (γ = 0 experiments):
    Sphere    — L1 geodesic mean on the unit sphere in R^9  (extrinsic)
    Euclidean — componentwise weighted mean of unit vectors  (extrinsic)
    Direction — largest-eigenvector of rank-1 projector sum  (extrinsic)
    Lie       — Riemannian mean on the SL(3) manifold        (intrinsic)

  With IRLS (γ > 0 experiment):
    Sphere-IRLS / Euclidean-IRLS / Direction-IRLS / Lie-IRLS
    Each wraps the plain method in an outer Cauchy-reweighting loop.

Experiments
-----------
  1. Vary nodes        — accuracy vs graph size
  2. Vary noise        — accuracy vs σ
  3. Vary holes        — accuracy vs missing-edge fraction ρ
  4. Vary outliers     — plain vs IRLS at increasing γ, with σ > 0
  5. Convergence speed — error vs number of inner sweeps (fixed σ, ρ, n)

Output files are written to  results/benchmark_iterative/.

References
----------
[1] R. Madhavan, A. Fusiello, F. Arrigoni, "Synchronization of Projective
    Transformations", 2024.
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from graph import (
    Graph,
    build_synthetic_graph,
    calculate_angular_error,
)

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "results", "benchmark_iterative"
)
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Method registries
# ---------------------------------------------------------------------------

METHODS: Dict[str, callable] = {
    "Sphere": lambda g: g.synchronize_iterative(
        avg_method="sphere", max_iters=100
    ),
    "Euclidean": lambda g: g.synchronize_iterative(
        avg_method="euclidean", max_iters=100
    ),
    "Direction": lambda g: g.synchronize_iterative(
        avg_method="direction", max_iters=100
    ),
    # Lie requires a warm start: logm is undefined/complex for matrices far
    # from I, which is what cold-started vertices look like. A tree pass is
    # O(n) and brings every vertex close enough for the geodesic steps to
    # work reliably.
    "Lie": lambda g: (g.synchronize_tree(), g.synchronize_lie(max_iters=100)),
}

# Used only in the outlier experiment (γ > 0).
METHODS_IRLS: Dict[str, callable] = {
    "Sphere-IRLS": lambda g: g.synchronize_iterative(
        avg_method="sphere", max_iters=100, irls_iters=5, cauchy_scale=0.15
    ),
    "Euclidean-IRLS": lambda g: g.synchronize_iterative(
        avg_method="euclidean", max_iters=100, irls_iters=5, cauchy_scale=0.15
    ),
    "Direction-IRLS": lambda g: g.synchronize_iterative(
        avg_method="direction", max_iters=100, irls_iters=5, cauchy_scale=0.15
    ),
    "Lie-IRLS": lambda g: (
        g.synchronize_tree(),
        g.synchronize_lie(max_iters=100, irls_iters=5, cauchy_scale=0.15),
    ),
}

STYLE: Dict[str, dict] = {
    "Sphere": {"color": "red", "marker": "o", "linestyle": "-"},
    "Euclidean": {"color": "blue", "marker": "^", "linestyle": "-"},
    "Direction": {"color": "green", "marker": "v", "linestyle": "-"},
    "Lie": {"color": "purple", "marker": "D", "linestyle": "-"},
    # IRLS variants share colour with their plain counterpart; dotted line.
    "Sphere-IRLS": {"color": "red", "marker": "o", "linestyle": ":"},
    "Euclidean-IRLS": {"color": "blue", "marker": "^", "linestyle": ":"},
    "Direction-IRLS": {"color": "green", "marker": "v", "linestyle": ":"},
    "Lie-IRLS": {"color": "purple", "marker": "D", "linestyle": ":"},
}

# ---------------------------------------------------------------------------
# Single-trial runner
# ---------------------------------------------------------------------------


def run_trial(
    n: int,
    sigma: float,
    hole_density: float,
    outlier_density: float,
    methods: Dict[str, callable],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    base_graph, ground_truth = build_synthetic_graph(
        n=n,
        sigma=sigma,
        hole_density=hole_density,
        outlier_density=outlier_density,
    )
    errors, times = {}, {}
    for label, fn in methods.items():
        g = base_graph.copy()
        g.normalize()
        t0 = time.perf_counter()
        fn(g)
        times[label] = time.perf_counter() - t0
        errors[label] = calculate_angular_error(g, ground_truth)
    return errors, times


def _sweep(
    param_values: List[float],
    param_name: str,
    build_kwargs: callable,
    methods: Dict[str, callable],
    n_trials: int,
    header: str,
    fmt: str = ".3f",
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """Generic sweep helper used by every experiment."""
    print(f"\n{'=' * 62}\n{header}\n{'=' * 62}")

    err_results = {m: [] for m in methods}
    time_results = {m: [] for m in methods}

    for val in param_values:
        trial_errs = {m: [] for m in methods}
        trial_times = {m: [] for m in methods}

        for _ in range(n_trials):
            errs, tms = run_trial(**build_kwargs(val), methods=methods)
            for m in methods:
                trial_errs[m].append(errs[m])
                trial_times[m].append(tms[m])

        for m in methods:
            err_results[m].append(float(np.median(trial_errs[m])))
            time_results[m].append(float(np.median(trial_times[m])))

        line = f"  {param_name}={val:{fmt}} | " + " | ".join(
            f"{m}: {err_results[m][-1]:.2f}°" for m in methods
        )
        print(line)

    return err_results, time_results


# ---------------------------------------------------------------------------
# Experiments 1–4  (same axes as benchmark.py, iterative methods only)
# ---------------------------------------------------------------------------


def experiment_vary_nodes(
    node_counts: List[int],
    sigma: float = 0.05,
    hole_density: float = 0.5,
    n_trials: int = 20,
) -> Tuple[Dict, Dict]:
    return _sweep(
        node_counts,
        param_name="n",
        build_kwargs=lambda n: dict(
            n=n, sigma=sigma, hole_density=hole_density, outlier_density=0.0
        ),
        methods=METHODS,
        n_trials=n_trials,
        header=(
            "EXPERIMENT 1: Varying number of nodes\n"
            f"  σ={sigma}, ρ={hole_density}, trials={n_trials}"
        ),
        fmt="d",
    )


def experiment_vary_noise(
    noise_levels: List[float],
    n: int = 25,
    hole_density: float = 0.5,
    n_trials: int = 20,
) -> Tuple[Dict, Dict]:
    return _sweep(
        noise_levels,
        param_name="σ",
        build_kwargs=lambda sigma: dict(
            n=n, sigma=sigma, hole_density=hole_density, outlier_density=0.0
        ),
        methods=METHODS,
        n_trials=n_trials,
        header=(
            "EXPERIMENT 2: Varying noise level\n"
            f"  n={n}, ρ={hole_density}, trials={n_trials}"
        ),
    )


def experiment_vary_holes(
    hole_densities: List[float],
    n: int = 25,
    sigma: float = 0.05,
    n_trials: int = 20,
) -> Tuple[Dict, Dict]:
    return _sweep(
        hole_densities,
        param_name="ρ",
        build_kwargs=lambda rho: dict(
            n=n, sigma=sigma, hole_density=rho, outlier_density=0.0
        ),
        methods=METHODS,
        n_trials=n_trials,
        header=(
            "EXPERIMENT 3: Varying hole density\n"
            f"  n={n}, σ={sigma}, trials={n_trials}"
        ),
    )


def experiment_vary_outliers(
    outlier_densities: List[float],
    n: int = 25,
    sigma: float = 0.05,
    hole_density: float = 0.2,
    n_trials: int = 20,
) -> Tuple[Dict, Dict]:
    all_methods = {**METHODS, **METHODS_IRLS}
    return _sweep(
        outlier_densities,
        param_name="γ",
        build_kwargs=lambda gamma: dict(
            n=n, sigma=sigma, hole_density=hole_density, outlier_density=gamma
        ),
        methods=all_methods,
        n_trials=n_trials,
        header=(
            "EXPERIMENT 4: Varying outlier density (plain vs. IRLS)\n"
            f"  n={n}, σ={sigma}, ρ={hole_density}, trials={n_trials}"
        ),
    )


# ---------------------------------------------------------------------------
# Experiment 5: Convergence speed  (error vs. number of inner sweeps)
# ---------------------------------------------------------------------------


def experiment_convergence(
    iter_counts: List[int],
    n: int = 25,
    sigma: float = 0.05,
    hole_density: float = 0.3,
    n_trials: int = 20,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """
    Experiment 5: how quickly does each method converge?

    For each max_iters value the method is run from scratch (same random
    graph), so each point is an independent measurement of the error
    achievable within that many sweeps.  Methods that converge faster
    reach their asymptotic error sooner.

    Note: Lie is expected to need fewer sweeps than the extrinsic methods
    because it steps along true SL(3) geodesics instead of projecting back
    from R^9 at each step.
    """
    print(f"\n{'=' * 62}")
    print("EXPERIMENT 5: Convergence speed (error vs. max sweeps)")
    print(f"  n={n}, σ={sigma}, ρ={hole_density}, trials={n_trials}")
    print("=" * 62)

    # Build per-iter_count method lambdas.
    def make_methods(k: int) -> Dict[str, callable]:
        return {
            "Sphere": lambda g, k=k: g.synchronize_iterative(
                avg_method="sphere", max_iters=k
            ),
            "Euclidean": lambda g, k=k: g.synchronize_iterative(
                avg_method="euclidean", max_iters=k
            ),
            "Direction": lambda g, k=k: g.synchronize_iterative(
                avg_method="direction", max_iters=k
            ),
            "Lie": lambda g, k=k: (g.synchronize_tree(), g.synchronize_lie(max_iters=k)),
        }

    err_results = {m: [] for m in METHODS}
    time_results = {m: [] for m in METHODS}

    for k in iter_counts:
        methods_k = make_methods(k)
        trial_errs = {m: [] for m in METHODS}
        trial_times = {m: [] for m in METHODS}

        for _ in range(n_trials):
            errs, tms = run_trial(
                n=n,
                sigma=sigma,
                hole_density=hole_density,
                outlier_density=0.0,
                methods=methods_k,
            )
            for m in METHODS:
                trial_errs[m].append(errs[m])
                trial_times[m].append(tms[m])

        for m in METHODS:
            err_results[m].append(float(np.median(trial_errs[m])))
            time_results[m].append(float(np.median(trial_times[m])))

        print(
            f"  iters={k:3d} | "
            + " | ".join(f"{m}: {err_results[m][-1]:.2f}°" for m in METHODS)
        )

    return err_results, time_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_results(
    x_values: List[float],
    error_data: Dict[str, List[float]],
    time_data: Dict[str, List[float]],
    xlabel: str,
    title: str,
    save_path: str = None,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for label, values in error_data.items():
        s = STYLE.get(label, {})
        ax1.plot(x_values, values, label=label, **s)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Error (degrees)")
    ax1.set_title(f"{title} — Error")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    for label, values in time_data.items():
        s = STYLE.get(label, {})
        ax2.plot(x_values, values, label=label, **s)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title(f"{title} — Time")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


def plot_convergence(
    iter_counts: List[int],
    error_data: Dict[str, List[float]],
    time_data: Dict[str, List[float]],
    save_path: str = None,
) -> None:
    """Two panels: error vs sweeps (left) and error vs wall-clock time (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for label in METHODS:
        s = STYLE.get(label, {})
        ax1.plot(iter_counts, error_data[label], label=label, **s)
    ax1.set_xlabel("Max sweeps")
    ax1.set_ylabel("Error (degrees)")
    ax1.set_title("Convergence — error vs. sweep count")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    for label in METHODS:
        s = STYLE.get(label, {})
        ax2.plot(time_data[label], error_data[label], label=label, **s)
    ax2.set_xlabel("Wall-clock time (s)")
    ax2.set_ylabel("Error (degrees)")
    ax2.set_title("Convergence — error vs. time")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Iterative-method head-to-head benchmark."
    )
    parser.add_argument(
        "--from",
        dest="start_from",
        type=int,
        default=1,
        choices=range(1, 6),
        metavar="N",
        help="Start from experiment N (1–5).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        metavar="N",
        help="Trials per data point (default: 20).",
    )
    args = parser.parse_args()

    np.random.seed(42)
    T = args.trials

    if args.start_from <= 1:
        node_counts = [10, 20, 30, 50, 75, 100]
        e1, t1 = experiment_vary_nodes(
            node_counts, sigma=0.05, hole_density=0.5, n_trials=T
        )
        plot_results(
            node_counts,
            e1,
            t1,
            xlabel="Number of nodes",
            title="Varying graph size",
            save_path=os.path.join(OUT_DIR, "iter_exp1_vary_nodes.png"),
        )

    if args.start_from <= 2:
        noise_levels = [0.01, 0.02, 0.04, 0.08, 0.10, 0.12, 0.15]
        e2, t2 = experiment_vary_noise(
            noise_levels, n=25, hole_density=0.5, n_trials=T
        )
        plot_results(
            noise_levels,
            e2,
            t2,
            xlabel="Noise σ",
            title="Varying noise level",
            save_path=os.path.join(OUT_DIR, "iter_exp2_vary_noise.png"),
        )

    if args.start_from <= 3:
        hole_densities = [0.0, 0.1, 0.2, 0.5, 0.8]
        e3, t3 = experiment_vary_holes(
            hole_densities, n=25, sigma=0.05, n_trials=T
        )
        plot_results(
            hole_densities,
            e3,
            t3,
            xlabel="Hole density ρ",
            title="Varying hole density",
            save_path=os.path.join(OUT_DIR, "iter_exp3_vary_holes.png"),
        )

    if args.start_from <= 4:
        outlier_densities = [0.0, 0.1, 0.2, 0.4, 0.5]
        e4, t4 = experiment_vary_outliers(
            outlier_densities, n=25, sigma=0.05, hole_density=0.2, n_trials=T
        )
        plot_results(
            outlier_densities,
            e4,
            t4,
            xlabel="Outlier density γ",
            title="Varying outlier density (plain vs. IRLS)",
            save_path=os.path.join(OUT_DIR, "iter_exp4_vary_outliers.png"),
        )

    # if args.start_from <= 5:
    #     iter_counts = [1, 2, 3, 5, 10, 20, 50, 100]
    #     e5, t5 = experiment_convergence(
    #         iter_counts, n=25, sigma=0.05, hole_density=0.3, n_trials=T
    #     )
    #     plot_convergence(
    #         iter_counts,
    #         e5,
    #         t5,
    #         save_path=os.path.join(OUT_DIR, "iter_exp5_convergence.png"),
    #     )

    print("\nDone. Results saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
