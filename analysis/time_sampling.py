"""Training-time distribution versus sampler evaluation times (DERIVED).

The released configuration draws training times from a logit-normal law,
``T = sigmoid(Z)``, ``Z ~ N(0, 1)``, so that for ``0 < a < 1``

``P(T > a) = 1 - Phi(logit(a))``.

The default sampler integrates with Euler on ``linspace(0, 1, 50)``: 50 grid
points, 49 updates, velocity evaluated at ``n / 49`` for ``n = 0 .. 48``.  The
last evaluation time is ``48 / 49 = 0.97959``.

Training density and evaluation density need not match (one weights a loss,
the other discretises an integral); the comparison only shows how rarely the
late-time region is visited during training.

Run ``python -m analysis.time_sampling`` for the printed comparison.
"""

from __future__ import annotations

import argparse
import math
from typing import Sequence

#: Grid points of the default sampler (``linspace(0, 1, 50)``).
DEFAULT_GRID_POINTS = 50
#: Thresholds tabulated in results/tables/analytic_time_sampling.csv.
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99)


def _phi_cdf(z: float) -> float:
    """Standard normal CDF via ``math.erf``."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def logit(a: float) -> float:
    """``log(a / (1 - a))`` for ``0 < a < 1``."""
    if not 0.0 < a < 1.0:
        raise ValueError("a must lie strictly between 0 and 1")
    return math.log(a / (1.0 - a))


def logit_normal_tail(a: float, mean: float = 0.0, std: float = 1.0) -> float:
    """``P(T > a)`` for ``T = sigmoid(mean + std Z)``, ``Z ~ N(0, 1)``."""
    return 1.0 - _phi_cdf((logit(a) - mean) / std)


def logit_normal_pdf(t: float, mean: float = 0.0, std: float = 1.0) -> float:
    """Density of the logit-normal law at ``0 < t < 1``."""
    z = (logit(t) - mean) / std
    return math.exp(-0.5 * z * z) / (std * math.sqrt(2.0 * math.pi) * t * (1.0 - t))


def euler_eval_times(grid_points: int = DEFAULT_GRID_POINTS) -> list[float]:
    """Times at which Euler evaluates the field: ``linspace(0, 1, n)[:-1]``."""
    m = grid_points - 1
    return [n / m for n in range(m)]


def fraction_eval_times_above(a: float, grid_points: int = DEFAULT_GRID_POINTS) -> float:
    """Share of Euler evaluation times strictly greater than ``a``."""
    times = euler_eval_times(grid_points)
    return sum(t > a for t in times) / len(times)


def table(
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS, grid_points: int = DEFAULT_GRID_POINTS
) -> list[dict[str, float]]:
    """Rows ``{threshold, train_tail_prob, n_eval_times_above, frac_eval_times_above}``."""
    times = euler_eval_times(grid_points)
    return [
        {
            "threshold": a,
            "train_tail_prob": logit_normal_tail(a),
            "n_eval_times_above": sum(t > a for t in times),
            "frac_eval_times_above": fraction_eval_times_above(a, grid_points),
        }
        for a in thresholds
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Print training tail probabilities next to the share of Euler evaluations."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--grid-points", type=int, default=DEFAULT_GRID_POINTS, help="sampler grid points (default 50)")
    args = ap.parse_args(argv)
    times = euler_eval_times(args.grid_points)

    print(f"Logit-normal(0, 1) training times vs {len(times)} uniform Euler evaluation times (DERIVED)\n")
    print("| threshold a | P(T > a) in training | Euler evaluation times > a |")
    print("|---:|---:|---:|")
    for row in table(grid_points=args.grid_points):
        print(f"| {row['threshold']:g} | {100 * row['train_tail_prob']:.4g}% | "
              f"{row['n_eval_times_above']}/{len(times)} = {100 * row['frac_eval_times_above']:.1f}% |")
    print(f"\nLast evaluation time: {times[-1]:.5f}")


if __name__ == "__main__":
    main()
