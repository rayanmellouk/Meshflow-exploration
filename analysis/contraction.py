"""Ideal copy-contraction under the label-only time shift (DERIVED).

Setting. Two triangle-soup slots ``a`` and ``b`` that are copies of the same
clean vertex have a gap ``d(t) = x_a(t) - x_b(t)``.  Along the linear
flow-matching path the gap is ``d(t) = (1 - t) d(0)``, so an *ideal* velocity
field contracts it with relative velocity ``-d / (1 - t)``.

The public MeshFlow inference wrapper offers an optional time shift ``s``.  It
feeds the network the label ``phi_s(t)`` while the Euler solver keeps stepping
on the uniform grid in ``t``.  This module quantifies, with scalar arithmetic
only, what that does to the ideal gap:

* :func:`phi` / :func:`dphi` -- the shift map and its derivative;
* :func:`euler_residual` -- the fraction of the initial gap left after ``m``
  shifted-label Euler updates (two algebraically equivalent products);
* :func:`continuous_gap` -- the continuous-time solution of the modified ODE;
* :func:`last_step_closure` -- the share of the remaining gap closed by the
  final update;
* :func:`consistent_grid_trajectory` -- Euler on the shifted grid
  ``tau_n = phi_s(n / m)`` with exact increments, for which the ideal gap
  telescopes to zero.

No checkpoint is involved; everything here is a toy model of an ideal field,
not a prediction for the learned network.

Run ``python -m analysis.contraction`` for a printed summary.
"""

from __future__ import annotations

import argparse
import math
from typing import Sequence

#: Number of Euler updates of the default sampler: ``linspace(0, 1, 50)`` has
#: 50 grid points, hence 49 updates.
DEFAULT_UPDATES = 49
#: Shift value used in the measured intervention (experiments C and D).
DEFAULT_SHIFT = 0.3
#: Reference face count ``N_0`` of the paper's resolution-dependent schedule.
PAPER_N0 = 32


def phi(t: float, s: float) -> float:
    """Time-shift map ``phi_s(t) = s t / (1 + (s - 1) t)``.

    ``phi(0) = 0``, ``phi(1) = 1`` and ``s = 1`` is the identity.  (In the public code ``timestep_shift: 0`` is a
    sentinel for "disabled"; it is not the ``s -> 0`` limit of this map.)
    """
    if s <= 0:
        raise ValueError("the shift map is defined for s > 0 (s = 1 is the identity)")
    return s * t / (1.0 + (s - 1.0) * t)


def dphi(t: float, s: float) -> float:
    """Derivative ``phi_s'(t) = s / (1 + (s - 1) t)^2``."""
    if s <= 0:
        raise ValueError("the shift map is defined for s > 0")
    return s / (1.0 + (s - 1.0) * t) ** 2


def euler_residual(m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT) -> float:
    """Residual gap fraction ``R_m(s) = d_m / d_0`` of shifted-label Euler.

    The ideal field evaluated at the shifted label is ``-d / (1 - phi_s(t))``,
    so ``m`` uniform Euler updates multiply the gap by

    ``R_m(s) = prod_{n=0}^{m-1} (1 - (1/m) / (1 - phi_s(n/m)))``.

    ``R_49(0.3) = 0.11557087994697583`` and ``R_m(1) = 0`` (the float product
    for ``s = 1`` is zero up to rounding, about 1e-17).
    """
    return math.prod(1.0 - (1.0 / m) / (1.0 - phi(n / m, s)) for n in range(m))


def euler_residual_k_form(m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT) -> float:
    """Same residual in the equivalent form ``prod_{k=1}^{m} (1 - (1-s)/m - s/k)``.

    Obtained from :func:`euler_residual` with ``k = m - n`` and
    ``1 / (1 - phi_s(t)) = 1 - s + s / (1 - t)``.
    """
    return math.prod(1.0 - (1.0 - s) / m - s / k for k in range(1, m + 1))


def label_shift_euler_trajectory(
    m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT
) -> list[tuple[float, float]]:
    """Solver times ``t_n = n / m`` and gap ratios ``d_n / d_0`` of shifted-label Euler.

    Returns ``m + 1`` pairs; the last ratio equals :func:`euler_residual`.
    """
    out = [(0.0, 1.0)]
    d = 1.0
    for n in range(m):
        d *= 1.0 - (1.0 / m) / (1.0 - phi(n / m, s))
        out.append(((n + 1) / m, d))
    return out


def continuous_gap(t: float, s: float = DEFAULT_SHIFT, t0: float = 0.0) -> float:
    """Continuous solution of ``d' = -d / (1 - phi_s(t))``, relative to time ``t0``.

    ``d(t) / d(t0) = ((1 - t) / (1 - t0))^s * exp(-(1 - s) (t - t0))``.  For
    ``t0 = 0`` this is ``exp(-(1 - s) t) (1 - t)^s``; it reaches zero at
    ``t = 1`` for every ``s > 0``, more slowly than ``1 - t`` when ``s < 1``.
    """
    if not 0.0 <= t0 < 1.0:
        raise ValueError("t0 must lie in [0, 1)")
    return ((1.0 - t) / (1.0 - t0)) ** s * math.exp(-(1.0 - s) * (t - t0))


def last_step_closure(m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT) -> float:
    """Share of the remaining ideal gap closed by the last shifted-label update.

    ``(1/m) / (1 - phi_s((m-1)/m)) = s + (1 - s) / m``; it is 1 only for
    ``s = 1``.  For ``m = 49``, ``s = 0.3`` it is ``0.3142857...``.
    """
    return s + (1.0 - s) / m


def consistent_grid_trajectory(
    m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT
) -> list[tuple[float, float]]:
    """Ideal gap under Euler on the shifted grid ``tau_n = phi_s(n / m)``.

    Each update uses the exact increment ``tau_{n+1} - tau_n`` and the field at
    the true time ``tau_n``:

    ``d_{n+1} = d_n (1 - (tau_{n+1} - tau_n) / (1 - tau_n)) = d_n (1 - tau_{n+1}) / (1 - tau_n)``.

    The product telescopes to ``1 - tau_m = 0``.  Returns ``m + 1`` pairs
    ``(tau_n, d_n / d_0)``.  PROPOSED sampler; it was not run on the checkpoint.
    """
    # The end point is pinned to exactly 1, as a solver grid would be
    # (phi(1) = 1 analytically; the float expression can be off by one ulp).
    taus = [phi(n / m, s) for n in range(m)] + [1.0]
    out = [(taus[0], 1.0)]
    d = 1.0
    for n in range(m):
        d *= 1.0 - (taus[n + 1] - taus[n]) / (1.0 - taus[n])
        out.append((taus[n + 1], d))
    return out


def equivalent_shift_for_faces(n_faces: float, n0: float = PAPER_N0) -> float:
    """``s = 1 / sqrt(N / N_0)``: the paper's schedule in the code's time convention.

    The paper writes the shift with ``sqrt(N / N_0) >= 1``.  Read in the SD3
    convention (``t`` = noise level) and converted to the code's convention
    (``t`` = data fraction) this is ``s = 1 / sqrt(N / N_0)``.  The conversion
    is our reading of the stated intent, not a statement made by the paper.
    """
    return 1.0 / math.sqrt(n_faces / n0)


def shift_table(face_counts: Sequence[int] = (60, 128, 356, 512, 798)) -> list[dict[str, float]]:
    """Rows ``{n_faces, s}`` of the ``s = 1/sqrt(N/32)`` table."""
    return [{"n_faces": n, "s": equivalent_shift_for_faces(n)} for n in face_counts]


def summary_rows(
    m: int = DEFAULT_UPDATES, s: float = DEFAULT_SHIFT
) -> list[dict[str, float | str]]:
    """Scalar constants of the toy model as ``{quantity, value}`` rows."""
    last_t = (m - 1) / m
    return [
        {"quantity": "updates_m", "value": m},
        {"quantity": "shift_s", "value": s},
        {"quantity": "residual_label_shift_euler", "value": euler_residual(m, s)},
        {"quantity": "residual_label_shift_euler_k_form", "value": euler_residual_k_form(m, s)},
        {"quantity": "residual_consistent_shifted_grid", "value": consistent_grid_trajectory(m, s)[-1][1]},
        {"quantity": "residual_unshifted_euler", "value": euler_residual(m, 1.0)},
        {"quantity": "residual_continuous_limit", "value": continuous_gap(1.0, s)},
        {"quantity": "last_step_closure_fraction", "value": last_step_closure(m, s)},
        {"quantity": "last_solver_time", "value": last_t},
        {"quantity": "last_model_time_label", "value": phi(last_t, s)},
        {"quantity": "remaining_model_time_interval", "value": 1.0 - phi(last_t, s)},
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Print the constants of the ideal contraction model."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--updates", "-m", type=int, default=DEFAULT_UPDATES, help="number of Euler updates (default 49)")
    ap.add_argument("--shift", "-s", type=float, default=DEFAULT_SHIFT, help="time shift s (default 0.3)")
    args = ap.parse_args(argv)
    m, s = args.updates, args.shift

    print(f"Ideal copy-contraction model (DERIVED), m = {m} Euler updates, shift s = {s:g}\n")
    print("Label shift phi_s(t) seen by the network at solver time t:")
    for t in (0.5, 0.8, 0.9, 0.95, 0.98):
        print(f"  t = {t:<4g} -> phi = {phi(t, s):.5f}   phi' = {dphi(t, s):.4f}")
    print()
    print(f"Shifted-label Euler residual R_m(s)      : {euler_residual(m, s)!r}")
    print(f"  equivalent k-product form              : {euler_residual_k_form(m, s)!r}")
    print(f"Unshifted Euler residual (s = 1)         : {euler_residual(m, 1.0)!r}")
    print(f"Consistent shifted-grid Euler residual   : {consistent_grid_trajectory(m, s)[-1][1]!r}")
    print(f"Continuous-time limit d(1)/d(0)          : {continuous_gap(1.0, s)!r}")
    print(f"Last-step closure fraction s + (1-s)/m   : {last_step_closure(m, s):.7f}")
    last_t = (m - 1) / m
    print(f"Last solver time {last_t:.5f} -> model label {phi(last_t, s):.8f} "
          f"(remaining model-time interval {1 - phi(last_t, s):.8f})")
    print()
    print("Residual versus number of updates (decays like m^-s for 0 < s < 1):")
    for mm in (49, 100, 200, 1000, 10000):
        print(f"  m = {mm:<6d} R = {euler_residual(mm, s):.5f}")
    print()
    print("Paper schedule in the code's convention, s = 1/sqrt(N/32):")
    for row in shift_table():
        print(f"  N = {row['n_faces']:<4d} s = {row['s']:.2f}")


if __name__ == "__main__":
    main()
