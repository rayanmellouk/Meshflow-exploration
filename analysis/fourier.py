"""Phase coherence of coordinate Fourier features under Gaussian noise (DERIVED).

MeshFlow embeds each coordinate ``p`` as ``[p, sin(2^k p), cos(2^k p)]`` for
octaves ``k = 0 .. 19``: 3 raw + 3 * 2 * 20 = 123 input channels per triangle
corner (CODE: ``get_embedder`` in ``models/utils.py``, ``pe_freq: 20``; this
helper has no factor ``pi``).  For the simplified, *unaligned* interpolation

``X_t = t X_1 + (1 - t) eps``, ``eps ~ N(0, 1)`` independent of ``X_1``,

the Gaussian characteristic function gives the expected phase factor

``A_k(t) = |E[exp(i 2^k (X_t - t X_1)) | X_1]| = exp(-0.5 * (2^k (1 - t))^2)``.

``A_k`` multiplies the expected sine and cosine of the clean scaled coordinate.
It measures expected phase coherence, not mutual information or usefulness of
a channel, and it is not exact for MeshFlow's OT-aligned noise.  The opposite
trend is the sensitivity of a feature to its input, ``sup |d/dx sin(2^k x)| =
2^k``.  A PROPOSED (untested) time-dependent gate ``a_k(t) = A_k(t)`` would
scale that sensitivity to ``2^k a_k(t)``.

Run ``python -m analysis.fourier`` to print the full table.
"""

from __future__ import annotations

import argparse
import math
from typing import Sequence

#: Number of octaves in the public coordinate embedder (k = 0 .. 19).
NUM_OCTAVES = 20
#: Times tabulated in docs/04_fourier.md.
DEFAULT_TIMES: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.98)
#: Raw and total embedded channels of one triangle corner (an xyz triple):
#: 3 raw + 3 coordinates * (sin, cos) * 20 octaves.
RAW_CHANNELS = 3
TOTAL_CHANNELS = RAW_CHANNELS + 3 * 2 * NUM_OCTAVES


def phase_coherence(k: int, t: float) -> float:
    """``A_k(t) = exp(-0.5 * (2^k (1 - t))^2)`` (independent-Gaussian model)."""
    return math.exp(-0.5 * (2.0**k * (1.0 - t)) ** 2)


def period(k: int) -> float:
    """Period ``2 pi / 2^k`` of octave ``k`` in model-coordinate units."""
    return 2.0 * math.pi / 2.0**k


def max_derivative(k: int) -> float:
    """``sup_x |d/dx sin(2^k x)| = 2^k``; also the norm of ``d/dx (sin, cos)``."""
    return 2.0**k


def gated_derivative_scale(k: int, t: float) -> float:
    """Derivative scale ``2^k a_k(t)`` of a feature gated by ``a_k = A_k`` (PROPOSED)."""
    return max_derivative(k) * phase_coherence(k, t)


def channels_in_octaves(k_min: int, k_max: int = NUM_OCTAVES - 1) -> int:
    """Number of sin/cos input channels in octaves ``k_min .. k_max`` (6 per octave)."""
    return 6 * (k_max - k_min + 1)


def table(times: Sequence[float] = DEFAULT_TIMES) -> list[dict[str, float]]:
    """One row per octave: period, ``A_k(t)`` for each time, maximum derivative.

    Keys: ``octave``, ``period``, ``A_t<time>`` (e.g. ``A_t0.98``), ``max_derivative``.
    """
    rows: list[dict[str, float]] = []
    for k in range(NUM_OCTAVES):
        row: dict[str, float] = {"octave": k, "period": period(k)}
        for t in times:
            row[f"A_t{t:g}"] = phase_coherence(k, t)
        row["max_derivative"] = max_derivative(k)
        rows.append(row)
    return rows


def _fmt(x: float) -> str:
    return "0" if x == 0.0 else f"{x:.4g}"


def main(argv: Sequence[str] | None = None) -> None:
    """Print the phase-coherence table as GitHub markdown."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--times", type=float, nargs="+", default=list(DEFAULT_TIMES), help="flow times t")
    args = ap.parse_args(argv)
    times = tuple(args.times)

    print("Phase coherence A_k(t) = exp(-0.5 (2^k (1-t))^2), independent-Gaussian model (DERIVED)")
    print("A printed 0 is floating-point underflow; the factor is strictly positive.\n")
    print("| octave k | period | " + " | ".join(f"t={t:g}" for t in times) + " | max derivative |")
    print("|---:|---:|" + "---:|" * len(times) + "---:|")
    for row in table(times):
        cells = " | ".join(_fmt(row[f"A_t{t:g}"]) for t in times)
        print(f"| {row['octave']} | {row['period']:.4g} | {cells} | {int(row['max_derivative']):,} |")
    print()
    print(f"Octaves 8-19 hold {channels_in_octaves(8)} of {TOTAL_CHANNELS} input channels.")


if __name__ == "__main__":
    main()
