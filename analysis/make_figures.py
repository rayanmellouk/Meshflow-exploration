"""Generate every figure of the repository into ``figures/`` (PNG).

Run from the repository root::

    python -m analysis.make_figures            # all figures
    python -m analysis.make_figures shift_effect fourier_phase_coherence

Inputs are only the archived measurements in ``results/raw`` (through
:mod:`analysis.results`) and the closed-form modules.  No GPU, checkpoint or
MeshFlow code is needed.  The grey subtitle of each figure gives the experiment
and the sample sizes.

Visual system (shared by all figures): opaque white surface so that the
images read on both GitHub themes, one colour-blind-safe categorical palette
used in a fixed order, a single-hue blue ramp for ordered flow times,
hairline grid, text in neutral inks only.
"""

from __future__ import annotations

import argparse
import math
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import contraction, fourier, results, time_sampling  # noqa: E402

FIG_DIR = results.REPO_ROOT / "figures"

# ------------------------------------------------------------------ palette
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"
# Categorical slots, always used in this order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
)
# Single-hue ordinal ramp (light -> dark) for ordered flow times.
RAMP3 = ("#84b9f3", "#257de0", "#0e3d7e")
RAMP5 = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")

THRESHOLD = results.PROXIMITY_THRESHOLD
N_MESHES = 56


def _setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.facecolor": SURFACE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "lines.markeredgecolor": SURFACE,
            "lines.markeredgewidth": 1.2,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK2,
            "legend.handlelength": 1.6,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )


def _figure(ncols: int = 2, width_ratios: Sequence[float] | None = None, height: float = 4.6,
            wspace: float = 0.26, bottom: float = 0.125) -> tuple[Figure, list[Axes]]:
    fig, axes = plt.subplots(
        1, ncols, figsize=(10.0, height), gridspec_kw={"width_ratios": width_ratios, "wspace": wspace}
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=1 - 1.12 / height, bottom=bottom)
    return fig, list(np.atleast_1d(axes))


def _header(fig: Figure, title: str, subtitle: str) -> None:
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.30 / h, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.02, 1 - 0.50 / h, subtitle, fontsize=8.8, color=INK2, ha="left", va="top", linespacing=1.35)


def _save(fig: Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def _late_time_axis(ax: Axes, ticks: Sequence[float], lo: float, hi: float) -> None:
    """x axis that is logarithmic in ``1 - t``: data must be plotted at ``1 - t``."""
    ax.set_xscale("log")
    ax.set_xlim(1 - lo, 1 - hi)  # reversed, so that t increases to the right
    ax.set_xticks([1 - t for t in ticks])
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("flow time t  (0 = noise, 1 = data; axis is logarithmic in 1 − t)")


def _note(ax: Axes, x: float, y: float, text: str, **kw) -> None:
    kw.setdefault("fontsize", 8.8)
    kw.setdefault("color", INK)
    ax.annotate(text, (x, y), **kw)


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


# ---------------------------------------------------------------- 1. shift
def fig_shift_effect() -> None:
    """Experiment D: free generation with and without the label shift s = 0.3."""
    d = results.load_d()
    ref = d[0]
    fig, (ax, bx) = _figure(width_ratios=(1.25, 1.0))
    _header(
        fig,
        "Label-only time shift (s = 0.3): median nearest-corner distance grows about 16×",
        "Experiment D · free generation on the ShapeNet-bench checkpoint, 16 shapes per setting, same seeds, "
        "49 Euler updates, raw output\n(no denoiser, no welding). s = 0.3 is a fixed test value, not the paper's "
        "schedule. Proximity is not validity.",
    )
    key = "frac_slots_below_threshold"
    w = 0.34
    ax.bar(0, 100 * ref[key], w, color=NEUTRAL)
    ax.text(0, 100 * ref[key] + 2, _pct(ref[key], 2), ha="center", va="bottom", fontsize=9)
    centres = {1.0: 1.15, 2.0: 2.3}
    for cfg, x in centres.items():
        for shift, colour, dx in ((0.0, BLUE, -w / 2 - 0.015), (0.3, ORANGE, w / 2 + 0.015)):
            v = results.d_lookup(cfg, shift)[key]
            ax.bar(x + dx, 100 * v, w, color=colour)
            ax.text(x + dx, 100 * v + 2, _pct(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1.15, 2.3])
    ax.set_xticklabels(["real reference\nmeshes", "generated\nCFG 1", "generated\nCFG 2"])
    ax.set_xlim(-0.5, 2.85)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("slots, %")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Slots with a corner of another face within {THRESHOLD:.4f}")
    ax.legend(
        handles=[Patch(color=BLUE, label="no shift (released default)"), Patch(color=ORANGE, label="label shift s = 0.3"),
                 Patch(color=NEUTRAL, label="reference")],
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, columnspacing=1.4, handlelength=1.0,
    )

    mkey = "nearest_other_face_distance_median"
    for i, cfg in enumerate((1.0, 2.0)):
        lo, hi = results.d_lookup(cfg, 0.0)[mkey], results.d_lookup(cfg, 0.3)[mkey]
        bx.plot([i, i], [lo, hi], color=AXIS, lw=2, zorder=1)
        bx.plot(i, lo, "o", color=BLUE, ms=9, zorder=3)
        bx.plot(i, hi, "o", color=ORANGE, ms=9, zorder=3)
        bx.text(i + 0.09, lo, f"{lo:.5f}", va="center", fontsize=9)
        bx.text(i + 0.09, hi * 1.22, f"{hi:.4f}", va="center", fontsize=9)
        bx.text(i - 0.09, math.sqrt(lo * hi), f"×{hi / lo:.1f}", va="center", ha="right", fontsize=11, fontweight="bold")
    bx.axhline(THRESHOLD, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    bx.text(1.47, THRESHOLD * 0.86, f"proximity threshold {THRESHOLD:.4f}", ha="right", va="top", fontsize=8.5, color=INK2)
    bx.set_yscale("log")
    bx.set_ylim(3e-4, 4e-2)
    bx.set_xlim(-0.5, 1.5)
    bx.set_xticks([0, 1])
    bx.set_xticklabels(["generated\nCFG 1", "generated\nCFG 2"])
    bx.grid(axis="x", visible=False)
    bx.set_ylabel("fraction of bounding box (log scale)")
    bx.set_title("Median distance to nearest other-face corner")
    bx.text(0.5, -0.215, "reference meshes: median 0 (cannot be drawn on a log axis)", transform=bx.transAxes,
            ha="center", va="top", fontsize=8.5, color=INK2)
    fig.subplots_adjust(bottom=0.2)
    _save(fig, "shift_effect")


# ---------------------------------------------------------- 2. contraction
def fig_contraction_vs_time() -> None:
    """Experiment A: projection coefficient, gap closed, endpoint estimate error."""
    a = results.load_a()
    x = [1 - r["t"] for r in a]
    last_eval = time_sampling.euler_eval_times()[-1]
    fig, (ax, bx) = _figure(height=5.0)
    _header(
        fig,
        "Copy gaps are closed less and less as the flow approaches the data end",
        f"Experiment A · one forward pass at known OT-aligned states, {N_MESHES} held-out bench meshes × 3 "
        "noise seeds, FP32, pooled over\nreference copy pairs. One released checkpoint; no retraining was done to "
        "isolate the cause.",
    )
    c = [r["projection_coefficient_c"] for r in a]
    g = [r["gap_closed_fraction"] for r in a]
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(0.905, 1.02, "ideal field = 1", fontsize=8.5, color=INK2, va="bottom")
    ax.axvline(1 - last_eval, color=AXIS, lw=1)
    ax.text((1 - last_eval) * 1.1, 1.135, "last Euler evaluation, t = 48/49 ≈ 0.980", fontsize=8.5, color=INK2,
            ha="right", va="center")
    ax.plot(x, c, "-o", color=BLUE, label="projection coefficient c(t)")
    ax.plot(x, g, "-s", color=ORANGE, label="share of the median copy gap closed by the one-step estimate")
    mid = next(r for r in a if r["t"] == 0.5)
    end = a[-1]
    _note(ax, 0.5, mid["gap_closed_fraction"],
          f"t = 0.5\nc = {mid['projection_coefficient_c']:.3f}\ngap closed {_pct(mid['gap_closed_fraction'], 0)}",
          xytext=(0, -66), textcoords="offset points", ha="center", va="center",
          arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8, "shrinkB": 6, "shrinkA": 2})
    _note(ax, 1 - 0.99, end["gap_closed_fraction"],
          f"t = 0.99\nc = {end['projection_coefficient_c']:.3f}\ngap closed {_pct(end['gap_closed_fraction'], 0)}",
          xytext=(1 - 0.925, 0.15), textcoords="data", ha="center", va="center",
          arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8, "shrinkB": 6, "shrinkA": 4})
    _late_time_axis(ax, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("dimensionless (1 = ideal)")
    ax.set_title("Relative velocity between reference copies")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.0)

    e = [r["endpoint_error_median"] for r in a]
    n = [r["no_action_error_median"] for r in a]
    bx.plot(x, n, "-", color=NEUTRAL, marker="D", ms=5, label="no action (keep the input $x_t$)")
    bx.plot(x, e, "-o", color=BLUE, label="one-step endpoint estimate $x_t + (1-t)\\,v$")
    last = a[-1]
    _note(bx, 1 - 0.99, last["endpoint_error_median"],
          f"t = 0.99:\nestimate {last['endpoint_error_median']:.4f}\nno action {last['no_action_error_median']:.4f}",
          xytext=(0, 62), textcoords="offset points", ha="right", va="bottom",
          arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8, "shrinkB": 6, "shrinkA": 2})
    bx.set_yscale("log")
    _late_time_axis(bx, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
    bx.set_ylim(2.5e-3, 0.6)
    bx.set_ylabel("fraction of bounding box (log scale)")
    bx.set_title("Median per-slot position error")
    bx.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=2.0)
    fig.subplots_adjust(bottom=0.26)
    _save(fig, "contraction_vs_time")


# -------------------------------------------------- 3. reference/proximity
def fig_reference_vs_proximity() -> None:
    """Experiment C: any neighbour vs true copy vs nearest-is-copy (not nested events)."""
    rows = results.load_c()
    off = {r["t0"]: r for r in rows if r["shift"] == 0.0}
    on = {r["t0"]: r for r in rows if r["shift"] == 0.3}
    series = (
        ("frac_slots_any_neighbour_below_threshold", BLUE, "any other-face corner within threshold"),
        ("frac_slots_true_copy_below_threshold", ORANGE, "a reference copy within threshold"),
        ("frac_slots_nearest_is_true_copy", AQUA, "nearest other-face corner is a reference copy (any distance)"),
    )
    fig, (ax,) = _figure(ncols=1, height=4.9)
    _header(
        fig,
        "Corners end up near something, but often not near their reference copy",
        f"Experiment C · Euler integration from a known intermediate state at t₀ to t = 1, {N_MESHES} bench "
        "meshes, 1 noise seed, CFG 1, BF16 autocast,\nno post-processing. Three separate per-slot statistics "
        f"(not stacked, not nested); threshold {THRESHOLD:.4f} of the bounding box.\nA nearby non-copy may belong to "
        "a valid alternative triangulation: the reference mesh is not the only correct output.",
    )
    t0s = sorted(off)
    w = 0.25
    for gi, t0 in enumerate(t0s):
        for si, (key, colour, _) in enumerate(series):
            xc = gi + (si - 1) * (w + 0.015)
            v = off[t0][key]
            ax.bar(xc, 100 * v, w, color=colour)
            ax.plot([xc - w / 2 + 0.02, xc + w / 2 - 0.02], [100 * on[t0][key]] * 2, color=INK, lw=1.6,
                    solid_capstyle="butt")
            if gi in (0, len(t0s) - 1):
                ax.text(xc, 100 * v + 1.8, _pct(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(t0s)))
    ax.set_xticklabels([f"t₀ = {t:.2f}" for t in t0s])
    ax.set_xlabel("start time of the integration (later = closer to the clean reference mesh)")
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("slots, %")
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=c, label=lab) for _, c, lab in series]
    handles.append(Line2D([], [], color=INK, lw=1.6, label="same statistic with the label shift s = 0.3"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=2.0,
              handlelength=1.2)
    fig.subplots_adjust(bottom=0.25)
    _save(fig, "reference_vs_proximity")


# --------------------------------------------------------------- 4. fourier
def fig_fourier_phase_coherence() -> None:
    """Analytic phase coherence A_k(t) and derivative scale per octave."""
    ks = list(range(fourier.NUM_OCTAVES))
    times = fourier.DEFAULT_TIMES
    fig, (ax, bx) = _figure()
    _header(
        fig,
        "High Fourier octaves: expected phase coherence ≈ 0 while input sensitivity grows as 2ᵏ",
        "Closed form under independent Gaussian noise (not MeshFlow's OT-aligned noise): "
        "Aₖ(t) = exp(−½ (2ᵏ(1−t))²).\nNot a measurement of the checkpoint (see experiment F for the ablation); "
        "coherence is not information content. The gate is untested.",
    )
    ax.axvspan(7.5, 19.5, color="#f4f4f4", lw=0, zorder=0)
    ax.text(13.5, 1.045, f"octaves 8–19: {fourier.channels_in_octaves(8)} of {fourier.TOTAL_CHANNELS} input channels",
            ha="center", va="bottom", fontsize=8.5, color=INK2)
    for t, colour in zip(times, RAMP5):
        ax.plot(ks, [fourier.phase_coherence(k, t) for k in ks], "-o", color=colour, ms=5, label=f"t = {t:.2f}")
    ax.legend(title="flow time", loc="center right", bbox_to_anchor=(1.0, 0.5), title_fontsize=9)
    a8 = fourier.phase_coherence(8, 0.98)
    _note(ax, 8, a8, f"k = 8, t = 0.98:\n$A_k$ = {a8:.2e}", xytext=(14, 44), textcoords="offset points",
          arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8, "shrinkB": 4}, va="center")
    ax.set_xlim(-0.6, 19.6)
    ax.set_xticks(range(0, 20, 2))
    ax.set_ylim(-0.03, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("octave k  (feature frequency $2^k$)")
    ax.set_ylabel("expected phase coherence $A_k(t)$")
    ax.set_title("Phase coherence per octave")

    bx.plot(ks, [fourier.max_derivative(k) for k in ks], "-", color=INK, lw=2, marker="D", ms=4.5,
            label="ungated: $2^k$")
    for t, colour in zip(times, RAMP5):
        y = [fourier.gated_derivative_scale(k, t) for k in ks]
        pts = [(k, v) for k, v in zip(ks, y) if v >= 1e-9]
        bx.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=colour, ms=4.5)
    bx.set_yscale("log")
    bx.set_ylim(0.5, 4e6)
    bx.set_xlim(-0.6, 19.6)
    bx.set_xticks(range(0, 20, 2))
    _note(bx, 19, 2**19, "$2^{19}$ = 524,288", xytext=(-12, 6), textcoords="offset points", ha="right", va="bottom")
    bx.text(10.6, 3.0, "gated: $2^k A_k(t)$\n(same colours as left)", fontsize=8.8, color=INK2, va="center")
    bx.text(8.2, 2.2e3, "ungated: $2^k$", fontsize=8.8, color=INK2, va="center", ha="right")
    bx.set_xlabel("octave k")
    bx.set_ylabel("derivative scale w.r.t. the coordinate (log)")
    bx.set_title("Input sensitivity per octave")
    _save(fig, "fourier_phase_coherence")


# ----------------------------------------------------------- 5. ideal Euler
def fig_ideal_euler_residual() -> None:
    """Toy model: ideal gap under four time-stepping schemes."""
    m, s = contraction.DEFAULT_UPDATES, contraction.DEFAULT_SHIFT
    # dense near t = 1, where the continuous shifted solution drops steeply
    tt = np.concatenate([np.linspace(0, 0.99, 400), 1 - np.geomspace(1e-2, 1e-7, 300)[1:], [1.0]])
    cont = [contraction.continuous_gap(float(t), s) for t in tt]
    label = contraction.label_shift_euler_trajectory(m, s)
    cons = contraction.consistent_grid_trajectory(m, s)
    resid = label[-1][1]
    fig, (ax, bx) = _figure(width_ratios=(1.15, 1.0), height=5.0)
    _header(
        fig,
        f"With an ideal field, {m} shifted-label Euler updates still leave {100 * resid:.1f}% of a copy gap",
        f"Scalar toy model of the gap between two copies under the ideal relative velocity −d/(1−t); "
        f"s = {s:g}, {m} updates.\nNo network output is involved here; the checkpoint run of the consistent grid is "
        "experiment G.",
    )

    def draw(a: Axes, zoom: bool) -> None:
        a.plot(tt, 1 - tt, "-", color=NEUTRAL, lw=2, label="ideal, no shift:  1 − t")
        a.plot(tt, cont, "-", color=AQUA, lw=2, label="shifted labels, continuous time:  $e^{-(1-s)t}(1-t)^s$")
        a.plot([p[0] for p in label], [p[1] for p in label], "-", color=ORANGE, lw=1.4, marker="o",
               ms=4.5 if zoom else 3.2, markeredgewidth=0.6, label=f"shifted labels, {m} Euler updates (public wrapper)")
        a.plot([p[0] for p in cons], [p[1] for p in cons], ls="none", color=BLUE, marker="D",
               ms=5 if zoom else 3.6, markeredgewidth=0.6,
               label=f"consistent shifted grid $\\tau_n=\\varphi_s(n/{m})$, {m} Euler updates")

    draw(ax, False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time (solver time t; model time τ for the consistent grid)")
    ax.set_ylabel("remaining gap  d / d(0)")
    ax.set_title("Whole trajectory")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=2,
               columnspacing=2.5, handlelength=2.2)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.margins(x=0)
    ax.set_xlim(-0.01, 1.02)

    draw(bx, True)
    bx.set_xlim(0.9, 1.03)
    bx.set_ylim(-0.065, 0.36)
    bx.set_yticks([0, 0.1, 0.2, 0.3])
    bx.set_xticks([0.9, 0.92, 0.94, 0.96, 0.98, 1.0])
    bx.set_xlabel("time (t; τ for the consistent grid)")
    bx.set_title("Last 10% of the trajectory")
    _note(bx, 1.0, resid, f"residual\n{resid:.4f}", xytext=(8, 0), textcoords="offset points", ha="left", va="center",
          fontweight="bold")
    bx.text(0.975, 0.285, f"last update closes only\ns + (1−s)/m = {100 * contraction.last_step_closure(m, s):.1f}%"
            "\nof the remaining gap", fontsize=8.6, color=INK2, ha="center", va="center")
    bx.text(1.0, -0.036, "continuous limit and consistent grid reach 0", fontsize=8.6, color=INK2,
            ha="right", va="center")
    fig.subplots_adjust(bottom=0.27)
    _save(fig, "ideal_euler_residual")


# ----------------------------------------------------------- 6. selectivity
def fig_copy_selectivity() -> None:
    """Experiments B and B2: copy selectivity S and Jacobian norms by source slot."""
    b = results.load_b()
    b2 = results.load_b2()
    fig, (ax, bx) = _figure()
    _header(
        fig,
        "A slot is about as sensitive to its true copy as to the other corners of the copy's face",
        "Experiments B (autograd) and B2 (central finite differences) · 8 bench meshes × 24 targets = 192 "
        "targets, 1 noise seed, FP32.\nS = sensitivity (Frobenius norm of the 3×3 Jacobian) of the target's velocity "
        "to its true copy ÷ mean sensitivity to the two other corners of the copy's face.",
    )
    ticks = (0.5, 0.8, 0.9, 0.95, 0.98)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(1 - 0.47, 1.012, "S = 1: no preference for the copy", fontsize=8.5, color=INK2, va="bottom")
    ax.plot([1 - r["t"] for r in b], [r["selectivity_geomean"] for r in b], "-o", color=BLUE, label="B, autograd Jacobian")
    for delta, colour, marker in ((0.05, ORANGE, "s"), (0.2, AQUA, "^")):
        rr = [r for r in b2 if r["delta_tokens"] == delta]
        ax.plot([1 - r["t"] for r in rr], [r["selectivity_geomean"] for r in rr], "-", marker=marker, color=colour,
                label=f"B2, finite difference δ = {delta:g} token ({rr[0]['delta_box_fraction']:.4f} of box)")
    smin = min(r["selectivity_geomean"] for r in b)
    smax = max(r["selectivity_geomean"] for r in b2)
    ax.text(0.03, 0.05, f"all 15 values lie in [{smin:.3f}, {smax:.3f}]", transform=ax.transAxes, fontsize=8.8,
            color=INK, va="bottom")
    _late_time_axis(ax, ticks, 0.44, 0.9835)
    ax.set_xlabel("flow time t  (axis is logarithmic in 1 − t)")
    ax.set_ylim(0.5, 1.5)
    ax.set_ylabel("copy selectivity S (geometric mean)")
    ax.set_title("Selectivity for the true copy")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))

    series = (
        ("norm_self_median", VIOLET, "D", "the target slot itself"),
        ("norm_other_corners_of_target_face_median", YELLOW, "v", "other corners of the target's face"),
        ("norm_copy_median", BLUE, "o", "true copy (in another face)"),
        ("norm_other_corners_of_copy_face_median", ORANGE, "s", "other corners of the copy's face"),
        ("norm_distant_slot_median", AQUA, "^", "slots of non-adjacent faces (mean)"),
    )
    xs = [1 - r["t"] for r in b]
    for key, colour, marker, lab in series:
        bx.plot(xs, [r[key] for r in b], "-", marker=marker, color=colour, label=lab)
    bx.set_yscale("log")
    bx.set_ylim(4, 2.4e4)
    _late_time_axis(bx, ticks, 0.44, 0.9835)
    bx.set_xlabel("flow time t  (axis is logarithmic in 1 − t)")
    bx.set_ylabel("median Frobenius norm of 3×3 Jacobian (log)")
    bx.set_title("B: autograd sensitivity of the target velocity to …")
    bx.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, labelspacing=0.3)
    _save(fig, "copy_selectivity")


# ------------------------------------------------------- 7. local / global
def fig_local_global_response() -> None:
    """Experiment E: signed follow coefficient per perturbed source group."""
    rows = results.load_e()
    times = (0.5, 0.8, 0.95)
    by = {(r["t"], r["source_group"]): r for r in rows}
    small = (
        ("copy", "one true copy"),
        ("nearby_distinct_vertex", "one nearby distinct vertex"),
        ("distant_vertex", "one distant vertex"),
        ("adjacent_face", "whole vertex-adjacent face"),
        ("nearby_non_adjacent_face", "whole nearby non-adjacent face"),
        ("distant_face", "whole distant face"),
    )
    large = (("self", "the target\nslot itself"), ("all_other_faces", "all other faces\ntogether"))
    fig, (ax, bx) = _figure(width_ratios=(1.5, 1.0), wspace=0.42, height=4.9)
    _header(
        fig,
        "Response to a single other slot or face is more than a hundred times smaller than the self-response",
        "Experiment E · 8 bench meshes × 16 target slots, central finite differences (δ = 0.1 token ≈ 0.019 "
        "of box), FP32, 1 noise seed.\nMean signed follow coefficient trace(J)/3 ± 1 SE; SEs treat perturbations as "
        "independent (optimistic). Controls are not exactly distance-matched.",
    )

    def panel(a: Axes, groups: Sequence[tuple[str, str]], with_n: bool) -> None:
        for gi, (g, lab) in enumerate(groups):
            for ti, (t, colour) in enumerate(zip(times, RAMP3)):
                r = by[(t, g)]
                y = gi + (ti - 1) * 0.24
                a.errorbar(r["follow_mean"], y, xerr=r["follow_se"], fmt="o", color=colour, ms=6.5, elinewidth=1.6,
                           capsize=0, markeredgecolor=SURFACE, markeredgewidth=1.0)
        a.axvline(0, color=INK2, lw=1)
        a.set_yticks(range(len(groups)))
        a.set_yticklabels(
            [f"{lab}\nn = {by[(0.5, g)]['n']}" if with_n else lab for g, lab in groups], fontsize=9, color=INK
        )
        a.set_ylim(len(groups) - 0.45, -0.55)
        a.grid(axis="y", visible=False)

    panel(ax, small, True)
    ax.set_xlim(-0.022, 0.062)
    ax.set_xticks([-0.02, 0.0, 0.02, 0.04, 0.06])
    ax.set_xlabel("follow coefficient trace(J)/3  (positive = follows the displacement)")
    ax.set_title("Perturbing one slot or one face elsewhere")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=c, ms=6.5, label=f"t = {t:g}")
                       for t, c in zip(times, RAMP3)],
              loc="upper right", bbox_to_anchor=(1.0, 0.99), title="flow time", title_fontsize=9)
    panel(bx, large, True)
    bx.set_xlim(-9.6, 1.4)
    bx.set_xlabel("follow coefficient trace(J)/3")
    bx.set_title("Other scale: self, global context")
    for t, dy in zip(times, (-0.24, 0.0, 0.24)):
        r = by[(t, "self")]
        bx.text(r["follow_mean"], 0 + dy - 0.1, f"{r['follow_mean']:.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=8.6)
    for t, dy in zip(times, (-0.24, 0.0, 0.24)):
        r = by[(t, "all_other_faces")]
        bx.text(r["follow_mean"] - 0.35 - r["follow_se"], 1 + dy, f"{r['follow_mean']:+.2f}".replace("-", "−"), ha="right", va="center",
                fontsize=8.6)
    fig.subplots_adjust(left=0.235)
    _save(fig, "local_global_response")


# ------------------------------------------------------- 8. training tail
def fig_training_time_tail() -> None:
    """Logit-normal training density of t versus the 49 Euler evaluation times."""
    tt = np.linspace(0.001, 0.999, 999)
    pdf = np.array([time_sampling.logit_normal_pdf(float(t)) for t in tt])
    ev = time_sampling.euler_eval_times()
    fig, (ax, bx) = _figure(width_ratios=(1.35, 1.0))
    _header(
        fig,
        "Training rarely visits the late times at which the sampler takes its last steps",
        "Released config: logit-normal training times, T = sigmoid(Z), Z ~ N(0, 1), so P(T > a) = 1 − Φ(logit a). "
        "Sampler: Euler on linspace(0, 1, 50),\ni.e. 49 evaluations at n/49. The two densities need not match; "
        "the comparison only shows how thin the training tail is.",
    )
    ax.fill_between(tt, pdf, color="#cce3fd", lw=0)
    ax.plot(tt, pdf, color=BLUE, lw=2)
    ax.vlines(ev, -0.16, -0.04, color=ORANGE, lw=1.3)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.text(0.02, 1.52, "training density of t\n(logit-normal)", fontsize=9, color=INK, va="center")
    ax.plot([0.03], [-0.34], marker="|", color=ORANGE, ms=9, markeredgewidth=1.3, markeredgecolor=ORANGE)
    ax.text(0.05, -0.34, f"the 49 Euler evaluation times, uniform; last one at 48/49 ≈ {ev[-1]:.3f}", fontsize=9,
            color=INK, va="center")
    lines = ["training mass beyond t"]
    for a_ in (0.8, 0.9, 0.95):
        ax.plot([a_, a_], [0, time_sampling.logit_normal_pdf(a_)], color=INK2, lw=0.9)
        lines.append(f"P(T > {a_:g}) = {100 * time_sampling.logit_normal_tail(a_):.2g}%")
    ax.text(0.985, 1.97, lines[0], fontsize=8.8, color=INK2, ha="right", va="top")
    ax.text(0.985, 1.83, "\n".join(lines[1:]), fontsize=9, color=INK, ha="right", va="top", linespacing=1.45)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
    ax.set_ylim(-0.5, 2.05)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("flow time t  (0 = noise, 1 = data)")
    ax.set_ylabel("probability density")
    ax.set_title("Where training samples t, and where Euler evaluates")
    ax.grid(axis="x", visible=False)

    th = (0.5, 0.8, 0.9, 0.95)
    w = 0.36
    for i, a_ in enumerate(th):
        p = time_sampling.logit_normal_tail(a_)
        f = time_sampling.fraction_eval_times_above(a_)
        bx.bar(i - w / 2 - 0.012, 100 * p, w, color=BLUE)
        bx.bar(i + w / 2 + 0.012, 100 * f, w, color=ORANGE)
        bx.text(i - w / 2 - 0.012, 100 * p + 1.2, f"{100 * p:.2g}%", ha="center", va="bottom", fontsize=8.8)
        bx.text(i + w / 2 + 0.012, 100 * f + 1.2, f"{100 * f:.0f}%", ha="center", va="bottom", fontsize=8.8)
    bx.set_xticks(range(len(th)))
    bx.set_xticklabels([f"t > {a_:g}" for a_ in th])
    bx.set_ylim(0, 58)
    bx.set_ylabel("share, %")
    bx.grid(axis="x", visible=False)
    bx.set_title("Share of draws / evaluations above a time")
    bx.legend(handles=[Patch(color=BLUE, label="training draws of t"), Patch(color=ORANGE, label="Euler evaluation times")],
              loc="upper right", handlelength=1.0)
    _save(fig, "training_time_tail")


# ------------------------------------------------------ 9. error coherence
def fig_error_coherence() -> None:
    """Experiment A: error coherence kappa by pair type and by clean distance."""
    k = results.load_a_kappa()
    kd = results.load_a_kappa_by_distance()
    fig, (ax, bx) = _figure(width_ratios=(1.0, 1.05), wspace=0.3)
    _header(
        fig,
        "Nearby distinct vertices share endpoint errors as much as reference copies do",
        f"Experiment A · {N_MESHES} bench meshes × 3 noise seeds, FP32. κ = E‖e₁ − e₂‖² / E(‖e₁‖² + ‖e₂‖²) "
        "for the one-step endpoint errors of a pair:\n0 = identical errors, 1 = uncorrelated. Distances are in the clean reference "
        "geometry; no causal claim.",
    )
    groups = (
        ("random_pairs", NEUTRAL, "D", "random pairs"),
        ("edge_neighbours", ORANGE, "s", "edge neighbours"),
        ("same_triangle", AQUA, "^", "same triangle"),
        ("copies", BLUE, "o", "reference copies"),
    )
    for g, colour, marker, lab in groups:
        rr = [r for r in k if r["pair_group"] == g]
        ax.plot([1 - r["t"] for r in rr], [r["kappa"] for r in rr], "-", marker=marker, color=colour, label=lab)
    _late_time_axis(ax, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
    ax.set_xlabel("flow time t  (axis is logarithmic in 1 − t)")
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("error coherence κ  (lower = more shared)")
    ax.set_title("By pair type")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.2, labelspacing=0.35)

    times = (0.5, 0.9, 0.98)
    labels = ["copies\n(distance 0)"]
    for t, colour in zip(times, RAMP3):
        rr = sorted((r for r in kd if r["t"] == t), key=lambda r: r["bin_index"])
        if len(labels) == 1:
            labels += [f"{r['dist_lo']:g}–{r['dist_hi']:g}" for r in rr[1:]]
        bx.plot([0.18 * (times.index(t) - 1)], [rr[0]["kappa"]], "o", color=colour, ms=7.5)
        bx.plot(range(1, len(rr)), [r["kappa"] for r in rr[1:]], "-o", color=colour, label=f"t = {t:g}")
    bx.axvline(0.5, color=AXIS, lw=0.8)
    bx.set_xticks(range(len(labels)))
    bx.set_xticklabels(labels, fontsize=8.2)
    bx.set_xlim(-0.5, len(labels) - 0.5)
    bx.set_ylim(0, 0.65)
    bx.set_xlabel("distinct vertices: clean distance (fraction of box)", x=0.58)
    bx.set_ylabel("error coherence κ")
    bx.grid(axis="x", visible=False)
    bx.set_title("Copies vs distinct pairs, by clean distance")
    bx.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0), title="flow time", title_fontsize=9)
    fig.subplots_adjust(bottom=0.16)
    _save(fig, "error_coherence")


def fig_fourier_ablation() -> None:
    """Experiment F: what the released network does when Fourier octaves are removed."""
    rows = results.load_f()
    times = sorted({r["t"] for r in rows})
    fig, (ax, bx) = _figure(height=5.0)
    _header(
        fig,
        "Zeroing Fourier octaves 4–19 changes the released network's output by under 2%",
        f"Experiment F · same states as experiment A ({N_MESHES} held-out bench meshes × 3 noise seeds, "
        "FP32), octaves rescaled before the embedder MLP.\nThe network was never trained with these ablations: this "
        "shows what the released weights use, not what a gated model would learn.",
    )
    ks = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    for t, col in zip((0.5, 0.9, 0.99), RAMP3):
        y = [results.f_lookup(t, f"lowpass{k}")["relative_velocity_change_vs_released"] for k in ks]
        ax.plot(ks, y, color=col, marker="o", label=f"t = {t:g}")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 3)
    ax.set_xticks(ks)
    ax.axhline(0.02, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(16.2, 0.023, "2%", fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax.axvspan(3.5, 16.5, color="#f3f3f3", zorder=0)
    ax.text(10, 0.35, "keeping only octaves 0–3\n(27 of 123 channels)\nchanges the velocity by 0.3–1.9%",
            fontsize=8.5, color=INK2, ha="center", va="center")
    ax.set_xlabel("number of lowest octaves kept (octaves ≥ this index are zeroed)")
    ax.set_ylabel("relative change of predicted velocity")
    ax.set_title("Velocity change when high octaves are zeroed")
    ax.legend(loc="lower left")

    series = [("none", "released model (all 20 octaves)", INK, "o"),
              ("lowpass4", "octaves 0–3 only", BLUE, "s"),
              ("lowpass2", "octaves 0–1 only", ORANGE, "D"),
              ("lowpass0", "raw coordinates only", MAGENTA, "v"),
              ("gate1", "analytic gate $a_k(t)$", AQUA, "^")]
    for name, label, col, mk in series:
        y = [results.f_lookup(t, name)["gap_closed_fraction"] for t in times]
        bx.plot([1 - t for t in times], y, color=col, marker=mk, label=label,
                lw=2.6 if name == "none" else 1.8, zorder=2 if name == "none" else 3,
                ls="-" if name in ("none", "lowpass2", "lowpass0") else (0, (3, 2)))
    bx.axhline(0.0, color=AXIS, lw=1)
    _late_time_axis(bx, [0.5, 0.8, 0.9, 0.95, 0.98, 0.99], 0.45, 0.992)
    bx.set_ylabel("share of the median copy gap closed in one step")
    bx.set_title("Copy-gap closure under each ablation")
    bx.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0))
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "fourier_ablation")


def fig_fourier_jacobian() -> None:
    """Experiment F: autograd Jacobian norms with and without the high octaves."""
    ts = [0.5, 0.8, 0.9, 0.95, 0.98]
    fd = {r["t"]: r for r in results.load_b2() if abs(r["delta_tokens"] - 0.05) < 1e-9}
    fd_keys = ("norm_self_median", "norm_copy_median")
    fig, axes = _figure(height=5.0)
    _header(
        fig,
        "Without octaves 8–19, autograd sensitivity drops to the finite-difference level",
        "Experiment F · autograd Jacobian norms of experiment B (8 bench meshes × 24 targets, FP32), "
        "recomputed with Fourier octaves zeroed in the\nreleased network; finite differences are experiment B2 "
        "(step 0.05 token). Median Frobenius norm of the 3×3 block, model units.",
    )
    series = [("none", "autograd, released model", INK, "o", "-"),
              ("lowpass14", "autograd, octaves 0–13", ORANGE, "D", "-"),
              ("lowpass8", "autograd, octaves 0–7", BLUE, "s", "-"),
              ("gate1", "autograd, analytic gate", AQUA, "^", (0, (3, 2)))]
    panels = [("jac_norm_self_median", fd_keys[0], "Response of a slot to its own coordinates"),
              ("jac_norm_copy_median", fd_keys[1], "Response of a slot to its reference copy")]
    for ax, (key, fkey, title) in zip(axes, panels):
        for name, label, col, mk, ls in series:
            y = [results.f_jacobian_lookup(t, name)[key] for t in ts]
            ax.plot([1 - t for t in ts], y, color=col, marker=mk, ls=ls, label=label)
        ax.plot([1 - t for t in ts], [fd[t][fkey] for t in ts], color=MAGENTA, marker="x", ls="none",
                markersize=9, markeredgecolor=MAGENTA, markeredgewidth=2, label="finite differences (B2)", zorder=5)
        ax.set_yscale("log")
        _late_time_axis(ax, ts, 0.45, 0.985)
        ax.set_title(title)
    axes[0].set_ylabel("median Jacobian block norm (log scale)")
    r0, r1 = (results.f_jacobian_lookup(0.5, n)["jac_norm_self_median"] for n in ("none", "lowpass8"))
    axes[0].text(1 - 0.5, (r0 * r1) ** 0.5, f"  ×{r0 / r1:.0f}", fontsize=10, fontweight="bold", color=INK, va="center")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.72))
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "fourier_jacobian")


def fig_consistent_shift() -> None:
    """Experiment G: label-only shift against the consistent shifted grid, on the released network."""
    gen = results.load_g_generation()
    per = results.load_g_per_shape()
    shifts = sorted({r["shift"] for r in gen if r["sampler"] != "label"})
    fig, (ax, bx) = _figure(height=5.0)
    _header(
        fig,
        "Shifting the integration grid with the labels removes the damage of the label-only shift",
        "Experiment G · free generation, 16 shapes, 49 Euler updates, released checkpoint (EMA), BF16. "
        "Distance from each generated corner to the\nnearest corner of another face, bounding-box units. "
        "s = 1 is the unshifted sampler. Proximity is not a mesh-quality metric.",
    )

    def row(sampler: str, s: float, cfg: float) -> dict:
        return results.g_generation_lookup("none" if abs(s - 1) < 1e-9 else sampler, s, cfg)

    for cfg, col, mk in ((1.0, BLUE, "o"), (2.0, ORANGE, "s")):
        ax.plot(shifts, [row("consistent", s, cfg)["nearest_other_face_median"] for s in shifts],
                color=col, marker=mk, label=f"consistent grid, CFG {cfg:g}")
        lab = [r for r in gen if r["sampler"] == "label" and r["cfg"] == cfg]
        ax.plot([r["shift"] for r in lab], [r["nearest_other_face_median"] for r in lab], color=col, marker=mk,
                ls="none", markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.8,
                markersize=12 if cfg == 1.0 else 7,
                label=f"label-only shift, CFG {cfg:g}")
    ax.axhline(THRESHOLD, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(3.0, THRESHOLD * 0.93, "proximity threshold", fontsize=8.5, color=INK2, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(shifts)
    ax.set_xticklabels([f"{s:g}" for s in shifts])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(4e-4, 3e-2)
    ax.set_xlabel("shift parameter s (log scale)")
    ax.set_ylabel("median nearest-other-face distance (log scale)")
    ax.set_title("Pooled median distance")
    ax.legend(loc="upper right")

    base = {r["shape_index"]: r["nearest_other_face_median"] for r in per
            if r["sampler"] == "none" and r["cfg"] == 1.0}
    cons = [s for s in shifts if abs(s - 1) > 1e-9]
    for i, s in enumerate(cons):
        rs = sorted(r["nearest_other_face_median"] / base[r["shape_index"]] for r in per
                    if r["sampler"] == "consistent" and abs(r["shift"] - s) < 1e-9 and r["cfg"] == 1.0)
        xs = [i + 0.22 * ((j % 5) - 2) / 2 for j in range(len(rs))]
        bx.plot(xs, rs, ls="none", marker="o", color=BLUE, alpha=0.55, markersize=5.5)
        med = results.g_generation_lookup("consistent", s, 1.0)["median_per_shape_ratio_to_unshifted"]
        bx.plot([i - 0.32, i + 0.32], [med, med], color=INK, lw=2.2)
        n = results.g_generation_lookup("consistent", s, 1.0)["n_shapes_median_below_unshifted"]
        bx.text(i, 0.275, f"{n}/16", fontsize=9, color=INK2, ha="center")
    bx.axhline(1.0, color=AXIS, lw=1.2)
    bx.set_yscale("log")
    bx.set_ylim(0.25, 4.5)
    bx.set_yticks([0.5, 1, 2, 4])
    bx.set_yticklabels(["0.5", "1", "2", "4"])
    bx.yaxis.set_minor_formatter(NullFormatter())
    bx.set_xticks(range(len(cons)))
    bx.set_xticklabels([f"{s:g}" for s in cons])
    bx.set_xlabel("shift s, consistent grid, CFG 1 (n/16: shapes below 1)")
    bx.set_ylabel("per-shape median distance ÷ unshifted (same seed)")
    bx.set_title("Per shape, relative to the unshifted sampler")
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "consistent_shift")


def fig_interpretability() -> None:
    """Experiment H: attention locality, attention knockouts and copy-identity probes."""
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.36)
    _header(
        fig,
        "Inside the transformer: local attention, no single necessary layer, weak copy identity",
        f"Experiment H · released checkpoint, {N_MESHES} held-out bench meshes, one noise seed, FP32. "
        "Linear probes: fitted on 42 meshes,\nscored on 14 others. A probe shows what is linearly readable "
        "from activations, not what the network uses.",
    )
    t = 0.8
    summ = results.h_attention_layer_summary(t)
    layers = [r["layer"] for r in summ]
    for name, label, col in (("vertex_adjacent", "vertex-adjacent faces", BLUE),
                             ("nearest_clean_nonadjacent", "nearest non-adjacent", ORANGE)):
        ax.plot(layers, [r[f"lift_{name}_mean"] for r in summ], color=col, marker="o", label=f"{label}: head mean")
        ax.plot(layers, [r[f"lift_{name}_max"] for r in summ], color=col, marker="o", ls=(0, (3, 2)), lw=1.4,
                markersize=4, label="strongest head")
    ax.axhline(1.0, color=AXIS, lw=1.2)
    ax.set_xticks(layers[::2])
    ax.set_xlabel("layer")
    ax.set_ylabel("attention mass ÷ uniform")
    ax.set_title(f"Attention is local (t = {t:g})")
    ax.legend(loc="upper left", fontsize=7.8, handlelength=1.3)
    ax.set_ylim(0, 17)

    names = [f"layer{i}" for i in range(12)]
    for tt, col in zip((0.5, 0.8, 0.95), RAMP3):
        base = results.h_knockout_lookup(tt, "none")["gap_closed_fraction"]
        bx.plot(range(12), [results.h_knockout_lookup(tt, n)["gap_closed_fraction"] for n in names], color=col,
                marker="o", label=f"t = {tt:g}")
        bx.plot([-0.4, 11.4], [base, base], color=col, lw=1, ls=(0, (4, 3)))
        allv = results.h_knockout_lookup(tt, "all")["gap_closed_fraction"]
        bx.plot([12.6], [allv], color=col, marker="X", markersize=9, ls="none")
    bx.set_xticks(list(range(12)) + [12.6])
    bx.set_xticklabels([str(i) if i % 2 == 0 else "" for i in range(12)] + ["all"])
    bx.set_ylim(0, 1)
    bx.set_xlabel("layer with attention zeroed")
    bx.set_ylabel("share of copy gap closed in one step")
    bx.set_title("Knockouts (dashes: intact)")
    bx.legend(loc="lower left", fontsize=8.5)

    depths = list(range(13))
    for tt, col in zip((0.5, 0.8, 0.95), RAMP3):
        for neg, ls, mk in (("matched_noisy_distance", "-", "o"), ("nearest_in_endpoint_estimate", (0, (3, 2)), "s")):
            cx.plot(depths, [results.h_probe_copy_lookup(tt, neg, "residual_stream_probe", d) for d in depths],
                    color=col, ls=ls, marker=mk, markersize=4.5, lw=1.7)
    cx.axhline(0.5, color=AXIS, lw=1.2)
    cx.text(12, 0.505, "chance", fontsize=8.5, color=INK2, ha="right", va="bottom")
    cx.set_ylim(0.45, 1.0)
    cx.set_xticks(depths[::2])
    cx.set_xlabel("blocks before the probe")
    cx.set_ylabel("AUC on held-out meshes")
    cx.set_title("Copy-identity probe")
    handles = [Line2D([], [], color=c, lw=2, label=f"t = {tt:g}") for tt, c in zip((0.5, 0.8, 0.95), RAMP3)]
    handles += [Line2D([], [], color=INK2, marker="o", lw=1.7, label="distance-matched negatives"),
                Line2D([], [], color=INK2, marker="s", ls=(0, (3, 2)), lw=1.7,
                       label="hardest negatives")]
    cx.legend(handles=handles, loc="upper right", fontsize=7.8, handlelength=1.6)
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "interpretability")


def fig_sampler_benchmark() -> None:
    """Experiment I: step-count sweep of three samplers, mesh statistics after welding and upstream 1-NNA."""
    steps = (8, 12, 16, 24, 32, 49)
    L = results.i_summary_lookup
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.34)
    _header(
        fig,
        "Fewer steps cost connectivity, not shape; the consistent grid recovers part of it",
        f"Experiment I · released checkpoint, {N_MESHES} shapes per run, 5 seeds (mean ± s.d.), BF16. "
        "Manifold edges: share of edges with exactly two\nfaces after welding corners within 0.002 box units. "
        "1-NNA: upstream evaluation code, 2048 surface points, against the 56 test meshes.",
    )
    series = (("none", 1.0, INK2, "o", "unshifted"), ("consistent", 0.5, ORANGE, "s", "consistent grid, s = 0.5"),
              ("consistent", 0.3, BLUE, "o", "consistent grid, s = 0.3"))
    for axis, cfg in ((ax, 1.0), (bx, 2.0)):
        for mode, s, col, mk, label in series:
            rows = [L(mode, s, m, cfg) for m in steps]
            axis.errorbar(steps, [r["manifold_edges_r0.002_mean"] for r in rows],
                          yerr=[r["manifold_edges_r0.002_std"] for r in rows],
                          color=col, marker=mk, capsize=2.5, elinewidth=1.1, label=label)
        ref = L("none", 1.0, 49, cfg)["manifold_edges_r0.002_mean"]
        axis.axhline(ref, color=INK2, lw=1, ls=(0, (4, 3)))
        axis.text(8, ref + 0.012, "unshifted, 49 updates", fontsize=8.2, color=INK2, ha="left", va="bottom")
        axis.set_xscale("log")
        axis.set_xticks(steps)
        axis.set_xticklabels([str(m) for m in steps])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.minorticks_off()
        axis.set_ylim(0, 0.72)
        axis.set_xlabel("Euler updates")
        axis.set_title(f"Manifold edges after welding, CFG {cfg:g}")
    ax.set_ylabel("share of manifold edges (test meshes: 0.94)")
    ax.legend(loc="lower right", fontsize=8.2)

    cfg = 1.0
    draws = [r["one_nna_cd"] for r in results.load_i_reference_distribution()]
    cx.axhspan(min(draws), max(draws), color=GRID, zorder=0)
    cx.text(49, min(draws) + 0.008, "56 training meshes, 5 draws", fontsize=8.2, color=INK2, ha="right",
            va="bottom")
    for mode, s, col, mk, label in series[:1] + series[2:]:
        rows = [L(mode, s, m, cfg) for m in steps]
        cx.errorbar(steps, [r["one_nna_cd_mean"] for r in rows], yerr=[r["one_nna_cd_std"] for r in rows],
                    color=col, marker=mk, capsize=2.5, elinewidth=1.1, label=label)
    lab = [L("label", 0.3, m, cfg) for m in (12, 24, 49)]
    cx.errorbar((12, 24, 49), [r["one_nna_cd_mean"] for r in lab], yerr=[r["one_nna_cd_std"] for r in lab],
                color=MAGENTA, marker="D", capsize=2.5, elinewidth=1.1, label="label-only shift, s = 0.3")
    cx.axhline(0.5, color=AXIS, lw=1.2)
    cx.set_xscale("log")
    cx.set_xticks(steps)
    cx.set_xticklabels([str(m) for m in steps])
    cx.minorticks_off()
    cx.set_ylim(0.36, 0.9)
    cx.set_xlabel("Euler updates")
    cx.set_ylabel("1-NNA (0.5 is ideal, lower is better)")
    cx.set_title("Shape distribution, CFG 1")
    cx.legend(loc="upper left", fontsize=8.2)
    fig.subplots_adjust(bottom=0.12)
    _save(fig, "sampler_benchmark")


def fig_connectivity_head() -> None:
    """Experiment J: train/test gap of the frozen model, nearest training mesh, and welding scores."""
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.36)
    _header(
        fig,
        "The model reproduces its training meshes; a learned welding head adds little",
        f"Experiment J · released checkpoint, frozen. Left and right: sampler brought to its end from a noised "
        f"reference mesh, {N_MESHES} test meshes × 3 noise draws\nand 50 training-split meshes × 2. "
        "Middle: Chamfer distance (2048 points) to the nearest of the 499 training meshes.",
    )
    conds = (("last_step", "last step\nonly"), ("rollout_from_0.5", "from t = 0.5"),
             ("rollout_from_0.5_consistent_s0.5", "from t = 0.5,\nconsistent grid"))
    w = 0.36
    for k, (split, col, label) in enumerate((("train_split_heldout", BLUE, "training-split meshes"),
                                             ("test", ORANGE, "test meshes"))):
        vals = [results.j_regime_lookup(c, split)["copy_gap_median"] for c, _ in conds]
        xs = [i + (k - 0.5) * w for i in range(len(conds))]
        ax.bar(xs, vals, width=w, color=col, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v * 1.12, f"{v:.4f}" if v < 0.01 else f"{v:.3f}", ha="center", va="bottom", fontsize=7.6,
                    color=INK2)
    ax.axhline(THRESHOLD, color=INK2, lw=1, ls=(0, (4, 3)), label="paper's merge radius")
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 0.4)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([lab for _, lab in conds], fontsize=8.4)
    ax.set_ylabel("median distance between copies (box units)")
    ax.set_title("Copy gap at the end of sampling")
    ax.legend(loc="upper left", fontsize=8.2)

    vals = results.j_nearest_values()
    bins = np.linspace(0.004, 0.05, 36)
    for name, col, label, fill in (("train_self_resampled", NEUTRAL, "training mesh vs itself, resampled", True),
                                   ("generated_none", BLUE, "generated (5 × 56)", False),
                                   ("test", ORANGE, "test meshes", False),
                                   ("train_leave_one_out", INK2, "training meshes, leave-one-out", False)):
        bx.hist(np.clip(vals[name], bins[0], bins[-1]), bins=bins, density=True, histtype="stepfilled" if fill else "step",
                color=GRID if fill else col, edgecolor=NEUTRAL if fill else col, lw=1.6, label=label)
    bx.set_xlabel("Chamfer distance to nearest training mesh")
    bx.set_ylabel("density")
    bx.set_yticks([])
    bx.set_ylim(0, bx.get_ylim()[1] * 1.45)
    bx.set_title("Generated shapes vs the training set")
    bx.legend(loc="upper right", fontsize=7.8)

    T = results.j_test_lookup
    methods = (("fixed", "radius_paper", NEUTRAL, "paper's radius"), ("crossfit", "radius_tuned", INK2, "best radius"),
               ("crossfit", "geo", AQUA, "head, geometry only"), ("crossfit", "geo+feat8", BLUE, "+ block 8 features"),
               ("crossfit", "geo+feat12", VIOLET, "+ block 12 features"))
    w = 0.16
    for k, (protocol, method, col, label) in enumerate(methods):
        rows = [T(c, protocol, method) for c, _ in conds[:2]]
        xs = [i + (k - 2) * w for i in range(2)]
        cx.bar(xs, [r["f1_mean"] for r in rows], width=w, color=col, label=label,
               yerr=[r["f1_std"] or 0.0 for r in rows], error_kw=dict(elinewidth=1, capsize=2, ecolor=INK))
    cx.set_xticks(range(2))
    cx.set_xticklabels(["last step only", "from t = 0.5"], fontsize=8.6)
    cx.set_ylim(0, 0.8)
    cx.set_ylabel("pair F1 of the welded vertices (1 = reference)")
    cx.set_title("Welding on test meshes")
    cx.legend(loc="upper right", fontsize=7.8)
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "connectivity_head")


def fig_training_meshes() -> None:
    """Experiment K: parts A, B and C on training meshes against the archived test-mesh runs."""
    L = results.k_lookup
    a, b, c = results.load_k_onestep(), results.load_k_jacobian(), results.load_k_integration()
    ts = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
    x = [1 - t for t in ts]
    sets = (("test", ORANGE, "s", "test meshes"), ("training", BLUE, "o", "training meshes"))
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.36)
    _header(
        fig,
        "On its training meshes the model is close to the ideal field, and still not copy-selective",
        f"Experiment K · the code of experiments A, B and C, unchanged, on {N_MESHES} training meshes "
        f"against the archived runs on the {N_MESHES} test meshes.\nA: 3 noise seeds, FP32. "
        "B: 8 meshes with at most 300 faces, autograd. C: Euler integration from a known state, BF16.",
    )
    for name, col, mk, label in sets:
        ax.plot(x, [L(a, name, t=t)["projection_coefficient_c"] for t in ts], color=col, marker=mk, label=label)
        bx.plot(x, [L(a, name, t=t)["endpoint_error_median"] for t in ts], color=col, marker=mk, label=label)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    _late_time_axis(ax, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
    ax.set_xlabel("flow time t (log scale in 1 − t)")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("projection coefficient c(t) (1 = ideal)")
    ax.set_title("Contraction between copies")
    ax.legend(loc="lower left", fontsize=8.4)
    bx.plot(x, [L(a, "test", t=t)["no_action_error_median"] for t in ts], color=NEUTRAL, marker="D", ms=4.5,
            label="no action (keep $x_t$)")
    bx.set_yscale("log")
    _late_time_axis(bx, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
    bx.set_xlabel("flow time t (log scale in 1 − t)")
    bx.set_ylim(3e-4, 0.6)
    bx.set_ylabel("median error of the one-step estimate (box units)")
    bx.set_title("Endpoint estimate")
    bx.legend(loc="upper right", fontsize=8.2)

    t0s = (0.5, 0.8, 0.9, 0.95)
    w = 0.36
    for k, (name, col, _, label) in enumerate(sets):
        vals = [L(c, name, t0=t)["frac_slots_nearest_is_true_copy"] for t in t0s]
        xs = [i + (k - 0.5) * w for i in range(len(t0s))]
        cx.bar(xs, vals, width=w, color=col, label=f"nearest corner is a true copy, {label.split()[0]}")
        for xx, v in zip(xs, vals):
            cx.text(xx, v - 0.02, f"{v:.2f}", ha="center", va="top", fontsize=7.6, color="white")
    for name, col, mk, label in sets:
        cx.plot(range(len(t0s)), [L(b, name, t=t)["selectivity_geomean"] for t in t0s], color=INK if name == "training" else INK2,
                marker=mk, ls=(0, (3, 2)), lw=1.4, ms=5, label=f"copy selectivity (B), {label.split()[0]}")
    cx.set_xticks(range(len(t0s)))
    cx.set_xticklabels([f"{t:g}" for t in t0s])
    cx.set_ylim(0, 1.45)
    cx.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    cx.set_xlabel("start time t₀ (bars) · time t (lines)")
    cx.set_ylabel("share of corners (bars) · selectivity, 1 = none (lines)")
    cx.set_title("Outcome against mechanism")
    cx.legend(loc="upper left", fontsize=7.4)
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "training_meshes")


def fig_cross_checkpoint() -> None:
    """Experiment L: parts A, B and C on every released checkpoint, test against training meshes."""
    L = results.l_lookup
    a, b, c = results.load_l_onestep(), results.load_l_jacobian(), results.load_l_integration()
    cats = results.l_categories()
    cols = dict(zip(("bench", "lamp", "chair", "table"), (BLUE, VIOLET, ORANGE, GREEN)))
    ts = (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
    x = [1 - t for t in ts]
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.36)
    sizes = ", ".join(f"{k} {results.l_split_size(k, 'training'):,}" for k in cats)
    _header(
        fig,
        "The train/test gap is in every released checkpoint; copy selectivity is in none",
        f"Experiment L · the code of experiments A, B and C on {N_MESHES} test and {N_MESHES} training meshes per "
        f"checkpoint.\nTraining meshes passing the face-count filter: {sizes}. Solid: test meshes, dashed: training meshes.",
    )
    for k in cats:
        for meshes, ls, mk in (("test", "-", "o"), ("training", (0, (4, 2)), "s")):
            ax.plot(x, [L(a, k, meshes, t=t)["projection_coefficient_c"] for t in ts], color=cols[k], ls=ls,
                    marker=mk, ms=3.6, lw=1.5, label=f"{k}, {meshes}")
            bx.plot(x, [L(a, k, meshes, t=t)["endpoint_error_median"] for t in ts], color=cols[k], ls=ls,
                    marker=mk, ms=3.6, lw=1.5)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (1, 2)))
    for axis in (ax, bx):
        _late_time_axis(axis, (0.1, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99), 0.07, 0.992)
        axis.set_xlabel("flow time t (log scale in 1 − t)")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("projection coefficient c(t) (1 = ideal)")
    ax.set_title("Contraction between copies")
    ax.legend(loc="lower left", fontsize=7.2, ncol=1)
    bx.set_yscale("log")
    bx.set_ylim(3e-4, 0.3)
    bx.set_ylabel("median error of the one-step estimate (box units)")
    bx.set_title("Endpoint estimate")

    w = 0.36
    for i, k in enumerate(cats):
        for j, (meshes, alpha) in enumerate((("test", 1.0), ("training", 0.45))):
            v = L(c, k, meshes, t0=0.5)["frac_slots_nearest_is_true_copy"]
            cx.bar(i + (j - 0.5) * w, v, width=w, color=cols[k], alpha=alpha)
            cx.text(i + (j - 0.5) * w, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, color=INK)
        for meshes, mk in (("test", "o"), ("training", "s")):
            sel = [L(b, k, meshes, t=t)["selectivity_geomean"] for t in (0.5, 0.8, 0.9, 0.95, 0.98)]
            cx.plot([i + (-0.5 if meshes == "test" else 0.5) * w] * len(sel), sel, ls="none", marker=mk, ms=4,
                    color=INK, mfc="white", mec=INK, mew=1.1, zorder=5)
    cx.axhline(1.0, color=INK2, lw=1, ls=(0, (1, 2)))
    cx.set_xticks(range(len(cats)))
    cx.set_xticklabels(cats)
    cx.set_ylim(0, 1.45)
    cx.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    cx.set_ylabel("share of corners (bars) · selectivity, 1 = none (markers)")
    cx.set_title("Outcome against mechanism")
    cx.text(0.03, 0.97, "bars: nearest corner is a true copy after\nintegrating from t₀ = 0.5\n(dark: test meshes, light: training)\n"
            "markers: copy selectivity at five times", transform=cx.transAxes, fontsize=7.4, va="top", color=INK2)
    fig.subplots_adjust(bottom=0.14)
    _save(fig, "cross_checkpoint")


def fig_coupling_adapter() -> None:
    """Experiment M: adapters on the frozen table checkpoint, with and without a corner-to-corner channel."""
    L = results.m_lookup
    one, integ, sel = results.load_m_onestep(), results.load_m_integration(), results.load_m_selectivity()
    n = L(one, t=0.5, method="base")["n_meshes"]
    ts = (0.5, 0.8, 0.9, 0.95, 0.98)
    x = [1 - t for t in ts]
    fig, (ax, bx, cx) = _figure(ncols=3, height=5.2, wspace=0.36)
    _header(
        fig,
        "A corner-to-corner channel closes the gaps between copies without identifying them",
        f"Experiment M · frozen table checkpoint with a 427k-parameter adapter on its endpoint estimate, fitted on 386 unseen "
        f"meshes and scored on {n} others.\nCoupled: each corner attends to its 32 nearest corners of other faces. Local: "
        "the same module restricted to the corner's own face.",
    )
    lines = (("base", INK, "o", "-", "frozen network"), ("rescale", NEUTRAL, "D", (0, (1, 2)), "scalar rescale of $x_t$"),
             ("oracle", INK2, "v", (0, (4, 2)), "true copies averaged"),
             ("local_nofeat", AQUA, "s", (0, (4, 2)), "local, no network features"),
             ("coupled_nofeat", YELLOW, "o", (0, (4, 2)), "coupled, no network features"),
             ("local_s0", BLUE, "s", "-", "local adapter"), ("coupled_s0", ORANGE, "o", "-", "coupled adapter"))
    for m, col, mk, ls, label in lines:
        ax.plot(x, [L(one, t=t, method=m)["endpoint_error_median"] for t in ts], color=col, marker=mk, ls=ls, ms=4.2,
                lw=1.5, label=label)
    ax.set_yscale("log")
    _late_time_axis(ax, ts, 0.42, 0.984)
    ax.set_xlabel("flow time t (log scale in 1 − t)")
    ax.set_ylim(1.8e-3, 0.25)
    ax.set_ylabel("median error of the one-step estimate (box units)")
    ax.set_title("Position error on unseen meshes")
    ax.legend(loc="lower left", fontsize=7.2)

    methods = (("base", INK, "frozen"), ("local_s0", BLUE, "local"), ("coupled_s0", ORANGE, "coupled"),
               ("local_weld", AQUA, "local\n+ weld"), ("coupled_weld", MAGENTA, "coupled\n+ weld"))
    metrics = (("frac_copy_pairs_below_threshold", "copy pairs\nwithin\nradius"),
               ("frac_slots_nearest_is_true_copy", "nearest\ncorner is a\ntrue copy"),
               ("degenerate_faces_r0.002", "collapsed\nfaces after a\n0.002 weld"))
    w = 0.16
    for j, (m, col, label) in enumerate(methods):
        vals = [L(integ, t0=0.5, method=m)[f] for f, _ in metrics]
        xs = [i + (j - 2) * w for i in range(len(metrics))]
        bx.bar(xs, vals, width=w, color=col, label=label.replace("\n", " "))
        for xx, v in zip(xs, vals):
            bx.text(xx, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK, rotation=90)
    bx.set_xticks(range(len(metrics)))
    bx.set_xticklabels([lab for _, lab in metrics], fontsize=8)
    bx.set_ylim(0, 0.85)
    bx.set_ylabel("share")
    bx.set_title("After integrating from t₀ = 0.5")
    bx.legend(loc="upper right", fontsize=7.2, ncol=2)

    sm = (("base", INK, "frozen"), ("local_s0", BLUE, "local"), ("coupled_s0", ORANGE, "coupled"),
          ("coupled_weld", MAGENTA, "coupled\n+ weld"))
    for j, (m, col, label) in enumerate(sm):
        r = L(sel, method=m, delta_tokens=0.02)
        vals = (r["selectivity_vs_face_mates"], r["selectivity_vs_distance_matched"])
        xs = [i + (j - 1.5) * 0.2 for i in range(2)]
        cx.bar(xs, vals, width=0.2, color=col, label=label.replace("\n", " "))
        for xx, v in zip(xs, vals):
            cx.text(xx, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    cx.axhline(1.0, color=INK2, lw=1, ls=(0, (1, 2)))
    cx.set_xticks(range(2))
    cx.set_xticklabels(["against the copy's\nface-mates", "against the corner of an\nunrelated face closest\nin distance"], fontsize=8)
    cx.set_ylim(0, 3.4)
    cx.set_ylabel("response to the true copy, relative (1 = no preference)")
    cx.set_title("Copy selectivity at t = 0.9")
    cx.legend(loc="upper right", fontsize=7.4)
    fig.subplots_adjust(bottom=0.15)
    _save(fig, "coupling_adapter")


FIGURES: dict[str, Callable[[], None]] = {
    "shift_effect": fig_shift_effect,
    "contraction_vs_time": fig_contraction_vs_time,
    "reference_vs_proximity": fig_reference_vs_proximity,
    "fourier_phase_coherence": fig_fourier_phase_coherence,
    "ideal_euler_residual": fig_ideal_euler_residual,
    "copy_selectivity": fig_copy_selectivity,
    "local_global_response": fig_local_global_response,
    "training_time_tail": fig_training_time_tail,
    "error_coherence": fig_error_coherence,
    "fourier_ablation": fig_fourier_ablation,
    "fourier_jacobian": fig_fourier_jacobian,
    "consistent_shift": fig_consistent_shift,
    "interpretability": fig_interpretability,
    "sampler_benchmark": fig_sampler_benchmark,
    "connectivity_head": fig_connectivity_head,
    "training_meshes": fig_training_meshes,
    "cross_checkpoint": fig_cross_checkpoint,
    "coupling_adapter": fig_coupling_adapter,
}


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the requested figures (all by default)."""
    ap = argparse.ArgumentParser(description="Generate the repository figures (PNG + SVG) into figures/.")
    ap.add_argument("names", nargs="*", metavar="NAME",
                    help=f"figures to build (default: all); one of: {', '.join(FIGURES)}")
    args = ap.parse_args(argv)
    unknown = [n for n in args.names if n not in FIGURES]
    if unknown:
        ap.error(f"unknown figure name(s): {', '.join(unknown)}")
    _setup()
    for name in args.names or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
