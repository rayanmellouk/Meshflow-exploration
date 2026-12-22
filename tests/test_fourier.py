"""Phase-coherence table (DERIVED)."""

import math

import pytest

from analysis import fourier as f


@pytest.mark.parametrize(
    "k, t, expected",
    [
        (0, 0.50, 0.8825),
        (1, 0.50, 0.6065),
        (2, 0.50, 0.1353),
        (3, 0.50, 0.0003355),
        (4, 0.50, 1.266e-14),
        (6, 0.50, 4.377e-223),
        (3, 0.80, 0.278),
        (5, 0.80, 1.275e-09),
        (7, 0.80, 4.902e-143),
        (4, 0.90, 0.278),
        (5, 0.95, 0.278),
        (6, 0.95, 0.005976),
        (5, 0.98, 0.8148),
        (6, 0.98, 0.4408),
        (7, 0.98, 0.03775),
        (8, 0.98, 2.031e-06),
        (9, 0.98, 1.7e-23),
        (10, 0.98, 8.353e-92),
    ],
)
def test_table_spot_values(k, t, expected):
    assert f.phase_coherence(k, t) == pytest.approx(expected, rel=6e-4)


def test_coherence_is_one_at_data_end_and_monotone():
    for k in range(f.NUM_OCTAVES):
        assert f.phase_coherence(k, 1.0) == 1.0
    for t in f.DEFAULT_TIMES:
        col = [f.phase_coherence(k, t) for k in range(f.NUM_OCTAVES)]
        assert all(a >= b for a, b in zip(col, col[1:]))
    for k in range(8):
        row = [f.phase_coherence(k, t) for t in f.DEFAULT_TIMES]
        assert row == sorted(row)


def test_octave_shift_identity():
    # A_{k+1}(t) at noise level (1 - t) equals A_k at twice the noise level
    assert f.phase_coherence(4, 0.90) == pytest.approx(f.phase_coherence(3, 0.80))
    assert f.phase_coherence(5, 0.95) == pytest.approx(f.phase_coherence(4, 0.90))


def test_period_and_derivative():
    assert f.period(0) == pytest.approx(2 * math.pi)
    assert f.period(7) == pytest.approx(0.04909, abs=5e-6)
    assert f.period(19) == pytest.approx(1.198e-05, rel=1e-3)
    assert f.max_derivative(19) == 524288
    assert f.max_derivative(8) == 256
    assert f.gated_derivative_scale(8, 0.98) == pytest.approx(256 * f.phase_coherence(8, 0.98))
    assert f.gated_derivative_scale(19, 1.0) == 524288


def test_channel_counts():
    assert f.TOTAL_CHANNELS == 123
    assert f.channels_in_octaves(8) == 72
    assert f.channels_in_octaves(0) == 120


def test_high_octaves_bound_at_t098():
    assert max(f.phase_coherence(k, 0.98) for k in range(8, 20)) == pytest.approx(2.03e-6, rel=2e-3)


def test_table_shape_and_cli(capsys):
    rows = f.table()
    assert len(rows) == 20
    assert list(rows[0]) == ["octave", "period", "A_t0.5", "A_t0.8", "A_t0.9", "A_t0.95", "A_t0.98", "max_derivative"]
    f.main([])
    out = capsys.readouterr().out
    assert "| 8 | 0.02454 |" in out and "2.031e-06" in out and "524,288" in out
