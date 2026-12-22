"""Logit-normal training tail and Euler evaluation grid (DERIVED)."""

import pytest

from analysis import time_sampling as ts


@pytest.mark.parametrize(
    "a, percent, tol",
    [(0.8, 8.3, 0.05), (0.9, 1.4, 0.05), (0.95, 0.16, 0.005), (0.98, 0.005, 0.0005), (0.5, 50.0, 1e-9)],
)
def test_logit_normal_tails(a, percent, tol):
    assert 100 * ts.logit_normal_tail(a) == pytest.approx(percent, abs=tol)


def test_tail_is_symmetric_and_tiny_at_099():
    assert ts.logit_normal_tail(0.3) == pytest.approx(1 - ts.logit_normal_tail(0.7))
    assert ts.logit_normal_tail(0.99) < 1e-5


def test_pdf_integrates_to_one_and_matches_tail():
    n = 200_000
    xs = [(i + 0.5) / n for i in range(n)]
    total = sum(ts.logit_normal_pdf(x) for x in xs) / n
    assert total == pytest.approx(1.0, abs=1e-6)
    tail = sum(ts.logit_normal_pdf(x) for x in xs if x > 0.8) / n
    assert tail == pytest.approx(ts.logit_normal_tail(0.8), abs=1e-5)


def test_euler_evaluation_times():
    times = ts.euler_eval_times()
    assert len(times) == 49  # 50 grid points -> 49 updates
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(48 / 49)
    assert times[-1] == pytest.approx(0.97959, abs=5e-6)


@pytest.mark.parametrize("a, count, percent", [(0.5, 24, 49), (0.8, 9, 18), (0.9, 4, 8), (0.95, 2, 4), (0.98, 0, 0)])
def test_fraction_of_evaluation_times_above(a, count, percent):
    assert ts.fraction_eval_times_above(a) == pytest.approx(count / 49)
    assert round(100 * ts.fraction_eval_times_above(a)) == percent


def test_cli_runs(capsys):
    ts.main([])
    assert "0.97959" in capsys.readouterr().out
