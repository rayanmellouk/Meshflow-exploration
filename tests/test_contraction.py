"""Closed-form constants of the ideal copy-contraction model (DERIVED)."""

import math

import pytest

from analysis import contraction as c


def test_residual_constant_m49_s03():
    assert c.euler_residual(49, 0.3) == pytest.approx(0.11557087994697583, rel=1e-13)


def test_two_product_forms_agree():
    for m in (1, 2, 10, 49, 200):
        for s in (0.2, 0.3, 0.5, 0.73, 1.0, 1.7):
            assert c.euler_residual(m, s) == pytest.approx(c.euler_residual_k_form(m, s), rel=1e-10, abs=1e-14)


def test_report_snippet_reproduces_constant():
    # The scalar recipe of the original derivation, kept verbatim.
    m, s = 49, 0.3
    phi = lambda t: s * t / (1 + (s - 1) * t)  # noqa: E731
    residual = math.prod(1 - (1 / m) / (1 - phi(i / m)) for i in range(m))
    assert residual == pytest.approx(0.11557087994697583, rel=1e-13)
    assert phi((m - 1) / m) == pytest.approx(0.93506494, abs=5e-9)


def test_last_step_closure():
    assert c.last_step_closure(49, 0.3) == pytest.approx(0.3142857, abs=5e-8)
    # equals (1/m) / (1 - phi((m-1)/m))
    assert (1 / 49) / (1 - c.phi(48 / 49, 0.3)) == pytest.approx(c.last_step_closure(49, 0.3), rel=1e-12)
    assert c.last_step_closure(49, 1.0) == pytest.approx(1.0)
    assert 1 - c.phi(48 / 49, 0.3) == pytest.approx(0.06493506, abs=5e-9)


@pytest.mark.parametrize(
    "t, expected",
    [(0.5, 0.23077), (0.8, 0.54545), (0.9, 0.72973), (0.95, 0.85075), (0.98, 0.93631)],
)
def test_phi_values_s03(t, expected):
    assert c.phi(t, 0.3) == pytest.approx(expected, abs=5e-6)


def test_phi_endpoints_identity_and_derivative():
    for s in (0.2, 0.3, 1.0, 2.5):
        assert c.phi(0.0, s) == 0.0
        assert c.phi(1.0, s) == pytest.approx(1.0, abs=1e-15)
    for t in (0.0, 0.1, 0.5, 0.9, 1.0):
        assert c.phi(t, 1.0) == pytest.approx(t)
    h = 1e-6
    for t in (0.1, 0.5, 0.9):
        fd = (c.phi(t + h, 0.3) - c.phi(t - h, 0.3)) / (2 * h)
        assert c.dphi(t, 0.3) == pytest.approx(fd, rel=1e-6)
    with pytest.raises(ValueError):
        c.phi(0.5, 0.0)  # 0 is the code's "disabled" sentinel, not a valid shift


def test_unshifted_euler_telescopes_to_zero():
    assert c.euler_residual(49, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert c.euler_residual_k_form(49, 1.0) == 0.0
    traj = c.label_shift_euler_trajectory(49, 1.0)
    for t, d in traj:
        assert d == pytest.approx(1 - t, abs=1e-12)


@pytest.mark.parametrize("s", [0.2, 0.3, 0.5, 1.0, 3.0])
def test_consistent_shifted_grid_telescopes_to_zero(s):
    traj = c.consistent_grid_trajectory(49, s)
    assert len(traj) == 50
    assert traj[0] == (0.0, 1.0)
    assert traj[-1][0] == 1.0
    assert traj[-1][1] == pytest.approx(0.0, abs=1e-12)
    # the ideal gap on the consistent grid is exactly 1 - tau_n
    for tau, d in traj:
        assert d == pytest.approx(1 - tau, abs=1e-12)


def test_label_shift_trajectory_ends_at_residual():
    traj = c.label_shift_euler_trajectory(49, 0.3)
    assert len(traj) == 50
    assert traj[-1] == (1.0, pytest.approx(c.euler_residual(49, 0.3), rel=1e-13))
    assert all(a[1] > b[1] > 0 for a, b in zip(traj, traj[1:]))


def test_continuous_solution():
    s = 0.3
    assert c.continuous_gap(0.0, s) == 1.0
    assert c.continuous_gap(1.0, s) == 0.0
    # satisfies d' = -d / (1 - phi_s(t))
    h = 1e-6
    for t in (0.2, 0.6, 0.9):
        dd = (c.continuous_gap(t + h, s) - c.continuous_gap(t - h, s)) / (2 * h)
        assert dd == pytest.approx(-c.continuous_gap(t, s) / (1 - c.phi(t, s)), rel=1e-6)
    # restart formula is consistent with the t0 = 0 solution
    assert c.continuous_gap(0.9, s, t0=0.5) == pytest.approx(c.continuous_gap(0.9, s) / c.continuous_gap(0.5, s))
    # slower than the unshifted 1 - t near the end
    assert c.continuous_gap(0.98, s) > 1 - 0.98


def test_residual_decreases_with_more_steps():
    r = [c.euler_residual(m, 0.3) for m in (49, 100, 1000, 10000)]
    assert r == sorted(r, reverse=True)
    # order m^-s: R(10 m) / R(m) -> 10^-s
    assert r[3] / r[2] == pytest.approx(10 ** -0.3, rel=2e-2)


def test_paper_schedule_table():
    quoted = {60: 0.73, 128: 0.50, 356: 0.30, 512: 0.25, 798: 0.20}
    for row in c.shift_table():
        assert row["s"] == pytest.approx(quoted[row["n_faces"]], abs=5e-3)
    assert c.equivalent_shift_for_faces(32) == 1.0


def test_cli_runs(capsys):
    c.main([])
    out = capsys.readouterr().out
    assert "0.11557087994697583" in out
    assert "0.3142857" in out
