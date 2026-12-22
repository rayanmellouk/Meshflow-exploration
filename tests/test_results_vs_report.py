"""The numbers quoted for the experiments agree with ``results/raw`` (MEASURED).

Every table below is transcribed from the project's consolidated working notes
(the source of ``docs/``; the notes themselves are not in the repository).  A
quoted value ``q`` printed with ``d`` decimals passes if the archived raw value
rounds to it (``|raw - q| <= 0.5 * 10**-d``).

A handful of quoted values were computed from already-rounded numbers or were
rounded the other way.  They are listed explicitly in ``KNOWN_DEVIATIONS`` with
the value the raw data actually gives; raw is the reference.
"""

from __future__ import annotations

import pytest

from analysis import results as R

A = {r["t"]: r for r in R.load_a()}
KAPPA = {(r["t"], r["pair_group"]): r["kappa"] for r in R.load_a_kappa()}
KBIN = {(r["t"], r["bin_index"]): r for r in R.load_a_kappa_by_distance()}
B = {r["t"]: r for r in R.load_b()}
B2 = {(r["delta_tokens"], r["t"]): r for r in R.load_b2()}
C = {(r["shift"], r["t0"]): r for r in R.load_c()}
E = {(r["t"], r["source_group"]): r for r in R.load_e()}


def agrees(raw: float, quoted: float, decimals: int) -> bool:
    return abs(raw - quoted) <= 0.5 * 10 ** (-decimals) + 1e-12


# ------------------------------------------------------------------ protocol
def test_run_metadata():
    meta = R.run_metadata()
    assert meta["n_meshes"] == 56
    assert meta["checkpoint"] == "output/120m-ot-v-bench/checkpoints/last.pt"
    assert meta["train_transport"] == {"path_type": "Linear", "prediction": "velocity", "use_lognorm": True, "use_jit": False}
    assert R.PROXIMITY_THRESHOLD == pytest.approx(0.0079, abs=5e-5)
    assert R.TOKENS_PER_BOX == pytest.approx(5.316, abs=5e-4)
    # finite-difference steps in box units
    assert 0.05 / R.TOKENS_PER_BOX == pytest.approx(0.0094, abs=5e-5)
    assert 0.20 / R.TOKENS_PER_BOX == pytest.approx(0.0376, abs=5e-5)
    assert 0.10 / R.TOKENS_PER_BOX == pytest.approx(0.019, abs=5e-4)


def test_sample_sizes():
    assert sorted(A) == [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    assert all(r["n_targets"] == 8 * 24 for r in B.values())
    assert all(r["n_targets"] == 8 * 24 for r in B2.values())
    assert E[(0.5, "self")]["n"] == 8 * 16 == E[(0.5, "all_other_faces")]["n"]
    assert [E[(0.5, g)]["n"] for g in ("copy", "nearby_distinct_vertex", "distant_vertex", "adjacent_face",
                                         "nearby_non_adjacent_face", "distant_face")] == [863, 1280, 1280, 863, 1280, 1280]


# ----------------------------------------------------------------- headline
def test_headline_contraction():
    assert agrees(A[0.5]["projection_coefficient_c"], 0.910, 3)
    assert agrees(A[0.99]["projection_coefficient_c"], 0.296, 3)
    assert agrees(A[0.5]["gap_closed_fraction"], 0.83, 2)
    assert agrees(A[0.99]["gap_closed_fraction"], 0.03, 2)
    assert agrees(A[0.99]["endpoint_error_median"], 0.0042, 4)
    assert agrees(A[0.99]["no_action_error_median"], 0.0039, 4)
    assert A[0.99]["endpoint_error_median"] > A[0.99]["no_action_error_median"]
    assert A[0.98]["endpoint_error_median"] < A[0.98]["no_action_error_median"]


def test_headline_selectivity_ranges():
    s_b = [r["selectivity_geomean"] for r in B.values()]
    s_b2 = [r["selectivity_geomean"] for r in B2.values()]
    assert agrees(min(s_b), 0.910, 3) and agrees(max(s_b), 0.967, 3)
    assert agrees(min(s_b2), 0.951, 3) and agrees(max(s_b2), 1.021, 3)


def test_headline_reference_vs_proximity():
    r = C[(0.0, 0.5)]
    assert agrees(r["frac_slots_any_neighbour_below_threshold"], 0.889, 3)
    assert agrees(r["frac_slots_nearest_is_true_copy"], 0.225, 3)


def test_headline_free_generation():
    d = R.d_lookup
    assert agrees(d(1.0, 0.0)["frac_slots_below_threshold"], 0.968, 3)
    assert agrees(d(2.0, 0.0)["frac_slots_below_threshold"], 0.991, 3)
    assert agrees(d(1.0, 0.3)["frac_slots_below_threshold"], 0.211, 3)
    assert agrees(d(2.0, 0.3)["frac_slots_below_threshold"], 0.220, 3)
    key = "nearest_other_face_distance_median"
    assert agrees(d(1.0, 0.0)[key], 0.00078, 5)
    assert agrees(d(2.0, 0.0)[key], 0.00077, 5)
    assert agrees(d(1.0, 0.3)[key], 0.0123, 4)
    assert agrees(d(2.0, 0.3)[key], 0.0122, 4)
    # "about 16x"
    assert 15.5 < R.d_median_ratio(1.0) < 16.5
    assert 15.5 < R.d_median_ratio(2.0) < 16.5


# -------------------------------------------------------------- experiment A
# t: (P(T>t) %, c, gap closed %, endpoint err, no-action err, rel vel err, rel copy vel err)
A_TABLE = {
    0.10: (98.6, 0.882, 78, 0.1006, 0.3492, 0.38, 0.41),
    0.30: (80.2, 0.909, 84, 0.0634, 0.2716, 0.31, 0.30),
    0.50: (50.0, 0.910, 83, 0.0481, 0.1940, 0.33, 0.29),
    0.70: (19.8, 0.896, 79, 0.0388, 0.1164, 0.44, 0.35),
    0.80: (8.3, 0.869, 73, 0.0332, 0.0776, 0.55, 0.43),
    0.90: (1.4, 0.770, 59, 0.0237, 0.0388, 0.79, 0.61),
    0.95: (0.16, 0.622, 41, 0.0154, 0.0194, 1.01, 0.80),
    0.98: (0.005, 0.417, 16, 0.0076, 0.0078, 1.22, 1.03),
    0.99: (0.0, 0.296, 3, 0.0042, 0.0039, 1.31, 1.14),
}


@pytest.mark.parametrize("t", sorted(A_TABLE))
def test_experiment_a_table(t):
    p, c, gap, err, noact, rv, rcv = A_TABLE[t]
    r = A[t]
    p_dec = {0.95: 2, 0.98: 3, 0.99: 3}.get(t, 1)
    assert agrees(100 * r["train_tail_prob"], p, p_dec)
    assert agrees(r["projection_coefficient_c"], c, 3)
    assert agrees(100 * r["gap_closed_fraction"], gap, 0)
    assert agrees(r["endpoint_error_median"], err, 4)
    assert agrees(r["no_action_error_median"], noact, 4)
    assert agrees(r["rel_velocity_error"], rv, 2)
    assert agrees(r["rel_copy_velocity_error"], rcv, 2)


def test_train_tail_matches_closed_form():
    from analysis.time_sampling import logit_normal_tail

    for t, r in A.items():
        assert r["train_tail_prob"] == pytest.approx(logit_normal_tail(t), abs=1e-12)


def test_no_action_error_scales_with_one_minus_t():
    # identity error is (1 - t) |x0 - x1|: its median is proportional to 1 - t
    base = A[0.5]["no_action_error_median"] / 0.5
    for t, r in A.items():
        assert r["no_action_error_median"] == pytest.approx(base * (1 - t), rel=2e-3)


# t: (copies, edge, same triangle, random)
KAPPA_TABLE = {
    0.10: (0.362, 0.491, 0.311, 0.798),
    0.50: (0.234, 0.453, 0.325, 0.795),
    0.90: (0.181, 0.460, 0.366, 0.801),
    0.98: (0.223, 0.499, 0.443, 0.872),
    0.99: (0.239, 0.509, 0.465, 0.885),
}
# t: (copies, distinct 0-.005, .005-.01, .01-.02, .02-.05, .05-.1)
KAPPA_BIN_TABLE = {
    0.50: (0.234, 0.177, 0.115, 0.183, 0.267, 0.422),
    0.90: (0.181, 0.132, 0.109, 0.175, 0.275, 0.476),
    0.98: (0.223, 0.210, 0.197, 0.264, 0.372, 0.558),
}

#: (table, row key, column) -> (value quoted in the notes, raw value at the same precision)
KNOWN_DEVIATIONS = {
    ("kappa", 0.98, "same_triangle"): (0.443, 0.442),
    ("C", 0.90, "copy_gap_median"): (0.0123, 0.0122),
    ("D", "cfg1_no_shift", "frac_slots_below_1e-3"): (0.622, 0.621),
    ("E", 0.8, "adjacent_face"): (0.0133, 0.0132),
    ("B", 0.95, "norm_distant_slot_median"): (22.1, 22.0),
    ("B2", (0.20, 0.90), "follow_self_mean"): (-5.959, -5.958),
}


@pytest.mark.parametrize("t", sorted(KAPPA_TABLE))
def test_error_coherence_by_pair_type(t):
    for group, quoted in zip(("copies", "edge_neighbours", "same_triangle", "random_pairs"), KAPPA_TABLE[t]):
        dev = KNOWN_DEVIATIONS.get(("kappa", t, group))
        if dev:
            assert quoted == dev[0] and agrees(KAPPA[(t, group)], dev[1], 3)
        else:
            assert agrees(KAPPA[(t, group)], quoted, 3), (t, group)


@pytest.mark.parametrize("t", sorted(KAPPA_BIN_TABLE))
def test_error_coherence_by_distance(t):
    for i, quoted in enumerate(KAPPA_BIN_TABLE[t]):
        assert agrees(KBIN[(t, i)]["kappa"], quoted, 3), (t, i)
    assert [(KBIN[(t, i)]["dist_lo"], KBIN[(t, i)]["dist_hi"]) for i in range(1, 6)] == [
        (0.0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.1)]


# -------------------------------------------------------------- experiment B
# t: (S, frac S>2 %, copy, other corners of copy face, self, other corners of target face, distant)
B_TABLE = {
    0.50: (0.925, 5.2, 10.8, 11.1, 183.5, 77.0, 9.2),
    0.80: (0.967, 6.8, 16.8, 18.0, 363.1, 134.4, 14.9),
    0.90: (0.925, 3.6, 25.9, 26.6, 683.3, 244.1, 19.1),
    0.95: (0.939, 3.1, 33.9, 34.6, 944.2, 340.1, 22.1),
    0.98: (0.910, 4.2, 35.5, 41.7, 1300.4, 484.1, 26.3),
}


@pytest.mark.parametrize("t", sorted(B_TABLE))
def test_experiment_b_table(t):
    s, frac, copy, other, self_, sib, far = B_TABLE[t]
    r = B[t]
    assert agrees(r["selectivity_geomean"], s, 3)
    assert agrees(100 * r["frac_selectivity_gt_2"], frac, 1)
    assert agrees(r["norm_copy_median"], copy, 1)
    assert agrees(r["norm_other_corners_of_copy_face_median"], other, 1)
    assert agrees(r["norm_self_median"], self_, 1)
    assert agrees(r["norm_other_corners_of_target_face_median"], sib, 1)
    dev = KNOWN_DEVIATIONS.get(("B", t, "norm_distant_slot_median"))
    if dev:
        assert far == dev[0] and agrees(r["norm_distant_slot_median"], dev[1], 1)
    else:
        assert agrees(r["norm_distant_slot_median"], far, 1)


# ------------------------------------------------------------- experiment B2
# (delta, t): (S, copy follow, other corners follow, self follow, pair-average copy ref, pair-average self ref)
B2_TABLE = {
    (0.05, 0.50): (0.968, 0.0042, 0.0028, -1.561, 2.00, 0.00),
    (0.05, 0.80): (0.994, 0.0082, 0.0017, -3.659, 3.13, -1.88),
    (0.05, 0.90): (0.951, 0.0111, -0.0065, -5.968, 5.56, -4.44),
    (0.05, 0.95): (0.971, 0.0146, -0.0020, -8.278, 10.53, -9.47),
    (0.05, 0.98): (0.994, 0.0061, -0.0067, -10.245, 25.51, -24.49),
    (0.20, 0.50): (0.974, 0.0046, 0.0030, -1.560, 2.00, 0.00),
    (0.20, 0.80): (0.988, 0.0090, 0.0027, -3.641, 3.13, -1.88),
    (0.20, 0.90): (0.962, 0.0152, 0.0013, -5.959, 5.56, -4.44),
    (0.20, 0.95): (0.986, 0.0219, 0.0103, -8.268, 10.53, -9.47),
    (0.20, 0.98): (1.021, 0.0253, 0.0147, -10.201, 25.51, -24.49),
}


@pytest.mark.parametrize("key", sorted(B2_TABLE))
def test_experiment_b2_table(key):
    s, copy, other, self_, ref_copy, ref_self = B2_TABLE[key]
    r = B2[key]
    t = key[1]
    assert agrees(r["selectivity_geomean"], s, 3)
    assert agrees(r["follow_copy_mean"], copy, 4)
    assert agrees(r["follow_other_corners_mean"], other, 4)
    dev = KNOWN_DEVIATIONS.get(("B2", key, "follow_self_mean"))
    if dev:
        assert self_ == dev[0] and agrees(r["follow_self_mean"], dev[1], 3)
    else:
        assert agrees(r["follow_self_mean"], self_, 3)
    assert agrees(r["pair_average_reference_copy"], ref_copy, 2)
    assert agrees(r["pair_average_reference_self"], ref_self, 2)
    # the heuristic two-copy estimator q = (x_a + x_b) / (2 t)
    assert r["pair_average_reference_copy"] == pytest.approx(1 / (2 * t * (1 - t)))
    assert r["pair_average_reference_self"] == pytest.approx((1 / (2 * t) - 1) / (1 - t))


# -------------------------------------------------------------- experiment C
# (shift, t0): (median copy gap, p90, pairs below thr %, vertex err, kappa, any nbr %, true copy %, nearest is copy %)
C_TABLE = {
    (0.0, 0.50): (0.0241, 0.0927, 24.1, 0.0548, 0.248, 88.9, 52.3, 22.5),
    (0.0, 0.80): (0.0163, 0.0493, 29.6, 0.0356, 0.212, 84.2, 59.0, 37.0),
    (0.0, 0.90): (0.0123, 0.0334, 34.5, 0.0245, 0.205, 85.3, 67.8, 47.6),
    (0.0, 0.95): (0.0087, 0.0215, 45.2, 0.0156, 0.210, 91.2, 82.2, 58.8),
    (0.3, 0.50): (0.0469, None, 0.6, 0.0713, None, 29.3, None, 14.8),
    (0.3, 0.80): (0.0262, None, 3.1, 0.0380, None, 51.0, None, 28.7),
    (0.3, 0.90): (0.0162, None, 11.8, 0.0237, None, 71.8, None, 42.1),
    (0.3, 0.95): (0.0099, None, 34.8, 0.0146, None, 89.2, None, 56.2),
}


@pytest.mark.parametrize("key", sorted(C_TABLE))
def test_experiment_c_table(key):
    gap, p90, pairs, err, kappa, anyn, truec, nearest = C_TABLE[key]
    r = C[key]
    dev = KNOWN_DEVIATIONS.get(("C", key[1], "copy_gap_median")) if key[0] == 0.0 else None
    if dev:
        assert gap == dev[0] and agrees(r["copy_gap_median"], dev[1], 4)
    else:
        assert agrees(r["copy_gap_median"], gap, 4)
    assert agrees(100 * r["frac_copy_pairs_below_threshold"], pairs, 1)
    assert agrees(r["vertex_error_median"], err, 4)
    assert agrees(100 * r["frac_slots_any_neighbour_below_threshold"], anyn, 1)
    assert agrees(100 * r["frac_slots_nearest_is_true_copy"], nearest, 1)
    if p90 is not None:
        assert agrees(r["copy_gap_p90"], p90, 4)
        assert agrees(r["kappa_copies"], kappa, 3)
        assert agrees(100 * r["frac_slots_true_copy_below_threshold"], truec, 1)


def test_experiment_c_pair_statistics_identical_in_both_no_shift_runs():
    bcd = R.load_json(R.FILE_BCD)["C"]
    b2c = R.load_json(R.FILE_B2C)["C"]
    for x, y in zip(bcd, b2c):
        assert all(y[k] == v for k, v in x.items())


def test_experiment_c_events_are_not_nested():
    # "nearest is a copy" is not conditioned on the threshold: the joint event is smaller than both
    for r in C.values():
        joint = r["frac_slots_nearest_is_true_copy_and_below_threshold"]
        assert joint <= r["frac_slots_nearest_is_true_copy"]
        assert joint <= r["frac_slots_any_neighbour_below_threshold"]
        assert joint <= r["frac_slots_true_copy_below_threshold"]


# -------------------------------------------------------------- experiment D
def test_experiment_d_table():
    rows = R.load_d()
    ref = rows[0]
    assert ref["source"] == "reference_meshes"
    assert ref["nearest_other_face_distance_median"] == 0.0
    assert agrees(100 * ref["frac_slots_below_1e-3"], 99.96, 2)
    assert agrees(100 * ref["frac_slots_below_threshold"], 99.98, 2)
    assert agrees(100 * ref["frac_slots_below_2e-2"], 100.0, 1)
    # (cfg, shift): (frac < .001 %, frac < threshold %, frac < .02 %)
    table = {
        (1.0, 0.0): (62.2, 96.8, 99.7),
        (2.0, 0.0): (65.1, 99.1, 99.9),
        (1.0, 0.3): (0.1, 21.1, 83.0),
        (2.0, 0.3): (0.1, 22.0, 83.7),
    }
    for (cfg, shift), (f1, fthr, f2) in table.items():
        r = R.d_lookup(cfg, shift)
        if (cfg, shift) == (1.0, 0.0):
            quoted, raw = KNOWN_DEVIATIONS[("D", "cfg1_no_shift", "frac_slots_below_1e-3")]
            assert f1 == 100 * quoted and agrees(r["frac_slots_below_1e-3"], raw, 3)
        else:
            assert agrees(100 * r["frac_slots_below_1e-3"], f1, 1)
        assert agrees(100 * r["frac_slots_below_threshold"], fthr, 1)
        assert agrees(100 * r["frac_slots_below_2e-2"], f2, 1)


def test_experiment_d_reference_row_identical_in_both_runs():
    assert R.load_json(R.FILE_BCD)["D"][0] == R.load_json(R.FILE_SHIFT)["D"][0]


def test_experiment_d_ratios_from_unrounded_medians():
    # The notes quote 15.77x and 15.84x, obtained from medians already rounded to
    # 2-3 significant digits.  The archived medians give 15.88x and 15.80x.
    assert R.d_median_ratio(1.0) == pytest.approx(15.88, abs=5e-3)
    assert R.d_median_ratio(2.0) == pytest.approx(15.80, abs=5e-3)
    assert 0.0123 / 0.00078 == pytest.approx(15.77, abs=5e-3)
    assert 0.0122 / 0.00077 == pytest.approx(15.84, abs=5e-3)
    # percentage-point drops (notes: -75.7 and -77.1; raw: -75.6 and -77.1)
    key = "frac_slots_below_threshold"
    assert 100 * (R.d_lookup(1.0, 0.3)[key] - R.d_lookup(1.0, 0.0)[key]) == pytest.approx(-75.6, abs=0.05)
    assert 100 * (R.d_lookup(2.0, 0.3)[key] - R.d_lookup(2.0, 0.0)[key]) == pytest.approx(-77.1, abs=0.05)


def test_endpoint_estimate_relative_change_from_unrounded_medians():
    # Notes: "~2.6% better at t=.98, ~7.7% worse at t=.99" (from rounded medians).
    # Archived medians: 1.5% better at t=.98, 7.8% worse at t=.99.
    rel = {t: A[t]["endpoint_error_median"] / A[t]["no_action_error_median"] - 1 for t in (0.98, 0.99)}
    assert 100 * rel[0.98] == pytest.approx(-1.5, abs=0.05)
    assert 100 * rel[0.99] == pytest.approx(7.8, abs=0.05)
    assert 100 * (1 - 0.0076 / 0.0078) == pytest.approx(2.6, abs=0.05)
    assert 100 * (0.0042 / 0.0039 - 1) == pytest.approx(7.7, abs=0.05)


# -------------------------------------------------------------- experiment E
# group: (median reference distance, (mean, se) at t = .50, .80, .95, decimals)
E_TABLE = {
    "self": (0.0, ((-1.526, 0.033), (-3.641, 0.082), (-8.378, 0.284)), 3),
    "copy": (0.0, ((0.0033, 0.0010), (0.0060, 0.0018), (0.0118, 0.0058)), 4),
    "nearby_distinct_vertex": (0.020, ((0.0032, 0.0009), (0.0048, 0.0015), (0.0159, 0.0027)), 4),
    "distant_vertex": (0.931, ((-0.0011, 0.0004), (-0.0025, 0.0007), (-0.0027, 0.0012)), 4),
    "adjacent_face": (0.094, ((0.0095, 0.0021), (0.0133, 0.0044), (0.0423, 0.0122)), 4),
    "nearby_non_adjacent_face": (0.080, ((0.0017, 0.0013), (0.0045, 0.0030), (0.0396, 0.0054)), 4),
    "distant_face": (0.765, ((-0.0032, 0.0010), (-0.0038, 0.0016), (-0.0136, 0.0040)), 4),
    "all_other_faces": (None, ((-0.298, 0.049), (-0.432, 0.107), (0.303, 0.212)), 3),
}


@pytest.mark.parametrize("group", sorted(E_TABLE))
def test_experiment_e_table(group):
    dist, cells, dec = E_TABLE[group]
    for t, (mean, se) in zip((0.5, 0.8, 0.95), cells):
        r = E[(t, group)]
        dev = KNOWN_DEVIATIONS.get(("E", t, group))
        if dev:
            assert mean == dev[0] and agrees(r["follow_mean"], dev[1], dec)
        else:
            assert agrees(r["follow_mean"], mean, dec), (group, t)
        assert agrees(r["follow_se"], se, dec), (group, t)
        if dist is None:
            assert r["reference_distance_median"] is None
        else:
            assert agrees(r["reference_distance_median"], dist, 3)


def test_experiment_e_derived_ratios():
    for t, ratio, share, self_sens in ((0.5, 5.6, 0.6, 0.237), (0.8, 2.9, 0.4, 0.272), (0.95, 1.07, 0.5, 0.581)):
        adj = E[(t, "adjacent_face")]["follow_mean"]
        assert agrees(adj / E[(t, "nearby_non_adjacent_face")]["follow_mean"], ratio, 2 if t == 0.95 else 1)
        assert agrees(100 * adj / abs(E[(t, "self")]["follow_mean"]), share, 1)
        assert agrees(E[(t, "self")]["endpoint_self_sensitivity"], self_sens, 3)


def test_experiment_e_records_archive_matches_summary():
    import csv
    import gzip
    import statistics

    with gzip.open(R.RAW_DIR / "exp1_E_records.csv.gz", "rt", encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    raw_names = {v: k for k, v in R.E_GROUPS.items()}
    for (t, group), row in E.items():
        vals = [float(r["trace"]) for r in recs if float(r["t"]) == t and r["group"] == raw_names[group]]
        assert len(vals) == row["n"]
        assert statistics.fmean(vals) == pytest.approx(row["follow_mean"], rel=1e-9, abs=1e-12)
        se = statistics.pstdev(vals) / len(vals) ** 0.5  # population std, as in the script (np.std)
        assert se == pytest.approx(row["follow_se"], rel=1e-9)
