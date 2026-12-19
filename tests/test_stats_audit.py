"""Unit tests for pure-stdlib stats_audit (verified zero scipy dependency)."""
from __future__ import annotations

import builtins
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from finetune_data_lab import stats_audit


@pytest.fixture(autouse=True)
def _block_scipy(monkeypatch):
    """Ensure no stats_audit function ever imports scipy."""
    real_import = builtins.__import__

    def _no_scipy(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("scipy is intentionally blocked in test_stats_audit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_scipy)
    monkeypatch.setitem(sys.modules, "scipy", None)


def test_stats_audit_imports_without_scipy_in_clean_subprocess():
    code = (
        "import sys; sys.modules['scipy'] = None; "
        "import finetune_data_lab.stats_audit as sa; "
        "assert 'scipy' not in sys.modules or sys.modules['scipy'] is None; "
        "lo, hi = sa.clopper_pearson_ci(3, 3); "
        "assert abs(lo - 0.2924) < 1e-4 and hi == 1.0"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "n, wilson_lo_2s, cp_lo_2s, cp_lo_1s, max_defect_pct",
    [
        (3, 0.4385, 0.2924, 0.3684, 63.16),
        (6, 0.6097, 0.5407, 0.6070, 39.30),
        (8, 0.6756, 0.6306, 0.6877, 31.23),
        (9, 0.7009, 0.6637, 0.7169, 28.31),
        (30, 0.8865, 0.8843, 0.9050, 9.50),
        (50, 0.9287, 0.9289, 0.9418, 5.82),
        (59, 0.9389, 0.9394, 0.9505, 4.95),
        (100, 0.9630, 0.9638, 0.9705, 2.95),
        (299, 0.9873, 0.9877, 0.9900, 1.00),
        (300, 0.9874, 0.9878, 0.9901, 0.99),
        (500, 0.9924, 0.9926, 0.9940, 0.60),
    ],
)
def test_zero_defect_bounds_match_d6_reference(n, wilson_lo_2s, cp_lo_2s, cp_lo_1s, max_defect_pct):
    w_lo, w_hi = stats_audit.wilson_ci(n, n)
    cp2_lo, cp2_hi = stats_audit.clopper_pearson_ci(n, n, two_sided=True)
    cp1_lo, cp1_hi = stats_audit.clopper_pearson_ci(n, n, two_sided=False)
    assert abs(w_lo - wilson_lo_2s) < 1e-4 and w_hi == pytest.approx(1.0, abs=1e-12)
    assert abs(cp2_lo - cp_lo_2s) < 1e-4 and cp2_hi == 1.0
    assert abs(cp1_lo - cp_lo_1s) < 1e-4 and cp1_hi == 1.0
    assert abs((1.0 - cp1_lo) * 100.0 - max_defect_pct) < 1e-2


@pytest.mark.parametrize(
    "k, n, exp_lo, exp_hi",
    [
        (0, 3, 0.0, 0.7076),
        (4, 4, 0.3976, 1.0),
        (5, 10, 0.1871, 0.8129),
        (0, 29, 0.0, 0.1194),
        (1, 10, 0.0025, 0.4450),
        (9, 10, 0.5550, 0.9975),
    ],
)
def test_clopper_pearson_interior_and_zero_cases(k, n, exp_lo, exp_hi):
    lo, hi = stats_audit.clopper_pearson_ci(k, n, alpha=0.05)
    assert abs(lo - exp_lo) < 1e-4
    assert abs(hi - exp_hi) < 1e-4
    assert stats_audit.clopper_pearson_one_sided_upper(0, 29, alpha=0.05) == pytest.approx(
        1.0 - 0.05 ** (1.0 / 29.0), abs=1e-12
    )


def test_betainc_and_beta_ppf_numerical_stability():
    # Symmetry: I_x(a, b) + I_{1-x}(b, a) == 1
    for a, b, x in ((0.5, 0.5, 0.1), (3.0, 1.0, 0.37), (299.0, 1.0, 0.99), (500.0, 500.0, 0.52), (2.0, 50.0, 1e-6)):
        lhs = stats_audit.betainc(a, b, x)
        rhs = 1.0 - stats_audit.betainc(b, a, 1.0 - x)
        assert lhs == pytest.approx(rhs, abs=1e-11)
        inv = stats_audit.beta_ppf(lhs, a, b)
        assert inv == pytest.approx(x, rel=1e-6, abs=1e-9)
    assert stats_audit.betainc(2.0, 3.0, 0.0) == 0.0
    assert stats_audit.betainc(2.0, 3.0, 1.0) == 1.0
    assert stats_audit.betainc(2.0, 3.0, 0.5) == pytest.approx(0.6875, abs=1e-12)


@pytest.mark.parametrize(
    "k1, n1, k2, n2, exp_diff, exp_lo, exp_hi",
    [
        (8, 9, 7, 9, 0.1111, -0.2497, 0.4489),
        (9, 9, 7, 9, 0.2222, -0.1166, 0.5474),
        (27, 30, 24, 30, 0.1000, -0.0882, 0.2850),
        (90, 100, 80, 100, 0.1000, 0.0001, 0.1995),
        (270, 300, 240, 300, 0.1000, 0.0431, 0.1569),
    ],
)
def test_newcombe_method_10_unpaired_matches_d6(k1, n1, k2, n2, exp_diff, exp_lo, exp_hi):
    diff, lo, hi = stats_audit.newcombe_diff_ci(k1, n1, k2, n2)
    assert abs(diff - exp_diff) < 1e-4
    assert abs(lo - exp_lo) < 1e-4
    assert abs(hi - exp_hi) < 1e-4


def test_newcombe_paired_diff_ci():
    diff, lo, hi = stats_audit.newcombe_paired_diff_ci(40, 12, 2, 46)
    assert diff == pytest.approx(0.10, abs=1e-12)
    assert lo < diff < hi
    assert lo > 0.0  # 12 vs 2 discordant pairs favors arm 1
    # Degenerate zero-discordant table must not divide by zero.
    d0, l0, h0 = stats_audit.newcombe_paired_diff_ci(10, 0, 0, 0)
    assert d0 == 0.0 and -1.0 <= l0 <= 0.0 <= h0 <= 1.0


def test_cluster_deff_neff_and_edge_cases():
    # Equal clusters m=3, N=9
    for icc, exp_deff, exp_neff in ((0.0, 1.0, 9.0), (0.3, 1.6, 5.625), (0.5, 2.0, 4.5), (0.7, 2.4, 3.75)):
        m_bar, deff, n_eff = stats_audit.deff_from_icc([3, 3, 3], icc)
        assert m_bar == pytest.approx(3.0)
        assert deff == pytest.approx(exp_deff)
        assert n_eff == pytest.approx(exp_neff)

    # Identical outcomes within each cluster -> ICC=1.0 -> n_eff collapses to number of clusters.
    outcomes = [1, 1, 1, 0, 0, 0, 1, 1, 1]
    groups = ["p1", "p1", "p1", "p2", "p2", "p2", "p3", "p3", "p3"]
    res = stats_audit.cluster_wilson_ci(outcomes, groups)
    assert res["n_clusters"] == 3
    assert res["icc"] == pytest.approx(1.0, abs=1e-12)
    assert res["deff"] == pytest.approx(3.0, abs=1e-12)
    assert res["n_eff"] == pytest.approx(3.0, abs=1e-12)
    w_naive = stats_audit.wilson_ci(6, 9)
    assert (res["ci_high"] - res["ci_low"]) > (w_naive[1] - w_naive[0])

    # Singleton clusters -> DEFF=1.0, n_eff=N.
    single = stats_audit.design_effect_and_neff([1, 0, 1, 0], ["a", "b", "c", "d"])
    assert single["deff"] == 1.0 and single["n_eff"] == 4.0

    # Zero variance -> DEFF=1.0, no ZeroDivisionError.
    zv = stats_audit.design_effect_and_neff([1, 1, 1, 1], ["a", "a", "b", "b"])
    assert zv["icc"] == 0.0 and zv["deff"] == 1.0 and zv["n_eff"] == 4.0

    # Negative sample ICC clamped so n_eff never exceeds N.
    neg = stats_audit.design_effect_and_neff([1, 0, 1, 0, 1, 0], ["a", "a", "b", "b", "c", "c"])
    assert neg["icc_raw"] < 0.0
    assert neg["icc"] == 0.0 and neg["deff"] == 1.0 and neg["n_eff"] == 6.0


@pytest.mark.parametrize(
    "abcd, exp_k, exp_pi, exp_bi, exp_kmax, exp_pabak, exp_ac1, exp_se, exp_degen",
    [
        ((0.46, 0.04, 0.04, 0.46), 0.8400, 0.00, 0.00, 1.00, 0.84, 0.8400, 0.0543, False),
        ((0.76, 0.04, 0.04, 0.16), 0.7500, 0.60, 0.00, 1.00, 0.84, 0.8824, 0.0399, False),
        ((0.86, 0.04, 0.04, 0.06), 0.5556, 0.80, 0.00, 1.00, 0.84, 0.9024, 0.0331, False),
        ((0.91, 0.04, 0.04, 0.01), 0.1579, 0.90, 0.00, 1.00, 0.84, 0.9116, 0.0300, False),
        ((0.86, 0.07, 0.01, 0.06), 0.5600, 0.80, 0.06, 0.67, 0.84, 0.9024, 0.0331, False),
        ((0.80, 0.05, 0.05, 0.10), 0.6078, 0.70, 0.00, 1.00, 0.80, 0.8658, 0.0403, False),
        ((0.90, 0.00, 0.00, 0.10), 1.0000, 0.80, 0.00, 1.00, 1.00, 1.0000, 0.0000, True),
    ],
)
def test_irr_metrics_2x2_matches_d6_and_guards_zero_variance(
    abcd, exp_k, exp_pi, exp_bi, exp_kmax, exp_pabak, exp_ac1, exp_se, exp_degen
):
    m = stats_audit.irr_metrics_2x2(*abcd, n_eval=100)
    assert abs(m["cohen_kappa"] - exp_k) < 1e-4
    assert abs(m["PI"] - exp_pi) < 1e-4
    assert abs(m["BI"] - exp_bi) < 1e-4
    assert abs(m["kappa_max"] - exp_kmax) < 1e-4
    assert abs(m["PABAK"] - exp_pabak) < 1e-4
    assert abs(m["gwet_ac1"] - exp_ac1) < 1e-4
    assert abs(m["gwet_ac1_se"] - exp_se) < 1e-4
    assert m["degenerate_zero_se"] is exp_degen


def test_irr_all_same_category_no_div_by_zero():
    m = stats_audit.irr_metrics_2x2(10, 0, 0, 0)
    assert m["p_o"] == 1.0
    assert m["cohen_kappa"] is None
    assert m["kappa_max"] is None
    # For binary tables p_e_ac1 = 2 * p_bar * (1 - p_bar) == 0.0 when all agree, so AC1 == 1.0 (no paradox).
    assert m["gwet_ac1"] == 1.0
    assert m["gwet_ac1_se"] == 0.0
    assert m["degenerate_zero_se"] is True
    assert m["PABAK"] == 1.0

    paired = stats_audit.irr_from_pairs([True, True, False, True], [True, True, False, True])
    assert paired["p_o"] == 1.0 and paired["gwet_ac1"] == 1.0 and paired["gwet_ac1_se"] == 0.0


def test_krippendorff_alpha_ordinal_matches_d6_and_handles_missing():
    # Exact matrices from Phase 2 bench_d6_stats.py
    skew_mat = [
        [5, 5] if i < 60 else [4, 4] if i < 92 else [5, 4] if i < 96 else [4, 3]
        for i in range(100)
    ]
    spread_mat = []
    for i in range(100):
        base = (i % 5) + 1
        r2 = base if i < 92 else (base + 1 if base < 5 else 4)
        spread_mat.append([base, r2])
    assert abs(stats_audit.krippendorff_alpha_ordinal(skew_mat) - 0.9078) < 1e-4
    assert abs(stats_audit.krippendorff_alpha_ordinal(spread_mat) - 0.9796) < 1e-4

    # Missing ratings (None / NaN) and single-rater rows dropped cleanly.
    with_missing = [
        [1, 1, None],
        [2, float("nan"), 2],
        [3, 3, 3],
        [4, None, None],
        [5, 5, 4],
    ]
    alpha = stats_audit.krippendorff_alpha_ordinal(with_missing)
    assert alpha is not None and 0.8 < alpha < 1.0

    # Zero variance -> None instead of ZeroDivisionError.
    assert stats_audit.krippendorff_alpha_ordinal([[5, 5], [5, 5], [5, None]]) is None
    assert stats_audit.krippendorff_alpha_ordinal([[1, None], [2, None]]) is None


def test_classify_audit_tier_and_tiny_denominator_warnings():
    t3 = stats_audit.classify_audit_tier(3, purpose="release_gate")
    assert t3["audit_tier"] == "smoke"
    assert t3["meets_requested_tier"] is False
    assert t3["denominator_warning"] is True
    assert any("Tiny denominator" in w for w in t3["warnings"])
    assert abs(t3["zero_defect_cp_lower_2s"] - 0.2924) < 1e-4
    assert abs(t3["zero_defect_max_defect_rate_1s"] - 0.6316) < 1e-4

    assert stats_audit.classify_audit_tier(30)["audit_tier"] == "calibration"
    assert stats_audit.classify_audit_tier(59)["audit_tier"] == "release_gate"
    assert stats_audit.classify_audit_tier(199)["audit_tier"] == "ab_delta"

    # Cluster design effect reduces n=60 (m=3, ICC=0.5 -> DEFF=2.0 -> n_eff=30) from release_gate to calibration.
    clustered = stats_audit.classify_audit_tier(60, purpose="release_gate", icc=0.5, mean_cluster_size=3.0)
    assert clustered["deff"] == pytest.approx(2.0)
    assert clustered["n_eff"] == pytest.approx(30.0)
    assert clustered["zero_defect_cp_n"] == 30
    assert clustered["audit_tier"] == "calibration"
    assert clustered["meets_requested_tier"] is False
    ref30 = stats_audit.classify_audit_tier(30)
    assert clustered["zero_defect_cp_lower_2s"] == pytest.approx(ref30["zero_defect_cp_lower_2s"], abs=1e-12)
    assert clustered["zero_defect_cp_lower_1s"] == pytest.approx(ref30["zero_defect_cp_lower_1s"], abs=1e-12)
    assert clustered["zero_defect_max_defect_rate_1s"] == pytest.approx(0.0950, abs=1e-3)
    assert any("n_units=60" in w and "n_eff=30.0" in w and "n=30" in w for w in clustered["warnings"])

    # Fractional n_eff uses conservative floor(n_eff) for integer Clopper-Pearson bounds.
    frac = stats_audit.classify_audit_tier(60, icc=0.3, mean_cluster_size=3.0)
    assert frac["n_eff"] == pytest.approx(37.5)
    assert frac["zero_defect_cp_n"] == 37
    ref37 = stats_audit.classify_audit_tier(37)
    assert frac["zero_defect_cp_lower_2s"] == pytest.approx(ref37["zero_defect_cp_lower_2s"], abs=1e-12)

    tiny_clustered = stats_audit.classify_audit_tier(9, icc=0.5, mean_cluster_size=3.0)
    assert tiny_clustered["zero_defect_cp_n"] == 4
    assert any("n_eff=4.5" in w and "cp_n=4" in w for w in tiny_clustered["warnings"])


def test_stats_audit_rejects_bool_and_fractional_irr_requires_n_eval():
    with pytest.raises(ValueError, match="real number"):
        stats_audit.irr_metrics_2x2(True, 0, 0, 1)
    with pytest.raises(ValueError, match="real number"):
        stats_audit.irr_metrics_2x2(0, False, 0, 1)
    with pytest.raises(ValueError, match="n_eval must be explicitly provided"):
        stats_audit.irr_metrics_2x2(0.80, 0.05, 0.05, 0.10)
    with pytest.raises(ValueError, match="n_eval must be explicitly provided"):
        stats_audit.irr_metrics_2x2(0.5, 0.2, 0.2, 0.2)

    explicit = stats_audit.irr_metrics_2x2(0.80, 0.05, 0.05, 0.10, n_eval=100)
    assert explicit["n_eval"] == 100
    assert abs(explicit["gwet_ac1_se"] - 0.0403) < 1e-4
    assert "simplified binomial approximation" in (stats_audit.irr_metrics_2x2.__doc__ or "")

    for fn in (
        lambda: stats_audit.log_beta(True, 1.0),
        lambda: stats_audit.betainc(1.0, 1.0, True),
        lambda: stats_audit.beta_ppf(0.5, True, 1.0),
        lambda: stats_audit.wilson_ci(1, 2, n_eff=True),
        lambda: stats_audit.deff_from_icc([2, 2], True),
        lambda: stats_audit.design_effect_and_neff([0, 1], ["a", "b"], icc=True),
        lambda: stats_audit.classify_audit_tier(10, icc=True),
        lambda: stats_audit.classify_audit_tier(10, mean_cluster_size=True),
        lambda: stats_audit.classify_audit_tier(10, alpha=True),
    ):
        with pytest.raises(ValueError, match="real number"):
            fn()
