"""Pure-stdlib statistical audit helpers (zero ``scipy`` dependency).

Implements exact/conservative small-sample inference, cluster-aware design
effect adjustments, paradox-aware inter-rater reliability metrics, ordinal
Krippendorff's alpha, and evaluation audit-tier classification.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

_SQRT2 = math.sqrt(2.0)
_BETAINC_MAX_ITER = 500
_BETAINC_EPS = 1e-14
_BETAINC_FPMIN = 1e-300


def _validate_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approx + Halley refinement)."""
    p = _validate_real(p, "p")
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p!r}")

    # Acklam (2003) coefficients.
    a = (
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    )
    b = (
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Two Halley steps bring Acklam (~1e-9) to full float64 precision.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _norm_cdf(x) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def log_beta(a: float, b: float) -> float:
    a = _validate_real(a, "a")
    b = _validate_real(b, "b")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta parameters must be positive, got a={a!r}, b={b!r}")
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETAINC_FPMIN:
        d = _BETAINC_FPMIN
    d = 1.0 / d
    h = d

    for m in range(1, _BETAINC_MAX_ITER + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETAINC_FPMIN:
            d = _BETAINC_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETAINC_FPMIN:
            c = _BETAINC_FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETAINC_FPMIN:
            d = _BETAINC_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETAINC_FPMIN:
            c = _BETAINC_FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _BETAINC_EPS:
            return h
    raise ArithmeticError(f"betainc continued fraction did not converge for a={a}, b={b}, x={x}")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) using Lentz CF + symmetry."""
    a = _validate_real(a, "a")
    b = _validate_real(b, "b")
    x = _validate_real(x, "x")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta parameters must be positive, got a={a!r}, b={b!r}")
    if not (0.0 <= x <= 1.0):
        raise ValueError(f"x must lie in [0, 1], got {x!r}")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - betainc(b, a, 1.0 - x)
    log_front = a * math.log(x) + b * math.log1p(-x) - log_beta(a, b) - math.log(a)
    if log_front < -745.0:
        return 0.0
    return min(1.0, max(0.0, math.exp(log_front) * _betacf(a, b, x)))


def beta_ppf(q: float, a: float, b: float, *, max_iter: int = 100, tol: float = 1e-13) -> float:
    """Inverse regularized incomplete beta function via bracketed bisection."""
    q = _validate_real(q, "q")
    a = _validate_real(a, "a")
    b = _validate_real(b, "b")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must lie in [0, 1], got {q!r}")
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta parameters must be positive, got a={a!r}, b={b!r}")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    if a == 1.0:
        return 1.0 - (1.0 - q) ** (1.0 / b)
    if b == 1.0:
        return q ** (1.0 / a)

    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi or (hi - lo) <= tol * max(1.0, mid):
            return mid
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _validate_counts(k: int, n: int, alpha: float) -> None:
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError("k and n must be integers")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n ({n}), got {k}")
    alpha = _validate_real(alpha, "alpha")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")


def clopper_pearson_ci(
    k: int,
    n: int,
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval.

    When ``two_sided=False``, returns the exact one-sided lower confidence bound
    ``(lower, 1.0)`` so ``1.0 - lower`` is the one-sided upper defect-rate ceiling.
    """
    _validate_counts(k, n, alpha)
    if two_sided:
        lo = 0.0 if k == 0 else beta_ppf(alpha / 2.0, float(k), float(n - k + 1))
        hi = 1.0 if k == n else beta_ppf(1.0 - alpha / 2.0, float(k + 1), float(n - k))
        return lo, hi
    lo = 0.0 if k == 0 else beta_ppf(alpha, float(k), float(n - k + 1))
    return lo, 1.0


def clopper_pearson_one_sided_upper(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided upper confidence bound for binomial rate ``k / n``."""
    _validate_counts(k, n, alpha)
    if k == n:
        return 1.0
    return beta_ppf(1.0 - alpha, float(k + 1), float(n - k))


def wilson_ci(
    k: int | float,
    n: int | float,
    *,
    alpha: float = 0.05,
    n_eff: float | None = None,
) -> tuple[float, float]:
    """Wilson score confidence interval; supports effective sample size ``n_eff``."""
    k = _validate_real(k, "k")
    n = _validate_real(n, "n")
    alpha = _validate_real(alpha, "alpha")
    if n <= 0.0:
        raise ValueError(f"n must be > 0, got {n}")
    if k < 0.0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n ({n}), got {k}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    effective_n = n if n_eff is None else _validate_real(n_eff, "n_eff")
    if effective_n <= 0.0:
        raise ValueError(f"n_eff must be > 0, got {n_eff!r}")
    z = _norm_ppf(1.0 - alpha / 2.0)
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / effective_n
    center = (p + z2 / (2.0 * effective_n)) / denom
    half = z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * effective_n)) / effective_n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_diff_ci(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Unpaired Newcombe (1998) Method 10 hybrid Wilson score CI for ``p1 - p2``."""
    _validate_counts(k1, n1, alpha)
    _validate_counts(k2, n2, alpha)
    p1 = k1 / n1
    p2 = k2 / n2
    l1, u1 = wilson_ci(k1, n1, alpha=alpha)
    l2, u2 = wilson_ci(k2, n2, alpha=alpha)
    diff = p1 - p2
    lo = max(-1.0, diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    hi = min(1.0, diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return diff, lo, hi


def newcombe_paired_diff_ci(
    a: int,
    b: int,
    c: int,
    d: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired Newcombe (1998) Method 10 score CI for ``(a+b)/n - (a+c)/n``."""
    for name, val in (("a", a), ("b", b), ("c", c), ("d", d)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    alpha = _validate_real(alpha, "alpha")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    n = a + b + c + d
    if n < 1:
        raise ValueError("Paired 2x2 table total must be >= 1")
    k1 = a + b
    k2 = a + c
    p1 = k1 / n
    p2 = k2 / n
    diff = p1 - p2
    l1, u1 = wilson_ci(k1, n, alpha=alpha)
    l2, u2 = wilson_ci(k2, n, alpha=alpha)
    denom_phi = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom_phi == 0.0:
        phi = 0.0
    else:
        phi = (a * d - b * c) / denom_phi
    dl1, du1 = p1 - l1, u1 - p1
    dl2, du2 = p2 - l2, u2 - p2
    lo_rad = max(0.0, dl1 * dl1 - 2.0 * phi * dl1 * du2 + du2 * du2)
    hi_rad = max(0.0, du1 * du1 - 2.0 * phi * du1 * dl2 + dl2 * dl2)
    return diff, max(-1.0, diff - math.sqrt(lo_rad)), min(1.0, diff + math.sqrt(hi_rad))


def deff_from_icc(group_sizes: Sequence[int], icc: float) -> tuple[float, float, float]:
    """Compute ``(m_bar, deff, n_eff)`` from cluster sizes and ICC in ``[0, 1]``."""
    if not group_sizes or any(isinstance(m, bool) or not isinstance(m, int) or m <= 0 for m in group_sizes):
        raise ValueError("group_sizes must be a non-empty sequence of positive integers")
    icc = _validate_real(icc, "icc")
    if icc < 0.0 or icc > 1.0:
        raise ValueError(f"icc must lie in [0, 1], got {icc!r}")
    total_n = sum(group_sizes)
    n_groups = len(group_sizes)
    if n_groups > 1:
        sum_sq = sum(m * m for m in group_sizes)
        m_bar = (total_n - sum_sq / total_n) / (n_groups - 1)
    else:
        m_bar = float(total_n)
    deff = 1.0 + (m_bar - 1.0) * icc
    n_eff = min(float(total_n), total_n / deff)
    return m_bar, deff, n_eff


def design_effect_and_neff(
    outcomes: Sequence[int | float | bool],
    group_ids: Sequence[Any],
    *,
    icc: float | None = None,
) -> dict[str, Any]:
    """Estimate cluster design effect (DEFF) and effective sample size ``n_eff``."""
    if len(outcomes) != len(group_ids):
        raise ValueError("outcomes and group_ids must have the same length")
    n_total = len(outcomes)
    if n_total == 0:
        raise ValueError("outcomes must be non-empty")

    clusters: dict[Any, list[float]] = defaultdict(list)
    for y, g in zip(outcomes, group_ids, strict=True):
        val = float(y)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite outcome value: {y!r}")
        clusters[g].append(val)

    group_sizes = [len(vals) for vals in clusters.values()]
    n_groups = len(group_sizes)
    if n_groups > 1:
        sum_sq = sum(m * m for m in group_sizes)
        m_bar = (n_total - sum_sq / n_total) / (n_groups - 1)
    else:
        m_bar = float(n_total)

    if icc is not None:
        icc = _validate_real(icc, "icc")
        if icc < 0.0 or icc > 1.0:
            raise ValueError(f"icc must lie in [0, 1], got {icc!r}")
        icc_raw: float | None = icc
        icc_used = icc
        icc_source = "caller"
    elif n_groups == 1 or m_bar <= 1.0:
        # Singleton clusters carry zero within-cluster correlation; a single
        # cluster cannot estimate between-cluster variance so default conservatively to 0 unless supplied.
        icc_raw = 0.0
        icc_used = 0.0
        icc_source = "degenerate_singleton" if m_bar <= 1.0 else "single_cluster_default"
    else:
        grand_mean = sum(float(y) for y in outcomes) / n_total
        ssb = sum(len(vals) * (sum(vals) / len(vals) - grand_mean) ** 2 for vals in clusters.values())
        ssw = sum(
            (v - sum(vals) / len(vals)) ** 2
            for vals in clusters.values()
            for v in vals
        )
        dfb = n_groups - 1
        dfw = n_total - n_groups
        msb = ssb / dfb
        msw = ssw / dfw
        denom = msb + (m_bar - 1.0) * msw
        if denom <= 0.0:
            icc_raw = 0.0
            icc_used = 0.0
            icc_source = "zero_variance"
        else:
            icc_raw = (msb - msw) / denom
            icc_used = max(0.0, min(1.0, icc_raw))
            icc_source = "anova_estimated"

    deff = 1.0 + (m_bar - 1.0) * icc_used
    n_eff = min(float(n_total), n_total / deff)
    return {
        "n_obs": n_total,
        "n_clusters": n_groups,
        "mean_cluster_size": m_bar,
        "icc_raw": icc_raw,
        "icc": icc_used,
        "icc_source": icc_source,
        "deff": deff,
        "n_eff": n_eff,
    }


def cluster_wilson_ci(
    outcomes: Sequence[int | bool],
    group_ids: Sequence[Any],
    *,
    alpha: float = 0.05,
    icc: float | None = None,
) -> dict[str, Any]:
    """DEFF-adjusted Wilson score CI for binary outcomes clustered by ``group_ids``."""
    binary = []
    for y in outcomes:
        if isinstance(y, bool):
            binary.append(1 if y else 0)
        elif isinstance(y, int) and y in (0, 1):
            binary.append(y)
        else:
            raise ValueError(f"Binary outcomes must be bool or 0/1 int, got {y!r}")
    deff_info = design_effect_and_neff(binary, group_ids, icc=icc)
    k = sum(binary)
    n = len(binary)
    lo, hi = wilson_ci(k, n, alpha=alpha, n_eff=deff_info["n_eff"])
    return {
        "k": k,
        "n": n,
        "proportion": k / n,
        "alpha": alpha,
        "ci_low": lo,
        "ci_high": hi,
        **deff_info,
    }


def irr_metrics_2x2(
    a: float,
    b: float,
    c: float,
    d: float,
    *,
    n_eval: int | None = None,
) -> dict[str, Any]:
    """2x2 inter-rater reliability with paradox diagnostics and zero-variance guards.

    Accepts cell counts or proportions ``(a, b, c, d)`` laid out as
    ``[[yes/yes, yes/no], [no/yes, no/no]]``. When any cell is a non-integer
    proportion (or the sum is not a positive integer count), ``n_eval`` must be
    supplied explicitly.

    Note:
        ``gwet_ac1_se`` reports the simplified binomial approximation
        ``sqrt(p_o * (1 - p_o) / n_eval) / (1 - p_e_ac1)`` rather than Gwet's
        full delta-method variance estimator.
    """
    validated_cells = []
    for name, val in (("a", a), ("b", b), ("c", c), ("d", d)):
        fval = _validate_real(val, f"cell {name}")
        if fval < 0.0:
            raise ValueError(f"Cell {name} must be finite and non-negative, got {val!r}")
        validated_cells.append(fval)
    fa, fb, fc, fd = validated_cells
    total = fa + fb + fc + fd
    if total <= 0.0:
        raise ValueError("2x2 table sum must be > 0")
    if n_eval is None:
        has_fractional = any(isinstance(val, float) and not val.is_integer() for val in (a, b, c, d))
        if has_fractional:
            raise ValueError("n_eval must be explicitly provided when cell values are non-integer proportions")
        if total >= 1.0 and abs(total - round(total)) < 1e-9:
            eval_n = int(round(total))
        else:
            raise ValueError("n_eval must be explicitly provided when cell total is not a positive integer count")
    else:
        if isinstance(n_eval, bool) or not isinstance(n_eval, int) or n_eval < 1:
            raise ValueError(f"n_eval must be a positive integer, got {n_eval!r}")
        eval_n = n_eval

    pa, pb, pc, pd = fa / total, fb / total, fc / total, fd / total
    po = pa + pd
    p1_yes = pa + pb
    p2_yes = pa + pc
    pe_kappa = p1_yes * p2_yes + (1.0 - p1_yes) * (1.0 - p2_yes)
    kappa = (po - pe_kappa) / (1.0 - pe_kappa) if pe_kappa < 1.0 else None
    pi = abs(pa - pd)
    bi = abs(pb - pc)
    pmax = min(p1_yes, p2_yes) + min(1.0 - p1_yes, 1.0 - p2_yes)
    kmax = (pmax - pe_kappa) / (1.0 - pe_kappa) if pe_kappa < 1.0 else None
    pabak = 2.0 * po - 1.0
    pbar = 0.5 * (p1_yes + p2_yes)
    pe_ac1 = 2.0 * pbar * (1.0 - pbar)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if pe_ac1 < 1.0 else None

    if pe_ac1 < 1.0 and 0.0 < po < 1.0:
        ac1_se = math.sqrt(po * (1.0 - po) / eval_n) / (1.0 - pe_ac1)
    else:
        ac1_se = 0.0

    degenerate_zero_se = po == 1.0 or po == 0.0
    warnings: list[str] = []
    if degenerate_zero_se:
        warnings.append("Zero observed disagreement/agreement variance; asymptotic SE is 0.")
    if pi >= 0.6:
        warnings.append("High prevalence index (PI >= 0.60); Cohen's kappa may suffer prevalence paradox.")
    if bi >= 0.2:
        warnings.append("Substantial bias index (BI >= 0.20); check marginal rater shift and kappa_max.")
    if kappa is None:
        warnings.append("Cohen's kappa is undefined because expected agreement p_e == 1.0.")

    return {
        "n_eval": eval_n,
        "p_o": po,
        "p_e_kappa": pe_kappa,
        "cohen_kappa": kappa,
        "PI": pi,
        "BI": bi,
        "kappa_max": kmax,
        "PABAK": pabak,
        "p_e_ac1": pe_ac1,
        "gwet_ac1": ac1,
        "gwet_ac1_se": ac1_se,
        "degenerate_zero_se": degenerate_zero_se,
        "warnings": warnings,
    }


def irr_from_pairs(
    rater1: Sequence[bool | int],
    rater2: Sequence[bool | int],
    *,
    positive_label: bool | int = True,
) -> dict[str, Any]:
    """Build a 2x2 agreement table from paired binary rater judgments."""
    if len(rater1) != len(rater2):
        raise ValueError("rater1 and rater2 must have equal length")
    if not rater1:
        raise ValueError("Rater sequences must be non-empty")
    a = b = c = d = 0
    for x, y in zip(rater1, rater2, strict=True):
        px = x == positive_label
        py = y == positive_label
        if px and py:
            a += 1
        elif px and not py:
            b += 1
        elif not px and py:
            c += 1
        else:
            d += 1
    return irr_metrics_2x2(a, b, c, d, n_eval=len(rater1))


def krippendorff_alpha_ordinal(matrix: Sequence[Sequence[int | float | None]]) -> float | None:
    """Exact ordinal Krippendorff's alpha handling missing values (``None`` / ``NaN``).

    Returns ``None`` instead of dividing by zero when fewer than two codable
    values exist or when all observed ratings are identical (zero expected disagreement).
    """
    units: list[list[float]] = []
    for row in matrix:
        valid: list[float] = []
        for item in row:
            if item is None:
                continue
            if isinstance(item, bool):
                valid.append(float(int(item)))
            else:
                val = float(item)
                if math.isnan(val):
                    continue
                if math.isinf(val):
                    raise ValueError(f"Non-finite rating in Krippendorff matrix: {item!r}")
                valid.append(val)
        if len(valid) >= 2:
            units.append(valid)

    if not units:
        return None
    cats = sorted({val for u in units for val in u})
    k = len(cats)
    if k <= 1:
        return None
    idx = {c: i for i, c in enumerate(cats)}

    coinc = [[0.0] * k for _ in range(k)]
    for u in units:
        m = len(u)
        weight = 1.0 / (m - 1.0)
        for i in range(m):
            ci = idx[u[i]]
            for j in range(m):
                if i != j:
                    coinc[ci][idx[u[j]]] += weight

    n_c = [sum(row) for row in coinc]
    n_tot = sum(n_c)
    if n_tot <= 1.0:
        return None

    # Prefix sums give O(k^2) ordinal squared distances:
    # delta^2(c, g) = (sum_{r=c..g} n_r - 0.5 * (n_c + n_g))^2
    prefix = [0.0] * (k + 1)
    for i in range(k):
        prefix[i + 1] = prefix[i] + n_c[i]

    d_obs_num = 0.0
    d_exp_num = 0.0
    for c in range(k):
        for g in range(c + 1, k):
            span = (prefix[g + 1] - prefix[c]) - 0.5 * (n_c[c] + n_c[g])
            dist_sq = span * span
            # Symmetric matrix: accumulate both (c, g) and (g, c).
            d_obs_num += 2.0 * coinc[c][g] * dist_sq
            d_exp_num += 2.0 * n_c[c] * n_c[g] * dist_sq

    d_obs = d_obs_num / n_tot
    d_exp = d_exp_num / (n_tot * (n_tot - 1.0))
    if d_exp <= 0.0:
        return None
    return 1.0 - d_obs / d_exp


_TIER_MIN_NEFF: dict[str, int] = {
    "smoke": 1,
    "calibration": 30,
    "release_gate": 59,
    "ab_delta": 199,
}


def classify_audit_tier(
    n_units: int,
    *,
    purpose: str | None = None,
    icc: float = 0.0,
    mean_cluster_size: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Classify independent audit sample size into ``smoke|calibration|release_gate|ab_delta``.

    Attaches explicit denominator warnings for tiny cohorts (``n <= 9``) and exact
    zero-defect Clopper-Pearson bounds for quick audit metadata annotation. When
    ``DEFF > 1.0`` (clustered observations), zero-defect Clopper-Pearson bounds
    use the conservative integer effective sample size ``max(1, floor(n_eff))``.
    """
    if isinstance(n_units, bool) or not isinstance(n_units, int) or n_units < 1:
        raise ValueError(f"n_units must be a positive integer, got {n_units!r}")
    if purpose is not None and purpose not in _TIER_MIN_NEFF:
        raise ValueError(f"Unsupported audit tier purpose: {purpose!r}")
    icc = _validate_real(icc, "icc")
    if icc < 0.0 or icc > 1.0:
        raise ValueError(f"icc must lie in [0, 1], got {icc!r}")
    mean_cluster_size = _validate_real(mean_cluster_size, "mean_cluster_size")
    if mean_cluster_size < 1.0:
        raise ValueError(f"mean_cluster_size must be >= 1.0, got {mean_cluster_size!r}")
    alpha = _validate_real(alpha, "alpha")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    deff = 1.0 + (mean_cluster_size - 1.0) * icc
    n_eff = min(float(n_units), n_units / deff)

    if n_eff >= 199.0:
        tier = "ab_delta"
    elif n_eff >= 59.0:
        tier = "release_gate"
    elif n_eff >= 30.0:
        tier = "calibration"
    else:
        tier = "smoke"

    cp_n = max(1, math.floor(n_eff)) if deff > 1.0 else n_units
    cp_lo_2s, _ = clopper_pearson_ci(cp_n, cp_n, alpha=alpha, two_sided=True)
    cp_lo_1s, _ = clopper_pearson_ci(cp_n, cp_n, alpha=alpha, two_sided=False)
    max_defect_1s = 1.0 - cp_lo_1s

    warnings: list[str] = []
    if n_units <= 9:
        n_label = f"n={n_units}" if cp_n == n_units else f"n={n_units}, n_eff={n_eff:.1f}, cp_n={cp_n}"
        warnings.append(
            f"Tiny denominator warning ({n_label}): suitable only for smoke/wiring checks. "
            f"Even {cp_n}/{cp_n} pass implies exact {(1-alpha)*100:.0f}% 2-sided CP lower bound "
            f"{cp_lo_2s:.4f} and up to {max_defect_1s*100:.2f}% true defect rate (1-sided)."
        )
    elif n_eff < 30.0:
        warnings.append(
            f"Small effective sample size (n_eff={n_eff:.1f} < 30): do not cite as calibration or release gate."
        )
    if deff > 1.0:
        warnings.append(
            f"Cluster design effect applied (DEFF={deff:.2f}, m_bar={mean_cluster_size:.2f}, ICC={icc:.2f}): "
            f"n_eff={n_eff:.1f} from n_units={n_units}; zero-defect CP bounds use conservative n={cp_n}."
        )
    meets_requested = None
    if purpose is not None:
        meets_requested = n_eff >= _TIER_MIN_NEFF[purpose]
        if not meets_requested:
            warnings.append(
                f"Requested tier {purpose!r} requires n_eff >= {_TIER_MIN_NEFF[purpose]}, got {n_eff:.1f}."
            )

    return {
        "audit_tier": tier,
        "requested_tier": purpose,
        "meets_requested_tier": meets_requested,
        "n_units": n_units,
        "deff": deff,
        "n_eff": n_eff,
        "zero_defect_cp_n": cp_n,
        "denominator_warning": bool(n_units <= 9 or n_eff < 30.0),
        "zero_defect_cp_lower_2s": cp_lo_2s,
        "zero_defect_cp_lower_1s": cp_lo_1s,
        "zero_defect_max_defect_rate_1s": max_defect_1s,
        "warnings": warnings,
    }
