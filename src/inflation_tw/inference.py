"""Preregistered uncertainty propagation and multiple-testing helpers."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from .index import laspeyres_annual_chained, year_over_year


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Return Holm step-down adjusted p-values in the original order."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or np.any(~np.isfinite(values)):
        raise ValueError("Holm p-values must be a finite one-dimensional vector")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Holm p-values must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate(
        np.minimum(1.0, (len(values) - np.arange(len(values))) * ranked)
    )
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted


def bootstrap_two_sided_p(samples: np.ndarray, null: float = 0.0) -> float:
    """Finite-sample two-sided bootstrap tail probability with +1 correction."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Bootstrap samples must be a nonempty finite vector")
    lower = (np.count_nonzero(values <= null) + 1.0) / (len(values) + 1.0)
    upper = (np.count_nonzero(values >= null) + 1.0) / (len(values) + 1.0)
    return float(min(1.0, 2.0 * min(lower, upper)))


def moving_block_trend_analysis(
    values: Sequence[float],
    *,
    block_length: int = 12,
    replications: int = 10_000,
    seed: int = 20260810,
    confidence: float = 0.95,
    alpha: float = 0.05,
    power_target: float = 0.80,
) -> dict[str, float | int]:
    """Estimate a linear trend with circular moving-block residual inference.

    The regression is ``value_t = intercept + slope * t + error_t``.  Circular
    blocks retain within-year serial dependence, while the residual bootstrap
    under the fitted model supplies the confidence interval.  The null
    residual slopes also define the two-sided test and the direction-neutral
    minimum detectable annual trend (MDE).
    """
    observed = np.asarray(values, dtype=float)
    if observed.ndim != 1 or len(observed) < 3 or np.any(~np.isfinite(observed)):
        raise ValueError("Trend values must be a finite one-dimensional vector")
    if not isinstance(block_length, int) or block_length <= 0:
        raise ValueError("block_length must be a positive integer")
    if block_length > len(observed):
        raise ValueError("block_length cannot exceed the series length")
    if replications <= 0:
        raise ValueError("replications must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if not 0.0 < power_target < 1.0:
        raise ValueError("power_target must lie in (0, 1)")

    n_observations = len(observed)
    time = np.arange(n_observations, dtype=float)
    centered_time = time - time.mean()
    time_sum_squares = float(centered_time @ centered_time)
    slope_monthly = float(centered_time @ observed / time_sum_squares)
    intercept = float(observed.mean() - slope_monthly * time.mean())
    fitted = intercept + slope_monthly * time
    residuals = observed - fitted
    centered_residuals = residuals - residuals.mean()
    residual_sd = float(np.std(residuals, ddof=2))

    rng = np.random.default_rng(seed)
    blocks_needed = int(np.ceil(n_observations / block_length))
    starts = rng.integers(
        0,
        n_observations,
        size=(replications, blocks_needed),
        dtype=np.int64,
    )
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_observations
    sampled_residuals = centered_residuals[indices.reshape(replications, -1)[:, :n_observations]]
    null_slopes_monthly = sampled_residuals @ centered_time / time_sum_squares
    null_slopes_annual = 12.0 * null_slopes_monthly
    slope_annual = 12.0 * slope_monthly
    bootstrap_slopes_annual = slope_annual + null_slopes_annual

    tail = (1.0 - confidence) / 2.0
    ci_lower, ci_upper = np.quantile(
        bootstrap_slopes_annual, [tail, 1.0 - tail]
    )
    p_value = (
        np.count_nonzero(np.abs(null_slopes_annual) >= abs(slope_annual)) + 1.0
    ) / (replications + 1.0)
    critical_value = float(np.quantile(np.abs(null_slopes_annual), 1.0 - alpha))

    def achieved_power(effect: float) -> float:
        return float(
            np.mean(np.abs(null_slopes_annual + effect) >= critical_value)
        )

    def directional_mde(direction: float) -> tuple[float, float]:
        if critical_value == 0.0:
            return 0.0, 1.0
        low = 0.0
        high = max(critical_value, np.finfo(float).eps)
        while achieved_power(direction * high) < power_target:
            high *= 2.0
        for _ in range(60):
            midpoint = 0.5 * (low + high)
            if achieved_power(direction * midpoint) >= power_target:
                high = midpoint
            else:
                low = midpoint
        return high, achieved_power(direction * high)

    positive_mde, positive_power = directional_mde(1.0)
    negative_mde, negative_power = directional_mde(-1.0)
    if positive_mde >= negative_mde:
        mde_annual = positive_mde
        power_at_mde = min(positive_power, achieved_power(-positive_mde))
    else:
        mde_annual = negative_mde
        power_at_mde = min(achieved_power(negative_mde), negative_power)

    return {
        "n_observations": n_observations,
        "block_length_months": block_length,
        "replications": replications,
        "seed": seed,
        "intercept_pp": intercept,
        "slope_pp_per_month": slope_monthly,
        "slope_pp_per_year": slope_annual,
        "bootstrap_ci_lower_pp_per_year": float(ci_lower),
        "bootstrap_ci_upper_pp_per_year": float(ci_upper),
        "bootstrap_p_value": float(p_value),
        "residual_sd_pp": residual_sd,
        "alpha": alpha,
        "power_target": power_target,
        "two_sided_critical_pp_per_year": critical_value,
        "positive_mde_pp_per_year": positive_mde,
        "negative_mde_pp_per_year": negative_mde,
        "direction_neutral_mde_pp_per_year": mde_annual,
        "power_at_direction_neutral_mde": power_at_mde,
    }


def cross_year_covariance(
    weights_by_year: Mapping[int, Mapping[str, float]],
    codes: Sequence[str],
) -> np.ndarray:
    """Use observed annual weight dispersion as the conservative covariance proxy."""
    years = sorted(weights_by_year)
    if len(years) < 5:
        raise ValueError("At least five annual weight vectors are required")
    matrix = np.asarray(
        [[float(weights_by_year[year][code]) for code in codes] for year in years],
        dtype=float,
    )
    if np.any(matrix < 0) or np.any(np.abs(matrix.sum(axis=1) - 1.0) > 1e-10):
        raise ValueError("Annual weights must be nonnegative and sum to one")
    return np.cov(matrix, rowvar=False, ddof=1)


def _analysis_periods() -> list[str]:
    return [
        f"{year}M{month:02d}"
        for year in range(2018, 2025)
        for month in range(1, 13)
    ]


def annual_chained_delta_statistics(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    epsilon: float = 1e-6,
) -> dict[str, object]:
    """Numerically propagate cross-year weight covariance through chained YoY.

    Each of the first ``K-1`` shares is perturbed while the final share absorbs
    the opposite perturbation, so every finite-difference vector remains on
    the simplex.  Annual covariance blocks are treated as independent; this is
    the preregistered conservative proxy when design-based errors are absent.
    """
    years = sorted(weights_by_year)
    if years != list(range(2017, 2025)):
        raise ValueError("Delta propagation expects annual weights for 2017--2024")
    codes = sorted(next(iter(weights_by_year.values())))
    if any(set(weights_by_year[year]) != set(codes) for year in years):
        raise ValueError("Annual weight keys differ")
    covariance = cross_year_covariance(weights_by_year, codes)
    free_codes = codes[:-1]
    reference = codes[-1]
    covariance_free = covariance[:-1, :-1]
    periods = _analysis_periods()

    base_index = laspeyres_annual_chained(
        category_series,
        weights_by_year,
        start="2016M12",
        end="2024M12",
    )
    base_yoy = year_over_year(base_index)
    point = np.asarray([base_yoy[period] for period in periods], dtype=float)
    gradients: dict[int, np.ndarray] = {}
    variance = np.zeros(len(periods), dtype=float)

    for year in years:
        gradient = np.empty((len(periods), len(free_codes)), dtype=float)
        for column, code in enumerate(free_codes):
            if (
                float(weights_by_year[year][code]) <= epsilon
                or float(weights_by_year[year][reference]) <= epsilon
            ):
                raise ValueError("Simplex finite difference encountered a boundary")
            plus = {y: dict(weights_by_year[y]) for y in years}
            minus = {y: dict(weights_by_year[y]) for y in years}
            plus[year][code] += epsilon
            plus[year][reference] -= epsilon
            minus[year][code] -= epsilon
            minus[year][reference] += epsilon
            plus_yoy = year_over_year(
                laspeyres_annual_chained(
                    category_series,
                    plus,
                    start="2016M12",
                    end="2024M12",
                )
            )
            minus_yoy = year_over_year(
                laspeyres_annual_chained(
                    category_series,
                    minus,
                    start="2016M12",
                    end="2024M12",
                )
            )
            gradient[:, column] = np.asarray(
                [
                    (plus_yoy[period] - minus_yoy[period]) / (2.0 * epsilon)
                    for period in periods
                ]
            )
        gradients[year] = gradient
        variance += np.einsum(
            "ij,jk,ik->i", gradient, covariance_free, gradient, optimize=True
        )

    variance = np.maximum(variance, 0.0)
    standard_error = np.sqrt(variance)
    return {
        "periods": periods,
        "point": point,
        "standard_error": standard_error,
        "variance": variance,
        "gradients": gradients,
        "covariance": covariance,
        "covariance_free": covariance_free,
        "codes": codes,
    }


def annual_chained_bootstrap_yoy(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    replications: int,
    rng: np.random.Generator | None = None,
    draws: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Resample annual HIES weight vectors and return monthly chained YoY draws."""
    years = sorted(weights_by_year)
    if years != list(range(2017, 2025)):
        raise ValueError("Bootstrap expects annual weights for 2017--2024")
    if replications <= 0:
        raise ValueError("replications must be positive")
    codes = sorted(next(iter(weights_by_year.values())))
    matrix = np.asarray(
        [[float(weights_by_year[year][code]) for code in codes] for year in years],
        dtype=float,
    )
    if draws is None:
        if rng is None:
            raise ValueError("rng is required when draws are not supplied")
        draws = rng.integers(0, len(years), size=(replications, len(years)))
    draws = np.asarray(draws, dtype=np.int64)
    if draws.shape != (replications, len(years)):
        raise ValueError("Bootstrap draw matrix has the wrong shape")
    if np.any((draws < 0) | (draws >= len(years))):
        raise ValueError("Bootstrap draw matrix contains an invalid year index")

    links = np.empty((replications, len(years) * 12), dtype=float)
    position = 0
    for year_index, year in enumerate(years):
        sampled_weights = matrix[draws[:, year_index], :]
        for month in range(1, 13):
            period = f"{year}M{month:02d}"
            previous = f"{year - 1}M12" if month == 1 else f"{year}M{month - 1:02d}"
            relative = np.asarray(
                [
                    float(category_series[code][period])
                    / float(category_series[code][previous])
                    for code in codes
                ]
            )
            links[:, position] = sampled_weights @ relative
            position += 1

    periods = _analysis_periods()
    yoy = np.empty((replications, len(periods)), dtype=float)
    for target_index in range(12, links.shape[1]):
        yoy[:, target_index - 12] = 100.0 * (
            np.prod(links[:, target_index - 11 : target_index + 1], axis=1) - 1.0
        )
    return periods, yoy, draws


def formula_bootstrap_mean_2024(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    draws: np.ndarray,
    *,
    formula: str,
) -> np.ndarray:
    """Return 2024 mean YoY bootstrap draws for a specified index formula."""
    formulas = {
        "annual_chained_laspeyres",
        "fixed_base_laspeyres",
        "fisher",
        "tornqvist",
    }
    if formula not in formulas:
        raise ValueError(f"Unknown formula: {formula}")
    years = sorted(weights_by_year)
    if years != list(range(2017, 2025)):
        raise ValueError("Formula bootstrap expects weights for 2017--2024")
    codes = sorted(next(iter(weights_by_year.values())))
    matrix = np.asarray(
        [[float(weights_by_year[year][code]) for code in codes] for year in years]
    )
    draws = np.asarray(draws, dtype=np.int64)
    replications = draws.shape[0]
    if draws.shape != (replications, 8):
        raise ValueError("Formula-bootstrap draws must have eight annual columns")
    sampled = {
        year: matrix[draws[:, year - 2017], :] for year in years
    }
    fixed_weights = sampled[2018]
    links = np.empty((replications, 24), dtype=float)
    position = 0
    for year in (2023, 2024):
        for month in range(1, 13):
            period = f"{year}M{month:02d}"
            previous = f"{year - 1}M12" if month == 1 else f"{year}M{month - 1:02d}"
            relative = np.asarray(
                [
                    float(category_series[code][period])
                    / float(category_series[code][previous])
                    for code in codes
                ]
            )
            if formula == "annual_chained_laspeyres":
                link = sampled[year] @ relative
            elif formula == "fixed_base_laspeyres":
                link = fixed_weights @ relative
            elif formula == "fisher":
                laspeyres = sampled[year - 1] @ relative
                paasche = 1.0 / np.sum(sampled[year] / relative, axis=1)
                link = np.sqrt(laspeyres * paasche)
            else:
                average_weights = 0.5 * (sampled[year - 1] + sampled[year])
                link = np.exp(average_weights @ np.log(relative))
            links[:, position] = link
            position += 1
    yoy_2024 = np.empty((replications, 12), dtype=float)
    for target in range(12, 24):
        yoy_2024[:, target - 12] = 100.0 * (
            np.prod(links[:, target - 11 : target + 1], axis=1) - 1.0
        )
    return yoy_2024.mean(axis=1)


def normal_two_sided_p(estimate: np.ndarray, standard_error: np.ndarray) -> np.ndarray:
    estimate = np.asarray(estimate, dtype=float)
    standard_error = np.asarray(standard_error, dtype=float)
    if estimate.shape != standard_error.shape:
        raise ValueError("Estimate and standard-error shapes differ")
    output = np.ones_like(estimate)
    positive = standard_error > 0
    output[positive] = 2.0 * stats.norm.sf(
        np.abs(estimate[positive] / standard_error[positive])
    )
    output[~positive & (estimate != 0)] = 0.0
    return output
