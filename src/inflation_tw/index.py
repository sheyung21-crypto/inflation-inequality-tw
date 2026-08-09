"""Deterministic price-index calculations."""

from __future__ import annotations

from statistics import fmean
from typing import Mapping


def rebase_to_year(
    series: Mapping[str, float], base_year: int
) -> dict[str, float]:
    values = [value for period, value in series.items() if period.startswith(str(base_year))]
    if len(values) != 12:
        raise ValueError(f"Expected 12 base-year months; found {len(values)}")
    base = fmean(values)
    return {period: float(value) / base for period, value in sorted(series.items())}


def laspeyres_index(
    category_series: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    *,
    base_year: int,
    start: str,
    end: str,
) -> dict[str, float]:
    rebased = {
        code: rebase_to_year(category_series[code], base_year) for code in weights
    }
    periods = sorted(set.intersection(*(set(values) for values in rebased.values())))
    return {
        period: sum(float(weights[code]) * rebased[code][period] for code in weights)
        for period in periods
        if start <= period <= end
    }


def year_over_year(series: Mapping[str, float]) -> dict[str, float]:
    output: dict[str, float] = {}
    for period, value in sorted(series.items()):
        previous = f"{int(period[:4]) - 1}{period[4:]}"
        if previous in series:
            output[period] = 100.0 * (float(value) / float(series[previous]) - 1.0)
    return output


def fixed_current_year_yoy(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start: str,
    end: str,
) -> dict[str, float]:
    """Use each current year's basket for both sides of its 12-month change."""
    output: dict[str, float] = {}
    for year, weights in sorted(weights_by_year.items()):
        for month in range(1, 13):
            period = f"{year:04d}M{month:02d}"
            previous = f"{year - 1:04d}M{month:02d}"
            if not (start <= period <= end):
                continue
            if any(
                period not in category_series[code]
                or previous not in category_series[code]
                for code in weights
            ):
                continue
            current = sum(
                float(weights[code]) * float(category_series[code][period])
                for code in weights
            )
            lagged = sum(
                float(weights[code]) * float(category_series[code][previous])
                for code in weights
            )
            output[period] = 100.0 * (current / lagged - 1.0)
    return output
