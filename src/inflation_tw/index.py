"""Deterministic price-index calculations.

The two public Laspeyres functions deliberately live in this single module.
``laspeyres_fixed_base`` is the fixed-basket sensitivity specification, while
``laspeyres_annual_chained`` updates the basket by calendar year and chains
monthly price relatives.  Multiplying a complete index by a constant only
changes its displayed base and never its growth rates.
"""

from __future__ import annotations

from math import exp, log, sqrt
from statistics import fmean
from typing import Mapping


def _previous_month(period: str) -> str:
    year = int(period[:4])
    month = int(period[-2:])
    if month == 1:
        return f"{year - 1}M12"
    return f"{year}M{month - 1:02d}"


def _validate_weights(weights: Mapping[str, float]) -> None:
    if not weights:
        raise ValueError("Weights are empty")
    if any(float(value) < 0 for value in weights.values()):
        raise ValueError("Weights must be nonnegative")
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-10:
        raise ValueError("Weights must sum to one")


def rebase_to_year(
    series: Mapping[str, float], base_year: int
) -> dict[str, float]:
    values = [value for period, value in series.items() if period.startswith(str(base_year))]
    if len(values) != 12:
        raise ValueError(f"Expected 12 base-year months; found {len(values)}")
    base = fmean(values)
    return {period: float(value) / base for period, value in sorted(series.items())}


def laspeyres_fixed_base(
    category_series: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    *,
    base_year: int,
    start: str,
    end: str,
) -> dict[str, float]:
    """Construct a fixed-base Laspeyres index with a base-year average of one."""
    _validate_weights(weights)
    rebased = {
        code: rebase_to_year(category_series[code], base_year) for code in weights
    }
    periods = sorted(set.intersection(*(set(values) for values in rebased.values())))
    return {
        period: sum(float(weights[code]) * rebased[code][period] for code in weights)
        for period in periods
        if start <= period <= end
    }


def laspeyres_annual_chained(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start: str,
    end: str,
    initial_value: float = 100.0,
    display_base_year: int | None = None,
) -> dict[str, float]:
    """Construct the preregistered annual-weight monthly chained Laspeyres index.

    For month ``t`` in calendar year ``y`` the link is

    ``P[t] / P[t-1] = sum_i w[i, y] * p[i, t] / p[i, t-1]``.

    The first retained month is an arbitrary level anchor.  When
    ``display_base_year`` is supplied, the completed series is multiplied by a
    constant so that the twelve-month average in that year equals 100.
    """
    if start > end:
        raise ValueError("start must not be after end")
    if initial_value <= 0:
        raise ValueError("initial_value must be positive")
    for weights in weights_by_year.values():
        _validate_weights(weights)

    all_codes = sorted(
        {
            code
            for weights in weights_by_year.values()
            for code, value in weights.items()
            if float(value) > 0
        }
    )
    if not all_codes:
        raise ValueError("No weighted price series were supplied")
    common_periods = sorted(
        set.intersection(*(set(category_series[code]) for code in all_codes))
    )
    periods = [period for period in common_periods if start <= period <= end]
    if not periods:
        raise ValueError("No common periods fall within the requested interval")

    output = {periods[0]: float(initial_value)}
    for period in periods[1:]:
        previous = _previous_month(period)
        if previous not in output:
            raise ValueError(f"Non-contiguous monthly sequence before {period}")
        year = int(period[:4])
        if year not in weights_by_year:
            raise ValueError(f"Missing weights for {year}")
        weights = weights_by_year[year]
        if any(
            code not in category_series
            or period not in category_series[code]
            or previous not in category_series[code]
            for code in weights
        ):
            raise ValueError(f"Missing price relative for {period}")
        link = sum(
            float(weights[code])
            * float(category_series[code][period])
            / float(category_series[code][previous])
            for code in weights
            if float(weights[code]) > 0
        )
        output[period] = output[previous] * link

    if display_base_year is not None:
        base_values = [
            value
            for period, value in output.items()
            if period.startswith(f"{display_base_year}M")
        ]
        if len(base_values) != 12:
            raise ValueError(
                f"Expected 12 display-base months; found {len(base_values)}"
            )
        scale = 100.0 / fmean(base_values)
        output = {period: value * scale for period, value in output.items()}
    return output


def fisher_annual_chained(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start: str,
    end: str,
    initial_value: float = 100.0,
    display_base_year: int | None = None,
) -> dict[str, float]:
    """Chain monthly Fisher links using adjacent-year HIES shares.

    The Laspeyres half uses the previous calendar year's shares and the
    Paasche half uses current-year shares.  Their geometric mean is the Fisher
    link.  Annual shares are the finest public expenditure weights available;
    no within-year interpolation is introduced.
    """
    if start > end:
        raise ValueError("start must not be after end")
    for weights in weights_by_year.values():
        _validate_weights(weights)
    codes = sorted(next(iter(weights_by_year.values())))
    common_periods = sorted(
        set.intersection(*(set(category_series[code]) for code in codes))
    )
    periods = [period for period in common_periods if start <= period <= end]
    if not periods:
        raise ValueError("No common periods fall within the requested interval")
    output = {periods[0]: float(initial_value)}
    for period in periods[1:]:
        previous = _previous_month(period)
        if previous not in output:
            raise ValueError(f"Non-contiguous monthly sequence before {period}")
        year = int(period[:4])
        if year not in weights_by_year or year - 1 not in weights_by_year:
            raise ValueError(f"Fisher requires weights for {year - 1} and {year}")
        base_weights = weights_by_year[year - 1]
        current_weights = weights_by_year[year]
        relatives = {
            code: float(category_series[code][period])
            / float(category_series[code][previous])
            for code in current_weights
        }
        if any(value <= 0 for value in relatives.values()):
            raise ValueError(f"Nonpositive price relative for {period}")
        laspeyres = sum(
            base_weights[code] * relatives[code] for code in current_weights
        )
        paasche = 1.0 / sum(
            current_weights[code] / relatives[code] for code in current_weights
        )
        output[period] = output[previous] * sqrt(laspeyres * paasche)
    if display_base_year is not None:
        base_values = [
            value
            for period, value in output.items()
            if period.startswith(f"{display_base_year}M")
        ]
        if len(base_values) != 12:
            raise ValueError(
                f"Expected 12 display-base months; found {len(base_values)}"
            )
        scale = 100.0 / fmean(base_values)
        output = {period: value * scale for period, value in output.items()}
    return output


def tornqvist_annual_chained(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start: str,
    end: str,
    initial_value: float = 100.0,
    display_base_year: int | None = None,
) -> dict[str, float]:
    """Chain Törnqvist links with adjacent-year average budget shares."""
    if start > end:
        raise ValueError("start must not be after end")
    for weights in weights_by_year.values():
        _validate_weights(weights)
    codes = sorted(next(iter(weights_by_year.values())))
    if any(set(weights_by_year[year]) != set(codes) for year in weights_by_year):
        raise ValueError("Annual weight keys differ")
    common_periods = sorted(
        set.intersection(*(set(category_series[code]) for code in codes))
    )
    periods = [period for period in common_periods if start <= period <= end]
    if not periods:
        raise ValueError("No common periods fall within the requested interval")
    output = {periods[0]: float(initial_value)}
    for period in periods[1:]:
        previous = _previous_month(period)
        if previous not in output:
            raise ValueError(f"Non-contiguous monthly sequence before {period}")
        year = int(period[:4])
        if year not in weights_by_year or year - 1 not in weights_by_year:
            raise ValueError(f"Törnqvist requires weights for {year - 1} and {year}")
        log_link = 0.0
        for code in codes:
            relative = float(category_series[code][period]) / float(
                category_series[code][previous]
            )
            if relative <= 0:
                raise ValueError(f"Nonpositive price relative for {period}")
            average_share = 0.5 * (
                float(weights_by_year[year - 1][code])
                + float(weights_by_year[year][code])
            )
            log_link += average_share * log(relative)
        output[period] = output[previous] * exp(log_link)
    if display_base_year is not None:
        base_values = [
            value
            for period, value in output.items()
            if period.startswith(f"{display_base_year}M")
        ]
        if len(base_values) != 12:
            raise ValueError(
                f"Expected 12 display-base months; found {len(base_values)}"
            )
        scale = 100.0 / fmean(base_values)
        output = {period: value * scale for period, value in output.items()}
    return output


def laspeyres_annual_point_linked(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_year: Mapping[int, Mapping[str, float]],
    *,
    start_link_period: str,
    end: str,
    initial_value: float = 100.0,
) -> dict[str, float]:
    """Point-link annual Laspeyres segments at each preceding December.

    This helper mirrors the official CPI compilation formula used by Gate A.
    The published annual weights already represent consumption values updated
    to the preceding December.  Therefore each annual segment is the weighted
    arithmetic mean of component relatives to that December, multiplied by the
    preceding-December linked total.  It is separate from the manuscript's
    explicitly specified monthly chained sensitivity.
    """
    if not start_link_period.endswith("M12"):
        raise ValueError("The official annual link period must be December")
    if start_link_period > end:
        raise ValueError("start_link_period must not be after end")
    output = {start_link_period: float(initial_value)}
    first_year = int(start_link_period[:4]) + 1
    final_year = int(end[:4])
    previous_link_value = float(initial_value)
    for year in range(first_year, final_year + 1):
        if year not in weights_by_year:
            raise ValueError(f"Missing weights for {year}")
        weights = weights_by_year[year]
        _validate_weights(weights)
        previous_december = f"{year - 1}M12"
        for month in range(1, 13):
            period = f"{year}M{month:02d}"
            if period > end:
                break
            link = sum(
                float(weight)
                * float(category_series[code][period])
                / float(category_series[code][previous_december])
                for code, weight in weights.items()
                if float(weight) > 0
            )
            output[period] = previous_link_value * link
        december = f"{year}M12"
        if december in output:
            previous_link_value = output[december]
    return output


def laspeyres_annual_point_linked_monthly_weights(
    category_series: Mapping[str, Mapping[str, float]],
    weights_by_period: Mapping[str, Mapping[str, float]],
    *,
    start_link_period: str,
    end: str,
    initial_value: float = 100.0,
) -> dict[str, float]:
    """Official December point links with month-specific seasonal weights."""
    if not start_link_period.endswith("M12"):
        raise ValueError("The official annual link period must be December")
    output = {start_link_period: float(initial_value)}
    previous_link_value = float(initial_value)
    for year in range(int(start_link_period[:4]) + 1, int(end[:4]) + 1):
        previous_december = f"{year - 1}M12"
        for month in range(1, 13):
            period = f"{year}M{month:02d}"
            if period > end:
                break
            if period not in weights_by_period:
                raise ValueError(f"Missing weights for {period}")
            weights = weights_by_period[period]
            _validate_weights(weights)
            link = sum(
                float(weight)
                * float(category_series[code][period])
                / float(category_series[code][previous_december])
                for code, weight in weights.items()
                if float(weight) > 0
            )
            output[period] = previous_link_value * link
        december = f"{year}M12"
        if december in output:
            previous_link_value = output[december]
    return output


# Backward-compatible name retained for the already committed gate record.
# New code and all manuscript-facing outputs use the explicit fixed-base name.
laspeyres_index = laspeyres_fixed_base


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
