"""Category decomposition of the Q1-minus-Q5 inflation gap."""

from __future__ import annotations

from typing import Mapping


def category_gap_contributions(
    category_series: Mapping[str, Mapping[str, float]],
    q1_weights_by_year: Mapping[int, Mapping[str, float]],
    q5_weights_by_year: Mapping[int, Mapping[str, float]],
    direct_gap: Mapping[str, float],
    *,
    start: str,
    end: str,
) -> list[dict[str, object]]:
    """Apply the preregistered annual-share contribution formula.

    For each category ``i`` and month ``t`` the contribution is
    ``(w_q1 - w_q5) * 100 * (p_t / p_t-12 - 1)``.  The residual is reported
    explicitly because annual chaining and within-year compounding make the
    arithmetic contribution sum an approximation to the direct index gap.
    """
    codes = sorted(next(iter(q1_weights_by_year.values())))
    if any(set(weights) != set(codes) for weights in q1_weights_by_year.values()):
        raise ValueError("Q1 annual weight keys differ")
    if any(set(weights) != set(codes) for weights in q5_weights_by_year.values()):
        raise ValueError("Q5 annual weight keys differ")
    periods = [
        period for period in sorted(direct_gap) if start <= period <= end
    ]
    rows: list[dict[str, object]] = []
    for period in periods:
        year = int(period[:4])
        lag = f"{year - 1}{period[4:]}"
        if year not in q1_weights_by_year or year not in q5_weights_by_year:
            raise ValueError(f"Missing HIES weights for {year}")
        total = 0.0
        for code in codes:
            if period not in category_series[code] or lag not in category_series[code]:
                raise ValueError(f"Missing category price for {period} {code}")
            inflation = 100.0 * (
                float(category_series[code][period])
                / float(category_series[code][lag])
                - 1.0
            )
            weight_difference = (
                float(q1_weights_by_year[year][code])
                - float(q5_weights_by_year[year][code])
            )
            contribution = weight_difference * inflation
            total += contribution
            rows.append(
                {
                    "period": period,
                    "component": code,
                    "q1_weight": float(q1_weights_by_year[year][code]),
                    "q5_weight": float(q5_weights_by_year[year][code]),
                    "weight_difference": weight_difference,
                    "category_yoy_pct": inflation,
                    "contribution_pp": contribution,
                    "direct_gap_pp": float(direct_gap[period]),
                }
            )
        residual = float(direct_gap[period]) - total
        rows.append(
            {
                "period": period,
                "component": "TOTAL_CONTRIBUTION",
                "q1_weight": "",
                "q5_weight": "",
                "weight_difference": "",
                "category_yoy_pct": "",
                "contribution_pp": total,
                "direct_gap_pp": float(direct_gap[period]),
            }
        )
        rows.append(
            {
                "period": period,
                "component": "RESIDUAL",
                "q1_weight": "",
                "q5_weight": "",
                "weight_difference": "",
                "category_yoy_pct": "",
                "contribution_pp": residual,
                "direct_gap_pp": float(direct_gap[period]),
            }
        )
        if abs(total + residual - float(direct_gap[period])) > 1e-12:
            raise AssertionError(f"Contribution identity does not close for {period}")
    return rows
