#!/usr/bin/env python3
"""Single deterministic entry point for the complete study."""

from __future__ import annotations

import sys
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import aggregate_hies_weights, read_concordance
from inflation_tw.index import (
    laspeyres_annual_chained,
    laspeyres_fixed_base,
    rebase_to_year,
    year_over_year,
)
from inflation_tw.inference import (
    annual_chained_bootstrap_yoy,
    annual_chained_delta_statistics,
    bootstrap_two_sided_p,
    holm_adjust,
    normal_two_sided_p,
)
from inflation_tw.ingest import read_cpi_basic, read_hies_panel, select_cpi_top_categories
from inflation_tw.provenance import write_csv
from scripts.verify_external import (
    _refresh_results_manifest,
    main as verify_external_main,
    verify_source_hashes,
)


GROUPS = ("general", "q1", "q2", "q3", "q4", "q5")
CPI_CODES = tuple(f"CPI{number:02d}" for number in range(1, 8))
ANALYSIS_START = "2018M01"
ANALYSIS_END = "2024M12"


def _clear_generated_results() -> None:
    """Delete only prior table and figure outputs before reproduction."""
    expected = {
        (ROOT / "results" / "tables").resolve(),
        (ROOT / "results" / "figures").resolve(),
    }
    for directory in expected:
        if directory not in expected or directory.parent != (ROOT / "results").resolve():
            raise AssertionError(f"Unsafe generated-output path: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        paths = sorted(directory.rglob("*"), key=lambda path: len(path.parts), reverse=True)
        for path in paths:
            resolved = path.resolve()
            if directory not in resolved.parents:
                raise AssertionError(f"Generated output escaped its directory: {resolved}")
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()


def quintile_index_analysis(write_outputs: bool = True) -> dict[str, object]:
    """Build annual-chained and fixed-2018 indices for all HIES groups."""
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    cpi = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    prices = {code: cpi[code] for code in CPI_CODES}

    weights_by_group: dict[str, dict[int, dict[str, float]]] = {
        group: {} for group in GROUPS
    }
    weight_rows: list[dict[str, object]] = []
    for group in GROUPS:
        for year in range(2017, 2025):
            weights, excluded_share, total = aggregate_hies_weights(
                hies_rows,
                concordance,
                year=year,
                group=group,
            )
            if set(weights) != set(CPI_CODES):
                raise AssertionError(f"Missing CPI group in HIES weights for {year} {group}")
            weight_sum = sum(weights.values())
            if abs(weight_sum - 1.0) > 1e-12:
                raise AssertionError(f"HIES weights do not sum to one for {year} {group}")
            if excluded_share != 0.0:
                raise AssertionError(f"HIES expenditure is excluded for {year} {group}")
            weights_by_group[group][year] = weights
            weight_rows.append(
                {
                    "year": year,
                    "group": group,
                    "public_cells": 19,
                    "mapped_cpi_groups": len(weights),
                    "consumption_expenditure_ntd": f"{total:.10f}",
                    "weight_sum": f"{weight_sum:.10f}",
                    "excluded_share": f"{excluded_share:.10f}",
                    **{
                        f"{code.lower()}_weight": f"{weights[code]:.10f}"
                        for code in CPI_CODES
                    },
                    "pass": "true",
                }
            )

    official_index = {
        period: 100.0 * value
        for period, value in rebase_to_year(cpi["official"], 2018).items()
    }
    official_yoy = year_over_year(official_index)
    indices: dict[str, dict[str, dict[str, float]]] = {}
    monthly_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    sensitivity_rows: list[dict[str, object]] = []

    for group in GROUPS:
        chained = laspeyres_annual_chained(
            prices,
            weights_by_group[group],
            start="2016M12",
            end=ANALYSIS_END,
            display_base_year=2018,
        )
        fixed = laspeyres_fixed_base(
            prices,
            weights_by_group[group][2018],
            base_year=2018,
            start="2017M01",
            end=ANALYSIS_END,
        )
        fixed = {period: 100.0 * value for period, value in fixed.items()}
        chained_yoy = year_over_year(chained)
        fixed_yoy = year_over_year(fixed)
        periods = [
            period
            for period in sorted(chained_yoy)
            if ANALYSIS_START <= period <= ANALYSIS_END
        ]
        if periods != [
            f"{year}M{month:02d}"
            for year in range(2018, 2025)
            for month in range(1, 13)
        ]:
            raise AssertionError(f"Unexpected complete monthly sample for {group}")
        if set(periods) - set(fixed_yoy):
            raise AssertionError(f"Fixed-base comparison is incomplete for {group}")

        indices[group] = {
            "annual_chained_index": chained,
            "annual_chained_yoy": chained_yoy,
            "fixed_base_index": fixed,
            "fixed_base_yoy": fixed_yoy,
        }
        for period in periods:
            monthly_rows.append(
                {
                    "period": period.replace("M", "-"),
                    "group": group,
                    "annual_chained_index_2018_100": f"{chained[period]:.10f}",
                    "annual_chained_yoy_pct": f"{chained_yoy[period]:.10f}",
                    "fixed_base_index_2018_100": f"{fixed[period]:.10f}",
                    "fixed_base_yoy_pct": f"{fixed_yoy[period]:.10f}",
                    "official_index_2018_100": f"{official_index[period]:.10f}",
                    "official_yoy_pct": f"{official_yoy[period]:.10f}",
                    "annual_chained_minus_official_pp": f"{chained_yoy[period] - official_yoy[period]:.10f}",
                    "fixed_minus_chained_pp": f"{fixed_yoy[period] - chained_yoy[period]:.10f}",
                }
            )

        all_yoy = [chained_yoy[period] for period in periods]
        official_differences = [
            chained_yoy[period] - official_yoy[period] for period in periods
        ]
        year_2024 = [chained_yoy[f"2024M{month:02d}"] for month in range(1, 13)]
        cumulative = 100.0 * (chained[ANALYSIS_END] / chained[ANALYSIS_START] - 1.0)
        summary_rows.append(
            {
                "group": group,
                "months": len(periods),
                "start": ANALYSIS_START.replace("M", "-"),
                "end": ANALYSIS_END.replace("M", "-"),
                "mean_yoy_pct": f"{fmean(all_yoy):.10f}",
                "minimum_yoy_pct": f"{min(all_yoy):.10f}",
                "maximum_yoy_pct": f"{max(all_yoy):.10f}",
                "mean_2024_yoy_pct": f"{fmean(year_2024):.10f}",
                "december_2024_yoy_pct": f"{chained_yoy[ANALYSIS_END]:.10f}",
                "cumulative_2018m01_to_2024m12_pct": f"{cumulative:.10f}",
                "mean_difference_from_official_pp": f"{fmean(official_differences):.10f}",
                "max_absolute_difference_from_official_pp": f"{max(abs(value) for value in official_differences):.10f}",
            }
        )

        formula_differences = [
            fixed_yoy[period] - chained_yoy[period] for period in periods
        ]
        worst_index = max(
            range(len(periods)), key=lambda index: abs(formula_differences[index])
        )
        fixed_cumulative = 100.0 * (
            fixed[ANALYSIS_END] / fixed[ANALYSIS_START] - 1.0
        )
        sensitivity_rows.append(
            {
                "group": group,
                "months": len(periods),
                "mean_annual_chained_yoy_pct": f"{fmean(all_yoy):.10f}",
                "mean_fixed_base_yoy_pct": f"{fmean(fixed_yoy[period] for period in periods):.10f}",
                "mean_fixed_minus_chained_pp": f"{fmean(formula_differences):.10f}",
                "max_absolute_fixed_minus_chained_pp": f"{abs(formula_differences[worst_index]):.10f}",
                "worst_period": periods[worst_index].replace("M", "-"),
                "december_2024_fixed_minus_chained_pp": f"{formula_differences[-1]:.10f}",
                "annual_chained_cumulative_pct": f"{cumulative:.10f}",
                "fixed_base_cumulative_pct": f"{fixed_cumulative:.10f}",
                "fixed_minus_chained_cumulative_pp": f"{fixed_cumulative - cumulative:.10f}",
            }
        )

    official_periods = [
        f"{year}M{month:02d}"
        for year in range(2018, 2025)
        for month in range(1, 13)
    ]
    official_values = [official_yoy[period] for period in official_periods]
    summary_rows.append(
        {
            "group": "official_cpi",
            "months": len(official_periods),
            "start": "2018-01",
            "end": "2024-12",
            "mean_yoy_pct": f"{fmean(official_values):.10f}",
            "minimum_yoy_pct": f"{min(official_values):.10f}",
            "maximum_yoy_pct": f"{max(official_values):.10f}",
            "mean_2024_yoy_pct": f"{fmean(official_yoy[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
            "december_2024_yoy_pct": f"{official_yoy[ANALYSIS_END]:.10f}",
            "cumulative_2018m01_to_2024m12_pct": f"{100.0 * (official_index[ANALYSIS_END] / official_index[ANALYSIS_START] - 1.0):.10f}",
            "mean_difference_from_official_pp": "0.0000000000",
            "max_absolute_difference_from_official_pp": "0.0000000000",
        }
    )

    if write_outputs:
        write_csv(
            ROOT / "results" / "quintile_indices_monthly.csv",
            monthly_rows,
            [
                "period",
                "group",
                "annual_chained_index_2018_100",
                "annual_chained_yoy_pct",
                "fixed_base_index_2018_100",
                "fixed_base_yoy_pct",
                "official_index_2018_100",
                "official_yoy_pct",
                "annual_chained_minus_official_pp",
                "fixed_minus_chained_pp",
            ],
        )
        weight_fields = [
            "year",
            "group",
            "public_cells",
            "mapped_cpi_groups",
            "consumption_expenditure_ntd",
            "weight_sum",
            "excluded_share",
            *(f"{code.lower()}_weight" for code in CPI_CODES),
            "pass",
        ]
        write_csv(ROOT / "results" / "quintile_weights.csv", weight_rows, weight_fields)
        write_csv(
            ROOT / "results" / "tables" / "table_06_quintile_inflation.csv",
            summary_rows,
            list(summary_rows[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_07_weight_audit.csv",
            weight_rows,
            weight_fields,
        )
        write_csv(
            ROOT / "results" / "tables" / "table_08_fixed_vs_chained.csv",
            sensitivity_rows,
            list(sensitivity_rows[0]),
        )
        _refresh_results_manifest(
            {
                "quintile_analysis_complete": True,
                "quintile_weight_rows": len(weight_rows),
                "quintile_weights_all_sum_to_one": True,
                "quintile_months": 84,
                "quintile_main_formula": "laspeyres_annual_chained",
                "quintile_sensitivity_formula": "laspeyres_fixed_base",
            }
        )

    q1_gap = indices["q1"]["annual_chained_yoy"][ANALYSIS_END]
    q5_gap = indices["q5"]["annual_chained_yoy"][ANALYSIS_END]
    return {
        "weights_by_group": weights_by_group,
        "indices": indices,
        "weight_rows": weight_rows,
        "monthly_rows": monthly_rows,
        "summary_rows": summary_rows,
        "sensitivity_rows": sensitivity_rows,
        "months": 84,
        "weight_checks_pass": True,
        "december_2024_q1_minus_q5_pp": q1_gap - q5_gap,
    }


def _mean_delta_variance(
    delta: dict[str, object], period_indices: list[int]
) -> float:
    covariance = np.asarray(delta["covariance_free"], dtype=float)
    total = 0.0
    gradients = delta["gradients"]
    for year in sorted(gradients):
        gradient = np.asarray(gradients[year], dtype=float)[period_indices, :].mean(axis=0)
        total += float(gradient @ covariance @ gradient)
    return max(total, 0.0)


def inference_analysis(
    index_result: dict[str, object] | None = None,
    *,
    write_outputs: bool = True,
    replications: int = 10_000,
    seed: int = 20260809,
) -> dict[str, object]:
    """Run preregistered delta and year-bootstrap inference."""
    if index_result is None:
        index_result = quintile_index_analysis(write_outputs=False)
    raw_dir = ROOT / "data" / "raw"
    cpi = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    prices = {code: cpi[code] for code in CPI_CODES}
    weights_by_group = index_result["weights_by_group"]
    quintiles = ("q1", "q2", "q3", "q4", "q5")

    delta: dict[str, dict[str, object]] = {}
    for group in quintiles:
        delta[group] = annual_chained_delta_statistics(
            prices, weights_by_group[group]
        )

    rng = np.random.default_rng(seed)
    bootstrap: dict[str, np.ndarray] = {}
    periods: list[str] | None = None
    for group in quintiles:
        group_periods, values, _ = annual_chained_bootstrap_yoy(
            prices,
            weights_by_group[group],
            replications=replications,
            rng=rng,
        )
        if periods is None:
            periods = group_periods
        elif group_periods != periods:
            raise AssertionError("Bootstrap periods differ across quintiles")
        bootstrap[group] = values
    if periods is None:
        raise AssertionError("Bootstrap produced no periods")

    common_rng = np.random.default_rng(seed)
    common_draws = common_rng.integers(
        0, 8, size=(replications, 8), dtype=np.int64
    )
    common_bootstrap: dict[str, np.ndarray] = {}
    for group in quintiles:
        _, values, returned_draws = annual_chained_bootstrap_yoy(
            prices,
            weights_by_group[group],
            replications=replications,
            draws=common_draws,
        )
        if not np.array_equal(returned_draws, common_draws):
            raise AssertionError("Common-shock bootstrap did not preserve year draws")
        common_bootstrap[group] = values

    q1_point = np.asarray(delta["q1"]["point"], dtype=float)
    q5_point = np.asarray(delta["q5"]["point"], dtype=float)
    point_gap = q1_point - q5_point
    q1_se = np.asarray(delta["q1"]["standard_error"], dtype=float)
    q5_se = np.asarray(delta["q5"]["standard_error"], dtype=float)
    delta_se = np.sqrt(q1_se**2 + q5_se**2)
    delta_p = normal_two_sided_p(point_gap, delta_se)
    delta_holm = holm_adjust(delta_p)
    z = float(stats.norm.ppf(0.975))

    bootstrap_gap = bootstrap["q1"] - bootstrap["q5"]
    common_gap = common_bootstrap["q1"] - common_bootstrap["q5"]
    bootstrap_se = np.std(bootstrap_gap, axis=0, ddof=1)
    bootstrap_lower, bootstrap_upper = np.quantile(
        bootstrap_gap, [0.025, 0.975], axis=0
    )
    bootstrap_p = np.asarray(
        [bootstrap_two_sided_p(bootstrap_gap[:, index]) for index in range(len(periods))]
    )
    bootstrap_holm = holm_adjust(bootstrap_p)
    common_se = np.std(common_gap, axis=0, ddof=1)
    common_lower, common_upper = np.quantile(
        common_gap, [0.025, 0.975], axis=0
    )

    monthly_rows: list[dict[str, object]] = []
    for index, period in enumerate(periods):
        monthly_rows.append(
            {
                "period": period.replace("M", "-"),
                "q1_yoy_pct": f"{q1_point[index]:.10f}",
                "q5_yoy_pct": f"{q5_point[index]:.10f}",
                "q1_minus_q5_pp": f"{point_gap[index]:.10f}",
                "delta_se_zero_covariance_pp": f"{delta_se[index]:.10f}",
                "delta_ci_lower_pp": f"{point_gap[index] - z * delta_se[index]:.10f}",
                "delta_ci_upper_pp": f"{point_gap[index] + z * delta_se[index]:.10f}",
                "delta_p_value": f"{delta_p[index]:.10f}",
                "delta_holm_p_value_family_a": f"{delta_holm[index]:.10f}",
                "bootstrap_se_pp": f"{bootstrap_se[index]:.10f}",
                "bootstrap_ci_lower_pp": f"{bootstrap_lower[index]:.10f}",
                "bootstrap_ci_upper_pp": f"{bootstrap_upper[index]:.10f}",
                "bootstrap_p_value": f"{bootstrap_p[index]:.10f}",
                "bootstrap_holm_p_value_family_a": f"{bootstrap_holm[index]:.10f}",
                "positive_covariance_se_lower_bound_pp": f"{abs(q1_se[index] - q5_se[index]):.10f}",
                "negative_covariance_se_upper_bound_pp": f"{q1_se[index] + q5_se[index]:.10f}",
                "common_year_shock_bootstrap_se_pp": f"{common_se[index]:.10f}",
                "common_year_shock_ci_lower_pp": f"{common_lower[index]:.10f}",
                "common_year_shock_ci_upper_pp": f"{common_upper[index]:.10f}",
                "replications": replications,
                "seed": seed,
            }
        )

    year_2024_indices = list(range(72, 84))
    mean_point = {
        group: float(np.mean(np.asarray(delta[group]["point"])[year_2024_indices]))
        for group in quintiles
    }
    mean_variance = {
        group: _mean_delta_variance(delta[group], year_2024_indices)
        for group in quintiles
    }
    mean_bootstrap = {
        group: np.mean(bootstrap[group][:, year_2024_indices], axis=1)
        for group in quintiles
    }
    mean_common = {
        group: np.mean(common_bootstrap[group][:, year_2024_indices], axis=1)
        for group in quintiles
    }

    pair_work: list[dict[str, object]] = []
    pair_delta_p: list[float] = []
    pair_boot_p: list[float] = []
    for group_a, group_b in combinations(quintiles, 2):
        estimate = mean_point[group_a] - mean_point[group_b]
        se_a = sqrt(mean_variance[group_a])
        se_b = sqrt(mean_variance[group_b])
        standard_error = sqrt(mean_variance[group_a] + mean_variance[group_b])
        delta_pair_p = float(normal_two_sided_p(
            np.asarray([estimate]), np.asarray([standard_error])
        )[0])
        boot_gap = mean_bootstrap[group_a] - mean_bootstrap[group_b]
        common_pair_gap = mean_common[group_a] - mean_common[group_b]
        boot_pair_p = bootstrap_two_sided_p(boot_gap)
        pair_delta_p.append(delta_pair_p)
        pair_boot_p.append(boot_pair_p)
        pair_work.append(
            {
                "comparison": f"{group_a}-{group_b}",
                "group_a_mean_2024_yoy_pct": f"{mean_point[group_a]:.10f}",
                "group_b_mean_2024_yoy_pct": f"{mean_point[group_b]:.10f}",
                "difference_pp": f"{estimate:.10f}",
                "delta_se_zero_covariance_pp": f"{standard_error:.10f}",
                "delta_ci_lower_pp": f"{estimate - z * standard_error:.10f}",
                "delta_ci_upper_pp": f"{estimate + z * standard_error:.10f}",
                "delta_p_value": f"{delta_pair_p:.10f}",
                "bootstrap_se_pp": f"{np.std(boot_gap, ddof=1):.10f}",
                "bootstrap_ci_lower_pp": f"{np.quantile(boot_gap, 0.025):.10f}",
                "bootstrap_ci_upper_pp": f"{np.quantile(boot_gap, 0.975):.10f}",
                "bootstrap_p_value": f"{boot_pair_p:.10f}",
                "positive_covariance_se_lower_bound_pp": f"{abs(se_a - se_b):.10f}",
                "negative_covariance_se_upper_bound_pp": f"{se_a + se_b:.10f}",
                "common_year_shock_bootstrap_se_pp": f"{np.std(common_pair_gap, ddof=1):.10f}",
                "replications": replications,
                "seed": seed,
            }
        )
    pair_delta_holm = holm_adjust(pair_delta_p)
    pair_boot_holm = holm_adjust(pair_boot_p)
    pair_rows: list[dict[str, object]] = []
    for index, row in enumerate(pair_work):
        pair_rows.append(
            {
                **row,
                "delta_holm_p_value_family_b": f"{pair_delta_holm[index]:.10f}",
                "bootstrap_holm_p_value_family_b": f"{pair_boot_holm[index]:.10f}",
            }
        )

    if write_outputs:
        monthly_fields = list(monthly_rows[0])
        pair_fields = list(pair_rows[0])
        write_csv(
            ROOT / "results" / "inference_monthly.csv",
            monthly_rows,
            monthly_fields,
        )
        write_csv(
            ROOT / "results" / "tables" / "table_09_q1_q5_inference.csv",
            monthly_rows,
            monthly_fields,
        )
        write_csv(
            ROOT / "results" / "tables" / "table_10_pairwise_2024.csv",
            pair_rows,
            pair_fields,
        )
        _refresh_results_manifest(
            {
                "inference_complete": True,
                "inference_covariance_source": "cross-year HIES weight covariance",
                "inference_cross_quintile_covariance_main": 0.0,
                "inference_bootstrap_replications": replications,
                "inference_seed": seed,
                "inference_family_a_tests": len(monthly_rows),
                "inference_family_b_tests": len(pair_rows),
            }
        )

    final_row = monthly_rows[-1]
    return {
        "monthly_rows": monthly_rows,
        "pair_rows": pair_rows,
        "delta": delta,
        "bootstrap": bootstrap,
        "common_bootstrap": common_bootstrap,
        "replications": replications,
        "seed": seed,
        "december_2024_gap_pp": float(final_row["q1_minus_q5_pp"]),
        "december_2024_bootstrap_ci": (
            float(final_row["bootstrap_ci_lower_pp"]),
            float(final_row["bootstrap_ci_upper_pp"]),
        ),
        "december_2024_bootstrap_holm_p": float(
            final_row["bootstrap_holm_p_value_family_a"]
        ),
    }


def main() -> int:
    _clear_generated_results()
    status = verify_external_main()
    if status != 0:
        return status
    analysis = quintile_index_analysis(write_outputs=True)
    print(
        "Quintile indices: "
        f"{analysis['months']} complete months; "
        f"weights pass={analysis['weight_checks_pass']}; "
        f"2024-12 Q1-Q5 gap="
        f"{analysis['december_2024_q1_minus_q5_pp']:.10f} pp."
    )
    inference = inference_analysis(analysis, write_outputs=True)
    print(
        "Inference: "
        f"bootstrap replications={inference['replications']}; "
        f"2024-12 gap={inference['december_2024_gap_pp']:.10f} pp; "
        f"bootstrap 95% CI={inference['december_2024_bootstrap_ci']}; "
        f"family-A Holm p={inference['december_2024_bootstrap_holm_p']:.10f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
