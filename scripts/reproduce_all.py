#!/usr/bin/env python3
"""Single deterministic entry point for the complete study."""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import fmean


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
