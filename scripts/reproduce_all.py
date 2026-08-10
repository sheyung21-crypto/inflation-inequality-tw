#!/usr/bin/env python3
"""Single deterministic entry point for the complete study."""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from itertools import combinations
from math import sqrt
from pathlib import Path
from statistics import fmean
from typing import Callable

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import aggregate_hies_weights, read_concordance
from inflation_tw.decomposition import category_gap_contributions
from inflation_tw.index import (
    fisher_annual_chained,
    laspeyres_annual_chained,
    laspeyres_fixed_base,
    rebase_to_year,
    tornqvist_annual_chained,
    year_over_year,
)
from inflation_tw.inference import (
    annual_chained_bootstrap_yoy,
    annual_chained_delta_statistics,
    bootstrap_two_sided_p,
    cross_year_covariance,
    formula_bootstrap_mean_2024,
    holm_adjust,
    moving_block_trend_analysis,
    normal_two_sided_p,
)
from inflation_tw.ingest import (
    read_cpi_basic,
    read_hies_imputed_rent_panel,
    read_hies_panel,
    read_official_cpi_top_weights,
    select_cpi_top_categories,
)
from inflation_tw.provenance import write_csv
from inflation_tw.weights import compare_hies_official_top_weights
from scripts.verify_external import (
    SOURCE_FILES,
    _refresh_results_manifest,
    main as verify_external_main,
    verify_source_hashes,
)
from scripts.verify_paper_numbers import verify_paper_numbers, verify_paper_pdf


GROUPS = ("general", "q1", "q2", "q3", "q4", "q5")
CPI_CODES = tuple(f"CPI{number:02d}" for number in range(1, 8))
ANALYSIS_START = "2018M01"
ANALYSIS_END = "2024M12"
FONT_SOURCES = {
    "NotoSerifCJKtc-Regular.otf": (
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/TraditionalChinese/NotoSerifCJKtc-Regular.otf",
        "234301038e76e7c35c43113785024700c4e4fe7bdce1d1fbbc42fca7e6683798",
    ),
    "NotoSerifCJKtc-Bold.otf": (
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/TraditionalChinese/NotoSerifCJKtc-Bold.otf",
        "a4441a76dbf56719600c5dcbd5b5e5a068a20944cc41c959487a657133576ee6",
    ),
    "NotoSansCJKtc-Regular.otf": (
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Regular.otf",
        "dce08bd4fd91aa8aa76ed8fea4b694c2dfb8550f67871e326843212ddbeb88b4",
    ),
    "NotoSansCJKtc-Bold.otf": (
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Bold.otf",
        "3ee160e5015106e3ec1a394301df54fa9bbbf8a251519984aec5c0abc50840c0",
    ),
    "texgyretermes-italic.otf": (
        "https://mirrors.ctan.org/fonts/tex-gyre/opentype/texgyretermes-italic.otf",
        "6dd103a1672e50568cd2f8a706ccd48443d44d7d073a59d2286f4e6f746575d6",
    ),
    "texgyretermes-bolditalic.otf": (
        "https://mirrors.ctan.org/fonts/tex-gyre/opentype/texgyretermes-bolditalic.otf",
        "1bf6af99cb0e26c12951317032d79b96ae009551e59ccf02a5b24f325ecfec87",
    ),
    "lmmono10-regular.otf": (
        "https://mirrors.ctan.org/fonts/lm/fonts/opentype/public/lm/lmmono10-regular.otf",
        "22deb6d3be3ffcb40b33f0e010afb256c677d97c2a2bdee1f5740cdc97751558",
    ),
}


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".download")
    if temporary.exists():
        temporary.unlink()
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "inflation-inequality-tw/1.0 reproducibility client"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        actual_sha256 = _sha256(temporary)
        if actual_sha256 != expected_sha256.lower():
            raise AssertionError(
                f"Downloaded SHA-256 mismatch for {destination.name}: "
                f"{actual_sha256} != {expected_sha256}"
            )
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _acquire_missing_raw_sources() -> int:
    """Download only absent raw files, then leave hash validation to the gate."""
    manifest_path = ROOT / "data" / "source_manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = {row["source_id"]: row for row in csv.DictReader(handle)}
    if set(manifest_rows) != set(SOURCE_FILES):
        raise AssertionError("Source manifest and SOURCE_FILES mapping are not bijective")
    raw_dir = ROOT / "data" / "raw"
    downloaded = 0
    for source_id, filename in SOURCE_FILES.items():
        destination = raw_dir / filename
        row = manifest_rows[source_id]
        if destination.is_file():
            continue
        _download_verified(row["url"], destination, row["sha256"])
        if destination.stat().st_size != int(row["bytes"]):
            raise AssertionError(f"Downloaded byte count mismatch for {filename}")
        downloaded += 1
    return downloaded


def _ensure_paper_fonts() -> int:
    font_cache = ROOT / "paper" / ".font-cache"
    downloaded = 0
    for filename, (url, expected_sha256) in FONT_SOURCES.items():
        destination = font_cache / filename
        if destination.is_file():
            if _sha256(destination) != expected_sha256:
                raise AssertionError(f"Cached font SHA-256 mismatch: {filename}")
            continue
        _download_verified(url, destination, expected_sha256)
        downloaded += 1
    return downloaded


def weight_structure_audit(write_outputs: bool = True) -> dict[str, object]:
    """Compare 2024 mapped HIES major-group shares with official CPI weights."""
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    hies_weights, excluded_share, total = aggregate_hies_weights(
        hies_rows,
        concordance,
        year=2024,
        group="general",
    )
    mapped_coverage_share = 1.0 - excluded_share
    unmatched_codes = sorted(
        {
            str(row["hies_code"])
            for row in hies_rows
            if int(row["year"]) == 2024
            and row["group"] == "general"
            and (
                str(row["hies_code"]) not in concordance
                or concordance[str(row["hies_code"])].get("included", "").lower()
                != "true"
            )
        }
    )
    unmatched_items = ";".join(unmatched_codes) if unmatched_codes else "none"
    official_weights = read_official_cpi_top_weights(
        raw_dir / "cpi_weights_113.pdf"
    )
    rows = compare_hies_official_top_weights(
        hies_weights,
        official_weights,
        year=2024,
        mapped_coverage_share=mapped_coverage_share,
        unmatched_items=unmatched_items,
    )
    trigger_codes = [str(row["cpi_code"]) for row in rows if row["review_trigger"] == "true"]
    if excluded_share != 0.0 or unmatched_codes:
        raise AssertionError("The public 2024 HIES mapping unexpectedly excludes expenditure")
    if write_outputs:
        write_csv(
            ROOT / "results" / "tables" / "table_16_hies_official_weights.csv",
            rows,
            list(rows[0]),
        )
        _refresh_results_manifest(
            {
                "weight_structure_audit_complete": True,
                "weight_structure_year": 2024,
                "hies_mapped_coverage_share": round(mapped_coverage_share, 10),
                "hies_unmatched_expenditure_share": round(excluded_share, 10),
                "weight_structure_review_trigger_codes": trigger_codes,
                "weight_structure_mapping_correction_required": False,
                "weight_structure_presentation_label_correction_required": True,
            }
        )
    return {
        "rows": rows,
        "mapped_coverage_share": mapped_coverage_share,
        "unmatched_expenditure_share": excluded_share,
        "unmatched_codes": unmatched_codes,
        "total_expenditure": total,
        "trigger_codes": trigger_codes,
        "mapping_correction_required": False,
        "presentation_label_correction_required": True,
    }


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

    annual_gap_rows: list[dict[str, object]] = []
    for year in range(2018, 2025):
        year_indices = list(range((year - 2018) * 12, (year - 2017) * 12))
        december_index = year_indices[-1]
        annual_bootstrap = np.mean(bootstrap_gap[:, year_indices], axis=1)
        annual_gap_rows.append(
            {
                "year": year,
                "months": len(year_indices),
                "mean_q1_minus_q5_pp": f"{np.mean(point_gap[year_indices]):.10f}",
                "mean_bootstrap_ci_lower_pp": f"{np.quantile(annual_bootstrap, 0.025):.10f}",
                "mean_bootstrap_ci_upper_pp": f"{np.quantile(annual_bootstrap, 0.975):.10f}",
                "mean_bootstrap_p_value": f"{bootstrap_two_sided_p(annual_bootstrap):.10f}",
                "december_q1_minus_q5_pp": f"{point_gap[december_index]:.10f}",
                "december_bootstrap_ci_lower_pp": f"{bootstrap_lower[december_index]:.10f}",
                "december_bootstrap_ci_upper_pp": f"{bootstrap_upper[december_index]:.10f}",
                "december_bootstrap_p_value": f"{bootstrap_p[december_index]:.10f}",
                "replications": replications,
                "seed": seed,
            }
        )

    full_period_bootstrap = np.mean(bootstrap_gap, axis=1)
    summary_by_group = {
        str(row["group"]): row for row in index_result["summary_rows"]
    }
    cumulative_gap = (
        float(summary_by_group["q1"]["cumulative_2018m01_to_2024m12_pct"])
        - float(summary_by_group["q5"]["cumulative_2018m01_to_2024m12_pct"])
    )
    trend = moving_block_trend_analysis(
        point_gap,
        block_length=12,
        replications=replications,
        seed=seed + 1,
        confidence=0.95,
        alpha=0.05,
        power_target=0.80,
    )
    trend_summary_rows = [
        {
            "period": "2018-01_to_2024-12",
            "months": len(periods),
            "mean_q1_minus_q5_pp": f"{np.mean(point_gap):.10f}",
            "mean_year_bootstrap_ci_lower_pp": f"{np.quantile(full_period_bootstrap, 0.025):.10f}",
            "mean_year_bootstrap_ci_upper_pp": f"{np.quantile(full_period_bootstrap, 0.975):.10f}",
            "mean_year_bootstrap_p_value": f"{bootstrap_two_sided_p(full_period_bootstrap):.10f}",
            "cumulative_q1_minus_q5_pp": f"{cumulative_gap:.10f}",
            "trend_pp_per_month": f"{trend['slope_pp_per_month']:.10f}",
            "trend_pp_per_year": f"{trend['slope_pp_per_year']:.10f}",
            "trend_block_bootstrap_ci_lower_pp_per_year": f"{trend['bootstrap_ci_lower_pp_per_year']:.10f}",
            "trend_block_bootstrap_ci_upper_pp_per_year": f"{trend['bootstrap_ci_upper_pp_per_year']:.10f}",
            "trend_block_bootstrap_p_value": f"{trend['bootstrap_p_value']:.10f}",
            "trend_residual_sd_pp": f"{trend['residual_sd_pp']:.10f}",
            "block_length_months": trend["block_length_months"],
            "trend_replications": trend["replications"],
            "trend_seed": trend["seed"],
            "mde_power_target": f"{trend['power_target']:.10f}",
            "mde_alpha": f"{trend['alpha']:.10f}",
            "direction_neutral_mde_pp_per_year": f"{trend['direction_neutral_mde_pp_per_year']:.10f}",
            "power_at_mde": f"{trend['power_at_direction_neutral_mde']:.10f}",
        }
    ]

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
            ROOT / "results" / "tables" / "table_10_pairwise_annual.csv",
            pair_rows,
            pair_fields,
        )
        write_csv(
            ROOT / "results" / "tables" / "table_17_annual_gap.csv",
            annual_gap_rows,
            list(annual_gap_rows[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_18_trend_power.csv",
            trend_summary_rows,
            list(trend_summary_rows[0]),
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
                "annual_gap_posthoc_complete": True,
                "full_period_mean_gap_pp": float(np.mean(point_gap)),
                "full_period_cumulative_gap_pp": cumulative_gap,
                "trend_block_bootstrap_complete": True,
                "trend_block_length_months": trend["block_length_months"],
                "trend_seed": trend["seed"],
                "trend_power_target": trend["power_target"],
                "trend_direction_neutral_mde_pp_per_year": trend[
                    "direction_neutral_mde_pp_per_year"
                ],
            }
        )

    final_row = monthly_rows[-1]
    return {
        "monthly_rows": monthly_rows,
        "pair_rows": pair_rows,
        "annual_gap_rows": annual_gap_rows,
        "trend_summary_rows": trend_summary_rows,
        "trend": trend,
        "delta": delta,
        "bootstrap": bootstrap,
        "common_bootstrap": common_bootstrap,
        "replications": replications,
        "seed": seed,
        "full_period_mean_gap_pp": float(np.mean(point_gap)),
        "full_period_bootstrap_ci": (
            float(np.quantile(full_period_bootstrap, 0.025)),
            float(np.quantile(full_period_bootstrap, 0.975)),
        ),
        "full_period_bootstrap_p": bootstrap_two_sided_p(full_period_bootstrap),
        "cumulative_gap_pp": cumulative_gap,
        "december_2024_gap_pp": float(final_row["q1_minus_q5_pp"]),
        "december_2024_bootstrap_ci": (
            float(final_row["bootstrap_ci_lower_pp"]),
            float(final_row["bootstrap_ci_upper_pp"]),
        ),
        "december_2024_bootstrap_holm_p": float(
            final_row["bootstrap_holm_p_value_family_a"]
        ),
    }


FORMULAS = (
    "annual_chained_laspeyres",
    "fixed_base_laspeyres",
    "fisher",
    "tornqvist",
)


def _formula_series(
    formula: str,
    prices: dict[str, dict[str, float]],
    weights_by_year: dict[int, dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    if formula == "annual_chained_laspeyres":
        index = laspeyres_annual_chained(
            prices,
            weights_by_year,
            start="2017M12",
            end=ANALYSIS_END,
            display_base_year=2018,
        )
    elif formula == "fixed_base_laspeyres":
        index = laspeyres_fixed_base(
            prices,
            weights_by_year[2018],
            base_year=2018,
            start="2017M12",
            end=ANALYSIS_END,
        )
        index = {period: 100.0 * value for period, value in index.items()}
    elif formula == "fisher":
        index = fisher_annual_chained(
            prices,
            weights_by_year,
            start="2017M12",
            end=ANALYSIS_END,
            display_base_year=2018,
        )
    elif formula == "tornqvist":
        index = tornqvist_annual_chained(
            prices,
            weights_by_year,
            start="2017M12",
            end=ANALYSIS_END,
            display_base_year=2018,
        )
    else:
        raise ValueError(f"Unknown formula: {formula}")
    return index, year_over_year(index)


def _formula_mean_delta(
    formula: str,
    prices: dict[str, dict[str, float]],
    weights_by_year: dict[int, dict[str, float]],
    *,
    epsilon: float = 1e-6,
) -> tuple[float, float]:
    codes = sorted(next(iter(weights_by_year.values())))
    free_codes = codes[:-1]
    reference = codes[-1]
    covariance = cross_year_covariance(weights_by_year, codes)[:-1, :-1]

    def estimate(candidate: dict[int, dict[str, float]]) -> float:
        _, yoy = _formula_series(formula, prices, candidate)
        return fmean(yoy[f"2024M{month:02d}"] for month in range(1, 13))

    point = estimate(weights_by_year)
    variance = 0.0
    for year in range(2017, 2025):
        gradient = np.empty(len(free_codes), dtype=float)
        for column, code in enumerate(free_codes):
            plus = {y: dict(weights_by_year[y]) for y in weights_by_year}
            minus = {y: dict(weights_by_year[y]) for y in weights_by_year}
            plus[year][code] += epsilon
            plus[year][reference] -= epsilon
            minus[year][code] -= epsilon
            minus[year][reference] += epsilon
            gradient[column] = (estimate(plus) - estimate(minus)) / (2.0 * epsilon)
        variance += float(gradient @ covariance @ gradient)
    return point, max(variance, 0.0)


def decomposition_and_sensitivity_analysis(
    index_result: dict[str, object] | None = None,
    *,
    write_outputs: bool = True,
    replications: int = 10_000,
    seed: int = 20260809,
) -> dict[str, object]:
    """Run category, formula, weighting, and imputed-rent analyses."""
    if index_result is None:
        index_result = quintile_index_analysis(write_outputs=False)
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    cpi = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    prices = {code: cpi[code] for code in CPI_CODES}
    weights_by_group = index_result["weights_by_group"]

    q1_yoy = index_result["indices"]["q1"]["annual_chained_yoy"]
    q5_yoy = index_result["indices"]["q5"]["annual_chained_yoy"]
    direct_gap = {
        period: q1_yoy[period] - q5_yoy[period]
        for period in q1_yoy
        if ANALYSIS_START <= period <= ANALYSIS_END
    }
    decomposition = category_gap_contributions(
        prices,
        weights_by_group["q1"],
        weights_by_group["q5"],
        direct_gap,
        start=ANALYSIS_START,
        end=ANALYSIS_END,
    )
    decomposition_rows = [
        {
            key: (
                value.replace("M", "-")
                if key == "period"
                else f"{value:.10f}"
                if isinstance(value, float)
                else value
            )
            for key, value in row.items()
        }
        for row in decomposition
    ]
    components = (*CPI_CODES, "TOTAL_CONTRIBUTION", "RESIDUAL")
    decomposition_summary: list[dict[str, object]] = []
    mean_2024_by_component = {
        component: fmean(
            float(row["contribution_pp"])
            for row in decomposition
            if row["component"] == component and str(row["period"]).startswith("2024")
        )
        for component in components
    }
    absolute_denominator = sum(
        abs(mean_2024_by_component[component])
        for component in (*CPI_CODES, "RESIDUAL")
    )
    ranked = sorted(
        (*CPI_CODES, "RESIDUAL"),
        key=lambda component: abs(mean_2024_by_component[component]),
        reverse=True,
    )
    for component in components:
        all_values = [
            float(row["contribution_pp"])
            for row in decomposition
            if row["component"] == component
        ]
        december_value = next(
            float(row["contribution_pp"])
            for row in decomposition
            if row["component"] == component and row["period"] == ANALYSIS_END
        )
        decomposition_summary.append(
            {
                "component": component,
                "full_sample_mean_contribution_pp": f"{fmean(all_values):.10f}",
                "mean_2024_contribution_pp": f"{mean_2024_by_component[component]:.10f}",
                "december_2024_contribution_pp": f"{december_value:.10f}",
                "absolute_share_of_2024_components": (
                    ""
                    if component == "TOTAL_CONTRIBUTION"
                    else f"{abs(mean_2024_by_component[component]) / absolute_denominator:.10f}"
                ),
                "absolute_2024_rank": (
                    "" if component == "TOTAL_CONTRIBUTION" else ranked.index(component) + 1
                ),
                "identity_closes": "true",
            }
        )

    formula_rows: list[dict[str, object]] = []
    formula_results: dict[str, dict[str, dict[str, float]]] = {
        formula: {} for formula in FORMULAS
    }
    common_periods = ["2018M12"] + [
        f"{year}M{month:02d}"
        for year in range(2019, 2025)
        for month in range(1, 13)
    ]
    for formula in FORMULAS:
        for group in GROUPS:
            formula_index, formula_yoy = _formula_series(
                formula, prices, weights_by_group[group]
            )
            if any(period not in formula_yoy for period in common_periods):
                raise AssertionError(f"Formula comparison is incomplete for {formula} {group}")
            formula_results[formula][group] = formula_yoy
            formula_rows.append(
                {
                    "formula": formula,
                    "group": group,
                    "common_months": len(common_periods),
                    "common_start": "2018-12",
                    "common_end": "2024-12",
                    "mean_yoy_pct": f"{fmean(formula_yoy[p] for p in common_periods):.10f}",
                    "mean_2024_yoy_pct": f"{fmean(formula_yoy[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
                    "december_2024_yoy_pct": f"{formula_yoy[ANALYSIS_END]:.10f}",
                    "cumulative_2018m12_to_2024m12_pct": f"{100.0 * (formula_index[ANALYSIS_END] / formula_index['2018M12'] - 1.0):.10f}",
                }
            )

    independent_rng = np.random.default_rng(seed)
    q1_draws = independent_rng.integers(0, 8, size=(replications, 8), dtype=np.int64)
    q5_draws = independent_rng.integers(0, 8, size=(replications, 8), dtype=np.int64)
    common_draws = np.random.default_rng(seed).integers(
        0, 8, size=(replications, 8), dtype=np.int64
    )
    formula_inference_work: list[dict[str, object]] = []
    formula_delta_p: list[float] = []
    formula_boot_p: list[float] = []
    for formula in FORMULAS:
        q1_point, q1_variance = _formula_mean_delta(
            formula, prices, weights_by_group["q1"]
        )
        q5_point, q5_variance = _formula_mean_delta(
            formula, prices, weights_by_group["q5"]
        )
        estimate = q1_point - q5_point
        delta_se = sqrt(q1_variance + q5_variance)
        delta_p = float(
            normal_two_sided_p(np.asarray([estimate]), np.asarray([delta_se]))[0]
        )
        q1_boot = formula_bootstrap_mean_2024(
            prices, weights_by_group["q1"], q1_draws, formula=formula
        )
        q5_boot = formula_bootstrap_mean_2024(
            prices, weights_by_group["q5"], q5_draws, formula=formula
        )
        bootstrap_gap = q1_boot - q5_boot
        bootstrap_p = bootstrap_two_sided_p(bootstrap_gap)
        q1_common = formula_bootstrap_mean_2024(
            prices, weights_by_group["q1"], common_draws, formula=formula
        )
        q5_common = formula_bootstrap_mean_2024(
            prices, weights_by_group["q5"], common_draws, formula=formula
        )
        z = float(stats.norm.ppf(0.975))
        formula_delta_p.append(delta_p)
        formula_boot_p.append(bootstrap_p)
        formula_inference_work.append(
            {
                "formula": formula,
                "q1_mean_2024_yoy_pct": f"{q1_point:.10f}",
                "q5_mean_2024_yoy_pct": f"{q5_point:.10f}",
                "q1_minus_q5_pp": f"{estimate:.10f}",
                "delta_se_zero_covariance_pp": f"{delta_se:.10f}",
                "delta_ci_lower_pp": f"{estimate - z * delta_se:.10f}",
                "delta_ci_upper_pp": f"{estimate + z * delta_se:.10f}",
                "delta_p_value": f"{delta_p:.10f}",
                "bootstrap_se_pp": f"{np.std(bootstrap_gap, ddof=1):.10f}",
                "bootstrap_ci_lower_pp": f"{np.quantile(bootstrap_gap, 0.025):.10f}",
                "bootstrap_ci_upper_pp": f"{np.quantile(bootstrap_gap, 0.975):.10f}",
                "bootstrap_p_value": f"{bootstrap_p:.10f}",
                "common_year_shock_bootstrap_se_pp": f"{np.std(q1_common - q5_common, ddof=1):.10f}",
                "replications": replications,
                "seed": seed,
            }
        )
    formula_delta_holm = holm_adjust(formula_delta_p)
    formula_boot_holm = holm_adjust(formula_boot_p)
    formula_inference_rows = [
        {
            **row,
            "delta_holm_p_value_family_c": f"{formula_delta_holm[index]:.10f}",
            "bootstrap_holm_p_value_family_c": f"{formula_boot_holm[index]:.10f}",
        }
        for index, row in enumerate(formula_inference_work)
    ]

    democratic_weights: dict[int, dict[str, float]] = {}
    for year in range(2017, 2025):
        democratic_weights[year] = {
            code: fmean(weights_by_group[group][year][code] for group in ("q1", "q2", "q3", "q4", "q5"))
            for code in CPI_CODES
        }
        if abs(sum(democratic_weights[year].values()) - 1.0) > 1e-12:
            raise AssertionError(f"Democratic weights do not sum to one for {year}")
    plutocratic_index = laspeyres_annual_chained(
        prices,
        weights_by_group["general"],
        start="2016M12",
        end=ANALYSIS_END,
        display_base_year=2018,
    )
    democratic_index = laspeyres_annual_chained(
        prices,
        democratic_weights,
        start="2016M12",
        end=ANALYSIS_END,
        display_base_year=2018,
    )
    plutocratic_yoy = year_over_year(plutocratic_index)
    democratic_yoy = year_over_year(democratic_index)
    weighting_monthly = []
    analysis_periods = [
        f"{year}M{month:02d}"
        for year in range(2018, 2025)
        for month in range(1, 13)
    ]
    for period in analysis_periods:
        weighting_monthly.append(
            {
                "period": period.replace("M", "-"),
                "plutocratic_yoy_pct": f"{plutocratic_yoy[period]:.10f}",
                "democratic_yoy_pct": f"{democratic_yoy[period]:.10f}",
                "democratic_minus_plutocratic_pp": f"{democratic_yoy[period] - plutocratic_yoy[period]:.10f}",
            }
        )
    weighting_summary = []
    for specification, index, yoy in (
        ("plutocratic_hies_general", plutocratic_index, plutocratic_yoy),
        ("democratic_equal_quintiles", democratic_index, democratic_yoy),
    ):
        weighting_summary.append(
            {
                "specification": specification,
                "mean_yoy_pct": f"{fmean(yoy[p] for p in analysis_periods):.10f}",
                "mean_2024_yoy_pct": f"{fmean(yoy[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
                "december_2024_yoy_pct": f"{yoy[ANALYSIS_END]:.10f}",
                "cumulative_2018m01_to_2024m12_pct": f"{100.0 * (index[ANALYSIS_END] / index[ANALYSIS_START] - 1.0):.10f}",
                "annual_weight_sum_pass": "true",
            }
        )
    weighting_summary.append(
        {
            "specification": "democratic_minus_plutocratic",
            "mean_yoy_pct": f"{fmean(democratic_yoy[p] - plutocratic_yoy[p] for p in analysis_periods):.10f}",
            "mean_2024_yoy_pct": f"{fmean(democratic_yoy[f'2024M{month:02d}'] - plutocratic_yoy[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
            "december_2024_yoy_pct": f"{democratic_yoy[ANALYSIS_END] - plutocratic_yoy[ANALYSIS_END]:.10f}",
            "cumulative_2018m01_to_2024m12_pct": f"{100.0 * (democratic_index[ANALYSIS_END] / democratic_index[ANALYSIS_START] - plutocratic_index[ANALYSIS_END] / plutocratic_index[ANALYSIS_START]):.10f}",
            "annual_weight_sum_pass": "true",
        }
    )

    imputed_panel = {
        (int(row["year"]), str(row["group"])): float(row["gross_imputed_rent"])
        for row in read_hies_imputed_rent_panel(raw_dir)
    }
    no_imputed_weights: dict[str, dict[int, dict[str, float]]] = {
        group: {} for group in ("q1", "q5")
    }
    for group in no_imputed_weights:
        for year in range(2017, 2025):
            mapped = {code: 0.0 for code in CPI_CODES}
            for row in hies_rows:
                if int(row["year"]) != year or row["group"] != group:
                    continue
                value = float(row["expenditure"])
                if row["hies_code"] == "F04A":
                    value -= imputed_panel[(year, group)]
                entry = concordance[str(row["hies_code"])]
                mapped[entry["cpi_code"]] += value
            total = sum(mapped.values())
            if total <= 0 or any(value < 0 for value in mapped.values()):
                raise AssertionError(f"Invalid no-imputed weights for {year} {group}")
            no_imputed_weights[group][year] = {
                code: value / total for code, value in mapped.items()
            }
    no_imputed_yoy = {}
    for group in ("q1", "q5"):
        no_imputed_yoy[group] = year_over_year(
            laspeyres_annual_chained(
                prices,
                no_imputed_weights[group],
                start="2016M12",
                end=ANALYSIS_END,
            )
        )
    no_imputed_gap = {
        period: no_imputed_yoy["q1"][period] - no_imputed_yoy["q5"][period]
        for period in analysis_periods
    }
    imputed_summary = []
    for specification, gap in (
        ("include_imputed_rent", direct_gap),
        ("exclude_imputed_rent", no_imputed_gap),
    ):
        imputed_summary.append(
            {
                "specification": specification,
                "mean_gap_pp": f"{fmean(gap[p] for p in analysis_periods):.10f}",
                "mean_2024_gap_pp": f"{fmean(gap[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
                "december_2024_gap_pp": f"{gap[ANALYSIS_END]:.10f}",
                "maximum_absolute_gap_pp": f"{max(abs(gap[p]) for p in analysis_periods):.10f}",
            }
        )
    imputed_summary.append(
        {
            "specification": "exclude_minus_include",
            "mean_gap_pp": f"{fmean(no_imputed_gap[p] - direct_gap[p] for p in analysis_periods):.10f}",
            "mean_2024_gap_pp": f"{fmean(no_imputed_gap[f'2024M{month:02d}'] - direct_gap[f'2024M{month:02d}'] for month in range(1, 13)):.10f}",
            "december_2024_gap_pp": f"{no_imputed_gap[ANALYSIS_END] - direct_gap[ANALYSIS_END]:.10f}",
            "maximum_absolute_gap_pp": f"{max(abs(no_imputed_gap[p] - direct_gap[p]) for p in analysis_periods):.10f}",
        }
    )

    if write_outputs:
        write_csv(
            ROOT / "results" / "decomposition_monthly.csv",
            decomposition_rows,
            list(decomposition_rows[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_11_category_contributions.csv",
            decomposition_summary,
            list(decomposition_summary[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_12_formula_comparison.csv",
            formula_rows,
            list(formula_rows[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_13_formula_inference.csv",
            formula_inference_rows,
            list(formula_inference_rows[0]),
        )
        write_csv(
            ROOT / "results" / "weighting_comparison_monthly.csv",
            weighting_monthly,
            list(weighting_monthly[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_14_weighting_comparison.csv",
            weighting_summary,
            list(weighting_summary[0]),
        )
        write_csv(
            ROOT / "results" / "tables" / "table_15_imputed_rent_sensitivity.csv",
            imputed_summary,
            list(imputed_summary[0]),
        )
        _refresh_results_manifest(
            {
                "decomposition_complete": True,
                "decomposition_categories_reported": len(CPI_CODES),
                "formula_comparison_complete": True,
                "formula_family_c_tests": len(FORMULAS),
                "plutocratic_democratic_complete": True,
                "imputed_rent_sensitivity_complete": True,
            }
        )

    return {
        "decomposition_rows": decomposition_rows,
        "decomposition_summary": decomposition_summary,
        "formula_rows": formula_rows,
        "formula_inference_rows": formula_inference_rows,
        "weighting_summary": weighting_summary,
        "imputed_summary": imputed_summary,
        "december_2024_direct_gap_pp": direct_gap[ANALYSIS_END],
        "mean_2024_decomposition_residual_pp": mean_2024_by_component["RESIDUAL"],
        "family_c_tests": len(FORMULAS),
    }


def _chart_coordinates(
    values: list[float],
    *,
    left: float,
    bottom: float,
    width: float,
    height: float,
) -> tuple[float, float, Callable[[float], float]]:
    minimum = min(values)
    maximum = max(values)
    padding = max((maximum - minimum) * 0.08, 0.05)
    y_min = minimum - padding
    y_max = maximum + padding

    def y(value: float) -> float:
        return bottom + (value - y_min) / (y_max - y_min) * height

    return y_min, y_max, y


def _draw_axes(
    pdf: canvas.Canvas,
    *,
    title: str,
    y_label: str,
    left: float,
    bottom: float,
    width: float,
    height: float,
    y_min: float,
    y_max: float,
    x_labels: list[tuple[float, str]],
    x_label: str = "Calendar month",
) -> None:
    pdf.setFillColor(HexColor("#172033"))
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(left, bottom + height + 36, title)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(left, bottom + height + 20, y_label)
    pdf.setStrokeColor(HexColor("#334155"))
    pdf.setLineWidth(0.8)
    pdf.line(left, bottom, left, bottom + height)
    pdf.line(left, bottom, left + width, bottom)
    for tick in range(6):
        fraction = tick / 5.0
        y_position = bottom + fraction * height
        value = y_min + fraction * (y_max - y_min)
        pdf.setStrokeColor(HexColor("#d7dee8"))
        pdf.setLineWidth(0.35)
        pdf.line(left, y_position, left + width, y_position)
        pdf.setFillColor(HexColor("#475569"))
        pdf.setFont("Helvetica", 8)
        pdf.drawRightString(left - 6, y_position - 3, f"{value:.2f}")
    for x_position, label in x_labels:
        pdf.setFillColor(HexColor("#475569"))
        pdf.setFont("Helvetica", 8)
        pdf.drawCentredString(x_position, bottom - 16, label)
    pdf.setFillColor(HexColor("#475569"))
    pdf.setFont("Helvetica", 8)
    pdf.drawRightString(left + width, bottom - 31, x_label)


def write_study_figures(
    index_result: dict[str, object],
    inference_result: dict[str, object],
    sensitivity_result: dict[str, object],
) -> list[Path]:
    """Write all manuscript figures from already validated results."""
    figure_dir = ROOT / "results" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    page_width, page_height = landscape(letter)
    left, bottom, chart_width, chart_height = 60.0, 62.0, 700.0, 430.0
    periods = [
        f"{year}M{month:02d}"
        for year in range(2018, 2025)
        for month in range(1, 13)
    ]

    figure_02 = figure_dir / "figure_02_quintile_inflation.pdf"
    pdf = canvas.Canvas(str(figure_02), pagesize=landscape(letter), invariant=1)
    series = {
        group: [
            index_result["indices"][group]["annual_chained_yoy"][period]
            for period in periods
        ]
        for group in ("q1", "q2", "q3", "q4", "q5")
    }
    official = select_cpi_top_categories(
        read_cpi_basic(ROOT / "data" / "raw" / "cpi_basic.xml")
    )["official"]
    official_yoy = year_over_year(official)
    series["official"] = [official_yoy[period] for period in periods]
    all_values = [value for values in series.values() for value in values]
    y_min, y_max, y = _chart_coordinates(
        all_values,
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
    )
    x = lambda index: left + index / (len(periods) - 1) * chart_width
    _draw_axes(
        pdf,
        title="Inflation by disposable-income quintile, 2018-2024",
        y_label="12-month inflation rate (percent)",
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
        y_min=y_min,
        y_max=y_max,
        x_labels=[(x((year - 2018) * 12), str(year)) for year in range(2018, 2025)],
    )
    colors = {
        "q1": "#b91c1c",
        "q2": "#d97706",
        "q3": "#16a34a",
        "q4": "#2563eb",
        "q5": "#1e3a8a",
        "official": "#111827",
    }
    for group, values in series.items():
        pdf.setStrokeColor(HexColor(colors[group]))
        pdf.setLineWidth(1.8 if group in ("q1", "q5", "official") else 1.0)
        path = pdf.beginPath()
        path.moveTo(x(0), y(values[0]))
        for index, value in enumerate(values[1:], start=1):
            path.lineTo(x(index), y(value))
        pdf.drawPath(path, stroke=1, fill=0)
    legend_x = left + 255
    for index, group in enumerate(series):
        position = legend_x + index * 70
        pdf.setStrokeColor(HexColor(colors[group]))
        pdf.setLineWidth(2)
        pdf.line(position, bottom + chart_height + 28, position + 17, bottom + chart_height + 28)
        pdf.setFillColor(HexColor("#334155"))
        pdf.setFont("Helvetica", 8)
        pdf.drawString(position + 21, bottom + chart_height + 25, group.upper())
    pdf.showPage()
    pdf.save()

    figure_03 = figure_dir / "figure_03_gap_confidence_interval.pdf"
    pdf = canvas.Canvas(str(figure_03), pagesize=landscape(letter), invariant=1)
    monthly = inference_result["monthly_rows"]
    gap = [float(row["q1_minus_q5_pp"]) for row in monthly]
    lower = [float(row["bootstrap_ci_lower_pp"]) for row in monthly]
    upper = [float(row["bootstrap_ci_upper_pp"]) for row in monthly]
    y_min, y_max, y = _chart_coordinates(
        [*lower, *upper, 0.0],
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
    )
    _draw_axes(
        pdf,
        title="Q1 minus Q5 inflation gap with year-bootstrap uncertainty",
        y_label="Percentage points; shaded band is the 95% interval",
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
        y_min=y_min,
        y_max=y_max,
        x_labels=[(x((year - 2018) * 12), str(year)) for year in range(2018, 2025, 2)],
    )
    band = pdf.beginPath()
    band.moveTo(x(0), y(lower[0]))
    for index, value in enumerate(lower[1:], start=1):
        band.lineTo(x(index), y(value))
    for index in range(len(upper) - 1, -1, -1):
        band.lineTo(x(index), y(upper[index]))
    band.close()
    pdf.setFillColor(HexColor("#bfdbfe"))
    pdf.setStrokeColor(HexColor("#93c5fd"))
    pdf.drawPath(band, stroke=1, fill=1)
    if y_min <= 0 <= y_max:
        pdf.setStrokeColor(HexColor("#64748b"))
        pdf.setDash(4, 3)
        pdf.line(left, y(0.0), left + chart_width, y(0.0))
        pdf.setDash()
    gap_path = pdf.beginPath()
    gap_path.moveTo(x(0), y(gap[0]))
    for index, value in enumerate(gap[1:], start=1):
        gap_path.lineTo(x(index), y(value))
    pdf.setStrokeColor(HexColor("#1d4ed8"))
    pdf.setLineWidth(2.0)
    pdf.drawPath(gap_path, stroke=1, fill=0)
    pdf.showPage()
    pdf.save()

    figure_04 = figure_dir / "figure_04_category_contributions.pdf"
    pdf = canvas.Canvas(str(figure_04), pagesize=landscape(letter), invariant=1)
    rows = [
        row
        for row in sensitivity_result["decomposition_summary"]
        if row["component"] != "TOTAL_CONTRIBUTION"
    ]
    values = [float(row["mean_2024_contribution_pp"]) for row in rows]
    maximum = max(abs(value) for value in values) * 1.15
    zero_x = left + chart_width / 2.0
    pdf.setFillColor(HexColor("#172033"))
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(left, bottom + chart_height + 36, "Mean 2024 contribution to the Q1-Q5 inflation gap")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(left, bottom + chart_height + 20, "Percentage points; all seven categories and residual shown")
    pdf.setStrokeColor(HexColor("#64748b"))
    pdf.line(zero_x, bottom, zero_x, bottom + chart_height)
    bar_height = chart_height / len(rows) * 0.58
    for index, (row, value) in enumerate(zip(rows, values)):
        center_y = bottom + chart_height - (index + 0.5) * chart_height / len(rows)
        length = value / maximum * (chart_width / 2.0)
        pdf.setFillColor(HexColor("#2563eb" if value >= 0 else "#dc2626"))
        pdf.rect(min(zero_x, zero_x + length), center_y - bar_height / 2, abs(length), bar_height, stroke=0, fill=1)
        pdf.setFillColor(HexColor("#334155"))
        pdf.setFont("Helvetica", 9)
        pdf.drawRightString(left - 7, center_y - 3, str(row["component"]))
        label_x = zero_x + length + (6 if value >= 0 else -6)
        if value >= 0:
            pdf.drawString(label_x, center_y - 3, f"{value:.3f}")
        else:
            pdf.drawRightString(label_x, center_y - 3, f"{value:.3f}")
    pdf.showPage()
    pdf.save()

    figure_05 = figure_dir / "figure_05_formula_sensitivity.pdf"
    pdf = canvas.Canvas(str(figure_05), pagesize=landscape(letter), invariant=1)
    formula_rows = sensitivity_result["formula_inference_rows"]
    estimates = [float(row["q1_minus_q5_pp"]) for row in formula_rows]
    lowers = [float(row["bootstrap_ci_lower_pp"]) for row in formula_rows]
    uppers = [float(row["bootstrap_ci_upper_pp"]) for row in formula_rows]
    y_min, y_max, y = _chart_coordinates(
        [*lowers, *uppers, 0.0],
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
    )
    positions = [left + (index + 0.5) / len(formula_rows) * chart_width for index in range(len(formula_rows))]
    _draw_axes(
        pdf,
        title="Formula sensitivity of the mean 2024 Q1-Q5 inflation gap",
        y_label="Percentage points; whiskers are year-bootstrap 95% intervals",
        left=left,
        bottom=bottom,
        width=chart_width,
        height=chart_height,
        y_min=y_min,
        y_max=y_max,
        x_labels=[(position, row["formula"].replace("_", " ")) for position, row in zip(positions, formula_rows)],
        x_label="Index formula",
    )
    for position, estimate, lower_value, upper_value in zip(positions, estimates, lowers, uppers):
        pdf.setStrokeColor(HexColor("#1d4ed8"))
        pdf.setLineWidth(1.5)
        pdf.line(position, y(lower_value), position, y(upper_value))
        pdf.line(position - 6, y(lower_value), position + 6, y(lower_value))
        pdf.line(position - 6, y(upper_value), position + 6, y(upper_value))
        pdf.setFillColor(HexColor("#1d4ed8"))
        pdf.circle(position, y(estimate), 4.5, stroke=0, fill=1)
    pdf.showPage()
    pdf.save()
    _refresh_results_manifest({"study_figures_complete": True})
    return [figure_02, figure_03, figure_04, figure_05]


def _find_tectonic() -> Path:
    configured = os.environ.get("TECTONIC_BIN")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"TECTONIC_BIN does not exist: {candidate}")
    on_path = shutil.which("tectonic")
    if on_path:
        return Path(on_path).resolve()
    bundled = sorted(
        (Path.home() / ".codex" / "plugins" / "cache" / "openai-bundled" / "latex").glob(
            "*/bin/tectonic.exe"
        )
    )
    if bundled:
        return bundled[-1].resolve()
    raise FileNotFoundError("Tectonic is required to compile paper/main.tex")


def compile_paper() -> Path:
    """Verify manuscript numbers, compile TeX, and validate Unicode/layout."""
    verify_paper_numbers()
    paper_dir = ROOT / "paper"
    _ensure_paper_fonts()
    build_dir = paper_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(_find_tectonic()),
            "-X",
            "compile",
            "main.tex",
            "--outdir",
            "build",
            "--keep-logs",
            "--keep-intermediates",
        ],
        cwd=paper_dir,
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": "1786204800"},
    )
    output = paper_dir / "inflation_inequality_tw.pdf"
    shutil.copy2(build_dir / "main.pdf", output)
    subprocess.run(
        [sys.executable, str(paper_dir / "fixtounicode.py"), str(output)],
        cwd=ROOT,
        check=True,
    )
    pdf_qa = verify_paper_pdf(output, build_dir / "main.log")
    if not output.is_file():
        raise AssertionError(f"Paper build did not produce {output}")
    _refresh_results_manifest(
        {
            "paper_number_verification_pass": True,
            "paper_pdf_complete": True,
            "paper_missing_glyphs": pdf_qa["missing_glyphs"],
            "paper_overfull_boxes": pdf_qa["overfull_boxes"],
            "paper_tex_errors": pdf_qa["tex_errors"],
        }
    )
    return output


def main() -> int:
    _clear_generated_results()
    downloaded = _acquire_missing_raw_sources()
    print(f"Raw sources: {downloaded} missing files downloaded and hash-checked.")
    status = verify_external_main()
    if status != 0:
        return status
    weight_audit = weight_structure_audit(write_outputs=True)
    print(
        "Weight-structure audit: "
        f"mapped coverage={weight_audit['mapped_coverage_share']:.10f}; "
        f"unmatched share={weight_audit['unmatched_expenditure_share']:.10f}; "
        f"review triggers={weight_audit['trigger_codes']}; "
        f"mapping correction required={weight_audit['mapping_correction_required']}."
    )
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
        f"full-period mean gap={inference['full_period_mean_gap_pp']:.10f} pp; "
        f"trend={inference['trend']['slope_pp_per_year']:.10f} pp/year; "
        f"MDE={inference['trend']['direction_neutral_mde_pp_per_year']:.10f} pp/year; "
        f"2024-12 gap={inference['december_2024_gap_pp']:.10f} pp; "
        f"bootstrap 95% CI={inference['december_2024_bootstrap_ci']}; "
        f"family-A Holm p={inference['december_2024_bootstrap_holm_p']:.10f}."
    )
    sensitivity = decomposition_and_sensitivity_analysis(
        analysis, write_outputs=True
    )
    print(
        "Sensitivity and decomposition: "
        f"2024-12 direct gap="
        f"{sensitivity['december_2024_direct_gap_pp']:.10f} pp; "
        f"family-C tests={sensitivity['family_c_tests']}; "
        "category, weighting, formula, and imputed-rent outputs complete."
    )
    figures = write_study_figures(analysis, inference, sensitivity)
    print(f"Study figures: {len(figures)} manuscript figures written.")
    paper = compile_paper()
    print(f"Paper: compiled and verified at {paper}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
