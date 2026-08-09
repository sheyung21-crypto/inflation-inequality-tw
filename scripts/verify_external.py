#!/usr/bin/env python3
"""Reproduce and enforce the preregistered external-consistency gate.

This script intentionally exits nonzero when the gate fails.  It still writes
the full monthly comparison and all prespecified diagnostic attempts so that a
failure is auditable rather than silently relaxed.
"""

from __future__ import annotations

import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import (  # noqa: E402
    aggregate_hies_weights,
    concordance_quality,
    read_concordance,
)
from inflation_tw.index import (  # noqa: E402
    fixed_current_year_yoy,
    laspeyres_index,
    year_over_year,
)
from inflation_tw.ingest import (  # noqa: E402
    read_cpi_basic,
    read_hies_panel,
    select_cpi_top_categories,
)
from inflation_tw.provenance import sha256_file, write_csv, write_json  # noqa: E402
from inflation_tw.weights import (  # noqa: E402
    OFFICIAL_110_TOP_WEIGHTS,
    refined_2018_weights,
)


THRESHOLD_PP = 0.05
PRICE_START = "2017M01"
COMPARISON_START = "2018M01"
PRICE_END = "2025M12"


RAW_SOURCE_FILES = {
    "S1_2017_TABLE06": "hies_106_table_06.xls",
    "S1_2018_TABLE06": "hies_107_table_06.xls",
    "S1_2019_TABLE06": "hies_108_table_06.xls",
    "S1_2020_TABLE06": "hies_109_table_06.xls",
    "S1_2021_TABLE06": "hies_110_table_06.xls",
    "S1_S5_2022_REPORT": "hies_111_report.pdf",
    "S1_S5_2023_REPORT": "hies_112_report.pdf",
    "S1_S5_2024_REPORT": "hies_113_report.pdf",
    "S2_S4_CPI_BASIC_TOTAL": "cpi_basic.xml",
    "S3_CPI_SPECIAL": "cpi_special.json",
    "S6_CPI_METHOD": "cpi_compilation_method.pdf",
    "S7_CPI_BASE_COMPARISON": "cpi_base_comparison.pdf",
    "S8_CPI_WEIGHTS_2023": "cpi_weights_113.pdf",
    "S9_CPI_WEIGHTS_2022": "cpi_weights_112.pdf",
    "S10_CPI_HOUSING_METHOD": "cpi_housing_method.html",
    "S11_CPI_SPECIAL_QUERY": "cpi_special_query.html",
    "S12_CPI_QUERY_STCOM": "cpi_special_stcom.js",
    "S13_CPI_QUERY_SDCOM": "cpi_special_sdcom.js",
    "S14_CPI_QUERY_USER": "cpi_special_usr.js",
}


def _source_manifest() -> dict[str, dict[str, str]]:
    path = ROOT / "data" / "source_manifest.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["source_id"]: row for row in csv.DictReader(handle)}


def verify_source_hashes() -> None:
    manifest = _source_manifest()
    for source_id, filename in RAW_SOURCE_FILES.items():
        if source_id not in manifest:
            raise AssertionError(f"Missing source manifest row: {source_id}")
        path = ROOT / "data" / "raw" / filename
        if not path.exists():
            raise AssertionError(f"Missing raw source: {path}")
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        expected = manifest[source_id]
        if actual_size != int(expected["bytes"]):
            raise AssertionError(f"Size mismatch for {source_id}")
        if actual_hash.lower() != expected["sha256"].lower():
            raise AssertionError(f"SHA-256 mismatch for {source_id}")


def _category_expenditure(
    hies_rows: list[dict[str, object]], year: int, group: str = "general"
) -> dict[str, float]:
    return {
        str(row["hies_code"]): float(row["expenditure"])
        for row in hies_rows
        if int(row["year"]) == year and row["group"] == group
    }


def _comparison_rows(
    reconstructed: dict[str, float], official: dict[str, float]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for period in sorted(set(reconstructed) & set(official)):
        if not (COMPARISON_START <= period <= PRICE_END):
            continue
        difference = reconstructed[period] - official[period]
        rows.append(
            {
                "period": period.replace("M", "-"),
                "reconstructed_yoy_pct": f"{reconstructed[period]:.10f}",
                "official_yoy_pct": f"{official[period]:.10f}",
                "difference_pp": f"{difference:.10f}",
                "absolute_difference_pp": f"{abs(difference):.10f}",
                "monthly_pass": str(abs(difference) < THRESHOLD_PP).lower(),
            }
        )
    return rows


def _diagnostic_summary(
    diagnostic_id: str,
    description: str,
    reconstructed: dict[str, float],
    official: dict[str, float],
    *,
    note: str,
) -> dict[str, object]:
    common = sorted(
        period
        for period in set(reconstructed) & set(official)
        if COMPARISON_START <= period <= PRICE_END
    )
    if not common:
        raise ValueError(f"No comparable months for {diagnostic_id}")
    differences = [abs(reconstructed[p] - official[p]) for p in common]
    max_index = max(range(len(common)), key=lambda i: differences[i])
    maximum = differences[max_index]
    return {
        "diagnostic_id": diagnostic_id,
        "description": description,
        "months_compared": len(common),
        "max_absolute_difference_pp": f"{maximum:.10f}",
        "mean_absolute_difference_pp": f"{fmean(differences):.10f}",
        "worst_period": common[max_index].replace("M", "-"),
        "threshold_pp": f"{THRESHOLD_PP:.10f}",
        "gate_pass": str(maximum < THRESHOLD_PP).lower(),
        "notes": note,
    }


def run(write_outputs: bool = True) -> tuple[bool, list[dict[str, object]]]:
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    quality = concordance_quality(hies_rows, concordance)
    if max(float(row["excluded_share"]) for row in quality) >= 0.20:
        raise AssertionError("Concordance unmatched share is at least 20 percent")

    cpi_all = read_cpi_basic(raw_dir / "cpi_basic.xml")
    cpi = select_cpi_top_categories(cpi_all)
    xml_root = ET.parse(raw_dir / "cpi_basic.xml").getroot()
    cpi_rows_before = len(xml_root.findall("Obs"))
    cpi_original_rows = sum(len(values) for values in cpi_all.values())
    cpi_selected_rows = sum(
        1
        for values in cpi.values()
        for period in values
        if PRICE_START <= period <= PRICE_END
    )
    official_yoy = year_over_year(cpi["official"])

    baseline_weights, excluded_share, _ = aggregate_hies_weights(
        hies_rows, concordance, year=2018, group="general"
    )
    if abs(sum(baseline_weights.values()) - 1.0) > 1e-12:
        raise AssertionError("Mapped weights do not sum to one")
    if excluded_share >= 0.20:
        raise AssertionError("2018 unmatched share is at least 20 percent")

    category_prices = {code: cpi[code] for code in baseline_weights}
    baseline_index = laspeyres_index(
        category_prices,
        baseline_weights,
        base_year=2018,
        start=PRICE_START,
        end=PRICE_END,
    )
    baseline_yoy = year_over_year(baseline_index)

    refined_weights = refined_2018_weights(_category_expenditure(hies_rows, 2018))
    refined_yoy = year_over_year(
        laspeyres_index(
            category_prices,
            refined_weights,
            base_year=2018,
            start=PRICE_START,
            end=PRICE_END,
        )
    )

    official_weight_yoy = year_over_year(
        laspeyres_index(
            category_prices,
            OFFICIAL_110_TOP_WEIGHTS,
            base_year=2018,
            start=PRICE_START,
            end=PRICE_END,
        )
    )

    annual_weights = {
        year: aggregate_hies_weights(
            hies_rows, concordance, year=year, group="general"
        )[0]
        for year in range(2018, 2025)
    }
    annual_yoy = fixed_current_year_yoy(
        category_prices,
        annual_weights,
        start=COMPARISON_START,
        end="2024M12",
    )

    rebased_aggregate = {
        period: value / fmean(
            v for p, v in baseline_index.items() if p.startswith("2018M")
        )
        * 100.0
        for period, value in baseline_index.items()
    }
    reexpression_yoy = year_over_year(rebased_aggregate)
    base_identity_max = max(
        abs(baseline_yoy[p] - reexpression_yoy[p])
        for p in set(baseline_yoy) & set(reexpression_yoy)
    )

    diagnostics = [
        _diagnostic_summary(
            "D1_PREREGISTERED_MAP",
            "2018 HIES plutocratic weights; preregistered broad concordance",
            baseline_yoy,
            official_yoy,
            note="Mapped expenditure is renormalized to one; unmatched share is zero.",
        ),
        _diagnostic_summary(
            "D2_MIXED_CATEGORY_SPLIT",
            "Split tobacco/alcohol and restaurant/hotel using official component weights",
            refined_yoy,
            official_yoy,
            note="Checks mixed-category mapping as a possible cause; not used to choose results.",
        ),
        _diagnostic_summary(
            "D3_OFFICIAL_110_TOP_WEIGHTS",
            "Published 110-base CPI top-category weights",
            official_weight_yoy,
            official_yoy,
            note="Diagnostic only; replaces HIES weights to isolate the weighting source.",
        ),
        _diagnostic_summary(
            "D4_ANNUAL_HIES_CURRENT_BASKET",
            "Each year's HIES basket applied to both months in its year-over-year change",
            annual_yoy,
            official_yoy,
            note="Checks annual weight updating; 2025 is unavailable by preregistration.",
        ),
        {
            "diagnostic_id": "D5_BASE_REEXPRESSION",
            "description": "Multiply the reconstructed index by a constant to set 2018=100",
            "months_compared": len(reexpression_yoy),
            "max_absolute_difference_pp": f"{base_identity_max:.10f}",
            "mean_absolute_difference_pp": f"{base_identity_max:.10f}",
            "worst_period": "",
            "threshold_pp": f"{THRESHOLD_PP:.10f}",
            "gate_pass": "true",
            "notes": "Re-expression leaves year-over-year rates unchanged, ruling out study-base scaling.",
        },
        {
            "diagnostic_id": "D6_HOUSING_DEFINITION",
            "description": "Official definition check for owner-occupied imputed rent",
            "months_compared": 0,
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{THRESHOLD_PP:.10f}",
            "gate_pass": "true",
            "notes": "Both HIES housing expenditure and CPI housing use imputed rent/rental equivalence; S1/S5 and S10.",
        },
    ]

    monthly = _comparison_rows(baseline_yoy, official_yoy)
    gate_pass = all(row["monthly_pass"] == "true" for row in monthly)

    if write_outputs:
        tables_dir = ROOT / "results" / "tables"
        write_csv(
            tables_dir / "table_01_concordance_quality.csv",
            [
                {
                    **row,
                    "raw_consumption_expenditure": f"{float(row['raw_consumption_expenditure']):.10f}",
                    "mapped_weight_sum": f"{float(row['mapped_weight_sum']):.10f}",
                    "excluded_share": f"{float(row['excluded_share']):.10f}",
                }
                for row in quality
            ],
            [
                "year",
                "group",
                "raw_consumption_expenditure",
                "mapped_weight_sum",
                "excluded_share",
                "mapped_cpi_categories",
            ],
        )
        write_csv(
            tables_dir / "table_02_external_validation.csv",
            monthly,
            [
                "period",
                "reconstructed_yoy_pct",
                "official_yoy_pct",
                "difference_pp",
                "absolute_difference_pp",
                "monthly_pass",
            ],
        )
        write_csv(
            tables_dir / "table_03_external_diagnostics.csv",
            diagnostics,
            [
                "diagnostic_id",
                "description",
                "months_compared",
                "max_absolute_difference_pp",
                "mean_absolute_difference_pp",
                "worst_period",
                "threshold_pp",
                "gate_pass",
                "notes",
            ],
        )
        exclusion_rows = [
            {
                "rule_id": "E001",
                "stage": "ingest",
                "dataset": "HIES",
                "rule_name": "parse_top_level_consumption_categories",
                "reason": "Retain every published top-level consumption category for 2017-2024.",
                "rows_before": len(hies_rows),
                "rows_after": len(hies_rows),
                "rows_excluded": 0,
                "applied_at": "2026-08-09",
                "notes": "Report-table parsing produced 582 group-category observations.",
            },
            {
                "rule_id": "E002",
                "stage": "ingest",
                "dataset": "CPI_BASIC",
                "rule_name": "retain_original_values",
                "reason": "Published XML alternates original values and year-over-year rates.",
                "rows_before": cpi_rows_before,
                "rows_after": cpi_original_rows,
                "rows_excluded": cpi_rows_before - cpi_original_rows,
                "applied_at": "2026-08-09",
                "notes": "No observation is silently dropped; rate rows are derivable from original values.",
            },
            {
                "rule_id": "E003",
                "stage": "external_validation",
                "dataset": "CPI_BASIC",
                "rule_name": "select_total_and_seven_top_categories_2017_2025",
                "reason": "Common HIES-CPI classification and one-year lag for 2018 year-over-year rates.",
                "rows_before": cpi_original_rows,
                "rows_after": cpi_selected_rows,
                "rows_excluded": cpi_original_rows - cpi_selected_rows,
                "applied_at": "2026-08-09",
                "notes": "Eight series times 108 months; analytical sample restriction, not missing-data deletion.",
            },
        ]
        write_csv(
            ROOT / "data" / "exclusion_log.csv",
            exclusion_rows,
            [
                "rule_id",
                "stage",
                "dataset",
                "rule_name",
                "reason",
                "rows_before",
                "rows_after",
                "rows_excluded",
                "applied_at",
                "notes",
            ],
        )
        result_files = sorted(tables_dir.glob("*.csv"))
        write_json(
            ROOT / "results" / "results_manifest.json",
            {
                "external_gate_pass": gate_pass,
                "external_threshold_pp": THRESHOLD_PP,
                "files": [
                    {
                        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                    for path in result_files
                ],
                "generated_at": "2026-08-09",
            },
        )
    return gate_pass, diagnostics


def main() -> int:
    gate_pass, diagnostics = run(write_outputs=True)
    baseline = diagnostics[0]
    print(
        "External consistency gate: "
        f"max |difference|={baseline['max_absolute_difference_pp']} pp "
        f"(threshold < {THRESHOLD_PP:.2f} pp)."
    )
    if not gate_pass:
        print("FAIL: preregistered external-consistency threshold was not met.")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
