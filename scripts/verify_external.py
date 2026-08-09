#!/usr/bin/env python3
"""Reproduce the revised two-layer external-consistency assessment.

Gate A is hard and stops execution when official published weights and
classification indices do not reproduce the official monthly CPI year-over-
year rate within 0.02 percentage point.  Gate B is diagnostic only and is run
only after Gate A passes.  Both layers deliberately remain in this one file.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Mapping


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import (  # noqa: E402
    aggregate_hies_weights,
    read_concordance,
)
from inflation_tw.index import (  # noqa: E402
    laspeyres_annual_point_linked,
    laspeyres_fixed_base,
    year_over_year,
)
from inflation_tw.ingest import (  # noqa: E402
    read_cpi_basic,
    read_cpi_item_groups,
    read_hies_panel,
    read_official_cpi_middle_weights,
    read_official_cpi_top_weights,
    read_official_cpi_weights,
    read_prior_base_cpi_top_weights,
    select_cpi_gate_series,
    select_cpi_top_categories,
)
from inflation_tw.provenance import sha256_file, write_csv, write_json  # noqa: E402


GATE_A_THRESHOLD_PP = 0.02
GATE_A_START = "2018M12"
GATE_A_END = "2025M12"
GATE_B_START = "2018M01"

WEIGHT_FILES = {
    2018: "cpi_weights_2018.pdf",
    2019: "cpi_weights_2019.pdf",
    2020: "cpi_weights_2020.pdf",
    2021: "cpi_weights_2021.pdf",
    2022: "cpi_weights_2022.pdf",
    2023: "cpi_weights_112.pdf",
    2024: "cpi_weights_113.pdf",
    2025: "cpi_weights_2025.pdf",
}

SOURCE_FILES = {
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
    "S8_CPI_WEIGHTS_2024": "cpi_weights_113.pdf",
    "S9_CPI_WEIGHTS_2023": "cpi_weights_112.pdf",
    "S10_CPI_HOUSING_METHOD": "cpi_housing_method.html",
    "S11_CPI_SPECIAL_QUERY": "cpi_special_query.html",
    "S12_CPI_QUERY_STCOM": "cpi_special_stcom.js",
    "S13_CPI_QUERY_SDCOM": "cpi_special_sdcom.js",
    "S14_CPI_QUERY_USER": "cpi_special_usr.js",
    "S15_CPI_WEIGHTS_2018": "cpi_weights_2018.pdf",
    "S16_CPI_WEIGHTS_2019": "cpi_weights_2019.pdf",
    "S17_CPI_WEIGHTS_2020": "cpi_weights_2020.pdf",
    "S18_CPI_WEIGHTS_2021": "cpi_weights_2021.pdf",
    "S19_CPI_WEIGHTS_2022": "cpi_weights_2022.pdf",
    "S20_CPI_WEIGHTS_2025": "cpi_weights_2025.pdf",
    "S21_CPI_ITEM_GROUPS": "cpi_item_groups.json",
    "S22_CPI_BASE_COMPARISON_105_100": "cpi_base_comparison_105_100.pdf",
    "S23_CPI_ITEM_GROUPS_XML": "cpi_item_groups.xml",
    "S24_CPI_ITEM_GROUPS_PX": "cpi_item_groups.px",
}


def _source_manifest() -> dict[str, dict[str, str]]:
    path = ROOT / "data" / "source_manifest.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["source_id"]: row for row in csv.DictReader(handle)}


def verify_source_hashes(source_ids: set[str] | None = None) -> None:
    """Verify every used raw file against the committed source manifest."""
    manifest = _source_manifest()
    selected = source_ids or set(SOURCE_FILES)
    for source_id in sorted(selected):
        if source_id not in manifest:
            raise AssertionError(f"Missing source manifest row: {source_id}")
        path = ROOT / "data" / "raw" / SOURCE_FILES[source_id]
        if not path.exists():
            raise AssertionError(f"Missing raw source: {path}")
        expected = manifest[source_id]
        if path.stat().st_size != int(expected["bytes"]):
            raise AssertionError(f"Size mismatch for {source_id}")
        if sha256_file(path).lower() != expected["sha256"].lower():
            raise AssertionError(f"SHA-256 mismatch for {source_id}")


def _comparison_rows(
    reconstructed: Mapping[str, float],
    official: Mapping[str, float],
    *,
    start: str,
    end: str,
    threshold: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for period in sorted(set(reconstructed) & set(official)):
        if not start <= period <= end:
            continue
        difference = float(reconstructed[period]) - float(official[period])
        rows.append(
            {
                "period": period.replace("M", "-"),
                "reconstructed_yoy_pct": f"{reconstructed[period]:.10f}",
                "official_yoy_pct": f"{official[period]:.10f}",
                "difference_pp": f"{difference:.10f}",
                "absolute_difference_pp": f"{abs(difference):.10f}",
                "monthly_pass": str(abs(difference) < threshold).lower(),
            }
        )
    if not rows:
        raise ValueError("No comparable external-validation periods")
    return rows


def _summary(
    diagnostic_id: str,
    level: str,
    rows: list[dict[str, object]],
    *,
    threshold: float,
    note: str,
    gate_defining: bool = False,
) -> dict[str, object]:
    differences = [float(row["absolute_difference_pp"]) for row in rows]
    worst_index = max(range(len(rows)), key=differences.__getitem__)
    maximum = differences[worst_index]
    return {
        "diagnostic_id": diagnostic_id,
        "classification_level": level,
        "periods_compared": len(rows),
        "max_absolute_difference_pp": f"{maximum:.10f}",
        "mean_absolute_difference_pp": f"{fmean(differences):.10f}",
        "worst_period": rows[worst_index]["period"],
        "threshold_pp": f"{threshold:.10f}",
        "gate_defining": str(gate_defining).lower(),
        "gate_pass": str(maximum < threshold).lower(),
        "notes": note,
    }


def _annual_average_yoy(series: Mapping[str, float]) -> dict[str, float]:
    means: dict[int, float] = {}
    for year in range(2018, 2026):
        values = [
            float(series[f"{year}M{month:02d}"])
            for month in range(1, 13)
            if f"{year}M{month:02d}" in series
        ]
        if len(values) == 12:
            means[year] = fmean(values)
    return {
        str(year): (means[year] / means[year - 1] - 1.0) * 100.0
        for year in sorted(means)
        if year - 1 in means
    }


def _current_item_to_top_weight_error(
    raw_dir: Path,
    top_weights: Mapping[int, Mapping[str, float]],
) -> float:
    ranges = [
        (1, 171),
        (172, 194),
        (195, 240),
        (241, 270),
        (271, 291),
        (292, 339),
        (340, 368),
    ]
    differences: list[float] = []
    for year in (2023, 2024, 2025):
        weights = read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        aggregates: list[float] = []
        for lower, upper in ranges:
            aggregates.append(
                sum(
                    value
                    for code, value in weights.items()
                    if code.startswith("I") and lower <= int(code[1:]) <= upper
                )
            )
        aggregates[0] += weights.get("VEGETABLES", 0.0)
        aggregates[0] += weights.get("FRUIT", 0.0)
        differences.extend(
            abs(aggregates[index] - top_weights[year][f"CPI0{index + 1}"])
            * 1000.0
            for index in range(7)
        )
    return max(differences)


def _machine_format_precision(raw_dir: Path) -> dict[str, object]:
    """Audit the two non-default machine exports for hidden precision."""

    xml_bytes = (raw_dir / "cpi_item_groups.xml").read_bytes()
    xml_values = [
        match.strip()
        for match in re.findall(rb"(?<=<value>)[^<]*(?=</value>)", xml_bytes)
        if re.fullmatch(rb"-?\d+(?:\.\d+)?", match.strip())
    ]

    px_bytes = (raw_dir / "cpi_item_groups.px").read_bytes()
    if b"DATA=" not in px_bytes:
        raise AssertionError("PXFile export does not contain a DATA section")
    px_values = re.findall(
        rb"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])",
        px_bytes.split(b"DATA=", 1)[1],
    )

    if Counter(xml_values) != Counter(px_values):
        raise AssertionError("XML and PXFile numeric observations differ")

    def decimal_places(value: bytes) -> int:
        return len(value.rsplit(b".", 1)[1]) if b"." in value else 0

    digits = [decimal_places(value) for value in xml_values]
    if not digits:
        raise AssertionError("Machine-format precision audit found no values")
    return {
        "numeric_observations": len(xml_values),
        "max_decimal_places": max(digits),
        "more_than_two": sum(value > 2 for value in digits),
        "identical_multiset": True,
    }


def _write_gate_a_outputs(
    monthly: list[dict[str, object]], diagnostics: list[dict[str, object]]
) -> None:
    write_csv(
        ROOT / "results" / "gate_a_monthly.csv",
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
        ROOT / "results" / "gate_a_diagnostics.csv",
        diagnostics,
        [
            "diagnostic_id",
            "classification_level",
            "periods_compared",
            "max_absolute_difference_pp",
            "mean_absolute_difference_pp",
            "worst_period",
            "threshold_pp",
            "gate_defining",
            "gate_pass",
            "notes",
        ],
    )
    files = sorted((ROOT / "results").rglob("*.csv"))
    write_json(
        ROOT / "results" / "results_manifest.json",
        {
            "gate_a_pass": diagnostics[0]["gate_pass"] == "true",
            "gate_a_threshold_pp": GATE_A_THRESHOLD_PP,
            "gate_a_definition_aligned_start": GATE_A_START.replace("M", "-"),
            "files": [
                {
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in files
            ],
            "generated_at": "2026-08-09",
        },
    )


def gate_a(write_outputs: bool = True) -> dict[str, object]:
    """Run the hard official-weight reconstruction gate."""
    gate_sources = {
        "S2_S4_CPI_BASIC_TOTAL",
        "S7_CPI_BASE_COMPARISON",
        "S8_CPI_WEIGHTS_2024",
        "S9_CPI_WEIGHTS_2023",
        "S15_CPI_WEIGHTS_2018",
        "S16_CPI_WEIGHTS_2019",
        "S17_CPI_WEIGHTS_2020",
        "S18_CPI_WEIGHTS_2021",
        "S19_CPI_WEIGHTS_2022",
        "S20_CPI_WEIGHTS_2025",
        "S21_CPI_ITEM_GROUPS",
        "S22_CPI_BASE_COMPARISON_105_100",
        "S23_CPI_ITEM_GROUPS_XML",
        "S24_CPI_ITEM_GROUPS_PX",
    }
    verify_source_hashes(gate_sources)
    raw_dir = ROOT / "data" / "raw"

    top = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    official_yoy = year_over_year(top["official"])
    top_prices = {code: values for code, values in top.items() if code != "official"}
    top_weights = {
        year: read_official_cpi_top_weights(raw_dir / filename)
        for year, filename in WEIGHT_FILES.items()
    }
    top_index = laspeyres_annual_point_linked(
        top_prices,
        top_weights,
        start_link_period="2017M12",
        end=GATE_A_END,
    )
    top_yoy = year_over_year(top_index)
    monthly = _comparison_rows(
        top_yoy,
        official_yoy,
        start=GATE_A_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics = [
        _summary(
            "A1_SEVEN_MAJOR_GROUPS_MONTHLY",
            "7 major groups",
            monthly,
            threshold=GATE_A_THRESHOLD_PP,
            gate_defining=True,
            note=(
                "Definition-aligned public-data reconstruction. Starts 2018-12 "
                "because 2018-01 through 2018-11 year-over-year comparisons cross "
                "the 100/105-base item-definition transition."
            ),
        )
    ]

    detailed = read_cpi_item_groups(raw_dir / "cpi_item_groups.json")
    middle_prices = {
        label: values for label, values in detailed.items() if re.match(r"^\d+\.", label)
    }
    if len(middle_prices) != 40:
        raise AssertionError(f"Expected 40 middle groups; found {len(middle_prices)}")
    middle_weights = {
        year: read_official_cpi_middle_weights(
            raw_dir / filename, middle_prices.keys()
        )
        for year, filename in WEIGHT_FILES.items()
    }
    middle_yoy = year_over_year(
        laspeyres_annual_point_linked(
            middle_prices,
            middle_weights,
            start_link_period="2017M12",
            end=GATE_A_END,
        )
    )
    middle_rows = _comparison_rows(
        middle_yoy,
        official_yoy,
        start=GATE_A_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A2_FORTY_MIDDLE_GROUPS_MONTHLY",
            "40 middle groups",
            middle_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Finer public classification; published indices and weights "
                "each retain two decimals."
            ),
        )
    )

    gate_series = select_cpi_gate_series(detailed)
    item_official_yoy = year_over_year(gate_series.pop("official"))
    current_weights = {
        year: read_official_cpi_weights(raw_dir / WEIGHT_FILES[year])
        for year in (2023, 2024, 2025)
    }
    item_yoy = year_over_year(
        laspeyres_annual_point_linked(
            gate_series,
            current_weights,
            start_link_period="2022M12",
            end=GATE_A_END,
        )
    )
    item_rows = _comparison_rows(
        item_yoy,
        item_official_yoy,
        start="2023M12",
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A3_ITEM_GROUPS_MONTHLY",
            "302 fixed item groups plus vegetable and fruit aggregates",
            item_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Finest common public level under the 110-base classification; "
                "vegetable and fruit item weights vary monthly, so their published "
                "aggregate indices and aggregate weights are used."
            ),
        )
    )

    transition_weights = dict(top_weights)
    transition_weights[2017] = read_prior_base_cpi_top_weights(
        raw_dir / "cpi_base_comparison_105_100.pdf"
    )
    transition_yoy = year_over_year(
        laspeyres_annual_point_linked(
            top_prices,
            transition_weights,
            start_link_period="2016M12",
            end=GATE_A_END,
        )
    )
    transition_rows = _comparison_rows(
        transition_yoy,
        official_yoy,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A4_FULL_PERIOD_BASE_TRANSITION",
            "7 major groups across the 100/105-base transition",
            transition_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Diagnostic only. The first eleven 2018 year-over-year comparisons "
                "combine separately linked public classifications across a base change."
            ),
        )
    )

    annual_reconstructed = _annual_average_yoy(top_index)
    annual_official = _annual_average_yoy(top["official"])
    annual_rows = _comparison_rows(
        annual_reconstructed,
        annual_official,
        start="2019",
        end="2025",
        threshold=GATE_A_THRESHOLD_PP,
    )
    diagnostics.append(
        _summary(
            "A5_ANNUAL_AVERAGE_DIAGNOSTIC",
            "7 major groups; annual-average year-over-year",
            annual_rows,
            threshold=GATE_A_THRESHOLD_PP,
            note=(
                "Passes, but is not the gate: the preregistered comparison frequency "
                "is monthly and was not revised."
            ),
        )
    )

    payload = json.loads((raw_dir / "cpi_item_groups.json").read_text(encoding="utf-8"))
    precision_values = sorted(
        {int(value) for value in payload["fmt"][: len(payload["col"])]}
    )
    weight_error = _current_item_to_top_weight_error(raw_dir, top_weights)
    diagnostics.append(
        {
            "diagnostic_id": "A6_PUBLICATION_PRECISION_AND_WEIGHT_PARSE",
            "classification_level": "source precision",
            "periods_compared": 449,
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{GATE_A_THRESHOLD_PP:.10f}",
            "gate_defining": "false",
            "gate_pass": "false",
            "notes": (
                f"SDMX/JSON publishes format precision {precision_values} decimal "
                "places. Reaggregating parsed 2023-2025 item weights to seven groups "
                f"differs from printed top weights by at most {weight_error:.6f} per mille."
            ),
        }
    )

    machine_precision = _machine_format_precision(raw_dir)
    diagnostics.append(
        {
            "diagnostic_id": "A7_XML_AND_PXFILE_PRECISION",
            "classification_level": "449-series machine exports",
            "periods_compared": machine_precision["numeric_observations"],
            "max_absolute_difference_pp": "",
            "mean_absolute_difference_pp": "",
            "worst_period": "",
            "threshold_pp": f"{GATE_A_THRESHOLD_PP:.10f}",
            "gate_defining": "false",
            "gate_pass": "false",
            "notes": (
                "Official outmode=900 XML and outmode=989 PXFile contain "
                f"{machine_precision['numeric_observations']} numeric observations "
                f"each, have maximum precision {machine_precision['max_decimal_places']} "
                f"decimal places, contain {machine_precision['more_than_two']} values "
                "beyond two decimals, and have identical numeric-value multisets. "
                "PXFile DECIMALS=10 is a storage "
                "declaration; its published DATA values remain rounded to two decimals."
            ),
        }
    )

    maximum = max(float(row["absolute_difference_pp"]) for row in monthly)
    worst = max(monthly, key=lambda row: float(row["absolute_difference_pp"]))
    passed = maximum < GATE_A_THRESHOLD_PP
    if write_outputs:
        _write_gate_a_outputs(monthly, diagnostics)
    return {
        "pass": passed,
        "threshold_pp": GATE_A_THRESHOLD_PP,
        "max_absolute_difference_pp": maximum,
        "worst_period": worst["period"],
        "periods_compared": len(monthly),
        "monthly": monthly,
        "diagnostics": diagnostics,
    }


def gate_b(write_outputs: bool = True) -> dict[str, object]:
    """Reproduce the non-blocking HIES-weight baseline diagnostic.

    The five-source decomposition belongs to stage 4d and is intentionally not
    reached while Gate A is failing.  This function preserves the already
    observed HIES baseline and will be extended in place after Gate A passes.
    """
    verify_source_hashes()
    raw_dir = ROOT / "data" / "raw"
    hies_rows = read_hies_panel(raw_dir)
    concordance = read_concordance(ROOT / "config" / "concordance_hies_cpi.csv")
    weights, excluded_share, _ = aggregate_hies_weights(
        hies_rows, concordance, year=2018, group="general"
    )
    if abs(sum(weights.values()) - 1.0) > 1e-12:
        raise AssertionError("Gate B HIES weights do not sum to one")
    if excluded_share >= 0.20:
        raise AssertionError("Gate B unmatched expenditure share is at least 20 percent")

    cpi = select_cpi_top_categories(read_cpi_basic(raw_dir / "cpi_basic.xml"))
    reconstructed = year_over_year(
        laspeyres_fixed_base(
            {code: cpi[code] for code in weights},
            weights,
            base_year=2018,
            start="2017M01",
            end=GATE_A_END,
        )
    )
    official = year_over_year(cpi["official"])
    rows = _comparison_rows(
        reconstructed,
        official,
        start=GATE_B_START,
        end=GATE_A_END,
        threshold=float("inf"),
    )
    maximum = max(float(row["absolute_difference_pp"]) for row in rows)
    if round(maximum, 10) != 0.4377728259:
        raise AssertionError(
            "Gate B baseline changed unexpectedly: "
            f"{maximum:.10f} rather than 0.4377728259"
        )
    if write_outputs:
        write_csv(
            ROOT / "results" / "gate_b_baseline.csv",
            rows,
            [
                "period",
                "reconstructed_yoy_pct",
                "official_yoy_pct",
                "difference_pp",
                "absolute_difference_pp",
                "monthly_pass",
            ],
        )
    return {
        "diagnostic_only": True,
        "max_absolute_difference_pp": maximum,
        "periods_compared": len(rows),
        "decomposition_complete": False,
    }


def main() -> int:
    result = gate_a(write_outputs=True)
    print(
        "Gate A: "
        f"max |difference|={result['max_absolute_difference_pp']:.10f} pp "
        f"at {result['worst_period']} across {result['periods_compared']} months "
        f"(threshold < {GATE_A_THRESHOLD_PP:.2f} pp)."
    )
    if not result["pass"]:
        print("FAIL: hard Gate A was not met; Gate B decomposition and later stages were not run.")
        return 1
    gate_b_result = gate_b(write_outputs=True)
    print(
        "Gate B diagnostic baseline: "
        f"{gate_b_result['max_absolute_difference_pp']:.10f} pp."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
