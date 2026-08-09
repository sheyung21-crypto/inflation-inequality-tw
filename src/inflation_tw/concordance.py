"""HIES-to-CPI concordance checks and broad-category aggregation."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping


def read_concordance(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not row.get("hies_code") for row in rows):
        raise ValueError("Concordance is empty or malformed")
    codes = [row["hies_code"] for row in rows]
    if len(codes) != len(set(codes)):
        raise ValueError("Concordance contains duplicate HIES codes")
    return {row["hies_code"]: row for row in rows}


def aggregate_hies_weights(
    rows: Iterable[Mapping[str, object]],
    concordance: Mapping[str, Mapping[str, str]],
    *,
    year: int,
    group: str,
) -> tuple[dict[str, float], float, float]:
    selected = [
        row for row in rows if int(row["year"]) == year and row["group"] == group
    ]
    if not selected:
        raise ValueError(f"No HIES rows for year={year}, group={group}")
    total = sum(float(row["expenditure"]) for row in selected)
    mapped = defaultdict(float)
    excluded = 0.0
    for row in selected:
        entry = concordance.get(str(row["hies_code"]))
        value = float(row["expenditure"])
        if not entry or entry.get("included", "").lower() != "true":
            excluded += value
            continue
        mapped[entry["cpi_code"]] += value
    mapped_total = sum(mapped.values())
    if mapped_total <= 0:
        raise ValueError("No HIES expenditure was mapped")
    weights = {code: value / mapped_total for code, value in sorted(mapped.items())}
    return weights, excluded / total, total


def concordance_quality(
    rows: Iterable[Mapping[str, object]],
    concordance: Mapping[str, Mapping[str, str]],
) -> list[dict[str, object]]:
    keys = sorted({(int(row["year"]), str(row["group"])) for row in rows})
    output: list[dict[str, object]] = []
    for year, group in keys:
        weights, excluded_share, total = aggregate_hies_weights(
            rows, concordance, year=year, group=group
        )
        output.append(
            {
                "year": year,
                "group": group,
                "raw_consumption_expenditure": total,
                "mapped_weight_sum": sum(weights.values()),
                "excluded_share": excluded_share,
                "mapped_cpi_categories": len(weights),
            }
        )
    return output
