"""Parsers for the official HIES and CPI source files.

The source workbooks expose the needed table on the second sheet.  The recent
reports expose the same table on two adjacent PDF pages.  No values are copied
into the source code: every estimate is parsed from the official raw files.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, Mapping


HIES_COLUMNS = ("general", "q1", "q2", "q3", "q4", "q5")
HIES_LABELS = {
    "F01": "Food and non-alcoholic beverages",
    "F02": "Tobacco, alcoholic beverages and betel nuts",
    "F03": "Clothing and footwear",
    "F04": "Housing, water, electricity, gas and other fuels",
    "F05": "Furnishings, household equipment and maintenance",
    "F06": "Health",
    "F07": "Transport",
    "F08": "Communication / Information and communication",
    "F09": "Recreation, culture and sport",
    "F10": "Education",
    "F11": "Restaurants and hotels / accommodation services",
    "F12": "Miscellaneous / insurance and financial services",
    "F13": "Miscellaneous goods and services",
}


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).replace(",", "").strip())


def read_hies_xls(path: Path, year: int) -> list[dict[str, object]]:
    """Read top-level consumption categories from an official 2017--2021 XLS."""
    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("xlrd is required to parse the official XLS files") from exc

    sheet = xlrd.open_workbook(str(path)).sheet_by_index(1)
    row_by_code = {
        "F01": 10,
        "F02": 11,
        "F03": 12,
        "F04": 13,
        "F05": 16,
        "F06": 17,
        "F07": 18,
        "F08": 23,
        "F09": 24,
        "F10": 29,
        "F11": 30,
        "F12": 31,
    }
    rows: list[dict[str, object]] = []
    for code, row_index in row_by_code.items():
        for offset, group in enumerate(HIES_COLUMNS, start=1):
            rows.append(
                {
                    "year": year,
                    "hies_code": code,
                    "hies_label_en": HIES_LABELS[code],
                    "group": group,
                    "expenditure": _as_float(sheet.cell_value(row_index, offset)),
                }
            )
    return rows


_LOW_CATEGORY = re.compile(
    r"^\s*(\d{1,2})\.[^\n]*?\s([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)
_HIGH_CATEGORY = re.compile(
    r"^\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+\d{1,2}\."
)


def _find_hies_pdf_pages(path: Path) -> tuple[str, str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    low_index: int | None = None
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if (
            "General average" in text
            and "消費支出" in text
            and "食品及非酒精飲料" in text
            and ("第6表" in text or "Table 6." in text)
        ):
            low_index = index
            break
    if low_index is None or low_index + 1 >= len(reader.pages):
        raise ValueError(f"Could not locate HIES Table 6 continuation in {path}")
    low_text = reader.pages[low_index].extract_text() or ""
    high_text = reader.pages[low_index + 1].extract_text() or ""
    if "Consumption expenditures" not in high_text:
        raise ValueError(f"Unexpected HIES Table 6 page pairing in {path}")
    return low_text, high_text


def read_hies_pdf(path: Path, year: int) -> list[dict[str, object]]:
    """Read top-level consumption categories from an official 2022--2024 PDF."""
    low_text, high_text = _find_hies_pdf_pages(path)
    low: dict[int, tuple[float, float, float]] = {}
    high: dict[int, tuple[float, float, float]] = {}

    for line in low_text.splitlines():
        match = _LOW_CATEGORY.match(line)
        if match:
            code = int(match.group(1))
            if 1 <= code <= 13:
                low[code] = tuple(_as_float(x) for x in match.groups()[1:])
    for line in high_text.splitlines():
        match = _HIGH_CATEGORY.match(line)
        if match:
            code_match = re.search(r"\s(\d{1,2})\.", line)
            if code_match:
                code = int(code_match.group(1))
                if 1 <= code <= 13:
                    high[code] = tuple(_as_float(x) for x in match.groups())

    expected = set(range(1, 14 if year >= 2024 else 13))
    if set(low) != expected or set(high) != expected:
        raise ValueError(
            f"HIES category parse mismatch for {year}: "
            f"low={sorted(low)}, high={sorted(high)}, expected={sorted(expected)}"
        )

    rows: list[dict[str, object]] = []
    for number in sorted(expected):
        code = f"F{number:02d}"
        values = (*low[number], *high[number])
        for group, value in zip(HIES_COLUMNS, values):
            rows.append(
                {
                    "year": year,
                    "hies_code": code,
                    "hies_label_en": HIES_LABELS[code],
                    "group": group,
                    "expenditure": value,
                }
            )
    return rows


def read_hies_panel(raw_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for roc_year in range(106, 111):
        rows.extend(
            read_hies_xls(
                raw_dir / f"hies_{roc_year}_table_06.xls", roc_year + 1911
            )
        )
    for roc_year in range(111, 114):
        rows.extend(
            read_hies_pdf(
                raw_dir / f"hies_{roc_year}_report.pdf", roc_year + 1911
            )
        )
    return rows


def _clean_cpi_label(label: str) -> str:
    return label.split("(指數基期", 1)[0].strip()


def read_cpi_basic(path: Path) -> dict[str, dict[str, float]]:
    """Read original-value CPI series and retain official labels as keys."""
    root = ET.parse(path).getroot()
    series: dict[str, dict[str, float]] = {}
    for observation in root.findall("Obs"):
        if observation.findtext("TYPE") != "原始值":
            continue
        value = observation.findtext("Item_VALUE")
        period = observation.findtext("TIME_PERIOD")
        label = observation.findtext("Item")
        if not value or not period or not label:
            continue
        series.setdefault(_clean_cpi_label(label), {})[period] = float(value)
    return series


def select_cpi_top_categories(
    series: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    prefixes = {
        "official": "總指數",
        "CPI01": "一.食物類",
        "CPI02": "二.衣著類",
        "CPI03": "三.居住類",
        "CPI04": "四.交通及通訊類",
        "CPI05": "五.醫藥保健類",
        "CPI06": "六.教養娛樂類",
        "CPI07": "七.雜項類",
    }
    selected: dict[str, dict[str, float]] = {}
    for code, prefix in prefixes.items():
        matches = [label for label in series if label == prefix]
        if len(matches) != 1:
            raise ValueError(f"Expected one CPI series for {prefix}; found {matches}")
        selected[code] = dict(series[matches[0]])
    return selected


def read_cpi_special(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = [row[0] for row in payload["col"]]
    periods = [row[0] for row in payload["row"]]
    data = payload["orgdata"]
    if len(data) != len(labels):
        raise ValueError("CPI special-classification column mismatch")
    return {
        label: {period: float(value) for period, value in zip(periods, values)}
        for label, values in zip(labels, data)
    }
