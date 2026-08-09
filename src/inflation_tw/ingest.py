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
    "F04A": "Rent and residential services",
    "F04B": "Water, electricity, gas and other fuels",
    "F07A": "Purchase of vehicles",
    "F07B": "Operation of personal transport equipment",
    "F07C": "Passenger and goods transport services",
    "F07D": "Insurance of vehicles",
    "F09A": "Package holidays",
    "F09B": "Recreation and culture component 2",
    "F09C": "Recreation and culture component 3",
    "F09D": "Recreation and culture component 4",
}

HIES_PUBLIC_CHILDREN = {
    4: ("F04A", "F04B"),
    7: ("F07A", "F07B", "F07C", "F07D"),
    9: ("F09A", "F09B", "F09C", "F09D"),
}


def hies_public_leaf_codes(year: int) -> tuple[str, ...]:
    """Return the 19 mutually exclusive cells published in HIES Table 6.

    The 2024 COICOP revision moved vehicle insurance out of transport and added
    a thirteenth top-level category.  The union therefore contains 20 codes,
    while every annual cross-section contains exactly 19 published cells.
    """
    transport_children = HIES_PUBLIC_CHILDREN[7]
    if year >= 2024:
        transport_children = transport_children[:-1]
    codes = (
        "F01",
        "F02",
        "F03",
        *HIES_PUBLIC_CHILDREN[4],
        "F05",
        "F06",
        *transport_children,
        "F08",
        *HIES_PUBLIC_CHILDREN[9],
        "F10",
        "F11",
        "F12",
    )
    if year >= 2024:
        codes = (*codes, "F13")
    if len(codes) != 19 or len(set(codes)) != 19:
        raise AssertionError(f"Unexpected public HIES leaf structure for {year}")
    return codes


def _hies_parent_code(code: str) -> str:
    return code[:3] if len(code) == 4 else code


def _validate_hies_leaf_values(
    leaf_values: Mapping[str, tuple[float, ...]],
    parent_values: Mapping[str, tuple[float, ...]],
    consumption_totals: tuple[float, ...],
    *,
    year: int,
    rounding_tolerance: float,
) -> None:
    expected = hies_public_leaf_codes(year)
    if set(leaf_values) != set(expected):
        raise ValueError(
            f"HIES public-cell parse mismatch for {year}: "
            f"parsed={sorted(leaf_values)}, expected={sorted(expected)}"
        )
    if any(len(values) != len(HIES_COLUMNS) for values in leaf_values.values()):
        raise ValueError(f"HIES group-count mismatch for {year}")

    for parent_number, child_codes in HIES_PUBLIC_CHILDREN.items():
        active_children = child_codes
        if year >= 2024 and parent_number == 7:
            active_children = child_codes[:-1]
        parent_code = f"F{parent_number:02d}"
        for column in range(len(HIES_COLUMNS)):
            child_total = sum(leaf_values[code][column] for code in active_children)
            difference = abs(child_total - parent_values[parent_code][column])
            if difference > rounding_tolerance:
                raise ValueError(
                    f"HIES child cells do not recover {parent_code} for {year} "
                    f"{HIES_COLUMNS[column]}: difference={difference}"
                )

    for column, group in enumerate(HIES_COLUMNS):
        leaf_total = sum(values[column] for values in leaf_values.values())
        difference = abs(leaf_total - consumption_totals[column])
        if difference > rounding_tolerance:
            raise ValueError(
                f"HIES public cells do not recover consumption total for "
                f"{year} {group}: difference={difference}"
            )


def _hies_rows_from_values(
    values: Mapping[str, tuple[float, ...]], year: int
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for code in hies_public_leaf_codes(year):
        for group, value in zip(HIES_COLUMNS, values[code]):
            rows.append(
                {
                    "year": year,
                    "hies_code": code,
                    "hies_parent_code": _hies_parent_code(code),
                    "hies_label_en": HIES_LABELS[code],
                    "classification_level": "public_19_cell",
                    "group": group,
                    "expenditure": value,
                }
            )
    return rows


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).replace(",", "").strip())


def read_hies_xls(path: Path, year: int) -> list[dict[str, object]]:
    """Read the 19 mutually exclusive public cells from a 2017--2021 XLS."""
    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("xlrd is required to parse the official XLS files") from exc

    sheet = xlrd.open_workbook(str(path)).sheet_by_index(1)
    leaf_row_by_code = {
        "F01": 10,
        "F02": 11,
        "F03": 12,
        "F04A": 14,
        "F04B": 15,
        "F05": 16,
        "F06": 17,
        "F07A": 19,
        "F07B": 20,
        "F07C": 21,
        "F07D": 22,
        "F08": 23,
        "F09A": 25,
        "F09B": 26,
        "F09C": 27,
        "F09D": 28,
        "F10": 29,
        "F11": 30,
        "F12": 31,
    }
    parent_row_by_code = {"F04": 13, "F07": 18, "F09": 24}

    def read_values(row_index: int) -> tuple[float, ...]:
        return tuple(
            _as_float(sheet.cell_value(row_index, offset))
            for offset in range(1, len(HIES_COLUMNS) + 1)
        )

    leaf_values = {
        code: read_values(row_index) for code, row_index in leaf_row_by_code.items()
    }
    parent_values = {
        code: read_values(row_index) for code, row_index in parent_row_by_code.items()
    }
    consumption_totals = read_values(9)
    _validate_hies_leaf_values(
        leaf_values,
        parent_values,
        consumption_totals,
        year=year,
        rounding_tolerance=1e-4,
    )
    return _hies_rows_from_values(leaf_values, year)


_LOW_CATEGORY = re.compile(
    r"^\s*(\d{1,2})\.[^\n]*?\s([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)
_HIGH_CATEGORY = re.compile(
    r"^\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+\d{1,2}\."
)
_LOW_SUBCATEGORY = re.compile(
    r"^\s*\((\d)\)[^\n]*?\s([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$"
)
_HIGH_SUBCATEGORY = re.compile(
    r"^\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+\s*\((\d)\)"
)
_TRIPLE_VALUES = re.compile(r"([\d,]+)\s+([\d,]+)\s+([\d,]+)")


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
    """Read the 19 mutually exclusive public cells from a 2022--2024 PDF."""
    low_text, high_text = _find_hies_pdf_pages(path)
    low: dict[int, tuple[float, float, float]] = {}
    high: dict[int, tuple[float, float, float]] = {}
    low_children: dict[int, dict[int, tuple[float, float, float]]] = {}
    high_children: dict[int, dict[int, tuple[float, float, float]]] = {}

    current_parent: int | None = None
    for line in low_text.splitlines():
        match = _LOW_CATEGORY.match(line)
        if match:
            code = int(match.group(1))
            if 1 <= code <= 13:
                low[code] = tuple(_as_float(x) for x in match.groups()[1:])
                current_parent = code
                continue
        child_match = _LOW_SUBCATEGORY.match(line)
        if child_match and current_parent in HIES_PUBLIC_CHILDREN:
            child_number = int(child_match.group(1))
            low_children.setdefault(current_parent, {})[child_number] = tuple(
                _as_float(x) for x in child_match.groups()[1:]
            )

    current_parent = None
    for line in high_text.splitlines():
        match = _HIGH_CATEGORY.match(line)
        if match:
            code_match = re.search(r"\s(\d{1,2})\.", line)
            if code_match:
                code = int(code_match.group(1))
                if 1 <= code <= 13:
                    high[code] = tuple(_as_float(x) for x in match.groups())
                    current_parent = code
                    continue
        child_match = _HIGH_SUBCATEGORY.match(line)
        if child_match and current_parent in HIES_PUBLIC_CHILDREN:
            child_number = int(child_match.group(4))
            high_children.setdefault(current_parent, {})[child_number] = tuple(
                _as_float(x) for x in child_match.groups()[:3]
            )

    expected = set(range(1, 14 if year >= 2024 else 13))
    if set(low) != expected or set(high) != expected:
        raise ValueError(
            f"HIES category parse mismatch for {year}: "
            f"low={sorted(low)}, high={sorted(high)}, expected={sorted(expected)}"
        )

    expected_child_counts = {4: 2, 7: 3 if year >= 2024 else 4, 9: 4}
    for parent, count in expected_child_counts.items():
        expected_numbers = set(range(1, count + 1))
        if (
            set(low_children.get(parent, {})) != expected_numbers
            or set(high_children.get(parent, {})) != expected_numbers
        ):
            raise ValueError(
                f"HIES child-cell parse mismatch for {year} parent {parent}: "
                f"low={sorted(low_children.get(parent, {}))}, "
                f"high={sorted(high_children.get(parent, {}))}, "
                f"expected={sorted(expected_numbers)}"
            )

    leaf_values: dict[str, tuple[float, ...]] = {}
    parent_values: dict[str, tuple[float, ...]] = {}
    for number in sorted(expected):
        code = f"F{number:02d}"
        values = (*low[number], *high[number])
        if number in HIES_PUBLIC_CHILDREN:
            parent_values[code] = values
            child_codes = HIES_PUBLIC_CHILDREN[number]
            if year >= 2024 and number == 7:
                child_codes = child_codes[:-1]
            for child_number, child_code in enumerate(child_codes, start=1):
                leaf_values[child_code] = (
                    *low_children[number][child_number],
                    *high_children[number][child_number],
                )
        else:
            leaf_values[code] = values

    low_total_line = next(
        line
        for previous, line in zip(low_text.splitlines(), low_text.splitlines()[1:])
        if "General average" in previous
    )
    low_total_match = _TRIPLE_VALUES.search(low_total_line)
    high_total_line = next(
        line for line in high_text.splitlines() if "Consumption expenditures" in line
    )
    high_total_match = _TRIPLE_VALUES.search(high_total_line)
    if low_total_match is None or high_total_match is None:
        raise ValueError(f"Could not parse HIES consumption totals for {year}")
    consumption_totals = tuple(
        _as_float(value)
        for value in (*low_total_match.groups(), *high_total_match.groups())
    )
    _validate_hies_leaf_values(
        leaf_values,
        parent_values,
        consumption_totals,
        year=year,
        rounding_tolerance=10.0,
    )
    return _hies_rows_from_values(leaf_values, year)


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


def read_hies_parent_panel(raw_dir: Path) -> list[dict[str, object]]:
    """Read the exact published top-level HIES cells for legacy diagnostics.

    The main analysis uses the mutually exclusive public leaf cells.  This
    companion reader preserves the originally recorded 12/13-parent-cell
    diagnostic without replacing published parent values by rounded child sums.
    """
    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("xlrd is required to parse the official XLS files") from exc

    parent_row_indexes = {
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
    for roc_year in range(106, 111):
        year = roc_year + 1911
        sheet = xlrd.open_workbook(
            str(raw_dir / f"hies_{roc_year}_table_06.xls")
        ).sheet_by_index(1)
        for code, row_index in parent_row_indexes.items():
            for offset, group in enumerate(HIES_COLUMNS, start=1):
                rows.append(
                    {
                        "year": year,
                        "hies_code": code,
                        "group": group,
                        "expenditure": _as_float(sheet.cell_value(row_index, offset)),
                    }
                )
    for roc_year in range(111, 114):
        year = roc_year + 1911
        low_text, high_text = _find_hies_pdf_pages(
            raw_dir / f"hies_{roc_year}_report.pdf"
        )
        low: dict[int, tuple[float, float, float]] = {}
        high: dict[int, tuple[float, float, float]] = {}
        for line in low_text.splitlines():
            match = _LOW_CATEGORY.match(line)
            if match:
                number = int(match.group(1))
                if 1 <= number <= (13 if year >= 2024 else 12):
                    low[number] = tuple(_as_float(value) for value in match.groups()[1:])
        for line in high_text.splitlines():
            match = _HIGH_CATEGORY.match(line)
            if match:
                code_match = re.search(r"\s(\d{1,2})\.", line)
                if code_match:
                    number = int(code_match.group(1))
                    if 1 <= number <= (13 if year >= 2024 else 12):
                        high[number] = tuple(_as_float(value) for value in match.groups())
        expected = set(range(1, 14 if year >= 2024 else 13))
        if set(low) != expected or set(high) != expected:
            raise ValueError(f"HIES parent-cell parse mismatch for {year}")
        for number in sorted(expected):
            code = f"F{number:02d}"
            for group, value in zip(HIES_COLUMNS, (*low[number], *high[number])):
                rows.append(
                    {
                        "year": year,
                        "hies_code": code,
                        "group": group,
                        "expenditure": value,
                    }
                )
    expected_rows = 7 * len(HIES_COLUMNS) * 12 + len(HIES_COLUMNS) * 13
    if len(rows) != expected_rows:
        raise AssertionError(
            f"Unexpected HIES parent-panel length: {len(rows)} != {expected_rows}"
        )
    return rows


def _hies_imputed_rows_from_values(
    *,
    year: int,
    income_receipts: tuple[float, ...],
    net_imputed_rent_income: tuple[float, ...],
    current_receipts: tuple[float, ...],
) -> list[dict[str, object]]:
    """Recover published gross owner-occupier imputed rent (questionnaire 1042).

    HIES reports net imputed-rent income in the income block and gross current
    receipts at the end of Table 6.  Under the report's accounting identity,
    gross imputed rent equals current receipts less income receipts plus net
    imputed-rent income.  This is the amount included in consumption under
    rent and residential services.
    """
    if not (
        len(income_receipts)
        == len(net_imputed_rent_income)
        == len(current_receipts)
        == len(HIES_COLUMNS)
    ):
        raise ValueError(f"HIES imputed-rent group-count mismatch for {year}")
    rows: list[dict[str, object]] = []
    for group, income, net_rent, current in zip(
        HIES_COLUMNS,
        income_receipts,
        net_imputed_rent_income,
        current_receipts,
    ):
        gross_rent = float(current) - float(income) + float(net_rent)
        if gross_rent <= 0:
            raise ValueError(f"Nonpositive gross imputed rent for {year} {group}")
        rows.append(
            {
                "year": year,
                "group": group,
                "income_receipts": float(income),
                "net_imputed_rent_income": float(net_rent),
                "current_receipts": float(current),
                "gross_imputed_rent": gross_rent,
            }
        )
    return rows


def _read_hies_imputed_rent_xls(path: Path, year: int) -> list[dict[str, object]]:
    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("xlrd is required to parse the official XLS files") from exc

    workbook = xlrd.open_workbook(str(path))
    income_sheet = workbook.sheet_by_index(0)
    consumption_sheet = workbook.sheet_by_index(1)

    def values(sheet: object, row_index: int) -> tuple[float, ...]:
        return tuple(
            _as_float(sheet.cell_value(row_index, column))
            for column in range(1, len(HIES_COLUMNS) + 1)
        )

    return _hies_imputed_rows_from_values(
        year=year,
        income_receipts=values(income_sheet, 14),
        net_imputed_rent_income=values(income_sheet, 21),
        current_receipts=values(consumption_sheet, 35),
    )


def _triplet_for_label(text: str, labels: tuple[str, ...]) -> tuple[float, ...]:
    for label in labels:
        for line in text.splitlines():
            if label in line:
                match = _TRIPLE_VALUES.search(line)
                if match is not None:
                    return tuple(_as_float(value) for value in match.groups())
    raise ValueError(f"Could not find HIES Table 6 labels: {labels}")


def _read_hies_imputed_rent_pdf(path: Path, year: int) -> list[dict[str, object]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    consumption_low, consumption_high = _find_hies_pdf_pages(path)
    consumption_low_index = next(
        (
            index
            for index, page in enumerate(reader.pages)
            if (page.extract_text() or "") == consumption_low
        ),
        None,
    )
    if consumption_low_index is None or consumption_low_index < 2:
        raise ValueError(f"Could not locate HIES Table 6 income pages in {path}")

    income_low = reader.pages[consumption_low_index - 2].extract_text() or ""
    income_high = reader.pages[consumption_low_index - 1].extract_text() or ""
    income_receipts = (
        *_triplet_for_label(
            income_low,
            ("所得收入總計(平均數)", "所得收入總計"),
        ),
        *_triplet_for_label(
            income_high,
            ("Total receipts(mean)", "Total receipts"),
        ),
    )
    net_imputed = (
        *_triplet_for_label(income_low, ("自用住宅設算租金收入",)),
        *_triplet_for_label(income_high, ("Imputed rent income",)),
    )
    current_receipts = (
        *_triplet_for_label(consumption_low, ("所得總額",)),
        *_triplet_for_label(consumption_high, ("Current receipts",)),
    )
    return _hies_imputed_rows_from_values(
        year=year,
        income_receipts=income_receipts,
        net_imputed_rent_income=net_imputed,
        current_receipts=current_receipts,
    )


def read_hies_imputed_rent_panel(raw_dir: Path) -> list[dict[str, object]]:
    """Read exact public gross imputed-rent amounts for 2017--2024."""
    rows: list[dict[str, object]] = []
    for roc_year in range(106, 111):
        rows.extend(
            _read_hies_imputed_rent_xls(
                raw_dir / f"hies_{roc_year}_table_06.xls", roc_year + 1911
            )
        )
    for roc_year in range(111, 114):
        rows.extend(
            _read_hies_imputed_rent_pdf(
                raw_dir / f"hies_{roc_year}_report.pdf", roc_year + 1911
            )
        )

    expenditure = {
        (int(row["year"]), str(row["group"])): float(row["expenditure"])
        for row in read_hies_panel(raw_dir)
        if row["hies_code"] == "F04A"
    }
    if len(rows) != 8 * len(HIES_COLUMNS):
        raise AssertionError("Unexpected HIES imputed-rent panel length")
    for row in rows:
        key = (int(row["year"]), str(row["group"]))
        if float(row["gross_imputed_rent"]) > expenditure[key] + 1e-6:
            raise AssertionError(
                f"Gross imputed rent exceeds rent and residential services for {key}"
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


def read_cpi_basic_yoy(path: Path) -> dict[str, dict[str, float]]:
    """Read the official year-over-year rate rows as published."""
    root = ET.parse(path).getroot()
    series: dict[str, dict[str, float]] = {}
    for observation in root.findall("Obs"):
        if observation.findtext("TYPE") != "年增率(%)":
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


_ROC_MONTH = re.compile(r"^(\d+)年(\d+)月$")
_CPI_ITEM_LABEL = re.compile(r"^(\d{1,3})\s+(.+)$")
_WEIGHTED_ITEM = re.compile(
    r"^\s*((?:246|247|248)|(?:\d{1,3}(?![\d.])))\s*(.*?)\s+"
    r"([0-9,]+\.\d+)\s+(ND|D|SD|S)\s+(月|季|年|其他)\s*$"
)


def read_cpi_item_groups(path: Path) -> dict[str, dict[str, float]]:
    """Read the official 368-item-group JSON export.

    Keys retain the official labels.  The JSON is column-major: each element
    of ``orgdata`` corresponds to one label in ``col`` and contains all months
    in ``row``.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = [str(row[0]).strip() for row in payload["col"]]
    periods: list[str] = []
    for row in payload["row"]:
        match = _ROC_MONTH.match(str(row[0]).strip())
        if not match:
            raise ValueError(f"Unexpected CPI item-group period: {row[0]!r}")
        periods.append(
            f"{int(match.group(1)) + 1911}M{int(match.group(2)):02d}"
        )
    data = payload["orgdata"]
    if len(labels) != len(data):
        raise ValueError("CPI item-group column mismatch")
    output: dict[str, dict[str, float]] = {}
    for label, values in zip(labels, data):
        if len(values) != len(periods):
            raise ValueError(f"CPI item-group row mismatch for {label}")
        if any(value in (None, "") for value in values):
            raise ValueError(f"Missing CPI item-group value for {label}")
        output[label] = {
            period: float(value) for period, value in zip(periods, values)
        }
    return output


def select_cpi_gate_series(
    series: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Select deterministic codes used by the official-weight gate."""
    output = {"official": dict(series["總指數"])}
    item_count = 0
    for label, values in series.items():
        match = _CPI_ITEM_LABEL.match(label)
        if match:
            output[f"I{int(match.group(1)):03d}"] = dict(values)
            item_count += 1
    if item_count != 368:
        raise ValueError(f"Expected 368 CPI item groups; found {item_count}")
    aggregate_labels = {
        "VEGETABLES": "7.蔬菜",
        "FRUIT": "9.水果",
        "MOTOR_FUEL": "2.油料費",
    }
    for code, label in aggregate_labels.items():
        if label not in series:
            raise ValueError(f"Missing CPI aggregate series: {label}")
        output[code] = dict(series[label])
    return output


def _parse_weighted_items(text: str) -> dict[int, tuple[str, float]]:
    """Parse item labels and weights, including PDF rows split over lines."""
    lines = [line.strip() for line in text.splitlines()]
    output: dict[int, tuple[str, float]] = {}
    for index, line in enumerate(lines):
        if not re.match(r"^(?:(?:246|247|248)|(?:\d{1,3}(?![\d.])))", line):
            continue
        joined = line
        match = _WEIGHTED_ITEM.match(joined)
        lookahead = index + 1
        while match is None and lookahead < min(index + 4, len(lines)):
            continuation = lines[lookahead]
            if re.match(
                r"^(?:(?:246|247|248)|(?:\d{1,3}(?![\d.])))",
                continuation,
            ):
                break
            if re.match(
                r"^(?:[一二三四五六七]\.|\(\d+\)|\d+\.(?!\d))",
                continuation,
            ):
                break
            joined = f"{joined} {continuation}"
            match = _WEIGHTED_ITEM.match(joined)
            lookahead += 1
        if match is None:
            continue
        number = int(match.group(1))
        label = match.group(2).strip()
        weight = float(match.group(3).replace(",", ""))
        if number in output:
            raise ValueError(f"Duplicate CPI item weight for {number}")
        output[number] = (label, weight)
    return output


def read_official_cpi_weights(
    path: Path, *, normalize: bool = True
) -> dict[str, float]:
    """Read published item-group weights and normalize rounding residuals.

    Under the 110-base system, vegetable, fresh-fruit, and gasoline weights
    vary monthly and the PDF intentionally leaves their component rows blank.
    In those cases the corresponding published aggregate weight and aggregate
    index are used.  This is the finest common published weight/index level.
    """
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    parsed = _parse_weighted_items(text)
    weights = {f"I{number:03d}": value for number, (_, value) in parsed.items()}

    seasonal_groups = {
        "VEGETABLES": ("7.蔬菜", set(range(47, 89))),
        "FRUIT": ("9.水果", set(range(95, 119))),
        "MOTOR_FUEL": ("2.油料費", {246, 247, 248, 249}),
    }
    parsed_numbers = set(parsed)
    for code, (label, members) in seasonal_groups.items():
        missing = members - parsed_numbers
        if not missing:
            continue
        if code == "MOTOR_FUEL" and missing == {246, 247, 248}:
            weights.pop("I249", None)
        elif missing != members:
            raise ValueError(
                f"Partial unpublished weights for {label}: {sorted(missing)}"
            )
        matches = re.findall(
            rf"^{re.escape(label)}\s+([0-9,]+\.\d+)", text, flags=re.MULTILINE
        )
        if not matches:
            raise ValueError(f"Missing aggregate CPI weight for {label}")
        weights[code] = float(matches[0].replace(",", ""))

    if len(parsed) not in {368, 302}:
        raise ValueError(f"Unexpected published CPI item-weight count: {len(parsed)}")
    total = sum(weights.values())
    if not 998.0 <= total <= 1002.0:
        raise ValueError(f"Published CPI weights sum to {total}, not approximately 1000")
    if not normalize:
        return dict(sorted(weights.items()))
    return {key: value / total for key, value in sorted(weights.items())}


def read_official_cpi_top_weights(
    path: Path, *, normalize: bool = True
) -> dict[str, float]:
    """Read the seven published CPI major-group weights from a weight PDF."""
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    labels = {
        "CPI01": "食物類",
        "CPI02": "衣著類",
        "CPI03": "居住類",
        "CPI04": "交通及通訊類",
        "CPI05": "醫藥保健類",
        "CPI06": "教養娛樂類",
        "CPI07": "雜項類",
    }
    output: dict[str, float] = {}
    for code, label in labels.items():
        matches = re.findall(
            rf"^[一二三四五六七]\.\s*{re.escape(label)}\s+([0-9,]+\.\d+)",
            text,
            flags=re.MULTILINE,
        )
        if not matches:
            raise ValueError(f"Missing official top-level weight for {label}")
        output[code] = float(matches[0].replace(",", ""))
    total = sum(output.values())
    if not 999.5 <= total <= 1000.5:
        raise ValueError(f"Official major-group weights sum to {total}")
    if not normalize:
        return dict(sorted(output.items()))
    return {code: value / total for code, value in sorted(output.items())}


def read_prior_base_cpi_top_weights(path: Path) -> dict[str, float]:
    """Read the seven 100-base weights from the official 105/100 comparison.

    The comparison table prints the 105-base weight first and the 100-base
    weight second.  These prior-base weights are used only to diagnose the
    2017/2018 base-transition months; they are not substituted into the
    definition-aligned Gate A comparison.
    """
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    labels = {
        "CPI01": "一.食物類",
        "CPI02": "二.衣著類",
        "CPI03": "三.居住類",
        "CPI04": "四.交通及通訊類",
        "CPI05": "五.醫藥保健類",
        "CPI06": "六.教養娛樂類",
        "CPI07": "七.雜項類",
    }
    output: dict[str, float] = {}
    for code, label in labels.items():
        matches = re.findall(
            rf"^{re.escape(label)}\s+([0-9,]+\.\d+)\s+([0-9,]+\.\d+)",
            text,
            flags=re.MULTILINE,
        )
        if not matches:
            raise ValueError(f"Missing prior-base top-level weight for {label}")
        output[code] = float(matches[-1][1].replace(",", ""))
    total = sum(output.values())
    if not 999.5 <= total <= 1000.5:
        raise ValueError(f"Prior-base major-group weights sum to {total}")
    return {code: value / total for code, value in sorted(output.items())}


def read_official_cpi_middle_weights(
    path: Path,
    classification_labels: Iterable[str],
    *,
    normalize: bool = True,
) -> dict[str, float]:
    """Read the 40 official middle-group weights using CPI-series labels."""
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    labels = [label for label in classification_labels if re.match(r"^\d+\.", label)]
    if len(labels) != 40:
        raise ValueError(f"Expected 40 middle-group labels; found {len(labels)}")
    aliases = {"4.個人照顧服務費": "4.個人服務"}
    output: dict[str, float] = {}
    for label in labels:
        candidates = [label]
        if "105年基期" in text and label in aliases:
            candidates.insert(0, aliases[label])
        matches: list[str] = []
        for candidate in candidates:
            number, name = candidate.split(".", 1)
            matches = re.findall(
                rf"^{re.escape(number)}\.\s*{re.escape(name)}\s+([0-9,]+\.\d+)",
                text,
                flags=re.MULTILINE,
            )
            if matches:
                break
        if not matches:
            raise ValueError(f"Missing official middle-group weight for {label}")
        output[label] = float(matches[0].replace(",", ""))
    total = sum(output.values())
    if not 999.0 <= total <= 1001.0:
        raise ValueError(f"Official middle-group weights sum to {total}")
    if not normalize:
        return dict(sorted(output.items()))
    return {label: value / total for label, value in sorted(output.items())}


def read_official_cpi_monthly_weights(
    path: Path, calculation_year: int
) -> dict[str, dict[str, float]]:
    """Read the month-specific official weights used by the 110-base CPI.

    The main table supplies fixed annual weights.  Its two appendix tables
    replace the 42 vegetable and 24 fresh-fruit item weights month by month.
    """
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    parsed = _parse_weighted_items(text)
    if len(parsed) == 368:
        annual = read_official_cpi_weights(path)
        return {
            f"{calculation_year}M{month:02d}": dict(annual)
            for month in range(1, 13)
        }
    if len(parsed) != 302:
        raise ValueError(f"Unexpected monthly-weight item count: {len(parsed)}")

    row_pattern = re.compile(
        r"^(.+?)\s+"
        + r"\s+".join([r"([0-9,]+\.\d+)"] * 12)
        + r"\s*$"
    )
    appendix_rows: list[tuple[str, list[float]]] = []
    for line in text.splitlines():
        match = row_pattern.match(line.strip())
        if match:
            appendix_rows.append(
                (
                    match.group(1).strip(),
                    [float(value.replace(",", "")) for value in match.groups()[1:]],
                )
            )

    vegetable_headers = {"蔬菜", "根菜", "莖菜", "葉菜", "果菜及其他"}
    fruit_headers = {"水果"}
    vegetable_rows = [
        values
        for label, values in appendix_rows
        if label not in vegetable_headers | fruit_headers
    ][:42]
    fruit_start = next(
        (index for index, (label, _) in enumerate(appendix_rows) if label == "水果"),
        None,
    )
    if fruit_start is None:
        raise ValueError("Missing fresh-fruit monthly weight appendix")
    fruit_rows = [
        values
        for label, values in appendix_rows[fruit_start + 1 :]
        if label not in fruit_headers
    ][:24]
    if len(vegetable_rows) != 42 or len(fruit_rows) != 24:
        raise ValueError(
            "Monthly vegetable/fruit weight parse mismatch: "
            f"{len(vegetable_rows)} vegetables, {len(fruit_rows)} fruits"
        )

    fixed = {
        f"I{number:03d}": value
        for number, (_, value) in parsed.items()
        if number not in set(range(47, 89)) | set(range(95, 119))
    }
    output: dict[str, dict[str, float]] = {}
    for month in range(1, 13):
        weights = dict(fixed)
        weights.update(
            {
                f"I{number:03d}": vegetable_rows[number - 47][month - 1]
                for number in range(47, 89)
            }
        )
        weights.update(
            {
                f"I{number:03d}": fruit_rows[number - 95][month - 1]
                for number in range(95, 119)
            }
        )
        total = sum(weights.values())
        if not 998.0 <= total <= 1002.0:
            raise ValueError(
                f"Published CPI weights for month {month} sum to {total}"
            )
        output[f"{calculation_year}M{month:02d}"] = {
            key: value / total for key, value in sorted(weights.items())
        }
    return output
