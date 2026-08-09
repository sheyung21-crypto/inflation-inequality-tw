#!/usr/bin/env python3
"""Verify every tagged paper number and the paper-table/CSV bijection."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
MAIN_TEX = ROOT / "paper" / "main.tex"
TABLE_DIR = ROOT / "results" / "tables"
RESULT_PATTERN = re.compile(
    r"\\result\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}"
)
EXTERNAL_PATTERN = re.compile(
    r"\\externalresult\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}"
)
TABLE_LABEL_PATTERN = re.compile(r"\\label\{tab:(\d{2})\}")
PRECISE_UNTAGGED_PATTERN = re.compile(r"(?<![\w.])-?\d+\.\d{4,}(?![\w.])")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_query(query: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for condition in query.split(";"):
        if "=" not in condition:
            raise AssertionError(f"Malformed paper query: {query}")
        key, value = condition.split("=", 1)
        if not key or key in fields:
            raise AssertionError(f"Malformed or duplicate query key: {query}")
        fields[key] = value
    return fields


def _matching_row(
    path: Path,
    query: str,
    cache: dict[Path, list[dict[str, str]]],
) -> dict[str, str]:
    rows = cache.setdefault(path, _read_csv(path))
    conditions = _parse_query(query)
    matches = [
        row
        for row in rows
        if all(key in row and row[key] == value for key, value in conditions.items())
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"Paper query must match exactly one row: {path.name} {query!r}; "
            f"matched {len(matches)}"
        )
    return matches[0]


def _assert_value_matches(expected: str, actual: str, context: str) -> None:
    try:
        expected_decimal = Decimal(expected)
        actual_decimal = Decimal(actual)
    except InvalidOperation:
        if expected != actual:
            raise AssertionError(f"Paper value mismatch for {context}: {expected!r} != {actual!r}")
        return
    if expected_decimal != actual_decimal:
        raise AssertionError(f"Paper value mismatch for {context}: {expected} != {actual}")


def verify_paper_numbers() -> dict[str, int]:
    """Raise on any table-number or empirical-value mismatch."""
    text = MAIN_TEX.read_text(encoding="utf-8")
    if "\u2010" in text or "\u2011" in text:
        raise AssertionError("Paper source contains forbidden U+2010 or U+2011 characters")

    csv_by_id: dict[str, Path] = {}
    for path in sorted(TABLE_DIR.glob("table_*.csv")):
        match = re.fullmatch(r"table_(\d{2})_.+\.csv", path.name)
        if match is None:
            raise AssertionError(f"Unnumbered or malformed paper table CSV: {path.name}")
        table_id = match.group(1)
        if table_id in csv_by_id:
            raise AssertionError(f"More than one CSV corresponds to paper table {table_id}")
        csv_by_id[table_id] = path

    labels = TABLE_LABEL_PATTERN.findall(text)
    label_counts = Counter(labels)
    duplicates = sorted(table_id for table_id, count in label_counts.items() if count != 1)
    if duplicates:
        raise AssertionError(f"Paper table labels must occur exactly once: {duplicates}")
    if set(labels) != set(csv_by_id):
        missing_in_paper = sorted(set(csv_by_id) - set(labels))
        missing_csv = sorted(set(labels) - set(csv_by_id))
        raise AssertionError(
            "Paper/CSV table bijection failed: "
            f"CSV without paper table={missing_in_paper}; paper table without CSV={missing_csv}"
        )
    table_environment_count = len(re.findall(r"\\begin\{table\}", text))
    if table_environment_count != len(labels):
        raise AssertionError(
            f"Paper has {table_environment_count} table environments but {len(labels)} labels"
        )

    cache: dict[Path, list[dict[str, str]]] = {}
    tagged_count = 0
    for table_id, query, column, paper_value in RESULT_PATTERN.findall(text):
        if table_id not in csv_by_id:
            raise AssertionError(f"Tagged paper number refers to missing table {table_id}")
        path = csv_by_id[table_id]
        row = _matching_row(path, query, cache)
        if column not in row:
            raise AssertionError(f"Paper column {column!r} is absent from {path.name}")
        _assert_value_matches(
            paper_value,
            row[column],
            f"{path.name} query={query!r} column={column!r}",
        )
        tagged_count += 1

    external_count = 0
    for filename, query, column, paper_value in EXTERNAL_PATTERN.findall(text):
        if Path(filename).name != filename or not filename.endswith(".csv"):
            raise AssertionError(f"Unsafe external paper result path: {filename}")
        path = ROOT / "results" / filename
        if not path.is_file():
            raise AssertionError(f"External paper result is missing: {path}")
        row = _matching_row(path, query, cache)
        if column not in row:
            raise AssertionError(f"Paper column {column!r} is absent from {path.name}")
        _assert_value_matches(
            paper_value,
            row[column],
            f"{path.name} query={query!r} column={column!r}",
        )
        external_count += 1

    stripped = RESULT_PATTERN.sub("", text)
    stripped = EXTERNAL_PATTERN.sub("", stripped)
    stripped = re.sub(r"\\url\{[^{}]*\}", "", stripped)
    stripped = re.sub(r"(?m)^\s*%.*$", "", stripped)
    precise_untagged = PRECISE_UNTAGGED_PATTERN.findall(stripped)
    if precise_untagged:
        raise AssertionError(
            "Precise empirical-looking values must use a verification tag: "
            + ", ".join(sorted(set(precise_untagged)))
        )
    if tagged_count == 0 or external_count == 0:
        raise AssertionError("Paper must contain both table and external-result verification tags")

    return {
        "paper_tables": len(labels),
        "table_csvs": len(csv_by_id),
        "tagged_table_values": tagged_count,
        "tagged_external_values": external_count,
    }


def _font_unicode_counts(reader: PdfReader) -> tuple[int, int]:
    type0_fonts: set[tuple[int, int] | str] = set()
    type0_with_tounicode: set[tuple[int, int] | str] = set()
    for page in reader.pages:
        resources = page.get("/Resources")
        if resources is None:
            continue
        fonts = resources.get_object().get("/Font")
        if fonts is None:
            continue
        for name, reference in fonts.get_object().items():
            font = reference.get_object()
            if font.get("/Subtype") != "/Type0":
                continue
            identifier = getattr(reference, "idnum", None)
            generation = getattr(reference, "generation", None)
            key: tuple[int, int] | str
            if identifier is None:
                key = str(name)
            else:
                key = (int(identifier), int(generation or 0))
            type0_fonts.add(key)
            if "/ToUnicode" in font:
                type0_with_tounicode.add(key)
    return len(type0_fonts), len(type0_with_tounicode)


def verify_paper_pdf(pdf_path: Path, log_path: Path) -> dict[str, int]:
    """Check the compiled PDF after paper/fixtounicode.py has run."""
    log = log_path.read_text(encoding="utf-8", errors="replace")
    missing_glyphs = len(re.findall(r"Missing character", log))
    overfull_boxes = len(re.findall(r"Overfull \\[hv]box", log))
    tex_errors = len(re.findall(r"(?m)^! ", log))
    if missing_glyphs or overfull_boxes or tex_errors:
        raise AssertionError(
            "Paper compile QA failed: "
            f"missing_glyphs={missing_glyphs}, "
            f"overfull_boxes={overfull_boxes}, tex_errors={tex_errors}"
        )

    reader = PdfReader(str(pdf_path))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    if "\ufffd" in extracted or "\u2010" in extracted or "\u2011" in extracted:
        raise AssertionError("PDF extracted text contains replacement or forbidden hyphen characters")
    required_text = ("臺灣所得分位通膨差異", "Gate A", "參考文獻", "楊世永")
    missing_text = [value for value in required_text if value not in extracted]
    if missing_text:
        raise AssertionError(f"PDF copy/paste text check failed: {missing_text}")
    type0_fonts, type0_with_tounicode = _font_unicode_counts(reader)
    if type0_fonts == 0 or type0_with_tounicode != type0_fonts:
        raise AssertionError(
            "Embedded Type0 fonts do not all have ToUnicode maps: "
            f"{type0_with_tounicode}/{type0_fonts}"
        )
    return {
        "pages": len(reader.pages),
        "missing_glyphs": missing_glyphs,
        "overfull_boxes": overfull_boxes,
        "tex_errors": tex_errors,
        "type0_fonts": type0_fonts,
        "type0_with_tounicode": type0_with_tounicode,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    summary = verify_paper_numbers()
    print(
        "Paper-number verification passed: "
        f"{summary['paper_tables']} paper tables <-> {summary['table_csvs']} CSVs; "
        f"{summary['tagged_table_values']} table values and "
        f"{summary['tagged_external_values']} external values recomputed."
    )
    if args.pdf is not None:
        if args.log is None:
            parser.error("--log is required with --pdf")
        pdf_summary = verify_paper_pdf(args.pdf.resolve(), args.log.resolve())
        print(
            "Paper PDF QA passed: "
            f"pages={pdf_summary['pages']}, "
            f"missing_glyphs={pdf_summary['missing_glyphs']}, "
            f"overfull_boxes={pdf_summary['overfull_boxes']}, "
            f"tex_errors={pdf_summary['tex_errors']}, "
            f"ToUnicode={pdf_summary['type0_with_tounicode']}/"
            f"{pdf_summary['type0_fonts']}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
