from collections import Counter
from pathlib import Path

import pytest

from inflation_tw.ingest import HIES_COLUMNS, hies_public_leaf_codes, read_hies_panel


def test_public_hies_structure_has_19_cells_each_year() -> None:
    for year in range(2017, 2025):
        codes = hies_public_leaf_codes(year)
        assert len(codes) == 19
        assert len(set(codes)) == 19


def test_official_hies_panel_has_19_mutually_exclusive_cells() -> None:
    raw_dir = Path("data/raw")
    required = [
        *(raw_dir / f"hies_{year}_table_06.xls" for year in range(106, 111)),
        *(raw_dir / f"hies_{year}_report.pdf" for year in range(111, 114)),
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Official HIES raw files are not present")
    pytest.importorskip("xlrd")
    pytest.importorskip("pypdf")

    rows = read_hies_panel(raw_dir)
    counts = Counter((int(row["year"]), str(row["group"])) for row in rows)
    assert set(counts) == {
        (year, group) for year in range(2017, 2025) for group in HIES_COLUMNS
    }
    assert set(counts.values()) == {19}
    assert len(rows) == 8 * len(HIES_COLUMNS) * 19

    keys = [
        (int(row["year"]), str(row["group"]), str(row["hies_code"]))
        for row in rows
    ]
    assert len(keys) == len(set(keys))
