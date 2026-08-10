import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.concordance import aggregate_hies_weights, read_concordance
from inflation_tw.ingest import hies_public_leaf_codes


def test_concordance_renormalizes_mapped_expenditure() -> None:
    concordance = read_concordance(Path("config/concordance_hies_cpi.csv"))
    rows = [
        {"year": 2018, "group": "general", "hies_code": "F01", "expenditure": 3.0},
        {"year": 2018, "group": "general", "hies_code": "F03", "expenditure": 1.0},
    ]
    weights, excluded_share, total = aggregate_hies_weights(
        rows, concordance, year=2018, group="general"
    )
    assert total == 4.0
    assert excluded_share == 0.0
    assert sum(weights.values()) == 1.0
    assert weights == {"CPI01": 0.75, "CPI02": 0.25}


def test_concordance_exactly_covers_public_hies_union() -> None:
    concordance = read_concordance(Path("config/concordance_hies_cpi.csv"))
    public_union = {
        code for year in range(2017, 2025) for code in hies_public_leaf_codes(year)
    }
    assert set(concordance) == public_union
    assert concordance["F07D"]["cpi_code"] == "CPI07"

# Consolidated coverage: test_cpi_weight_audit.py
from pathlib import Path
import re

import pytest

from inflation_tw.ingest import (
    read_cpi_item_groups,
    read_official_cpi_middle_weights,
    read_official_cpi_top_weights,
    read_official_cpi_weights,
)


def test_official_weight_parsers_expose_raw_published_sums() -> None:
    pytest.importorskip("pypdf")
    raw_dir = Path("data/raw")
    weight_path = raw_dir / "cpi_weights_113.pdf"
    item_path = raw_dir / "cpi_item_groups.json"
    if not weight_path.exists() or not item_path.exists():
        pytest.skip("Official CPI weight sources are not present")

    detailed = read_cpi_item_groups(item_path)
    middle_labels = [label for label in detailed if re.match(r"^\d+\.", label)]
    top_raw = read_official_cpi_top_weights(weight_path, normalize=False)
    middle_raw = read_official_cpi_middle_weights(
        weight_path, middle_labels, normalize=False
    )
    item_raw = read_official_cpi_weights(weight_path, normalize=False)

    assert len(top_raw) == 7
    assert len(middle_raw) == 40
    assert len(item_raw) == 304
    assert sum(top_raw.values()) == pytest.approx(1000.0)
    assert sum(middle_raw.values()) == pytest.approx(1000.0)
    assert sum(item_raw.values()) == pytest.approx(1000.19)

    item_normalized = read_official_cpi_weights(weight_path)
    assert set(item_normalized) == set(item_raw)
    assert sum(item_normalized.values()) == pytest.approx(1.0)

# Consolidated coverage: test_data_availability.py
from scripts.verify_external import availability_audit


def test_data_availability_audit_covers_required_boundary():
    result = availability_audit(write_outputs=False)

    assert result["sources_audited"] == 28
    assert result["jurisdictions_audited"] == 22
    assert result["finest_public_quintile_categories"] == 19
    assert result["microdata_questionnaire_categories"] == 52
    assert result["finer_public_data_found"] is True

# Consolidated coverage: test_hies_ingest.py
from collections import Counter
from pathlib import Path

import pytest

from inflation_tw.ingest import (
    HIES_COLUMNS,
    hies_public_leaf_codes,
    read_hies_imputed_rent_panel,
    read_hies_parent_panel,
    read_hies_panel,
)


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


def test_hies_imputed_rent_is_recovered_from_published_identity() -> None:
    raw_dir = Path("data/raw")
    required = [
        *(raw_dir / f"hies_{year}_table_06.xls" for year in range(106, 111)),
        *(raw_dir / f"hies_{year}_report.pdf" for year in range(111, 114)),
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Official HIES raw files are not present")
    pytest.importorskip("xlrd")
    pytest.importorskip("pypdf")

    rows = read_hies_imputed_rent_panel(raw_dir)
    assert len(rows) == 8 * len(HIES_COLUMNS)
    latest = {
        row["group"]: row for row in rows if int(row["year"]) == 2024
    }
    assert latest["general"]["gross_imputed_rent"] == pytest.approx(149879.0)
    assert latest["q1"]["gross_imputed_rent"] == pytest.approx(79793.0)
    assert latest["q5"]["gross_imputed_rent"] == pytest.approx(236265.0)
    for row in rows:
        assert row["gross_imputed_rent"] == pytest.approx(
            row["current_receipts"]
            - row["income_receipts"]
            + row["net_imputed_rent_income"]
        )


def test_legacy_parent_panel_uses_published_parent_cells() -> None:
    raw_dir = Path("data/raw")
    pytest.importorskip("xlrd")
    pytest.importorskip("pypdf")
    rows = read_hies_parent_panel(raw_dir)
    counts = Counter((int(row["year"]), str(row["group"])) for row in rows)
    assert counts[(2018, "general")] == 12
    assert counts[(2024, "general")] == 13
    assert len(rows) == 7 * len(HIES_COLUMNS) * 12 + len(HIES_COLUMNS) * 13

# Consolidated coverage: test_verify_paper_numbers.py
from scripts.verify_paper_numbers import verify_paper_numbers


def test_paper_numbers_and_table_csvs_are_bijective() -> None:
    summary = verify_paper_numbers()
    assert summary["paper_tables"] == 19
    assert summary["paper_tables"] == summary["table_csvs"]
    assert summary["tagged_table_values"] > 100
    assert summary["tagged_external_values"] > 10
