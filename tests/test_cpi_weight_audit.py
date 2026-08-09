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
