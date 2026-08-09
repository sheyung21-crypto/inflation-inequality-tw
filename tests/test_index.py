import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.index import (
    fisher_annual_chained,
    laspeyres_annual_chained,
    laspeyres_annual_point_linked,
    laspeyres_fixed_base,
    tornqvist_annual_chained,
    year_over_year,
)


def test_laspeyres_and_yoy() -> None:
    prices = {
        "a": {f"2018M{i:02d}": 100.0 for i in range(1, 13)},
        "b": {f"2018M{i:02d}": 100.0 for i in range(1, 13)},
    }
    for month in range(1, 13):
        prices["a"][f"2019M{month:02d}"] = 110.0
        prices["b"][f"2019M{month:02d}"] = 120.0
    index = laspeyres_fixed_base(
        prices,
        {"a": 0.25, "b": 0.75},
        base_year=2018,
        start="2018M01",
        end="2019M12",
    )
    yoy = year_over_year(index)
    assert yoy["2019M01"] == pytest.approx(17.5)


def test_annual_chained_uses_the_current_calendar_year_weights() -> None:
    prices = {
        "a": {"2018M12": 100.0, "2019M01": 110.0, "2019M02": 121.0},
        "b": {"2018M12": 100.0, "2019M01": 120.0, "2019M02": 120.0},
    }
    index = laspeyres_annual_chained(
        prices,
        {2019: {"a": 0.25, "b": 0.75}},
        start="2018M12",
        end="2019M02",
    )
    assert index["2019M01"] == pytest.approx(117.5)
    assert index["2019M02"] == pytest.approx(117.5 * 1.025)


def test_official_point_link_averages_relatives_to_previous_december() -> None:
    prices = {
        "a": {"2018M12": 80.0, "2019M01": 88.0, "2019M12": 96.0},
        "b": {"2018M12": 120.0, "2019M01": 120.0, "2019M12": 132.0},
    }
    index = laspeyres_annual_point_linked(
        prices,
        {2019: {"a": 0.5, "b": 0.5}},
        start_link_period="2018M12",
        end="2019M01",
    )
    assert index["2019M01"] == pytest.approx(105.0)


def test_fisher_link_is_geometric_mean_of_arithmetic_and_harmonic_links() -> None:
    prices = {
        "a": {"2018M12": 100.0, "2019M01": 110.0},
        "b": {"2018M12": 100.0, "2019M01": 120.0},
    }
    weights = {
        2018: {"a": 0.50, "b": 0.50},
        2019: {"a": 0.25, "b": 0.75},
    }
    index = fisher_annual_chained(
        prices, weights, start="2018M12", end="2019M01"
    )
    laspeyres = 0.50 * 1.1 + 0.50 * 1.2
    paasche = 1.0 / (0.25 / 1.1 + 0.75 / 1.2)
    assert index["2019M01"] == pytest.approx(100.0 * (laspeyres * paasche) ** 0.5)


def test_tornqvist_uses_adjacent_year_average_shares() -> None:
    prices = {
        "a": {"2018M12": 100.0, "2019M01": 110.0},
        "b": {"2018M12": 100.0, "2019M01": 120.0},
    }
    weights = {
        2018: {"a": 0.4, "b": 0.6},
        2019: {"a": 0.2, "b": 0.8},
    }
    index = tornqvist_annual_chained(
        prices, weights, start="2018M12", end="2019M01"
    )
    expected = 100.0 * (1.1 ** 0.3) * (1.2 ** 0.7)
    assert index["2019M01"] == pytest.approx(expected)

# Consolidated coverage: test_decomposition.py
import pytest

from inflation_tw.decomposition import category_gap_contributions


def test_category_contributions_and_residual_close_exactly() -> None:
    prices = {
        "a": {"2018M01": 100.0, "2019M01": 110.0},
        "b": {"2018M01": 100.0, "2019M01": 120.0},
    }
    q1 = {2019: {"a": 0.6, "b": 0.4}}
    q5 = {2019: {"a": 0.4, "b": 0.6}}
    rows = category_gap_contributions(
        prices,
        q1,
        q5,
        {"2019M01": -1.5},
        start="2019M01",
        end="2019M01",
    )
    by_component = {row["component"]: row for row in rows}
    assert by_component["a"]["contribution_pp"] == pytest.approx(2.0)
    assert by_component["b"]["contribution_pp"] == pytest.approx(-4.0)
    assert by_component["TOTAL_CONTRIBUTION"]["contribution_pp"] == pytest.approx(-2.0)
    assert by_component["RESIDUAL"]["contribution_pp"] == pytest.approx(0.5)
    assert (
        by_component["TOTAL_CONTRIBUTION"]["contribution_pp"]
        + by_component["RESIDUAL"]["contribution_pp"]
    ) == pytest.approx(-1.5)
