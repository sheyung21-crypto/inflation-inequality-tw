import pytest

from inflation_tw.index import (
    laspeyres_annual_chained,
    laspeyres_annual_point_linked,
    laspeyres_fixed_base,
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
