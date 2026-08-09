import pytest

from inflation_tw.index import laspeyres_index, year_over_year


def test_laspeyres_and_yoy() -> None:
    prices = {
        "a": {f"2018M{i:02d}": 100.0 for i in range(1, 13)},
        "b": {f"2018M{i:02d}": 100.0 for i in range(1, 13)},
    }
    for month in range(1, 13):
        prices["a"][f"2019M{month:02d}"] = 110.0
        prices["b"][f"2019M{month:02d}"] = 120.0
    index = laspeyres_index(
        prices,
        {"a": 0.25, "b": 0.75},
        base_year=2018,
        start="2018M01",
        end="2019M12",
    )
    yoy = year_over_year(index)
    assert yoy["2019M01"] == pytest.approx(17.5)
