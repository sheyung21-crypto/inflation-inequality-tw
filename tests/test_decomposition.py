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
