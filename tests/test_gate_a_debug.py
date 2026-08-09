import csv
from pathlib import Path


def _debug_rows() -> list[dict[str, str]]:
    with Path("results/gate_a_debug_hypotheses.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        return list(csv.DictReader(handle))


def test_same_year_weight_mapping_has_lowest_common_window_rmse() -> None:
    rows = [
        row
        for row in _debug_rows()
        if row["hypothesis_id"] == "H2_WEIGHT_YEAR_OFF_BY_ONE"
    ]
    assert {int(row["weight_year_shift"]) for row in rows} == {-1, 0, 1}
    best = min(rows, key=lambda row: float(row["rmse_pp"]))
    assert int(best["weight_year_shift"]) == 0
    assert best["status"] == "retained"


def test_base_transition_has_no_significant_level_or_slope_break() -> None:
    rows = [
        row
        for row in _debug_rows()
        if row["hypothesis_id"] == "H4_BASE_TRANSITION_SEAM"
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["base_transition_period"] == "2023-01"
    assert float(row["segmented_level_shift_p_value_hac12"]) >= 0.05
    assert float(row["segmented_slope_change_p_value_hac12"]) >= 0.05
    assert row["status"] == "excluded"


def test_official_lower_aggregation_layers_are_encapsulated() -> None:
    rows = [
        row
        for row in _debug_rows()
        if row["hypothesis_id"] == "H5_REGION_OUTLET_AGGREGATION_ORDER"
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["official_method_source"] == "S6_CPI_METHOD pages 3-4"
    assert row["nonlinear_lower_layers_encapsulated"] == "true"
    assert row["outer_item_aggregation_linear"] == "true"
    assert row["status"] == "excluded"
