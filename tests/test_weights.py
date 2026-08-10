import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.weights import (
    compare_hies_official_top_weights,
    normalize,
    refined_2018_weights,
)


def test_normalize_sums_to_one() -> None:
    weights = normalize({"a": 2.0, "b": 3.0})
    assert sum(weights.values()) == pytest.approx(1.0)


def test_refined_weights_preserve_total() -> None:
    expenditure = {
        "F01": 1.0,
        "F02": 1.0,
        "F03": 1.0,
        "F04A": 1.0,
        "F04B": 1.0,
        "F05": 1.0,
        "F06": 1.0,
        "F07A": 1.0,
        "F07B": 1.0,
        "F07C": 1.0,
        "F07D": 1.0,
        "F08": 1.0,
        "F09A": 1.0,
        "F09B": 1.0,
        "F09C": 1.0,
        "F09D": 1.0,
        "F10": 1.0,
        "F11": 1.0,
        "F12": 1.0,
    }
    weights = refined_2018_weights(expenditure)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert set(weights) == {f"CPI{i:02d}" for i in range(1, 8)}


def test_hies_official_weight_comparison_uses_symmetric_review_thresholds() -> None:
    hies = {f"CPI{i:02d}": 1.0 / 7.0 for i in range(1, 8)}
    official = {
        "CPI01": 0.06,
        "CPI02": 0.14,
        "CPI03": 0.16,
        "CPI04": 0.16,
        "CPI05": 0.16,
        "CPI06": 0.16,
        "CPI07": 0.16,
    }
    rows = compare_hies_official_top_weights(
        hies,
        official,
        year=2024,
        mapped_coverage_share=1.0,
        unmatched_items="none",
    )
    assert len(rows) == 7
    first = rows[0]
    assert first["cpi_code"] == "CPI01"
    assert float(first["symmetric_multiple"]) > 2.0
    assert first["symmetric_multiple_gt_2"] == "true"
    assert first["review_trigger"] == "true"
    assert all(float(row["unmatched_expenditure_share"]) == 0.0 for row in rows)

# Consolidated coverage: test_gate_a_debug.py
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

# Consolidated coverage: test_gate_b.py
import pytest

from scripts.verify_external import gate_b


def test_gate_b_preserves_baseline_and_closes_decomposition() -> None:
    result = gate_b(write_outputs=False)
    assert result["max_absolute_difference_pp"] == pytest.approx(
        0.4377728259, abs=5e-11
    )
    assert result["public_19_cell_max_absolute_difference_pp"] == pytest.approx(
        0.4406934294, abs=5e-11
    )
    assert result["decomposition_complete"] is True
    assert result["residual_share_pass"] is True
    assert result["residual_share"] < 0.30
    assert result["evaluation_period"] == "2020-02"
    assert result["gross_imputed_rent"] > 0

# Consolidated coverage: test_level_invariance.py
import csv
from pathlib import Path


def _read_rows(path: str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_level_invariance_is_below_preregistered_threshold() -> None:
    rows = _read_rows("results/tables/table_04_level_invariance.csv")
    overall = [row for row in rows if row["comparison"] == "OVERALL_MAX_PAIRWISE"]
    assert len(overall) == 1
    assert float(overall[0]["relative_rms_difference"]) < 0.20
    assert overall[0]["pass"] == "true"
    pairwise = [row for row in rows if row["comparison"] != "OVERALL_MAX_PAIRWISE"]
    assert len(pairwise) == 3
    assert all(row["pass"] == "true" for row in pairwise)


def test_invariance_weights_sum_and_recover_hies_parents() -> None:
    rows = _read_rows("results/quintile_level_weight_audit.csv")
    assert len(rows) == 12
    assert all(float(row["weight_sum"]) == 1.0 for row in rows)
    assert all(
        float(row["max_parent_recovery_abs_difference"]) <= 1e-12 for row in rows
    )
    assert {int(row["component_count"]) for row in rows} == {7, 40, 304}

# Consolidated coverage: test_quintile_indices.py
import pytest

from scripts.reproduce_all import quintile_index_analysis


def test_quintile_indices_have_complete_months_and_unit_weights() -> None:
    result = quintile_index_analysis(write_outputs=False)
    assert result["months"] == 84
    assert result["weight_checks_pass"] is True
    assert len(result["weight_rows"]) == 8 * 6
    for row in result["weight_rows"]:
        assert float(row["weight_sum"]) == pytest.approx(1.0, abs=1e-12)
        assert float(row["excluded_share"]) == 0.0
        assert row["pass"] == "true"
    for group in ("general", "q1", "q2", "q3", "q4", "q5"):
        yoy = result["indices"][group]["annual_chained_yoy"]
        periods = [period for period in yoy if "2018M01" <= period <= "2024M12"]
        assert len(periods) == 84
