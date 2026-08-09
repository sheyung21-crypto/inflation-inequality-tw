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
