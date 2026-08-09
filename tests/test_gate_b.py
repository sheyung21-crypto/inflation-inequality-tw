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
