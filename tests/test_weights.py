import pytest

from inflation_tw.weights import normalize, refined_2018_weights


def test_normalize_sums_to_one() -> None:
    weights = normalize({"a": 2.0, "b": 3.0})
    assert sum(weights.values()) == pytest.approx(1.0)


def test_refined_weights_preserve_total() -> None:
    expenditure = {f"F{i:02d}": 1.0 for i in range(1, 13)}
    weights = refined_2018_weights(expenditure)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert set(weights) == {f"CPI{i:02d}" for i in range(1, 8)}
