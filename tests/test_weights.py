import pytest

from inflation_tw.weights import normalize, refined_2018_weights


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
