import numpy as np
import pytest

from scripts.verify_external import (
    _rounding_monte_carlo,
    _time_structure_diagnostics,
)


@pytest.mark.skip(reason="Inference is prohibited until the external-consistency gate passes.")
def test_inference_is_blocked_by_external_gate() -> None:
    """Document the preregistered stop; no inferential result is fabricated."""


def test_rounding_monte_carlo_is_seed_deterministic() -> None:
    periods = ["2017M12"] + [
        f"{year}M{month:02d}"
        for year in range(2018, 2026)
        for month in range(1, 13)
    ]
    category_series = {
        "a": {period: 100.0 + index * 0.02 for index, period in enumerate(periods)},
        "b": {period: 100.0 + index * 0.03 for index, period in enumerate(periods)},
    }
    official = {
        period: 0.4 * category_series["a"][period]
        + 0.6 * category_series["b"][period]
        for period in periods
    }
    weights = {year: {"a": 0.4, "b": 0.6} for year in range(2018, 2026)}
    first = _rounding_monte_carlo(
        category_series, weights, official, 0.01, replications=25, seed=12345
    )
    second = _rounding_monte_carlo(
        category_series, weights, official, 0.01, replications=25, seed=12345
    )
    assert np.array_equal(first["maxima"], second["maxima"])


def test_time_structure_flags_a_positive_error_trend() -> None:
    monthly = [
        {
            "period": f"synthetic-{index:02d}",
            "difference_pp": 0.001 + 0.0002 * index + 0.00005 * (index % 2),
        }
        for index in range(85)
    ]
    result = _time_structure_diagnostics(monthly)
    assert result["trend_slope"] > 0
    assert result["trend_p_value"] < 0.05
    assert result["requires_method_review"] is True
