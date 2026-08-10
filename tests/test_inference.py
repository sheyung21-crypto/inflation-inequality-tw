import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inflation_tw.inference import (
    annual_chained_bootstrap_yoy,
    bootstrap_two_sided_p,
    holm_adjust,
    moving_block_trend_analysis,
)
from scripts.verify_external import (
    _rounding_monte_carlo,
    _time_structure_diagnostics,
)
from scripts.reproduce_all import inference_analysis, quintile_index_analysis


def test_holm_adjustment_is_step_down_and_order_preserving() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def test_bootstrap_year_resampling_is_seed_deterministic() -> None:
    periods = ["2016M12"] + [
        f"{year}M{month:02d}"
        for year in range(2017, 2025)
        for month in range(1, 13)
    ]
    prices = {
        "a": {period: 100.0 + 0.1 * index for index, period in enumerate(periods)},
        "b": {period: 100.0 + 0.2 * index for index, period in enumerate(periods)},
    }
    weights = {
        year: {"a": 0.35 + 0.01 * (year - 2017), "b": 0.65 - 0.01 * (year - 2017)}
        for year in range(2017, 2025)
    }
    first = annual_chained_bootstrap_yoy(
        prices, weights, replications=25, rng=np.random.default_rng(12345)
    )
    second = annual_chained_bootstrap_yoy(
        prices, weights, replications=25, rng=np.random.default_rng(12345)
    )
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])
    assert np.array_equal(first[2], second[2])


def test_bootstrap_p_value_uses_two_sided_tail() -> None:
    assert bootstrap_two_sided_p(np.asarray([-2.0, -1.0, 1.0, 2.0])) == 1.0
    assert bootstrap_two_sided_p(np.asarray([1.0, 2.0, 3.0])) == 0.5


def test_moving_block_trend_is_deterministic_and_reports_power() -> None:
    time = np.arange(84, dtype=float)
    values = 0.03 + 0.001 * time + 0.02 * np.sin(2.0 * np.pi * time / 12.0)
    first = moving_block_trend_analysis(values, replications=250, seed=12345)
    second = moving_block_trend_analysis(values, replications=250, seed=12345)
    assert first == second
    assert first["n_observations"] == 84
    assert first["block_length_months"] == 12
    assert first["direction_neutral_mde_pp_per_year"] >= 0.0
    assert first["power_at_direction_neutral_mde"] >= 0.80
    assert (
        first["bootstrap_ci_lower_pp_per_year"]
        <= first["slope_pp_per_year"]
        <= first["bootstrap_ci_upper_pp_per_year"]
    )


def test_moving_block_trend_rejects_invalid_block_length() -> None:
    with np.testing.assert_raises(ValueError):
        moving_block_trend_analysis([1.0, 2.0, 3.0], block_length=4)


def test_preregistered_inference_has_all_families_and_intervals() -> None:
    indices = quintile_index_analysis(write_outputs=False)
    result = inference_analysis(
        indices, write_outputs=False, replications=100, seed=20260809
    )
    assert len(result["monthly_rows"]) == 84
    assert len(result["pair_rows"]) == 10
    assert result["replications"] == 100
    lower, upper = result["december_2024_bootstrap_ci"]
    assert lower <= upper
    assert 0.0 <= result["december_2024_bootstrap_holm_p"] <= 1.0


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
