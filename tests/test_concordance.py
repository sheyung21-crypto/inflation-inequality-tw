from pathlib import Path

from inflation_tw.concordance import aggregate_hies_weights, read_concordance


def test_concordance_renormalizes_mapped_expenditure() -> None:
    concordance = read_concordance(Path("config/concordance_hies_cpi.csv"))
    rows = [
        {"year": 2018, "group": "general", "hies_code": "F01", "expenditure": 3.0},
        {"year": 2018, "group": "general", "hies_code": "F03", "expenditure": 1.0},
    ]
    weights, excluded_share, total = aggregate_hies_weights(
        rows, concordance, year=2018, group="general"
    )
    assert total == 4.0
    assert excluded_share == 0.0
    assert sum(weights.values()) == 1.0
    assert weights == {"CPI01": 0.75, "CPI02": 0.25}
