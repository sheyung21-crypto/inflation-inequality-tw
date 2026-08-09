from pathlib import Path

from inflation_tw.concordance import aggregate_hies_weights, read_concordance
from inflation_tw.ingest import hies_public_leaf_codes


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


def test_concordance_exactly_covers_public_hies_union() -> None:
    concordance = read_concordance(Path("config/concordance_hies_cpi.csv"))
    public_union = {
        code for year in range(2017, 2025) for code in hies_public_leaf_codes(year)
    }
    assert set(concordance) == public_union
    assert concordance["F07D"]["cpi_code"] == "CPI07"
