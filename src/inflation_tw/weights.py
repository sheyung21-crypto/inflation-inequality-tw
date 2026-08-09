"""Weight transformations used by the external-validation gate."""

from __future__ import annotations

from typing import Mapping


OFFICIAL_110_TOP_WEIGHTS = {
    "CPI01": 0.25444,
    "CPI02": 0.05304,
    "CPI03": 0.24233,
    "CPI04": 0.14392,
    "CPI05": 0.04782,
    "CPI06": 0.12868,
    "CPI07": 0.12978,
}


def normalize(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(float(value) for value in weights.values())
    if total <= 0:
        raise ValueError("Weights must have positive sum")
    output = {key: float(value) / total for key, value in sorted(weights.items())}
    if abs(sum(output.values()) - 1.0) > 1e-12:
        raise AssertionError("Normalized weights do not sum to one")
    return output


def refined_2018_weights(
    hies_category_expenditure: Mapping[str, float],
) -> dict[str, float]:
    """Diagnostic allocation for HIES categories that cross CPI groups.

    The split ratios are the official 110-base CPI weights printed in the
    official old/new-base comparison: alcohol 0.649, tobacco/betel 2.168,
    restaurant meals 9.825, and hotel accommodation 0.880.  The public
    19-cell parser identifies vehicle insurance directly for 2017--2023.
    """
    exp = {key: float(value) for key, value in hies_category_expenditure.items()}

    def total(*codes: str) -> float:
        return sum(exp.get(code, 0.0) for code in codes)

    if "F04A" in exp:
        housing = total("F04A", "F04B")
        transport = total("F07A", "F07B", "F07C")
        vehicle_insurance = total("F07D")
        recreation = total("F09A", "F09B", "F09C", "F09D")
    else:
        housing = exp["F04"]
        transport = exp["F07"]
        vehicle_insurance = 0.0
        recreation = exp["F09"]

    output = {
        "CPI01": exp["F01"],
        "CPI02": exp["F03"],
        "CPI03": housing + exp["F05"],
        "CPI04": transport + exp["F08"],
        "CPI05": exp["F06"],
        "CPI06": recreation + exp["F10"],
        "CPI07": exp["F12"] + vehicle_insurance,
    }
    if "F13" in exp:
        output["CPI07"] += exp["F13"]
    alcohol_share = 0.649 / (0.649 + 2.168)
    output["CPI01"] += exp["F02"] * alcohol_share
    output["CPI07"] += exp["F02"] * (1.0 - alcohol_share)
    restaurant_share = 9.825 / (9.825 + 0.880)
    output["CPI01"] += exp["F11"] * restaurant_share
    output["CPI06"] += exp["F11"] * (1.0 - restaurant_share)
    return normalize(output)
