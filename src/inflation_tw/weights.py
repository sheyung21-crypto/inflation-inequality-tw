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

CPI_TOP_LABELS_ZH = {
    "CPI01": "食物類",
    "CPI02": "衣著類",
    "CPI03": "居住類",
    "CPI04": "交通及通訊類",
    "CPI05": "醫藥保健類",
    "CPI06": "教養娛樂類",
    "CPI07": "雜項類",
}

WEIGHT_BOUNDARY_EXPLANATIONS = {
    "CPI01": (
        "HIES maps all restaurant/accommodation expenditure to food and all "
        "tobacco/alcohol/betel expenditure to miscellaneous; both public cells "
        "cross CPI boundaries. Official group weights are largely based on "
        "National Accounts household final consumption expenditure."
    ),
    "CPI02": (
        "HIES clothing maps directly. The remaining difference is not caused by "
        "unmapped expenditure; official group weights use National Accounts "
        "household final consumption expenditure and a lagged reference window."
    ),
    "CPI03": (
        "Both systems include owner-occupied housing, but HIES publishes gross "
        "imputed-rent expenditure while CPI applies its own rental-equivalence "
        "treatment and National Accounts group-weight adjustment."
    ),
    "CPI04": (
        "The public HIES information-and-communication cell includes computers "
        "and non-game software that CPI partly places in education/recreation; "
        "the 19-cell table cannot split that boundary."
    ),
    "CPI05": (
        "HIES health includes imputed National Health Insurance medical "
        "consumption (questionnaire item 1084), whereas published CPI health "
        "items price direct fees, self-pay care, medicines, and equipment."
    ),
    "CPI06": (
        "The public HIES recreation and education cells omit cross-boundary "
        "computer/software spending in information-and-communication and hotel "
        "spending in restaurant/accommodation; CPI includes such items here."
    ),
    "CPI07": (
        "HIES maps tobacco/alcohol/betel and insurance/financial services to "
        "miscellaneous, while the CPI miscellaneous basket has different scope; "
        "these mixed public cells cannot be separated at the 19-cell level."
    ),
}


def normalize(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(float(value) for value in weights.values())
    if total <= 0:
        raise ValueError("Weights must have positive sum")
    output = {key: float(value) / total for key, value in sorted(weights.items())}
    if abs(sum(output.values()) - 1.0) > 1e-12:
        raise AssertionError("Normalized weights do not sum to one")
    return output


def compare_hies_official_top_weights(
    hies_weights: Mapping[str, float],
    official_weights: Mapping[str, float],
    *,
    year: int,
    mapped_coverage_share: float,
    unmatched_items: str,
) -> list[dict[str, object]]:
    """Compare mapped public HIES shares with official CPI major-group weights."""
    expected = set(CPI_TOP_LABELS_ZH)
    if set(hies_weights) != expected or set(official_weights) != expected:
        raise ValueError("HIES and official comparisons require all seven CPI groups")
    if abs(sum(float(value) for value in hies_weights.values()) - 1.0) > 1e-12:
        raise ValueError("Mapped HIES weights must sum to one")
    if abs(sum(float(value) for value in official_weights.values()) - 1.0) > 1e-12:
        raise ValueError("Official CPI weights must sum to one")
    if not 0.0 <= mapped_coverage_share <= 1.0:
        raise ValueError("Mapped HIES coverage must lie in [0, 1]")

    rows: list[dict[str, object]] = []
    for code in sorted(expected):
        hies = float(hies_weights[code])
        official = float(official_weights[code])
        if hies <= 0.0 or official <= 0.0:
            raise ValueError("Top-level comparison weights must be positive")
        difference_pp = 100.0 * (hies - official)
        ratio = hies / official
        symmetric_multiple = max(ratio, 1.0 / ratio)
        absolute_trigger = abs(difference_pp) > 5.0
        multiple_trigger = symmetric_multiple > 2.0
        rows.append(
            {
                "year": year,
                "cpi_code": code,
                "category_zh": CPI_TOP_LABELS_ZH[code],
                "hies_mapped_normalized_weight": f"{hies:.10f}",
                "official_cpi_weight": f"{official:.10f}",
                "difference_pp": f"{difference_pp:.10f}",
                "hies_to_official_ratio": f"{ratio:.10f}",
                "symmetric_multiple": f"{symmetric_multiple:.10f}",
                "mapped_coverage_share": f"{mapped_coverage_share:.10f}",
                "unmatched_expenditure_share": f"{1.0 - mapped_coverage_share:.10f}",
                "unmatched_hies_items": unmatched_items,
                "absolute_difference_gt_5pp": str(absolute_trigger).lower(),
                "symmetric_multiple_gt_2": str(multiple_trigger).lower(),
                "review_trigger": str(absolute_trigger or multiple_trigger).lower(),
                "difference_source": WEIGHT_BOUNDARY_EXPLANATIONS[code],
            }
        )
    return rows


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
