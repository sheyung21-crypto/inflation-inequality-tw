import csv
from pathlib import Path


def _read_rows(path: str) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_level_invariance_is_below_preregistered_threshold() -> None:
    rows = _read_rows("results/tables/table_04_level_invariance.csv")
    overall = [row for row in rows if row["comparison"] == "OVERALL_MAX_PAIRWISE"]
    assert len(overall) == 1
    assert float(overall[0]["relative_rms_difference"]) < 0.20
    assert overall[0]["pass"] == "true"
    pairwise = [row for row in rows if row["comparison"] != "OVERALL_MAX_PAIRWISE"]
    assert len(pairwise) == 3
    assert all(row["pass"] == "true" for row in pairwise)


def test_invariance_weights_sum_and_recover_hies_parents() -> None:
    rows = _read_rows("results/quintile_level_weight_audit.csv")
    assert len(rows) == 12
    assert all(float(row["weight_sum"]) == 1.0 for row in rows)
    assert all(
        float(row["max_parent_recovery_abs_difference"]) <= 1e-12 for row in rows
    )
    assert {int(row["component_count"]) for row in rows} == {7, 40, 304}
