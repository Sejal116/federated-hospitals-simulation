import numpy as np
import pytest

from network_eval import (METHODS, check_table, evaluate_network, summarise,
                          verdict)
from synthetic import HOSPITAL_COLUMN, LABEL_COLUMN, make_synthetic_hospitals


def features(table):
    return [c for c in table.columns if c.startswith("measurement_")]


def test_check_table_needs_known_columns_and_binary_outcome():
    table = make_synthetic_hospitals(sizes=(40, 40), seed=0)
    with pytest.raises(ValueError):
        check_table(table, HOSPITAL_COLUMN, LABEL_COLUMN, ["missing_column"])
    table["bad"] = 2
    with pytest.raises(ValueError):
        check_table(table, HOSPITAL_COLUMN, "bad", features(table))


def test_check_table_drops_tiny_hospitals_with_a_note():
    table = make_synthetic_hospitals(sizes=(60, 60, 40), seed=0)
    small = table[table[HOSPITAL_COLUMN] == "Synthetic C"].head(10).index
    table = table.drop(table[table[HOSPITAL_COLUMN] == "Synthetic C"].index
                       .difference(small))
    data, cols, usable, notes = check_table(table, HOSPITAL_COLUMN,
                                            LABEL_COLUMN, features(table))
    assert usable == ["Synthetic A", "Synthetic B"]
    assert any("Synthetic C" in note for note in notes)


def test_check_table_needs_two_hospitals():
    table = make_synthetic_hospitals(sizes=(60, 60), seed=0)
    table = table[table[HOSPITAL_COLUMN] == "Synthetic A"]
    with pytest.raises(ValueError):
        check_table(table, HOSPITAL_COLUMN, LABEL_COLUMN, features(table))


def test_evaluate_returns_every_method_for_every_hospital_and_repeat():
    table = make_synthetic_hospitals(sizes=(80, 60, 50), seed=2)
    results, usable, notes = evaluate_network(
        table, HOSPITAL_COLUMN, LABEL_COLUMN, features(table), repeats=2)
    assert len(results) == 2 * 3 * len(METHODS)
    assert results["errors_per_100"].between(0, 100).all()


def test_missing_values_do_not_break_the_comparison():
    table = make_synthetic_hospitals(sizes=(80, 60), seed=2)
    table.loc[::7, "measurement_1"] = np.nan
    results, usable, notes = evaluate_network(
        table, HOSPITAL_COLUMN, LABEL_COLUMN, features(table), repeats=1)
    assert not results["errors_per_100"].isna().any()


def test_very_different_hospital_is_hurt_by_sharing():
    table = make_synthetic_hospitals(sizes=(300, 200, 120), difference=1.0,
                                     seed=1)
    results, _, _ = evaluate_network(table, HOSPITAL_COLUMN, LABEL_COLUMN,
                                     features(table), repeats=3)
    summary = summarise(results).set_index("hospital")
    assert (summary["verdict"] == "Sharing hurt").any()


def test_verdict_wording():
    assert verdict([-3, -2, -4, -1, -2]) == "Sharing helped"
    assert verdict([3, 2, 4, 1, 2]) == "Sharing hurt"
    assert verdict([0.2, -0.3, 0.1, -0.1, 0.0]) == "No clear difference"
    assert verdict([5, -5, 4, -4, 0]) == "No clear difference"
