import pytest

from join_check import join_check
from synthetic import HOSPITAL_COLUMN, LABEL_COLUMN, make_synthetic_hospitals


def feats(table):
    return [c for c in table.columns if c.startswith("measurement_")]


def test_similar_hospitals_get_low_risk_advice():
    table = make_synthetic_hospitals(sizes=(400, 400, 400), difference=0.0, seed=1)
    for name in table[HOSPITAL_COLUMN].unique():
        out = join_check(table, name, HOSPITAL_COLUMN, LABEL_COLUMN, feats(table))
        assert not out["looks_different"]
        assert abs(out["prevalence_gap"]) < 15


def test_very_different_hospital_is_flagged():
    table = make_synthetic_hospitals(sizes=(300, 300, 300), difference=1.0, seed=2)
    flags = [join_check(table, n, HOSPITAL_COLUMN, LABEL_COLUMN,
                        feats(table))["looks_different"]
             for n in table[HOSPITAL_COLUMN].unique()]
    assert any(flags)


def test_reports_size_and_needs_other_hospitals():
    table = make_synthetic_hospitals(sizes=(50, 70), seed=3)
    out = join_check(table, "Synthetic A", HOSPITAL_COLUMN, LABEL_COLUMN,
                     feats(table))
    assert out["size"] == 50
    with pytest.raises(ValueError):
        join_check(table[table[HOSPITAL_COLUMN] == "Synthetic A"],
                   "Synthetic A", HOSPITAL_COLUMN, LABEL_COLUMN, feats(table))
