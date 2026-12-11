import pytest

from synthetic import HOSPITAL_COLUMN, LABEL_COLUMN, make_synthetic_hospitals


def rates(table):
    return table.groupby(HOSPITAL_COLUMN)[LABEL_COLUMN].mean()


def test_shape_and_columns():
    table = make_synthetic_hospitals(sizes=(50, 40, 30), n_features=4)
    assert len(table) == 120
    assert list(table.columns) == [HOSPITAL_COLUMN, "measurement_1",
                                   "measurement_2", "measurement_3",
                                   "measurement_4", LABEL_COLUMN]
    assert table[HOSPITAL_COLUMN].nunique() == 3
    assert set(table[LABEL_COLUMN].unique()) <= {0, 1}


def test_same_seed_gives_same_data():
    a = make_synthetic_hospitals(seed=3)
    b = make_synthetic_hospitals(seed=3)
    assert a.equals(b)
    assert not a.equals(make_synthetic_hospitals(seed=4))


def test_difference_controls_how_unlike_hospitals_are():
    same = rates(make_synthetic_hospitals(sizes=(2000, 2000, 2000),
                                          difference=0.0, seed=1))
    different = rates(make_synthetic_hospitals(sizes=(2000, 2000, 2000),
                                               difference=1.0, seed=1))
    assert same.max() - same.min() < 0.1
    assert different.max() - different.min() > 0.4


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        make_synthetic_hospitals(difference=1.5)
    with pytest.raises(ValueError):
        make_synthetic_hospitals(sizes=(100,))
    with pytest.raises(ValueError):
        make_synthetic_hospitals(sizes=(100, 5))
