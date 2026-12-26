"""The cleaned data and the scores must be right."""
import numpy as np
import pandas as pd
import pytest

import funcs


def test_missing_numbers_stay_missing():
    df = pd.DataFrame({"size": [10.5, np.nan, 30.5], "rooms": [1, 2, 3]})
    small, saved = funcs.reduce_mem_usage(df)
    assert small["size"].isnull().tolist() == [False, True, False]
    assert small["rooms"].dtype == np.uint8
    assert saved == pytest.approx(100 * (1 - small.memory_usage().sum() / df.memory_usage().sum()), abs=0.01)


def test_fractions_that_cancel_out_are_not_made_whole():
    small, _ = funcs.reduce_mem_usage(pd.DataFrame({"x": [-0.5, 0.5, -1.25, 1.25]}))
    assert small["x"].tolist() == [-0.5, 0.5, -1.25, 1.25]


def test_unique_numbers_are_kept_and_id_like_columns_dropped():
    df = pd.DataFrame({
        "income": [300.5, 100.25, 200.75, 400.0],
        "sorted_income": [100.5, 200.5, 300.5, 400.5],
        "row": [1, 2, 3, 4],
        "name": ["a", "b", "c", "d"],
        "same": [7, 7, 7, 7],
        "city": ["x", "y", "x", "y"],
    })
    out, dropped = funcs.remove_mono_unique(df)
    assert list(out.columns) == ["income", "sorted_income", "city"]
    assert dropped == ["row", "name", "same"]


@pytest.mark.parametrize("how, size", [("MODE", 1.0), ("MEDIAN", 2.0), ("MEAN", 4.0)])
def test_each_column_is_filled_with_its_own_train_value(how, size):
    train = pd.DataFrame({"age": [50, 50, 60, 70, 80], "size": [1.0, 1.0, 3.0, 11.0, np.nan],
                          "city": ["x", "x", "y", None, "z"]})
    test = pd.DataFrame({"age": [1, 1], "size": [99.0, np.nan], "city": ["y", None]})
    train_out, test_out = funcs.fill_missing(train, test, how)
    assert train_out["size"].iloc[4] == test_out["size"].iloc[1] == size
    assert train_out["city"].iloc[3] == test_out["city"].iloc[1] == "x"


def test_years_stay_years():
    values, kind = funcs.parse_date_column(pd.Series([1545, 1960, np.nan]))
    assert kind == "year"
    assert values.dropna().tolist() == [1545, 1960]


def test_one_day_month_order_per_column():
    values, kind = funcs.parse_date_column(pd.Series(["03/04/2021", "25/12/2021"]))
    assert kind == "date"
    assert values.tolist() == [pd.Timestamp(2021, 4, 3), pd.Timestamp(2021, 12, 25)]


def test_ambiguous_dates_follow_the_choice():
    dates = pd.Series(["03/04/2021", "05/06/2021"])
    day, kind = funcs.parse_date_column(dates, day_first=True)
    month, _ = funcs.parse_date_column(dates, day_first=False)
    assert kind == "ambiguous"
    assert day[0] == pd.Timestamp(2021, 4, 3)
    assert month[0] == pd.Timestamp(2021, 3, 4)


@pytest.mark.parametrize("dates", [["2021-03-04", None], ["2021-03-04 10:30:00", None], [20210304, np.nan]])
def test_clear_dates(dates):
    values, kind = funcs.parse_date_column(pd.Series(dates))
    assert kind == "date"
    assert values[0].normalize() == pd.Timestamp(2021, 3, 4)
    assert pd.isnull(values[1])


@pytest.mark.parametrize("values", [["yes", "no"], [3, 7]])
def test_columns_that_are_not_dates_are_left_alone(values):
    out, kind = funcs.parse_date_column(pd.Series(values))
    assert kind is None
    assert out.tolist() == values


def test_lower_text_keeps_numbers_and_missing_values():
    out = funcs.lower_text(pd.Series(["Male", "MALE", 1053, 1053.0, None], dtype=object))
    assert out.tolist()[:4] == ["male", "male", "1053", "1053"]
    assert pd.isnull(out[4])


@pytest.mark.parametrize("balance_type", ["DEFAULT", "SMOTE", "RANDOM OVERSAMPLER", "RANDOM UNDERSAMPLER"])
def test_no_row_is_predicted_by_a_model_that_saw_it(balance_type):
    #labels are random, so only a leak can score well, and one neighbour finds any leaked copy
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(600, 3), columns=list("abc"))
    y = (rng.rand(600) < 0.2).astype(int)
    folds = funcs.make_folds(y, 1)
    run = funcs.cross_validate("KNN", {"K": 1}, X, y, X, folds, 1, 2, balance_type)
    result = funcs.score_run(run, y, folds, np.array([0, 1]))
    assert len(result["truth"]) == 600
    assert result["f1"] < 0.4


def test_final_model_is_trained_on_every_row():
    X = pd.DataFrame({"x": np.arange(50.0)})
    y = np.arange(50) % 2
    folds = funcs.make_folds(y, 1)
    run = funcs.cross_validate("KNN", {"K": 1}, X, y, X, folds, 1, 2)
    assert (run["test"].argmax(axis=1) == y).all()


def test_folds_keep_class_shares_and_survive_a_tiny_class():
    y = np.array([0] * 80 + [1] * 20)
    folds = funcs.make_folds(y, 1)
    assert [y[folds == fold].sum() for fold in range(5)] == [4] * 5
    assert len(np.unique(funcs.make_folds(np.array([0] * 50 + [1] * 3), 1))) == 3
    assert len(np.unique(funcs.make_folds(np.array([0] * 50 + [1]), 1))) == 5
