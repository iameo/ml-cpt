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


def run_knn(X, y, balance_type="DEFAULT", seeds=(1,), **split):
    repeats = []
    for seed in seeds:
        splits = funcs.make_splits(y, seed=seed, **split)
        repeats.append({"seed": seed, "splits": splits, "data": [funcs.prepare(X.iloc[a], X.iloc[b]) for a, b in splits]})
    run = funcs.cross_validate("KNN", {"K": 1}, y, repeats, funcs.prepare(X, X), 2, balance_type)
    return run, repeats


@pytest.mark.parametrize("balance_type", ["DEFAULT", "SMOTE", "RANDOM OVERSAMPLER", "RANDOM UNDERSAMPLER"])
def test_no_row_is_predicted_by_a_model_that_saw_it(balance_type):
    #labels are random, so only a leak can score well, and one neighbour finds any leaked copy
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(600, 3), columns=list("abc"))
    y = (rng.rand(600) < 0.2).astype(int)
    run, repeats = run_knn(X, y, balance_type, seeds=(1, 2))
    result = funcs.score_run(run, y, repeats, np.array([0, 1]))
    assert len(result["truth"]) == 600
    assert len(result["by_fold"]) == 10
    assert result["score"] < 0.4


def test_final_model_is_trained_on_every_row():
    X = pd.DataFrame({"x": np.arange(50.0)})
    y = np.arange(50) % 2
    run, _ = run_knn(X, y)
    assert (run["test"].argmax(axis=1) == y).all()


def test_cleaning_learns_from_the_train_rows_only():
    train = pd.DataFrame({"size": [1.0, 1.0, 3.0, np.nan], "city": ["a", "a", "b", None]})
    held_out = pd.DataFrame({"size": [1000.0, np.nan], "city": ["b", "z"]})
    dummies, text = funcs.prepare(train, held_out, how="MEAN")
    mean, spread = 5 / 3, np.std([1, 1, 3, 5 / 3])
    assert dummies[1]["size"].tolist() == pytest.approx([(1000 - mean) / spread, 0])
    assert text[0]["size"].tolist() == pytest.approx([1, 1, 3, mean])
    #and changing the held-out rows changes nothing in the train rows
    again, _ = funcs.prepare(train, held_out.assign(size=[5.0, 7.0]), how="MEAN")
    assert again[0]["size"].tolist() == dummies[0]["size"].tolist()


def test_a_column_that_is_empty_in_one_fold_is_filled():
    train = pd.DataFrame({"size": [np.nan, np.nan], "x": [1.0, 2.0]})
    dummies, _ = funcs.prepare(train, pd.DataFrame({"size": [5.0], "x": [np.nan]}))
    assert not dummies[0].isnull().any().any() and not dummies[1].isnull().any().any()


def test_random_folds_keep_class_shares_and_survive_a_tiny_class():
    y = np.array([0] * 80 + [1] * 20)
    assert [y[held].sum() for _, held in funcs.make_splits(y)] == [4] * 5
    assert len(funcs.make_splits(np.array([0] * 50 + [1] * 3))) == 3
    assert len(funcs.make_splits(np.array([0] * 50 + [1]))) == 5


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("text", [True, False])
def test_catboost_is_explained_without_the_shap_loader(monkeypatch, n_classes, text):
    #the loader reads outside its arrays for 3 classes, which stops the whole app at random
    import shap
    monkeypatch.setattr(shap, "TreeExplainer", None)
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"useful": rng.randn(200), "noise": rng.randn(200)})
    if text:
        X["city"] = rng.choice(["a", "b"], 200)
    y = pd.cut(X["useful"], [-9, 0, 9] if n_classes == 2 else [-9, -0.5, 0.5, 9], labels=False).to_numpy()
    model, _ = funcs.fit_model("CATBOOST", funcs.DEFAULT_PARAMS["CATBOOST"], 1, X, y)
    importance = funcs.column_importance(model, X, {}, seed=1)
    assert importance.index[0] == "useful" and importance.sum() == pytest.approx(100)
    assert set(importance.index) == set(X.columns)
