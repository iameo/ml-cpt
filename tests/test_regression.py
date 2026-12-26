"""Targets that are amounts, not classes."""
import numpy as np
import pandas as pd
import pytest

import funcs


@pytest.mark.parametrize("target, task", [
    ([0, 1, 1], "CLASSIFICATION"), (["a", "b"], "CLASSIFICATION"), ([True, False], "CLASSIFICATION"), ([1.0, 2.0, None], "CLASSIFICATION"),
    ([0.0, 0.25, 1.0], "REGRESSION"), (range(100, 200), "REGRESSION"),
])
def test_task_is_guessed_from_the_target(target, task):
    assert funcs.guess_task(pd.Series(target)) == task


@pytest.mark.parametrize("target", [["1", "two"], [3, 3, 3]])
def test_targets_that_are_not_amounts_give_a_message(target):
    with pytest.raises(ValueError):
        funcs.numeric_target(pd.Series(target))


def test_metrics_match_the_formulas():
    y, predicted = np.array([0.0, 0.0, 3.0]), np.array([[0.0], [4.0], [3.0]])
    assert funcs.METRICS["RMSE"]["score"](y, predicted, None) == pytest.approx(np.sqrt(16 / 3))
    assert funcs.METRICS["MAE"]["score"](y, predicted, None) == pytest.approx(4 / 3)
    assert funcs.metrics_for("REGRESSION") == ["RMSE", "MAE"]
    assert not {"RMSE", "MAE"} & set(funcs.metrics_for("CLASSIFICATION"))


def cross_validate(model, X, y, params=None, kind="RANDOM", values=None):
    splits = funcs.make_splits(y, kind, values, seed=1)
    repeats = [{"seed": 1, "splits": splits, "data": [funcs.prepare(X.iloc[a], X.iloc[b]) for a, b in splits]}]
    return funcs.cross_validate(model, params or funcs.DEFAULT_PARAMS[model], y, repeats, funcs.prepare(X, X[:10]), 1), repeats


@pytest.mark.parametrize("model", list(funcs.DEFAULT_PARAMS))
@pytest.mark.parametrize("metric", ["RMSE", "MAE"])
def test_every_model_beats_the_baseline(model, metric):
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"size_<10": rng.randn(300), "city": rng.choice(["a", "b"], 300)})
    y = X["size_<10"].to_numpy() * 3 + (X["city"] == "a") * 2.0
    y = np.asarray(y, dtype=float)
    run, repeats = cross_validate(model, X, y, {**funcs.DEFAULT_PARAMS[model], "aim": metric})
    result = funcs.score_amounts(run, y, repeats, metric)
    nothing = funcs.score_amounts(funcs.baseline(y, repeats, 10, 1, metric), y, repeats, metric)
    assert result["score"] < nothing["score"] / 2
    assert len(result["truth"]) == 300 and result["predictions"].shape == (10,)


def test_no_row_is_predicted_by_a_model_that_saw_it():
    #amounts are random, so one neighbour can only do well if a row leaked
    rng = np.random.RandomState(0)
    X, y = pd.DataFrame(rng.randn(300, 3), columns=list("abc")), rng.randn(300)
    run, repeats = cross_validate("KNN", X, y, {"K": 1})
    assert funcs.score_amounts(run, y, repeats, "RMSE")["score"] > 1.2


def test_baseline_is_the_best_constant():
    y = np.array([0.0] * 80 + [10.0] * 20)
    repeats = [{"splits": funcs.make_splits(y)}]
    assert funcs.score_amounts(funcs.baseline(y, repeats, 3, 1, "MAE"), y, repeats, "MAE")["score"] == pytest.approx(2)
    assert funcs.score_amounts(funcs.baseline(y, repeats, 3, 1, "RMSE"), y, repeats, "RMSE")["score"] == pytest.approx(4, abs=0.1)


def test_limits_apply_to_scores_and_predictions():
    y = np.array([0.0, 1.0] * 10)
    run = {"held_out": [np.where(y > 0, 1.5, -0.5).reshape(-1, 1)], "test": np.array([[-2.0], [0.5], [7.0]])}
    result = funcs.score_amounts(run, y, [{"splits": funcs.make_splits(y)}], "RMSE", (0, 1))
    assert result["score"] == 0
    assert result["predictions"].tolist() == [0, 0.5, 1]


def test_area_split_keeps_neighbours_together():
    rng = np.random.RandomState(0)
    lat, lon = pd.Series(rng.rand(400)), pd.Series(rng.rand(400))
    lat[0] = np.nan
    areas = funcs.area_groups(lat, lon)
    assert areas[1:].nunique() == 64 and pd.isnull(areas[0])
    splits = funcs.make_splits(rng.rand(400), "BY AREA", areas)
    assert sorted(np.concatenate([held_out for _, held_out in splits])) == list(range(400))
    for train, held_out in splits:
        assert not set(areas[train].dropna()) & set(areas[held_out].dropna())


def test_errors_by_group():
    groups = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 5)
    truth = np.zeros(85)
    table = funcs.errors_by_group(groups, truth, np.r_[np.ones(40), np.full(45, 3.0)], "RMSE")
    assert table["RMSE"].to_dict() == {"a": 1, "b": 3}
