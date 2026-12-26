"""The parts that make the app quick to use in a hackathon."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

import funcs


def test_rare_categories_are_grouped_by_train_counts():
    train = pd.DataFrame({"geo": ["a"] * 3 + ["b"] * 2 + ["c"], "sex": ["m", "f"] * 3})
    test = pd.DataFrame({"geo": ["a", "c", "new"], "sex": ["m", "f", "m"]})
    train_out, test_out, grouped = funcs.group_rare(train, test, 2)
    assert grouped == ["geo"]
    assert train_out["geo"].tolist() == ["a"] * 3 + ["b"] * 2 + ["other"]
    assert test_out["geo"].tolist() == ["a", "other", "other"]
    assert train_out["sex"].equals(train["sex"])


def test_tuned_cutoff_beats_half_on_rare_classes():
    y = np.array([0] * 80 + [1] * 20)
    probability = np.concatenate([np.linspace(0, 0.3, 80), np.linspace(0.25, 0.45, 20)])
    cutoff = funcs.best_cutoff(y, probability)
    assert cutoff < 0.5
    assert f1_score(y, probability >= cutoff) > 0.8 > f1_score(y, probability >= 0.5, zero_division=0)


def test_downloads_carry_the_id_and_target():
    features = pd.DataFrame({"x": [0.1, 0.2]}, index=[3, 5])
    out = funcs.with_id_and_target(features, "id", pd.Series(["a", "b"], index=[7, 9]), "claim", np.array(["no", "yes"]))
    assert out.to_dict("list") == {"id": ["a", "b"], "x": [0.1, 0.2], "claim": ["no", "yes"]}


def test_blend_averages_the_models():
    one = {"held_out": [np.array([[1.0, 0.0]])], "test": np.array([[0.8, 0.2]]), "unbalanced": False}
    two = {"held_out": [np.array([[0.0, 1.0]])], "test": np.array([[0.4, 0.6]]), "unbalanced": True}
    both = funcs.blend([one, two])
    assert both["held_out"][0].tolist() == [[0.5, 0.5]]
    assert both["test"][0] == pytest.approx([0.6, 0.4])
    assert both["unbalanced"]


@pytest.mark.parametrize("model", ["CATBOOST", "LIGHTGBM", "RANDOMFOREST", "XGBOOST"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_importance_finds_the_column_that_matters(model, n_classes):
    rng = np.random.RandomState(0)
    text = pd.DataFrame({"noise": rng.randn(300), "city": rng.choice(["a", "b", "c"], 300)})
    y = text["city"].map({"a": 0, "b": 1, "c": n_classes - 1}).to_numpy()
    X = text if model == "CATBOOST" else pd.get_dummies(text, drop_first=True).astype(float)
    fitted, _ = funcs.fit_model(model, funcs.DEFAULT_PARAMS[model], 1, X, y)
    importance = funcs.column_importance(fitted, X, funcs.dummy_sources(text), 1)
    assert importance.index.tolist() == ["city", "noise"]
    assert importance.sum() == pytest.approx(100)


def test_group_scores_show_who_the_model_fails():
    groups = pd.Series(["m"] * 40 + ["f"] * 40 + ["x"] * 5)
    truth = np.array([0, 1] * 20 + [0, 1] * 20 + [1] * 5)
    guess = np.array([0, 1] * 20 + [0, 0] * 20 + [1] * 5)
    table = funcs.scores_by_group(groups, truth, guess, 2)
    assert table.index.tolist() == ["f", "m"] #x has too few rows
    assert table["found (%)"].tolist() == [0, 100]
    assert table["false alarms (%)"].tolist() == [0, 0]
    assert funcs.biggest_gap(table) == 100
