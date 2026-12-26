"""The parts that make the app quick to use in a hackathon."""
import numpy as np
import pandas as pd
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
