"""The score must be the competition's own: its metric, its split and its rules."""
import numpy as np
import pandas as pd
import pytest

import funcs


def fake_run(y, probability, splits=None):
    """A finished cross validation with known probabilities."""
    both = np.column_stack([1 - probability, probability])
    return {"held_out": [both], "test": both, "unbalanced": False}, [{"splits": splits or funcs.make_splits(y)}]


def test_each_metric_picks_its_own_cutoff():
    #finding every rare positive costs many false alarms: good for F1, bad for accuracy
    rng = np.random.RandomState(0)
    y = (rng.rand(2000) < 0.2).astype(int)
    probability = np.clip(0.2 + 0.1 * y + rng.normal(0, 0.1, 2000), 0, 1)
    run, repeats = fake_run(y, probability)
    f1, accuracy = (funcs.score_run(run, y, repeats, np.array([0, 1]), metric, True) for metric in ["F1", "ACCURACY"])
    assert f1["cutoff"] < accuracy["cutoff"]
    assert accuracy["score"] >= 0.79
    assert funcs.score_run(run, y, repeats, np.array([0, 1]), "AUC", True)["cutoff"] is None


@pytest.mark.parametrize("metric, perfect", [("F1", 1), ("ACCURACY", 1), ("AUC", 1), ("LOG LOSS", 0)])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_metrics_know_a_perfect_model(metric, perfect, n_classes):
    y = np.arange(12) % n_classes
    assert funcs.METRICS[metric]["score"](y, np.eye(n_classes)[y], y) == pytest.approx(perfect, abs=1e-6)


def test_submission_holds_what_the_metric_marks():
    ids = pd.DataFrame({"id": ["a", "b"]})
    two = {"predictions": np.array(["no", "yes"]), "probabilities": np.array([[0.9, 0.1], [0.3, 0.7]])}
    assert funcs.make_submission(ids, "sold", two, "F1", ["no", "yes"])["sold"].tolist() == ["no", "yes"]
    assert funcs.make_submission(ids, "sold", two, "AUC", ["no", "yes"])["sold"].tolist() == [0.1, 0.7]
    three = {"probabilities": np.array([[0.2, 0.3, 0.5]] * 2)}
    assert list(funcs.make_submission(ids, "size", three, "LOG LOSS", ["l", "m", "s"])) == ["id", "size_l", "size_m", "size_s"]


def test_date_split_only_trains_on_the_past():
    rng = np.random.RandomState(0)
    dates = pd.Series(pd.Timestamp(2020, 1, 1) + pd.to_timedelta(rng.randint(0, 100, 300), unit="D"))
    dates[7] = pd.NaT
    splits = funcs.make_splits(rng.randint(0, 2, 300), "BY DATE", dates)
    assert len(splits) == 5
    for train, held_out in splits:
        assert dates[train].max() < dates[held_out].min()
    assert 7 in splits[0][0] #no date: only ever trained on
    with pytest.raises(ValueError, match="TOO FEW"):
        funcs.make_splits(np.array([0, 1] * 5), "BY DATE", [2020, 2021] * 5)


def test_group_split_keeps_groups_together():
    rng = np.random.RandomState(0)
    groups = pd.Series(rng.randint(0, 40, 300)).astype(object)
    groups[:3] = None #each row with no group stands alone
    y = rng.randint(0, 2, 300)
    splits = funcs.make_splits(y, "BY GROUP", groups)
    assert sorted(np.concatenate([held_out for _, held_out in splits])) == list(range(300))
    for train, held_out in splits:
        assert not set(groups[train].dropna()) & set(groups[held_out].dropna())


def test_split_suggestions():
    ids = pd.Series(["a", "b", "c"], name="id")
    days = pd.Series(pd.date_range("2020-01-01", periods=20))
    later, same = {"day": (days[:15], days[15:])}, {"day": (days, days)}
    assert funcs.suggest_split(ids, later)[:2] == ("BY DATE", "day")
    assert funcs.suggest_split(ids, same)[0] == "RANDOM"
    assert funcs.suggest_split(pd.Series(["a", "a", "b"], name="id"), same)[:2] == ("BY GROUP", "id")


def test_rows_that_were_never_held_out_are_not_scored():
    y = np.array([0, 1] * 30)
    splits = funcs.make_splits(y, "BY DATE", np.arange(60))
    probability = np.where(np.arange(60) < 10, np.nan, y * 1.0)
    run, repeats = fake_run(y, probability, splits)
    run["test"] = np.array([[0.5, 0.5]])
    result = funcs.score_run(run, y, repeats, np.array([0, 1]), "F1", True)
    assert len(result["truth"]) == 50
    assert result["score"] == 1


def test_only_real_gaps_are_called_different():
    rng = np.random.RandomState(0)
    repeats = [{"splits": funcs.make_splits(np.array([0, 1] * 50), seed=seed)} for seed in range(3)]
    noise = rng.normal(0, 0.02, 15)
    good, close, bad = ({"by_fold": 0.5 + noise + shift} for shift in [0, rng.normal(0, 0.01, 15), rng.normal(-0.1, 0.01, 15)])
    assert not funcs.clearly_different(good, close, repeats)
    assert funcs.clearly_different(good, bad, repeats)


def test_no_model_baseline_uses_class_shares():
    y = np.array([0] * 80 + [1] * 20)
    repeats = [{"splits": funcs.make_splits(y)}]
    run = funcs.baseline(y, repeats, 3, 2)
    classes = np.array([0, 1])
    assert funcs.score_run(run, y, repeats, classes, "AUC")["score"] == pytest.approx(0.5)
    assert funcs.score_run(run, y, repeats, classes, "ACCURACY", True)["score"] == pytest.approx(0.8)
    assert funcs.score_run(run, y, repeats, classes, "F1", True)["score"] == pytest.approx(1 / 3) #calling every row 1


@pytest.mark.parametrize("cols, expected", [
    (["Latitude", "Longitude", "rain"], ["Latitude", "Longitude"]),
    (["lat", "long", "x"], ["lat", "long"]),
    (["start_lat", "start_lng"], ["start_lat", "start_lng"]),
    (["pickuplatitude"], ["pickuplatitude"]),
    (["long", "platform", "salon", "flat", "latency"], []),
])
def test_coordinates_are_spotted_by_name(cols, expected):
    assert funcs.coordinate_catcher(cols) == expected
