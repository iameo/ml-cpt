"""Common datasets must not stop the app."""
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier

import funcs


def upload(name, data):
    file = io.BytesIO(data)
    file.name = name
    return file


def test_excel_files_are_read(tmp_path):
    path = tmp_path / "train.xlsx"
    pd.DataFrame({"ID": [1, 2], "Claim": [0, 1]}).to_excel(path, index=False)
    table = funcs.read_table(upload("train.xlsx", path.read_bytes()))
    assert table.to_dict("list") == {"id": [1, 2], "claim": [0, 1]}


def test_csv_that_is_not_utf8_is_read():
    table = funcs.read_table(upload("train.csv", "name,x\nJosé,1\n".encode("latin-1")))
    assert table["name"][0] == "José"


@pytest.mark.parametrize("name, data", [("a.csv", b""), ("a.csv", b"id,x\n"), ("a.xlsx", b"not excel")])
def test_unreadable_files_give_a_message(name, data):
    with pytest.raises(ValueError, match=name):
        funcs.read_table(upload(name, data))


@pytest.mark.parametrize("train, test, expected", [
    (["id", "claim", "x"], ["id", "x"], "claim"),
    (["id", "sold", "x"], ["id", "x"], "sold"),
    (["id", "x", "sold"], ["id", "x", "sold"], "sold"),
])
def test_target_guess(train, test, expected):
    assert funcs.guess_target(train, test) == expected


@pytest.mark.parametrize("labels", [["no", "Yes", "no"], [1, 2, 1], [0.0, 1.0, 2.0], [True, False, True], ["a", 1, "a"]])
def test_classes_can_be_encoded_and_restored(labels):
    codes, classes = funcs.encode_target(pd.Series(labels))
    assert sorted(set(codes)) == list(range(len(classes)))
    assert [str(classes[code]) for code in codes] == [str(int(label)) if isinstance(label, float) else str(label) for label in labels]


@pytest.mark.parametrize("labels", [[0.5, 1.5, 2.5], range(200), [1, 1, 1]])
def test_targets_that_are_not_classes_give_a_message(labels):
    with pytest.raises(ValueError):
        funcs.encode_target(pd.Series(labels))


@pytest.mark.parametrize("model", ["CATBOOST", "KNN", "RANDOMFOREST", "XGBOOST"])
@pytest.mark.parametrize("labels", [["no", "yes"], ["high", "low", "mid"]])
def test_every_model_predicts_the_original_labels(model, labels):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(150, 2), columns=["size_<10", "b"])
    y, classes = funcs.encode_target(pd.Series(rng.choice(labels, 150)))
    params = {"learning_rate": 0.5, "eval_metric": "F1" if len(labels) == 2 else "TotalF1", "K": 3, "max_depth": 3, "n_jobs": 1}
    clf = funcs.build_model(model, params, 1)
    _, val, _, predictions = funcs.initialize_model(clf, X, y, X[:10], pd.DataFrame({"id": range(10)}), "claim", 1, classes)
    assert set(predictions["claim"]) <= set(labels)
    assert 0 <= funcs.f1(val[0], val[1], len(classes)) <= 1


def test_f1_averages_over_more_than_two_classes():
    assert funcs.f1([0, 1, 2], [0, 1, 2], 3) == 1
