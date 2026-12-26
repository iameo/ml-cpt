"""Common datasets must not stop the app."""
import io

import numpy as np
import pandas as pd
import pytest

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


@pytest.mark.parametrize("labels", [np.arange(200) / 3, range(200), [1, 1, 1]])
def test_targets_that_are_not_classes_give_a_message(labels):
    with pytest.raises(ValueError):
        funcs.encode_target(pd.Series(labels))


def cross_validate(model, X, y, n_classes, balance_type="DEFAULT"):
    splits = funcs.make_splits(y, seed=1)
    repeats = [{"seed": 1, "splits": splits, "data": [funcs.prepare(X.iloc[a], X.iloc[b]) for a, b in splits]}]
    full = funcs.prepare(X, X[:10])
    return funcs.cross_validate(model, funcs.DEFAULT_PARAMS[model], y, repeats, full, n_classes, balance_type), repeats


@pytest.mark.parametrize("model", list(funcs.DEFAULT_PARAMS))
@pytest.mark.parametrize("labels", [["no", "yes"], ["high", "low", "mid"]])
def test_every_model_predicts_the_original_labels(model, labels):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(150, 2), columns=["size_<10", "b"])
    y, classes = funcs.encode_target(pd.Series(rng.choice(labels, 150)))
    run, repeats = cross_validate(model, X, y, len(classes))
    result = funcs.score_run(run, y, repeats, classes, tune_cutoff=True)
    assert set(result["predictions"]) <= set(labels)
    assert run["held_out"][0].sum(axis=1) == pytest.approx(1)
    assert (result["cutoff"] is None) == (len(labels) == 3)


@pytest.mark.parametrize("model", list(funcs.DEFAULT_PARAMS))
def test_a_class_with_one_row_does_not_stop_a_model(model):
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(61, 2), columns=["a", "b"])
    y = np.array([0, 1] * 30 + [2])
    run, repeats = cross_validate(model, X, y, 3, "SMOTE")
    assert run["unbalanced"]
    for metric in funcs.METRICS:
        funcs.score_run(run, y, repeats, np.array(["a", "b", "c"]), metric)


def test_f1_averages_over_more_than_two_classes():
    y = np.array([0, 1, 2])
    assert funcs.METRICS["F1"]["score"](y, np.eye(3), y) == 1


def test_original_column_names_are_remembered():
    table = funcs.read_table(upload("train.csv", b"Square_ID,Size,size\n1,2,3\n"))
    assert list(table.columns) == ["square_id", "size"]
    assert table.attrs["names"] == {"square_id": "Square_ID", "size": "Size"}
