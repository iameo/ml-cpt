"""Run the whole app, from the upload to the predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import funcs

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "sample_data"


def make_data(rows, seed, labels=None):
    rng = np.random.RandomState(seed)
    income = rng.randn(rows)
    df = pd.DataFrame({
        "id": [f"{seed}-{i}" for i in range(rows)],
        "income": (50000 + 9000 * income).round(2),
        "city": rng.choice(["Lagos", "Abuja", None], rows),
        "signup_date": pd.date_range("2020-01-05", periods=rows).strftime("%d/%m/%Y"),
    })
    if labels:
        df["sold"] = pd.cut(income, len(labels), labels=labels).astype(object)
    return df


def start(train, test):
    app = AppTest.from_file(str(ROOT / "src" / "main.py"), default_timeout=120).run()
    app.sidebar.selectbox[0].select("EXPLORE").run()
    app.file_uploader[0].set_value(("train.csv", train, "text/csv"))
    app.file_uploader[1].set_value(("test.csv", test, "text/csv"))
    return app.run()


def to_csv(df):
    return df.to_csv(index=False).encode()


def press_train(app):
    return next(button for button in app.button if button.label == "TRAIN").click().run()


def assert_clean(app):
    assert not app.exception, app.exception[0].value
    assert not app.error, app.error[0].value


def results(app):
    return app.session_state["run"]["results"] if "run" in app.session_state else None


def test_sample_data_trains_every_model():
    app = start((SAMPLE / "train_data.csv").read_bytes(), (SAMPLE / "test_data.csv").read_bytes())
    assert_clean(app)
    assert results(app) is None #nothing trains before the button

    press_train(app)
    assert_clean(app)
    assert set(results(app)) == {"CATBOOST", "KNN", "LIGHTGBM", "RANDOMFOREST", "XGBOOST", "BLEND"}
    assert all(len(result["predictions"]) == 3069 for result in results(app).values())
    columns = set(pd.read_csv(SAMPLE / "test_data.csv").columns.str.lower())
    for name, result in results(app).items():
        assert result["importance"] is None if name == "KNN" else set(result["importance"].index) <= columns
    assert not any("COULD NOT EXPLAIN" in warning.value for warning in app.warning)
    assert any("GROUPS IN" in warning.value for warning in app.warning)


def test_results_stay_until_the_next_run():
    app = press_train(start(to_csv(make_data(200, 1, ["no", "yes"])), to_csv(make_data(50, 2))))
    assert_clean(app)
    before = results(app)

    app.sidebar.slider[0].set_value(2).run()
    assert_clean(app)
    assert results(app).keys() == before.keys()
    assert any("PRESS TRAIN AGAIN" in warning.value for warning in app.warning)

    app.sidebar.slider[0].set_value(1).run()
    assert not any("PRESS TRAIN AGAIN" in warning.value for warning in app.warning)
    assert any("CROSS VALIDATION REPORT" in text.value for text in app.markdown)


@pytest.mark.parametrize("labels", [["no", "yes"], ["high", "low", "mid"]])
def test_text_targets(labels):
    app = press_train(start(to_csv(make_data(200, 1, labels)), to_csv(make_data(50, 2))))
    assert_clean(app)
    assert all(set(result["predictions"]) <= set(labels) for result in results(app).values())


@pytest.mark.parametrize("balance_type", ["SMOTE", "RANDOM OVERSAMPLER"])
def test_balancing_works_with_text_columns(balance_type):
    app = start(to_csv(make_data(200, 1, ["no", "yes"])), to_csv(make_data(50, 2)))
    next(box for box in app.selectbox if box.label.startswith("DOWNSAMPLE")).select(balance_type).run()
    press_train(app)
    assert_clean(app)
    assert len(results(app)) == 6


def make_amounts(rows, seed, target=True):
    df = make_data(rows, seed)
    if target:
        df["price"] = df["income"] / 100000 + np.random.RandomState(seed).normal(0, 0.02, rows)
    return df


@pytest.mark.parametrize("metric", ["RMSE", "MAE"])
def test_regression_from_upload_to_predictions(metric):
    app = start(to_csv(make_amounts(200, 1)), to_csv(make_amounts(50, 2, target=False)))
    assert_clean(app)
    assert next(box for box in app.selectbox if box.label.startswith("WHICH METRIC")).options == ["RMSE", "MAE"]
    assert not any(box.label.startswith("DOWNSAMPLE") for box in app.selectbox)

    app = press_train(set_repeats(pick(app, "WHICH METRIC", metric), 1))
    assert_clean(app)
    assert len(results(app)) == 6
    scores = [result["score"] for result in results(app).values()]
    assert scores == sorted(scores)
    assert scores[0] < app.session_state["run"]["baseline"]["score"] / 2
    assert list(results(app)["LIGHTGBM"]["importance"].index)[0] == "income"
    assert not any("COULD NOT EXPLAIN" in warning.value for warning in app.warning)


def test_predictions_stay_in_the_range():
    app = start(to_csv(make_amounts(200, 1)), to_csv(make_amounts(50, 2, target=False)))
    app = next(box for box in app.checkbox if box.label.startswith("KEEP PREDICTIONS")).check().run()
    app.number_input[0].set_value(0.45)
    app = app.number_input[1].set_value(0.55).run()
    app = press_train(set_repeats(app, 1))
    assert_clean(app)
    for result in results(app).values():
        assert result["predictions"].min() >= 0.45 and result["predictions"].max() <= 0.55


def test_submission_keeps_the_original_names(monkeypatch):
    import funcs
    files = []
    real = funcs.make_submission
    monkeypatch.setattr(funcs, "make_submission", lambda *args: files.append(real(*args)) or files[-1])
    train = make_data(200, 1, ["No", "Yes"]).rename(columns={"id": "ID", "sold": "Sold", "income": "Income"})
    test = make_data(50, 2).rename(columns={"id": "ID", "income": "Income"})
    app = press_train(set_repeats(start(to_csv(train), to_csv(test)), 1))
    assert_clean(app)
    assert list(files[-1].columns) == ["ID", "Sold"]
    assert set(files[-1]["Sold"]) <= {"No", "Yes"}
    assert files[-1]["ID"].tolist() == test["ID"].tolist()


def test_split_by_area():
    rng = np.random.RandomState(0)
    train = make_amounts(300, 1).assign(x=rng.rand(300), y=rng.rand(300), city=rng.choice(["a", "b"], 300))
    test = make_amounts(50, 2, target=False).assign(x=rng.rand(50), y=rng.rand(50), city="a")
    train = train[[col for col in train.columns if col != "price"] + ["price"]]
    app = start(to_csv(train), to_csv(test))
    app = pick(app, "HOW SHOULD", "BY AREA")
    assert_clean(app)
    assert [next(box for box in app.selectbox if box.label.startswith(name)).value for name in ["FIRST COORD", "SECOND COORD"]] == ["x", "y"]
    app = press_train(set_repeats(app, 1))
    assert_clean(app)
    assert len(results(app)) == 6


def test_the_task_can_be_changed():
    train = make_data(200, 1).assign(sold=np.arange(200) % 5)
    app = start(to_csv(train), to_csv(make_data(50, 2)))
    task = next(box for box in app.selectbox if box.label.startswith("WHAT ARE YOU PREDICTING"))
    assert task.value == "CLASSIFICATION"
    app = task.select("REGRESSION").run()
    assert_clean(app)
    assert any("RMSE" in box.options for box in app.selectbox)

    app = start(to_csv(make_data(200, 1, ["no", "yes"])), to_csv(make_data(50, 2)))
    app = pick(app, "WHAT ARE YOU PREDICTING", "REGRESSION")
    assert not app.exception
    assert "NUMBERS ONLY" in app.error[0].value


def pick(app, label, value):
    return next(box for box in app.selectbox if box.label.startswith(label)).select(value).run()


def set_repeats(app, value):
    return next(slider for slider in app.slider if slider.label.startswith("REPEAT")).set_value(value).run()


@pytest.mark.parametrize("labels", [["no", "yes"], ["high", "low", "mid"]])
@pytest.mark.parametrize("metric", ["AUC", "LOG LOSS"])
def test_probability_metrics_rank_the_models_and_fill_the_file(labels, metric):
    app = set_repeats(start(to_csv(make_data(200, 1, labels)), to_csv(make_data(50, 2))), 1)
    app = press_train(pick(app, "WHICH METRIC", metric))
    assert_clean(app)
    scores = [result["score"] for result in results(app).values()]
    assert scores == sorted(scores, reverse=metric == "AUC")
    assert any("MARKED ON PROBABILITIES" in text.value for text in app.markdown)


def test_later_test_rows_get_a_date_split():
    train, test = make_data(200, 1, ["no", "yes"]), make_data(50, 2)
    test["signup_date"] = pd.date_range("2022-01-05", periods=50).strftime("%d/%m/%Y")
    app = press_train(set_repeats(start(to_csv(train), to_csv(test)), 1))
    assert_clean(app)
    assert any("SUGGESTED SPLIT: BY DATE" in text.value for text in app.markdown)
    assert all(len(result["truth"]) < 200 for result in results(app).values())


def test_repeated_ids_get_a_group_split():
    train = make_data(200, 1, ["no", "yes"])
    train["id"] = [f"c{i // 4}" for i in range(200)]
    app = press_train(set_repeats(start(to_csv(train), to_csv(make_data(50, 2))), 1))
    assert_clean(app)
    assert any("SUGGESTED SPLIT: BY GROUP" in text.value for text in app.markdown)


def train_with_coordinates(answer, seed, monkeypatch, balance_type="DEFAULT"):
    """Train on data whose latitude gives the target away. Returns the app and every column a model was given."""
    seen, fit_model = set(), funcs.fit_model

    def spy(name, params, model_seed, X, y):
        seen.update(X.columns)
        return fit_model(name, params, model_seed, X, y)

    monkeypatch.setattr(funcs, "fit_model", spy)
    train, test = make_data(200, 1, ["no", "yes"]), make_data(50, 2)
    rng = np.random.RandomState(seed)
    train["latitude"] = np.where(train["sold"] == "yes", 9.0, 6.0) + rng.rand(200)
    test["latitude"] = 6 + 4 * rng.rand(50)
    train["place"], test["place"] = rng.choice(["x", "y", "z"], 200), rng.choice(["x", "y", "z"], 50)
    app = set_repeats(start(to_csv(train), to_csv(test)), 1)
    app = pick(pick(app, "DO THE RULES ALLOW", answer), "DOWNSAMPLE", balance_type)
    if answer.startswith("NO"):
        banned = next(box for box in app.multiselect if box.label.startswith("KEEP THESE COLUMNS OUT"))
        assert banned.value == ["latitude"]
        app = banned.set_value(["latitude", "place"]).run()
    app = press_train(app)
    assert_clean(app)
    return app, seen


@pytest.mark.parametrize("balance_type", ["DEFAULT", "SMOTE"])
def test_columns_that_are_not_allowed_never_reach_a_model(balance_type, monkeypatch):
    one, seen = train_with_coordinates("NO, KEEP THEM OUT", 1, monkeypatch, balance_type)
    assert seen and not [col for col in seen if col.startswith(("latitude", "place"))]

    #other values in the banned columns must not move a single prediction
    two, _ = train_with_coordinates("NO, KEEP THEM OUT", 2, monkeypatch, balance_type)
    for name, result in results(one).items():
        assert np.array_equal(result["probabilities"], results(two)[name]["probabilities"])
        assert result["score"] == results(two)[name]["score"]
        if result["importance"] is not None:
            assert not {"latitude", "place"} & set(result["importance"].index)
    assert not {"latitude", "place"} & set(one.session_state["run"]["groups"].columns)

    #but they stay in the cleaned data
    assert any({"latitude", "place"} <= set(frame.value.columns) and "sold" in frame.value.columns for frame in one.dataframe[-4:])


def test_allowed_coordinates_are_used(monkeypatch):
    app, seen = train_with_coordinates("YES, USE THEM", 1, monkeypatch)
    assert "latitude" in seen
    assert list(results(app)["LIGHTGBM"]["importance"].index)[0] == "latitude"
