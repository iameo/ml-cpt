"""Run the whole app, from the upload to the predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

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


def test_a_target_that_is_not_classes_shows_a_message():
    train = make_data(200, 1).assign(sold=np.linspace(0, 1, 200))
    app = start(to_csv(train), to_csv(make_data(50, 2)))
    assert not app.exception
    assert "ONLY CLASSIFICATION IS SUPPORTED" in app.error[0].value
