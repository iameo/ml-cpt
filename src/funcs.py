#streamlit
import streamlit as st

#computational and dataframe
import pandas as pd
import numpy as np

#plots
import matplotlib.pyplot as plt
import seaborn as sns
# import altair as alt

#sklearn - data, metrics and algos
from sklearn.model_selection import KFold, StratifiedKFold


#
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

import sklearn
import sklearn.metrics

from pathlib import Path
 

#tells train rows from test rows while the two files are cleaned together
MARKER = "mlcpt_marker"

#pandas 3 keeps text as "string", and mixed columns as "object"
TEXT = ["object", "string"]


def is_text(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


TARGET_NAMES = ["target", "claim", "prediction", "response"]
MAX_CLASSES = 50


#load a csv or excel file
def read_table(file):
    """Read an uploaded file. Raises ValueError if it cannot be read or holds no rows."""
    try:
        if str(getattr(file, "name", "")).lower().endswith(".xlsx"):
            table = pd.read_excel(file, engine="openpyxl")
        else:
            try:
                table = pd.read_csv(file)
            except UnicodeDecodeError: #ex: a csv saved by an older Excel
                file.seek(0)
                table = pd.read_csv(file, encoding="latin-1")
    except Exception as e:
        raise ValueError(f"COULD NOT READ {getattr(file, 'name', 'THE FILE')}: {e}")
    if table.empty:
        raise ValueError(f"{getattr(file, 'name', 'THE FILE')} HAS NO ROWS.")
    table.columns = [str(col).lower() for col in table.columns]
    return table.loc[:, ~table.columns.duplicated()]


def guess_target(train_cols, test_cols):
    """Prefer a well known name, then the last column that only the train file has."""
    for name in TARGET_NAMES:
        if name in train_cols:
            return name
    only_train = [col for col in train_cols if col not in test_cols]
    return only_train[-1] if only_train else train_cols[-1]


def encode_target(target):
    """Turn class labels, text or numbers, into 0, 1, 2...

    Returns (codes, classes), where classes[code] is the original label.
    Raises ValueError if the column does not look like classes.
    """
    if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
        if not (target == target.round()).all():
            raise ValueError("THE TARGET HOLDS FRACTIONS, SO IT IS NOT A SET OF CLASSES. ONLY CLASSIFICATION IS SUPPORTED.")
        target = target.astype(np.int64)
    elif target.map(type).nunique() > 1: #ex: numbers and text in one column
        target = target.astype(str)
    classes, codes = np.unique(target.to_numpy(), return_inverse=True)
    if len(classes) < 2:
        raise ValueError("THE TARGET HAS FEWER THAN TWO CLASSES.")
    if len(classes) > MAX_CLASSES:
        raise ValueError(f"THE TARGET HAS {len(classes)} DIFFERENT VALUES, SO IT DOES NOT LOOK LIKE CLASSES. ONLY CLASSIFICATION IS SUPPORTED.")
    return pd.Series(codes, index=target.index), classes


#f1 for the second class if there are two, or the average over all classes
def f1(y_true, y_pred, n_classes):
    return sklearn.metrics.f1_score(y_true, y_pred, average="binary" if n_classes == 2 else "macro")


#adapted from kaggle(@arjanso)
def reduce_mem_usage(props):
    """Shrink numeric columns to the smallest type that holds them.

    Missing values are left missing, so the missing data step can see them.
    Returns the smaller dataframe and the percentage of memory saved.
    """
    props = props.copy()
    start_mem_usg = props.memory_usage().sum()
    for col in props.columns:
        if not pd.api.types.is_numeric_dtype(props[col]) or pd.api.types.is_bool_dtype(props[col]):
            continue

        values = props[col].replace([np.inf, -np.inf], np.nan)
        present = values.dropna()
        if present.empty:
            continue
        mn, mx = present.min(), present.max()

        if len(present) == len(values) and (present == present.round()).all():
            int_types = [np.uint8, np.uint16, np.uint32, np.uint64] if mn >= 0 else [np.int8, np.int16, np.int32, np.int64]
            for int_type in int_types:
                if mn >= np.iinfo(int_type).min and mx <= np.iinfo(int_type).max:
                    props[col] = values.astype(int_type)
                    break
        elif max(abs(mn), abs(mx)) < 2**24: #float32 keeps about 7 digits
            props[col] = values.astype(np.float32)
        else:
            props[col] = values
    mem_saved = np.round(100 * (1 - props.memory_usage().sum() / start_mem_usg), 2)
    return props, mem_saved


#lower text, and leave missing values missing
def lower_text(series):
    def lower(value):
        if pd.isnull(value):
            return np.nan
        if isinstance(value, float) and value.is_integer():
            value = int(value) #a code read as 1053.0 in one file and "1053" in the other
        return str(value).lower()
    return series.map(lower)


DAY_FIRST = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y"]
MONTH_FIRST = ["%m/%d/%Y", "%m-%d-%Y", "%m.%d.%Y", "%m/%d/%y", "%m-%d-%y"]
TIMES = ["", " %H:%M", " %H:%M:%S"]


def best_date_format(text, formats):
    """Parse text with every format, and return the result that parses most values."""
    best = None
    for fmt in formats:
        for time in TIMES:
            parsed = pd.to_datetime(text, format=fmt + time, errors="coerce")
            if best is None or parsed.notnull().sum() > best.notnull().sum():
                best = parsed
    return best


def parse_date_column(series, day_first=True):
    """Read one date column, using a single day/month order for the whole column.

    Returns (values, kind). kind is "year" for plain years (values are numbers), "date" for
    dates, "ambiguous" for dates that read equally well day first or month first (day_first
    then decides), and None if the column does not look like dates (values are unchanged).
    """
    present = series.dropna()
    if present.empty:
        return series, None
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, "date"

    numbers_ = pd.to_numeric(present, errors="coerce")
    if numbers_.notnull().mean() > 0.5:
        numbers_ = pd.to_numeric(series, errors="coerce")
        if numbers_.dropna().between(1000, 2200).all():
            return numbers_, "year"
        if numbers_.dropna().between(10000101, 22001231).all():
            text = numbers_.map(lambda v: "" if pd.isnull(v) else str(int(v)))
            parsed = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
            if parsed.notnull().sum() > len(present) / 2:
                return parsed, "date"
        return series, None

    text = series.where(series.isnull(), series.astype(str).str.strip())
    if not text.dropna().str.match(r"\d{4}\D").all(): #a leading year leaves no doubt about the order
        day = best_date_format(text, DAY_FIRST)
        month = best_date_format(text, MONTH_FIRST)
        days, months = day.notnull().sum(), month.notnull().sum()
        if max(days, months) > len(present) / 2:
            if days == months:
                return (day if day_first else month), ("date" if day.equals(month) else "ambiguous")
            return (day if days > months else month), "date"

    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    if parsed.notnull().sum() > len(present) / 2:
        return parsed.dt.tz_localize(None), "date"
    return series, None


#split parsed datetime columns into features
def date_parser_v1(df, date_cols):
    for feat in date_cols:
        df[feat +'_year'] = df[feat].dt.year
        df[feat +'_day'] = df[feat].dt.day
        df[feat +'_month'] = df[feat].dt.month
        df[feat +'_hr'] = df[feat].dt.hour
        df[feat +'_min'] = df[feat].dt.minute
        df[feat +'_secs'] = df[feat].dt.second
    return df.drop(columns=date_cols)


#catch columns with 'date' in its name; one of the few methods\
#to catch datetime columns in our dataframe
def date_catcher(dataframe):
    cols = [col for col in dataframe.columns if 'date' in col.lower()]
    return cols


def id_catcher(dataframe):
    df_cols = dataframe.columns
    cols = [col if "id" in col.lower() else df_cols[0] for col in df_cols]
    return cols


#show a plot, then free its memory
def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


def check_relationship(cols, target, dataframe):
    #plot first 20 features that meets the condition
    df_shape = dataframe.shape[0]
    if df_shape >= 1000:
        n = 200 #use 200 rows to find relationship
    else:
        n = df_shape/5 if df_shape >= 500 else 200

    for feat in cols[:20]:
        #do not plot target against target or IDs against target(too many unique values)
        if feat.lower() == target.lower() or "id" in feat.lower() or feat == MARKER or len(set(dataframe[feat])) >= int(n/4) or dataframe[feat].is_unique or dataframe[feat].is_monotonic_increasing:
            continue
        else:
            try:
                feat_target_plot, r_ax = plt.subplots()
                sns.barplot(data = dataframe, x=feat, y=target, ax=r_ax)
                r_ax.tick_params(axis="x", labelrotation=90, labelsize=6)
            except Exception as e:
                st.write("EXCEPTION: ", str(e))
            else:
                show_plot(feat_target_plot)


def remove_features(dataframe, cols):
    cols = list(cols)
    dataframe = dataframe.drop(cols, axis=1)
    return dataframe




#fill missing data with values learned from the train rows only
def fill_missing(train, test, how):
    """MODE fills every column with its most common value. MEDIAN and MEAN do so for
    text columns only, and fill each numeric column with its own median or mean."""
    fill = {}
    for col in train.columns:
        present = train[col].dropna()
        if present.empty:
            continue
        if how != "MODE" and pd.api.types.is_numeric_dtype(present):
            fill[col] = present.median() if how == "MEDIAN" else present.mean()
        else:
            fill[col] = present.mode().iloc[0]
    return train.fillna(fill), test.fillna(fill)


#keep the most common categories, so one column cannot become a thousand dummies
def group_rare(train, test, top):
    """Turn every category outside the top ones of the train rows into "other".

    Returns train, test and the names of the columns that changed.
    """
    train, test = train.copy(), test.copy()
    grouped = []
    for col in train.select_dtypes(include=TEXT).columns:
        counts = train[col].value_counts()
        if len(counts) <= top:
            continue
        common = counts.index[:top]
        train[col] = train[col].where(train[col].isin(common), "other")
        test[col] = test[col].where(test[col].isin(common), "other")
        grouped.append(col)
    return train, test, grouped


#which column each dummy came from, so scores can be added up per column
def dummy_sources(features):
    sources = {}
    for col in features.columns:
        if is_text(features[col]):
            sources.update({f"{col}_{value}": col for value in features[col].dropna().unique()})
        else:
            sources[col] = col
    return sources


#remove features a model cannot learn from
def remove_mono_unique(dataframe, keep=()):
    """Drop constant columns, and columns that only number or name the rows.

    A numeric column with no repeated values, such as an income, is a normal feature and
    stays. Whole numbers go only if they are unique and in order, like a row number.
    Returns the dataframe and the list of dropped columns.
    """
    dropped = []
    for col in dataframe.columns:
        if col in keep:
            continue
        values = dataframe[col]
        constant = values.nunique(dropna=False) <= 1
        text_id = is_text(values) and values.is_unique
        row_number = pd.api.types.is_integer_dtype(values) and values.is_unique and values.is_monotonic_increasing
        if constant or text_id or row_number:
            dropped.append(col)
    return dataframe.drop(columns=dropped), dropped


#feature scaling
def feature_scaling(train, test):
    SCALER = ["STANDARDSCALER", "MIN-MAX SCALER"]
    scaler_option = st.selectbox("SCALE DATA USING: ", SCALER)
    if scaler_option == SCALER[0]:
        from sklearn.preprocessing import StandardScaler
        ss = StandardScaler()
        train_scaled = pd.DataFrame(ss.fit_transform(train), columns=train.columns)
        test_scaled = pd.DataFrame(ss.transform(test), columns=test.columns)
    elif scaler_option == SCALER[1]:
        from sklearn.preprocessing import MinMaxScaler
        mm = MinMaxScaler()
        train_scaled = pd.DataFrame(mm.fit_transform(train), columns=train.columns)
        test_scaled = pd.DataFrame(mm.transform(test), columns=test.columns)
    else:
        st.write("NO SCALER METHOD SELECTED")
    return train_scaled, test_scaled


#gentle settings, as small datasets are easy to overfit
DEFAULT_PARAMS = {
    "CATBOOST": {"learning_rate": 0.04, "max_depth": 5},
    "KNN": {"K": 5},
    "LIGHTGBM": {"learning_rate": 0.04, "max_depth": 5},
    "RANDOMFOREST": {"max_depth": 10},
    "XGBOOST": {"learning_rate": 0.05, "max_depth": 3},
}

#the blend averages the probabilities of these models
BLEND = "BLEND"
BLEND_OF = ["CATBOOST", "LIGHTGBM", "RANDOMFOREST"]


#set parameter
def model_parameter(classifier):
    default = DEFAULT_PARAMS[classifier]
    param = dict()
    if "learning_rate" in default:
        param["learning_rate"] = st.sidebar.slider('LEARNING_RATE', 0.01, 1.0, default["learning_rate"], step=0.01)
    if "max_depth" in default:
        deepest = 10 if classifier == "CATBOOST" else 40
        param["max_depth"] = st.sidebar.slider('MAX_DEPTH', 1, deepest, default["max_depth"], step=1)
    if "K" in default:
        param["K"] = st.sidebar.slider('n_neighbor', 1, 50, default["K"], step=1)
    return param


def build_model(classifier, params, seed, cat_features=None):
    if classifier == "CATBOOST":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=400, learning_rate=params["learning_rate"], depth=params["max_depth"],\
            cat_features=cat_features, random_state=seed, silent=True, allow_writing_files=False)
    if classifier == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=params["K"])
    if classifier == "LIGHTGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150, learning_rate=params["learning_rate"], max_depth=params["max_depth"],\
            num_leaves=15, n_jobs=-1, random_state=seed, verbose=-1)
    if classifier == "RANDOMFOREST":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(max_depth=params["max_depth"], n_jobs=-1, random_state=seed)
    if classifier == "XGBOOST":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150, learning_rate=params["learning_rate"], max_depth=params["max_depth"],\
            n_jobs=-1, random_state=seed)
    raise ValueError(f"UNKNOWN MODEL: {classifier}")


def text_columns(X):
    return [col for col in X.columns if is_text(X[col])]


def model_input(X):
    """Plain arrays, as XGBoost refuses column names with [, ] or <. CatBoost's text columns need the dataframe."""
    return X if text_columns(X) else X.to_numpy()


def fit_model(name, params, seed, X, y):
    """Fit one model. Returns it with the codes of the classes it saw."""
    seen, y_seen = np.unique(y, return_inverse=True) #a very rare class can be missing from a fold
    model = build_model(name, params, seed, cat_features=text_columns(X) or None)
    model.fit(model_input(X), y_seen)
    return model, seen


def class_probabilities(model, seen, X, n_classes):
    out = np.zeros((len(X), n_classes))
    out[:, seen] = model.predict_proba(model_input(X))
    return out


def make_folds(y, seed, n_folds=5):
    """Split the rows into folds with equal class shares. Returns the fold number of each row."""
    smallest = np.bincount(y).min()
    if smallest >= 2:
        splitter = StratifiedKFold(min(n_folds, smallest), shuffle=True, random_state=seed)
    else:
        splitter = KFold(min(n_folds, len(y)), shuffle=True, random_state=seed)
    folds = np.zeros(len(y), dtype=int)
    for number, (_, held_out) in enumerate(splitter.split(np.zeros(len(y)), y)):
        folds[held_out] = number
    return folds


def cross_validate(name, params, X, y, test, folds, seed, n_classes, balance_type="DEFAULT"):
    """Predict each fold with a model trained on the other folds, then train on every row.

    Returns the probabilities for the train rows (each from a model that never saw the row),
    the probabilities for the test file, and the final model.
    """
    y = np.asarray(y)
    unbalanced = False

    def fit(rows):
        nonlocal unbalanced
        X_fit, y_fit = X[rows], y[rows]
        #balance only the rows we train on; the held-out rows must stay real
        if balance_type != "DEFAULT":
            try:
                X_fit, y_fit = make_sampler(balance_type, seed).fit_resample(X_fit, y_fit)
            except ValueError: #ex: a class with too few rows for SMOTE
                unbalanced = True
        return fit_model(name, params, seed, X_fit, y_fit)

    held_out = np.zeros((len(y), n_classes))
    for fold in np.unique(folds):
        rows = folds == fold
        held_out[rows] = class_probabilities(*fit(~rows), X[rows], n_classes)
    model, seen = fit(np.ones(len(y), dtype=bool))
    return {"held_out": held_out, "test": class_probabilities(model, seen, test, n_classes), "model": model, "unbalanced": unbalanced}


def blend(runs):
    """Average the probabilities of several cross validated models."""
    return {
        "held_out": np.mean([run["held_out"] for run in runs], axis=0),
        "test": np.mean([run["test"] for run in runs], axis=0),
        "unbalanced": any(run["unbalanced"] for run in runs),
    }


def best_cutoff(y_true, probability):
    """The probability above which calling a row class 1 gives the best F1."""
    cutoffs = np.unique(np.quantile(probability, np.linspace(0.01, 0.99, 99)))
    scores = [sklearn.metrics.f1_score(y_true, probability >= cutoff) for cutoff in cutoffs]
    return float(cutoffs[int(np.argmax(scores))])


def score_run(run, y, folds, classes, tune_cutoff=False):
    """Turn probabilities into classes and score them on the held-out rows.

    With two classes and tune_cutoff, each fold is scored with a cutoff picked on the
    other folds, so the score is fair. The test file gets the cutoff picked on every row.
    """
    y = np.asarray(y)
    held_out, test = run["held_out"], run["test"]
    guess, predicted, cutoff = held_out.argmax(axis=1), test.argmax(axis=1), None
    if tune_cutoff and len(classes) == 2:
        for fold in np.unique(folds):
            rows = folds == fold
            guess[rows] = held_out[rows, 1] >= best_cutoff(y[~rows], held_out[~rows, 1])
        cutoff = best_cutoff(y, held_out[:, 1])
        predicted = (test[:, 1] >= cutoff).astype(int)

    by_fold = [f1(y[folds == fold], guess[folds == fold], len(classes)) for fold in np.unique(folds)]
    return {
        "truth": y,
        "guess": guess,
        "cutoff": cutoff,
        "predictions": classes[predicted], #back to the original labels
        "accuracy": sklearn.metrics.accuracy_score(y, guess),
        "f1": f1(y, guess, len(classes)),
        "f1_by_fold": by_fold,
        "report": sklearn.metrics.classification_report(y, guess, labels=range(len(classes)),\
            target_names=[str(label) for label in classes], zero_division=0),
        "unbalanced": run["unbalanced"],
    }


def column_importance(model, X, sources, seed, max_rows=500):
    """How much each column moves the predictions, as a share of 100, from SHAP values.

    sources says which column each feature came from, so dummies are added up.
    """
    import shap
    rows = X.sample(min(max_rows, len(X)), random_state=seed)
    data = model_input(rows)
    if text_columns(rows):
        from catboost import Pool
        data = Pool(rows, cat_features=text_columns(rows))
    values = np.asarray(shap.TreeExplainer(model).shap_values(data))
    if values.ndim == 2:
        values = values[:, :, None] #one output for two classes
    columns = pd.Index([sources.get(col, col) for col in rows.columns])
    totals = {col: np.abs(values[:, columns == col].sum(axis=1)).mean() for col in columns.unique()}
    totals = pd.Series(totals)
    return (100 * totals / max(totals.sum(), 1e-12)).sort_values(ascending=False)


def group_columns(features, most=10):
    """The columns that split the rows into a few groups."""
    return features[[col for col in features.columns if 2 <= features[col].nunique() <= most]].reset_index(drop=True)


def scores_by_group(groups, truth, guess, n_classes, smallest=30):
    """Score each group of rows on its own. Groups with fewer rows than smallest are left out."""
    def percent(values):
        return 100 * values.mean() if len(values) else np.nan

    table = {}
    for group in sorted(groups.dropna().unique(), key=str):
        rows = (groups == group).to_numpy()
        if rows.sum() < smallest:
            continue
        y, called = truth[rows], guess[rows]
        if n_classes == 2:
            table[str(group)] = {"rows": rows.sum(), "really positive (%)": percent(y == 1), "predicted positive (%)": percent(called == 1),
                                 "found (%)": percent(called[y == 1] == 1), "false alarms (%)": percent(called[y == 0] == 1)}
        else:
            table[str(group)] = {"rows": rows.sum(), "accuracy (%)": percent(y == called)}
    return pd.DataFrame(table).T


def biggest_gap(table):
    """The widest difference between two groups in how often the model is right."""
    checks = [col for col in ["found (%)", "false alarms (%)", "accuracy (%)"] if col in table]
    if len(table) < 2:
        return 0.0
    return float((table[checks].max() - table[checks].min()).max())


#put the ID and target back next to the cleaned features
def with_id_and_target(features, id_name=None, ids=None, target_name=None, labels=None):
    out = features.reset_index(drop=True)
    if ids is not None:
        out.insert(0, id_name, np.asarray(ids))
    if labels is not None:
        out[target_name] = labels
    return out


BALANCE_OPTS = ["DEFAULT", "SMOTE", "RANDOM OVERSAMPLER", "RANDOM UNDERSAMPLER"]


def make_sampler(balance_type, seed):
    if balance_type == "SMOTE":
        return SMOTE(random_state=seed)
    if balance_type == "RANDOM OVERSAMPLER":
        return RandomOverSampler(random_state=seed)
    return RandomUnderSampler(random_state=seed)


def balance_out(balance_type, train, target, seed):
    """Balance the classes of the rows given, for the balanced download."""
    if balance_type == "DEFAULT":
        return train, target
    try:
        return make_sampler(balance_type, seed).fit_resample(train, target)
    except ValueError as e: #ex: a class with too few rows for SMOTE
        st.warning(f"COULD NOT BALANCE WITH {balance_type}, USING THE DATA AS IT IS: {e}")
        return train, target


def download_csv(dataframe, name, info):
    #on_click="ignore": saving a file should not run the app again
    st.download_button(info, dataframe.to_csv(index=False), file_name=name, mime="text/csv", on_click="ignore")


def get_content(path):
    """Read a file that sits next to the src folder, such as the README."""
    return (Path(__file__).parent.parent / path).read_text(encoding="utf-8")
