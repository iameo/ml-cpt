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
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, StratifiedGroupKFold


#
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

import sklearn
import sklearn.metrics

import re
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
    names = [str(col) for col in table.columns]
    table.columns = [name.lower() for name in names]
    table = table.loc[:, ~table.columns.duplicated()]
    #the submission file needs the names as they were. If two differ only in case, the first is the one kept
    table.attrs["names"] = {name.lower(): name for name in reversed(names)}
    return table


def guess_target(train_cols, test_cols):
    """Prefer a well known name, then the last column that only the train file has."""
    for name in TARGET_NAMES:
        if name in train_cols:
            return name
    only_train = [col for col in train_cols if col not in test_cols]
    return only_train[-1] if only_train else train_cols[-1]


TASKS = ["CLASSIFICATION", "REGRESSION"]


def guess_task(target):
    """Numbers with fractions, or with many different values, are amounts to predict. The rest are classes."""
    target = target.dropna()
    if not pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target):
        return "CLASSIFICATION"
    return "REGRESSION" if (target != target.round()).any() or target.nunique() > 20 else "CLASSIFICATION"


def numeric_target(target):
    """The target as amounts. Raises ValueError if it is text, or always the same."""
    numbers = pd.to_numeric(target, errors="coerce").astype(float)
    if not np.isfinite(numbers).all():
        raise ValueError("REGRESSION NEEDS A TARGET MADE OF NUMBERS ONLY. CHOOSE CLASSIFICATION, OR ANOTHER TARGET.")
    if numbers.nunique() < 2:
        raise ValueError("THE TARGET HAS THE SAME VALUE IN EVERY ROW.")
    return numbers


def encode_target(target):
    """Turn class labels, text or numbers, into 0, 1, 2...

    Returns (codes, classes), where classes[code] is the original label.
    Raises ValueError if the column does not look like classes.
    """
    if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
        if (target == target.round()).all():
            target = target.astype(np.int64)
    elif target.map(type).nunique() > 1: #ex: numbers and text in one column
        target = target.astype(str)
    classes, codes = np.unique(target.to_numpy(), return_inverse=True)
    if len(classes) < 2:
        raise ValueError("THE TARGET HAS FEWER THAN TWO CLASSES.")
    if len(classes) > MAX_CLASSES:
        raise ValueError(f"THE TARGET HAS {len(classes)} DIFFERENT VALUES, SO IT DOES NOT LOOK LIKE CLASSES. CHOOSE REGRESSION TO PREDICT AN AMOUNT.")
    return pd.Series(codes, index=target.index), classes


def _f1(y, probability, guess):
    #f1 for the second class if there are two, or the average over all classes
    return sklearn.metrics.f1_score(y, guess, average="binary" if probability.shape[1] == 2 else "macro", zero_division=0)


def _accuracy(y, probability, guess):
    return sklearn.metrics.accuracy_score(y, guess)


def _auc(y, probability, guess):
    n_classes = probability.shape[1]
    if len(np.unique(y)) < n_classes:
        return np.nan #a class is missing, so there is nothing to rank against
    if n_classes == 2:
        return sklearn.metrics.roc_auc_score(y, probability[:, 1])
    return sklearn.metrics.roc_auc_score(y, probability, multi_class="ovr", average="macro", labels=range(n_classes))


def _log_loss(y, probability, guess):
    return sklearn.metrics.log_loss(y, probability, labels=range(probability.shape[1]))


def _rmse(y, predicted, guess):
    return float(np.sqrt(np.mean((y - predicted[:, 0]) ** 2)))


def _mae(y, predicted, guess):
    return float(np.mean(np.abs(y - predicted[:, 0])))


#on: whether the competition marks the classes or the probabilities you submit
METRICS = {
    "F1": {"score": _f1, "on": "classes", "lower_is_better": False},
    "ACCURACY": {"score": _accuracy, "on": "classes", "lower_is_better": False},
    "AUC": {"score": _auc, "on": "probabilities", "lower_is_better": False},
    "LOG LOSS": {"score": _log_loss, "on": "probabilities", "lower_is_better": True},
    "RMSE": {"score": _rmse, "on": "amounts", "lower_is_better": True},
    "MAE": {"score": _mae, "on": "amounts", "lower_is_better": True},
}


def show_score(metric, value):
    if np.isnan(value):
        return "-"
    if METRICS[metric]["on"] == "amounts":
        return f"{value:.4g}" #in the units of the target
    return f"{value:.3f}" if metric == "LOG LOSS" else f"{value*100:.1f}"


def metrics_for(task):
    return [name for name, metric in METRICS.items() if (metric["on"] == "amounts") == (task == "REGRESSION")]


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


#catch columns that look like coordinates, which some competitions ban from the model
def coordinate_catcher(cols):
    exact = {"lat", "latitude", "lon", "lng", "longitude", "coord", "coords", "coordinates", "geohash", "easting", "northing"}
    words = {col: set(re.split(r"[^a-z]+", col.lower())) for col in cols}
    if any("lat" in found for found in words.values()):
        exact.add("long") #on its own, "long" is just a word
    if {"x", "y"} <= {col.lower() for col in cols}:
        exact |= {"x", "y"}
    return [col for col in cols if words[col] & exact or col.lower().endswith(("latitude", "longitude"))]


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


SCALER = ["STANDARDSCALER", "MIN-MAX SCALER"]


#feature scaling
def feature_scaling(train, test, scaler_option):
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    scaler = StandardScaler() if scaler_option == SCALER[0] else MinMaxScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train), columns=train.columns)
    test_scaled = pd.DataFrame(scaler.transform(test), columns=test.columns)
    return train_scaled, test_scaled


def prepare(train, test, how="MODE", top=20, scaler_option=SCALER[0]):
    """Fill, group, encode and scale, learning everything from the train rows only.

    Returns (train, test) twice: with dummies, and with text columns as they are, for CatBoost.
    """
    train, test = fill_missing(train.reset_index(drop=True), test.reset_index(drop=True), how)
    #a column can be empty in these train rows, which leaves nothing to fill it with
    blank = {col: "missing" if is_text(train[col]) else 0 for col in train.columns}
    train, test = train.fillna(blank), test.fillna(blank)
    text = train.copy(), test.copy()
    for part in text:
        for col in text_columns(part):
            part[col] = part[col].astype(str)

    train, test, _ = group_rare(train, test, top)
    dummies = pd.get_dummies(pd.concat([train, test], axis=0), drop_first=True)
    dummies = feature_scaling(dummies.iloc[:len(train)], dummies.iloc[len(train):], scaler_option)
    return dummies, text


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


def build_model(classifier, params, seed, cat_features=None, regression=False):
    """A classifier, or its regression twin. params["aim"] is "MAE" when the model should aim for the middle value, not the average."""
    middle = regression and params.get("aim") == "MAE"
    if classifier == "CATBOOST":
        from catboost import CatBoostClassifier, CatBoostRegressor
        kind = CatBoostRegressor if regression else CatBoostClassifier
        return kind(iterations=400, learning_rate=params["learning_rate"], depth=params["max_depth"],\
            cat_features=cat_features, random_state=seed, silent=True, allow_writing_files=False, **({"loss_function": "MAE"} if middle else {}))
    if classifier == "KNN":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        return (KNeighborsRegressor if regression else KNeighborsClassifier)(n_neighbors=params["K"])
    if classifier == "LIGHTGBM":
        from lightgbm import LGBMClassifier, LGBMRegressor
        kind = LGBMRegressor if regression else LGBMClassifier
        return kind(n_estimators=150, learning_rate=params["learning_rate"], max_depth=params["max_depth"],\
            num_leaves=15, n_jobs=-1, random_state=seed, verbose=-1, **({"objective": "mae"} if middle else {}))
    if classifier == "RANDOMFOREST":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        #a third of the columns per split keeps the trees different, as the classifier does by itself
        kind, extra = (RandomForestRegressor, {"max_features": 1/3}) if regression else (RandomForestClassifier, {})
        return kind(max_depth=params["max_depth"], n_jobs=-1, random_state=seed, **extra)
    if classifier == "XGBOOST":
        from xgboost import XGBClassifier, XGBRegressor
        kind = XGBRegressor if regression else XGBClassifier
        return kind(n_estimators=150, learning_rate=params["learning_rate"], max_depth=params["max_depth"],\
            n_jobs=-1, random_state=seed, **({"objective": "reg:absoluteerror"} if middle else {}))
    raise ValueError(f"UNKNOWN MODEL: {classifier}")


def text_columns(X):
    return [col for col in X.columns if is_text(X[col])]


def model_input(X):
    """Plain arrays, as XGBoost refuses column names with [, ] or <. CatBoost's text columns need the dataframe."""
    return X if text_columns(X) else X.to_numpy()


def is_amount(y):
    """Classes are always coded as whole numbers, and amounts kept as fractions."""
    return np.asarray(y).dtype.kind == "f"


def fit_model(name, params, seed, X, y):
    """Fit one model. Returns it with the codes of the classes it saw, or None if y holds amounts."""
    if is_amount(y):
        model = build_model(name, params, seed, cat_features=text_columns(X) or None, regression=True)
        return model.fit(model_input(X), y), None
    seen, y_seen = np.unique(y, return_inverse=True) #a very rare class can be missing from a fold
    model = build_model(name, params, seed, cat_features=text_columns(X) or None)
    model.fit(model_input(X), y_seen)
    return model, seen


def predict_rows(model, seen, X, n_classes):
    """One column of probabilities per class, or a single column of amounts for regression."""
    if seen is None:
        return np.asarray(model.predict(model_input(X)), dtype=float).reshape(-1, 1)
    out = np.zeros((len(X), n_classes))
    out[:, seen] = model.predict_proba(model_input(X))
    return out


SPLITS = ["RANDOM", "BY GROUP", "BY DATE", "BY AREA"]


def area_groups(one, other, cells=8):
    """Cut a map into square-ish areas, so neighbours can stay together. Returns the area of each row."""
    def cut(values):
        return pd.cut(pd.to_numeric(values, errors="coerce"), cells, labels=False)
    first, second = cut(one).reset_index(drop=True), cut(other).reset_index(drop=True)
    areas = first.astype("Int64").astype(str) + "-" + second.astype("Int64").astype(str)
    return areas.where(first.notnull() & second.notnull(), None)


def make_splits(y, kind="RANDOM", values=None, seed=0, n_folds=5):
    """Decide which rows train and which are held out. Returns a list of (train rows, held-out rows).

    RANDOM keeps the class shares equal in every fold.
    BY GROUP never puts rows with the same value on both sides, such as one customer's rows.
    BY AREA is BY GROUP with the areas from area_groups().
    BY DATE always trains on the past and scores on what came next, so the oldest rows are never scored.
    """
    y = np.asarray(y)
    rows = np.arange(len(y))
    if kind == "BY DATE":
        dates = pd.Series(np.asarray(values))
        order = dates.rank(method="dense").fillna(0) #rows with no date count as the oldest
        blocks = pd.qcut(order, n_folds + 1, labels=False, duplicates="drop").to_numpy() #one date never spans two blocks
        found = np.unique(blocks)
        if len(found) < 3:
            raise ValueError("TOO FEW DIFFERENT DATES TO SPLIT BY DATE.")
        return [(rows[blocks < block], rows[blocks == block]) for block in found[1:]]

    if kind in ["BY GROUP", "BY AREA"]:
        groups = pd.Series(np.asarray(values, dtype=object))
        alone = "no group, row " + groups.index.astype(str).to_series(index=groups.index)
        groups = groups.where(groups.notnull(), alone).astype(str)
        if groups.nunique() < 2:
            raise ValueError("THERE IS ONLY ONE GROUP, SO IT CANNOT BE SPLIT.")
        n_folds = min(n_folds, groups.nunique())
        if is_amount(y) or np.bincount(y).min() < 2:
            splitter = GroupKFold(n_folds, shuffle=True, random_state=seed)
        else:
            splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(rows, y, groups))
        return [(train, held_out) for train, held_out in splits if len(held_out)]

    smallest = 0 if is_amount(y) else np.bincount(y).min()
    if smallest >= 2:
        splitter = StratifiedKFold(min(n_folds, smallest), shuffle=True, random_state=seed)
    else:
        splitter = KFold(min(n_folds, len(y)), shuffle=True, random_state=seed)
    return list(splitter.split(rows, y))


def suggest_split(ids, dates):
    """Pick the split that looks like the competition's own. dates maps names to (train, test) values.

    Returns (kind, column, reason).
    """
    for col, (train, test) in dates.items():
        train, test = train.dropna(), test.dropna()
        if len(train) and len(test) and test.min() >= train.max() and train.nunique() >= 6:
            return "BY DATE", col, f"every test row comes after the train rows in {col}"
    if ids is not None and ids.nunique() < len(ids.dropna()):
        return "BY GROUP", ids.name, f"the same {ids.name} appears on several train rows"
    return "RANDOM", None, "the rows look independent of each other"


def fit_balanced(name, params, X, y, seed, balance_type="DEFAULT"):
    """Balance the rows given, then fit. Only ever pass rows the model may learn from.

    Returns the model, the classes it saw, and whether the balancing failed.
    """
    failed = False
    if balance_type != "DEFAULT":
        try:
            X, y = make_sampler(balance_type, seed).fit_resample(X, y)
        except ValueError: #ex: a class with too few rows for SMOTE
            failed = True
    return (*fit_model(name, params, seed, X, y), failed)


def uses_text(name, balance_type):
    #SMOTE mixes rows, which only works on numbers
    return name == "CATBOOST" and balance_type != "SMOTE"


def cross_validate(name, params, y, repeats, full, n_classes, balance_type="DEFAULT"):
    """Predict held-out rows with models that never saw them, then train on every row.

    repeats is a list of {"seed", "splits", "data"}, where data holds what prepare() returned for each split.
    full is what prepare() returned for all train rows and the test file.
    Returns one set of held-out probabilities per repeat (rows that were never held out stay empty),
    and the test probabilities averaged over the repeats.
    """
    y, form = np.asarray(y), int(uses_text(name, balance_type))
    held_out, test, failed, model = [], [], False, None
    for repeat in repeats:
        out = np.full((len(y), n_classes), np.nan)
        for (train_rows, held_rows), data in zip(repeat["splits"], repeat["data"]):
            X, X_held = data[form]
            fitted, seen, unbalanced = fit_balanced(name, params, X, y[train_rows], repeat["seed"], balance_type)
            out[held_rows] = predict_rows(fitted, seen, X_held, n_classes)
            failed = failed or unbalanced
        held_out.append(out)
        X, X_test = full[form]
        fitted, seen, unbalanced = fit_balanced(name, params, X, y, repeat["seed"], balance_type)
        test.append(predict_rows(fitted, seen, X_test, n_classes))
        failed = failed or unbalanced
        model = model or fitted
    return {"held_out": held_out, "test": np.mean(test, axis=0), "model": model, "unbalanced": failed}


def baseline(y, repeats, n_test, n_classes, metric="F1"):
    """A model that ignores every column and answers with the class shares, or the usual amount. A real model must beat it."""
    y = np.asarray(y)

    def answer(rows):
        if is_amount(y):
            return np.median(rows) if metric == "MAE" else rows.mean()
        return np.bincount(rows, minlength=n_classes) / len(rows)

    held_out = []
    for repeat in repeats:
        out = np.full((len(y), n_classes), np.nan)
        for train_rows, held_rows in repeat["splits"]:
            out[held_rows] = answer(y[train_rows])
        held_out.append(out)
    return {"held_out": held_out, "test": np.tile(answer(y), (n_test, 1)), "unbalanced": False}


def blend(runs):
    """Average the probabilities of several cross validated models."""
    return {
        "held_out": [np.mean(parts, axis=0) for parts in zip(*[run["held_out"] for run in runs])],
        "test": np.mean([run["test"] for run in runs], axis=0),
        "unbalanced": any(run["unbalanced"] for run in runs),
    }


def best_cutoff(y_true, probability, metric="F1"):
    """The probability above which calling a row class 1 gives the best score."""
    cutoffs = np.unique(np.quantile(probability, np.linspace(0.01, 0.99, 99)))
    cutoffs = np.append(cutoffs, 1.01) #calling no row class 1 can be best, for accuracy on rare classes
    both = np.column_stack([1 - probability, probability])
    scores = [METRICS[metric]["score"](y_true, both, (probability >= cutoff).astype(int)) for cutoff in cutoffs]
    return float(cutoffs[int(np.argmax(scores))])


def call_classes(probability, y, splits, metric, tune_cutoff):
    """Turn held-out probabilities into classes. A tuned cutoff is picked on the other folds, so the score is fair."""
    guess = np.nan_to_num(probability).argmax(axis=1)
    if tune_cutoff and len(splits) > 1:
        for number, (_, held_rows) in enumerate(splits):
            others = np.concatenate([rows for other, (_, rows) in enumerate(splits) if other != number])
            guess[held_rows] = probability[held_rows, 1] >= best_cutoff(y[others], probability[others, 1], metric)
    return guess


def score_amounts(run, y, repeats, metric, limits=None):
    """Score held-out amounts. limits is (lowest, highest) if predictions must stay in a range."""
    y, score = np.asarray(y), METRICS[metric]["score"]

    def keep(values):
        return values if limits is None else np.clip(values, *limits)

    by_fold = [score(y[rows], keep(held_out[rows]), None) for repeat, held_out in zip(repeats, run["held_out"]) for _, rows in repeat["splits"]]
    predicted = keep(np.mean(run["held_out"], axis=0))
    rows = np.flatnonzero(~np.isnan(predicted[:, 0]))
    return {
        "rows": rows,
        "truth": y[rows],
        "guess": predicted[rows, 0],
        "cutoff": None,
        "predictions": keep(run["test"])[:, 0],
        "score": score(y[rows], predicted[rows], None),
        "by_fold": np.array(by_fold),
        "r2": sklearn.metrics.r2_score(y[rows], predicted[rows, 0]),
        "unbalanced": False,
    }


def score_run(run, y, repeats, classes, metric="F1", tune_cutoff=False):
    """Score the held-out rows with the metric, and turn the test probabilities into a submission.

    The final model averages over the repeats, so the score is for the averaged probabilities too.
    """
    y, score = np.asarray(y), METRICS[metric]["score"]
    tune_cutoff = tune_cutoff and len(classes) == 2 and METRICS[metric]["on"] == "classes"

    #one score per fold and repeat, to see how much the score moves
    by_fold = []
    for repeat, probability in zip(repeats, run["held_out"]):
        guess = call_classes(probability, y, repeat["splits"], metric, tune_cutoff)
        by_fold += [score(y[rows], probability[rows], guess[rows]) for _, rows in repeat["splits"]]

    probability = np.mean(run["held_out"], axis=0)
    rows = np.flatnonzero(~np.isnan(probability[:, 0]))
    guess = call_classes(probability, y, repeats[0]["splits"], metric, tune_cutoff)[rows]
    cutoff = best_cutoff(y[rows], probability[rows, 1], metric) if tune_cutoff else None
    predicted = (run["test"][:, 1] >= cutoff).astype(int) if tune_cutoff else run["test"].argmax(axis=1)
    return {
        "rows": rows,
        "truth": y[rows],
        "guess": guess,
        "cutoff": cutoff,
        "predictions": classes[predicted], #back to the original labels
        "probabilities": run["test"],
        "score": score(y[rows], probability[rows], guess),
        "by_fold": np.array(by_fold),
        "report": sklearn.metrics.classification_report(y[rows], guess, labels=range(len(classes)),\
            target_names=[str(label) for label in classes], zero_division=0),
        "unbalanced": run["unbalanced"],
    }


def give_or_take(by_fold, repeats):
    """The usual error of an average over folds, widened because folds share training rows (Nadeau and Bengio)."""
    by_fold = by_fold[~np.isnan(by_fold)]
    if len(by_fold) < 2:
        return np.nan
    overlap = np.mean([len(held) / len(train) for repeat in repeats for train, held in repeat["splits"]])
    return float(by_fold.std(ddof=1) * np.sqrt(1 / len(by_fold) + overlap))


def clearly_different(one, other, repeats):
    """Whether two models differ by more than twice the error of their gap, on the same folds."""
    gap = one["by_fold"] - other["by_fold"]
    if np.isnan(gap).all():
        return False
    return bool(abs(np.nanmean(gap)) > 2 * give_or_take(gap, repeats))


def make_submission(ids, target, result, metric, classes):
    """The file to submit: classes, or probabilities if that is what the metric marks."""
    out = ids.copy()
    if METRICS[metric]["on"] != "probabilities":
        out[target] = result["predictions"]
    elif len(classes) == 2:
        out[target] = result["probabilities"][:, 1]
    else:
        for code, label in enumerate(classes):
            out[f"{target}_{label}"] = result["probabilities"][:, code]
    return out


def column_importance(model, X, sources, seed, max_rows=500):
    """How much each column moves the predictions, as a share of 100, from SHAP values.

    sources says which column each feature came from, so dummies are added up.
    """
    rows = X.sample(min(max_rows, len(X)), random_state=seed)
    if hasattr(model, "get_all_params"):
        #CatBoost works out its own SHAP values: shap 0.54 reads past the end of its trees for 3 or more classes, and can crash the app
        from catboost import Pool
        values = model.get_feature_importance(Pool(rows, cat_features=text_columns(rows) or None), type="ShapValues")
        values = values[..., :-1] #the last one is the average, not a column
        values = values[:, :, None] if values.ndim == 2 else values.transpose(0, 2, 1)
    else:
        import shap
        values = np.asarray(shap.TreeExplainer(model).shap_values(model_input(rows)))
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


def errors_by_group(groups, truth, guess, metric, smallest=30):
    """The error in each group of rows. Groups with fewer rows than smallest are left out."""
    table = {}
    for group in sorted(groups.dropna().unique(), key=str):
        rows = (groups == group).to_numpy()
        if rows.sum() >= smallest:
            table[str(group)] = {"rows": rows.sum(), "real average": truth[rows].mean(), "predicted average": guess[rows].mean(),
                                 metric: METRICS[metric]["score"](truth[rows], guess[rows].reshape(-1, 1), None)}
    return pd.DataFrame(table).T


def biggest_gap(table):
    """The widest difference between two groups in how often the model is right."""
    checks = [col for col in ["found (%)", "false alarms (%)", "accuracy (%)"] if col in table]
    if len(table) < 2:
        return 0.0
    return float((table[checks].max() - table[checks].min()).max())


#put the ID and target back next to the cleaned features
def with_id_and_target(features, id_name=None, ids=None, target_name=None, labels=None, extra=None):
    """extra holds columns that are kept for the download but are not used by any model."""
    out = features.reset_index(drop=True)
    if extra is not None:
        for col in extra.columns:
            out[col] = extra[col].to_numpy()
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
