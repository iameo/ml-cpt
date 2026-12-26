#streamlit
import streamlit as st

#computational and dataframe
import pandas as pd
import numpy as np
import numbers

#plots
import matplotlib.pyplot as plt
import seaborn as sns
# import altair as alt

#sklearn - data, metrics and algos
from sklearn import datasets #tests
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA


#
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

import sklearn
import sklearn.metrics
import sys

import datetime
import base64
import urllib
 

#tells train rows from test rows while the two files are cleaned together
MARKER = "mlcpt_marker"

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
        df.drop(columns=feat, inplace=True)


#catch columns with 'date' in its name; one of the few methods\
#to catch datetime columns in our dataframe
def date_catcher(dataframe):
    cols = [col for col in dataframe.columns if 'date' in col.lower()]
    return cols


def id_catcher(dataframe):
    df_cols = dataframe.columns
    cols = [col if "id" in col.lower() else df_cols[0] for col in df_cols]
    return cols


# @st.cache(suppress_st_warning=True)
def check_relationship(cols, target, dataframe):
    #plot first 20 features that meets the condition
    df_shape = dataframe.shape[0]
    if df_shape >= 1000:
        n = 200 #use 200 rows to find relationship
    else:
        n = df_shape/5 if df_shape >= 500 else 200

    for feat in cols[:20]:
        feat_target_plot, r_ax = plt.subplots()
        #do not plot target against target or IDs against target(too many unique values)
        if feat.lower() == target.lower() or "id" in feat.lower() or feat == MARKER or len(set(dataframe[feat])) >= int(n/4) or dataframe[feat].is_unique or dataframe[feat].is_monotonic:
            continue
        else:
            try:
                sns.barplot(data = dataframe, x=feat, y=target, ax=r_ax)
                r_ax.set_xticklabels(r_ax.get_xticklabels(), rotation=90, fontsize=6)
            except Exception as e:
                st.write("EXCEPTION: ", str(e))
            else:
                st.pyplot(feat_target_plot)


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
    for col in train.select_dtypes(include="object").columns:
        counts = train[col].value_counts()
        if len(counts) <= top:
            continue
        common = counts.index[:top]
        train[col] = train[col].where(train[col].isin(common), "other")
        test[col] = test[col].where(test[col].isin(common), "other")
        grouped.append(col)
    return train, test, grouped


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
        text_id = values.dtype == object and values.is_unique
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


DEFAULT_PARAMS = {
    "CATBOOST": {"learning_rate": 0.05, "eval_metric": "Accuracy"},
    "KNN": {"K": 5},
    "RANDOMFOREST": {"max_depth": 10, "n_jobs": -1},
    "XGBOOST": {"max_depth": 4, "n_jobs": -1},
}


#set parameter
def model_parameter(classifier, n_classes=2):
    param = dict()
    if classifier == "CATBOOST":
        lr = st.sidebar.slider('LEARNING_RATE', 0.01, 1.0, DEFAULT_PARAMS[classifier]['learning_rate'], step=0.01)
        eval_metric = st.sidebar.selectbox("EVAL_METRIC", ["F1", "AUC"] if n_classes == 2 else ["TotalF1", "Accuracy"])
        param["eval_metric"] = eval_metric
        param['learning_rate'] = lr
    if classifier == "KNN":
        K = st.sidebar.slider('n_neighbor', 1, 50, DEFAULT_PARAMS[classifier]['K'], step=1)
        param['K'] = K
    if classifier == "RANDOMFOREST":
        depth = st.sidebar.slider('MAX_DEPTH', 1, 40, DEFAULT_PARAMS[classifier]['max_depth'], step=1)
        param['n_jobs'] = -1
        param['max_depth'] = depth
    if classifier == "XGBOOST":
        depth = st.sidebar.slider('MAX_DEPTH', 1, 40, DEFAULT_PARAMS[classifier]['max_depth'], step=1)
        param['n_jobs'] = -1
        param['max_depth'] = depth

    return param



def build_model(classifier, params, seed):
    clf = None
    if classifier == "CATBOOST":
        from catboost import CatBoostClassifier
        clf = CatBoostClassifier(learning_rate=params['learning_rate'],\
            random_state=seed, eval_metric=params["eval_metric"], silent=True)
    if classifier == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=params['K'])
    if classifier == "RANDOMFOREST":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(max_depth=params['max_depth'],\
            n_jobs=params["n_jobs"], random_state=seed)
    if classifier == "XGBOOST":
        from xgboost import XGBClassifier
        clf = XGBClassifier(max_depth=params['max_depth'],\
            n_jobs=params["n_jobs"], random_state=seed)
    
    return clf


def best_cutoff(y_true, probability):
    """The probability above which calling a row class 1 gives the best F1."""
    cutoffs = np.unique(np.quantile(probability, np.linspace(0.01, 0.99, 99)))
    scores = [sklearn.metrics.f1_score(y_true, probability >= cutoff) for cutoff in cutoffs]
    return float(cutoffs[int(np.argmax(scores))])


def train_model(model, X, y, test, seed, classes, balance_type="DEFAULT", tune_cutoff=False):
    """Train on 60% of the rows, and score on the other 40% (30% validation, 10% test).

    With two classes and tune_cutoff, the cutoff is chosen on the validation rows, so
    judge it by the test score. Returns a dict with the scores, reports and predictions.
    """
    #keep the class shares equal in every part, when each class has enough rows
    def shares(labels):
        return labels if np.bincount(labels).min() >= 10 else None

    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=.4, random_state=seed, stratify=shares(y))
    X_test, X_val, y_test, y_val = train_test_split(X_rest, y_rest, test_size=.75, random_state=seed, stratify=shares(y_rest))
    sizes = [len(X_train), len(X_val), len(X_test)]
    #balance only the rows we train on; the held-out rows must stay real
    X_train, y_train = balance_out(balance_type, X_train, y_train, seed)

    #plain arrays, as XGBoost refuses column names with [, ] or <
    model.fit(X_train.to_numpy(), np.ravel(y_train))

    cutoff = None
    if tune_cutoff and len(classes) == 2:
        cutoff = best_cutoff(y_val, model.predict_proba(X_val.to_numpy())[:, 1])

    def predict(rows):
        if cutoff is not None:
            return (model.predict_proba(rows.to_numpy())[:, 1] >= cutoff).astype(int)
        return np.ravel(model.predict(rows.to_numpy())).astype(int)

    result = {"sizes": sizes, "cutoff": cutoff, "predictions": classes[predict(test)]}
    names = [str(label) for label in classes]
    for part, rows, truth in [("validation", X_val, y_val), ("test", X_test, y_test)]:
        guess = predict(rows)
        result[part] = {
            "truth": np.asarray(truth),
            "accuracy": sklearn.metrics.accuracy_score(truth, guess),
            "f1": f1(truth, guess, len(classes)),
            "report": sklearn.metrics.classification_report(truth, guess, labels=range(len(classes)), target_names=names, zero_division=0),
        }
    return result


#put the ID and target back next to the cleaned features
def with_id_and_target(features, id_name=None, ids=None, target_name=None, labels=None):
    out = features.reset_index(drop=True)
    if ids is not None:
        out.insert(0, id_name, np.asarray(ids))
    if labels is not None:
        out[target_name] = labels
    return out


BALANCE_OPTS = ["DEFAULT", "SMOTE", "RANDOM OVERSAMPLER", "RANDOM UNDERSAMPLER"]


def balance_out(balance_type, train, target, seed):
    """Balance the classes of the rows given. Pass training rows only."""
    if balance_type == "SMOTE":
        sampler = SMOTE(random_state=seed)
    elif balance_type == "RANDOM OVERSAMPLER":
        sampler = RandomOverSampler(random_state=seed)
    elif balance_type == "RANDOM UNDERSAMPLER":
        sampler = RandomUnderSampler(random_state=seed)
    else:
        return train, target #default
    try:
        return sampler.fit_resample(train, target)
    except ValueError as e: #ex: a class with too few rows for SMOTE
        st.warning(f"COULD NOT BALANCE WITH {balance_type}, USING THE DATA AS IT IS: {e}")
        return train, target


def download_csv(dataframe, name, info):
    csv_file = dataframe.to_csv(index=False)
    b64 = base64.b64encode(csv_file.encode()).decode()
    return f'<a href="data:file/csv_file;base64,{b64}" download="{name}">{info}</a>'


@st.cache(suppress_st_warning=True)
def get_content(path):
    resp = ''
    url = 'https://raw.githubusercontent.com/iameo/ml-cpt/master/' + path
    try:
        resp = urllib.request.urlopen(url)
    except Exception as e:
        return 'README requires connectivity (or cache)! But do proceed to Explore.'
    return resp.read().decode("utf-8")
