#streamlit
import streamlit as st

#computational and dataframe
import pandas as pd
import numpy as np

#plots
import matplotlib.pyplot as plt
import seaborn as sns
# import altair as alt




from funcs import (get_content, reduce_mem_usage, date_catcher, coordinate_catcher, date_parser_v1, check_relationship, remove_features,\
     remove_mono_unique, download_csv, model_parameter, \
         balance_out, BALANCE_OPTS, lower_text, parse_date_column, fill_missing,\
             MARKER, read_table, guess_target, encode_target, group_rare,\
                 with_id_and_target, DEFAULT_PARAMS, TEXT, is_text, show_plot,\
                     BLEND, BLEND_OF, dummy_sources, make_splits, cross_validate, blend, score_run,\
                         column_importance, group_columns, scores_by_group, biggest_gap,\
                             METRICS, SCALER, SPLITS, prepare, suggest_split, baseline, show_score, give_or_take,\
                                 clearly_different, make_submission, uses_text,\
                                     TASKS, guess_task, numeric_target, metrics_for, area_groups, score_amounts, errors_by_group)

from raw_code import df_head, df_shape, plot_target, heatmap_code, heatmap_sns, split_code, hist_code



plt.rcParams.update({'figure.max_open_warning':0})
sns.set_theme(style="darkgrid")


COMPARE = 'COMPARE ALL'
MODELS = ['CATBOOST', 'KNN', 'LIGHTGBM', 'RANDOMFOREST', 'XGBOOST']

def date_month():
    from datetime import datetime
    today = datetime.now()
    return today.month

def on_completion():
    import random

    month_today = date_month()

    celebratories = [st.snow, st.balloons]

    if month_today in [11,12,1,2,3]: #winter/harmattan
        return random.choice(celebratories) #either choose a snow celebatory effect or ballons
    else:
        return celebratories[1] #ballons




def train_all(params, raw_train, raw_test, full, how_to_prepare, y, split, repeats, sources, seed, classes, balance_type, metric, tune_cutoff, limits):
    """Cross validate each model in params on the same folds. Returns the results by name, best first, and the baseline.

    raw_train and raw_test still have their gaps: each fold is filled, encoded and scaled from its own train rows.
    """
    kind, values = split
    n_classes = 1 if classes is None else len(classes)

    def score(run):
        if classes is None:
            return score_amounts(run, y, rounds, metric, limits)
        return score_run(run, y, rounds, classes, metric, tune_cutoff)

    rounds = []
    with st.spinner("PREPARING THE FOLDS....."):
        for number in range(repeats):
            splits = make_splits(y, kind, values, seed + number)
            if kind == "BY DATE" and rounds:
                data = rounds[0]["data"] #the past does not change with the seed
            else:
                data = [prepare(raw_train.iloc[train], raw_train.iloc[held], **how_to_prepare) for train, held in splits]
            rounds.append({"seed": seed + number, "splits": splits, "data": data})

    runs, results = {}, {}
    for name in params:
        with st.spinner(f"TRAINING {name}....."):
            try:
                runs[name] = cross_validate(name, params[name], y, rounds, full, n_classes, balance_type)
                results[name] = score(runs[name])
            except Exception as e:
                st.error(f"{name} FAILED TO COMPLETE: {e}")
                continue
            results[name]["params"] = params[name]
            results[name]["importance"] = None
            if name != "KNN": #SHAP is quick for trees only
                try:
                    rows = full[int(uses_text(name, balance_type))][0]
                    results[name]["importance"] = column_importance(runs[name]["model"], rows, sources, seed)
                except Exception as e:
                    st.warning(f"COULD NOT EXPLAIN {name}: {e}")

    if all(name in results for name in BLEND_OF):
        results[BLEND] = score(blend([runs[name] for name in BLEND_OF]))
        results[BLEND]["params"] = {"average of": BLEND_OF}
        shares = [results[name]["importance"] for name in BLEND_OF if results[name]["importance"] is not None]
        results[BLEND]["importance"] = pd.concat(shares, axis=1).mean(axis=1).sort_values(ascending=False) if shares else None

    nothing = score(baseline(y, rounds, len(raw_test), n_classes, metric))
    sign = 1 if METRICS[metric]["lower_is_better"] else -1
    results = dict(sorted(results.items(), key=lambda item: np.nan_to_num(sign * item[1]["score"], nan=np.inf)))
    best = next(iter(results.values()), None)
    for result in [*results.values(), nothing]:
        result["give_or_take"] = give_or_take(result["by_fold"], rounds)
        result["worse_than_best"] = result is not best and clearly_different(best, result, rounds) if best else False
    return results, nothing


def show_importance(importance):
    st.subheader("WHAT DRIVES THE PREDICTIONS")
    if importance is None:
        st.write("NOT AVAILABLE FOR THIS MODEL.")
        return
    top = importance.head(15)[::-1]
    fig, ax = plt.subplots()
    ax.barh(top.index.astype(str), top.to_numpy())
    ax.set_xlabel("share of the effect on predictions (%), from SHAP values")
    show_plot(fig)
    st.write("[what the model uses is not always what causes the outcome]")


def show_groups(groups, result, n_classes, positive):
    st.subheader("DOES IT WORK EQUALLY WELL FOR EVERY GROUP?")
    tables = {col: scores_by_group(groups[col], result["truth"], result["guess"], n_classes) for col in groups.columns}
    tables = {col: table for col, table in tables.items() if len(table) > 1}
    if not tables:
        st.write("NO COLUMN SPLITS THE ROWS INTO A FEW GROUPS OF AT LEAST 30.")
        return
    #widest gap first, so the column that needs a look is the one on screen
    ordered = sorted(tables, key=lambda col: biggest_gap(tables[col]), reverse=True)
    col = st.selectbox("COMPARE GROUPS IN: ", ordered)
    st.table(tables[col].map(lambda value: f"{value:.0f}"))
    if n_classes == 2:
        st.write(f"positive means {positive}. found: positives the model caught. false alarms: other rows it called positive.")
    gap = biggest_gap(tables[col])
    if gap >= 10:
        st.warning(f"THE MODEL DIFFERS BY UP TO {gap:.0f} POINTS BETWEEN GROUPS IN {col}. CHECK THAT THIS IS ACCEPTABLE, ABOVE ALL IF THE COLUMN DESCRIBES PEOPLE.")


def show_group_errors(groups, result, metric):
    st.subheader("DOES IT WORK EQUALLY WELL FOR EVERY GROUP?")
    tables = {col: errors_by_group(groups[col], result["truth"], result["guess"], metric) for col in groups.columns}
    tables = {col: table for col, table in tables.items() if len(table) > 1}
    if not tables:
        st.write("NO COLUMN SPLITS THE ROWS INTO A FEW GROUPS OF AT LEAST 30.")
        return
    #widest gap first, so the column that needs a look is the one on screen
    ordered = sorted(tables, key=lambda col: tables[col][metric].max() - tables[col][metric].min(), reverse=True)
    col = st.selectbox("COMPARE GROUPS IN: ", ordered)
    st.table(tables[col].map(lambda value: f"{value:.4g}").assign(rows=tables[col]["rows"].astype(int).astype(str)))
    errors = tables[col][metric]
    if errors.max() >= 2 * errors.min():
        st.warning(f"THE ERROR IN {errors.idxmax()} IS AT LEAST TWICE THE ERROR IN {errors.idxmin()} ({col}). CHECK THAT THIS IS ACCEPTABLE, ABOVE ALL IF THE COLUMN DESCRIBES PEOPLE.")


def show_fit(result, target_col):
    st.write("R2: ", np.round(result["r2"], 3), " (1 is perfect, 0 is no better than the average)")
    fig, ax = plt.subplots()
    ax.scatter(result["truth"], result["guess"], s=5, alpha=0.3)
    ends = [result["truth"].min(), result["truth"].max()]
    ax.plot(ends, ends, color="black", linewidth=1)
    ax.set_xlabel(f"real {target_col}")
    ax.set_ylabel("predicted, on held-out rows")
    show_plot(fig)
    st.write("[a perfect model puts every point on the line]")


def show_results(run):
    """Show a finished run, kept in the session so that it stays on screen."""
    results, target_col, metric, nothing = run["results"], run["target_col"], run["metric"], run["baseline"]
    regression = run["n_classes"] == 1
    unit = "" if metric == "LOG LOSS" or regression else " (%)"
    metric_name = metric + (", class average" if run["n_classes"] > 2 and metric in ["F1", "AUC"] else "") + unit
    if METRICS[metric]["lower_is_better"]:
        metric_name += ", lower is better"

    def table_row(result, verdict):
        return {metric_name: show_score(metric, result["score"]), "give or take": show_score(metric, result["give_or_take"]), "against the best": verdict}

    name = list(results)[0]
    st.subheader("MODEL COMPARISON")
    table = {model: table_row(result, "worse" if result["worse_than_best"] else "too close to call") for model, result in results.items()}
    table[name]["against the best"] = "best"
    table["NO MODEL"] = table_row(nothing, "worse" if nothing["worse_than_best"] else "too close to call")
    st.table(pd.DataFrame(table).T)
    st.write(f"NO MODEL ignores every column and answers with the {'usual amount' if regression else 'class shares'}. 'too close to call' means the gap could be luck.")
    if not nothing["worse_than_best"]:
        st.warning("THE BEST MODEL IS NOT CLEARLY BETTER THAN USING NO MODEL. LOOK FOR BETTER FEATURES BEFORE YOU TRUST IT.")
    if len(results) > 1:
        name = st.selectbox("SHOW RESULTS FOR: ", list(results))

    result = results[name]
    st.write("MODEL: ", name, result["params"])
    st.write(f"SCORED ON {len(result['truth'])} OF {run['n_rows']} TRAIN ROWS, {run['split_text']}, {run['repeats']} TIME(S): each of them is \
predicted by models that never saw it. The test file is then predicted by models trained on every row.")
    if result["unbalanced"]:
        st.warning("A CLASS HAD TOO FEW ROWS TO BALANCE, SO SOME MODELS WERE TRAINED ON THE DATA AS IT IS.")
    if result["cutoff"] is not None:
        if result["cutoff"] > 1:
            st.write(f"CUTOFF: calling no row {run['positive']} gives the best {metric}.")
        else:
            st.write(f"CUTOFF: a row is called {run['positive']} when its probability is at least {result['cutoff']:.2f}, which gives the best {metric}.")
    st.write(f"{metric_name}: ", show_score(metric, result["score"]))
    st.write("CROSS VALIDATION REPORT")
    if regression:
        show_fit(result, target_col)
    else:
        st.code(result["report"], language=None)

    show_importance(result["importance"])
    groups = run["groups"].iloc[result["rows"]].reset_index(drop=True)
    if regression:
        show_group_errors(groups, result, metric)
    else:
        show_groups(groups, result, run["n_classes"], run["positive"])

    st.subheader("PREDICTIONS")
    test_resp = make_submission(run["test_id"], run["target_name"], result, metric, run["classes"])
    if METRICS[metric]["on"] == "probabilities":
        st.write(f"{metric} IS MARKED ON PROBABILITIES, SO THE FILE HOLDS " +\
                 (f"THE PROBABILITY OF {run['positive']}." if run["n_classes"] == 2 else "ONE PROBABILITY PER CLASS."))
    st.write(test_resp.head(1000))
    st.write(test_resp.shape)
    download_csv(test_resp, "MLCPT_TEST_PRED.csv", info="DOWNLOAD TEST PREDICTION FILE")
    st.write("PREDICTIONS COMPLETE!")

    target_cp, ax = plt.subplots()
    if regression:
        ax.hist(result["predictions"], bins=40)
    else:
        sns.countplot(x=result["predictions"], ax=ax)
    ax.set_xlabel(f"predicted {target_col}")
    show_plot(target_cp)
    if not regression:
        plot_target()


def main():
    st.title('MACHINE LEARNING FOR YOU...')

    
    options = ['WELCOME', 'EXPLORE']
    option = st.sidebar.selectbox('Select option: ', options)

    if option == options[0]:
        welcome_text = st.markdown(get_content("README.md"))
    elif option == options[1]:
        
        #ensuring producibility
        seed = st.sidebar.slider('SEED', 1, 50, step=1)

        np.random.seed(seed=seed)
        # np.random.RandomState(seed=seed)
        
        # welcome_text.empty()
        try:
            train_df = st.file_uploader("Upload Train dataset: ", type=['csv','xlsx'])
            test_df = st.file_uploader("Upload Test dataset: ", type=['csv','xlsx'])
        except Exception as e:
            st.warning(e)
        if train_df and test_df:
            # ##st.code("""
            # df.select_dtypes(include=[np.number]).shape
            # """, language='python')
            st.success('Upload complete. Status: SUCCESS')

            #train, test data loading...
            try:
                train, test = read_table(train_df), read_table(test_df)
                train_names, test_names = train.attrs.pop("names"), test.attrs.pop("names")
            except ValueError as e:
                st.error(str(e))
                st.stop()

            train_cols, test_cols = train.columns.tolist(), test.columns.tolist()
            train[MARKER] = "train"
            test[MARKER] = "test"
            df = pd.concat([train, test], axis=0)
            df, mem_reduced = reduce_mem_usage(df)
            st.write("MEMORY SAVED: ", mem_reduced, "%")
            #every test row needs a prediction, so only train rows can go
            df = df[~(df.duplicated() & (df[MARKER] == "train"))]
            keep_cols = df.columns
            datetime_ = st.multiselect('SELECT FEATURES OF TYPE DATE: ', [col for col in df.columns if col != MARKER], date_catcher(df))
            date_values = {} #kept to split by date later
            if datetime_:
                parsed_cols = []
                for col_ in datetime_:
                    parsed, kind = parse_date_column(df[col_])
                    if kind == "ambiguous":
                        order = st.selectbox(f"{col_}: WHICH COMES FIRST, DAY OR MONTH?", ["DAY", "MONTH"])
                        parsed, _ = parse_date_column(df[col_], day_first=order == "DAY")
                    df[col_] = parsed
                    if kind is not None:
                        in_train = df[MARKER] == "train"
                        date_values[col_] = (parsed[in_train], parsed[~in_train])
                    if kind is None:
                        st.warning(f"{col_} DOES NOT LOOK LIKE A DATE. KEEPING IT AS IT IS.")
                    elif kind == "year":
                        st.write(f"{col_} HOLDS ONLY YEARS. KEEPING IT AS A NUMBER.")
                    else:
                        parsed_cols.append(col_)
                        st.write(f"{col_} PARSED AS A DATE.")
                datetime_ = parsed_cols
            else:
                st.write("NO DATE COLUMN FOUND.")


            full_df = None
            full_train = None
            full_test = None


            st.dataframe(df)

            #show code
            df_head()

            st.write("SHAPE: ", df.shape)

            #show code
            df_shape()

            id_ = st.selectbox('SELECT *ONE* FEATURE FOR SUBMISSION FILE (ex: ID): ', test_cols, index=test_cols.index("id") if "id" in test_cols else 0)
            test_id = test[[id_]] #store ID for test dataframe

            target_col = st.selectbox("Choose preferred target column: ", train_cols, index=train_cols.index(guess_target(train_cols, test_cols)))
            if target_col == id_:
                st.error("THE TARGET AND THE ID CANNOT BE THE SAME COLUMN.")
                st.stop()
            datetime_ = [col for col in datetime_ if col != target_col]

            has_target = df[target_col].notnull() | (df[MARKER] == "test")
            if not has_target.all():
                st.warning(f"DROPPED {(~has_target).sum()} TRAIN ROWS WITH NO TARGET.")
                df = df[has_target]

            #classes become 0, 1, 2... and amounts stay as they are
            is_train = (df[MARKER] == "train").to_numpy()
            train_rows = df.index[is_train] #the rows of the train file that are left
            target = train.loc[train_rows, target_col]
            guessed = guess_task(target)
            task = st.selectbox("WHAT ARE YOU PREDICTING? (classes, or an amount)", TASKS, index=TASKS.index(guessed))
            st.write(f"THE TARGET HAS {target.nunique()} DIFFERENT VALUES, SO IT LOOKS LIKE {guessed}.")
            regression = task == "REGRESSION"
            try:
                if regression:
                    y, classes = numeric_target(target).to_numpy(), None
                    train_labels = target.to_numpy()
                else:
                    codes, classes = encode_target(target)
                    y, train_labels = codes.to_numpy(), classes[codes]
            except ValueError as e:
                st.error(str(e))
                st.stop()
            train_ids = train.loc[train_rows, id_] if id_ in train_cols else None
            #test rows have no target, and get a stand-in that no model sees
            encoded = np.full(len(df), y.mean() if regression else -1)
            encoded[is_train] = y
            df[target_col] = encoded

            target_cp, ax = plt.subplots()
            if regression:
                st.write(f"THE TARGET GOES FROM {y.min():.4g} TO {y.max():.4g}, WITH AN AVERAGE OF {y.mean():.4g}.")
                sns.histplot(x=y, bins=40, ax=ax)
                ax.set_xlabel(target_col)
                show_plot(target_cp)
                hist_code()
            else:
                st.write("CLASSES: ", ", ".join(f"{label} (as {code})" for code, label in enumerate(classes)))
                sns.countplot(data=df[is_train], x=target_col)
                show_plot(target_cp)
                plot_target()
            
            if len(datetime_) < 1:
                st.write("NO DATETIME COLUMN FOUND. SKIPPING......")
            else:
                with st.spinner("INITIALIZING DATE FEATURE ENGINEERING VIA SANGO SHRINE...."):
                    df = date_parser_v1(df, datetime_)
            
            df = df.apply(lambda col: lower_text(col) if is_text(col) else col)

            st.dataframe(df)

            st.write("DATE FEATURE ENGINEERING COMPLETE")
            
            num_df = df.select_dtypes(include=[np.number]).shape[1]
            obj_df = df.select_dtypes(include=TEXT).shape[1]
            if num_df:
                st.write('Numerical column count: ', num_df)
                st.code('''df.select_dtypes(include=[np.number])''', language='python')
            if obj_df:
                cat_cols = [col for col in df.columns if col not in list(df.select_dtypes(include=[np.number]))]
                st.write('Categorical column count: ', obj_df)
                
                #show code
                st.code(
                '''#see categorical columns
df.select_dtypes(include=['object', 'string'])
                ''', language='python')

                st.write(cat_cols[:5])
            st.subheader("Data Summary")
            st.write(df.describe().T)

            #show code
            st.code('''
            df.describe()
            ''', language='python')
            
            train_data = df[df[MARKER] == "train"]
            test_data = df[df[MARKER] == "test"]

            #nothing to learn from columns that are empty in the train rows
            empty_cols = [col for col in train_data.columns if train_data[col].isnull().all()]
            if empty_cols:
                st.warning("DROPPED COLUMNS WITH NO TRAIN DATA: " + ", ".join(empty_cols))
                train_data, test_data = train_data.drop(columns=empty_cols), test_data.drop(columns=empty_cols)
            pre_miss_df = pd.concat([train_data, test_data], axis=0)
            missing_df = pd.DataFrame(data=np.round((pre_miss_df.isnull().sum()/pre_miss_df.shape[0])*100,1), columns=["missing (%)"])
            
            #show code
            st.code('''
             pd.DataFrame(data=np.round((train.isnull().sum()/train.shape[0])*100,1), columns=["missing (%)"])
             ''', language='python')

            st.dataframe(missing_df.T)
            handle_nan = "MODE"
            if pre_miss_df.isnull().any().any(): #check for nans (True if any)
                keep = st.slider("KEEP COLUMNS WITH MISSING DATA (%)", 0, 100, 50, 10)
            
                keep_cols = missing_df[missing_df["missing (%)"] <= int(keep)].index
                keep_cols = list(keep_cols)

              
                handle_nan = st.selectbox(label="HANDLE NANs", options=["MODE","MEDIAN", "MEAN"])
                """Read on SimpleImputer"""
                full_train, full_test = fill_missing(train_data[keep_cols], test_data[keep_cols], handle_nan)

                st.write("MISSING DATA PADDED")
            else:
                st.write("NO MISSING DATA")

            #conserve memory
            df = None

            if full_train is not None and full_test is not None:
                try:
                    new_df = pd.concat([full_train, full_test], axis=0) #use padded data
                except Exception as e:
                    st.exception(str(e))
            else:
                new_df = pre_miss_df #use this since missing data wasn't present
            st.dataframe(new_df.head(50))
            st.write("SHAPE: ", new_df.shape)
            if new_df.shape[1] > 50:
                st.write("ABSOLUTE CORRELATION WITH TARGET VARIABLE")
                with st.spinner('Generating Heatmap.....'):
                    st.write(new_df[new_df[MARKER] == "train"].select_dtypes(include=[np.number]).corr()[target_col].abs().sort_values(ascending=False))
                    st.write("[correlation is not causation]")

                    #show code
                heatmap_code()

            else:
                with st.spinner('Generating Heatmap...'):
                    heatmap_fig, ax=plt.subplots()
                    sns.heatmap(new_df[new_df[MARKER] == "train"].select_dtypes(include=[np.number]).corr(), annot=True, linewidth=.5, fmt='.1f', ax=ax)
                    show_plot(heatmap_fig)

                #show code
                heatmap_sns()
            

            new_df_cols = list(new_df.columns)
            if target_col in list(new_df.columns):
                new_df_cols.remove(target_col)
            if id_ in list(new_df.columns):
                new_df_cols.remove(id_)
            new_df_cols.remove(MARKER)


            st.subheader("PLOTTING POSSIBLE RELATIONSHIP WITH TARGET FEATURE")
            check_relationship(new_df_cols, target_col, new_df[new_df[MARKER] == "train"])

            #handle features excluded
            remove_feat = st.multiselect("SELECT FEATURE(S) TO DROP", new_df_cols)
            if remove_feat:
                new_df = remove_features(new_df, remove_feat)

                #show code
                st.code('''
                df.dropna([list of columns to drop]), axis=1, inplace=True)
                ''', language='python')

            else:
                st.write("KEEPING ALL FEATURES")

            st.dataframe(new_df.head(50))
            st.write(new_df.shape)

            #columns the model must not see, though the download and the splits still can
            st.subheader("COLUMNS THE RULES DO NOT ALLOW")
            left = [col for col in new_df.columns if col not in [target_col, id_, MARKER]]
            coordinates, keep_out = coordinate_catcher(left), []
            if coordinates:
                st.write(f"{', '.join(coordinates)} LOOK LIKE COORDINATES. Some competitions ban them, and anything worked out from them, because a model can learn places instead of causes.")
                if st.selectbox("DO THE RULES ALLOW COORDINATES IN THE MODEL?", ["YES, USE THEM", "NO, KEEP THEM OUT"]) == "NO, KEEP THEM OUT":
                    keep_out = coordinates
            not_allowed = st.multiselect("KEEP THESE COLUMNS OUT OF EVERY MODEL", left, keep_out)
            st.write("[the app cannot tell if another column was worked out from a banned one, such as a distance or a grid cell. add those yourself]")
            new_df = new_df.drop(columns=not_allowed)
            if not_allowed:
                st.write("NO MODEL WILL SEE: ", ", ".join(not_allowed), ". They stay in the train and test downloads, and can still decide which rows are held out.")

            #test_id = new_df[new_df[MARKER] == "test"][id_] #store ID for test dataframe

            #remove monotonic or unique features
            with st.spinner('Removing constant or ID-like features.....'):
                #the ID was stored above, and must not be learned from
                new_df = new_df.drop(columns=[id_], errors="ignore")
                new_df, dropped = remove_mono_unique(new_df, keep=[target_col, MARKER])
            st.dataframe(new_df.head(50))
            st.write(new_df.shape)
            st.write("CONSTANT AND ID-LIKE FEATURES REMOVED: ", ", ".join(dropped) or "NONE")


            NOT_DUMMY = [target_col, MARKER] #features we do not need the dummy for

            if len(new_df.columns) == len(NOT_DUMMY):
                st.error("NO FEATURES LEFT TO LEARN FROM.")
                st.stop()

            is_train = (new_df[MARKER] == "train").to_numpy()
            features = new_df.drop(columns=NOT_DUMMY)
            #the same columns with their gaps, so that each fold can fill them from its own rows
            extra = pre_miss_df[not_allowed]
            raw = pre_miss_df[list(features.columns)].reset_index(drop=True)
            raw_train, raw_test = raw[is_train].reset_index(drop=True), raw[~is_train].reset_index(drop=True)

            top = 20
            most_categories = features[is_train].select_dtypes(include=TEXT).nunique().max()
            if most_categories > 5:
                top = st.slider("KEEP THIS MANY OF THE MOST COMMON CATEGORIES PER COLUMN", 5, 100, 20, 5)
                rare_train, rare_test, grouped = group_rare(features[is_train], features[~is_train], top)
                features = pd.concat([rare_train, rare_test], axis=0)
                if grouped:
                    st.write("RARE CATEGORIES GROUPED AS 'other' IN: ", ", ".join(grouped))

            sources = dummy_sources(features)
            with st.spinner('Getting dummies....'):
                dum_df = pd.get_dummies(features, drop_first=True)

            dum_df[MARKER] = new_df[MARKER].copy()
            dum_df[target_col] = new_df[target_col].copy()
            st.dataframe(dum_df.head(100))
            st.write(dum_df.shape)
            st.write("CATEGORICAL FEATURES ENCODED")

            new_df = None

            dum_train = dum_df[dum_df[MARKER] == "train"].drop([target_col, MARKER], axis=1)
            st.dataframe(dum_train.head())

            
            #feature scaling
            scaler_option = st.selectbox("SCALE DATA USING: ", SCALER)
            how_to_prepare = {"how": handle_nan, "top": top, "scaler_option": scaler_option}
            with st.spinner('Feature scaling....'):
                full = prepare(raw_train, raw_test, **how_to_prepare)
                train_scaled, test_scaled = full[0]
            
            st.subheader("Train Data")
            
            train_out = with_id_and_target(train_scaled, id_, train_ids, target_col, train_labels, extra=extra[is_train])
            st.dataframe(train_out.head(200))
            st.write(train_out.shape)
            download_csv(train_out, "cpt_train.csv", info="DOWNLOAD TRAIN FILE")
            
            st.subheader("Test Data")
            
            test_out = with_id_and_target(test_scaled, id_, test_id[id_], extra=extra[~is_train])
            st.dataframe(test_out.head(200))
            st.write(test_out.shape)
            download_csv(test_out, "cpt_test.csv", info="DOWNLOAD TEST FILE")

            #downsample/upsample
            # _train = _target = None
            unique_class = 1 if regression else len(classes)
            balance_type = "DEFAULT" #amounts have no classes to balance
            if not regression:
                balance_type = st.selectbox("DOWNSAMPLE/UPSAMPLE YOUR DATA: ", BALANCE_OPTS)
                shares = (pd.Series(y).value_counts(normalize=True) * 100).round(1)
                if shares.max() >= 70:
                    st.warning("IMBALANCED TRAINING SET DETECTED!")
                st.write("CLASSES IN THE TRAIN DATA: ", ", ".join(f"{classes[code]} ({share}%)" for code, share in shares.items()))
                if balance_type != "DEFAULT":
                    #for download only: the model balances its own training rows, after the split
                    balanced, balanced_y = balance_out(balance_type, train_scaled, y, seed)
                    balanced = with_id_and_target(balanced, target_name=target_col, labels=classes[balanced_y])
                    st.subheader("Train Data (BALANCED)")
                
                    st.dataframe(balanced.head(50))
                    st.write(balanced.shape)
                    download_csv(balanced, "cpt_train_balanced.csv", info="DOWNLOAD BALANCED TRAIN FILE")

            st.header('TRAINING/TESTING SECTION')

            model = st.sidebar.selectbox('Select Algorithm: ', [COMPARE] + MODELS)
            
            #algorithm selection and hyperparameter tuning
            if model == COMPARE:
                params = {name: DEFAULT_PARAMS[name] for name in MODELS}
            else:
                params = {model: model_parameter(model)}

            metric = st.selectbox("WHICH METRIC DOES THE COMPETITION USE?", metrics_for(task))
            if METRICS[metric]["on"] == "probabilities":
                st.write(f"{metric} is marked on probabilities, so no cutoff is needed and you will submit probabilities.")
                if metric == "LOG LOSS" and balance_type != "DEFAULT":
                    st.warning(f"{balance_type} MAKES RARE CLASSES LOOK MORE LIKELY THAN THEY ARE, WHICH USUALLY HURTS LOG LOSS.")
            limits = None
            if regression:
                if metric == "MAE":
                    st.write("MAE is lowest for the middle value, not the average, so the boosted trees aim for that.")
                    params = {name: {**values, "aim": "MAE"} for name, values in params.items()}
                if st.checkbox("KEEP PREDICTIONS WITHIN A RANGE (for a target that cannot go outside it, such as a share from 0 to 1)"):
                    limits = (st.number_input("LOWEST: ", value=float(y.min()), format="%g"), st.number_input("HIGHEST: ", value=float(y.max()), format="%g"))
                    if limits[0] >= limits[1]:
                        st.error("THE LOWEST VALUE MUST BE BELOW THE HIGHEST.")
                        st.stop()
            tune_cutoff = unique_class == 2 and METRICS[metric]["on"] == "classes" and\
                st.checkbox(f"TUNE THE CUTOFF FOR {metric} (instead of calling a class at 50%)", value=True)

            #hold rows out the way the competition does, or the score will not match the leaderboard
            dates = {col: values for col, values in date_values.items() if col != target_col}
            dates = {col: (values[0].loc[train_rows], values[1]) for col, values in dates.items()}
            suggested, suggested_col, reason = suggest_split(train_ids, dates)
            st.write(f"SUGGESTED SPLIT: {suggested}, because {reason}.")
            places = [col for col in coordinate_catcher(train_cols) if col != target_col and pd.api.types.is_numeric_dtype(train[col])]
            if len(places) >= 2:
                st.write(f"{', '.join(places)} LOOK LIKE COORDINATES. Neighbours are often alike, so if the test rows are in new places, choose BY AREA. A random split would look too good.")
            split_kind = st.selectbox("HOW SHOULD ROWS BE HELD OUT FOR SCORING?", SPLITS, index=SPLITS.index(suggested))
            split_values, split_col = None, None
            if split_kind == "BY DATE":
                if not dates:
                    st.error("NO DATE COLUMN TO SPLIT BY. PICK ONE UNDER 'SELECT FEATURES OF TYPE DATE' ABOVE.")
                    st.stop()
                split_col = st.selectbox("DATE COLUMN: ", list(dates), index=list(dates).index(suggested_col) if suggested_col in dates else 0)
                split_values = dates[split_col][0]
                split_text = f"TRAINING ON THE PAST AND SCORING WHAT CAME NEXT IN {split_col}"
            elif split_kind == "BY GROUP":
                shared = [col for col in train_cols if col != target_col and 2 <= train.loc[train_rows, col].nunique() < len(train_rows)]
                if not shared:
                    st.error("NO COLUMN HAS A VALUE THAT SEVERAL ROWS SHARE.")
                    st.stop()
                split_col = st.selectbox("GROUP COLUMN: ", shared, index=shared.index(suggested_col) if suggested_col in shared else 0)
                split_values = train.loc[train_rows, split_col]
                split_text = f"KEEPING ROWS WITH THE SAME {split_col} TOGETHER"
            elif split_kind == "BY AREA":
                numeric = [col for col in train_cols if col != target_col and pd.api.types.is_numeric_dtype(train[col])]
                if len(numeric) < 2:
                    st.error("A SPLIT BY AREA NEEDS TWO NUMERIC COLUMNS, SUCH AS LATITUDE AND LONGITUDE.")
                    st.stop()
                first, second = places[:2] if len(places) >= 2 else numeric[:2]
                split_col = (st.selectbox("FIRST COORDINATE: ", numeric, index=numeric.index(first)), st.selectbox("SECOND COORDINATE: ", numeric, index=numeric.index(second)))
                split_values = area_groups(train.loc[train_rows, split_col[0]], train.loc[train_rows, split_col[1]])
                split_text = f"KEEPING ROWS IN THE SAME AREA OF THE MAP ({split_values.nunique()} AREAS) TOGETHER"
            else:
                split_text = "SPLIT AT RANDOM INTO FOLDS"
            split_code(split_kind)
            try:
                make_splits(y, split_kind, split_values, seed)
            except ValueError as e:
                st.error(str(e))
                st.stop()

            #more repeats give a steadier score, but big files take a while
            repeats = st.slider("REPEAT WITH THIS MANY SEEDS (more is slower, but steadier)", 1, 5, 3 if len(train_rows) <= 10000 else 1)

            #one training run belongs to these files, columns and settings
            data_key = (train_df.name, train_df.size, test_df.name, test_df.size, target_col, id_)
            settings_key = (int(pd.util.hash_pandas_object(raw).sum()), int(pd.util.hash_pandas_object(train_out).sum()), int(pd.util.hash_pandas_object(test_out).sum()),\
                            seed, balance_type, tune_cutoff, str(params), metric, split_kind, split_col, repeats, str(how_to_prepare), task, limits)

            if st.button("TRAIN"):
                results, nothing = train_all(params, raw_train, raw_test, full, how_to_prepare, y,\
                                             (split_kind, split_values), repeats, sources, seed, classes, balance_type, metric, tune_cutoff, limits)
                if results:
                    st.session_state["run"] = {
                        "data_key": data_key, "settings_key": settings_key, "results": results,
                        #named as in the uploaded files, or the competition may refuse the submission
                        "test_id": test_id.rename(columns=test_names), "target_name": train_names[target_col],
                        "target_col": target_col, "n_classes": unique_class, "positive": None if regression else classes[-1],
                        "groups": group_columns(full[1][0]), "metric": metric, "baseline": nothing, "classes": classes,
                        "split_text": split_text, "repeats": repeats, "n_rows": len(train_rows),
                    }
                    on_completion()()
                else:
                    st.session_state.pop("run", None)

            run = st.session_state.get("run")
            if run is None or run["data_key"] != data_key:
                st.write("PRESS TRAIN WHEN YOU ARE HAPPY WITH THE DATA ABOVE.")
            else:
                if run["settings_key"] != settings_key:
                    st.warning("YOU CHANGED SOMETHING AFTER THIS RUN. PRESS TRAIN AGAIN TO UPDATE THE RESULTS.")
                show_results(run)
            

        elif train_df:
            st.write("YOU NEED TEST DATASET TOO")
        elif test_df:
            st.write("YOU NEED TRAIN DATASET AS WELL")
        else:
            st.write("ABEG UPLOAD TRAIN AND TEST DATASET")
    else:
        st.error('INVALID ARGUMENT!')

    st.markdown("<h5 style='text-align: center'>Made with <span style='color:red'>&hearts;</span> By <a href='https://www.twitter.com/__oemmanuel__'>Emmanuel</a> </h5>", unsafe_allow_html=True)



if __name__ == "__main__":
    main()
