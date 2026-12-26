#streamlit
import streamlit as st

#computational and dataframe
import pandas as pd
import numpy as np

#plots
import matplotlib.pyplot as plt
import seaborn as sns
# import altair as alt




from funcs import (get_content, reduce_mem_usage, date_catcher, date_parser_v1, check_relationship, remove_features,\
     remove_mono_unique, download_csv, model_parameter, feature_scaling,\
         balance_out, BALANCE_OPTS, lower_text, parse_date_column, fill_missing,\
             MARKER, read_table, guess_target, encode_target, group_rare,\
                 with_id_and_target, DEFAULT_PARAMS, TEXT, is_text, show_plot,\
                     BLEND, BLEND_OF, dummy_sources, make_folds, cross_validate, blend, score_run,\
                         column_importance, group_columns, scores_by_group, biggest_gap)

from raw_code import df_head, df_shape, plot_target, heatmap_code, heatmap_sns



plt.rcParams.update({'figure.max_open_warning':0})
sns.set_theme(style="darkgrid")


COMPARE = 'COMPARE ALL'
MODELS = ['CATBOOST', 'KNN', 'LIGHTGBM', 'RANDOMFOREST', 'XGBOOST']
SCALER = ["STANDARDSCALER", "MIN-MAX SCALER"]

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




def train_all(params, X, X_text, y, test, test_text, sources, seed, classes, balance_type, tune_cutoff):
    """Cross validate each model in params. Returns the results by name, best F1 first.

    X holds dummies. X_text holds the same rows with text columns as they are, for CatBoost.
    """
    folds = make_folds(y, seed)
    runs, results = {}, {}
    for name in params:
        with st.spinner(f"TRAINING {name}....."):
            #SMOTE mixes rows, which only works on numbers
            as_text = name == "CATBOOST" and balance_type != "SMOTE"
            rows, test_rows = (X_text, test_text) if as_text else (X, test)
            try:
                runs[name] = cross_validate(name, params[name], rows, y, test_rows, folds, seed, len(classes), balance_type)
                results[name] = score_run(runs[name], y, folds, classes, tune_cutoff)
            except Exception as e:
                st.error(f"{name} FAILED TO COMPLETE: {e}")
                continue
            results[name]["params"] = params[name]
            results[name]["importance"] = None
            if name != "KNN": #SHAP is quick for trees only
                try:
                    results[name]["importance"] = column_importance(runs[name]["model"], rows, sources, seed)
                except Exception as e:
                    st.warning(f"COULD NOT EXPLAIN {name}: {e}")

    if all(name in results for name in BLEND_OF):
        results[BLEND] = score_run(blend([runs[name] for name in BLEND_OF]), y, folds, classes, tune_cutoff)
        results[BLEND]["params"] = {"average of": BLEND_OF}
        shares = [results[name]["importance"] for name in BLEND_OF if results[name]["importance"] is not None]
        results[BLEND]["importance"] = pd.concat(shares, axis=1).mean(axis=1).sort_values(ascending=False) if shares else None
    return dict(sorted(results.items(), key=lambda item: item[1]["f1"], reverse=True))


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


def show_results(run):
    """Show a finished run, kept in the session so that it stays on screen."""
    results, test_id, target_col = run["results"], run["test_id"], run["target_col"]
    f1_name = "F1" if run["n_classes"] == 2 else "F1 (class average)"

    name = list(results)[0]
    if len(results) > 1:
        st.subheader("MODEL COMPARISON")
        st.table(pd.DataFrame([{
            "model": model,
            f"{f1_name} (%)": f"{result['f1']*100:.1f}",
            "lowest and highest fold (%)": f"{min(result['f1_by_fold'])*100:.1f} to {max(result['f1_by_fold'])*100:.1f}",
            "accuracy (%)": f"{result['accuracy']*100:.1f}",
        } for model, result in results.items()]).set_index("model"))
        st.write(f"{name} HAS THE BEST F1. GAPS SMALLER THAN THE SPREAD BETWEEN FOLDS MAY BE LUCK. PICK ANOTHER MODEL TO SEE ITS REPORT AND PREDICTIONS.")
        name = st.selectbox("SHOW RESULTS FOR: ", list(results))

    result = results[name]
    st.write("MODEL: ", name, result["params"])
    st.write(f"SCORED WITH {len(result['f1_by_fold'])}-FOLD CROSS VALIDATION: each of the {len(result['truth'])} train rows is \
predicted by a model that never saw it. The test file is then predicted by a model trained on every row.")
    if result["unbalanced"]:
        st.warning("A CLASS HAD TOO FEW ROWS TO BALANCE, SO SOME MODELS WERE TRAINED ON THE DATA AS IT IS.")
    if result["cutoff"] is not None:
        st.write(f"CUTOFF: a row is called {run['positive']} when its probability is at least {result['cutoff']:.2f}.")
    st.write("CROSS VALIDATION REPORT")
    st.code(result["report"], language=None)
    st.write("Accuracy: ", np.round(result["accuracy"]*100, 1), '(%)')
    st.write(f"{f1_name}: ", np.round(result["f1"]*100, 1), '(%)')

    show_importance(result["importance"])
    show_groups(run["groups"], result, run["n_classes"], run["positive"])

    st.subheader("PREDICTIONS")
    test_resp = test_id.copy()
    test_resp[target_col] = result["predictions"]
    st.write(test_resp.head(1000))
    st.write(test_resp.shape)
    download_csv(test_resp, "MLCPT_TEST_PRED.csv", info="DOWNLOAD TEST PREDICTION FILE")
    st.write("PREDICTIONS COMPLETE!")
    st.write(f'{test_resp[target_col].nunique()} classes observed. {test_resp.shape}')

    target_cp, ax = plt.subplots()
    sns.countplot(data=test_resp, x=target_col)
    show_plot(target_cp)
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
            if datetime_:
                parsed_cols = []
                for col_ in datetime_:
                    parsed, kind = parse_date_column(df[col_])
                    if kind == "ambiguous":
                        order = st.selectbox(f"{col_}: WHICH COMES FIRST, DAY OR MONTH?", ["DAY", "MONTH"])
                        parsed, _ = parse_date_column(df[col_], day_first=order == "DAY")
                    df[col_] = parsed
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

            #classes become 0, 1, 2... and test rows get -1
            is_train = (df[MARKER] == "train").to_numpy()
            try:
                codes, classes = encode_target(df.loc[is_train, target_col])
            except ValueError as e:
                st.error(str(e))
                st.stop()
            train_labels = classes[codes]
            train_ids = train.loc[df.index[is_train], id_] if id_ in train_cols else None
            encoded = np.full(len(df), -1)
            encoded[is_train] = codes
            df[target_col] = encoded
            st.write("CLASSES: ", ", ".join(f"{label} (as {code})" for code, label in enumerate(classes)))

            target_cp, ax = plt.subplots()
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
            #CatBoost reads text columns itself, rare categories included
            text_features = features.copy()
            for col in text_features.select_dtypes(include=TEXT).columns:
                text_features[col] = text_features[col].fillna("missing").astype(str)
            text_train = text_features[is_train].reset_index(drop=True)
            text_test = text_features[~is_train].reset_index(drop=True)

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

            dum_train_y = dum_df.loc[dum_df[MARKER] == "train", [target_col]].reset_index(drop=True)
            dum_train_y.columns = ["target"]
            dum_test = dum_df[dum_df[MARKER] == "test"].drop([target_col, MARKER], axis=1)
            
            #feature scaling
            with st.spinner('Feature scaling....'):
                train_scaled, test_scaled = feature_scaling(dum_train, dum_test)
            
            st.subheader("Train Data")
            
            train_out = with_id_and_target(train_scaled, id_, train_ids, target_col, train_labels)
            st.dataframe(train_out.head(200))
            st.write(train_out.shape)
            download_csv(train_out, "cpt_train.csv", info="DOWNLOAD TRAIN FILE")
            
            st.subheader("Test Data")
            
            test_out = with_id_and_target(test_scaled, id_, test_id[id_])
            st.dataframe(test_out.head(200))
            st.write(test_out.shape)
            download_csv(test_out, "cpt_test.csv", info="DOWNLOAD TEST FILE")

            #downsample/upsample
            # _train = _target = None
            unique_class = len(classes)
            balance_type = st.selectbox("DOWNSAMPLE/UPSAMPLE YOUR DATA: ", BALANCE_OPTS)
            shares = (dum_train_y["target"].value_counts(normalize=True) * 100).round(1)
            if shares.max() >= 70:
                st.warning("IMBALANCED TRAINING SET DETECTED!")
            st.write("CLASSES IN THE TRAIN DATA: ", ", ".join(f"{classes[code]} ({share}%)" for code, share in shares.items()))
            if balance_type != "DEFAULT":
                #for download only: the model balances its own training rows, after the split
                balanced, balanced_y = balance_out(balance_type, train_scaled, dum_train_y["target"], seed)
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
            tune_cutoff = unique_class == 2 and st.checkbox("TUNE THE CUTOFF FOR F1 (instead of calling a class at 50%)", value=True)

            #one training run belongs to these files, columns and settings
            data_key = (train_df.name, train_df.size, test_df.name, test_df.size, target_col, id_)
            settings_key = (int(pd.util.hash_pandas_object(text_features).sum()), int(pd.util.hash_pandas_object(train_out).sum()), int(pd.util.hash_pandas_object(test_out).sum()),\
                            seed, balance_type, tune_cutoff, str(params))

            if st.button("TRAIN"):
                results = train_all(params, train_scaled, text_train, dum_train_y["target"].to_numpy(), test_scaled, text_test,\
                                    sources, seed, classes, balance_type, tune_cutoff)
                if results:
                    st.session_state["run"] = {
                        "data_key": data_key, "settings_key": settings_key, "results": results, "test_id": test_id,
                        "target_col": target_col, "n_classes": unique_class, "positive": classes[-1],
                        "groups": group_columns(text_train),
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
