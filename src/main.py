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


import sklearn
import sys

import datetime


from funcs import (get_content, reduce_mem_usage, date_catcher, date_parser_v1, check_relationship, remove_features,\
     remove_mono_unique, download_csv, model_parameter, build_model, initialize_model, download_csv, feature_scaling,\
         balance_out, BALANCE_OPTS, lower_text, parse_date_column, fill_missing,\
             MARKER, read_table, guess_target, encode_target, f1)

from raw_code import df_head, df_shape, plot_target, heatmap_code, heatmap_sns


pd.options.mode.chained_assignment = None

plt.rcParams.update({'figure.max_open_warning':0})
sns.set_theme(style="darkgrid")


MODELS = ['CATBOOST', 'KNN', 'RANDOMFOREST', 'XGBOOST']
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
            encoded = np.full(len(df), -1)
            encoded[is_train] = codes
            df[target_col] = encoded
            st.write("CLASSES: ", ", ".join(f"{label} (as {code})" for code, label in enumerate(classes)))

            target_cp, ax = plt.subplots()
            sns.countplot(data=df[is_train], x=target_col)
            st.pyplot(target_cp)
            plot_target()
            
            if len(datetime_) < 1:
                st.write("NO DATETIME COLUMN FOUND. SKIPPING......")
            else:
                with st.spinner("INITIALIZING DATE FEATURE ENGINEERING VIA SANGO SHRINE...."):
                    date_parser_v1(df, datetime_)
            
            df = df.apply(lambda col: lower_text(col) if (col.dtype == 'object') else col)

            st.dataframe(df)

            st.write("DATE FEATURE ENGINEERING COMPLETE")
            
            num_df = df.select_dtypes(include=[np.number]).shape[1]
            obj_df = df.select_dtypes(include='object').shape[1]
            if num_df:
                st.write('Numerical column count: ', num_df)
                st.code('''df.select_dtypes(include=[np.number])''', language='python')
            if obj_df:
                cat_cols = [col for col in df.columns if col not in list(df.select_dtypes(include=[np.number]))]
                st.write('Categorical column count: ', obj_df)
                
                #show code
                st.code(
                '''#see categorical columns
df.select_dtypes(include=['object'])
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
                    st.pyplot(heatmap_fig)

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

            with st.spinner('Getting dummies....'):
                exclude_cols = [col for col in new_df.columns if col not in NOT_DUMMY]
                dum_df = pd.get_dummies(new_df[exclude_cols], drop_first=True)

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
            
            st.dataframe(train_scaled.head(200))
            st.write(train_scaled.shape)
            st.markdown(download_csv(train_scaled, "cpt_train.csv", info="DOWNLOAD TRAIN FILE"), unsafe_allow_html=True)
            
            st.subheader("Test Data")
            
            st.dataframe(test_scaled.head(200))
            st.write(test_scaled.shape)
            st.markdown(download_csv(test_scaled, "cpt_test.csv", info="DOWNLOAD TEST FILE"), unsafe_allow_html=True)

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
                balanced, _ = balance_out(balance_type, train_scaled, dum_train_y["target"], seed)
                st.subheader("Train Data (BALANCED)")
                
                st.dataframe(balanced.head(50))
                st.write(balanced.shape)
                st.markdown(download_csv(balanced, "cpt_train_balanced.csv", info="DOWNLOAD BALANCED TRAIN FILE"), unsafe_allow_html=True)

            st.header('TRAINING/TESTING SECTION')

            model = st.sidebar.selectbox('Select Algorithm: ', MODELS)
            
            
            #algorithm selection and hyperparameter tuning
            params = model_parameter(model, unique_class)
            model_ = build_model(model, params, seed)


            _, val_, test_, test_resp = initialize_model(model=model_, Xtrain_file=train_scaled, ytrain_file=dum_train_y["target"], \
                                                        test_file=test_scaled, test_dataframe=test_id, target_var_=target_col, seed=seed, classes=classes, balance_type=balance_type)

            if test_resp is not None:
                # st.write("Train Accuracy (on train data: ", sklearn.metrics.accuracy_score(train_[0], train_[1]))
                st.write("VALIDATION Accuracy (on train data): ", np.round(sklearn.metrics.accuracy_score(val_[0], val_[1])*100, 1), '(%)')
                st.write("TEST Accuracy (on train data): ", np.round(sklearn.metrics.accuracy_score(test_[0], test_[1])*100, 1), '(%)')

                st.write("TEST F1 SCORE (on train data): ", np.round(f1(test_[0], test_[1], unique_class)*100, 1), '(%)')

                st.write(test_resp.head(1000))
                st.write(test_resp.shape)
                st.write("")
                st.markdown(download_csv(test_resp, "MLCPT_TEST_PRED.csv", info="DOWNLOAD TEST PREDICTION FILE"), unsafe_allow_html=True)
                st.write("PREDICTIONS COMPLETE!")
                target_count = len(set(test_resp[target_col]))
                st.write(f'{target_count} classes observed. {test_resp.shape}')

                with st.spinner('Prediction Data'):
                    target_cp, ax = plt.subplots()
                    sns.countplot(data=test_resp, x=target_col)
                    st.pyplot(target_cp)
                plot_target()

                celebratory_type = on_completion() 
                celebratory_type()
                
            else:
                st.error("YOUR MODEL FAILED TO COMPLETE")
            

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
