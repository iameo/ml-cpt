

# ML-CPT (MACHINE LEARNING-CLEAN PROCESS TRAIN)
---

Get fast inference on your data, with a range of tools/algorithms at your disposal.

Visualization included. Code snippets to see what's running under the hood, too.



### Run It
---
You need Python 3.12.

```
git clone https://github.com/iameo/ml-cpt
cd ml-cpt
pip install -r requirements.txt
streamlit run src/main.py
```

To host it on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository, with `src/main.py` as the main file and Python 3.12 under the advanced settings.

To run the tests: `pip install pytest`, then `pytest`.

***SUPPORTS CLASSIFICATION AND REGRESSION TASKS***. The app looks at your target to tell which one you have, and you can change it



### How to Use
---
****use the EXPLORE section****
- The app expects you provide two separate files(train and test) so be sure to include those
- ...the rest is handled automatically, but you can fine-tune as you would like.




### Features
---
- DateTime feature engineering (datetime columns are automatically selected for you)
- Duplicated rows will be dropped
- Columns of type object will be transformed to lower case as to help with cleaning and duplicity(ex: Male and MALE ==> male)
- ID Field selection for final test file (i.e
| ID* | target |
| ------:| -----------:|
| customerID001   | 1 |
| customerID00109 | 0 |
| .    | . |
| .    | . |

- Target column is automatically collected (looks for "target", "claim", "prediction", "response", then for a column only the train file has; you can also pick the desired target column)
- Retain Missing Data as you want(default is 50%) and you can also choose how to treat the missing data(default is mode)
- Visualization
- Selecting features to drop
- Keep columns the rules do not allow (coordinates, for example) out of every model, and still have them in the cleaned download
- Constant and ID-like columns dropping (ID has been stored before this)
- Rare categories grouped as "other", keeping as many of the common ones as you want (default is 20)
- GetDummies on categorical features (drop_first is True)
- Choose scaler (Standardization or Normalization)
- Download your processed dataset(train, test), with the ID and target included
- Pick the metric the competition uses (F1, accuracy, AUC or log loss for classes, RMSE or MAE for amounts). The cutoff, the model comparison, the blend and the submission file all follow it
- 5-fold cross validation, split the way the competition does it: at random, by group (one customer's rows stay together), by date (train on the past, score what came next) or by area (neighbours on a map stay together). The app suggests one
- Cleaning is learned inside each fold, so the held-out rows stay unseen
- Repeat with several seeds for a steadier score, with a "give or take" next to it, and a "no model" line to beat
- SMOTE, RANDOM OVER/UNDER SAMPLER FOR IMBALANCED DATASET! (applied to the rows a model trains on, never to the rows it is scored on)
- Algorithm selection (Catboost, Knn, LightGBM, RandomForest and Xgboost), or compare all five and a blend at once
- Cutoff tuned for the metric when there are two classes
- Nothing trains until you press TRAIN, and the results stay until you train again
- Detailed report on prediction
- For regression, predictions can be kept within a range, such as 0 to 1
- The columns that drive the predictions, from SHAP values
- Scores for each group in a column, to spot a model that works worse for some rows
- Save Test prediction to obtain a baseline model score on your Hackathon


### CONTRIBUTION
---
If your dataset fails to parse correctly then it's a sign for you to contribute to the project. Be sure to checkout on a new branch for any feature/fix you add. :)

To contribute: [here](https://github.com/iameo/ml-cpt)

### PERFORMANCE
---
Did you get a score with our test prediction? Kindly include that below(screenshot or in writing)

- UmojaHack Nigeria: AXA Vehicle Insurance Claim Challenge by UmojaHack Africa (on ZINDI) - ~37.6% (72nd ranking) [base selections]


#### UNSUPPORTED DATASET 
If you have a dataset that fails using this app, kindly include it [here](https://github.com/iameo/ml-cpt) as a PR.
