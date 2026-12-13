from pathlib import Path
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
DATA_URL = BASE_DIR / '../data/credit_scoring.csv'

def load_data(data_url=DATA_URL):
    df = pd.read_csv(data_url)

    return df

def split_60_20_20(df):
    train_val, test = train_test_split(
    df,
    test_size=0.2,
    random_state=1,
    stratify=df['status']
    )

    train, val = train_test_split(
        train_val,
        test_size=0.25,
        random_state=1,
        stratify=train_val['status']
    )

    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    X_train_val = train_val.drop(columns='status')
    X_train = train.drop(columns='status')
    X_val = val.drop(columns='status')
    X_test = test.drop(columns='status')

    y_train_val =(train_val.status == 'default').astype('int').values
    y_train = (train.status == 'default').astype('int').values
    y_val = (val.status == 'default').astype('int').values
    y_test = (test.status == 'default').astype('int').values


    return {
        'X_train_val': X_train_val,
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train_val': y_train_val,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test
    }

def build_processor(df):
    categorical = df.select_dtypes(include=['object', 'str']).columns.to_list()
    numerical = df.select_dtypes(include=['number']).columns.to_list()

    preprocessor = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical),
        ('numerical', SimpleImputer(strategy='constant', fill_value=0), numerical)
    ])

    return preprocessor


def train_dt(preprocessor, X_train, y_train, params=None):
    if params is None:
        params = {'random_state': 1}

    model = make_pipeline(
        preprocessor,
        DecisionTreeClassifier(**params)
    )

    model.fit(X_train, y_train)

    return model

def evaluate(model, X_val, y_val, threshold=0.5):
    val_pred_proba = model.predict_proba(X_val)[:, 1]

    val_pred = (val_pred_proba >= threshold).astype(int)

    auc = roc_auc_score(y_val, val_pred_proba)
    recall = recall_score(y_val, val_pred)
    precision = precision_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)

    return {
        'threshold': threshold,
        'auc': auc,
        'recall': recall,
        'precision': precision,
        'f1': f1
    }

def tune_dt(preprocessor, X_train, y_train, scoring='roc_auc'):
    model = make_pipeline(
        preprocessor,
        DecisionTreeClassifier(random_state=1)
    )

    param_grid = {
        'decisiontreeclassifier__max_depth': [2, 3, 4, 5, 6, 10, None],
        'decisiontreeclassifier__min_samples_leaf': [1, 5, 10, 15, 20, 50, 100]
    }
    kfold = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=scoring,
        cv=kfold,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    return grid_search


def evaluate_thresholds(model, X_val, y_val, thresholds=None):

    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.05)

    y_pred_proba = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        results.append({
            'threshold': threshold,
            'recall': recall_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'f1': f1_score(y_val, y_pred, zero_division=0),
        })

    return pd.DataFrame(results)


# random forest
def train_rf(preprocessor, X_train, y_train, params=None):
    if params is None:
        params = {'random_state': 1, 'n_jobs': -1}

    model = make_pipeline(
        preprocessor,
        RandomForestClassifier(**params)
    )

    model.fit(X_train, y_train)

    return model


def tune_rf(preprocessor, X_train, y_train, scoring='roc_auc'):
    model = make_pipeline(
        preprocessor,
        RandomForestClassifier(random_state=1, n_jobs=-1)
    )

    param_grid = {
        'randomforestclassifier__n_estimators': [100, 200, 300],
        'randomforestclassifier__max_depth': [5, 10, 15],
        'randomforestclassifier__min_samples_leaf': [1, 3, 5, 10, 50],
        'randomforestclassifier__max_features': ['sqrt', 'log2']
    }

    kfold = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=scoring,
        cv=kfold,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    return grid_search

def train_xgb(preprocessor, X_train, y_train, params=None):
    if params is None:
        params = {
            'n_estimators': 200,
            'max_depth': 3,
            'learning_rate': 0.1,
            'min_child_weight': 3,
            'random_state': 1,
            'eval_metric': 'auc'
        }

    model = make_pipeline(
        preprocessor,
        XGBClassifier(**params)
    )

    model.fit(X_train, y_train)

    return model

def tune_xgb(preprocessor, X_train, y_train, scoring='roc_auc'):

    model = make_pipeline(
        preprocessor,
        XGBClassifier(
            random_state=1,
            eval_metric='auc'
        )
    )

    param_grid = {
        'xgbclassifier__n_estimators': [100, 200, 300],
        'xgbclassifier__max_depth': [3,4,5,6,7],
        'xgbclassifier__learning_rate': [0.01, 0.05, 0.1, 0.3],
        'xgbclassifier__min_child_weight': [1, 3, 5, 10]
    }

def save_model(model, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(output_file, 'wb') as f_out:
            pickle.dump(model, f_out)
        print(f'Model saved to {output_file}')
        return model

    except Exception as e:
        print(f'Error saving model: {e}')
        return None

def train_final_model(df, best_params, output_file):
    
    params = {
        key.replace('randomforestclassifier__', ''): value
        for key, value in best_params.items()
    }

    # train on entire dataset and save the model

    X = df.drop(columns='status')
    y = (df['status'] == 'default').astype(int)

    preprocessor = build_processor(X)

    # Train final random forest using best params
    final_model = make_pipeline(
        preprocessor,
        RandomForestClassifier(
            **params,
            random_state=1,
            n_jobs=-1
        )
    )

    final_model.fit(X, y)

    saved_model = save_model(final_model,output_file )
    if saved_model is None:
        raise RuntimeError('Model could not be saved.')

    return saved_model