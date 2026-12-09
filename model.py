import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import rankdata
from xgboost import XGBClassifier

RANDOM_STATE = 42

def to_rank(preds):
    return rankdata(preds) / len(preds)

def get_model_probs(model, train_data, y, test_data):
    model.fit(train_data, y)
    probs = model.predict_proba(test_data)[:, 1]    
    return probs

def get_blend_probs(train_data, y, test_data):
    model_lgb = LGBMClassifier(
        objective="binary",
        metric="auc",
        random_state=RANDOM_STATE,
        num_leaves=25,
        n_estimators=85,
        n_jobs=-1,
        verbosity=-1
    )

    probs_lgb = get_model_probs(model_lgb, train_data, y, test_data)

    model_xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        enable_categorical=True,
        max_depth=3,
        min_child_weight=25,
        learning_rate=0.04,
        n_estimators=2500,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_lambda=5.0,
        scale_pos_weight=1.0,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbosity=0
    )

    probs_xgb = get_model_probs(model_xgb, train_data, y, test_data)

    blend_probs = (
        0.05 * to_rank(probs_lgb)
        + 0.95 * to_rank(probs_xgb)
    )

    return blend_probs

def save_result(test_ids, probs, path='data/submission_lgb_xgb.csv'):
    result = pd.DataFrame({
        'id' : test_ids.values,
        'attrition' : probs
    })

    result.to_csv(path, index=False)

if __name__ == '__main__':
    train_data = pd.read_csv('data/train.csv')
    test_data = pd.read_csv('data/test.csv')

    test_id = test_data.pop('id')
    train_data = train_data.drop(columns=['id'])

    y = (train_data.pop('attrition') == 'Yes').astype('int8')

    cat_columns = train_data.select_dtypes('object').columns
    num_columns = train_data.select_dtypes(include=['int64', 'float64', 'bool']).columns

    for col in cat_columns:
        train_data[col] = train_data[col].astype('category')
        test_data[col] = pd.Categorical(test_data[col], categories=train_data[col].cat.categories)

    blend_probs = get_blend_probs(train_data, y, test_data)
    save_result(test_id, blend_probs)
