# Predicting Employee Attrition

My solution for Kaggle Playground Series, Season 6 Episode 12. The model uses employee data to predict whether someone will leave the company (`attrition`). [Competition page](https://www.kaggle.com/competitions/playground-series-s6e12)

## Model

In [model.py](model.py), I blend the prediction ranks from two models, with 95% weight on XGBoost and 5% on LightGBM. Both models train on the full `train.csv` before making test predictions.

[experiments.ipynb](experiments.ipynb) contains the experiments and model comparisons. The blend scored **0.836241 ROC AUC** on a 20% holdout.

**Kaggle score** — **0.8373 ROC AUC**

## Running the model

The dependencies were tested on Python 3.12.0. Download `train.csv` and `test.csv`, put them in `data/`, then run the commands below from the project root. [Kaggle data](https://www.kaggle.com/competitions/playground-series-s6e12/data)

```bash
python -m pip install -r requirements.txt
python model.py
```

The script takes about 1 minute and 50 seconds and writes `submission_lgb_xgb.csv` with the `id` and `attrition` columns.
