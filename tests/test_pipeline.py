import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from titanic.features import RAW_FEATURES, TARGET
from titanic.pipeline import build_pipeline, candidate_models
from titanic.predict import predict_passengers


def test_every_candidate_fits_and_predicts(train_df):
    X, y = train_df[RAW_FEATURES], train_df[TARGET]
    for name, (estimator, _grid) in candidate_models().items():
        model = build_pipeline(estimator).fit(X.iloc[:300], y.iloc[:300])
        pred = model.predict(X.iloc[300:350])
        assert set(np.unique(pred)) <= {0, 1}, name


def test_pipeline_clearly_beats_majority_baseline(train_df):
    X, y = train_df[RAW_FEATURES], train_df[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(build_pipeline(LogisticRegression(max_iter=2000)), X, y, cv=cv)
    baseline = max(y.mean(), 1 - y.mean())  # ~0.62: predict "died" for everyone
    assert scores.mean() > baseline + 0.15


def test_predict_passengers_output_format(train_df):
    model = build_pipeline(LogisticRegression(max_iter=2000)).fit(train_df[RAW_FEATURES], train_df[TARGET])
    new = train_df.drop(columns=[TARGET]).head(5)
    out = predict_passengers(new, model=model, proba=True)
    assert list(out.columns) == ["PassengerId", "Survived", "SurvivalProbability"]
    assert out["Survived"].isin([0, 1]).all()
    assert out["SurvivalProbability"].between(0, 1).all()


def test_sensible_predictions_for_textbook_passengers(train_df):
    model = build_pipeline(LogisticRegression(max_iter=2000)).fit(train_df[RAW_FEATURES], train_df[TARGET])
    passengers = pd.DataFrame([
        {"Pclass": 1, "Name": "Doe, Mrs. Jane", "Sex": "female", "Age": 35, "SibSp": 1, "Parch": 0,
         "Fare": 80.0, "Cabin": "B20", "Embarked": "C"},
        {"Pclass": 3, "Name": "Doe, Mr. John", "Sex": "male", "Age": 28, "SibSp": 0, "Parch": 0,
         "Fare": 7.9, "Embarked": "S"},
    ])
    out = predict_passengers(passengers, model=model, proba=True)
    assert out["Survived"].tolist() == [1, 0]
