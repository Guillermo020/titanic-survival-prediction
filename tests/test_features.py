import numpy as np
import pandas as pd
import pytest

from titanic.features import ENGINEERED_FEATURES, TitanicFeatures, deck_from_cabin, extract_title


def test_extract_title_normalises_and_groups_rare_titles():
    names = pd.Series([
        "Braund, Mr. Owen Harris",
        "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
        "Sagesser, Mlle. Emma",
        "Aubart, Mme. Leontine Pauline",
        "Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)",
        "Oliva y Ocana, Dona. Fermina",
        "Palsson, Master. Gosta Leonard",
        "no title here",
    ])
    assert extract_title(names).tolist() == ["Mr", "Mrs", "Miss", "Mrs", "Rare", "Rare", "Master", "Rare"]


def test_deck_from_cabin_groups_letters_and_marks_unknown():
    cabins = pd.Series(["C85", "E46", "G6", "T", np.nan])
    assert deck_from_cabin(cabins).tolist() == ["ABC", "DE", "FG", "ABC", "U"]


def test_transform_has_no_missing_values(train_df):
    features = TitanicFeatures().fit_transform(train_df)
    assert list(features.columns) == ENGINEERED_FEATURES
    assert len(features) == len(train_df)
    assert not features.isna().any().any()


def test_age_imputed_from_title_median(train_df):
    fe = TitanicFeatures().fit(train_df)
    boy = pd.DataFrame([{"Pclass": 3, "Name": "Doe, Master. John", "Sex": "male", "Age": np.nan}])
    out = fe.transform(boy)
    assert out.loc[0, "Age"] == pytest.approx(fe.age_median_by_title_["Master"])
    assert out.loc[0, "Age"] < 10
    assert out.loc[0, "AgeMissing"] == 1


def test_minimal_passenger_and_unseen_values_are_handled(train_df):
    fe = TitanicFeatures().fit(train_df)
    rows = pd.DataFrame([
        {"Pclass": 1, "Name": "Oliva y Ocana, Dona. Fermina", "Sex": "female"},
        {"Pclass": 3, "Name": "Doe, Mr. John", "Sex": "male", "Age": 30, "Fare": np.nan, "Embarked": np.nan},
    ])
    out = fe.transform(rows)
    assert not out.isna().any().any()
    assert out.loc[0, "Title"] == "Rare"
    assert out.loc[1, "Embarked"] == fe.embarked_mode_


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="Sex"):
        TitanicFeatures().fit(pd.DataFrame({"Pclass": [1], "Name": ["Doe, Mr. John"]}))
