"""Feature engineering for the Titanic dataset.

Everything that learns from data (median ages, median fares, the most common
port) lives inside ``TitanicFeatures.fit`` so it is learned from the training
fold only. That keeps cross-validation honest and lets the saved pipeline take
raw Kaggle-format rows at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Raw columns the pipeline expects (Kaggle train.csv / test.csv format).
RAW_FEATURES = [
    "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]
TARGET = "Survived"

# Common honorifics map to themselves (or their English equivalent);
# anything else (Dr, Rev, Col, Countess, ...) is grouped as "Rare".
TITLE_MAP = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}

# Cabin letters grouped into coarse deck bands; "U" = unknown cabin.
DECK_MAP = {"A": "ABC", "B": "ABC", "C": "ABC", "T": "ABC", "D": "DE", "E": "DE", "F": "FG", "G": "FG"}

NUMERIC_FEATURES = ["Pclass", "Age", "LogFare", "SibSp", "Parch", "FamilySize"]
BINARY_FEATURES = ["IsFemale", "IsAlone", "HasCabin", "AgeMissing"]
CATEGORICAL_FEATURES = ["Title", "Embarked", "Deck", "FamilyGroup"]
ENGINEERED_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def extract_title(names: pd.Series) -> pd.Series:
    """Pull the honorific out of names like ``"Braund, Mr. Owen Harris"``."""
    raw = names.astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna("Rare")


def family_group(size: pd.Series) -> pd.Series:
    """Bucket family size: travelling alone, small family (2-4), large family (5+)."""
    return pd.cut(size, bins=[0, 1, 4, np.inf], labels=["Alone", "Small", "Large"]).astype(str)


def deck_from_cabin(cabin: pd.Series) -> pd.Series:
    return cabin.astype("string").str[0].map(DECK_MAP).fillna("U").astype(str)


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Turn raw passenger rows into model-ready features.

    Learned during ``fit``:
      * median age per title (``Master`` ~ boys, ``Miss`` ~ younger women, ...)
      * median fare per passenger class
      * most common embarkation port
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = self._check(X)
        titles = extract_title(X["Name"])
        self.global_age_median_ = float(X["Age"].median())
        self.age_median_by_title_ = X["Age"].groupby(titles).median().dropna().to_dict()
        self.global_fare_median_ = float(X["Fare"].median())
        self.fare_median_by_class_ = X["Fare"].groupby(X["Pclass"]).median().dropna().to_dict()
        mode = X["Embarked"].mode()
        self.embarked_mode_ = mode.iloc[0] if not mode.empty else "S"
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._check(X)
        out = pd.DataFrame(index=X.index)

        title = extract_title(X["Name"])
        out["Title"] = title

        age_missing = X["Age"].isna()
        title_age = title.map(self.age_median_by_title_).fillna(self.global_age_median_)
        out["Age"] = X["Age"].fillna(title_age).astype(float)
        out["AgeMissing"] = age_missing.astype(int)

        class_fare = X["Pclass"].map(self.fare_median_by_class_).fillna(self.global_fare_median_)
        out["LogFare"] = np.log1p(X["Fare"].fillna(class_fare).clip(lower=0).astype(float))

        out["Pclass"] = X["Pclass"].astype(int)
        out["SibSp"] = X["SibSp"].fillna(0).astype(int)
        out["Parch"] = X["Parch"].fillna(0).astype(int)
        out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
        out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
        out["FamilyGroup"] = family_group(out["FamilySize"])

        out["IsFemale"] = (X["Sex"].astype(str).str.lower() == "female").astype(int)
        out["HasCabin"] = X["Cabin"].notna().astype(int)
        out["Deck"] = deck_from_cabin(X["Cabin"])
        out["Embarked"] = X["Embarked"].astype("string").fillna(self.embarked_mode_).astype(str)

        return out[ENGINEERED_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ENGINEERED_FEATURES, dtype=object)

    @staticmethod
    def _check(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TitanicFeatures expects a pandas DataFrame with the raw Kaggle columns")
        X = X.copy()
        # Optional columns may be absent when predicting a hand-built passenger.
        for col in ("Age", "Fare", "Cabin", "Embarked", "Ticket"):
            if col not in X:
                X[col] = np.nan
        for col in ("SibSp", "Parch"):
            if col not in X:
                X[col] = 0
        missing = [c for c in ("Pclass", "Name", "Sex") if c not in X]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return X
