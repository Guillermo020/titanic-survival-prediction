"""Predict survival for new passengers with the trained model.

Usage:
    # Kaggle submission file from the competition's test.csv
    python -m titanic.predict --input data/test.csv --output submission.csv

    # include the predicted survival probability
    python -m titanic.predict --input data/test.csv --output predictions.csv --proba
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import MODEL_PATH


def load_model(path: Path = MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m titanic.train` first.")
    return joblib.load(path)


def predict_passengers(passengers: pd.DataFrame, model=None, proba: bool = False) -> pd.DataFrame:
    """Return a frame with ``Survived`` (0/1) and optionally ``SurvivalProbability``.

    ``passengers`` uses the raw Kaggle columns (Pclass, Name, Sex, Age, SibSp,
    Parch, Fare, Cabin, Embarked); missing optional values are imputed.
    """
    model = model if model is not None else load_model()
    out = pd.DataFrame(index=passengers.index)
    if "PassengerId" in passengers:
        out["PassengerId"] = passengers["PassengerId"]
    out["Survived"] = model.predict(passengers).astype(int)
    if proba:
        out["SurvivalProbability"] = model.predict_proba(passengers)[:, 1].round(4)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="CSV of passengers (Kaggle test.csv format)")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--proba", action="store_true", help="add a SurvivalProbability column")
    args = parser.parse_args(argv)

    passengers = pd.read_csv(args.input)
    predictions = predict_passengers(passengers, model=load_model(args.model), proba=args.proba)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"wrote {len(predictions)} predictions to {args.output} "
          f"(predicted survival rate {predictions['Survived'].mean():.1%})")


if __name__ == "__main__":
    main()
