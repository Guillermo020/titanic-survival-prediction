"""Model pipelines: raw rows -> engineered features -> encoding/scaling -> classifier."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .config import RANDOM_STATE
from .features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TitanicFeatures


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", TitanicFeatures()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def candidate_models() -> dict[str, tuple[object, dict]]:
    """Each candidate is (estimator, small hyper-parameter grid for GridSearchCV)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.1, 0.3, 1.0, 3.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE),
            {"model__max_depth": [5, 7, 10], "model__min_samples_leaf": [1, 3]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 300],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
        # SVC has no predict_proba of its own: Platt-scale it so ROC AUC and
        # --proba work (replacement for the deprecated SVC(probability=True)).
        "SVM (RBF)": (
            CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False),
            {"model__estimator__C": [0.3, 1.0, 3.0], "model__estimator__gamma": ["scale", 0.05]},
        ),
    }
