"""Train, compare and evaluate survival models.

1. Hold out 20% of passengers (stratified) as a final test set.
2. Tune each candidate model with 5-fold stratified cross-validation on the rest.
3. Pick the model with the best cross-validated accuracy.
4. Report its metrics on the untouched holdout set.
5. Refit the winning configuration on all labelled data and save it.

Usage:
    python -m titanic.train [--data data/train.csv] [--no-plots]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from . import plots
from .config import (
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_CSV,
)
from .features import RAW_FEATURES, TARGET
from .pipeline import build_pipeline, candidate_models


def load_training_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    missing = [c for c in RAW_FEATURES + [TARGET] if c not in df]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[RAW_FEATURES], df[TARGET].astype(int)


def compare_models(X_train, y_train, n_jobs: int = -1) -> dict[str, dict]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, (estimator, grid) in candidate_models().items():
        start = time.perf_counter()
        search = GridSearchCV(build_pipeline(estimator), grid, cv=cv, scoring="accuracy", n_jobs=n_jobs)
        search.fit(X_train, y_train)
        i = search.best_index_
        results[name] = {
            "search": search,
            "cv_accuracy_mean": float(search.cv_results_["mean_test_score"][i]),
            "cv_accuracy_std": float(search.cv_results_["std_test_score"][i]),
            "best_params": {k.removeprefix("model__").removeprefix("estimator__"): v for k, v in search.best_params_.items()},
        }
        print(
            f"  {name:<20} CV accuracy {results[name]['cv_accuracy_mean']:.3f} "
            f"± {results[name]['cv_accuracy_std']:.3f}   ({time.perf_counter() - start:.1f}s)"
        )
    return results


def holdout_metrics(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def feature_importance(model, X_test, y_test, n_jobs: int = -1) -> pd.DataFrame:
    """Permutation importance of the *engineered* features on the holdout set."""
    engineered = model[:1].transform(X_test)  # raw -> engineered features
    rest = model[1:]  # already-fitted preprocess + classifier
    result = permutation_importance(
        rest, engineered, y_test, scoring="accuracy", n_repeats=30, random_state=RANDOM_STATE, n_jobs=n_jobs
    )
    return (
        pd.DataFrame(
            {"feature": engineered.columns, "importance": result.importances_mean, "std": result.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- figures


def plot_model_comparison(results: dict, best_name: str, out_dir: Path) -> Path:
    names = sorted(results, key=lambda n: results[n]["cv_accuracy_mean"])
    y = np.arange(len(names))
    cv_mean = np.array([results[n]["cv_accuracy_mean"] for n in names])
    cv_std = np.array([results[n]["cv_accuracy_std"] for n in names])
    hold = np.array([results[n]["holdout_accuracy"] for n in names])

    fig, ax = plots.plt.subplots(figsize=(8, 3.8))
    ax.errorbar(cv_mean, y, xerr=cv_std, fmt="o", color=plots.BLUE, ecolor=plots.BLUE, elinewidth=2,
                capsize=0, markersize=8, label="Cross-validation (mean ± 1 sd)", zorder=3)
    ax.scatter(hold, y - 0.22, marker="D", s=40, color=plots.ORANGE, label="Holdout set", zorder=3)
    for yi, m in zip(y, cv_mean):
        ax.annotate(f"{m:.1%}", (m, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9, color=plots.INK)
    ax.set_yticks(y, [f"{n}  (selected)" if n == best_name else n for n in names])
    lo = min((cv_mean - cv_std).min(), hold.min()) - 0.02
    hi = max((cv_mean + cv_std).max(), hold.max()) + 0.02
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, len(names) - 0.4)
    ax.xaxis.set_major_formatter(plots.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Accuracy")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("Cross"))
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    ax.set_title("Model comparison", pad=24)
    return plots.save(fig, out_dir / "model_comparison.png")


def plot_holdout_evaluation(model, X_test, y_test, best_name: str, out_dir: Path) -> Path:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)

    fig, (ax_cm, ax_roc) = plots.plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    ax_cm.imshow(cm, cmap=plots.SEQ_BLUE, vmin=0)
    ax_cm.grid(False)
    for spine in ax_cm.spines.values():
        spine.set_visible(False)
    labels = ["Died", "Survived"]
    ax_cm.set_xticks([0, 1], labels)
    ax_cm.set_yticks([0, 1], labels)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    threshold = cm.max() * 0.55
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum()
            ax_cm.text(j, i, f"{cm[i, j]}\n{share:.0%} of actual", ha="center", va="center", fontsize=10,
                       color="white" if cm[i, j] > threshold else plots.INK)
    ax_cm.set_title("Confusion matrix (holdout)")

    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax_roc.plot([0, 1], [0, 1], color=plots.INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax_roc.text(0.58, 0.535, "random guess", color=plots.INK_2, fontsize=8.5, rotation=45,
                rotation_mode="anchor", transform_rotates_text=True)
    ax_roc.plot(fpr, tpr, color=plots.BLUE, linewidth=2)
    ax_roc.text(0.35, 0.80, f"{best_name}\nAUC = {auc:.3f}", color=plots.INK, fontsize=9.5)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC curve (holdout)")

    fig.tight_layout(w_pad=3)
    return plots.save(fig, out_dir / "holdout_evaluation.png")


def plot_feature_importance(importance: pd.DataFrame, best_name: str, out_dir: Path) -> Path:
    data = importance.iloc[::-1]
    y = np.arange(len(data))
    fig, ax = plots.plt.subplots(figsize=(8, 5.2))
    ax.barh(y, data["importance"], height=0.6, color=plots.BLUE)
    ax.errorbar(data["importance"], y, xerr=data["std"], fmt="none", ecolor=plots.INK_2, elinewidth=1)
    ax.set_yticks(y, data["feature"])
    ax.axvline(0, color=plots.AXIS, linewidth=1)
    ax.xaxis.set_major_locator(plots.MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(plots.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Drop in holdout accuracy when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Permutation feature importance ({best_name})")
    return plots.save(fig, out_dir / "feature_importance.png")


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=TRAIN_CSV, help="Kaggle-format train.csv")
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=METRICS_PATH)
    parser.add_argument("--figures-out", type=Path, default=FIGURES_DIR)
    parser.add_argument("--no-plots", action="store_true", help="skip writing PNG figures")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all CPU cores)")
    args = parser.parse_args(argv)

    X, y = load_training_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Loaded {len(X)} passengers: {len(X_train)} train / {len(X_test)} holdout\n")

    print(f"Tuning candidates with {CV_FOLDS}-fold stratified CV:")
    results = compare_models(X_train, y_train, n_jobs=args.jobs)
    for r in results.values():
        r["holdout_accuracy"] = float(r["search"].best_estimator_.score(X_test, y_test))

    best_name = max(results, key=lambda n: results[n]["cv_accuracy_mean"])
    best = results[best_name]["search"].best_estimator_
    metrics = holdout_metrics(best, X_test, y_test)
    baseline = float(max(y_test.mean(), 1 - y_test.mean()))

    print(f"\nSelected: {best_name}  {results[best_name]['best_params']}")
    print(f"Holdout accuracy {metrics['accuracy']:.3f}  (majority-class baseline {baseline:.3f})")
    print(f"        precision {metrics['precision']:.3f}  recall {metrics['recall']:.3f}  "
          f"F1 {metrics['f1']:.3f}  ROC AUC {metrics['roc_auc']:.3f}")

    importance = feature_importance(best, X_test, y_test, n_jobs=args.jobs)

    if not args.no_plots:
        plots.apply_style()
        written = [
            plot_model_comparison(results, best_name, args.figures_out),
            plot_holdout_evaluation(best, X_test, y_test, best_name, args.figures_out),
            plot_feature_importance(importance, best_name, args.figures_out),
        ]
        print("\n" + "\n".join(f"wrote {p}" for p in written))

    # Final model: same configuration, refit on every labelled passenger.
    final_model = clone(best).fit(X, y)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.model_out)
    print(f"wrote {args.model_out}")

    report = {
        "dataset": {"rows": int(len(X)), "train_rows": int(len(X_train)), "holdout_rows": int(len(X_test)),
                    "survival_rate": float(y.mean())},
        "selected_model": best_name,
        "selected_params": results[best_name]["best_params"],
        "holdout": metrics,
        "majority_class_baseline_accuracy": baseline,
        "models": {
            name: {k: v for k, v in r.items() if k != "search"} for name, r in results.items()
        },
        "feature_importance": importance.round(4).to_dict(orient="records"),
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"wrote {args.metrics_out}")
    return report


if __name__ == "__main__":
    main()
