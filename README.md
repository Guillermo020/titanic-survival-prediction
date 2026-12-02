# Titanic Survival Prediction

Predicting which passengers survived the sinking of the RMS Titanic (15 April 1912) from their
ticket class, sex, age, family and fare, using a leak-free scikit-learn pipeline.

| | |
|---|---|
| **Holdout accuracy** | **80.4%** (vs. 61.5% for always predicting "died") |
| **Cross-validated accuracy** | 83.1% ± 2.2% (5-fold, stratified) |
| **ROC AUC** | 0.859 |
| **Selected model** | Gradient Boosting (100 trees, depth 3, learning rate 0.03) |

## What the data says

![Survival rate by passenger group](reports/figures/survival_rates.png)

- **Sex was the strongest factor.** 74% of women survived compared with 19% of men.
- **Class mattered too.** 63% of 1st-class passengers survived, compared with 24% in 3rd class.
- **Title captures sex and age together.** Boys (*Master*) survived at 57%; adult men (*Mr*) at only 16%.
- **Small families did best.** 58% of people in families of 2–4 survived, compared with 30% of people
  travelling alone and 16% of people in families of 5 or more.

![Survival by sex and class](reports/figures/sex_class_survival.png)

Combining sex and class shows the gap: more than 90% of women in 1st and 2nd class survived, but only
50% of women in 3rd class did.

## Approach

### Feature engineering ([`titanic/features.py`](titanic/features.py))

| Feature | How it is built |
|---|---|
| `Title` | Pulled from the name (`"Braund, Mr. Owen Harris"` → `Mr`). Mlle/Ms → Miss, Mme → Mrs, others → Rare |
| `Age` | Missing ages (20%) filled with the **median age for that title**, so a missing *Master* becomes a child, not a 28-year-old |
| `AgeMissing` | Flag for imputed ages |
| `FamilySize`, `IsAlone`, `FamilyGroup` | `SibSp + Parch + 1`, bucketed into Alone / Small (2–4) / Large (5+) |
| `Deck`, `HasCabin` | Cabin letter grouped into ABC / DE / FG / Unknown (77% of cabins are unknown) |
| `LogFare` | `log1p(Fare)`; missing fares filled with the median for that class |
| `IsFemale`, `Pclass`, `Embarked` | Encoded directly; missing ports filled with the most common port |

All imputation values are learned inside `TitanicFeatures.fit()`, so they come **only from the training
fold** during cross-validation. The saved model is a single `Pipeline` that takes raw Kaggle-format rows:

```
raw CSV rows → TitanicFeatures → scale numerics / one-hot categoricals → classifier
```

### Model selection ([`titanic/train.py`](titanic/train.py))

1. Set aside a stratified **20% holdout** (179 passengers) that is not used for tuning.
2. Tune four model families with `GridSearchCV` (5-fold stratified CV) on the remaining 712 passengers.
3. Select the model with the best **cross-validated** accuracy, never by holdout score.
4. Report the selected model's holdout metrics, then refit it on all 891 passengers and save it.

![Model comparison](reports/figures/model_comparison.png)

| Model | CV accuracy | Holdout accuracy | Best parameters |
|---|---|---|---|
| **Gradient Boosting** (selected) | **83.1% ± 2.2%** | 80.4% | 100 trees, depth 3, learning rate 0.03 |
| Random Forest | 83.1% ± 2.1% | 82.7% | max depth 5, min samples per leaf 3 |
| Logistic Regression | 82.9% ± 2.9% | 82.7% | C = 3.0 |
| SVM (RBF, Platt-calibrated) | 82.9% ± 2.3% | 83.2% | C = 1.0, gamma = 0.05 |

All four models are within one standard deviation of each other. Gradient Boosting and Random Forest
are tied: Gradient Boosting is ahead by 0.001 percentage points. On a dataset this small, the choice of
features matters more than the choice of algorithm. The selected model has the lowest
holdout score here, which is expected noise on 179 passengers (one passenger = 0.56 percentage points).
Picking the model by its holdout score would leak information from the test set into model selection.

### Evaluation on the holdout set

![Confusion matrix and ROC curve](reports/figures/holdout_evaluation.png)

| Metric | Value |
|---|---|
| Accuracy | 80.4% |
| Precision (survived) | 81.5% |
| Recall (survived) | 63.8% |
| F1 (survived) | 0.715 |
| ROC AUC | 0.859 |

The model is cautious about predicting survival. When it predicts that someone survived, it is right
81% of the time, but it misses about a third of the actual survivors. 19 of the 25 missed survivors
are men, a group the model has learned mostly did not survive. 8 of the 10 false alarms are
3rd-class women and 1st-class men, the two sex-and-class groups whose survival rates are closest to 50%.

![Permutation feature importance](reports/figures/feature_importance.png)

`Title` and `Pclass` carry most of the signal. Permutation importance is measured on the 179-passenger
holdout set, so features with near-zero or slightly negative bars (`HasCabin`, `Deck`, `LogFare`) add
little beyond what class and title already provide.

All numbers above are written to [`reports/metrics.json`](reports/metrics.json) by the training script.

## Project structure

```
├── data/
│   └── train.csv              # Kaggle training set (891 labelled passengers)
├── titanic/
│   ├── config.py              # paths, random seed, split sizes
│   ├── features.py            # TitanicFeatures transformer (feature engineering)
│   ├── pipeline.py            # preprocessing + candidate models and grids
│   ├── train.py               # tune, compare, evaluate, save    → python -m titanic.train
│   ├── predict.py             # predict new passengers           → python -m titanic.predict
│   ├── eda.py                 # exploratory charts               → python -m titanic.eda
│   └── plots.py               # shared chart styling
├── reports/
│   ├── metrics.json           # all metrics from the last training run
│   └── figures/               # charts used in this README
├── tests/                     # pytest suite (features, pipeline, predictions)
├── .github/workflows/ci.yml   # runs tests and training on every push
└── requirements.txt
```

## Quickstart

Requires Python 3.10 or newer.

```bash
git clone <this-repo-url>
cd titanic-survival-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python -m titanic.eda        # exploratory charts      → reports/figures/
python -m titanic.train      # train and evaluate (~15s) → models/titanic_model.joblib, reports/
pytest                       # run the test suite
```

### Make predictions

From a CSV in the Kaggle format (for example, the competition's `test.csv`):

```bash
python -m titanic.predict --input data/test.csv --output submission.csv
python -m titanic.predict --input data/test.csv --output predictions.csv --proba   # adds probabilities
```

From Python, for any passengers you make up. Only `Pclass`, `Name` and `Sex` are required; anything
missing is filled in the same way as during training:

```python
import pandas as pd
from titanic.predict import predict_passengers

passengers = pd.DataFrame([
    {"Name": "Doe, Mr. John", "Sex": "male", "Age": 20, "Pclass": 3, "Fare": 8.05, "Embarked": "S"},
    {"Name": "Smith, Miss. Anna", "Sex": "female", "Age": 17, "Pclass": 1, "Parch": 1,
     "Fare": 151.55, "Cabin": "B52", "Embarked": "S"},
])
print(predict_passengers(passengers, proba=True))
#    Survived  SurvivalProbability
# 0         0               0.1275
# 1         1               0.9090
```

### Kaggle submission

1. Download `test.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data)
   into `data/`.
2. Run `python -m titanic.train`, then `python -m titanic.predict --input data/test.csv --output submission.csv`.
3. Upload `submission.csv` to Kaggle.

## Ideas for improvement

- **Ticket and surname groups.** Families and groups travelling together tended to survive or die
  together. Group-survival features are behind many of the top Kaggle scores.
- **Stacking or soft voting** across the four models, since they make different mistakes.
- **Threshold tuning** if recall on survivors matters more than overall accuracy.
- **Repeated cross-validation** (for example 10×5-fold) to get tighter estimates for comparing models.

## Data

[`data/train.csv`](data/train.csv) is the standard 891-passenger training set from the
[Kaggle "Titanic: Machine Learning from Disaster"](https://www.kaggle.com/competitions/titanic) competition,
which comes from the Encyclopedia Titanica passenger records.
