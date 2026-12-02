"""Exploratory charts: who survived?

Usage:
    python -m titanic.eda [--data data/train.csv] [--out reports/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .config import FIGURES_DIR, TRAIN_CSV
from .features import extract_title, family_group


def _rates(df: pd.DataFrame, by: pd.Series, order: list[str]):
    grouped = df["Survived"].groupby(by)
    rate = grouped.mean().reindex(order)
    n = grouped.size().reindex(order).fillna(0).astype(int)
    return order, rate.to_numpy(), n.to_numpy()


def survival_rates_figure(df: pd.DataFrame, out_dir: Path) -> Path:
    overall = df["Survived"].mean()
    age_band = pd.cut(df["Age"], bins=[0, 12, 18, 35, 60, np.inf],
                      labels=["0-12", "13-18", "19-35", "36-60", "60+"], right=True).astype(str)
    age_band = age_band.where(df["Age"].notna(), "Unknown")
    family = family_group(df["SibSp"] + df["Parch"] + 1)

    panels = [
        ("Sex", df["Sex"].str.capitalize(), ["Female", "Male"]),
        ("Passenger class", df["Pclass"].map({1: "1st", 2: "2nd", 3: "3rd"}), ["1st", "2nd", "3rd"]),
        ("Title", extract_title(df["Name"]), ["Mrs", "Miss", "Master", "Rare", "Mr"]),
        ("Age", age_band, ["0-12", "13-18", "19-35", "36-60", "60+", "Unknown"]),
        ("Family size", family, ["Alone", "Small", "Large"]),
        ("Port of embarkation", df["Embarked"].map({"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}),
         ["Cherbourg", "Queenstown", "Southampton"]),
    ]

    fig, axes = plots.plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (title, by, order) in zip(axes.flat, panels):
        labels, rates, counts = _rates(df, by, order)
        plots.rate_bars(ax, labels, rates, counts=counts, reference=overall)
        ax.set_title(title)
        if ax in axes[:, 0]:
            ax.set_ylabel("Survival rate")
        ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle(
        f"Survival rate by passenger group  (dashed line = overall rate, {overall:.0%})",
        x=0.01, ha="left", fontsize=14, fontweight="bold", color=plots.INK,
    )
    fig.tight_layout(h_pad=2.5)
    return plots.save(fig, out_dir / "survival_rates.png")


def sex_class_figure(df: pd.DataFrame, out_dir: Path) -> Path:
    classes = [1, 2, 3]
    table = df.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean").reindex(classes)
    x = np.arange(len(classes))
    width = 0.36

    fig, ax = plots.plt.subplots(figsize=(7.5, 4.5))
    series = [("female", "Female", plots.BLUE, -width / 2), ("male", "Male", plots.ORANGE, width / 2)]
    for key, label, color, offset in series:
        bars = ax.bar(x + offset, table[key], width=width - 0.03, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in table[key]], padding=3, fontsize=9, color=plots.INK)
    ax.set_xticks(x, ["1st class", "2nd class", "3rd class"])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plots.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Survival rate")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2)
    ax.set_title("Survival by sex and class: most women in 1st and 2nd class survived")
    return plots.save(fig, out_dir / "sex_class_survival.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=TRAIN_CSV)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)

    plots.apply_style()
    df = pd.read_csv(args.data)
    for path in (survival_rates_figure(df, args.out), sex_class_figure(df, args.out)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
