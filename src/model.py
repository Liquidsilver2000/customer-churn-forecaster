"""Chronological churn models and applicant-level scorecard explanations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from data.generate_data import FEATURE_COLUMNS
from src.preprocessing import NumericPreprocessor

PROBABILITY_COLUMNS = {
    "Logistic regression": "logistic_probability",
    "Tree ensemble": "tree_probability",
    "Eligibility-rate baseline": "baseline_probability",
}


@dataclass
class ModelArtifacts:
    preprocessor: NumericPreprocessor
    logistic: LogisticRegression
    tree: HistGradientBoostingClassifier
    predictions: dict[str, pd.DataFrame]
    train_churn_rate: float


def train_models(labeled: pd.DataFrame, seed: int = 42) -> ModelArtifacts:
    """Fit on months 1–11 and score every chronological partition once."""
    train = labeled.loc[labeled["split"] == "train"]
    if train.empty:
        raise ValueError("training partition is empty")
    x_train = train[FEATURE_COLUMNS]
    y_train = train["churn_next_month"].astype(int)
    if y_train.nunique() < 2:
        raise ValueError("training target must contain both classes")

    preprocessor = NumericPreprocessor().fit(x_train)
    transformed = preprocessor.transform(x_train)
    logistic = LogisticRegression(max_iter=2_000, solver="lbfgs", random_state=seed)
    logistic.fit(transformed, y_train)
    tree = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=160,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    tree.fit(x_train, y_train)
    train_rate = float(y_train.mean())

    predictions: dict[str, pd.DataFrame] = {}
    for split in ("train", "validation", "test"):
        partition = labeled.loc[labeled["split"] == split]
        features = partition[FEATURE_COLUMNS]
        predictions[split] = pd.DataFrame(
            {
                "customer_id": partition["customer_id"].to_numpy(),
                "observed_month": partition["observed_month"].to_numpy(),
                "churn_next_month": partition["churn_next_month"].to_numpy(dtype=int),
                "logistic_probability": logistic.predict_proba(preprocessor.transform(features))[:, 1],
                "tree_probability": tree.predict_proba(features)[:, 1],
                "baseline_probability": np.full(len(partition), train_rate),
            },
            index=partition.index,
        )
    return ModelArtifacts(preprocessor, logistic, tree, predictions, train_rate)


def combine_predictions(labeled: pd.DataFrame, artifacts: ModelArtifacts) -> pd.DataFrame:
    scores = pd.concat(artifacts.predictions.values()).drop(columns="churn_next_month")
    return labeled.merge(
        scores,
        on=["customer_id", "observed_month"],
        how="left",
        validate="one_to_one",
    )


def score_drivers(customer: pd.Series, artifacts: ModelArtifacts) -> tuple[pd.DataFrame, float, float]:
    """Explain one logistic score using centered/scaled training features."""
    raw = customer[FEATURE_COLUMNS].to_frame().T
    transformed = artifacts.preprocessor.transform(raw).iloc[0]
    coefficients = artifacts.logistic.coef_[0]
    rows = []
    for index, feature in enumerate(FEATURE_COLUMNS):
        scaled = float(transformed[feature])
        coefficient = float(coefficients[index])
        rows.append(
            {
                "feature": feature,
                "customer_value": float(customer[feature]),
                "scaled_value": scaled,
                "coefficient": coefficient,
                "contribution": scaled * coefficient,
            }
        )
    drivers = pd.DataFrame(rows)
    intercept = float(artifacts.logistic.intercept_[0])
    log_odds = intercept + float(drivers["contribution"].sum())
    probability = float(1 / (1 + np.exp(-log_odds)))
    return drivers, intercept, probability
