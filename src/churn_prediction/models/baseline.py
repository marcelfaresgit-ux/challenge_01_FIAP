from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.models.metrics import ClassificationMetrics, evaluate_predictions


@dataclass
class BaselineResult:
    name: str
    estimator: Pipeline
    metrics: ClassificationMetrics


def train_baselines(
    preprocessor,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> list[BaselineResult]:
    candidates = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1_000, class_weight="balanced"),
    }

    results: list[BaselineResult] = []
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        y_score = _predict_scores(pipeline, x_test)
        metrics = evaluate_predictions(y_test.to_numpy(), y_pred, y_score)
        results.append(BaselineResult(name=name, estimator=pipeline, metrics=metrics))
    return results


def _predict_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(features)[:, 1]
    return pipeline.decision_function(features)
