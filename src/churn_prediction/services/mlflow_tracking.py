from __future__ import annotations

from contextlib import suppress

import mlflow

from churn_prediction.settings import MLFLOW_TRACKING_URI


def configure_mlflow(experiment_name: str = "tech-challenge-churn") -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with suppress(Exception):
        mlflow.set_experiment(experiment_name)


def log_run(model_name: str, params: dict, metrics: dict) -> None:
    with suppress(Exception):
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
