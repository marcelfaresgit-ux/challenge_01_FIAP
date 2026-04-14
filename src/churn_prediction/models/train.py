from __future__ import annotations

import json
import logging
import random

import numpy as np
import torch

from churn_prediction.core.logging import configure_logging
from churn_prediction.data.dataset import load_dataset, split_dataset
from churn_prediction.data.preprocessing import build_preprocessing_pipeline
from churn_prediction.models.baseline import train_baselines
from churn_prediction.models.mlp import train_mlp
from churn_prediction.models.registry import persist_artifacts
from churn_prediction.services.mlflow_tracking import configure_mlflow, log_run

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    configure_logging()
    configure_mlflow()
    set_seed()

    bundle = load_dataset()
    x_train, x_test, y_train, y_test = split_dataset(bundle)

    preprocessor = build_preprocessing_pipeline()
    baselines = train_baselines(preprocessor, x_train, x_test, y_train, y_test)

    fitted_preprocessor = build_preprocessing_pipeline()
    transformed_train = fitted_preprocessor.fit_transform(x_train)
    transformed_test = fitted_preprocessor.transform(x_test)
    mlp_result = train_mlp(transformed_train, transformed_test, y_train, y_test)

    best_baseline = max(baselines, key=lambda result: result.metrics.f1)
    metrics_payload = {
        "baseline_results": {item.name: item.metrics.to_dict() for item in baselines},
        "mlp": mlp_result.metrics.to_dict(),
        "training_history": mlp_result.training_history,
    }

    persist_artifacts(
        fitted_preprocessor,
        best_baseline.estimator,
        mlp_result.model,
        metrics_payload,
    )

    for item in baselines:
        log_run(item.name, {"family": "baseline"}, item.metrics.to_dict())
    log_run(
        "mlp",
        {"family": "neural_network", "hidden_dims": "64,32"},
        mlp_result.metrics.to_dict(),
    )

    LOGGER.info(
        "training_finished",
        extra={"extra_context": json.loads(json.dumps(metrics_payload))},
    )


if __name__ == "__main__":
    main()
