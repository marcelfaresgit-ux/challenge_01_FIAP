from __future__ import annotations

import json

import joblib
import torch

from churn_prediction.settings import (
    BASELINE_PATH,
    METRICS_PATH,
    MLP_STATE_PATH,
    MODELS_DIR,
    PIPELINE_PATH,
)


def persist_artifacts(preprocessor, baseline_model, mlp_model, metrics_payload: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PIPELINE_PATH)
    joblib.dump(baseline_model, BASELINE_PATH)
    torch.save(mlp_model.state_dict(), MLP_STATE_PATH)
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
