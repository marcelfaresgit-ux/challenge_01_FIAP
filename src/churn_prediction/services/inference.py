from __future__ import annotations

import joblib
import pandas as pd
import torch

from churn_prediction.data.dataset import FEATURE_COLUMNS
from churn_prediction.models.mlp import ChurnMLP
from churn_prediction.settings import MLP_STATE_PATH, PIPELINE_PATH


class InferenceService:
    def __init__(self) -> None:
        self.preprocessor = joblib.load(PIPELINE_PATH)
        transformed_dim = self.preprocessor.transform(
            pd.DataFrame(
                [
                    {
                        "tenure_months": 1,
                        "monthly_charges": 10.0,
                        "total_charges": 10.0,
                        "support_tickets": 0,
                        "avg_call_minutes": 5.0,
                        "contract_type": "Month-to-month",
                        "internet_service": "DSL",
                        "payment_method": "Bank transfer",
                        "paperless_billing": "No",
                    }
                ]
            )
        ).shape[1]
        self.model = ChurnMLP(input_dim=transformed_dim)
        self.model.load_state_dict(torch.load(MLP_STATE_PATH, map_location="cpu"))
        self.model.eval()

    def predict(self, payload: dict) -> tuple[float, int]:
        frame = pd.DataFrame([{column: payload[column] for column in FEATURE_COLUMNS}])
        transformed = self.preprocessor.transform(frame)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        tensor = torch.tensor(transformed, dtype=torch.float32)
        with torch.no_grad():
            probability = float(torch.sigmoid(self.model(tensor)).item())
        prediction = int(probability >= 0.5)
        return probability, prediction
