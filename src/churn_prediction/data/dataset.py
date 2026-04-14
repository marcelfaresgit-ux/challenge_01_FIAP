from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn_prediction.settings import RAW_DATA_DIR

TARGET_COLUMN = "churn"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "avg_call_minutes",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "payment_method",
    "paperless_billing",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

IBM_COLUMN_MAPPING = {
    "tenure_months": ["tenure_months", "Tenure Months", "tenure"],
    "monthly_charges": ["monthly_charges", "Monthly Charges", "MonthlyCharges"],
    "total_charges": ["total_charges", "Total Charges", "TotalCharges"],
    "support_tickets": ["support_tickets", "Tech Support"],
    "avg_call_minutes": ["avg_call_minutes"],
    "contract_type": ["contract_type", "Contract"],
    "internet_service": ["internet_service", "Internet Service", "InternetService"],
    "payment_method": ["payment_method", "Payment Method", "PaymentMethod"],
    "paperless_billing": ["paperless_billing", "Paperless Billing", "PaperlessBilling"],
    "churn": ["churn", "Churn", "Churn Value", "Churn Value "],
}


@dataclass
class DatasetBundle:
    features: pd.DataFrame
    target: pd.Series


def load_dataset(csv_path: Path | None = None) -> DatasetBundle:
    dataset_path = csv_path or RAW_DATA_DIR / "telco_churn.csv"
    frame = pd.read_csv(dataset_path)
    frame = normalize_dataset(frame)
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    return DatasetBundle(
        features=frame[FEATURE_COLUMNS].copy(),
        target=frame[TARGET_COLUMN].astype(int),
    )


def normalize_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()

    rename_map: dict[str, str] = {}
    for target_column, aliases in IBM_COLUMN_MAPPING.items():
        source_column = _find_first_existing_column(normalized.columns, aliases)
        if source_column is not None:
            rename_map[source_column] = target_column
    normalized = normalized.rename(columns=rename_map)

    if "support_tickets" not in normalized.columns:
        normalized["support_tickets"] = _derive_support_tickets(normalized)

    if "avg_call_minutes" not in normalized.columns:
        normalized["avg_call_minutes"] = _derive_avg_call_minutes(normalized)

    if "total_charges" in normalized.columns:
        normalized["total_charges"] = pd.to_numeric(normalized["total_charges"], errors="coerce")

    if "monthly_charges" in normalized.columns:
        normalized["monthly_charges"] = pd.to_numeric(
            normalized["monthly_charges"],
            errors="coerce",
        )

    if "tenure_months" in normalized.columns:
        normalized["tenure_months"] = pd.to_numeric(normalized["tenure_months"], errors="coerce")

    if "paperless_billing" in normalized.columns:
        normalized["paperless_billing"] = normalized["paperless_billing"].astype(str)

    if "churn" in normalized.columns:
        normalized["churn"] = normalized["churn"].map(_normalize_binary_target)

    return normalized


def _find_first_existing_column(columns, aliases: list[str]) -> str | None:
    for alias in aliases:
        if alias in columns:
            return alias
    return None


def _derive_support_tickets(frame: pd.DataFrame) -> pd.Series:
    if "Tech Support" in frame.columns:
        return (
            frame["Tech Support"]
            .astype(str)
            .map({"Yes": 0, "No": 2, "No internet service": 1})
            .fillna(1)
        )
    if "Online Security" in frame.columns:
        return (
            frame["Online Security"]
            .astype(str)
            .map({"Yes": 0, "No": 1, "No internet service": 0})
            .fillna(1)
        )
    return pd.Series(0, index=frame.index)


def _derive_avg_call_minutes(frame: pd.DataFrame) -> pd.Series:
    if "MonthlyCharges" in frame.columns:
        base = pd.to_numeric(frame["MonthlyCharges"], errors="coerce").fillna(0)
        return (base * 1.8).round(2)
    if "monthly_charges" in frame.columns:
        base = pd.to_numeric(frame["monthly_charges"], errors="coerce").fillna(0)
        return (base * 1.8).round(2)
    return pd.Series(0.0, index=frame.index)


def _normalize_binary_target(value) -> int:
    text = str(value).strip().lower()
    if text in {"1", "yes", "true", "churned"}:
        return 1
    return 0


def split_dataset(
    bundle: DatasetBundle,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        bundle.features,
        bundle.target,
        test_size=test_size,
        random_state=random_state,
        stratify=bundle.target,
    )
