from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PIPELINE_PATH = MODELS_DIR / "preprocessing_pipeline.joblib"
BASELINE_PATH = MODELS_DIR / "baseline_model.joblib"
MLP_STATE_PATH = MODELS_DIR / "mlp_model.pt"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MODEL_CARD_PATH = PROJECT_ROOT / "docs" / "model_card.md"
MLFLOW_TRACKING_URI = (PROJECT_ROOT / "mlruns").resolve().as_uri()
