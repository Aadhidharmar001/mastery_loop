import os
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://masteryloop:masteryloop@localhost:5432/masteryloop",
)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "masteryloop-irt-2pl"
SEED = 42


def load_cfg(path=None):
    with open(path or CONFIGS / "train.yaml") as f:
        return yaml.safe_load(f)
