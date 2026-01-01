from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "sales.csv"
MODEL_PATH = BASE_DIR / "artifacts" / "anomaly_model.pt"

APP_NAME = "AI-Driven-Agent"