from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SEED = 42
DATASETS = ("Wisconsin Breast Cancer", "Wine")
MODELS = ("Logistic Regression", "Random Forest", "XGBoost")
METHODS = ("SHAP", "LIME")
COMPONENTS = ("Fidelity", "Stability", "Consistency", "Robustness", "Manipulation Resistance")
PROTOCOL_VERSION = "1.0"
