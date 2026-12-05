import joblib
import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.joblib"

model = joblib.load(MODEL_PATH)


def predict_churn(customers_data :dict):
    input_df = pd.DataFrame([customers_data])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    return {
        "churn prediction": "Yes" if prediction ==1 else "NO",
        "churn probability": round(float(probability),4)
    }