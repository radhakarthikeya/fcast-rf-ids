import time
import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="FCAST-RF Explainable IDS API", version="1.0.0")

# Load trained model artifacts
artifacts = joblib.load("app/fcast_rf_model.joblib")
model = artifacts["model"]
FEATURES = artifacts["features"]
LABELS = artifacts["labels"]
explainer = shap.TreeExplainer(model)


class NetworkFlow(BaseModel):
    dst_port: int
    flow_duration: float
    total_fwd_packets: int
    total_bwd_packets: int
    flow_bytes_s: float
    flow_packets_s: float
    fwd_pkt_len_mean: float
    syn_flag_count: int
    ack_flag_count: int
    iat_mean: float


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "FCAST-RF"}


@app.post("/predict")
def predict_intrusion(flow: NetworkFlow):
    start = time.perf_counter()

    df = pd.DataFrame([flow.model_dump()])[FEATURES]
    pred_class = int(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0]
    confidence = float(probabilities[pred_class])

    shap_vals = explainer.shap_values(df)
    if isinstance(shap_vals, list):
        class_shap = shap_vals[pred_class][0]
    elif shap_vals.ndim == 3:
        class_shap = shap_vals[0, :, pred_class]
    else:
        class_shap = shap_vals[0]

    top_reasons = [
        {"feature": feat, "impact": round(float(val), 4)}
        for feat, val in sorted(
            zip(FEATURES, class_shap), key=lambda x: abs(x[1]), reverse=True
        )[:3]
    ]

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "prediction": LABELS[pred_class],
        "is_attack": pred_class != 0,
        "confidence": round(confidence, 4),
        "latency_ms": latency_ms,
        "top_reasons": top_reasons,
    }
