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


# --- Prometheus Observability Metrics ---
import time as _prom_time
from fastapi.responses import Response as _PromResponse
from prometheus_client import Counter, Gauge, Histogram, CONTENT_TYPE_LATEST, generate_latest

HTTP_REQUESTS_TOTAL = Counter(
    "fcast_http_requests_total",
    "Total HTTP requests served by FCAST-RF API",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY_SECONDS = Histogram(
    "fcast_request_latency_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
IN_FLIGHT_REQUESTS = Gauge(
    "fcast_in_flight_requests",
    "Number of HTTP requests currently being processed",
)
_TRACKED_PATHS = {"/predict", "/health", "/docs", "/openapi.json"}


@app.middleware("http")
async def _prometheus_middleware(request, call_next):
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)
    endpoint = path if path in _TRACKED_PATHS else "other"
    start = _prom_time.perf_counter()
    IN_FLIGHT_REQUESTS.inc()
    status_code = "500"
    try:
        response = await call_next(request)
        status_code = str(response.status_code)
        return response
    finally:
        elapsed = _prom_time.perf_counter() - start
        IN_FLIGHT_REQUESTS.dec()
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=endpoint,
            status=status_code,
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(endpoint=endpoint).observe(elapsed)


@app.get("/metrics")
def prometheus_metrics():
    return _PromResponse(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
