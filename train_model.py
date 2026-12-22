import os
import time
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

FEATURES = [
    "dst_port",
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "flow_bytes_s",
    "flow_packets_s",
    "fwd_pkt_len_mean",
    "syn_flag_count",
    "ack_flag_count",
    "iat_mean",
]

LABELS = {0: "Benign", 1: "DDoS", 2: "PortScan", 3: "BruteForce"}


def generate_edge_dataset(n_per_class=2500, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    benign = pd.DataFrame({
        "dst_port": rng.choice([80, 443, 53, 8080], n_per_class),
        "flow_duration": rng.normal(4500, 1500, n_per_class).clip(100, 20000),
        "total_fwd_packets": rng.integers(5, 45, n_per_class),
        "total_bwd_packets": rng.integers(5, 45, n_per_class),
        "flow_bytes_s": rng.normal(12000, 4000, n_per_class).clip(500, 50000),
        "flow_packets_s": rng.normal(40, 15, n_per_class).clip(5, 150),
        "fwd_pkt_len_mean": rng.normal(450, 120, n_per_class).clip(60, 1400),
        "syn_flag_count": rng.choice([0, 1], n_per_class, p=[0.7, 0.3]),
        "ack_flag_count": rng.integers(2, 20, n_per_class),
        "iat_mean": rng.normal(120, 40, n_per_class).clip(10, 500),
        "label": 0,
    })
    rows.append(benign)

    ddos = pd.DataFrame({
        "dst_port": rng.choice([80, 443], n_per_class),
        "flow_duration": rng.normal(800, 300, n_per_class).clip(50, 3000),
        "total_fwd_packets": rng.integers(200, 1500, n_per_class),
        "total_bwd_packets": rng.integers(0, 10, n_per_class),
        "flow_bytes_s": rng.normal(350000, 80000, n_per_class).clip(80000, 900000),
        "flow_packets_s": rng.normal(1800, 400, n_per_class).clip(400, 5000),
        "fwd_pkt_len_mean": rng.normal(64, 15, n_per_class).clip(40, 150),
        "syn_flag_count": rng.integers(15, 100, n_per_class),
        "ack_flag_count": rng.integers(0, 5, n_per_class),
        "iat_mean": rng.normal(2.5, 1.0, n_per_class).clip(0.1, 15),
        "label": 1,
    })
    rows.append(ddos)

    portscan = pd.DataFrame({
        "dst_port": rng.integers(1, 65535, n_per_class),
        "flow_duration": rng.normal(40, 20, n_per_class).clip(1, 200),
        "total_fwd_packets": rng.integers(1, 4, n_per_class),
        "total_bwd_packets": rng.integers(0, 2, n_per_class),
        "flow_bytes_s": rng.normal(2500, 800, n_per_class).clip(100, 8000),
        "flow_packets_s": rng.normal(300, 90, n_per_class).clip(50, 800),
        "fwd_pkt_len_mean": rng.normal(52, 8, n_per_class).clip(40, 90),
        "syn_flag_count": rng.integers(1, 3, n_per_class),
        "ack_flag_count": rng.integers(0, 2, n_per_class),
        "iat_mean": rng.normal(15, 5, n_per_class).clip(1, 50),
        "label": 2,
    })
    rows.append(portscan)

    bruteforce = pd.DataFrame({
        "dst_port": rng.choice([22, 21, 3389], n_per_class),
        "flow_duration": rng.normal(2200, 600, n_per_class).clip(400, 8000),
        "total_fwd_packets": rng.integers(20, 90, n_per_class),
        "total_bwd_packets": rng.integers(15, 70, n_per_class),
        "flow_bytes_s": rng.normal(18000, 5000, n_per_class).clip(4000, 45000),
        "flow_packets_s": rng.normal(85, 25, n_per_class).clip(20, 200),
        "fwd_pkt_len_mean": rng.normal(160, 35, n_per_class).clip(80, 320),
        "syn_flag_count": rng.integers(1, 4, n_per_class),
        "ack_flag_count": rng.integers(15, 65, n_per_class),
        "iat_mean": rng.normal(35, 10, n_per_class).clip(5, 100),
        "label": 3,
    })
    rows.append(bruteforce)

    return pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("app", exist_ok=True)

    print("[1/4] Generating Edge Gateway network dataset...")
    df = generate_edge_dataset()
    df.to_csv("data/edge_traffic.csv", index=False)
    print(f"      Saved {len(df)} records to data/edge_traffic.csv")

    X = df[FEATURES]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[2/4] Training lightweight FCAST-RF Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"      Test Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=list(LABELS.values())))

    print("[3/4] Testing real-time Inference + SHAP Explainability latency...")
    explainer = shap.TreeExplainer(model)
    sample = X_test[y_test == 1].iloc[[0]]

    start = time.perf_counter()
    pred_class = int(model.predict(sample)[0])
    shap_vals = explainer.shap_values(sample)
    latency_ms = (time.perf_counter() - start) * 1000

    if isinstance(shap_vals, list):
        class_shap = shap_vals[pred_class][0]
    elif shap_vals.ndim == 3:
        class_shap = shap_vals[0, :, pred_class]
    else:
        class_shap = shap_vals[0]

    top_reasons = sorted(
        zip(FEATURES, class_shap), key=lambda x: abs(x[1]), reverse=True
    )[:3]

    print(f"      Predicted Attack : {LABELS[pred_class]}")
    print(f"      Total Latency    : {latency_ms:.2f} ms (Prediction + SHAP)")
    print("      Top 3 SHAP Reasons:")
    for feat, val in top_reasons:
        print(f"        - {feat}: {val:+.4f}")

    print("\n[4/4] Saving model artifacts to app/fcast_rf_model.joblib...")
    artifacts = {
        "model": model,
        "features": FEATURES,
        "labels": LABELS,
    }
    joblib.dump(artifacts, "app/fcast_rf_model.joblib")
    print("Done! Phase 1 complete.")


if __name__ == "__main__":
    main()
