# FCAST-RF: Explainable Intrusion Detection System (IDS)

Cloud-native, explainable network intrusion detection API built with **Random Forest + SHAP**, served via **FastAPI**, containerized with **Docker**, and deployed on **Kubernetes**.

## Key Highlights
- **Real-time inference + explainability:** Verified at `9.8 ms` latency with top-3 SHAP feature attributions (`POST /predict` on Kubernetes).
- **Reproducible container builds:** `Dockerfile` trains the model inside the image so training and serving share identical `scikit-learn` versions.
- **Orchestration & autoscaling:** Kubernetes `Deployment` (readiness/liveness probes + resource limits), `Service`, and `HorizontalPodAutoscaler` (`minReplicas: 1`, `maxReplicas: 3`).

## Tech Stack
- **ML & Explainability:** Python 3.10, Scikit-learn (Random Forest), SHAP, Pandas, NumPy, Joblib
- **API:** FastAPI, Uvicorn
- **Containers & Orchestration:** Docker, Kubernetes (Docker Desktop / kind)
- **Next Phase:** AWS Cloud Deployment (Phase 5)

## Run with Docker
```bash
docker build -t fcast-rf-ids:v1 .
docker run --name fcast-rf-api -p 8000:8000 fcast-rf-ids:v1
```
Open `http://127.0.0.1:8000/docs` to test `/health` and `/predict`.

## Deploy on Kubernetes
```bash
kubectl apply -f k8s/
kubectl get pods
kubectl get svc
kubectl get hpa
kubectl port-forward svc/fcast-rf-service 8000:8000
```
Open `http://localhost:8000/docs` to interact with the API running inside the Kubernetes pod.

## Screenshots

### Kubernetes Deployment, Service, HPA & Port-Forward
![Kubernetes Status](screenshots/k8s-status.png)

### Real-Time Prediction & SHAP Explainability (`POST /predict`)
![Predict Response](screenshots/swagger-predict.png)

### API Health Check (`GET /health`)
![Health Check](screenshots/swagger-health.png)

### Docker Desktop (Image & Cluster Status)
![Docker Desktop](screenshots/docker-desktop.png)
