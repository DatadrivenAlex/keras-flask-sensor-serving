# Keras + Flask Sensor Serving

Train a small TensorFlow/Keras classifier for a fictional pump, export it, and load the artifact into a Flask service. This example covers the ingestion-to-inference boundary: training-only normalization is embedded in the exported model, the API requires a fixed sensor schema, and responses identify the model version.

```mermaid
flowchart LR
  X[Synthetic sensors] --> T[Train Keras model]
  T --> A[Local .keras artifact]
  A --> F[Flask startup validation]
  R[JSON sensor readings] --> F
  F --> P[Versioned prediction]
```

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest==8.4.1
python sensor_service.py train
python sensor_service.py serve
```

```sh
curl http://127.0.0.1:5000/health
curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' \
  -d '{"vibration":0.9,"temperature":0.4,"pressure":0.2}'
python -m pytest -q
```

Independent synthetic train/test draws are used; the training command prints holdout accuracy, majority baseline and Brier score. The saved example report is one measured run. Inputs are normalized-unit values from 0 to 1, not actual engineering units. The 0.5 decision threshold is illustrative; the score is not validated for real equipment. Only load trusted local artifacts. This is not a medical model, production server, or operational alarm system.

The example achieves 93.5% accuracy against a 53.4% majority baseline on 384 synthetic samples. This result only describes the simulated data generator.
