"""Train and serve a Keras classifier for fictional pump sensors."""
import argparse
import json
import math
from pathlib import Path

from flask import Flask, jsonify, request
import numpy as np
import tensorflow as tf

FEATURES = ('vibration', 'temperature', 'pressure')
MODEL_VERSION = 'synthetic-pump-v1'


def synthetic(seed: int, count: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(count, len(FEATURES))).astype(np.float32)
    signal = 1.2 * x[:, 0] + 0.6 * x[:, 1] - 0.8 * x[:, 2]
    y = (signal + rng.normal(0, 0.12, size=count) > 0.48).astype(np.float32)
    return x, y.reshape(-1, 1)


def train(path: Path, *, steps: int = 180):
    if steps < 1 or path.suffix != '.keras':
        raise ValueError('Use a .keras output path and positive steps')
    tf.keras.utils.set_random_seed(21)
    x, y = synthetic(21, 1024)
    xt, yt = synthetic(22, 384)
    normalizer = tf.keras.layers.Normalization()
    normalizer.adapt(x)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((len(FEATURES),)), normalizer,
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ], name=MODEL_VERSION)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss='binary_crossentropy')
    rng = np.random.default_rng(23)
    for _ in range(steps):
        batch = rng.integers(len(x), size=64)
        model.train_on_batch(x[batch], y[batch])
    result = model(xt, training=False).numpy().ravel()
    predicted = result >= 0.5
    actual = yt.ravel().astype(bool)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return {'accuracy': float(np.mean(predicted == actual)), 'test_rows': len(xt),
            'majority_baseline': float(max(np.mean(actual), 1 - np.mean(actual))),
            'brier': float(np.mean((result - actual) ** 2))}


def create_app(path: Path) -> Flask:
    model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    if model.name != MODEL_VERSION or model.input_shape != (None, len(FEATURES)) \
            or model.output_shape != (None, 1):
        raise ValueError('Artifact incompatible with serving schema')
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 4096

    @app.get('/health')
    def health():
        return jsonify(status='ready', model=MODEL_VERSION)

    @app.post('/predict')
    def predict():
        if not request.is_json:
            return jsonify(error='Content-Type must be application/json'), 415
        row = request.get_json(silent=True)
        if not isinstance(row, dict) or set(row) != set(FEATURES):
            return jsonify(error='Send exactly these fields', fields=FEATURES), 400
        values = [row[name] for name in FEATURES]
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
            return jsonify(error='Each sensor value must be a number in [0, 1]'), 400
        score = float(model(np.array([values], dtype=np.float32), training=False).numpy()[0, 0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            return jsonify(error='Invalid model output'), 503
        return jsonify(model=MODEL_VERSION, alarm_score=score, alarm=score >= 0.5)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'serve'])
    parser.add_argument('--model', type=Path, default=Path('artifacts/pump.keras'))
    args = parser.parse_args()
    if args.action == 'train':
        print(json.dumps(train(args.model), indent=2))
    else:
        create_app(args.model).run(host='127.0.0.1', port=5000)


if __name__ == '__main__':
    main()
