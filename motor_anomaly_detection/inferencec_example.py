import pickle
import numpy as np

# Load models and features
scaler = pickle.load(open('models/scaler.pkl', 'rb'))
model_if = pickle.load(open('models/isolation_forest.pkl', 'rb'))
model_lof = pickle.load(open('models/lof_model.pkl', 'rb'))

with open('feature_columns.txt', 'r') as f:
    feature_cols = f.read().splitlines()

from motor_anomaly_detection_pipeline import predict_single_cycle

cycle_features = {
    'mean_current': 17.7,
    'max_current': 20.2,
    'duration_sec': 35.4,
    # ...fill in other features, rest auto-zero...
}

status, score_if, score_lof = predict_single_cycle(
    cycle_features, feature_cols, scaler, model_if, model_lof
)
print(f"Predicted: {status}, IF: {score_if:.3f}, LOF: {score_lof:.3f}")
