import pickle
import pandas as pd
import numpy as np

# Load models/features as above
scaler = pickle.load(open('models/scaler.pkl', 'rb'))
model_if = pickle.load(open('models/isolation_forest.pkl', 'rb'))
model_lof = pickle.load(open('models/lof_model.pkl', 'rb'))

with open('feature_columns.txt', 'r') as f:
    feature_cols = f.read().splitlines()

from motor_anomaly_detection_pipeline import predict_single_cycle

# Load data
df = pd.read_csv('new_cycles_to_predict.csv')

results = []
for i, row in df.iterrows():
    feats = {col: row.get(col, 0) for col in feature_cols}
    status, score_if, score_lof = predict_single_cycle(feats, feature_cols, scaler, model_if, model_lof)
    results.append({
        'primary_key_col': row.get('primary_key_col', i),
        'status': status,
        'if_score': score_if,
        'lof_score': score_lof
    })

results_df = pd.DataFrame(results)
results_df.to_csv('batch_predictions.csv', index=False)
print("Batch prediction completed. Results saved to batch_predictions.csv")
