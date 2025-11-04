import pandas as pd
import numpy as np
import os
import joblib  # For saving models
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
import warnings

# --- CONFIGURATION (from our analysis) ---
MIN_DATA_POINTS = 10
MIN_DURATION_SEC = 1
MAX_DURATION_SEC = 600
# K-Means clusters for the diagnostic model
N_DIAGNOSTIC_CLUSTERS = 4

# --- DEFINE FILE PATHS ---
BASE_DIR = r"C:\Users\sujit\Downloads"
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "anomaly_models_v2-5")

# Input files
JAN_FEB_RAW = os.path.join(BASE_DIR, "DL1_Current Data_Jan_Feb.csv")
MARCH_RAW = os.path.join(BASE_DIR, "DL1_Current Data_March.csv")

# Column name for the cycle ID
CYCLE_COLUMN = "primary_key_col"


def create_feature_set(raw_file_path, cycle_column, all_pos_codes=None):
    """
    Loads a raw CSV, filters it, and engineers features using
    high-speed vectorized pandas operations.
    (This function is identical to the one in run_inference_v2-5.py)
    """
    friendly_filename = os.path.basename(raw_file_path)
    print(f"\n--- Processing File: {friendly_filename} ---")

    try:
        df = pd.read_csv(raw_file_path, low_memory=False)
    except FileNotFoundError:
        print(f"Error: File not found at {raw_file_path}")
        return None, None

    if df.empty:
        print("Error: Raw data file is empty.")
        return None, None

    print("Converting timestamps...")
    df['datetime'] = pd.to_datetime(df['datetime'])

    print("Calculating cycle durations and row counts...")
    df = df.sort_values(by=[cycle_column, 'datetime'])

    cycle_stats = df.groupby(cycle_column)['datetime'].agg(
        start_time='min',
        end_time='max',
        row_count='count'
    )
    cycle_stats['duration_sec'] = (cycle_stats['end_time'] - cycle_stats['start_time']).dt.total_seconds()
    df = df.merge(cycle_stats.drop(columns=['start_time', 'end_time']), on=cycle_column)

    print(
        f"Identifying 'normal' cycles (filtering < {MIN_DATA_POINTS} points, < {MIN_DURATION_SEC}s, > {MAX_DURATION_SEC}s)...")
    total_cycles_before = cycle_stats.index.nunique()
    normal_cycle_ids = cycle_stats[
        (cycle_stats['row_count'] >= MIN_DATA_POINTS) &
        (cycle_stats['duration_sec'] >= MIN_DURATION_SEC) &
        (cycle_stats['duration_sec'] <= MAX_DURATION_SEC)
        ].index
    df_normal = df[df[cycle_column].isin(normal_cycle_ids)].copy()
    filtered_count = total_cycles_before - len(normal_cycle_ids)
    print(f"Filtered {filtered_count} outlier cycles. Analyzing {len(normal_cycle_ids)} 'normal' cycles.")

    if df_normal.empty:
        print("Error: No 'normal' cycles found after filtering.")
        return None, None

    print("Calculating time intervals for features...")
    df_normal['time_diffs'] = df_normal.groupby(cycle_column)['datetime'].diff().dt.total_seconds().fillna(0)

    print("Engineering features (vectorized)...")
    print("  - Calculating statistics (mean, max, std...).")
    stats_features = df_normal.groupby(cycle_column)['current'].agg(
        mean_current='mean',
        max_current='max',
        min_current='min',
        std_current='std',
        median_current='median'
    )
    time_features = cycle_stats.loc[stats_features.index][['duration_sec', 'row_count']]

    print("  - Calculating time-based features (integral, idle time...).")
    df_normal['integral_segment'] = df_normal['current'] * df_normal['time_diffs']
    integral_features = df_normal.groupby(cycle_column)['integral_segment'].sum().to_frame('current_integral')
    df_normal['zero_time_segment'] = df_normal['time_diffs'] * (df_normal['current'] == 0.0)
    zero_time_sum = df_normal.groupby(cycle_column)['zero_time_segment'].sum()
    df_normal['limit_time_segment'] = df_normal['time_diffs'] * (
            df_normal['current'] >= (df_normal['current_limit'] - 0.1))
    limit_time_sum = df_normal.groupby(cycle_column)['limit_time_segment'].sum()

    print("  - Calculating positional features (pivot...).")
    df_normal['position_code_str'] = df_normal['position_code'].astype(str)
    pos_time_grouped = df_normal.groupby([cycle_column, 'position_code_str'])['time_diffs'].sum()
    pos_features = pos_time_grouped.unstack(level='position_code_str', fill_value=0)

    if all_pos_codes is None:
        print("This is the training run. Discovering position codes...")
        discovered_pos_codes = sorted(pos_features.columns)
    else:
        print(f"This is the prediction run. Using training position codes: {all_pos_codes}")
        discovered_pos_codes = all_pos_codes
        pos_features = pos_features.reindex(columns=discovered_pos_codes, fill_value=0)

    pos_features.columns = [f'time_in_pos_{c}' for c in discovered_pos_codes]

    print("Assembling final feature DataFrame...")
    df_features = stats_features.join(time_features).join(integral_features).join(pos_features)
    df_features['percent_time_at_zero'] = (zero_time_sum / df_features['duration_sec']).fillna(0)
    df_features['percent_time_at_limit'] = (limit_time_sum / df_features['duration_sec']).fillna(0)
    df_features = df_features.fillna(0)

    print(f"Successfully engineered features for {len(df_features)} cycles.")
    return df_features, discovered_pos_codes


def main():
    """
    Main function to run the full V2.5 TRAINING pipeline.
    This script trains all models and saves them to disk.
    """
    print("--- Running v2.5 TRAINING Pipeline ---")

    # Create directory for models if it doesn't exist
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    print(f"Models will be saved to: {MODEL_SAVE_DIR}")

    # --- Step 1: Create Feature Set for Jan-Feb ("Golden Pattern") ---
    df_jan_feb_features, pos_codes = create_feature_set(
        raw_file_path=JAN_FEB_RAW,
        cycle_column=CYCLE_COLUMN
    )
    if df_jan_feb_features is None:
        print("Halting: Could not create Jan-Feb features.")
        return

    # Get the list of all feature names. This is critical for consistency.
    v2_feature_columns = df_jan_feb_features.columns.tolist()

    # --- Step 2: Create Feature Set for March (to find "NG" patterns) ---
    df_march_features, _ = create_feature_set(
        raw_file_path=MARCH_RAW,
        cycle_column=CYCLE_COLUMN,
        all_pos_codes=pos_codes
    )
    if df_march_features is None:
        print("Halting: Could not create March features.")
        return

    # --- Step 3: Train Model A (The "OK" Model) ---
    print(f"\n--- Training: Model A (35s Golden Pattern) ---")
    print(f"Found 'Golden Pattern': {len(df_jan_feb_features)} cycles.")

    # Create and fit the master scaler *only* on the "Golden Pattern" data
    master_scaler = StandardScaler()
    X_golden_scaled = master_scaler.fit_transform(df_jan_feb_features)

    # Train the "OK" model
    model_A_35s = IsolationForest(contamination='auto', random_state=42, n_jobs=-1)
    model_A_35s.fit(X_golden_scaled)
    print("Model A (35s 'OK' Pattern) training complete.")

    # --- Step 4: Identify all "NG" cycles in March ---
    print("\n--- Training: Finding all 'NG' cycles in March ---")

    # Align March columns to Jan-Feb columns (in case a position was missing)
    march_features_aligned = df_march_features.reindex(columns=v2_feature_columns, fill_value=0)
    # Scale March data using the *scaler trained on Jan-Feb*
    X_march_scaled = master_scaler.transform(march_features_aligned)

    # Get predictions from Model A
    predictions_A = model_A_35s.predict(X_march_scaled)

    # Find all cycles that are *NOT* the 35s Golden Pattern
    ng_cycle_indices = march_features_aligned.index[predictions_A == -1]
    df_ng_features = march_features_aligned.loc[ng_cycle_indices]

    if df_ng_features.empty:
        print("Warning: No 'NG' cycles were found in March data to train the diagnostic model.")
        print("The diagnostic model will be empty, but this is not a critical error.")
        # Create an empty diagnostic model
        model_diag = KNeighborsClassifier(n_neighbors=1)
        # We still need to save all the other files
    else:
        print(f"\n--- Training: Diagnostic Classifier ---")
        print(f"Found {len(df_ng_features)} 'NG' cycles in March to diagnose.")

        # --- Step 5: Train Diagnostic Classifier ---
        print(f"Clustering {len(df_ng_features)} 'NG' cycles into {N_DIAGNOSTIC_CLUSTERS} types...")

        # We scale the NG features *separately* for clustering to find good groups
        diag_scaler_cluster = StandardScaler()
        X_ng_scaled_for_cluster = diag_scaler_cluster.fit_transform(df_ng_features)

        kmeans = KMeans(n_clusters=N_DIAGNOSTIC_CLUSTERS, random_state=42, n_init=10)
        df_ng_features['cluster'] = kmeans.fit_predict(X_ng_scaled_for_cluster)

        # Build the training data for the Diagnostic model
        # We use the *master_scaled* data for consistency
        X_diag_train = X_march_scaled[predictions_A == -1]
        y_diag_train_clusters = df_ng_features['cluster']

        # Create the human-readable labels for each cluster
        print("Creating diagnostic labels for clusters...")
        diagnostic_labels_map = {}
        for cluster_id in range(N_DIAGNOSTIC_CLUSTERS):
            cluster_data = df_ng_features[df_ng_features['cluster'] == cluster_id]

            mean_duration = cluster_data['duration_sec'].mean()
            mean_current = cluster_data['mean_current'].mean()

            # --- This is our v2.2 Business Logic ---
            if mean_duration > (MAX_DURATION_SEC * 0.8):  # e.g., > 480s (8 mins)
                label = "NG (Reason: Stuck Machine)"
            elif mean_duration > 50 and mean_duration < 70:  # Is it the 59s pattern?
                label = "NG (Reason: Inefficient 59s Pattern)"
            elif mean_current < 1.0 or mean_duration < 15.0:  # Idle or short?
                label = "NG (Reason: Junk/Idle Cycle)"
            else:
                label = "NG (Reason: Unstable/Other)"

            diagnostic_labels_map[cluster_id] = label
            print(f"  - Cluster {cluster_id} ({len(cluster_data)} cycles) = {label}")

        # Map the cluster numbers to the new string labels
        y_diag_train_labels = y_diag_train_clusters.map(diagnostic_labels_map)

        # Train the final KNN diagnostic model
        model_diag = KNeighborsClassifier(n_neighbors=5).fit(X_diag_train, y_diag_train_labels)
        print("Diagnostic Classifier training complete.")

    # --- Step 6: Save All Models and Config to Disk ---
    print("\n--- Saving Models to Disk ---")

    # Save the three key models
    joblib.dump(model_A_35s, os.path.join(MODEL_SAVE_DIR, "model_A_35s.joblib"))
    print("Saved: model_A_35s.joblib")

    joblib.dump(model_diag, os.path.join(MODEL_SAVE_DIR, "model_diag.joblib"))
    print("Saved: model_diag.joblib")

    joblib.dump(master_scaler, os.path.join(MODEL_SAVE_DIR, "master_scaler.joblib"))
    print("Saved: master_scaler.joblib")

    # Save the configuration data that the inference script will need
    model_config = {
        "pos_codes": pos_codes,
        "v2_feature_columns": v2_feature_columns,
        "cycle_column": CYCLE_COLUMN
    }
    joblib.dump(model_config, os.path.join(MODEL_SAVE_DIR, "model_config.joblib"))
    print("Saved: model_config.joblib")

    print("\n--- Training Pipeline Complete. Models are saved. ---")


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    main()

