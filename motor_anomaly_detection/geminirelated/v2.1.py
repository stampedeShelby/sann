import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
import warnings

# --- CONFIGURATION (from our analysis) ---
MIN_DATA_POINTS = 10
MIN_DURATION_SEC = 1
MAX_DURATION_SEC = 600
N_DIAGNOSTIC_CLUSTERS = 4


def create_feature_set(raw_file_path, cycle_column, all_pos_codes=None):
    """
    Loads a raw CSV, filters it, and engineers features using
    high-speed vectorized pandas operations.
    (This function is unchanged from the previous version)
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
    Main function to run the full V2.1 Diagnostic Pipeline.
    This version uses two separate 'OK' models for robust detection.
    """
    print("--- Running v2.1 Diagnostic Anomaly Pipeline ---")

    # --- Define Files and Columns ---
    base_dir = r"C:\Users\sujit\Downloads"
    cycle_column = "primary_key_col"

    jan_feb_raw = os.path.join(base_dir, "DL1_Current Data_Jan_Feb.csv")
    march_raw = os.path.join(base_dir, "DL1_Current Data_March.csv")
    final_output_file = os.path.join(base_dir, "DL1_Current Data_March_V2_DIAGNOSTIC.csv")

    # --- Step 1: Create Feature Set for Jan-Feb ("Golden Pattern") ---
    df_jan_feb_features, pos_codes = create_feature_set(
        raw_file_path=jan_feb_raw,
        cycle_column=cycle_column
    )
    if df_jan_feb_features is None:
        print("Halting: Could not create Jan-Feb features.")
        return

    v2_feature_columns = df_jan_feb_features.columns  # Get all feature names

    # --- Step 2: Create Feature Set for March (to find all patterns) ---
    df_march_features, _ = create_feature_set(
        raw_file_path=march_raw,
        cycle_column=cycle_column,
        all_pos_codes=pos_codes
    )
    if df_march_features is None:
        print("Halting: Could not create March features.")
        return

    # --- Step 3: Run v1.0 Model to Find "NG" group in March ---
    print("\n--- v2.1 Training: Separating March data into patterns ---")

    # We need one scaler for all models
    master_scaler = StandardScaler().fit(df_jan_feb_features)

    X_train_v1_scaled = master_scaler.transform(df_jan_feb_features)
    model_v1 = IsolationForest(contamination='auto', random_state=42, n_jobs=-1)
    model_v1.fit(X_train_v1_scaled)

    # Align March columns and scale
    march_features_aligned = df_march_features.reindex(columns=v2_feature_columns, fill_value=0)
    X_march_scaled_v1 = master_scaler.transform(march_features_aligned)

    # Find the "NG" group in March
    march_predictions_v1 = model_v1.predict(X_march_scaled_v1)
    df_march_features['is_anomaly_v1'] = march_predictions_v1

    # --- Step 4: Cluster "NG" group to find "New Normal" and "True Anomalies" ---
    print("Clustering March 'NG' cycles to find 'New Normal' vs. 'True Anomalies'...")
    df_march_ng = df_march_features[df_march_features['is_anomaly_v1'] == -1].copy()

    if df_march_ng.empty:
        print("No 'NG' cycles found in March. Building v2.1 models...")
        df_train_A = df_jan_feb_features  # "Golden Pattern"
        df_train_B = pd.DataFrame(columns=v2_feature_columns)  # Empty
        df_train_diag = pd.DataFrame(columns=v2_feature_columns)  # Empty
        label_map = {}
    else:
        # Cluster the "NG" group
        X_ng_scaled = StandardScaler().fit_transform(df_march_ng[v2_feature_columns])
        kmeans = KMeans(n_clusters=N_DIAGNOSTIC_CLUSTERS, random_state=42, n_init=10)
        df_march_ng['cluster'] = kmeans.fit_predict(X_ng_scaled)

        # Find the *largest* cluster (this is our "New Normal")
        new_normal_cluster_id = df_march_ng['cluster'].mode()[0]

        # --- Create our 3 separate training sets ---

        # Model A Training Set: "Golden Pattern" (35s)
        df_train_A = df_jan_feb_features

        # Model B Training Set: "New Normal" (59s)
        new_normal_indexes = df_march_ng[df_march_ng['cluster'] == new_normal_cluster_id].index
        df_train_B = df_march_features.loc[new_normal_indexes][v2_feature_columns]

        # Diagnostic Model Training Set: "True Anomalies"
        true_anomaly_indexes = df_march_ng[df_march_ng['cluster'] != new_normal_cluster_id].index
        df_train_diag = df_march_features.loc[true_anomaly_indexes][v2_feature_columns]

        # Create diagnostic labels
        df_train_diag_labels = df_march_ng.loc[true_anomaly_indexes, 'cluster'].astype(str)

        print(f"Found 'Golden Pattern' (Model A): {len(df_train_A)} cycles.")
        print(f"Found 'New Normal' (Model B): {len(df_train_B)} cycles (Cluster {new_normal_cluster_id}).")
        print(f"Found 'True Anomalies' (Diag Model): {len(df_train_diag)} cycles.")

        # --- Build our label map based on cluster analysis ---
        # This is the "secret sauce" - we automate the analysis we did in the chat
        label_map = {}
        for cluster_id in df_train_diag_labels.unique():
            cluster_data = df_train_diag[df_train_diag_labels == cluster_id]
            duration = cluster_data['duration_sec'].mean()
            current = cluster_data['mean_current'].mean()

            # Use our discovered logic to name the clusters
            if duration > (MAX_DURATION_SEC / 2):  # e.g., > 300s
                label_map[cluster_id] = "NG (Reason: Stuck Machine)"
            elif current < 1.0:
                label_map[cluster_id] = "NG (Reason: Junk/Idle Cycle)"
            else:
                label_map[cluster_id] = "NG (Reason: Unstable/Wrong Timing)"

        print(f"Diagnostic labels created: {label_map}")

    # --- Step 5: Train the Three v2.1 Models ---

    # Model A (35s Golden Pattern)
    print("\n--- Training v2.1: Model A (35s Golden Pattern) ---")
    X_train_A_scaled = master_scaler.transform(df_train_A)
    model_A = IsolationForest(contamination='auto', random_state=42, n_jobs=-1).fit(X_train_A_scaled)

    # Model B (59s New Normal)
    if not df_train_B.empty:
        print("--- Training v2.1: Model B (59s New Normal) ---")
        X_train_B_scaled = master_scaler.transform(df_train_B)
        model_B = IsolationForest(contamination='auto', random_state=42, n_jobs=-1).fit(X_train_B_scaled)
    else:
        model_B = None

    # Diagnostic Model (True Anomalies)
    if not df_train_diag.empty:
        print("--- Training v2.1: Diagnostic Classifier ---")
        X_train_diag_scaled = master_scaler.transform(df_train_diag)
        y_train_diag_labels = df_train_diag_labels.map(label_map)

        model_diag = KNeighborsClassifier(n_neighbors=5).fit(X_train_diag_scaled, y_train_diag_labels)
    else:
        model_diag = None

    print("All v2.1 models trained.")

    # --- Step 6: Run Full v2.1 Pipeline on ALL March Data ---
    print("\n--- Running Full v2.1 Pipeline on March Data ---")

    # We already have 'march_features_aligned' and 'X_march_scaled_v1'

    # Get predictions from both "OK" models
    pred_A = model_A.predict(X_march_scaled_v1)  # Is it 35s pattern?
    pred_B = model_B.predict(X_march_scaled_v1) if model_B else 1  # Is it 59s pattern?

    # --- Build Final Report ---
    df_final_report = df_march_features.reset_index().copy()

    # 1. Check Model A
    df_final_report['diagnostic_status'] = np.where(
        pred_A == 1, 'OK (Pattern: 35s "Golden")', 'TBD'
    )

    # 2. Check Model B
    df_final_report['diagnostic_status'] = np.where(
        (df_final_report['diagnostic_status'] == 'TBD') & (pred_B == 1),
        'OK (Pattern: 59s "New Normal")',
        df_final_report['diagnostic_status']
    )

    # 3. Diagnose the rest
    # Get all cycles that *both* models flagged as "NG"
    ng_indices = df_final_report[df_final_report['diagnostic_status'] == 'TBD'].index

    if len(ng_indices) > 0 and model_diag is not None:
        print(f"Found {len(ng_indices)} 'True NG' cycles. Running diagnostics...")

        # Get scaled features for only the "NG" cycles
        X_ng_cycles_scaled = X_march_scaled_v1[ng_indices]

        # Get diagnostic labels
        diagnostic_labels = model_diag.predict(X_ng_cycles_scaled)

        # Apply labels
        df_final_report.loc[ng_indices, 'diagnostic_status'] = diagnostic_labels

    elif len(ng_indices) > 0:
        # Fallback if diagnostic model failed
        df_final_report.loc[ng_indices, 'diagnostic_status'] = 'NG (Undiagnosed)'

    # --- Step 7: Save Final Report ---
    df_final_report.to_csv(final_output_file, index=False)

    print(f"\nSuccessfully saved V2.1 Diagnostic Report to: {final_output_file}")

    # Report a summary
    print("\n--- v2.1 Prediction Summary ---")
    print(df_final_report['diagnostic_status'].value_counts())

    print("\n--- End-to-End v2.1 Pipeline Complete ---")


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    main()

