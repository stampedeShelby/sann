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
# K-Means clusters for the diagnostic model
N_DIAGNOSTIC_CLUSTERS = 4


def create_feature_set(raw_file_path, cycle_column, all_pos_codes=None):
    """
    Loads a raw CSV, filters it, and engineers features using
    high-speed vectorized pandas operations.
    (This function is unchanged from v2.1)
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
    Main function to run the full V2.2 Diagnostic Pipeline.
    This version treats the '59s' pattern as an 'NG (Inefficient)' type.
    """
    print("--- Running v2.2 (Inefficient Logic) Diagnostic Anomaly Pipeline ---")

    # --- Define Files and Columns ---
    base_dir = r"C:\Users\sujit\Downloads"
    cycle_column = "primary_key_col"

    jan_feb_raw = os.path.join(base_dir, "DL1_Current Data_Jan_Feb.csv")
    march_raw = os.path.join(base_dir, "DL1_Current Data_March.csv")
    # $# We can keep the same output file name
    final_output_file = os.path.join(base_dir, "DL1_Current Data_March_V2_DIAGNOSTIC.csv")
    # @#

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

    # --- Step 3: Train v2.2 Anomaly Detector (Model A: 35s Golden Pattern) ---
    print(f"\n--- v2.2 Training: Model A (35s Golden Pattern) ---")
    print(f"Found 'Golden Pattern': {len(df_jan_feb_features)} cycles.")

    # We create one "master" scaler trained on the Golden Pattern
    master_scaler = StandardScaler()
    X_golden_scaled = master_scaler.fit_transform(df_jan_feb_features[v2_feature_columns])

    # This is our one and only "OK" model
    model_A_35s = IsolationForest(contamination='auto', random_state=42, n_jobs=-1)
    model_A_35s.fit(X_golden_scaled)
    print("Model A (35s 'OK' Pattern) training complete.")

    # --- Step 4: Identify all "NG" cycles in March for Diagnostic Training ---
    print("\n--- v2.2 Training: Finding all 'NG' cycles in March ---")

    # We must align the March features *before* predicting
    march_features_aligned = df_march_features.reindex(columns=v2_feature_columns, fill_value=0)
    # Use the *master_scaler* to scale the March data
    X_march_scaled = master_scaler.transform(march_features_aligned)

    # Get all predictions from Model A
    predictions_A = model_A_35s.predict(X_march_scaled)

    # Find all cycles that are *NOT* the 35s Golden Pattern
    ng_cycle_indices = march_features_aligned.index[predictions_A == -1]
    df_ng_features = march_features_aligned.loc[ng_cycle_indices]

    if df_ng_features.empty:
        print("No 'NG' cycles found in March. Pipeline complete.")
        # We can still save a report showing all 'OK'
        df_final_report = df_march_features.reset_index()
        df_final_report['diagnostic_status'] = 'OK (Pattern: 35s "Golden")'
        df_final_report.to_csv(final_output_file, index=False)
        return

    print(f"\n--- v2.2 Training: Diagnostic Classifier ---")
    print(f"Found {len(df_ng_features)} 'NG' cycles in March to diagnose.")

    # --- Step 5: Train Diagnostic Classifier ---
    # Cluster the "NG" cycles to get our diagnostic labels
    print(f"Clustering {len(df_ng_features)} 'NG' cycles into {N_DIAGNOSTIC_CLUSTERS} types...")
    # We scale the NG features *separately* for clustering/diagnostics
    # This helps KMeans find better clusters
    diag_scaler = StandardScaler()
    X_ng_scaled_for_cluster = diag_scaler.fit_transform(df_ng_features)

    kmeans = KMeans(n_clusters=N_DIAGNOSTIC_CLUSTERS, random_state=42, n_init=10)
    df_ng_features['cluster'] = kmeans.fit_predict(X_ng_scaled_for_cluster)

    # Now, we build the training data for the Diagnostic model
    # We use the *master_scaled* data for the KNN model
    X_diag_train = master_scaler.transform(df_ng_features[v2_feature_columns])
    y_diag_train_clusters = df_ng_features['cluster']

    # Create the human-readable labels for each cluster
    print("Creating diagnostic labels for clusters...")
    diagnostic_labels_map = {}
    for cluster_id in range(N_DIAGNOSTIC_CLUSTERS):
        cluster_data = df_ng_features[df_ng_features['cluster'] == cluster_id]

        # --- This is where we apply our v2.2 logic ---
        mean_duration = cluster_data['duration_sec'].mean()
        mean_current = cluster_data['mean_current'].mean()

        # $# --- THIS IS THE MODIFIED v2.2 LOGIC ---
        # We check for our known patterns based on the cluster's average stats

        if mean_duration > (MAX_DURATION_SEC * 0.8):  # e.g., > 480s (8 mins)
            label = "NG (Reason: Stuck Machine)"
        elif mean_duration > 50 and mean_duration < 70:  # Is it the 59s pattern?
            label = "NG (Reason: Inefficient 59s Pattern)"
        elif mean_current < 1.0 or mean_duration < 15.0:  # Idle or short?
            label = "NG (Reason: Junk/Idle Cycle)"
        else:
            # This is our catch-all for other unstable patterns
            label = "NG (Reason: Unstable/Other)"
        # @#

        diagnostic_labels_map[cluster_id] = label
        print(f"  - Cluster {cluster_id} ({len(cluster_data)} cycles) = {label}")

    # Map the cluster numbers to the new string labels
    y_diag_train_labels = y_diag_train_clusters.map(diagnostic_labels_map)

    # Train the final KNN diagnostic model
    model_diag = KNeighborsClassifier(n_neighbors=5).fit(X_diag_train, y_diag_train_labels)
    print("Diagnostic Classifier training complete.")

    # --- Step 6: Run Full v2.2 Pipeline on ALL March Data ---
    print("\n--- Running Full v2.2 Pipeline on March Data ---")

    # We already have 'march_features_aligned', 'X_march_scaled', and 'predictions_A'

    # --- Build Final Report ---
    df_final_report = df_march_features.reset_index().copy()

    # $# --- This is the new, simpler v2.2 logic ---
    # 1. Check Model A
    df_final_report['diagnostic_status'] = np.where(
        predictions_A == 1, 'OK (Pattern: 35s "Golden")', 'TBD'
    )

    # 2. Diagnose the rest
    # Get all cycles that Model A flagged as "NG"
    ng_indices = df_final_report[df_final_report['diagnostic_status'] == 'TBD'].index
    # @#

    if len(ng_indices) > 0 and model_diag is not None:
        print(f"Found {len(ng_indices)} 'True NG' cycles. Running diagnostics...")

        # Get scaled features for only the "NG" cycles
        X_ng_cycles_scaled = X_march_scaled[ng_indices]

        # Get diagnostic labels
        diagnostic_labels = model_diag.predict(X_ng_cycles_scaled)

        # Apply labels
        df_final_report.loc[ng_indices, 'diagnostic_status'] = diagnostic_labels

    elif len(ng_indices) > 0:
        # Fallback if diagnostic model failed
        df_final_report.loc[ng_indices, 'diagnostic_status'] = 'NG (Undiagnosed)'

    # --- Step 7: Save Final Report ---
    df_final_report.to_csv(final_output_file, index=False)

    print(f"\nSuccessfully saved V2.2 Diagnostic Report to: {final_output_file}")

    # Report a summary
    print("\n--- v2.2 Prediction Summary ---")
    print(df_final_report['diagnostic_status'].value_counts())

    print("\n--- End-to-End v2.2 Pipeline Complete ---")


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    main()

# $#
# --- POST-ANALYSIS: MANUAL VERIFICATION & BUSINESS DECISIONS ---
#
# This script is now complete, but the 'data science' part is not.
# The final step is for a human expert to validate the results.
# The `verify_pipeline_results.py` script can help with this, but here
# is the manual process:
#
# **Goal:** Trust, but verify. Prove the model's diagnoses are correct.
#
# **1. Open the Output File:**
#    Open `DL1_Current Data_March_V2_DIAGNOSTIC.csv` in a tool
#    that can handle it (like VS Code, NOT Excel).
#
# **2. How to Verify `OK (Pattern: 35s "Golden")`:**
#    - Filter the `diagnostic_status` column for this label.
#    - Pick any `primary_key_col` ID.
#    - Open the raw `..._March.csv` file, filter for that ID.
#    - **Check:** Does it look like the 35.5s, 44% idle pattern?
#    - **Result:** This builds trust.
#
# **3. How to Verify `NG (Reason: Stuck Machine)`:**
#    - Filter the `diagnostic_status` column for this label.
#    - Pick any `primary_key_col` ID.
#    - Open the raw `..._March.csv` file, filter for that ID.
#    - **Check:** Look at the first and last `datetime` stamp.
#    - **Result:** You will see the duration is > 8 minutes.
#    - **Verdict:** This confirms the diagnosis is *correct*.
#
# **4. How to Verify `NG (Reason: Inefficient 59s Pattern)`:**
#    - Filter the `diagnostic_status` column for this label.
#    - Pick any `primary_key_col` ID.
#    - Open the raw `..._March.csv` file, filter for that ID.
#    - **Check:** Look at the first and last `datetime` stamp.
#    - **Result:** You will see the duration is ~59 seconds.
#    - **Verdict:** This confirms the diagnosis is *correct*.
#
# **5. The "Tuning" / Business Decision:**
#    - This script is now built on your business decision that
#      "59s is inefficient and therefore NG".
#    - **Your "tuning" is now complete.**
#    - If you ever change your mind (e.g., a 59s cycle is
#      suddenly "OK" in April), you would need to revert this
#      script's logic back to the v2.1 (two-model) approach.
#
#    - **Tuning the Labels:**
#      - If you don't like the label `NG (Reason: Unstable/Other)`,
#        you can adjust the logic in Step 5 (`main` function).
#      - For example, you could add another `elif` check:
#
#      elif mean_current > 20:
#          label = "NG (Reason: High Current Spike)"
#
#      This is how you would "tune" the diagnostics to be
#      more specific to your business needs.
# @#

