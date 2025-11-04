import pandas as pd
import numpy as np
import os
import joblib  # For loading saved models
import warnings

# --- CONFIGURATION ---
BASE_DIR = r"C:\Users\sujit\Downloads"

# This is the directory where 'train_pipeline_v2-5.py' saved the models
MODEL_DIR = os.path.join(BASE_DIR, "anomaly_models_v2-5")

# --- DEFINE THE NEW DATA TO PROCESS ---
# For this test, we'll re-run on the March data.
# In the future, you would change this to "DL1_Current Data_April.csv"
NEW_DATA_RAW = os.path.join(BASE_DIR, "DL1_Current Data_March.csv")

# This is the final output file this script will create
FINAL_REPORT_FILE = os.path.join(BASE_DIR, "DL1_Current Data_March_V2_DIAGNOSTIC_REPORT.csv")

# --- We must import the 'create_feature_set' function ---
# --- It needs to be identical to the one in the training script ---

# (Configuration for the feature set function)
MIN_DATA_POINTS = 10
MIN_DURATION_SEC = 1
MAX_DURATION_SEC = 600


def create_feature_set(raw_file_path, cycle_column, all_pos_codes=None):
    """
    Loads a raw CSV, filters it, and engineers features using
    high-speed vectorized pandas operations.
    (This function is identical to the one in train_pipeline_v2-5.py)
    """
    friendly_filename = os.path.basename(raw_file_path)
    print(f"\n--- Processing File: {friendly_filename} ---")

    try:
        df = pd.read_csv(raw_file_path, low_memory=False)
    except FileNotFoundError:
        print(f"Error: File not found at {raw_file_path}")
        return None, None  # Returns 2 values

    if df.empty:
        print("Error: Raw data file is empty.")
        return None, None  # Returns 2 values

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
        return None, None  # Returns 2 values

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

    # Use the 'all_pos_codes' passed from the loaded config
    if all_pos_codes is None:
        print("Error: 'all_pos_codes' must be provided in inference mode.")
        return None, None  # Returns 2 values

    print(f"This is the prediction run. Using training position codes: {all_pos_codes}")
    discovered_pos_codes = all_pos_codes  # Use the codes from training
    pos_features = pos_features.reindex(columns=all_pos_codes, fill_value=0)
    pos_features.columns = [f'time_in_pos_{c}' for c in all_pos_codes]

    print("Assembling final feature DataFrame...")
    df_features = stats_features.join(time_features).join(integral_features).join(pos_features)
    df_features['percent_time_at_zero'] = (zero_time_sum / df_features['duration_sec']).fillna(0)
    df_features['percent_time_at_limit'] = (limit_time_sum / df_features['duration_sec']).fillna(0)
    df_features = df_features.fillna(0)

    print(f"Successfully engineered features for {len(df_features)} cycles.")

    # $# --- THIS IS THE FIX ---
    # The function must return the features *and* the position codes,
    # even though we don't use the codes in the 'run_inference' function.
    return df_features, discovered_pos_codes
    # @#


def run_inference():
    """
    Main function to run the lightweight V2.5 INFERENCE pipeline.
    This script LOADS pre-trained models and runs diagnostics.
    """
    print(f"--- Running v2.5 INFERENCE Pipeline on: {os.path.basename(NEW_DATA_RAW)} ---")

    # --- Step 1: Load All Saved Models and Config ---
    print("Loading pre-trained models from disk...")
    try:
        model_A_35s = joblib.load(os.path.join(MODEL_DIR, "model_A_35s.joblib"))
        model_diag = joblib.load(os.path.join(MODEL_DIR, "model_diag.joblib"))
        master_scaler = joblib.load(os.path.join(MODEL_DIR, "master_scaler.joblib"))
        model_config = joblib.load(os.path.join(MODEL_DIR, "model_config.joblib"))

        # Get the saved configuration
        pos_codes = model_config['pos_codes']
        v2_feature_columns = model_config['v2_feature_columns']
        cycle_column = model_config['cycle_column']

    except FileNotFoundError as e:
        print(f"Error: Could not load model file. {e}")
        print("Please run 'train_pipeline_v2-5.py' successfully first.")
        return

    print("All models and configs loaded successfully.")

    # --- Step 2: Create Feature Set for New Data ---
    # This line was causing the error:
    df_new_features, _ = create_feature_set(
        raw_file_path=NEW_DATA_RAW,
        cycle_column=cycle_column,
        all_pos_codes=pos_codes
    )

    if df_new_features is None:
        print("Halting: Could not create features for new data.")
        return

    # --- Step 3: Run Inference Pipeline ---
    print("\n--- Running Inference ---")

    # Align columns *exactly* as the models were trained
    df_new_features_aligned = df_new_features.reindex(columns=v2_feature_columns, fill_value=0)

    # Scale the new data using the *loaded* scaler
    X_new_scaled = master_scaler.transform(df_new_features_aligned)

    # Get predictions from the "Golden Pattern" model
    predictions_A = model_A_35s.predict(X_new_scaled)

    # --- Build Final Report ---
    df_final_report = df_new_features.reset_index().copy()

    # 1. Check Model A: Label all "OK" cycles first
    df_final_report['diagnostic_status'] = np.where(
        predictions_A == 1, 'OK (Pattern: 35s "Golden")', 'TBD'
    )

    # 2. Diagnose the rest
    # Get all cycles that Model A flagged as "NG" (TBD)
    ng_indices = df_final_report[df_final_report['diagnostic_status'] == 'TBD'].index

    if len(ng_indices) > 0:
        print(f"Found {len(ng_indices)} 'NG' cycles. Running diagnostics...")

        # Get scaled features for only the "NG" cycles
        X_ng_cycles_scaled = X_new_scaled[ng_indices]

        # Get diagnostic labels from the loaded classifier
        try:
            diagnostic_labels = model_diag.predict(X_ng_cycles_scaled)
            # Apply the human-readable labels
            df_final_report.loc[ng_indices, 'diagnostic_status'] = diagnostic_labels
        except Exception as e:
            print(f"Warning: Diagnostic model failed to predict. Labeling as 'Undiagnosed'. Error: {e}")
            df_final_report.loc[ng_indices, 'diagnostic_status'] = 'NG (Undiagnosed)'

    else:
        print("No 'NG' cycles were found in the new data.")

    # --- Step 4: Save Final Report ---
    df_final_report.to_csv(FINAL_REPORT_FILE, index=False)

    print(f"\nSuccessfully saved Diagnostic Report to: {FINAL_REPORT_FILE}")

    # Report a summary
    print("\n--- Inference Summary ---")
    print(df_final_report['diagnostic_status'].value_counts())

    print("\n--- Inference Pipeline Complete ---")


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
    run_inference()

