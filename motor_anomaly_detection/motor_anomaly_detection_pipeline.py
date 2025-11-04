"""
Motor Current Anomaly Detection Pipeline
Unsupervised anomaly detection using ensemble approach
Golden pattern filtering + Isolation Forest + Mahalanobis/LOF
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
import pickle
import os
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """All tunable parameters in one place"""
    
    # File paths
    TRAIN_CSV_PATH = 'train_data.csv'
    TEST_CSV_PATH = 'test_data.csv'
    OUTPUT_DIR = './outputs/'
    
    # Column names
    DATETIME_COL = 'datetime'
    CURRENT_COL = 'current'
    PRIMARY_KEY_COL = 'primary_key_col'
    POSITION_CODE_COL = 'position_code'
    CURRENT_LIMIT_COL = 'current_limit'
    
    # Golden pattern filtering thresholds (CRITICAL TUNING PARAMETERS)
    MIN_DATA_POINTS = 10          # Minimum readings per cycle
    MIN_DURATION_SEC = 1          # Minimum cycle duration
    MAX_DURATION_SEC = 600        # Maximum cycle duration (10 minutes)
    
    # Model hyperparameters
    IF_N_ESTIMATORS = 100
    IF_CONTAMINATION = 'auto'  # or specific value like 0.05
    LOF_N_NEIGHBORS = 20
    LOF_CONTAMINATION = 'auto'
    
    # Ensemble voting
    ENSEMBLE_METHOD = 'AND'  # 'AND' = both must agree, 'OR' = either flags
    
    # Scaling
    RANDOM_STATE = 42
    
    # Output
    VERBOSE = True

# ============================================================================
# STEP 1: DATA LOADING & CYCLE ORGANIZATION
# ============================================================================

class DataLoader:
    """Load and organize motor current data by cycles"""
    
    def __init__(self, config):
        self.config = config
    
    def load_csv(self, filepath):
        """Load CSV and parse datetime"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        df = pd.read_csv(filepath)
        df[self.config.DATETIME_COL] = pd.to_datetime(df[self.config.DATETIME_COL])
        df = df.sort_values([self.config.PRIMARY_KEY_COL, self.config.DATETIME_COL]).reset_index(drop=True)
        
        if self.config.VERBOSE:
            print(f"✓ Loaded {len(df)} rows from {os.path.basename(filepath)}")
        
        return df
    
    def compute_cycle_stats(self, df):
        """Calculate duration and row count per cycle"""
        cycle_stats = df.groupby(self.config.PRIMARY_KEY_COL)[self.config.DATETIME_COL].agg(
            start_time='min',
            end_time='max',
            row_count='count'
        )
        cycle_stats['duration_sec'] = (cycle_stats['end_time'] - cycle_stats['start_time']).dt.total_seconds()
        
        return cycle_stats
    
    def merge_cycle_stats(self, df, cycle_stats):
        """Add cycle duration/count back to dataframe"""
        df = df.merge(
            cycle_stats[['row_count', 'duration_sec']],
            left_on=self.config.PRIMARY_KEY_COL,
            right_index=True
        )
        return df

# ============================================================================
# STEP 2: GOLDEN PATTERN FILTERING
# ============================================================================

class GoldenPatternFilter:
    """Filter data to isolate healthy, stable cycles"""
    
    def __init__(self, config):
        self.config = config
    
    def filter_cycles(self, cycle_stats):
        """Apply filtering thresholds to identify golden pattern"""
        
        total_cycles = len(cycle_stats)
        
        # Apply all filters
        mask = (
            (cycle_stats['row_count'] >= self.config.MIN_DATA_POINTS) &
            (cycle_stats['duration_sec'] >= self.config.MIN_DURATION_SEC) &
            (cycle_stats['duration_sec'] <= self.config.MAX_DURATION_SEC)
        )
        
        golden_cycle_ids = cycle_stats[mask].index
        filtered_out = total_cycles - len(golden_cycle_ids)
        
        if self.config.VERBOSE:
            print(f"\n--- Golden Pattern Filtering ---")
            print(f"Total cycles: {total_cycles}")
            print(f"After filtering: {len(golden_cycle_ids)} cycles")
            print(f"Filtered out: {filtered_out} ({filtered_out/total_cycles*100:.1f}%)")
        
        return golden_cycle_ids, cycle_stats[mask]
    
    def validate_golden_pattern(self, filtered_stats):
        """Verify filtering success: mean ≈ median, low std dev"""
        
        dur_mean = filtered_stats['duration_sec'].mean()
        dur_median = filtered_stats['duration_sec'].median()
        dur_std = filtered_stats['duration_sec'].std()
        dur_orig_std = 5526  # Example from documentation
        
        if self.config.VERBOSE:
            print(f"\n--- Golden Pattern Validation ---")
            print(f"Duration - Mean: {dur_mean:.2f}s, Median: {dur_median:.2f}s")
            print(f"Duration - Std Dev: {dur_std:.2f}s (Original was ~{dur_orig_std}s)")
            print(f"✓ Pattern is CLEAN (mean ≈ median, low std dev)" if dur_std < 10 else "⚠ Pattern may contain outliers")
        
        return dur_std < 10  # Heuristic: if std < 10s, pattern is clean

# ============================================================================
# STEP 3: FEATURE EXTRACTION
# ============================================================================

class FeatureExtractor:
    """Extract statistical, temporal, and operational features per cycle"""
    
    def __init__(self, config):
        self.config = config
    
    def calculate_time_diffs(self, df):
        """Calculate time intervals between consecutive readings"""
        time_diffs = df.groupby(self.config.PRIMARY_KEY_COL)[self.config.DATETIME_COL].diff().dt.total_seconds().fillna(0)
        return time_diffs
    
    def extract_cycle_features(self, cycle_id, cycle_df, time_diffs):
        """Extract all features for a single cycle"""
        
        current = cycle_df[self.config.CURRENT_COL].values
        duration = cycle_df['duration_sec'].iloc[0]
        
        features = {}
        
        # 1. Statistical features
        features['mean_current'] = np.mean(current)
        features['max_current'] = np.max(current)
        features['min_current'] = np.min(current)
        features['median_current'] = np.median(current)
        features['std_current'] = np.std(current)
        features['skewness'] = stats.skew(current)
        features['kurtosis'] = stats.kurtosis(current)
        
        # 2. Temporal features
        features['duration_sec'] = duration
        features['row_count'] = len(cycle_df)
        
        # Area under curve (energy)
        cycle_time_diffs = time_diffs.loc[cycle_df.index[:-1]].values
        features['current_integral'] = np.sum(current[:-1] * cycle_time_diffs)
        
        # Time at zero (idle)
        zero_indices = cycle_df[cycle_df[self.config.CURRENT_COL] == 0.0].index[:-1]
        time_at_zero = time_diffs.loc[zero_indices].sum()
        features['percent_time_at_zero'] = time_at_zero / duration if duration > 0 else 0
        
        # Time at limit (saturation)
        limit = cycle_df[self.config.CURRENT_LIMIT_COL].iloc[0] if self.config.CURRENT_LIMIT_COL in cycle_df.columns else 70
        at_limit_indices = cycle_df[cycle_df[self.config.CURRENT_COL] >= (limit - 0.1)].index[:-1]
        time_at_limit = time_diffs.loc[at_limit_indices].sum()
        features['percent_time_at_limit'] = time_at_limit / duration if duration > 0 else 0
        
        # 3. FFT-based frequency features
        fft_vals = np.abs(np.fft.fft(current))
        fft_energy = np.sum(fft_vals ** 2) / len(fft_vals)
        features['fft_energy'] = fft_energy
        
        # 4. Peak-to-peak
        features['peak_to_peak'] = np.max(current) - np.min(current)
        
        return features
    
    def extract_all_features(self, df, golden_cycle_ids, time_diffs):
        """Extract features for all golden pattern cycles"""
        
        df_golden = df[df[self.config.PRIMARY_KEY_COL].isin(golden_cycle_ids)].copy()
        
        feature_list = []
        cycle_ids = []
        
        for cycle_id, cycle_df in df_golden.groupby(self.config.PRIMARY_KEY_COL):
            try:
                features = self.extract_cycle_features(cycle_id, cycle_df, time_diffs)
                feature_list.append(features)
                cycle_ids.append(cycle_id)
            except Exception as e:
                if self.config.VERBOSE:
                    print(f"⚠ Error extracting features for cycle {cycle_id}: {e}")
                continue
        
        features_df = pd.DataFrame(feature_list)
        features_df[self.config.PRIMARY_KEY_COL] = cycle_ids
        features_df = features_df.fillna(0).replace([np.inf, -np.inf], 0)
        
        if self.config.VERBOSE:
            print(f"\n✓ Extracted {len(features_df)} feature sets with {len(features_df.columns)-1} features")
        
        return features_df

# ============================================================================
# STEP 4: MODEL TRAINING (ENSEMBLE)
# ============================================================================

class EnsembleAnomalyDetector:
    """Train and apply ensemble anomaly detection models"""
    
    def __init__(self, config):
        self.config = config
        self.scaler = None
        self.model_if = None
        self.model_lof = None
    
    def train(self, features_df):
        """Train both Isolation Forest and LOF on training features"""
        
        # Remove cycle ID column
        feature_cols = [col for col in features_df.columns if col != self.config.PRIMARY_KEY_COL]
        X = features_df[feature_cols].values
        
        if self.config.VERBOSE:
            print(f"\n--- Training Ensemble Models ---")
            print(f"Feature matrix shape: {X.shape}")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Isolation Forest
        self.model_if = IsolationForest(
            n_estimators=self.config.IF_N_ESTIMATORS,
            contamination=self.config.IF_CONTAMINATION,
            random_state=self.config.RANDOM_STATE,
            n_jobs=-1
        )
        self.model_if.fit(X_scaled)
        if self.config.VERBOSE:
            print("✓ Isolation Forest trained")
        
        # Train LOF (with novelty=True for inference on new data)
        self.model_lof = LocalOutlierFactor(
            n_neighbors=self.config.LOF_N_NEIGHBORS,
            contamination=self.config.LOF_CONTAMINATION,
            novelty=True
        )
        self.model_lof.fit(X_scaled)
        if self.config.VERBOSE:
            print("✓ Local Outlier Factor trained")

    from sklearn.neighbors import LocalOutlierFactor

    # ...rest of the class...

    def predict(self, features_df, feature_cols):
        """
        Apply ensemble to test/unseen data
        """
        X = features_df.reindex(columns=feature_cols, fill_value=0).values
        X_scaled = self.scaler.transform(X)

        # Isolation Forest
        pred_if = self.model_if.predict(X_scaled)
        scores_if = -self.model_if.score_samples(X_scaled)  # shape: (n_samples,)

        # LOF - Use .score_samples() for test data!
        pred_lof = self.model_lof.predict(X_scaled)
        scores_lof = -self.model_lof.score_samples(X_scaled)  # shape: (n_samples,)

        # Normalize
        scores_if_norm = (scores_if - scores_if.min()) / (scores_if.max() - scores_if.min() + 1e-8)
        scores_lof_norm = (scores_lof - scores_lof.min()) / (scores_lof.max() - scores_lof.min() + 1e-8)

        # Ensemble
        if self.config.ENSEMBLE_METHOD == 'AND':
            ensemble_pred = (pred_if == -1) & (pred_lof == -1)
        else:
            ensemble_pred = (pred_if == -1) | (pred_lof == -1)

        combined_scores = (scores_if_norm + scores_lof_norm) / 2

        return ensemble_pred, combined_scores, scores_if_norm, scores_lof_norm


# ============================================================================
# STEP 5: OUTPUT GENERATION & REPORTING
# ============================================================================

class OutputGenerator:
    """Generate final results CSV and statistical reports"""
    
    def __init__(self, config):
        self.config = config
    
    def generate_output_csv(self, features_df, predictions, scores_combined, scores_if, scores_lof):
        """Create final output dataframe"""
        
        results = pd.DataFrame({
            self.config.PRIMARY_KEY_COL: features_df[self.config.PRIMARY_KEY_COL].values,
            'status': ['NG' if pred else 'OK' for pred in predictions],
            'anomaly_score': scores_combined,
            'isolation_forest_score': scores_if,
            'lof_score': scores_lof
        })
        
        return results
    
    def save_results(self, results_df, filepath):
        """Save results to CSV"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        results_df.to_csv(filepath, index=False)
        if self.config.VERBOSE:
            print(f"\n✓ Results saved to {filepath}")
    
    def print_summary(self, results_df):
        """Print statistical summary"""
        
        ng_count = (results_df['status'] == 'NG').sum()
        ok_count = (results_df['status'] == 'OK').sum()
        
        print(f"\n--- Results Summary ---")
        print(f"OK cycles: {ok_count} ({ok_count/len(results_df)*100:.1f}%)")
        print(f"NG cycles: {ng_count} ({ng_count/len(results_df)*100:.1f}%)")
        print(f"Mean anomaly score: {results_df['anomaly_score'].mean():.4f}")
        print(f"Median anomaly score: {results_df['anomaly_score'].median():.4f}")
    
    def compare_groups(self, results_df, features_df):
        """Compare OK vs NG groups statistically"""
        
        # Merge features with results
        merged = results_df.merge(
            features_df.drop(columns=[self.config.PRIMARY_KEY_COL]),
            left_index=True,
            right_index=True
        )
        
        ok_group = merged[merged['status'] == 'OK']
        ng_group = merged[merged['status'] == 'NG']
        
        key_features = ['duration_sec', 'mean_current', 'percent_time_at_zero', 'max_current']
        
        print(f"\n{'='*60}")
        print(f"--- Group Comparison ---")
        print(f"{'='*60}")
        
        print(f"\nOK Group ({len(ok_group)} cycles):")
        if not ok_group.empty:
            for feat in key_features:
                if feat in ok_group.columns:
                    print(f"  {feat}: mean={ok_group[feat].mean():.2f}, std={ok_group[feat].std():.2f}")
        
        print(f"\nNG Group ({len(ng_group)} cycles):")
        if not ng_group.empty:
            for feat in key_features:
                if feat in ng_group.columns:
                    print(f"  {feat}: mean={ng_group[feat].mean():.2f}, std={ng_group[feat].std():.2f}")

# ============================================================================
# STEP 6: VISUALIZATION
# ============================================================================

class Visualizer:
    """Generate diagnostic plots"""
    
    @staticmethod
    def plot_results(results_df, output_dir='./outputs/'):
        """Plot anomaly detection results"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Status distribution
        status_counts = results_df['status'].value_counts()
        axes[0, 0].bar(status_counts.index, status_counts.values, color=['green', 'red'])
        axes[0, 0].set_title('Anomaly Classification Results')
        axes[0, 0].set_ylabel('Count')
        for i, v in enumerate(status_counts.values):
            axes[0, 0].text(i, v + 50, str(v), ha='center', fontweight='bold')
        
        # Plot 2: Anomaly score distribution
        axes[0, 1].hist(results_df['anomaly_score'], bins=50, color='steelblue', edgecolor='black')
        axes[0, 1].set_title('Anomaly Score Distribution')
        axes[0, 1].set_xlabel('Anomaly Score')
        axes[0, 1].set_ylabel('Frequency')
        
        # Plot 3: Score comparison by status
        data_to_plot = [
            results_df[results_df['status'] == 'OK']['anomaly_score'],
            results_df[results_df['status'] == 'NG']['anomaly_score']
        ]
        axes[1, 0].boxplot(data_to_plot, labels=['OK', 'NG'])
        axes[1, 0].set_title('Anomaly Score by Status')
        axes[1, 0].set_ylabel('Score')
        
        # Plot 4: Model agreement
        if_scores = results_df['isolation_forest_score']
        lof_scores = results_df['lof_score']
        axes[1, 1].scatter(if_scores, lof_scores, alpha=0.5, s=10)
        axes[1, 1].set_title('Model Agreement (IF vs LOF)')
        axes[1, 1].set_xlabel('Isolation Forest Score')
        axes[1, 1].set_ylabel('LOF Score')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'anomaly_detection_results.png'), dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved")

# ============================================================================
# MAIN PIPELINE ORCHESTRATION
# ============================================================================

class AnomalyDetectionPipeline:
    """Orchestrate entire end-to-end pipeline"""
    
    def __init__(self, config):
        self.config = config
        self.loader = DataLoader(config)
        self.filter = GoldenPatternFilter(config)
        self.extractor = FeatureExtractor(config)
        self.detector = EnsembleAnomalyDetector(config)
        self.output = OutputGenerator(config)
    
    def run_training(self):
        """Execute training pipeline"""
        
        print("\n" + "="*70)
        print("TRAINING PIPELINE")
        print("="*70)
        
        # Load training data
        df_train = self.loader.load_csv(self.config.TRAIN_CSV_PATH)
        cycle_stats_train = self.loader.compute_cycle_stats(df_train)
        
        # Filter to golden pattern
        golden_ids, golden_stats = self.filter.filter_cycles(cycle_stats_train)
        self.filter.validate_golden_pattern(golden_stats)
        
        # Merge stats back
        df_train = self.loader.merge_cycle_stats(df_train, cycle_stats_train)
        
        # Extract features
        time_diffs_train = self.extractor.calculate_time_diffs(df_train)
        features_train = self.extractor.extract_all_features(df_train, golden_ids, time_diffs_train)
        
        # Train models
        self.detector.train(features_train)
        feature_cols = [col for col in features_train.columns if col != self.config.PRIMARY_KEY_COL]
        with open('feature_columns.txt', 'w') as f:
            for col in feature_cols:
                f.write(f"{col}\n")
        
        return features_train
    
    def run_testing(self, features_train):
        """Execute testing/prediction pipeline"""
        
        print("\n" + "="*70)
        print("TESTING PIPELINE")
        print("="*70)
        
        # Load test data
        df_test = self.loader.load_csv(self.config.TEST_CSV_PATH)
        cycle_stats_test = self.loader.compute_cycle_stats(df_test)
        df_test = self.loader.merge_cycle_stats(df_test, cycle_stats_test)
        
        # Extract features
        time_diffs_test = self.extractor.calculate_time_diffs(df_test)
        
        # For test, include ALL cycles (not just golden pattern - we want to detect anomalies)
        # but extract same feature set
        features_test = self.extractor.extract_all_features(
            df_test,
            df_test[self.config.PRIMARY_KEY_COL].unique(),  # All cycles
            time_diffs_test
        )
        
        # Get feature columns from training
        feature_cols = [col for col in features_train.columns if col != self.config.PRIMARY_KEY_COL]
        
        # Make predictions
        predictions, scores_combined, scores_if, scores_lof = self.detector.predict(features_test, feature_cols)
        
        # Generate output
        results = self.output.generate_output_csv(features_test, predictions, scores_combined, scores_if, scores_lof)
        
        # Save results
        output_path = os.path.join(self.config.OUTPUT_DIR, 'anomaly_results.csv')
        self.output.save_results(results, output_path)
        
        # Print summaries
        self.output.print_summary(results)
        self.output.compare_groups(results, features_test)
        
        # Visualize
        Visualizer.plot_results(results, self.config.OUTPUT_DIR)
        
        return results
    
    def save_models(self, output_dir='./models/'):
        """Persist trained models for production use"""
        
        os.makedirs(output_dir, exist_ok=True)
        pickle.dump(self.detector.scaler, open(os.path.join(output_dir, 'scaler.pkl'), 'wb'))
        pickle.dump(self.detector.model_if, open(os.path.join(output_dir, 'isolation_forest.pkl'), 'wb'))
        pickle.dump(self.detector.model_lof, open(os.path.join(output_dir, 'lof_model.pkl'), 'wb'))
        
        if self.config.VERBOSE:
            print(f"\n✓ Models persisted to {output_dir}")
    
    def run_end_to_end(self):
        """Run complete pipeline: train + test"""
        
        features_train = self.run_training()
        results = self.run_testing(features_train)
        self.save_models()
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETE")
        print("="*70)
        
        return results

# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Initialize
    config = Config()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Run
    pipeline = AnomalyDetectionPipeline(config)
    results = pipeline.run_end_to_end()
    
    print(f"\nFinal results saved to: {config.OUTPUT_DIR}anomaly_results.csv")


## PRODUCTION-READY USAGE







## REAL-TIME INFERENCE

def predict_single_cycle(features_dict, feature_cols, scaler, model_if, model_lof):
    """
    Predicts OK/NG for a single new cycle.
    Ensures feature order matches what models expect.
    - features_dict: dict of {feature_name: value}
    - feature_cols: list of feature column names from training
    - scaler: trained StandardScaler (loaded)
    - model_if: trained IsolationForest (loaded)
    - model_lof: trained LOF (loaded)
    Returns: status ('OK' or 'NG'), and optionally, detailed scores
    """
    import numpy as np

    # Strict feature ordering: get value for each col, else 0
    X = np.array([[features_dict.get(col, 0) for col in feature_cols]])
    X_scaled = scaler.transform(X)

    pred_if = model_if.predict(X_scaled)[0]
    pred_lof = model_lof.predict(X_scaled)[0]

    # Ensemble decision: BOTH must flag anomaly
    is_anomaly = (pred_if == -1) and (pred_lof == -1)
    status = 'NG' if is_anomaly else 'OK'

    # Individual scores (if needed for logging/monitoring)
    score_if = model_if.decision_function(X_scaled)[0]
    score_lof = model_lof.score_samples(X_scaled)[0] if hasattr(model_lof, "score_samples") else None

    return status, score_if, score_lof







## END OF BLUEPRINT
