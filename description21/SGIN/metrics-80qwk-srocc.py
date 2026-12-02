import pandas as pd
import numpy as np
import os
import glob

# ================= Configuration =================
# Directory containing the training logs
LOG_DIR = './logs/model_evaluation'

# Output path for the final summary CSV
SUMMARY_CSV_PATH = os.path.join(LOG_DIR, 'metrics_5fold_summary.csv')

# Exclude the first N epochs (warm-up/oscillation period)
WARMUP_EPOCHS = 1
# Maximum epoch to consider for selection
MAX_EPOCH = 80

# Weights for the combined selection criteria
ALPHA = 1.0  # Weight for Attribute QWK
BETA = 1.0  # Weight for Total Score SROCC

# Target metrics used to select the best epoch
METRIC_ATTR_QWK = 'Val_Avg_Attr_QWK'
METRIC_TOTAL_SROCC = 'Val_Total_SROCC'
# =================================================

print(f"Scanning for logs in: {LOG_DIR}")
print(f"Selection range: Epochs ({WARMUP_EPOCHS}, {MAX_EPOCH}]")

# Target columns for final extraction
TARGET_METRICS_COLUMNS = [
    'Val_Avg_Attr_ACC', 'Val_Avg_Attr_Kendall', 'Val_Avg_Attr_MSE', 'Val_Avg_Attr_QWK', 'Val_Avg_Attr_SROCC',
    'Val_Total_SROCC', 'Val_Total_PLCC', 'Val_Total_RMSE', 'Val_Total_MAE',
    'Val_composition_ACC', 'Val_composition_SROCC', 'Val_composition_PLCC', 'Val_composition_QWK',
    'Val_composition_MAE',
    'Val_structure_ACC', 'Val_structure_SROCC', 'Val_structure_PLCC', 'Val_structure_QWK', 'Val_structure_MAE',
    'Val_light_ACC', 'Val_light_SROCC', 'Val_light_PLCC', 'Val_light_QWK', 'Val_light_MAE',
    'Val_details_and_texture_ACC', 'Val_details_and_texture_SROCC', 'Val_details_and_texture_PLCC',
    'Val_details_and_texture_QWK', 'Val_details_and_texture_MAE',
    'Val_artistic_infectivity_ACC', 'Val_artistic_infectivity_SROCC', 'Val_artistic_infectivity_PLCC',
    'Val_artistic_infectivity_QWK', 'Val_artistic_infectivity_MAE',
]

# Core metrics to highlight in the console output
CORE_METRICS_TO_PRINT = [
    'Val_Avg_Attr_ACC', 'Val_Avg_Attr_Kendall', 'Val_Avg_Attr_MSE', 'Val_Avg_Attr_QWK', 'Val_Avg_Attr_SROCC',
    'Val_Total_SROCC', 'Val_Total_PLCC', 'Val_Total_RMSE', 'Val_Total_MAE'
]


def get_best_epoch_data(csv_path):
    """
    Reads a single log CSV and finds the best epoch within the specified range
    based on the combined validation score.
    """
    try:
        df = pd.read_csv(csv_path)

        if METRIC_ATTR_QWK not in df.columns or METRIC_TOTAL_SROCC not in df.columns:
            print(f"Warning: Skipping {os.path.basename(csv_path)}, missing target selection metrics.")
            return None

        if 'Epoch' not in df.columns:
            df['Epoch'] = df.index + 1

        # Calculate the comprehensive validation score
        df['Validation_Score'] = ALPHA * df[METRIC_ATTR_QWK] + BETA * df[METRIC_TOTAL_SROCC]

        # Filter out epochs outside the target range
        mask = (df['Epoch'] > WARMUP_EPOCHS) & (df['Epoch'] <= MAX_EPOCH)
        valid_df = df[mask].copy()

        if valid_df.empty:
            print(f"  -> Warning: No epochs found in range ({WARMUP_EPOCHS}, {MAX_EPOCH}]. Searching all.")
            valid_df = df

        # Identify the row with the maximum validation score
        best_epoch_idx = valid_df['Validation_Score'].idxmax()
        best_row = df.loc[best_epoch_idx]

        epoch_num = int(best_row.get('Epoch', best_epoch_idx + 1))
        print(f"  -> Selected Best Epoch: {epoch_num} (Validation Score: {best_row['Validation_Score']:.4f})")

        extracted_data = {}
        for col in TARGET_METRICS_COLUMNS:
            extracted_data[col] = best_row[col] if col in best_row else np.nan

        extracted_data['Best_Epoch'] = epoch_num
        return extracted_data

    except Exception as e:
        print(f"Error processing {csv_path}: {e}")
        return None


def main():
    all_folds_data = []
    found_folds_count = 0
    selected_epochs_info = []

    for fold_idx in range(5):
        # Match log files following the format outputted by train_eval.py
        fold_pattern = f"*Fold{fold_idx}*_training_log.csv"
        search_path = os.path.join(LOG_DIR, fold_pattern)
        candidates = glob.glob(search_path)

        if not candidates:
            print(f"Warning: No log file found for Fold {fold_idx}!")
            continue

        # Sort to grab the latest log file for the fold
        candidates.sort()
        csv_file_path = candidates[-1]
        print(f"\nProcessing Fold {fold_idx}: {os.path.basename(csv_file_path)}")

        fold_data = get_best_epoch_data(csv_file_path)

        if fold_data:
            best_ep = fold_data.pop('Best_Epoch')
            selected_epochs_info.append(f"Fold {fold_idx}: Ep {best_ep}")

            print(f"  [ Fold {fold_idx} - Epoch {best_ep} Key Metrics ]")
            for m in CORE_METRICS_TO_PRINT:
                val = fold_data.get(m, np.nan)
                # Remove 'Val_' prefix for cleaner console output
                print(f"    - {m.replace('Val_', ''):<20} : {val:.4f}")

            all_folds_data.append(fold_data)
            found_folds_count += 1

    if found_folds_count == 0:
        print("\nNo valid data found to summarize.")
        return

    # Aggregate 5-fold results
    results_df = pd.DataFrame(all_folds_data, columns=TARGET_METRICS_COLUMNS)
    means = results_df.mean()
    stds = results_df.std()

    summary_data = []
    summary_data.append(
        {'Metric': 'Selected Epochs', 'Mean': '', 'Std': '', 'Formatted': " | ".join(selected_epochs_info)})

    print("\n" + "=" * 20 + " FINAL 5-FOLD RESULTS " + "=" * 20)
    for col in TARGET_METRICS_COLUMNS:
        formatted_result = f"{means[col]:.4f} ± {stds[col]:.4f}"
        print(f"{col.replace('Val_', ''):<35} : {formatted_result}")
        summary_data.append({'Metric': col, 'Mean': means[col], 'Std': stds[col], 'Formatted': formatted_result})

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False, encoding='utf-8-sig')
    print(f"\nSuccessfully saved summary to: {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()