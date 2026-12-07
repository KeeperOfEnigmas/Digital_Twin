import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import numpy as np
import torch
import utils



"""Evaluation of a simple baseline that reconstructs every window with its mean."""
print(f"Is CUDA available: {torch.cuda.is_available()}")

PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
OUTPUT_DIR = "output"
BASELINE_FOLDER = "baseline"
BASELINE_DIR = os.path.join(OUTPUT_DIR, BASELINE_FOLDER)
SETTINGS = {}

os.makedirs(BASELINE_DIR, exist_ok=True)

# Dataset parameters.
FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
            ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
FOUND_FAILURES = (("2020-03-06 21:42", "2020-03-06 23:01"), ("2020-03-11 05:15", "2020-03-11 06:11"), # Failures found by inspecting all the signals from the whole measurement period.
                    ("2020-03-12 00:15", "2020-03-12 12:14"), ("2020-03-26 04:02", "2020-03-26 04:53"),
                    ("2020-03-27 07:12", "2020-03-27 11:39"), ("2020-03-28 07:19", "2020-03-28 08:50"), 
                    ("2020-03-28 23:05", "2020-03-29 19:49"), ("2020-04-12 11:50", "2020-04-12 23:36"),
                    ("2020-04-29 03:25", "2020-04-29 04:03"), ("2020-05-13 13:43", "2020-05-14 01:18"),
                    ("2020-05-19 22:20", "2020-05-20 19:48"), ("2020-06-08 11:48", "2020-06-08 13:07"),
                    ("2020-03-09 07:25", "2020-03-09 07:54"))
ALL_FAILURES = FAILURES + FOUND_FAILURES
ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
DIGITAL_SENSORS = ("COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses")
ALL_FEATURES = ANALOG_SENSORS + DIGITAL_SENSORS
N_FEATURES = len(ANALOG_SENSORS) + len(DIGITAL_SENSORS)
ANALOG_UNITS = {"TP2": "bar", "TP3": "bar", "H1": "bar", "DV_pressure": "bar", "Reservoirs": "bar", "Oil_temperature": r"$^\circ$C", "Motor_current": "A"}
MAHALANOBIS_UNITS = {"Mahalanobis": r"$\sigma$"}
ANOMALY_UNITS = {"Cusum": r"$\sigma$"}
ANOMALY_THRESHOLD = 5 # In number of σ.

# Dataset preparation.
COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
TRAIN_END = "2020-02-20"
VAL_END = "2020-03-04"
VAL2_END = "2020-05-01"
MAX_GAP = 60 # Maximum duration in seconds that would not be considered as a gap, defaults to 60 seconds.
WINDOW_SIZE = 180 # In rows, which is roughly 30 minutes.
STRIDE = 6 # In rows.
GAP_DATASETS = "1D" # Time left out after every split point.
GAP_MARGIN = "1h" # Time left out around a gap.
MIN_FROZEN = "5min" # Shortest stretch where all analog sensors repeat their values that is left out like a gap (logger froze).

# Analysis parameters.
DURATION = 48 # In windows -> 48 windows is roughly 24 hours.
DURATION_FAIL1 = 36
DURATION_FAIL2 = 96
THRESHOLD_QUANTILE = 0.99 # Share of the normal windows below the threshold, so about 1% of normal windows (0.5 per day) get an alarm.
N_BLOCKS = 5 # Consecutive blocks of val for the held-out distances, about 2 days each.

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load and clip the data.
df = utils.load_data(PATH)
df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 

# Split the data into train, validation, second validation and test sets.
train, val, val2, test = utils.split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=ALL_FAILURES, gap=GAP_DATASETS)
SETTINGS.update({"n_train_rows_theoretical": len(train), "n_val_rows_theoretical": len(val), "n_val2_rows_theoretical": len(val2), "n_test_rows_theoretical": len(test)})
print(f"Train: {len(train)} rows, Val: {len(val)} rows, Val2: {len(val2)} rows, Test: {len(test)} rows.")
utils.plot_splits((train, val, val2, test), failures=ALL_FAILURES, save_path=os.path.join(OUTPUT_DIR, "splits.png"))

# Scale the data.
train, val, val2, test, scaler = utils.scale_data(train, val, test, columns=ANALOG_SENSORS, val2=val2)

# Create individual dataloaders.
train_data, train_start_times, train_skipped, train_n_windows = utils.autoencoder_dataloader(train, window_size=WINDOW_SIZE, stride=STRIDE, max_gap=MAX_GAP, gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN)
val_data, val_start_times, val_skipped, val_n_windows = utils.autoencoder_dataloader(val, window_size=WINDOW_SIZE, max_gap=MAX_GAP, gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN)
val2_data, val2_start_times, val2_skipped, val2_n_windows = utils.autoencoder_dataloader(val2, window_size=WINDOW_SIZE, max_gap=MAX_GAP, gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN)
test_data, test_start_times, test_skipped, test_n_windows = utils.autoencoder_dataloader(test, window_size=WINDOW_SIZE, max_gap=MAX_GAP, gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN)

for name, n_windows, skipped in zip(("Train", "Val", "Val2", "Test"), (train_n_windows, val_n_windows, val2_n_windows, test_n_windows), 
                                    (train_skipped, val_skipped, val2_skipped, test_skipped)):
    SETTINGS.update({f"{name}": {f"n_{name.lower()}_rows": n_windows*WINDOW_SIZE, "n_windows": n_windows, "skipped pieces": skipped[0], "skipped_percentage": skipped[1]}})
    print(f"{name}: {n_windows} windows, {skipped[0]} pieces skipped ({skipped[1]:.2f}% of its rows)")

# Mean on val2.
reconstruction = utils.predict_mean(val2_data)
reconstruction_iscaled = utils.inverse_scale_windows(reconstruction, scaler, all_features=ALL_FEATURES)
val2_data_iscaled = utils.inverse_scale_windows(val2_data, scaler, all_features=ALL_FEATURES)

# Plot window(s). 
# Normal operation.
position_start = utils.find_windows(val2_start_times, time="2020-03-17 00:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
position_end = position_start + DURATION
utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                    labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Normal Operation: Prediction vs. Truth", 
                    save_path=os.path.join(BASELINE_DIR, "normal_pred_true.png"))
# Abnormal operation.
position_start = utils.find_windows(val2_start_times, time="2020-03-12 00:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
position_end = position_start + DURATION_FAIL1
utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                    labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Failure 1: Prediction vs. Truth", 
                    save_path=os.path.join(BASELINE_DIR, "failure_1_pred_true.png"))
position_start = utils.find_windows(val2_start_times, time="2020-04-17 06:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
position_end = position_start + DURATION_FAIL2
utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                    labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Failure 2: Prediction vs. Truth", 
                    save_path=os.path.join(BASELINE_DIR, "failure_2_pred_true.png"))

# Anomaly detection.
# Reconstruction on val2.
mae_iscaled = utils.compute_mae(reconstruction_iscaled, val2_data_iscaled)
utils.plot_mae(mae_iscaled, all_features=ALL_FEATURES, start_times=val2_start_times, failures=ALL_FAILURES, title="MAE per Window", units=ANALOG_UNITS, save_path=os.path.join(BASELINE_DIR, "mae.png"))

# Determine threshold based on quantile from val1.
val_mae = utils.compute_mae(utils.predict_mean(val_data), val_data)
block_distance = utils.compute_block_mahalanobis(val_mae, n_blocks=N_BLOCKS)
threshold = float(np.quantile(block_distance, THRESHOLD_QUANTILE))
utils.plot_distribution(block_distance, all_features=["Mahalanobis"], threshold=threshold, units=MAHALANOBIS_UNITS,
                        title=f"Block Mahalanobis Distance of the Val Windows, threshold {threshold:.2f} ({THRESHOLD_QUANTILE:.0%} quantile)",
                        save_path=os.path.join(BASELINE_DIR, "val_distribution.png"))

# Determine alarms on val2.
mae = utils.compute_mae(reconstruction, val2_data)
distance = utils.compute_mahalanobis(val_mae, mae)[:, np.newaxis]
alarms = distance>threshold

# Mahalanobis distance on val2.
utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
                       title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
                       save_path=os.path.join(BASELINE_DIR, "mahalanobis_distance.png"))
utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True,
                       title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
                       save_path=os.path.join(BASELINE_DIR, "mahalanobis_distance_log.png"))

# Mahalanobis distribution on val2.
utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
                        units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}", 
                        save_path=os.path.join(BASELINE_DIR, "mahalanobis_distribution.png"))
utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True, 
                        units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}",
                        save_path=os.path.join(BASELINE_DIR, "mahalanobis_distribution_log.png"))

# Evaluation on val2.
metrics = utils.evaluate_alarms(alarms, val2_start_times, ALL_FAILURES)
utils.plot_confusion_matrix(alarms, val2_start_times, ALL_FAILURES, title=f"Val2 Baseline, threshold {threshold:.2f}", save_path=os.path.join(BASELINE_DIR, "confusion_matrix.png"))
utils.plot_precision_recall(distance, val2_start_times, ALL_FAILURES, thresholds=np.linspace(0, 4*threshold, 400), threshold=threshold,
                            title="Val2 Baseline: Precision and Recall for different Threshold", xlabel=r"Threshold on the Mahalanobis distance ($\sigma$)",
                            save_path=os.path.join(BASELINE_DIR, "precision_recall.png"))
print(f"Threshold: {threshold:.2f} ({THRESHOLD_QUANTILE:.0%} quantile of val windows)")

for level, values in metrics.items():
    print(f"Val2 {level}: " + ", ".join(f"{name} {value:.3f}" if isinstance(value, float) else f"{name} {value}" for name, value in values.items()))

utils.save_metrics_report(metrics, save_dir=BASELINE_DIR, file_name="threshold_metrics", title="Mean Baseline: Threshold on the Mahalanobis Distance, Evaluated on Val2",
                          settings={"Reconstruction": "Mean of every window", "Quantile of the held-out val distances": f"{THRESHOLD_QUANTILE:.0%}", "Blocks of val": N_BLOCKS,
                                    "Threshold": rf"{threshold:.2f} $\sigma$"},
                          json_settings={"reconstruction": "window_mean", "quantile": THRESHOLD_QUANTILE, "n_blocks": N_BLOCKS, "threshold": threshold}, set_name="val2")