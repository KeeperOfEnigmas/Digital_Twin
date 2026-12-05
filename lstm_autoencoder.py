import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import keras
from keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
import numpy as np
import pandas as pd
import torch
import utils
import json
import time
import gap_analysis



def build_lstm_autoencoder(hidden_size: int, latent_size: int, window_size: int, n_features: int) -> keras.Model:
    """
    Data-driven LSTM autoencoder.

    Shape of the tensor after every layer:

        input           (batch, window_size, n_features)
        encoder_lstm -> (batch, hidden_size)               the last hidden state
        latent       -> (batch, latent_size)               the bottleneck
        repeat       -> (batch, window_size, latent_size)  the same latent vector copied to every time step
        decoder_lstm -> (batch, window_size, hidden_size)  one hidden state per time step
        output       -> (batch, window_size, n_features)   the reconstructed window

    Arguments
    ---------
    hidden_size: int
        Number of hidden units in the LSTM layers.
    latent_size: int
        Number of units of the latent vector.
    window_size: int
        Number of rows per window.
    n_features: int
        Number of features per row.

    Returns
    -------
    model: keras.Model
        The autoencoder model.
    """
    input_layer = keras.Input(shape=(window_size, n_features))
    encoder = LSTM(hidden_size, name="encoder_lstm")
    latent = Dense(latent_size, activation="relu", name="latent")
    repeat = RepeatVector(window_size, name="repeat")
    decoder = LSTM(hidden_size, return_sequences=True, name="decoder_lstm")
    output_layer = TimeDistributed(Dense(n_features), name="output")

    model = keras.Sequential([input_layer,
                              encoder,
                              latent,
                              repeat,
                              decoder,
                              output_layer], name="lstm_autoencoder")

    return model


class EpochTimer(keras.callbacks.Callback):
    """
    Adds the duration of every epoch, in seconds.
    The duration includes the validation pass and the callbacks listed before this one.
    """
    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs["epoch_time"] = time.perf_counter() - self.start


def train_model(model: keras.Model, train_windows: np.ndarray, val_windows: np.ndarray, epochs: int, batch_size: int, learning_rate: float, save_dir: str, weights_name: str, 
                max_grad_norm: float=1.0, lr_factor: float=0.5, lr_patience: int=5, min_lr: float=1e-6, earlystopping_patience: int=10)-> tuple[keras.Model, pd.DataFrame]:
    """
    Train the model.

    The learning rate decreases by `lr_factor` exponentially with not improving the validation loss for `lr_patience` epochs.
    Training stops early when the validation loss does not improved for `earlystopping_patience` epochs.

    Arguments
    ---------
    model: keras.Model
        The model.
    train_windows: numpy.ndarray
        Training windows from utils.
    val_windows: numpy.ndarray
        Validation windows from utils.
    epochs: int
        Number of passes over the training data.
    batch_size: int
        Number of windows per batch.
    learning_rate: float
        Learning rate of the optimizer at the start.
    save_dir: str
        Folder for the best weights.
    weights_name: str
        Name of the weights file.
    max_grad_norm: float, optional
        Largest allowed norm of the gradients (`global_clipnorm`).
        Defaults to 1.0.
    lr_factor: float, optional
        Factor the learning rate is multiplied by at every cut, between 0 and 1.
        Defaults to 0.5.
    lr_patience: int, optional
        Number of epochs without a new lowest validation loss before the learning rate is cut.
        Defaults to 5.
    min_lr: float, optional
        Lower bond of learning rate.
        Defaults to 1e-6.
    earlystopping_patience: int, optional
        Number of epchs without a new lowest validation loss beofre the training stops.
        Defaults to 10.

    Returns
    -------
    model: keras.Model
        The same model, trained in place, with the best weights loaded.
    history: pandas.DataFrame
        Training loss, validation loss, learning rate used in the epoch and epoch duration in seconds, indexed by epoch starting at 1.
    """
    os.makedirs(save_dir, exist_ok=True)
    weights_name = weights_name.removesuffix(".weights.h5")
    weights_path = os.path.join(save_dir, weights_name+".weights.h5")

    loss = keras.losses.MeanSquaredError()
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, global_clipnorm=max_grad_norm)
    checkpoint = keras.callbacks.ModelCheckpoint(weights_path, monitor="val_loss", save_best_only=True, save_weights_only=True)
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=lr_factor, patience=lr_patience, min_lr=min_lr, verbose=1)
    earlystopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=earlystopping_patience, restore_best_weights=True)

    model.compile(optimizer=optimizer, loss=loss)
    results = model.fit(train_windows, train_windows, batch_size=batch_size, validation_data=(val_windows, val_windows), epochs=epochs, shuffle=True,
                        callbacks=[checkpoint, reduce_lr, earlystopping, EpochTimer()], verbose=1) # reduce_lr adds the learning rate of every epoch to the history

    model.load_weights(weights_path)

    history = pd.DataFrame(results.history)
    history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")

    return model, history


def load_model(save_dir: str, file_name: str) -> keras.Model:
    """
    Load a model.

    Arguments
    ---------
    save_dir: str
        Folder the model was saved in.
    file_name: str
        Name of the model file.

    Returns
    -------
    model: keras.Model
        The loaded model.
    """
    file_name = file_name.removesuffix(".keras") + ".keras"
    model_path = os.path.join(save_dir, file_name)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"No model file at {model_path}")

    model = keras.models.load_model(model_path)

    return model


def load_weights(save_dir: str, weights_name: str, model: keras.Model) -> keras.Model:
    """
    Load weights into a model.

    Arguments
    ---------
    save_dir: str
        Folder the weights were saved in.
    weights_name: str
        Name of the weights file.
    model: keras.Model
        The model to load the weights into.

    Returns
    -------
    model: keras.Model
        The same model with the weights loaded.
    """
    weights_name = weights_name.removesuffix(".weights.h5")
    weights_path = os.path.join(save_dir, weights_name+".weights.h5")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"No weights file at {weights_path}")

    model.load_weights(weights_path)

    return model


def save_model(model: keras.Model, save_dir: str, file_name: str, weights_name: str) -> None:
    """
    Save the whole model.

    Arguments
    ---------
    model: keras.Model
        The model to save.
    save_dir: str
        Folder to save the model in.
    file_name: str
        Name of the model file.
    weights_name: str
        Name of the weights file.
    """
    file_name = file_name.removesuffix(".keras") + ".keras"
    weights_name = weights_name.removesuffix(".weights.h5")
    weights_path = os.path.join(save_dir, weights_name+".weights.h5")
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, file_name)
    model.save(model_path)
    model.save_weights(weights_path)


def _markdown_value(value) -> str:
    """One value as text for a Markdown table: lists joined by commas, floats with 4 significant digits."""
    if isinstance(value, float):
        text = f"{value:.4g}"
    elif isinstance(value, (list, tuple)):
        text = ", ".join(_markdown_value(item) for item in value)
    elif value is None:
        text = "none"
    else:
        text = str(value)

    return text.replace("|", r"\|") # A | would end the table cell


def _is_pairs(value) -> bool:
    """True for a list of pairs, e.g. the start and end of every failure."""
    return isinstance(value, (list, tuple)) and len(value)>0 and all(isinstance(item, (list, tuple)) and len(item)==2 for item in value)


def _markdown_section(data: dict, title: str, level: int=2) -> list[str]:
    """A dict as Markdown: a table of its plain values, then a sub-section for every dict in it and a Start/End table for every list of pairs."""
    label = lambda key: key[:1].upper() + key[1:].replace("_", " ") if key==key.lower() else key
    lines = [f"{'#'*level} {title}", ""]
    plain = {key: value for key, value in data.items() if not isinstance(value, dict) and not _is_pairs(value)}

    if plain:
        lines += ["| Name | Value |", "|---|---|"] + [f"| {label(key)} | {_markdown_value(value)} |" for key, value in plain.items()] + [""]

    for key, value in data.items():
        if isinstance(value, dict):
            lines += _markdown_section(value, label(key), level + 1)
        elif _is_pairs(value):
            lines += [f"{'#'*(level + 1)} {label(key)}", "", "| Start | End |", "|---|---|"]
            lines += [f"| {_markdown_value(start)} | {_markdown_value(end)} |" for start, end in value] + [""]

    return lines


def training_summary_markdown(summary: dict) -> str:
    """
    The training summary as Markdown, readable format of the equivalent .json file.

    Arguments
    ---------
    summary: dict
        Training summary. The same as the equivalent .json file.

    Returns
    -------
    text: str
        The summary in Markdown.
    """
    architecture = summary["architecture"]
    shape = lambda dims: "(" + ", ".join("None" if dim is None else str(dim) for dim in dims) + ")" if dims else ""
    lines = [f"# Training Summary: {architecture.get('name', '')}", "", f"Saved at {summary['saved_at']}. Floats are rounded to 4 significant digits, the json has them in full.", ""]
    lines += _markdown_section(summary["results"], "Results")

    lines += ["## Model", "", f"{summary['n_params']:,} parameters.", "",
              "| Layer | Type | Units | Activation | Input shape |",
              "|---|---|---:|---|---|"]

    for layer in architecture.get("layers", []):
        config = layer["config"]
        inner = config.get("layer") # TimeDistributed wraps another layer
        details = inner["config"] if inner else config
        kind = layer["class_name"] + (f"({inner['class_name']})" if inner else "")
        size = details.get("units", details.get("n", "")) # RepeatVector has n, the number of repeats
        dims = layer.get("build_config", {}).get("input_shape", config.get("batch_shape"))
        lines.append(f"| {config['name']} | {kind} | {size} | {details.get('activation', '')} | {shape(dims)} |")

    lines += ["", "The full Keras configuration of the model is under \"architecture\" in the json.", ""]
    lines += _markdown_section(summary["settings"], "Settings")
    lines += _markdown_section(summary["optimizer"], "Optimizer at the Best Epoch") # Loaded with the best weights, the settings have the first learning rate
    lines += _markdown_section(summary["versions"], "Versions")

    return "\n".join(lines)


def save_training_summary(model: keras.Model, history: pd.DataFrame, save_dir: str, file_name: str, settings: dict) -> None:
    """
    Save the statistics of a trained model into four files:

        file_name_summary.json       Settings, best epoch and losses, training time, number of parameters, optimizer, library versions, architecture.
        file_name_summary.md         Readable format of the .json file.
        file_name_history.csv        Training loss, validation loss, learning rate and epoch duration.
        file_name_architecture.txt   The table of model.summary().

    Arguments
    ---------
    model: keras.Model
        The model.
    history: pandas.DataFrame
        History from train_model.
    save_dir: str
        Folder to save the files in.
    file_name: str
        Name of the files.
    settings: dict
        Other parameters.
    """
    os.makedirs(save_dir, exist_ok=True)
    best_epoch = int(history["val_loss"].idxmin())
    training_time = float(history["epoch_time"].sum())
    hours, rest = divmod(round(training_time), 3600)
    minutes, seconds = divmod(rest, 60)

    results = {"epochs_run": len(history), "best_epoch": best_epoch, "best_val_loss": float(history.loc[best_epoch, "val_loss"]),
               "train_loss_at_best": float(history.loc[best_epoch, "loss"]),
               "training_time": f"{hours} h {minutes} min {seconds} s",
               "mean_epoch_time": f"{history['epoch_time'].mean():.1f} s"}

    if "learning_rate" in history: # Logged by ReduceLROnPlateau in train_model
        results.update({"learning_rate_at_best": float(history.loc[best_epoch, "learning_rate"]),
                        "learning_rate_cuts": int((history["learning_rate"].diff()<0).sum())})

    summary = {"saved_at": pd.Timestamp.now().isoformat(timespec="seconds"),
               "settings": settings,
               "n_params": model.count_params(),
               "results": results,
               "optimizer": model.optimizer.get_config(), # The weights file of the best epoch also restores the optimizer, so its learning rate is the one of the best epoch
               "versions": {"keras": keras.__version__, "torch": torch.__version__},
               "architecture": model.get_config()}

    text = json.dumps(summary, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else str(value))

    with open(os.path.join(save_dir, file_name+"_summary.json"), "w") as f:
        f.write(text)

    # Made from the json text, so both files hold exactly the same values (e.g. tuples become lists in both)
    with open(os.path.join(save_dir, file_name+"_summary.md"), "w", encoding="utf-8") as f:
        f.write(training_summary_markdown(json.loads(text)))

    history.to_csv(os.path.join(save_dir, file_name+"_history.csv"))

    lines = []
    model.summary(print_fn=lambda line, **kwargs: lines.append(line))
    with open(os.path.join(save_dir, file_name+"_architecture.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))




if __name__=="__main__":
    """Main Script"""
    print(f"Is CUDA available: {torch.cuda.is_available()}")

    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"
    MODEL_FOLDER = "autoencoder"
    MODEL_DIR = os.path.join(OUTPUT_DIR, MODEL_FOLDER)
    MODEL_NAME = "lstm_autoencoder"
    WEIGHTS_NAME = "lstm_autoencoder"
    GAP_FOLDER = "gaps"
    GAP_DIR = os.path.join(OUTPUT_DIR, GAP_FOLDER)
    RECONSTRUCTION_FOLDER = "reconstruction"
    RECONSTRUCTION_DIR = os.path.join(OUTPUT_DIR, RECONSTRUCTION_FOLDER)
    ANOMALY_FOLDER = "anomaly"
    ANOMALY_DIR = os.path.join(OUTPUT_DIR, ANOMALY_FOLDER)
    TEST_FOLDER = "analysis"
    TEST_DIR = os.path.join(OUTPUT_DIR, TEST_FOLDER)
    SETTINGS = {}

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RECONSTRUCTION_DIR, exist_ok=True)
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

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

    # Model parameters.
    HIDDEN_UNITS = 256 # Number of hidden units in the LSTM layers.
    LATENT_UNITS = 64 # Number of units of the latent vector.
    EPOCHS = 100
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001 # Learning rate at the start.
    LR_FACTOR = 0.5 # Decreasing factor of learning rate.
    LR_PATIENCE = 5 # Epochs without a new lowest val loss before a cut, should be fewer than early stopping.
    MIN_LR = 1e-6 # Minimum learning rate.
    EARLYSTOPPING_PATIENCE = 10 # Number of epchs without a new lowest validation loss beofre the training stops.

    # Analysis parameters.
    DURATION = 48 # In windows -> 48 windows is roughly 24 hours.
    DURATION_FAIL1 = 36
    DURATION_FAIL2 = 96
    THRESHOLD_QUANTILE = 0.99 # Share of the normal windows below the threshold, so about 1% of normal windows (0.5 per day) get an alarm.
    N_BLOCKS = 5 # Consecutive blocks of val for the held-out distances, about 2 days each.

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    SETTINGS.update({"failures": FAILURES, "found_failures": FOUND_FAILURES, "analog_sensors": ANALOG_SENSORS, "digital_sensors": DIGITAL_SENSORS, "analog_units": ANALOG_UNITS,
                     "train_end": TRAIN_END, "val_end": VAL_END, "val2_end": VAL2_END, "max_gap": MAX_GAP, "window_size": WINDOW_SIZE, "stride": STRIDE, "gap_between_splits": GAP_DATASETS, "gap_margin": GAP_MARGIN, "min_frozen": MIN_FROZEN,
                     "hidden_units": HIDDEN_UNITS, "latent_units": LATENT_UNITS, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "initial_learning_rate": LEARNING_RATE, "lr_factor": LR_FACTOR, "lr_patience": LR_PATIENCE, "min_lr": MIN_LR,
                     "earlystopping_patience": EARLYSTOPPING_PATIENCE})

    # Load and clip the data.
    df = utils.load_data(PATH)
    df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 
    
    # Split the data into train, validation, second validation and test sets.
    train, val, val2, test = utils.split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=ALL_FAILURES, gap=GAP_DATASETS)
    SETTINGS.update({"n_train_rows_theoretical": len(train), "n_val_rows_theoretical": len(val), "n_val2_rows_theoretical": len(val2), "n_test_rows_theoretical": len(test)})
    print(f"Train: {len(train)} rows, Val: {len(val)} rows, Val2: {len(val2)} rows, Test: {len(test)} rows.")
    utils.plot_splits((train, val, val2, test), failures=ALL_FAILURES, save_path=os.path.join(OUTPUT_DIR, "splits.png"))

    # Analyze the data.
    gap_analysis.find_gaps(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, window_size=WINDOW_SIZE, train_stride=STRIDE, max_gap=MAX_GAP, gap=GAP_DATASETS, 
                           gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN, failures=ALL_FAILURES,
                           csv_path=os.path.join(GAP_DIR, "gaps.csv"), png_path=os.path.join(GAP_DIR, "gaps.png"))
    gap_analysis.plot_signals(df, start="2020-02-23 18:00:00", end="2020-02-24 12:00:00", max_gap=MAX_GAP, save_path=os.path.join(GAP_DIR, "signals.png"))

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

    # Build the model.
    model = build_lstm_autoencoder(hidden_size=HIDDEN_UNITS, latent_size=LATENT_UNITS, window_size=WINDOW_SIZE, n_features=N_FEATURES)
    # model.summary()

    # Train the model.
    model, history = train_model(model, train_data, val_data, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, save_dir=MODEL_DIR, weights_name=WEIGHTS_NAME,
                                 lr_factor=LR_FACTOR, lr_patience=LR_PATIENCE, min_lr=MIN_LR, earlystopping_patience=EARLYSTOPPING_PATIENCE)

    # Save the model.
    save_training_summary(model, history, save_dir=MODEL_DIR, file_name=MODEL_NAME, settings=SETTINGS)
    save_model(model, save_dir=MODEL_DIR, file_name=MODEL_NAME, weights_name=WEIGHTS_NAME)

    # Load the model.
    # model = load_weights(MODEL_DIR, WEIGHTS_NAME, model)
    # model = load_model(MODEL_DIR, MODEL_NAME)

    # Inference on val2.
    reconstruction = model.predict(val2_data, batch_size=BATCH_SIZE, verbose=1)
    reconstruction_iscaled = utils.inverse_scale_windows(reconstruction, scaler, all_features=ALL_FEATURES)
    val2_data_iscaled = utils.inverse_scale_windows(val2_data, scaler, all_features=ALL_FEATURES)

    # Plot window(s). 
    # Normal operation.
    position_start = utils.find_windows(val2_start_times, time="2020-03-17 00:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION
    utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Normal Operation: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "normal_pred_true.png"))
    # Abnormal operation.
    position_start = utils.find_windows(val2_start_times, time="2020-03-12 00:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION_FAIL1
    utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Failure 1: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "failure_1_pred_true.png"))
    position_start = utils.find_windows(val2_start_times, time="2020-04-17 06:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION_FAIL2
    utils.plot_windows([np.concat(reconstruction_iscaled[position_start:position_end]), np.concat(val2_data_iscaled[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, units=ANALOG_UNITS, title="Failure 2: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "failure_2_pred_true.png"))

    # Anomaly detection.
    # Reconstruction on val2.
    mae_iscaled = utils.compute_mae(reconstruction_iscaled, val2_data_iscaled)
    utils.plot_mae(mae_iscaled, all_features=ALL_FEATURES, start_times=val2_start_times, failures=ALL_FAILURES, title="MAE per Window", units=ANALOG_UNITS, save_path=os.path.join(RECONSTRUCTION_DIR, "mae.png"))

    # Determine threshold based on quantile from val1.
    val_mae = utils.compute_mae(model.predict(val_data, batch_size=BATCH_SIZE), val_data)
    block_distance = utils.compute_block_mahalanobis(val_mae, n_blocks=N_BLOCKS)
    threshold = float(np.quantile(block_distance, THRESHOLD_QUANTILE))
    utils.plot_distribution(block_distance, all_features=["Mahalanobis"], threshold=threshold, units=MAHALANOBIS_UNITS,
                            title=f"Block Mahalanobis Distance of the Val Windows, threshold {threshold:.2f} ({THRESHOLD_QUANTILE:.0%} quantile)",
                            save_path=os.path.join(ANOMALY_DIR, "val_distribution.png"))

    # Determine alarms on val2.
    mae = utils.compute_mae(reconstruction, val2_data)
    distance = utils.compute_mahalanobis(val_mae, mae)[:, np.newaxis]
    alarms = distance>threshold

    # Mahalanobis distance on val2.
    utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
                           title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
                           save_path=os.path.join(ANOMALY_DIR, "mahalanobis_distance.png"))
    utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True,
                           title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
                           save_path=os.path.join(ANOMALY_DIR, "mahalanobis_distance_log.png"))
    # utils.plot_mae(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, title="Mahalanobis Distance per Window", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
    #                save_path=os.path.join(ANOMALY_DIR, "mahalanobis_distance.png"))

    # Mahalanobis distribution on val2.
    utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
                            units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}", 
                            save_path=os.path.join(ANOMALY_DIR, "mahalanobis_distribution.png"))
    utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True, 
                            units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}",
                            save_path=os.path.join(ANOMALY_DIR, "mahalanobis_distribution_log.png"))

    # Evaluation on val2.
    metrics = utils.evaluate_alarms(alarms, val2_start_times, ALL_FAILURES)
    utils.plot_confusion_matrix(alarms, val2_start_times, ALL_FAILURES, title=f"Val2, threshold {threshold:.2f}", save_path=os.path.join(ANOMALY_DIR, "confusion_matrix.png"))
    utils.plot_precision_recall(distance, val2_start_times, ALL_FAILURES, thresholds=np.linspace(0, 4*threshold, 400), threshold=threshold,
                                title="Val2: Precision and Recall for different Threshold", xlabel=r"Threshold on the Mahalanobis distance ($\sigma$)",
                                save_path=os.path.join(ANOMALY_DIR, "precision_recall.png"))
    print(f"Threshold: {threshold:.2f} ({THRESHOLD_QUANTILE:.0%} quantile of val windows)")

    for level, values in metrics.items():
        print(f"Val2 {level}: " + ", ".join(f"{name} {value:.3f}" if isinstance(value, float) else f"{name} {value}" for name, value in values.items()))

    utils.save_metrics_report(metrics, save_dir=ANOMALY_DIR, file_name="threshold_metrics", title="Threshold on the Mahalanobis Distance, Evaluated on Val2",
                              settings={"Quantile of the held-out val distances": f"{THRESHOLD_QUANTILE:.0%}", "Blocks of val": N_BLOCKS, "Threshold": rf"{threshold:.2f} $\sigma$"},
                              json_settings={"quantile": THRESHOLD_QUANTILE, "n_blocks": N_BLOCKS, "threshold": threshold}, set_name="val2")

    # exit()



    """Analysis on the test set. Excluded for now."""
    # Inference on test.
    # reconstruction = model.predict(test_data, batch_size=BATCH_SIZE, verbose=1)
    # reconstruction_iscaled = utils.inverse_scale_windows(reconstruction, scaler, all_features=ALL_FEATURES)
    # test_data_iscaled = utils.inverse_scale_windows(test_data, scaler, all_features=ALL_FEATURES)

    # Reconstruction on test.
    # mae_iscaled = utils.compute_mae(reconstruction_iscaled, test_data_iscaled)
    # utils.plot_mae(mae_iscaled, all_features=ALL_FEATURES, start_times=test_start_times, failures=ALL_FAILURES, title="MAE per Window", units=ANALOG_UNITS, save_path=os.path.join(TEST_DIR, RECONSTRUCTION_FOLDER, "mae.png"))

    # Determine alarms on test.
    # mae = utils.compute_mae(reconstruction, test_data)
    # distance = utils.compute_mahalanobis(val_mae, mae)[:, np.newaxis]
    # alarms = distance>threshold

    # Mahalanobis distance on test.
    # utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=test_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
    #                        title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
    #                        save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "mahalanobis_distance.png"))
    # utils.plot_mahalanobis(distance, alarms, all_features=["Mahalanobis"], start_times=test_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True,
    #                        title=f"Mahalanobis Distance per Window, threshold {threshold:.2f}", ylabel="Mahalanobis Distance", units=MAHALANOBIS_UNITS,
    #                        save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "mahalanobis_distance_log.png"))

    # Mahalanobis distribution on test.
    # utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=test_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=False,
    #                         units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}", 
    #                         save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "mahalanobis_distribution.png"))
    # utils.plot_distribution(distance, all_features=["Mahalanobis"], start_times=test_start_times, failures=ALL_FAILURES, threshold=threshold, log_scale=True, 
    #                         units=MAHALANOBIS_UNITS, title=f"Distribution of the Mahalanobis Distance, threshold {threshold:.2f}",
    #                         save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "mahalanobis_distribution_log.png"))

    # Evaluation on test.
    # metrics = utils.evaluate_alarms(alarms, test_start_times, ALL_FAILURES)
    # utils.plot_confusion_matrix(alarms, test_start_times, ALL_FAILURES, title=f"Test, threshold {threshold:.2f}", save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "confusion_matrix.png"))
    # utils.plot_precision_recall(distance, test_start_times, ALL_FAILURES, thresholds=np.linspace(0, 4*threshold, 400), threshold=threshold,
    #                             title="Val2: Precision and Recall for different Threshold", xlabel=r"Threshold on the Mahalanobis distance ($\sigma$)",
    #                             save_path=os.path.join(TEST_DIR, ANOMALY_FOLDER, "precision_recall.png"))
    # print(f"Threshold: {threshold:.2f} ({THRESHOLD_QUANTILE:.0%} quantile of val windows)")

    # for level, values in metrics.items():
    #     print(f"Test {level}: " + ", ".join(f"{name} {value:.3f}" if isinstance(value, float) else f"{name} {value}" for name, value in values.items()))

    # utils.save_metrics_report(metrics, save_dir=os.path.join(TEST_DIR, ANOMALY_FOLDER), file_name="threshold_metrics", title="Threshold on the Mahalanobis Distance, Evaluated on Test",
    #                           settings={"Quantile of the held-out val distances": f"{THRESHOLD_QUANTILE:.0%}", "Blocks of val": N_BLOCKS, "Threshold": rf"{threshold:.2f} $\sigma$"},
    #                           json_settings={"quantile": THRESHOLD_QUANTILE, "n_blocks": N_BLOCKS, "threshold": threshold}, set_name="test")

    
    # Anomaly detection?
    # half = len(val_mae)//2
    # val_distance = utils.compute_mahalanobis(val_mae[:half], val_mae[half:])
    # cusum, alarms = utils.compute_cusum(val_distance, distance, threshold=ANOMALY_THRESHOLD)
    # utils.plot_cusum(cusum, alarms, all_features=["Cusum"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=ANOMALY_THRESHOLD, title="Cusum Over Mahalanobis Distance", ylabel="Cusum", units=ANOMALY_UNITS,
    #                  save_path=os.path.join(RECONSTRUCTION_DIR, "anomaly.png"))
    # utils.plot_distribution(cusum, all_features=["Cusum"], start_times=val2_start_times, failures=ALL_FAILURES, threshold=ANOMALY_THRESHOLD, log_scale=True, units=ANOMALY_UNITS,
    #                         title="Distribution of the Cusum", save_path=os.path.join(RECONSTRUCTION_DIR, "cusum_distribution.png"))