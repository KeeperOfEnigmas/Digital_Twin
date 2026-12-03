import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import keras
from keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
import numpy as np
import pandas as pd
import torch
import utils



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


def train_model(model: keras.Model, train_windows: np.ndarray, val_windows: np.ndarray, epochs: int, batch_size: int, learning_rate: float, 
                save_dir: str, weights_name: str, max_grad_norm: float=1.0) -> tuple[keras.Model, pd.DataFrame]:
    """
    Train the model.

    The weights with the lowest validation loss are saved to save_dir/weights_name.weights.h5 and loaded back at the end.
    Training stops early when the validation loss has not improved for 10 epochs.

    Arguments
    ---------
    model: keras.Model
        The autoencoder.
    train_windows: numpy.ndarray
        Training windows from utils.
    val_windows: numpy.ndarray
        Validation windows from utils.
    epochs: int
        Number of passes over the training data.
    batch_size: int
        Number of windows per batch.
    learning_rate: float
        Learning rate of the optimizer.
    save_dir: str
        Folder for the best weights.
    weights_name: str
        Name of the weights file.
    max_grad_norm: float, optional
        Largest allowed norm of the gradients.
        Defaults to 1.0.

    Returns
    -------
    model: keras.Model
        The same model, trained in place, with the best weights loaded.
    history: pandas.DataFrame
        Training loss and validation loss of every epoch that ran, indexed by epoch starting at 1.
    """
    os.makedirs(save_dir, exist_ok=True)
    weights_name = weights_name.removesuffix(".weights.h5")
    weights_path = os.path.join(save_dir, weights_name+".weights.h5")

    loss = keras.losses.MeanSquaredError()
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, global_clipnorm=max_grad_norm)
    checkpoint = keras.callbacks.ModelCheckpoint(weights_path, monitor="val_loss", save_best_only=True, save_weights_only=True)
    earlystopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    model.compile(optimizer=optimizer, loss=loss)
    results = model.fit(train_windows, train_windows, batch_size=batch_size, validation_data=(val_windows, val_windows), epochs=epochs, shuffle=True, callbacks=[checkpoint, earlystopping], verbose=1)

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




if __name__=="__main__":
    print(f"Is CUDA available: {torch.cuda.is_available()}")

    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"
    MODEL_DIR = os.path.join(OUTPUT_DIR, "autoencoder")
    MODEL_NAME = "lstm_autoencoder"
    WEIGHTS_NAME = "lstm_autoencoder"
    RECONSTRUCTION_DIR = os.path.join(OUTPUT_DIR, "reconstruction")

    # Dataset parameters.
    FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
                ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
    ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
    DIGITAL_SENSORS = ("COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses")
    ALL_FEATURES = ANALOG_SENSORS + DIGITAL_SENSORS
    N_FEATURES = len(ANALOG_SENSORS) + len(DIGITAL_SENSORS)

    # Dataset preparation.
    COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
    TRAIN_END = "2020-03-01"
    VAL_END = "2020-04-15"
    VAL2_END = "2020-06-01"
    MAX_GAP = 60 # In seconds, defaults to 60 seconds.
    WINDOW_SIZE = 180 # In rows, which is roughly 30 minutes.
    STRIDE = 6 # In rows.
    GAP_DATASETS = "1D" # Time left out after every split point.

    # Model parameters.
    HIDDEN_UNITS = 256 # Number of hidden units in the LSTM layers.
    LATENT_UNITS = 64 # Number of units of the latent vector.
    EPOCHS = 50
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001

    # Analysis parameters.
    DURATION = 48 # In windows -> 48 windows is roughly 24 hours.
    DURATION_FAIL1 = 48
    DURATION_FAIL2 = 36
    DURATION_FAIL3 = 120
    DURATION_FAIL4 = 24

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load and clip the data.
    df = utils.load_data(PATH)
    df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 
    
    # Split the data into train, validation, second validation and test sets.
    train, val, val2, test = utils.split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=FAILURES, gap=GAP_DATASETS)
    print(f"Train: {len(train)} rows, Val: {len(val)} rows, Val2: {len(val2)} rows, Test: {len(test)} rows.")
    utils.plot_splits((train, val, val2, test), failures=FAILURES, save_path=os.path.join(OUTPUT_DIR, "splits.png"))

    # Scale the data.
    train, val, val2, test, scaler = utils.scale_data(train, val, test, columns=ANALOG_SENSORS, val2=val2)

    # Create individual dataloaders.
    train_data, train_start_times, train_skipped, train_n_windows = utils.autoencoder_dataloader(train, window_size=WINDOW_SIZE, stride=STRIDE, max_gap=MAX_GAP)
    val_data, val_start_times, val_skipped, val_n_windows = utils.autoencoder_dataloader(val, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    val2_data, val2_start_times, val2_skipped, val2_n_windows = utils.autoencoder_dataloader(val2, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    test_data, test_start_times, test_skipped, test_n_windows = utils.autoencoder_dataloader(test, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    
    for name, n_windows, skipped in zip(("Train", "Val", "Val2", "Test"), (train_n_windows, val_n_windows, val2_n_windows, test_n_windows), 
                                        (train_skipped, val_skipped, val2_skipped, test_skipped)):
        print(f"{name}: {n_windows} windows, {skipped[0]} pieces skipped ({skipped[1]:.2f}% of its rows)")

    # Build the model.
    model = build_lstm_autoencoder(hidden_size=HIDDEN_UNITS, latent_size=LATENT_UNITS, window_size=WINDOW_SIZE, n_features=N_FEATURES)
    model.summary()

    # Train the model.
    model, history = train_model(model, train_data, val_data, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, save_dir=MODEL_DIR, weights_name=WEIGHTS_NAME)

    # Save the model.
    save_model(model, save_dir=MODEL_DIR, file_name=MODEL_NAME, weights_name=WEIGHTS_NAME)

    # Load the model.
    # model = load_weights(MODEL_DIR, WEIGHTS_NAME, model)
    # model = load_model(MODEL_DIR, MODEL_NAME)

    # Inference.
    reconstruction = model.predict(val2_data, batch_size=BATCH_SIZE, verbose=1)

    # Plot window(s). 
    # Normal operation.
    position_start = utils.find_windows(val2_start_times, time="2020-05-16 00:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION
    utils.plot_windows([np.concat(reconstruction[position_start:position_end]), np.concat(val2_data[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, title="Normal Operation: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "normal_pred_true.png"))
    # Abnormal operation.
    position_start = utils.find_windows(val2_start_times, time=FAILURES[0][0], window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION_FAIL1
    utils.plot_windows([np.concat(reconstruction[position_start:position_end]), np.concat(val2_data[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, title="Failure 1: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "failure_1_pred_true.png"))
    position_start = utils.find_windows(val2_start_times, time="2020-05-29 18:00", window_size=WINDOW_SIZE, timestamps=val2["timestamp"])[0]
    position_end = position_start + DURATION_FAIL2
    utils.plot_windows([np.concat(reconstruction[position_start:position_end]), np.concat(val2_data[position_start:position_end])], 
                        labels=["Prediction", "Truth"], all_features=ALL_FEATURES, title="Failure 2: Prediction vs. Truth", 
                        save_path=os.path.join(RECONSTRUCTION_DIR, "failure_2_pred_true.png"))

    # Loss analysis.
    mae = utils.compute_mae(reconstruction, val2_data)
    utils.plot_mae(mae, all_features=ALL_FEATURES, start_times=val2_start_times, failures=FAILURES, title="MAE per window", save_path=os.path.join(RECONSTRUCTION_DIR, "mae.png"))
    val_mae = utils.compute_mae(model.predict(val_data, batch_size=BATCH_SIZE), val_data)
    distance = utils.compute_mahalanobis(val_mae, mae)
    distance = distance[:, np.newaxis]
    utils.plot_mae(distance, all_features=["Mahalanobis"], start_times=val2_start_times, failures=FAILURES, title="Mahalanobis Distance per window", ylabel="Mahalanobis Distance", 
                   save_path=os.path.join(RECONSTRUCTION_DIR, "mahalanobis_distance.png"))

    exit()