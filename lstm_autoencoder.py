import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import keras
from keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
import numpy as np
import pandas as pd
import torch
import utils



def lstm_autoencoder(hidden_size: int, latent_size: int, window_size: int, n_features: int) -> keras.Model:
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
                save_dir: str, max_grad_norm: float=1.0) -> tuple[keras.Model, pd.DataFrame]:
    """
    Train the model.

    Arguments
    ---------
    model: keras.Model
        The autoencoder.
    train_windows: numpy ndarray
        Training windows from utils.
    val_windows: numpy ndarray
        Validation windows from utils.
    epochs: int
        Number of passes over the training data.
    batch_size: int
        Number of windows per batch.
    learning_rate: float
        Learning rate of the optimizer.
    save_dir: str
        Folder for the best weights, saved as lstm_autoencoder.weights.h5.
    max_grad_norm: float, optional
        Largest allowed norm of the gradients.
        Defaults to 1.0.

    Returns
    -------
    model: keras.Model
        The same model, trained in place, with the best weights loaded.
    history: pandas DataFrame
        Training loss and validation loss of every epoch.
    """
    os.makedirs(save_dir, exist_ok=True)
    weights_path = os.path.join(save_dir, "lstm_autoencoder.weights.h5")  # Keras requires the .weights.h5 ending

    loss = keras.losses.MeanSquaredError()
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, global_clipnorm=max_grad_norm)
    checkpoint = keras.callbacks.ModelCheckpoint(weights_path, monitor="val_loss", save_best_only=True, save_weights_only=True)

    model.compile(optimizer=optimizer, loss=loss)
    results = model.fit(train_windows, train_windows, batch_size=batch_size, validation_data=(val_windows, val_windows), epochs=epochs, shuffle=True, callbacks=[checkpoint], verbose=1)

    model.load_weights(weights_path)

    history = pd.DataFrame(results.history)
    history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")

    return model, history




if __name__=="__main__":
    print(torch.cuda.is_available())

    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"
    MODEL_DIR = os.path.join(OUTPUT_DIR, "autoencoder")

    FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
                ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
    ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
    DIGITAL_SENSORS = ("COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses")
    N_FEATURES = len(ANALOG_SENSORS) + len(DIGITAL_SENSORS)

    # Preparing datasets.
    COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
    TRAIN_END = "2020-03-01"
    VAL_END = "2020-04-15"
    VAL2_END = "2020-06-01"
    MAX_GAP = 60 # In seconds, defaults to 60 seconds.
    WINDOW_SIZE = 180 # In rows, which equals 30 minutes.
    STRIDE = 6 # In rows.

    # Model parameters.
    HIDDEN_UNITS = 256 # Number of hidden units in the LSTM layers.
    LATENT_UNITS = 64 # Number of units of the latent vector.
    EPOCHS = 30
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load and clip the data.
    df = utils.load_data(PATH)
    df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 
    
    # Split the data into train, validation, second validation and test sets.
    train, val, val2, test = utils.split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=FAILURES)
    print(f"Train: {len(train)} rows, Val: {len(val)} rows, Val2: {len(val2)} rows, Test: {len(test)} rows.")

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
    model = lstm_autoencoder(hidden_size=HIDDEN_UNITS, latent_size=LATENT_UNITS, window_size=WINDOW_SIZE, n_features=N_FEATURES)
    model.summary()

    # Train the model.
    model, history = train_model(model, train_data, val_data, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, save_dir=MODEL_DIR)
    
    print(history)
    exit()
