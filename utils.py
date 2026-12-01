import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.preprocessing import MinMaxScaler



def load_data(path: str) -> pd.DataFrame:
    """
    Load the MetroPT-3 dataset.

    The index column is dropped and the timestamp column is parsed as datetime.

    Arguments
    ---------
    path: str
        Path to the CSV file.

    Returns
    -------
    df: pandas DataFrame
        The loaded dataset. 
    """
    df = pd.read_csv(path)
    df = df.drop(columns=df.columns[0])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def clip_columns(df: pd.DataFrame, columns: tuple[str, ...], upper: float=None, lower: float=None) -> pd.DataFrame:
    """
    Clip columns so that no value is below a lower bound or above an upper bound.

    Arguments
    ---------
    df: pandas DataFrame
        The input dataset.
    columns: tuple[str, ...]
        Columns to clip.
    upper: float, optional
        Upper bound. 
        Defaults to None.
    lower: float, optional
        Lower bound.
        Defaults to None.

    Returns
    -------
    df: pandas DataFrame
        The dataset with the columns clipped.
    """
    df = df.copy()
    df[list(columns)] = df[list(columns)].clip(upper=upper, lower=lower)

    return df


def find_gaps(df: pd.DataFrame, train_end: str, val_end: str, max_gap: float=60, csv_path: str | None=None, png_path: str | None=None,
              failures: tuple[tuple[str, str], ...]=(("2020-04-18 00:00", "2020-04-18 23:59"),
                                                     ("2020-05-29 23:30", "2020-05-30 06:00"),
                                                     ("2020-06-05 10:00", "2020-06-07 14:30"),
                                                     ("2020-07-15 14:30", "2020-07-15 19:00")),
              val2_end: str | None=None) -> pd.DataFrame:
    """
    Find the gaps in the recording.

    A gap is a step between two consecutive rows that is longer than a certain period in seconds (the logger was off).
    The gaps can be saved as a CSV file and plotted in a figure (meant for the whole dataset):

        top: recording coverage, blue = data, white = gap, red = reported air leak
        bottom: one stem per gap at its start time, as high as the gap is long in hours (log scale)

    The figure also marks where split_data splits the data into train, validation, (second validation) and test.

    Arguments
    ---------
    df: pandas DataFrame
        The input dataset.
    train_end: str
        First timestamp that is not part of the training set, for the figure.
    val_end: str
        Timestamp that separates the validation set from the rest (second validation or test set), for the figure.
    max_gap: float, optional
        Longest step in seconds that is not considered as a gap.
        Defaults to 60.
    csv_path: str, optional
        File to save the gaps to, with an extra column hours. Its folder is created if it does not exist.
        Defaults to None.
    png_path: str, optional
        File to save the figure to, its folder is created if it does not exist. Defaults to no figure.
        Defaults to None.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each failure.
        Defaults to four reported failures.
    val2_end: str, optional
        Timestamp that separates the second validation and test sets.
        Defaults to None.

    Returns
    -------
    gaps: pandas DataFrame
        One row per gap with the columns gap_start, gap_end and length.
    """
    step = df["timestamp"].diff()
    is_gap = step>pd.Timedelta(seconds=max_gap)
    gaps = pd.DataFrame({"gap_start": df["timestamp"].shift(1)[is_gap], "gap_end": df["timestamp"][is_gap], "length": step[is_gap]}).reset_index(drop=True)
    hours = gaps["length"].dt.total_seconds()/3600

    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        gaps.assign(hours=hours).to_csv(csv_path, index=False)

    if png_path is not None:
        start, end = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
        # Name, start and end of every set; a set starts at its first row and ends where the next set starts
        names = ("train", "val", "test") if val2_end is None else ("train", "val", "val2", "test")
        bounds = [start] + [split["timestamp"].iloc[0] for split in split_data(df, train_end, val_end, failures, val2_end)[1:]] + [end]
        splits = tuple(zip(names, bounds[:-1], bounds[1:]))

        fig, (top, bottom) = plt.subplots(2, 1, figsize=(16, 8), sharex=True, height_ratios=(1, 2.4), layout="constrained")

        # Top: blue where there is data, white where there is a gap
        top.axhspan(0, 1, color="#4c78a8", lw=0)

        for gap_start, gap_end in zip(gaps["gap_start"], gaps["gap_end"]):
            top.axvspan(gap_start, gap_end, color="white", lw=0)

        top.set_yticks([])
        top.set_ylim(0, 1)
        top.set_title("Recording coverage")

        # Bottom: one stem per gap, as high as the gap is long
        bottom.vlines(gaps["gap_start"], max_gap/3600, hours, color="#4c78a8", lw=1)
        bottom.scatter(gaps["gap_start"], hours, s=12, color="#4c78a8", zorder=3)
        bottom.set_yscale("log")
        bottom.set_ylim(max_gap/3600, 2*hours.max())
        bottom.set_ylabel("Gap length [hours, log scale]")
        bottom.grid(True, which="both", alpha=0.3)
        bottom.set_title(f"All {len(gaps)} gaps longer than {max_gap:g} s, by start time and length")

        # Reported air leaks in red, the starts of the validation and test sets as dashed lines
        for failure_start, failure_end in failures:
            top.axvspan(pd.Timestamp(failure_start), pd.Timestamp(failure_end), color="#d62728", alpha=0.85, lw=0)
            bottom.axvspan(pd.Timestamp(failure_start), pd.Timestamp(failure_end), color="#d62728", alpha=0.25, lw=0)

        for name, split_start, split_end in splits:
            if split_start!=start:
                top.axvline(split_start, color="black", ls="--", lw=1)
                bottom.axvline(split_start, color="black", ls="--", lw=1)

            bottom.text(split_start + (split_end - split_start)/2, 1.4*hours.max(), name, ha="center", va="top", fontsize=12, weight="bold")

        bottom.set_xlim(start, end)
        bottom.xaxis.set_major_formatter(mdates.ConciseDateFormatter(bottom.xaxis.get_major_locator()))

        # One legend for both plots, above them
        handles = [Patch(color="#4c78a8", label="Data"),
                   Patch(facecolor="white", edgecolor="grey", label=f"Gap longer than {max_gap:g} s"),
                   Line2D([], [], color="#4c78a8", marker="o", markersize=4, lw=1, label="Gap length"),
                   Patch(color="#d62728", alpha=0.85, label="Reported air leak"),
                   Line2D([], [], color="black", ls="--", lw=1, label="Splits")]
        fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False)

        os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
        fig.savefig(png_path, dpi=130)

    return gaps


def plot_signals(df: pd.DataFrame, start: str, end: str, max_gap: float=60, save_path: str | None=None) -> plt.Figure:
    """
    Plot every signal between two times, each signal in its own plot of one figure.

    Arguments
    ---------
    df: pandas DataFrame
        The input dataset.
    start: str
        First time to plot, e.g. "2020-04-18 00:00".
    end: str
        Time to plot up to (not included).
    max_gap: float, optional
        Longest step in seconds that is not considered as a gap.
        Defaults to 60.
    save_path: str, optional
        File to save the figure to, its folder is created if it does not exist.
        Defaults to None.

    Returns
    -------
    fig: matplotlib Figure
        The figure with one plot per signal.
    """
    data = df[(df["timestamp"]>=start) & (df["timestamp"]<end)]

    if data.empty:
        raise ValueError(f"No data from {start} to {end}")

    # An empty row 1 s before the end of every gap breaks the lines there
    gap_rows = data.loc[data["timestamp"].diff()>pd.Timedelta(seconds=max_gap), ["timestamp"]] - pd.Timedelta(seconds=1)
    data = pd.concat([data, gap_rows]).sort_values("timestamp")
    signals = data.columns.drop("timestamp")

    fig, axes = plt.subplots(len(signals), 1, figsize=(16, 1.2*len(signals)), sharex=True, layout="constrained")

    for ax, signal in zip(axes, signals):
        ax.plot(data["timestamp"], data[signal], linewidth=0.6)
        ax.set_ylabel(signal, rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.3)

    # The time axis covers the whole requested range, also where there is no data
    axes[-1].set_xlim(pd.Timestamp(start), pd.Timestamp(end))
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
    axes[-1].set_xlabel("Time")
    fig.suptitle(f"All signals from {start} to {end}")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig


def split_data(df: pd.DataFrame, train_end: str, val_end: str,
               failures: tuple[tuple[str, str], ...]=(("2020-04-18 00:00", "2020-04-18 23:59"),
                                                      ("2020-05-29 23:30", "2020-05-30 06:00"),
                                                      ("2020-06-05 10:00", "2020-06-07 14:30"),
                                                      ("2020-07-15 14:30", "2020-07-15 19:00")),
               val2_end: str | None=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset chronologically into train, validation, (second validation) and test sets.

    Arguments
    ---------
    df: pandas DataFrame
        The input dataset.
    train_end: str
        First timestamp that is not part of the training set.
    val_end: str
        Timestamp that separates the validation set from the rest (second validation or test set).
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each failure.
        Defaults to four reported failures.
    val2_end: str, optional
        Timestamp that separates the second validation and test sets.
        Defaults to None.

    Returns
    -------
    train: pandas DataFrame
        The training set.
    val: pandas DataFrame
        The validation set.
    val2: pandas DataFrame
        The second validation set.
    test: pandas DataFrame
        The test set.
    """
    train = df[df["timestamp"]<train_end]

    for start, end in failures:
        if train["timestamp"].between(start, end).any():
            raise ValueError(f"The training data contains the failure {start} -> {end}")

    rest = df[df["timestamp"]>=train_end]
    val = rest[rest["timestamp"]<val_end]
    test = rest[rest["timestamp"]>=val_end]

    if val2_end is None:
        return train, val, test

    val2 = test[test["timestamp"]<val2_end]
    test = test[test["timestamp"]>=val2_end]

    return train, val, val2, test


def scale_data(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, columns: tuple[str, ...],
               val2: pd.DataFrame | None=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Normalize the selected sensor values for the training set to [0, 1].

    Arguments
    ---------
    train: pandas DataFrame
        The training set, used to fit the scaler.
    val: pandas DataFrame
        The validation set.
    test: pandas DataFrame
        The test set.
    columns: tuple[str, ...]
        Columns to scale.
    val2: pandas DataFrame, optional
        The second validation set.
        Defaults to None.

    Returns
    -------
    train: pandas DataFrame
        The scaled training set.
    val: pandas DataFrame
        The scaled validation set.
    val2: pandas DataFrame
        The scaled second validation set.
    test: pandas DataFrame
        The scaled test set.
    scaler: sklearn MinMaxScaler
        The fitted scaler.
    """
    columns = list(columns)
    scaler = MinMaxScaler().fit(train[columns])
    splits = (train, val, test) if val2 is None else (train, val, val2, test)
    scaled = []

    for split in splits:
        split = split.copy()
        split[columns] = scaler.transform(split[columns])
        scaled.append(split)

    return *scaled, scaler


def autoencoder_dataloader(df: pd.DataFrame, window_size: int, stride: int | None=None, max_gap: float=60) -> tuple[np.ndarray, pd.Series, tuple[int, float], int]:
    """
    Cut the given dataset into small windows.

    Assume that the dataset is sorted chronologically.

    Arguments
    ---------
    df: pandas DataFrame
        The input dataset.
    window_size: int
        Number of rows per window.
    stride: int, optional
        Rows between the starts of two windows. 
        Defaults to None, which equals window_size.
    max_gap: float, default 60
        Longest step in seconds that is not considered as a gap.
        Defaults to 60.

    Returns
    -------
    windows: numpy ndarray
        All windows, shape (n_windows, window_size, features).
    start_times: pandas Series
        Start time of each window, in the same order as the windows.
    skipped: tuple[int, float]
        Number of continuous pieces skipped because they are shorter than window_size,
        and the percentage of the rows of df that lie in them.
    n_windows: int
        Number of windows generated.
    """
    stride = stride or window_size

    # Example: Gaps between the 3rd and the 4th row (index: 2 and 3), and the 7th and the 8th row (index 6 and 7). Assumes index starts at 0.
    # -> is_gap: [F F F T F F F T F]
    # -> piece_numbers: [0 0 0 1 1 1 1 2 2]
    is_gap = df["timestamp"].diff()>pd.Timedelta(seconds=max_gap) # Returns True for the first row after every gap, False otherwise.
    piece_numbers = is_gap.cumsum() # Group all the rows; each True starts a new group.

    windows, start_times = [], []
    skipped_pieces, skipped_rows = 0, 0

    # Groups all the rows according to the assigned number.
    # The same number means the rows are in the same continuous piece and there are no gaps in between.
    for _, piece in df.groupby(piece_numbers):
        if len(piece)<window_size: # If the grouped piece does not contain enough rows, it is skipped.
            skipped_pieces += 1
            skipped_rows += len(piece)
            continue

        values = piece.drop(columns="timestamp").to_numpy(dtype=np.float32) # Shape: (n_rows, features)
        times = piece["timestamp"] # Shape: (n_rows,)

        # The first window starts at the first row, the next one stride rows later, and so on, as long as a whole window still fits into the piece. 
        # The rows left over at the end are discarded.
        for first in range(0, len(piece) - window_size + 1, stride):
            windows.append(values[first:first + window_size]) # Shape: (window_size, features)
            start_times.append(times.iloc[first])

    if not windows:
        raise ValueError(f"No continuous piece has {window_size} rows.")

    windows = np.stack(windows) # Shape: (n_windows, window_size, features)
    start_times = pd.Series(start_times)

    skipped = (skipped_pieces, 100*skipped_rows/len(df))
    n_windows = len(windows)

    return windows, start_times, skipped, n_windows




if __name__=="__main__":
    """This section is mainly for testing purposes."""
    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"

    FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
                ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
    ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
    DIGITAL_SENSORS = ("COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses")

    COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
    TRAIN_END = "2020-03-01"
    VAL_END = "2020-04-15"
    VAL2_END = "2020-06-01"
    MAX_GAP = 60 # In seconds, defaults to 60 seconds.
    WINDOW_SIZE = 180 # In rows, which equals 30 minutes.
    STRIDE = 6 # In rows.

    # Load and clip the data.
    df = load_data(PATH)
    df = clip_columns(df, COLS_TO_CLIP, lower=0) 

    # Find the gaps.
    gaps = find_gaps(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, max_gap=MAX_GAP, csv_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.csv"),
                     png_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.png"), failures=FAILURES)
    print(f"Find {len(gaps)} gaps longer than {MAX_GAP}s.")

    # Plot the signals between two timestamps. Example includes a roughly 8 hours gap.
    plot_signals(df, start="2020-02-23 18:00:00", end="2020-02-24 12:00:00", max_gap=MAX_GAP, save_path=os.path.join(OUTPUT_DIR, "gaps", "signals.png"))
    
    # Split the data into train, validation, second validation and test sets.
    train, val, val2, test = split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=FAILURES)
    print(f"Train: {len(train)} rows, Val: {len(val)} rows, Val2: {len(val2)} rows, Test: {len(test)} rows.")

    # Scale the data.
    train, val, val2, test, scaler = scale_data(train, val, test, columns=ANALOG_SENSORS, val2=val2)

    # Create individual dataloaders.
    train_data, train_start_times, train_skipped, train_n_windows = autoencoder_dataloader(train, window_size=WINDOW_SIZE, stride=STRIDE, max_gap=MAX_GAP)
    val_data, val_start_times, val_skipped, val_n_windows = autoencoder_dataloader(val, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    val2_data, val2_start_times, val2_skipped, val2_n_windows = autoencoder_dataloader(val2, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    test_data, test_start_times, test_skipped, test_n_windows = autoencoder_dataloader(test, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, max_gap=MAX_GAP)
    for name, n_windows, skipped in zip(("Train", "Val", "Val2", "Test"), (train_n_windows, val_n_windows, val2_n_windows, test_n_windows), 
                                        (train_skipped, val_skipped, val2_skipped, test_skipped)):
        print(f"{name}: {n_windows} windows, {skipped[0]} pieces skipped ({skipped[1]:.2f}% of its rows)")