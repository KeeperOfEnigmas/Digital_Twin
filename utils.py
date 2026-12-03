import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from sklearn.preprocessing import MinMaxScaler
from sklearn.covariance import LedoitWolf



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
    df: pandas.DataFrame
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
    df: pandas.DataFrame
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
    df: pandas.DataFrame
        The dataset with the columns clipped.
    """
    df = df.copy()
    df[list(columns)] = df[list(columns)].clip(upper=upper, lower=lower)

    return df


def split_data(df: pd.DataFrame, train_end: str, val_end: str,
               failures: tuple[tuple[str, str], ...]=(("2020-04-18 00:00", "2020-04-18 23:59"),
                                                      ("2020-05-29 23:30", "2020-05-30 06:00"),
                                                      ("2020-06-05 10:00", "2020-06-07 14:30"),
                                                      ("2020-07-15 14:30", "2020-07-15 19:00")),
               val2_end: str | None=None, gap: str | pd.Timedelta | float=0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset chronologically into train, validation, (second validation) and test sets.

    The rows within gap after each split point are left out, so that two neighbouring sets are at least gap apart:

        train: timestamp < train_end
        val:   train_end + gap <= timestamp < val_end
        val2:  val_end + gap <= timestamp < val2_end
        test:  val2_end + gap <= timestamp    (val_end + gap <= timestamp without val2_end)

    Arguments
    ---------
    df: pandas.DataFrame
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
    gap: str, pandas.Timedelta or float, optional
        Time left out after every split point, in days (D), hours (h), minutes (min) or seconds (s)
        Defaults to 0, which leaves nothing out.

    Returns
    -------
    train: pandas.DataFrame
        The training set.
    val: pandas.DataFrame
        The validation set.
    val2: pandas.DataFrame
        The second validation set.
    test: pandas.DataFrame
        The test set.
    """
    gap_length = pd.Timedelta(gap) # A number is in seconds, pd.Timedelta(5) alone would be 5 ns

    if gap_length<pd.Timedelta(0):
        raise ValueError(f"gap must not be negative, got {gap!r}")

    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    train = df[df["timestamp"]<train_end]

    for start, end in failures:
        if train["timestamp"].between(start, end).any():
            raise ValueError(f"The training data contains the failure {start} -> {end}.")

    rest = df[df["timestamp"]>=train_end + gap_length]
    val = rest[rest["timestamp"]<val_end]
    test = rest[rest["timestamp"]>=val_end + gap_length]

    if val2_end is None:
        return train, val, test

    val2_end = pd.Timestamp(val2_end)
    val2 = test[test["timestamp"]<val2_end]
    test = test[test["timestamp"]>=val2_end + gap_length]

    return train, val, val2, test


def scale_data(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, columns: tuple[str, ...],
               val2: pd.DataFrame | None=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Normalize the selected sensor values for the training set to [0, 1].

    Arguments
    ---------
    train: pandas.DataFrame
        The training set, used to fit the scaler.
    val: pandas.DataFrame
        The validation set.
    test: pandas.DataFrame
        The test set.
    columns: tuple[str, ...]
        Columns to scale.
    val2: pandas.DataFrame, optional
        The second validation set.
        Defaults to None.

    Returns
    -------
    train: pandas.DataFrame
        The scaled training set.
    val: pandas.DataFrame
        The scaled validation set.
    val2: pandas.DataFrame
        The scaled second validation set.
    test: pandas.DataFrame
        The scaled test set.
    scaler: sklearn.preprocessing.MinMaxScaler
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
    df: pandas.DataFrame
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
    windows: numpy.ndarray
        All windows, shape (n_windows, window_size, features).
    start_times: pandas.Series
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


def compute_mae(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """
    Mean absolute error of every feature in every window, averaged over the rows of the window.

    Arguments
    ---------
    prediction: numpy.ndarray
        Windows reconstructed by the model, shape (n_windows, window_size, n_features).
    truth: numpy.ndarray
        The original windows, same shape as prediction.

    Returns
    -------
    mae: numpy.ndarray
        Mean absolute error, shape (n_windows, n_features).
    """
    diff = prediction - truth
    mae = np.abs(diff).mean(axis=1)

    return mae


def compute_mahalanobis(reference: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """
    Mahalanobis distance of every window's errors from the errors of normal operation.

    The mean and covariance are estimated from reference with the Ledoit-Wolf shrinkage, which keeps the covariance
    invertible when some features barely change (e.g. digital sensors).

    Arguments
    ---------
    reference: numpy.ndarray
        Errors of windows from normal operation, e.g. compute_mae of the validation set, shape (n_reference, n_features).
        Should not be the training set, the model has learned it so its errors are too small.
    errors: numpy.ndarray
        Errors of the windows to score, e.g. compute_mae of the test set, shape (n_windows, n_features).

    Returns
    -------
    distance: numpy.ndarray
        Mahalanobis distance of every window, shape (n_windows,).
    """
    estimator = LedoitWolf().fit(reference) # Mean (location_) and covariance (covariance_) of normal operation
    distance = np.sqrt(estimator.mahalanobis(errors)) # mahalanobis returns the squared distance

    return distance


def find_windows(start_times: pd.Series, time: str | pd.Timestamp, window_size: int | None=None, timestamps: pd.Series | None=None) -> np.ndarray:
    """
    Find the positions of the windows that start at, or contain, a given time.

    Arguments
    ---------
    start_times: pandas.Series
        Start time of each window, from autoencoder_dataloader.
    time: str or pandas.Timestamp
        The time to search for.
    window_size: int, optional
        Number of rows per window.
        A window then matches if the time of its first row <= time <= the time of its last row.
        Defaults to None, which finds only the windows that start exactly at time.
    timestamps: pandas.Series, optional
        Timestamp column of the dataset the windows were cut from.
        Defaults to None.

    Returns
    -------
    positions: numpy.ndarray
        Positions of the matching windows, in increasing order. Empty if no window matches.
    """
    time = pd.Timestamp(time)
    start_times = pd.Series(start_times).reset_index(drop=True)

    if window_size is None:
        matches = start_times==time
    else:
        if timestamps is None:
            raise ValueError("timestamps is needed with window_size, e.g. timestamps=val['timestamp']")

        timestamps = pd.Series(timestamps).reset_index(drop=True)
        first_rows = timestamps.searchsorted(start_times)
        last_rows = first_rows + window_size - 1

        if (last_rows>=len(timestamps)).any() or not (timestamps.iloc[np.minimum(first_rows, len(timestamps) - 1)].to_numpy()==start_times.to_numpy()).all():
            raise ValueError("start_times do not belong to these timestamps, or window_size is too large")

        end_times = pd.Series(timestamps.iloc[last_rows].to_numpy())
        matches = (start_times<=time) & (time<=end_times)

    return np.flatnonzero(matches.to_numpy())


def _select_features(data: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None,
                     name: str) -> tuple[np.ndarray, list[str], list[int]]:
    """Check the data and the feature names, and return the data as shape (n, rows, features), the features to plot and their columns."""
    data = np.asarray(data)

    if data.ndim==2: # One series -> (1, rows, features)
        data = data[np.newaxis]

    if data.ndim!=3 or 0 in data.shape[:2]:
        raise ValueError(f"Expected {name} of shape (rows, features), or several of shape (n, rows, features), got shape {data.shape}")

    if len(all_features)!=data.shape[2]:
        raise ValueError(f"all_features has {len(all_features)} names for the {data.shape[2]} features in {name}")

    all_features = list(all_features) # A list, so .index below also works for e.g. a pandas Index
    features = all_features if features is None else list(features) # No features chosen: plot every feature

    if len(features)==0:
        raise ValueError("No features to plot, give at least one")

    unknown = [feature for feature in features if feature not in all_features]

    if unknown:
        raise ValueError(f"Unknown features {unknown}, choose from {all_features}")

    return data, features, [all_features.index(feature) for feature in features]


def _finish_figure(fig: plt.Figure, handles: list, save_path: str | None) -> plt.Figure:
    """Add the legend below the plots if there are handles, save the figure if there is a path, and return it."""
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 5), frameon=False) # Below the plots, the title is on top

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig


def plot_windows(windows: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None=None,
                 labels: pd.Series | str| None=None, title: str=None, save_path: str | None=None) -> plt.Figure:
    """
    Plot the chosen features of one or more windows.

    Arguments
    ---------
    windows: numpy.ndarray
        One window of shape (window_size, features), or several of shape (n_windows, window_size, features).
    all_features: tuple[str, ...] or list[str]
        Names of all the features in the windows, in the order of their columns.
    features: tuple[str, ...] or list[str], optional
        Names of the features to plot.
        Defaults to None, which plots every feature.
    labels: pandas.Series, optional
        Labels for each window, used in the legend.
        Defaults to None, which names the windows Window 0, Window 1, ...
    title: str, optional
        Title of the figure.
        Defaults to None.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with one plot per feature.
    """
    windows, features, columns = _select_features(windows, all_features, features, "windows")
    n_windows, window_size, _ = windows.shape

    if labels is not None and len(labels)!=n_windows:
        raise ValueError(f"Got {len(labels)} labels for {n_windows} windows")

    labels = [f"Window {i}" for i in range(n_windows)] if labels is None else [str(label) for label in labels]

    fig, axes = plt.subplots(len(features), 1, figsize=(16, max(1.2*len(features), 3)), sharex=True, layout="constrained", squeeze=False)
    axes = axes[:, 0]

    for ax, feature, column in zip(axes, features, columns):
        for window, label in zip(windows, labels):
            ax.plot(np.arange(window_size), window[:, column], linewidth=0.8, label=label)

        ax.set_ylabel(feature, rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlim(0, window_size - 1)
    axes[-1].set_xlabel("Row in the window")

    if title is None:
        what = "All features" if set(features)==set(all_features) else "Selected features"
        title = f"{what} of {n_windows} windows, overlapped" if n_windows>1 else f"{what} of {labels[0]}" # Window 0 if no labels are given

    fig.suptitle(title)

    return _finish_figure(fig, axes[0].get_lines() if 1<n_windows<=10 else [], save_path)


def plot_mae(mae: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None=None,
             start_times: pd.Series | None=None, failures: tuple[tuple[str, str], ...] | None=None, labels: list[str] | None=None,
             title: str | None=None, ylabel: str="MAE", save_path: str | None=None) -> plt.Figure:
    """
    Plot the mean absolute error (MAE) of the chosen features, one value per window.

    The MAE of every window and feature comes from the reconstruction of the autoencoder:

        mae = numpy.abs(reconstruction - windows).mean(axis=1)    shape (n_windows, features)

    Arguments
    ---------
    mae: numpy.ndarray
        MAE of every window and feature, shape (n_windows, features),
        or several of them over the same windows to overlap, shape (n_series, n_windows, features).
    all_features: tuple[str, ...] or list[str]
        Names of all the features in mae, in the order of their columns.
    features: tuple[str, ...] or list[str], optional
        Names of the features to plot.
        Defaults to None, which plots every feature.
    start_times: pandas.Series, optional
        Start time of each window, used for the x axis. The lines break where the recording has a gap.
        Defaults to None, which uses the position of each window.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each reported failure, shaded in light red behind the lines. Needs start_times.
        Defaults to None, which marks no failures.
    labels: list[str], optional
        Label of each MAE series, used in the legend.
        Defaults to None, which names them MAE 0, MAE 1, ...
    title: str, optional
        Title of the figure.
        Defaults to None, which describes what is plotted.
    ylabel: str, optional
        Name of the plotted values, used as the y axis label and in the default title, e.g. "Mahalanobis distance".
        Defaults to "MAE".
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with one plot per feature.
    """
    mae, features, columns = _select_features(mae, all_features, features, "mae")
    n_series, n_windows, _ = mae.shape

    if labels is not None and len(labels)!=n_series:
        raise ValueError(f"Got {len(labels)} labels for {n_series} MAE series")

    if start_times is not None and len(start_times)!=n_windows:
        raise ValueError(f"Got {len(start_times)} start times for {n_windows} windows")

    if failures is not None and start_times is None:
        raise ValueError("failures need start_times, the x axis must be time to mark them")

    labels =[f"MAE {i}" for i in range(n_series)] if labels is None else [str(label) for label in labels]

    if start_times is None:
        x = np.arange(n_windows)
        breaks = np.array([], dtype=int)
    else:
        x = pd.to_datetime(pd.Series(start_times)).to_numpy()
        step = np.diff(x)/np.timedelta64(1, "s") # Seconds between the starts of two consecutive windows
        # Windows normally start a fixed step apart; a step more than twice as long as usual means a gap in the recording between them
        breaks = np.flatnonzero(step>2*np.median(step)) + 1 if n_windows>1 else np.array([], dtype=int)
        # An extra point 1 s before every window after a gap, with a NaN MAE below, breaks the lines there
        x = np.insert(x, breaks, x[breaks] - np.timedelta64(1, "s"))

    # Only the failures that overlap the plotted time range are marked
    shown_failures = []

    if failures is not None:
        first, last = pd.Timestamp(x[0]), pd.Timestamp(x[-1])
        shown_failures = [(pd.Timestamp(start), pd.Timestamp(end)) for start, end in failures if pd.Timestamp(start)<=last and pd.Timestamp(end)>=first]

    fig, axes = plt.subplots(len(features), 1, figsize=(16, max(1.2*len(features), 3)), sharex=True, layout="constrained", squeeze=False)
    axes = axes[:, 0]

    for ax, feature, column in zip(axes, features, columns):
        for series, label in zip(mae, labels):
            ax.plot(x, np.insert(series[:, column], breaks, np.nan), linewidth=0.8, label=label)

        for start, end in shown_failures: # Light and behind the lines (zorder 0), so the MAE stays visible
            ax.axvspan(start, end, color="#d62728", alpha=0.2, lw=0, zorder=0)

        ax.set_ylabel(feature, rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.3)

    if n_windows>1:
        axes[-1].set_xlim(x[0], x[-1])

    if start_times is None:
        axes[-1].set_xlabel("Window")
    else:
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
        axes[-1].set_xlabel("Start time of the window")

    fig.supylabel(ylabel)

    if title is None:
        what = "All features" if set(features)==set(all_features) else "Selected features"
        title = f"{what}: {ylabel} per window"

        if start_times is not None:
            title += f" from {pd.Timestamp(x[0]):%Y-%m-%d %H:%M} to {pd.Timestamp(x[-1]):%Y-%m-%d %H:%M}"

    fig.suptitle(title)

    handles = list(axes[0].get_lines()) if 1<n_series<=10 else []

    if shown_failures:
        handles.append(Patch(color="#d62728", alpha=0.2, lw=0, label="Reported failure"))

    return _finish_figure(fig, handles, save_path)


def plot_splits(splits: tuple[pd.DataFrame, ...], failures: tuple[tuple[str, str], ...] | None=None, save_path: str | None=None) -> plt.Figure:
    """
    Plot how split_data splits the data, one bar per set from its first to its last timestamp.

    Each bar shows the name of the set and its share of the rows in all the sets (rows left out by the gap are not counted).
    The space between two bars is the gap split_data leaves out. Gaps in the recording inside a set are not shown, find_gaps shows those.

    Arguments
    ---------
    splits: tuple[pandas.DataFrame, ...]
        The sets from split_data: train, val, test or train, val, val2, test.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each reported failure.
        Defaults to None, which marks no failures.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with one bar per set.
    """
    if len(splits) not in (3, 4):
        raise ValueError(f"Expected the 3 or 4 sets from split_data, got {len(splits)}")

    names = ("train", "val", "test") if len(splits)==3 else ("train", "val", "val2", "test")
    colors = {"train": "C0", "val": "C1", "val2": "C2", "test": "C4"} # No red, that is for the failures
    fig, ax = plt.subplots(figsize=(16, 1 + 0.6*len(splits)), layout="constrained")
    firsts, lasts = [], []
    total = sum(len(split) for split in splits)

    for y, (name, split) in enumerate(zip(names, splits)):
        if split.empty: # Nothing to draw
            continue

        first, last = split["timestamp"].iloc[0], split["timestamp"].iloc[-1]
        firsts.append(first)
        lasts.append(last)
        ax.barh(y, last - first, left=first, height=0.6, color=colors[name])
        ax.text(first + (last - first)/2, y, f"{name} ({100*len(split)/total:.1f}%)", ha="center", va="center", color="white", weight="bold")

    for start, end in failures or ():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#d62728", alpha=0.3, lw=0, zorder=0)

    ax.set_yticks([]) # The names are on the bars
    ax.set_ylim(len(splits) - 0.5, -0.5) # Train on top, test at the bottom
    ax.set_xlim(min(firsts), max(lasts))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_axisbelow(True) # Grid lines behind the bars
    ax.set_title("Data splits")

    return _finish_figure(fig, [Patch(color="#d62728", alpha=0.3, lw=0, label="Reported failure")] if failures else [], save_path)




if __name__=="__main__":
    """This section is mainly for testing purposes."""
    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"
    RECONSTRUCTION_DIR = "reconstruction"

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
    GAP_DATASETS = "1D"

    # Load and clip the data.
    df = load_data(PATH)
    df = clip_columns(df, COLS_TO_CLIP, lower=0) 
    
    # Split the data into train, validation, second validation and test sets.
    train, val, val2, test = split_data(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, failures=FAILURES, gap=GAP_DATASETS)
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

    # Plot window(s). 
    plot_windows(train_data[10005:10007], labels=[train_start_times[10005], train_start_times[10006]], all_features=ANALOG_SENSORS+DIGITAL_SENSORS, 
                 features=["TP2", "TP3", "Oil_level"], save_path=os.path.join(OUTPUT_DIR, RECONSTRUCTION_DIR, "testing_plot_windows.png"))