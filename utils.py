import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from sklearn.preprocessing import MinMaxScaler
from sklearn.covariance import LedoitWolf
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support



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
        Time left out after every split point, in days (D), hours (h), minutes (min) or seconds (s).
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
    gap_length = pd.Timedelta(seconds=gap) if pd.api.types.is_number(gap) else pd.Timedelta(gap)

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
    Scale the selected sensor values for the training set to [0, 1].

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


def inverse_scale_windows(windows: np.ndarray, scaler: MinMaxScaler, all_features: tuple[str, ...] | list[str]) -> np.ndarray:
    """
    Scale back the features to their original units.

    Arguments
    ---------
    windows: numpy.ndarray
        Scaled windows of shape (n_windows, window_size, features), or one window of shape (window_size, features).
    scaler: sklearn.preprocessing.MinMaxScaler
        The scaler from scale_data.
    all_features: tuple[str, ...] or list[str]
        Names of all the features in the windows, in the order of their columns.

    Returns
    -------
    windows: numpy.ndarray
        Windows in sensor units.
    """
    windows = np.array(windows, dtype=np.float64)
    all_features = list(all_features)

    if windows.shape[-1]!=len(all_features):
        raise ValueError(f"all_features has {len(all_features)} names, but the windows have {windows.shape[-1]} features")

    unknown = [name for name in scaler.feature_names_in_ if name not in all_features]

    if unknown:
        raise ValueError(f"The scaler was fitted on {unknown}, which are not in all_features")

    columns = [all_features.index(name) for name in scaler.feature_names_in_]
    shape = windows[..., columns].shape
    flat = windows[..., columns].reshape(-1, len(columns))
    windows[..., columns] = scaler.inverse_transform(flat).reshape(shape)

    return windows


def find_frozen(df: pd.DataFrame, columns: tuple[str, ...] | list[str], min_duration: str | pd.Timedelta | float="5min") -> pd.Series:
    """
    Find the rows where the recording froze.

    Rows that repeat the value of the previous rows for at least than `min_duration` are considered frozen. 
    Digital sensors may have the same value for extended amount of time, so usage of analog sensors is ideal.

    Assume that the dataset is sorted chronologically.

    Arguments
    ---------
    df: pandas.DataFrame
        The input dataset.
    columns: tuple[str, ...] or list[str]
        Columns used as criteria for searching for frozen periods.
    min_duration: str, pandas.Timedelta or float, optional
        Minimum duration of sensor values not changing for them to be considered as frozen.
        In days (D), hours (h), minutes (min) or seconds (s).
        Defaults to "5min".

    Returns
    -------
    frozen: pandas.Series
        `True` for frozen rows, `False` otherwise.
    """
    duration = pd.Timedelta(seconds=min_duration) if pd.api.types.is_number(min_duration) else pd.Timedelta(min_duration)

    if duration<=pd.Timedelta(0):
        raise ValueError(f"min_duration must be positive, got {min_duration!r}")

    columns = list(columns)
    repeats = (df[columns]==df[columns].shift()).all(axis=1)
    run_numbers = (repeats!=repeats.shift()).cumsum()
    times = df["timestamp"].groupby(run_numbers)
    run_duration = times.transform("max") - times.transform("min")
    frozen = repeats & (run_duration>=duration)

    return frozen


def autoencoder_dataloader(df: pd.DataFrame, window_size: int, stride: int | None=None, max_gap: float=60, gap_margin: str | pd.Timedelta | float=0, 
                           frozen_columns: tuple[str, ...] | list[str] | None=None, min_frozen: str | pd.Timedelta | float="5min") -> tuple[np.ndarray, pd.Series, tuple[int, float], int]:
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
    gap_margin: str, pandas.Timedelta or float, optional
        Time left out before and after every gap, in days (D), hours (h), minutes (min) or seconds (s).
        Defaults to 0.
    frozen_columns: tuple[str, ...] or list[str], optional
        Columns used as criteria for searching for frozen periods.
        Defaults to None.
    min_frozen: str, pandas.Timedelta or float, optional
        Minimum duration of sensor values not changing for them to be considered as frozen.
        In days (D), hours (h), minutes (min) or seconds (s).
        Defaults to "5min".

    Returns
    -------
    windows: numpy.ndarray
        All windows, shape (n_windows, window_size, features).
    start_times: pandas.Series
        Start time of each window, in the same order as the windows.
    skipped: tuple[int, float]
        Amount of continuous pieces and rows skipped due to window_size, gaps, frozen signals...
    n_windows: int
        Number of windows generated.
    """
    stride = stride or window_size
    margin = pd.Timedelta(seconds=gap_margin) if pd.api.types.is_number(gap_margin) else pd.Timedelta(gap_margin)

    if margin<pd.Timedelta(0):
        raise ValueError(f"gap_margin must not be negative, got {gap_margin!r}")

    # Example: Gaps between the 3rd and the 4th row (index: 2 and 3), and the 7th and the 8th row (index 6 and 7). Assumes index starts at 0.
    # -> is_gap: [F F F T F F F T F]
    # -> piece_numbers: [0 0 0 1 1 1 1 2 2]
    is_gap = df["timestamp"].diff()>pd.Timedelta(seconds=max_gap) # Returns True for the first row after every gap, False otherwise.
    n_rows = len(df)
    n_frozen = 0

    # Search and remove frozen periods, which are treated as gaps.
    if frozen_columns is not None:
        frozen = find_frozen(df, frozen_columns, min_frozen)
        is_gap = is_gap | (frozen.shift(fill_value=False) & ~frozen)
        n_frozen = int(frozen.sum())
        ends_frozen = bool(frozen.iloc[-1])
        df, is_gap = df[~frozen], is_gap[~frozen]
    else:
        ends_frozen = False

    piece_numbers = is_gap.cumsum() # Group all the rows; each True starts a new group.
    last_piece = is_gap.sum() # The pieces are numbered 0 to the number of gaps (frozen stretches count as gaps)

    windows, start_times = [], []
    skipped_pieces, skipped_rows = 0, n_frozen

    # Groups all the rows according to the assigned number.
    # The same number means the rows are in the same continuous piece and there are no gaps in between.
    for number, piece in df.groupby(piece_numbers):
        # Leave out the rows within gap_margin of the gap before the piece (not for the first piece) and of the gap after it (not for the last piece)
        first = piece["timestamp"].iloc[0] + (margin if number>0 else pd.Timedelta(0))
        last = piece["timestamp"].iloc[-1] - (margin if number<last_piece or ends_frozen else pd.Timedelta(0))
        used = piece[piece["timestamp"].between(first, last)]

        # If the grouped piece does not contain enough rows, it is skipped.
        if len(used)<window_size: 
            skipped_pieces += 1
            skipped_rows += len(piece)
            continue

        skipped_rows += len(piece) - len(used)
        values = used.drop(columns="timestamp").to_numpy(dtype=np.float32) # Shape: (n_rows, features)
        times = used["timestamp"] # Shape: (n_rows,)

        # The first window starts at the first row, the next one stride rows later, and so on, as long as a whole window still fits into the piece. 
        # The rows left over at the end that are not in a window, are skipped.
        in_window = np.zeros(len(used), dtype=bool) # True for every row of the piece that is in a window

        for row in range(0, len(used) - window_size + 1, stride):
            windows.append(values[row:row + window_size]) # Shape: (window_size, features)
            start_times.append(times.iloc[row])
            in_window[row:row + window_size] = True

        skipped_rows += int((~in_window).sum()) # Left over at the end, or between two windows if stride>window_size

    if not windows:
        raise ValueError(f"No continuous piece has {window_size} rows.")

    windows = np.stack(windows) # Shape: (n_windows, window_size, features)
    start_times = pd.Series(start_times)

    skipped = (skipped_pieces, 100*skipped_rows/n_rows)
    n_windows = len(windows)

    return windows, start_times, skipped, n_windows


def predict_mean(windows: np.ndarray) -> np.ndarray:
    """
    Reconstruct every window with its mean.

    Arguments
    ---------
    windows: numpy.ndarray
        Windows of shape (n_windows, window_size, features).

    Returns
    -------
    reconstruction: numpy.ndarray
        The reconstructed windows, same shape as windows.
    """
    reconstruction = np.repeat(windows.mean(axis=1, keepdims=True), windows.shape[1], axis=1)

    return reconstruction


def compute_mae(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """
    Mean absolute error between the prediction and the truth, averaged over the rows of the window.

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
    Mahalanobis distance of `errors` compared with the reference errors.

    Ledoit-Wolf (Estimator): Shrinks the covariance of reference towards a scaled identity, so it stays invertible when some features barely change (e.g. digital sensors).
    Mahalanobis distance: How many standard deviations a window is from the mean of reference, taking the correlations between the features into account.

        distance = sqrt((x - μ)ᵀ Σ⁻¹ (x - μ))   
        x: errors of one window, 
        μ: mean of reference, 
        Σ: Ledoit-Wolf covariance of reference

    Arguments
    ---------
    reference: numpy.ndarray
        Reference errors from normal operation, shape (n_reference, n_features).
    errors: numpy.ndarray
        Errors of the windows to score, shape (n_windows, n_features).

    Returns
    -------
    distance: numpy.ndarray
        Mahalanobis distance of every window, shape (n_windows,).
    """
    estimator = LedoitWolf().fit(reference) # Mean and covariance of normal operation.
    distance = np.sqrt(estimator.mahalanobis(errors)) # Scikit-learn mahalanobis returns the squared distance.

    return distance


def compute_block_mahalanobis(reference: np.ndarray, n_blocks: int=5) -> np.ndarray:
    """
    Mahalanobis distance of every reference window from a covariance fitted without that window.

    The windows the covariance is fitted on score lower than new windows would,
    so a threshold from their distances would be biased. Here reference is cut into `n_blocks` consecutive blocks,
    and every block is scored by compute_mahalanobis fitted on the other blocks.

    Arguments
    ---------
    reference: numpy.ndarray
        Reference errors from normal operation, shape (n_reference, n_features).
    n_blocks: int, optional
        Number of consecutive blocks.
        Defaults to 5.

    Returns
    -------
    distance: numpy.ndarray
        Mahalanobis distance of every reference window, shape (n_reference,).
    """
    reference = np.asarray(reference) # Same precision as compute_mahalanobis on the same reference

    if not 2<=n_blocks<=len(reference):
        raise ValueError(f"n_blocks must be between 2 and the {len(reference)} reference windows, got {n_blocks}")

    distance = np.empty(len(reference))

    for block in np.array_split(np.arange(len(reference)), n_blocks):
        distance[block] = compute_mahalanobis(np.delete(reference, block, axis=0), reference[block])

    return distance


def compute_cusum(reference: np.ndarray, scores: np.ndarray, drift: float=0.5, threshold: float=5, reset: bool=True) -> tuple[np.ndarray, np.ndarray]:
    """
    NOT USED!!!
    One-sided CUSUM of anomaly scores, which sounds the alarm when the scores stay above normal for several windows.

    The scores are standardised with the mean and standard deviation of reference, z = (score - mean)/std.
    The sum adds z - drift every window and never drops below 0, S_t = max(0, S_(t-1) + z_t - drift).
    The alarm sounds when S_t is above threshold.

    Arguments
    ---------
    reference: numpy.ndarray
        Scores of windows from normal operation, e.g. compute_mahalanobis of the validation set,
        shape (n_reference,) or (n_reference, n_features).
    scores: numpy.ndarray
        Scores of the windows to check, in time order, e.g. compute_mahalanobis of the test set,
        shape (n_windows,) or (n_windows, n_features).
    drift: float, optional
        How far above the mean a score must be to make the sum grow, in standard deviations of reference.
        Defaults to 0.5, which suits a shift of about 1 standard deviation.
    threshold: float, optional
        Value of the sum that sounds the alarm, in standard deviations of reference.
        A higher value gives fewer false alarms, but later ones.
        Defaults to 5.
    reset: bool, optional
        Start the sum again from 0 after every alarm.
        Defaults to `True`.

    Returns
    -------
    cusum: numpy.ndarray
        The sum after every window, before the reset, same shape as scores.
    alarms: numpy.ndarray
        `True` for the windows where the sum is above threshold, same shape as scores.
    """
    reference = np.asarray(reference, dtype=float)
    scores = np.asarray(scores, dtype=float)
    std = reference.std(axis=0)
    if (std==0).any():
        raise ValueError("reference does not change, its standard deviation is 0")

    z = (scores - reference.mean(axis=0))/std
    cusum = np.zeros_like(z)
    total = np.zeros(z.shape[1:])
    for window in range(len(z)):
        total = np.maximum(0, total + z[window] - drift)
        cusum[window] = total
        if reset:
            total = np.where(total>threshold, 0, total)
    alarms = cusum>threshold

    return cusum, alarms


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


def _window_ends(start_times: pd.Series) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """
    Start and end of every window, and which windows have a gap after them.
    A window ends at the start of the next window. A step more than twice as long as usual is a gap,
    the window before it and the last window last the usual step. Same rule as plot_mahalanobis.
    """
    starts = pd.to_datetime(pd.Series(start_times)).reset_index(drop=True)
    step = starts.diff().shift(-1)
    usual = step.median() if len(starts)>1 else pd.Timedelta(0)
    ends = starts + step.where(step<=2*usual, usual)

    return starts, ends, (step>2*usual).to_numpy()


def _overlaps(starts: pd.Series, ends: pd.Series, start: str, end: str) -> np.ndarray:
    """True for the windows that overlap the time from start to end."""
    return ((starts<=pd.Timestamp(end)) & (ends>pd.Timestamp(start))).to_numpy()


def label_windows(start_times: pd.Series, failures: tuple[tuple[str, str], ...]) -> np.ndarray:
    """
    Label every window with `True` if it overlaps with a reported failure, `False` otherwise.

    A window lasts from its start to the start of the next window. 
    The last window, and a window before a gap, last the usual step between two windows. 
    This is the same rule as plot_mahalanobis and plot_distribution.

    Arguments
    ---------
    start_times: pandas.Series
        Start time of each window.
    failures: tuple[tuple[str, str], ...]
        Start and end of each reported failure.

    Returns
    -------
    labels: numpy.ndarray
        `True` for the windows that overlap a failure, `False` otherwise, shape (n_windows,).
    """
    starts, ends, _ = _window_ends(start_times)
    labels = np.zeros(len(starts), dtype=bool)

    for start, end in failures:
        labels |= _overlaps(starts, ends, start, end)

    return labels


def evaluate_alarms(alarms: np.ndarray, start_times: pd.Series, failures: tuple[tuple[str, str], ...]) -> dict:
    """
    Compare the alarms with the reported failures.

    A window is a failure if it overlaps a reported failure, and an alarm if its score is above the threshold.

        TP: Failure with an alarm      FN: Failure without an alarm (missed)
        FP: Normal with an alarm       TN: Normal without an alarm

        precision = TP/(TP + FP)                                    Of all alarms, how many are real failures.
        recall (sensitivity, true positive rate) = TP/(TP + FN)     Of all reported failures, how many are found.
        F1 = 2·precision·recall/(precision + recall)

        specificity (true negative rate) = TN/(TN + FP)             Of all normal states, how many stayed normal.
        false positive rate = FP/(FP + TN) = 1 - specificity        Of all normal states, how many are flagged as failures.

    A failure is detected if any of its windows has an alarm. 
    Its first alarm is the start of the alarm duration that reaches it, which can be before the failure. 
    A false alarm episode is an alarm duration (consecutive windows, no gap in between) that touches no failure.

    Arguments
    ---------
    alarms: numpy.ndarray
        `True` for the windows with an alarm, shape (n_windows,) or (n_windows, 1).
    start_times: pandas.Series
        Start time of each window.
    failures: tuple[tuple[str, str], ...]
        Start and end of each reported failure.

    Returns
    -------
    metrics: dict
        "windows": TP, FP, FN and TN, precision, recall, f1, false_alarm_rate (false positive rate) and false_alarms_per_day.
        
        "failures": The number of failures with that are detected, relative start hours to the reported failures,
                    false alarm episodes.
    """
    alarms = np.asarray(alarms, dtype=bool)

    if alarms.ndim==2 and alarms.shape[1]==1:
        alarms = alarms[:, 0]

    starts, ends, before_gap = _window_ends(start_times)

    if alarms.ndim!=1 or len(alarms)!=len(starts):
        raise ValueError(f"Expected one alarm per window, shape ({len(starts)},), got shape {alarms.shape}")

    labels = label_windows(starts, failures)
    tn, fp, fn, tp = (int(count) for count in confusion_matrix(labels, alarms, labels=[False, True]).ravel())
    scores = precision_recall_fscore_support(labels, alarms, average="binary", zero_division=np.nan)[:3]
    precision, recall, f1 = (None if np.isnan(score) else float(score) for score in scores)
    normal_days = (fp + tn)*starts.diff().median()/pd.Timedelta("1D") if len(starts)>1 else 0

    # Alarm durations: the run number of every window with an alarm, -1 without.
    goes_on = alarms[:-1] & alarms[1:] & ~before_gap[:-1] # The next window also has an alarm, with no gap in between.
    run = np.where(alarms, np.cumsum(alarms & ~np.r_[False, goes_on]) - 1, -1)
    false_alarm_episodes = sum(not labels[run==number].any() for number in range(run.max() + 1))

    n_failures, first_alarm_hours = 0, []

    for start, end in failures:
        hit = _overlaps(starts, ends, start, end)

        # No window in this failure, e.g. it is outside the data or in a gap.
        if not hit.any():
            continue

        n_failures += 1

        if alarms[hit].any():
            first = np.flatnonzero(run==run[hit & alarms].min())[0] # First window of the earliest alarm durations that reaches the failure.
            first_alarm_hours.append(round((starts[first] - pd.Timestamp(start))/pd.Timedelta("1h"), 2))

    return {"windows": {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": precision, "recall": recall, "f1": f1,
                        "false_alarm_rate": fp/(fp + tn) if fp + tn else None, "false_alarms_per_day": fp/normal_days if normal_days else None},
            "failures": {"failures": n_failures, "detected": len(first_alarm_hours), "first_alarm_hours": first_alarm_hours,
                         "false_alarm_episodes": int(false_alarm_episodes)}}


def save_metrics_report(metrics: dict, save_dir: str | None=None, file_name: str="metrics", title: str="Evaluation", settings: dict | None=None,
                        json_settings: dict | None=None, set_name: str="metrics") -> str:
    """
    Save the metrics of evaluate_alarms into two files:

        file_name.json   the settings and the metrics, {**json_settings, set_name: metrics}
        file_name.md     the same values in tables, with a short meaning for each metric

    Arguments
    ---------
    metrics: dict
        The metrics from evaluate_alarms.
    save_dir: str, optional
        Folder to save both files to.
        Defaults to None, which saves nothing and only returns the Markdown.
    file_name: str, optional
        Name of both files, without the extension.
        Defaults to "metrics".
    title: str, optional
        Title of the Markdown report.
        Defaults to "Evaluation".
    settings: dict, optional
        Settings shown as text in a table above the metrics in the Markdown, name -> text, e.g. {"Threshold": "8.56 σ"}.
        Defaults to None, which shows no settings.
    json_settings: dict, optional
        The same settings as values for the json, written before the metrics, e.g. {"threshold": 8.56}.
        Defaults to None, which writes only the metrics.
    set_name: str, optional
        Key of the metrics in the json, e.g. "val2".
        Defaults to "metrics".

    Returns
    -------
    text: str
        The report in Markdown.
    """
    def show(value, form: str) -> str:
        return "not defined" if value is None else format(value, form) # None: not defined, e.g. the precision without any alarm

    windows, failures = metrics["windows"], metrics["failures"]
    rate = windows["false_alarm_rate"]
    lines = [f"# {title}", ""]

    if settings:
        lines += ["## Settings", "", "| Setting | Value |", "|---|---|"]
        lines += [f"| {name} | {value} |" for name, value in settings.items()]
        lines.append("")

    lines += ["## Window by window", "",
              "A window is a failure if it overlaps a reported failure, and an alarm if its score is above the threshold.", "",
              "| | Predicted normal | Predicted failure (alarm) |",
              "|---|---:|---:|",
              f"| **Reported normal** | {windows['TN']} (TN) | {windows['FP']} (FP, false alarms) |",
              f"| **Reported failure** | {windows['FN']} (FN, missed) | {windows['TP']} (TP) |", "",
              "| Metric | Value | Meaning |",
              "|---|---:|---|",
              f"| Precision | {show(windows['precision'], '.3f')} | Share of the alarms that are failures: TP/(TP + FP) |",
              f"| Recall | {show(windows['recall'], '.3f')} | Share of the failure windows with an alarm: TP/(TP + FN) |",
              f"| F1 | {show(windows['f1'], '.3f')} | Precision and recall in one number |",
              f"| False alarm rate | {show(None if rate is None else 100*rate, '.2f')}% | Share of the normal windows with an alarm: FP/(FP + TN) |",
              f"| False alarms per day | {show(windows['false_alarms_per_day'], '.2f')} | False alarm windows per day of normal operation |", "",
              "## Failure by failure", "",
              "| Metric | Value | Meaning |",
              "|---|---:|---|",
              f"| Failures detected | {failures['detected']} of {failures['failures']} | Failures with at least one alarm, out of the failures with any window |",
              f"| False alarm episodes | {failures['false_alarm_episodes']} | Runs of alarms that touch no failure |"]

    if failures["first_alarm_hours"]:
        lines += ["", "First alarm of each detected failure, in the order of the failure list, in hours from its reported start (negative: before it):", "",
                  "| Detected failure | First alarm (h) |",
                  "|---:|---:|"]
        lines += [f"| {position} | {hours:+.2f} |" for position, hours in enumerate(failures["first_alarm_hours"], start=1)]

    text = "\n".join(lines) + "\n"

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

        with open(os.path.join(save_dir, file_name + ".json"), "w") as file:
            json.dump({**(json_settings or {}), set_name: metrics}, file, indent=4)

        with open(os.path.join(save_dir, file_name + ".md"), "w", encoding="utf-8") as file: # utf-8 for σ, Windows would use its own code page.
            file.write(text)

    return text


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


def _finish_figure(fig: plt.Figure, handles: list, save_path: str | None, ncols: int | None=None) -> plt.Figure:
    """Add the legend below the plots if there are handles, save the figure if there is a path, and return it. ncols defaults to one row of up to 5 entries."""
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 5) if ncols is None else ncols, frameon=False)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig


def plot_windows(windows: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None=None,
                 labels: pd.Series | str| None=None, title: str=None, units: dict[str, str] | None=None, save_path: str | None=None) -> plt.Figure:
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
    units: dict[str, str], optional
        Unit of each feature, shown next to its name. 
        Features without a unit show only their name.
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

    fig, axes = plt.subplots(len(features), 1, figsize=(16, max(1.2*len(features), 6)), sharex=True, layout="constrained", squeeze=False)
    axes = axes[:, 0]

    for ax, feature, column in zip(axes, features, columns):
        for window, label in zip(windows, labels):
            ax.plot(np.arange(window_size), window[:, column], linewidth=0.8, label=label)

        unit = (units or {}).get(feature) # None for features without a unit, e.g. the digital sensors
        ax.set_ylabel(f"{feature} ({unit})" if unit else feature, rotation=0, ha="right", va="center")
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
             title: str | None=None, ylabel: str="MAE", units: dict[str, str] | None=None, log_scale: bool=False, save_path: str | None=None) -> plt.Figure:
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
    units: dict[str, str], optional
        Unit of each feature, shown next to its name. 
        Features without a unit show only their name.
        Defaults to None.
    log_scale: bool, optional
        Use a logarithmic y axis
        Defaults to False.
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

    fig, axes = plt.subplots(len(features), 1, figsize=(16, max(1.2*len(features), 6)), sharex=True, layout="constrained", squeeze=False)
    axes = axes[:, 0]

    for ax, feature, column in zip(axes, features, columns):
        for series, label in zip(mae, labels):
            ax.plot(x, np.insert(series[:, column], breaks, np.nan), linewidth=0.8, label=label)

        for start, end in shown_failures: # Light and behind the lines (zorder 0), so the MAE stays visible
            ax.axvspan(start, end, color="#d62728", alpha=0.2, lw=0, zorder=0)

        unit = (units or {}).get(feature) # None for features without a unit, e.g. the digital sensors
        ax.set_ylabel(f"{feature} ({unit})" if unit else feature, rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.3)

        if log_scale:
            ax.set_yscale("log")

    if n_windows>1:
        axes[-1].set_xlim(x[0], x[-1])

    if start_times is None:
        axes[-1].set_xlabel("Window")
    else:
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
        axes[-1].set_xlabel("Start time of the window")

    fig.supylabel(ylabel + (" (log scale)" if log_scale else ""))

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


def plot_mahalanobis(cusum: np.ndarray, alarms: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None=None,
                     start_times: pd.Series | None=None, failures: tuple[tuple[str, str], ...] | None=None, threshold: float=5,
                     title: str | None=None, ylabel: str="CUSUM", units: dict[str, str] | None=None, log_scale: bool=False,
                     save_path: str | None=None) -> plt.Figure:
    """
    Plot the Mahalanobis distance of the chosen features, with the threshold and the alarms.

    Arguments
    ---------
    cusum: numpy.ndarray
        CUSUM of every window and feature, from compute_cusum, shape (n_windows, features).
    alarms: numpy.ndarray
        Alarms of every window and feature, from compute_cusum, same shape as cusum.
    all_features: tuple[str, ...] or list[str]
        Names of all the features in cusum, in the order of their columns.
    features: tuple[str, ...] or list[str], optional
        Names of the features to plot.
        Defaults to None, which plots every feature.
    start_times: pandas.Series, optional
        Start time of each window, used for the x axis. The lines and the alarms break where the recording has a gap.
        Defaults to None, which uses the position of each window.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each reported failure, shaded in light red behind the lines. Needs start_times.
        Defaults to None, which marks no failures.
    threshold: float, optional
        The threshold given to compute_cusum, drawn as a dashed line.
        Defaults to 5, the default of compute_cusum.
    title: str, optional
        Title of the figure.
        Defaults to None, which describes what is plotted.
    ylabel: str, optional
        Name of the plotted values, used as the y axis label and in the default title.
        Defaults to "CUSUM".
    units: dict[str, str], optional
        Unit of each feature, shown next to its name. 
        Features without a unit show only their name.
        Defaults to None.
    log_scale: bool, optional
        Use a logarithmic y axis
        Defaults to False.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with one plot per feature.
    """
    cusum, alarms = np.asarray(cusum), np.asarray(alarms, dtype=bool)

    if cusum.ndim!=2 or alarms.shape!=cusum.shape:
        raise ValueError(f"Expected cusum and alarms of the same shape (n_windows, features), got {cusum.shape} and {alarms.shape}")

    fig = plot_mae(cusum, all_features, features, start_times, failures, title=title, ylabel=ylabel, units=units, log_scale=log_scale) # Checks the arguments, draws the lines and the failures
    _, _, columns = _select_features(alarms, all_features, features, "alarms")
    # With one series the legend of plot_mae shows only the reported failures, it is made again below with the threshold and the alarms
    handles = [Patch(color="#d62728", alpha=0.2, lw=0, label="Reported failure")] if fig.legends else []
    fig.legends.clear()

    n_windows = len(cusum)
    x = pd.Series(np.arange(n_windows)) if start_times is None else pd.to_datetime(pd.Series(start_times)).reset_index(drop=True)
    step = x.diff().shift(-1) # From the start of each window to the start of the next one
    usual = step.median() if n_windows>1 else x.iloc[0] - x.iloc[0] # 0 if there is no next window
    before_gap = (step>2*usual).to_numpy() # Same rule as the line breaks in plot_mae
    span_ends = x + step.where(step<=2*usual, usual) # The last window, and a window before a gap, are shaded for the usual step

    alarm_color = "#5e3c99" # Dark purple: far from the light red failures and the blue lines, also with red-green colour blindness

    for ax, column in zip(fig.axes, columns):
        threshold_line = ax.axhline(threshold, color="k", linestyle="--", linewidth=1, label="Threshold")
        bottom, top = ax.get_ylim()
        # 10% more room above the highest value, the strip of alarms (top 7% of the plot) then stays clear of the lines
        ax.set_ylim(bottom, top*(top/bottom)**0.1 if ax.get_yscale()=="log" else top + 0.1*(top - bottom))
        alarm = alarms[:, column]
        goes_on = alarm[:-1] & alarm[1:] & ~before_gap[:-1] # The next window also has an alarm, with no gap in between
        firsts = np.flatnonzero(alarm & ~np.r_[False, goes_on])
        lasts = np.flatnonzero(alarm & ~np.r_[goes_on, False])

        for first, last in zip(firsts, lasts): # One bar per run of alarms; the thin edge keeps an alarm of one window visible
            ax.axvspan(x.iloc[first], span_ends.iloc[last], ymin=0.93, ymax=1, color=alarm_color, lw=0.5)

    if alarms[:, columns].any():
        handles.append(Patch(color=alarm_color, lw=0, label="Alarm"))

    handles.append(threshold_line)

    return _finish_figure(fig, handles, save_path)


def plot_distribution(values: np.ndarray, all_features: tuple[str, ...] | list[str], features: tuple[str, ...] | list[str] | None=None,
                      start_times: pd.Series | None=None, failures: tuple[tuple[str, str], ...] | None=None, bins: int=50,
                      threshold: float | None=None, log_scale: bool=False, title: str | None=None, units: dict[str, str] | None=None,
                      save_path: str | None=None) -> plt.Figure:
    """
    Plot how often the values occur with bar chart.

    Arguments
    ---------
    values: numpy.ndarray
        Value of every window and feature, shape (n_windows, features), or of one feature, shape (n_windows,).
    all_features: tuple[str, ...] or list[str]
        Names of all the features in values, in the order of their columns, e.g. ["Mahalanobis"].
    features: tuple[str, ...] or list[str], optional
        Names of the features to plot.
        Defaults to None, which plots every feature.
    start_times: pandas.Series, optional
        Start time of each window, used to find the windows that overlap a reported failure.
        Defaults to None.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each reported failure. Needs start_times.
        Defaults to None, which counts all windows in one colour.
    bins: int, optional
        Number of bars per feature, of equal width from the smallest to the largest value.
        Defaults to 50.
    threshold: float, optional
        Value drawn as a dashed vertical line, e.g. the threshold given to compute_cusum.
        Defaults to None, which draws no line.
    log_scale: bool, optional
        Use a logarithmic y axis, which keeps the short bars visible next to a very tall one, e.g. for the CUSUM, which is mostly 0.
        Defaults to False.
    title: str, optional
        Title of the figure.
        Defaults to None, which describes what is plotted.
    units: dict[str, str], optional
        Unit of each feature, shown next to its name, e.g. {"Mahalanobis": "σ"}. Features without a unit show only their name.
        Defaults to None, which shows no units.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with one bar chart per feature.
    """
    values = np.asarray(values, dtype=float)

    if values.ndim==1: # One feature -> (n_windows, 1)
        values = values[:, np.newaxis]

    if values.ndim!=2:
        raise ValueError(f"Expected values of shape (n_windows, features) or (n_windows,), got shape {values.shape}")

    values, features, columns = _select_features(values, all_features, features, "values")
    values = values[0] # _select_features returns (1, n_windows, features)
    n_windows = len(values)

    if start_times is not None and len(start_times)!=n_windows:
        raise ValueError(f"Got {len(start_times)} start times for {n_windows} windows")

    if failures is not None and start_times is None:
        raise ValueError("failures need start_times, to find the windows that overlap a failure")

    in_failure = label_windows(start_times, failures) if failures is not None else np.zeros(n_windows, dtype=bool)

    fig, axes = plt.subplots(len(features), 1, figsize=(12, max(3*len(features), 5)), layout="constrained", squeeze=False)
    axes = axes[:, 0]

    for ax, feature, column in zip(axes, features, columns):
        edges = np.histogram_bin_edges(values[:, column], bins=bins) # The same bars for the normal and the failure windows
        normal_counts, _ = np.histogram(values[~in_failure, column], bins=edges)
        failure_counts, _ = np.histogram(values[in_failure, column], bins=edges)

        ax.bar(edges[:-1], normal_counts, width=np.diff(edges), align="edge", color="#1f77b4", edgecolor="white", linewidth=0.5,
               label=f"No reported failure ({(~in_failure).sum()} windows)" if failures is not None else f"All windows ({n_windows})")

        if in_failure.any():
            ax.bar(edges[:-1], failure_counts, width=np.diff(edges), bottom=normal_counts, align="edge", color="#d62728",
                   edgecolor="white", linewidth=0.5, label=f"Reported failure ({in_failure.sum()} windows)")

        if threshold is not None:
            ax.axvline(threshold, color="k", linestyle="--", linewidth=1, label="Threshold")

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(bottom=0.5) # Bars of 1 window start at 0, a log axis starting at 1 would hide them

        unit = (units or {}).get(feature)
        ax.set_xlabel(f"{feature} ({unit})" if unit else feature)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True) # Grid behind the bars

    fig.supylabel("Number of windows" + (" (log scale)" if log_scale else ""))

    if title is None:
        what = "All features" if set(features)==set(all_features) else "Selected features"
        title = f"{what}: distribution over {n_windows} windows"

    fig.suptitle(title)

    # One colour and no threshold needs no legend
    handles, _ = axes[0].get_legend_handles_labels()

    return _finish_figure(fig, handles if len(handles)>1 else [], save_path)


def plot_confusion_matrix(alarms: np.ndarray, start_times: pd.Series, failures: tuple[tuple[str, str], ...], title: str | None=None, save_path: str | None=None, 
                          metric: dict=None) -> plt.Figure:
    """
    Plot the confusion matrix of the alarms against the reported failures, with the precision and the recall.

    Rows are truths, columns predictions.
    Failures are positive and normal windows negative.

    Arguments
    ---------
    alarms: numpy.ndarray
        `True` for the windows with an alarm, e.g. distance>threshold, shape (n_windows,) or (n_windows, 1).
    start_times: pandas.Series
        Start time of each window, from autoencoder_dataloader.
    failures: tuple[tuple[str, str], ...]
        Start and end of each reported failure.
    title: str, optional
        Title of the figure.
        Defaults to None.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.
    metric: dict, optional
        Computed metrics from `evaluate_alarms()`.
        Defaults to None.
    
    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with the confusion matrix.
    """
    metrics = evaluate_alarms(alarms, start_times, failures)["windows"] if metric is None else metric
    matrix = np.array([[metrics["TP"], metrics["FN"]], [metrics["FP"], metrics["TN"]]])

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=["Positive\n(failure)", "Negative\n(normal)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Predicted (alarm = failure)")
    ax.set_ylabel("Reported (window overlaps a failure)")
    scores = [f"{name} {metrics[name]:.2f}" for name in ("precision", "recall", "f1") if metrics[name] is not None] # Not defined e.g. without alarms
    ax.set_title(", ".join(scores) if scores else "No alarms and no failures")
    fig.suptitle("Confusion matrix" if title is None else title)

    return _finish_figure(fig, [], save_path)


def plot_precision_recall(scores: np.ndarray, start_times: pd.Series, failures: tuple[tuple[str, str], ...], thresholds: np.ndarray | None=None,
                          threshold: float | None=None, title: str | None=None, xlabel: str="Threshold", save_path: str | None=None) -> plt.Figure:
    """
    Plot what a score would be with different thresholds
    
    Including the precision, the recall, the F1 score, and the false alarm rate (false positive rate).

    Arguments
    ---------
    scores: numpy.ndarray
        Score of every window, shape (n_windows,) or (n_windows, 1). A window has an alarm if its score is above the threshold.
    start_times: pandas.Series
        Start time of each window.
    failures: tuple[tuple[str, str], ...]
        Start and end of each reported failure.
    thresholds: numpy.ndarray, optional
        Thresholds to try, the x axis.
        Defaults to None, which tries 500 thresholds from 0 (or the smallest score if it is negative) to the largest score.
    threshold: float, optional
        The chosen threshold, drawn as a dashed line.
        Defaults to None, which draws no line.
    title: str, optional
        Title of the figure.
        Defaults to None, which describes what is plotted.
    xlabel: str, optional
        Label of the x axis.
        Defaults to "Threshold".
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
        The figure with the two plots.
    """
    scores = np.asarray(scores, dtype=float)

    if scores.ndim==2 and scores.shape[1]==1:
        scores = scores[:, 0]

    if scores.ndim!=1 or len(scores)!=len(start_times):
        raise ValueError(f"Expected one score per window, shape ({len(start_times)},), got shape {scores.shape}")

    labels = label_windows(start_times, failures)
    thresholds = np.linspace(min(0, scores.min()), scores.max(), 500) if thresholds is None else np.asarray(thresholds, dtype=float)
    alarms = scores[np.newaxis, :]>thresholds[:, np.newaxis] # One row of alarms per threshold
    tp = (alarms & labels).sum(axis=1)
    fp = (alarms & ~labels).sum(axis=1)
    fn = (~alarms & labels).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"): # Not defined, e.g. the precision without alarms: NaN, which is not drawn
        precision = np.where(tp + fp>0, tp/(tp + fp), np.nan)
        recall = np.where(tp + fn>0, tp/(tp + fn), np.nan)
        f1 = np.where(tp + fp + fn>0, 2*tp/(2*tp + fp + fn), np.nan)
        false_alarm_rate = 100*fp/(~labels).sum()

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained", height_ratios=[2, 1])
    top.plot(thresholds, precision, linewidth=2, label="Precision (alarms that are failures)")
    top.plot(thresholds, recall, linewidth=2, label="Recall (failure windows with an alarm)")
    top.plot(thresholds, f1, linewidth=2, label="F1")
    top.set_ylim(0, 1.02)
    top.set_ylabel("Share of windows")

    false_alarm_line, = bottom.plot(thresholds, np.where(false_alarm_rate>0, false_alarm_rate, np.nan), linewidth=2, color="#7f7f7f", # 0 has no place on a log axis
                                    label="False alarm rate (normal windows with an alarm)")
    bottom.set_yscale("log")
    bottom.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}%"))
    bottom.set_ylabel("Normal windows\nwith an alarm")
    bottom.set_xlabel(xlabel)
    bottom.set_xlim(thresholds[0], thresholds[-1])

    for ax in (top, bottom):
        ax.grid(True, alpha=0.3)

        if threshold is not None:
            threshold_line = ax.axvline(threshold, color="k", linestyle="--", linewidth=1, label=f"Threshold {threshold:.2f}")

    fig.suptitle("Precision and recall for every threshold" if title is None else title)
    handles = top.get_lines()[:3] + [false_alarm_line] + ([threshold_line] if threshold is not None else [])

    return _finish_figure(fig, handles, save_path, ncols=3) # The labels are too long for one row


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