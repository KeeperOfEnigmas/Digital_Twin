import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import utils



def find_gaps(df: pd.DataFrame, train_end: str, val_end: str, window_size: int, max_gap: float=60, csv_path: str | None=None, png_path: str | None=None,
              failures: tuple[tuple[str, str], ...]=(("2020-04-18 00:00", "2020-04-18 23:59"),
                                                     ("2020-05-29 23:30", "2020-05-30 06:00"),
                                                     ("2020-06-05 10:00", "2020-06-07 14:30"),
                                                     ("2020-07-15 14:30", "2020-07-15 19:00")),
              val2_end: str | None=None, gap: str | pd.Timedelta | float=0, train_stride: int | None=None, gap_margin: str | pd.Timedelta | float=0,
              frozen_columns: tuple[str, ...] | list[str] | None=None, min_frozen: str | pd.Timedelta | float="5min") -> pd.DataFrame:
    """
    Find all the gaps in the data and every row that is left out of the windows for the autoencoder.

    There are three types of gaps:

        recording:      a step between two consecutive rows longer than max_gap seconds (the logger was off)
        frozen:         a stretch where all frozen_columns repeat their values for at least min_frozen (the logger froze), see utils.find_frozen
        between splits: the time split_data leaves out after every split point

    The gaps can be saved as a CSV file and plotted in a figure (meant for the whole dataset):

        top: one lane for the rows that end up in a window and one lane for every reason a row is left out
        bottom: one stem per gap at its start time, as high as the gap is long in hours (log scale), coloured by type

    For the top, the data is split and cut into windows exactly like split_data and utils.autoencoder_dataloader do in lstm_autoencoder.py:
    a new training window every train_stride rows, a new window every window_size rows in the other sets.
    A row that is in no window is left out for the first of these reasons that applies:

        between splits:        split_data leaves it out
        frozen:                it lies in a frozen stretch
        gap margin:            it would be in a window without gap_margin
        too short / left over: it lies in a piece shorter than window_size, or at the end of a piece where too few rows are left for a window

    The figure also marks where split_data splits the data into train, validation, (second validation) and test.

    Arguments
    ---------
    df: pandas.DataFrame
        The input dataset.
    train_end: str
        First timestamp that is not part of the training set.
    val_end: str
        Timestamp that separates the validation set from the rest (second validation or test set).
    window_size: int
        Number of rows per window, for the figure.
    max_gap: float, optional
        Longest step in seconds that is not considered as a gap.
        Defaults to 60.
    csv_path: str, optional
        File to save the gaps to, with an extra column hours. Its folder is created if it does not exist.
        Defaults to None.
    png_path: str, optional
        File to save the figure to, its folder is created if it does not exist.
        Defaults to None, which makes no figure.
    failures: tuple[tuple[str, str], ...], optional
        Start and end of each failure.
        Defaults to four reported failures.
    val2_end: str, optional
        Timestamp that separates the second validation and test sets.
        Defaults to None.
    gap: str, pandas.Timedelta or float, optional
        Time split_data leaves out after every split point, e.g. "2D", "6h", "30min", "45s", or a number of seconds.
        Defaults to 0, which leaves nothing out.
    train_stride: int, optional
        Rows between the starts of two training windows, for the figure.
        Defaults to None, which equals window_size.
    gap_margin: str, pandas.Timedelta or float, optional
        Time left out before and after every gap in the recording and every frozen stretch, for the figure, see utils.autoencoder_dataloader.
        Defaults to 0.
    frozen_columns: tuple[str, ...] or list[str], optional
        Columns that utils.find_frozen checks, e.g. the analog sensors.
        Defaults to None, which finds no frozen stretches.
    min_frozen: str, pandas.Timedelta or float, optional
        Shortest frozen stretch, see min_duration of utils.find_frozen.
        Defaults to "5min".

    Returns
    -------
    gaps: pandas.DataFrame
        One row per gap, sorted by time, with the columns gap_start, gap_end, length and type (recording, frozen or between splits).
    """
    gap_length = pd.Timedelta(seconds=gap) if pd.api.types.is_number(gap) else pd.Timedelta(gap)

    # Gaps in the recording, from the last row before to the first row after
    step = df["timestamp"].diff()
    is_gap = step>pd.Timedelta(seconds=max_gap)
    recording = pd.DataFrame({"gap_start": df["timestamp"].shift(1)[is_gap], "gap_end": df["timestamp"][is_gap], "type": "recording"})

    # Frozen stretches, from the first to the last repeated row. Each run of frozen rows (and each run of other rows) gets its own number.
    frozen = pd.Series(False, index=df.index) if frozen_columns is None else utils.find_frozen(df, frozen_columns, min_frozen)
    run_numbers = (frozen!=frozen.shift()).cumsum()
    frozen_times = df.loc[frozen, "timestamp"].groupby(run_numbers[frozen])
    frozen_gaps = pd.DataFrame({"gap_start": frozen_times.min(), "gap_end": frozen_times.max(), "type": "frozen"})

    # The time split_data leaves out after every split point
    split_points = pd.to_datetime([train_end, val_end] + ([] if val2_end is None else [val2_end]))
    between = pd.DataFrame({"gap_start": split_points, "gap_end": split_points + gap_length, "type": "between splits"})

    # Tables without rows (no frozen stretches, gap of 0) are left out
    gaps = pd.concat([table for table in (recording, frozen_gaps, between[between["gap_end"]>between["gap_start"]]) if not table.empty])
    gaps = gaps.sort_values("gap_start").reset_index(drop=True)
    gaps.insert(2, "length", gaps["gap_end"] - gaps["gap_start"])
    hours = gaps["length"].dt.total_seconds()/3600

    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        gaps.assign(hours=hours).to_csv(csv_path, index=False)

    if png_path is not None:
        start, end = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
        sets = utils.split_data(df, train_end, val_end, failures, val2_end, gap=gap)
        # Name, start and end of every set; a set starts at its first row and ends where the next set starts
        names = ("train", "val", "test") if val2_end is None else ("train", "val", "val2", "test")
        bounds = [start] + [split["timestamp"].iloc[0] for split in sets[1:]] + [end]
        splits = tuple(zip(names, bounds[:-1], bounds[1:]))

        # The rows in a window, with and without gap_margin
        strides = [train_stride or window_size] + [window_size]*(len(sets) - 1)
        in_window = _rows_in_windows(df, sets, strides, window_size, max_gap, gap_margin, frozen_columns, min_frozen)
        in_window_without_margin = _rows_in_windows(df, sets, strides, window_size, max_gap, 0, frozen_columns, min_frozen)

        # The reason every row is left out; a later line overwrites an earlier one
        reasons = pd.Series("too short / left over", index=df.index)
        reasons[in_window_without_margin] = "gap margin"
        reasons[frozen] = "frozen"
        reasons[~df.index.isin(np.concatenate([split.index for split in sets]))] = "between splits"
        reasons[in_window] = "in a window"

        # Stretches of consecutive rows with the same reason, cut at every gap in the recording.
        # A stretch reaches from its first row to the row after its last one, or to its last row if a gap in the recording follows.
        row_end = df["timestamp"].shift(-1).where(~is_gap.shift(-1, fill_value=True), df["timestamp"])
        stretch_numbers = ((reasons!=reasons.shift()) | is_gap).cumsum()
        stretches = pd.DataFrame({"start": df["timestamp"].groupby(stretch_numbers).first(), "end": row_end.groupby(stretch_numbers).last(),
                                  "reason": reasons.groupby(stretch_numbers).first()})
        stretches = pd.concat([stretches, pd.DataFrame({"start": recording["gap_start"], "end": recording["gap_end"], "reason": "recording"})])

        # Label and colour of every lane, from top to bottom
        shares = 100*reasons.value_counts(normalize=True)
        days = gaps.loc[gaps["type"]=="recording", "length"].sum()/pd.Timedelta(days=1)
        lanes = {"in a window": (f"In a window ({shares.get('in a window', 0):.1f}% of rows)", "#4c78a8"),
                 "recording": (f"No recording, > {max_gap:g} s ({days:.1f} days)", "#333333"),
                 "between splits": (f"Between splits ({shares.get('between splits', 0):.1f}%)", "#9d9d9d"),
                 "frozen": (f"Frozen ({shares.get('frozen', 0):.1f}%)", "#b279a2"),
                 "gap margin": (f"Gap margin ({shares.get('gap margin', 0):.1f}%)", "#f58518"),
                 "too short / left over": (f"Too short / left over ({shares.get('too short / left over', 0):.1f}%)", "#72b7b2")}

        fig, (top, bottom) = plt.subplots(2, 1, figsize=(16, 9), sharex=True, height_ratios=(1.4, 2), layout="constrained")

        # Top: one lane per reason, a thin edge in the same colour keeps stretches shorter than a pixel visible
        for y, (reason, (_, color)) in enumerate(lanes.items()):
            lane = stretches[stretches["reason"]==reason]
            left = mdates.date2num(lane["start"].to_numpy())
            top.broken_barh(list(zip(left, mdates.date2num(lane["end"].to_numpy()) - left)), (y - 0.35, 0.7), color=color, lw=0.5)

        # The reported failures in the last lane
        for failure_start, failure_end in failures:
            left = mdates.date2num(pd.Timestamp(failure_start))
            top.broken_barh([(left, mdates.date2num(pd.Timestamp(failure_end)) - left)], (len(lanes) - 0.35, 0.7), color="#d62728", lw=0.5)
            bottom.axvspan(pd.Timestamp(failure_start), pd.Timestamp(failure_end), color="#d62728", alpha=0.25, lw=0)

        top.set_yticks(range(len(lanes) + 1), [label for label, _ in lanes.values()] + ["Failures"])
        top.set_ylim(len(lanes) + 0.5, -0.5) # First lane on top
        top.set_title(f"Rows in a window and why the others are left out (windows of {window_size} rows, gap margin {gap_margin}, frozen for at least {min_frozen})")

        # Bottom: one stem per gap, as high as the gap is long, in the colour of its lane
        low = min(max_gap/3600, hours.min())

        for kind in ("recording", "frozen", "between splits"):
            part = gaps["type"]==kind
            bottom.vlines(gaps.loc[part, "gap_start"], low, hours[part], color=lanes[kind][1], lw=1)
            bottom.scatter(gaps.loc[part, "gap_start"], hours[part], s=12, color=lanes[kind][1], zorder=3)

        counts = gaps["type"].value_counts()
        bottom.set_yscale("log")
        bottom.set_ylim(low, 2*hours.max())
        bottom.set_ylabel("Gap length [hours, log scale]")
        bottom.grid(True, which="both", alpha=0.3)
        bottom.set_title(f"All {len(gaps)} gaps by start time and length: {counts.get('recording', 0)} without recording, "
                         f"{counts.get('frozen', 0)} frozen, {counts.get('between splits', 0)} between splits")

        # The starts of the validation and test sets as dashed lines
        for name, split_start, split_end in splits:
            if split_start!=start:
                top.axvline(split_start, color="black", ls="--", lw=1)
                bottom.axvline(split_start, color="black", ls="--", lw=1)

            bottom.text(split_start + (split_end - split_start)/2, 1.4*hours.max(), name, ha="center", va="top", fontsize=12, weight="bold")

        bottom.set_xlim(start, end)
        bottom.xaxis.set_major_formatter(mdates.ConciseDateFormatter(bottom.xaxis.get_major_locator()))

        # Legend for the stems, below the plots
        handles = [Line2D([], [], color=lanes[kind][1], marker="o", markersize=4, lw=1, label=label)
                   for kind, label in (("recording", f"No recording (> {max_gap:g} s)"), ("frozen", f"Frozen (at least {min_frozen})"), ("between splits", "Between splits"))]
        handles += [Patch(color="#d62728", alpha=0.25, label="Reported failure"), Line2D([], [], color="black", ls="--", lw=1, label="Splits")]
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)

        os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
        fig.savefig(png_path, dpi=130)

    return gaps


def _rows_in_windows(df: pd.DataFrame, sets: tuple[pd.DataFrame, ...], strides: list[int], window_size: int, max_gap: float, gap_margin: str | pd.Timedelta | float,
                     frozen_columns: tuple[str, ...] | list[str] | None, min_frozen: str | pd.Timedelta | float) -> pd.Series:
    """
    Find the rows of the dataset that utils.autoencoder_dataloader puts in at least one window.

    Arguments
    ---------
    df: pandas.DataFrame
        The whole dataset.
    sets: tuple[pandas.DataFrame, ...]
        The sets from split_data.
    strides: list[int]
        Rows between the starts of two windows, one for every set.
    window_size: int
        Number of rows per window.
    max_gap: float
        Longest step in seconds that is not considered as a gap.
    gap_margin: str, pandas.Timedelta or float
        Time left out before and after every gap.
    frozen_columns: tuple[str, ...] or list[str] or None
        Columns that utils.find_frozen checks, or None for no frozen stretches.
    min_frozen: str, pandas.Timedelta or float
        Shortest frozen stretch.

    Returns
    -------
    in_window: pandas.Series
        True for every row of df that is in a window, with the index of df.
    """
    in_window = pd.Series(False, index=df.index)

    for split, stride in zip(sets, strides):
        _, start_times, _, _ = utils.autoencoder_dataloader(split, window_size, stride, max_gap, gap_margin, frozen_columns, min_frozen)
        rows = np.zeros(len(split), dtype=bool)

        # A window covers window_size consecutive rows of the set, from the row at its start time on
        for first in np.searchsorted(split["timestamp"].to_numpy(), start_times.to_numpy()):
            rows[first:first + window_size] = True

        in_window.loc[split.index] = rows

    return in_window


def plot_signals(df: pd.DataFrame, start: str, end: str, max_gap: float=60, save_path: str | None=None) -> plt.Figure:
    """
    Plot every signal between two times, each signal in its own plot of one figure.

    Arguments
    ---------
    df: pandas.DataFrame
        The input dataset.
    start: str
        First time to plot, e.g. "2020-04-18 00:00".
    end: str
        Time to plot up to (not included).
    max_gap: float, optional
        Longest step in seconds that is not considered as a gap.
        Defaults to 60.
    save_path: str, optional
        Path to save the figure to.
        Defaults to None.

    Returns
    -------
    fig: matplotlib.figure.Figure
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




if __name__=="__main__":
    """This section is mainly for testing purposes."""
    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"

    FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
                ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
    FOUND_FAILURES = (("2020-03-06 21:42", "2020-03-06 23:01"), ("2020-03-11 05:15", "2020-03-11 06:11"), # Failures found by inspecting all the signals from the whole measurement period.
                      ("2020-03-12 00:15", "2020-03-12 12:14"), ("2020-03-26 04:02", "2020-03-26 04:53"),
                      ("2020-03-27 07:12", "2020-03-27 11:39"), ("2020-03-28 07:19", "2020-03-28 08:50"),
                      ("2020-03-28 23:05", "2020-03-29 19:49"), ("2020-04-12 11:50", "2020-04-12 23:36"),
                      ("2020-04-29 03:25", "2020-04-29 04:03"), ("2020-05-13 13:43", "2020-05-14 01:18"),
                      ("2020-05-19 22:20", "2020-05-20 19:48"), ("2020-06-08 11:48", "2020-06-08 13:07"))
    ALL_FAILURES = FAILURES + FOUND_FAILURES

    COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
    TRAIN_END = "2020-02-20"
    VAL_END = "2020-03-04"
    VAL2_END = "2020-05-01"
    MAX_GAP = 60 # In seconds, defaults to 60 seconds.
    GAP_DATASETS = "1D"
    ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
    WINDOW_SIZE = 180 # In rows, which is roughly 30 minutes.
    STRIDE = 6 # In rows, for the training set.
    GAP_MARGIN = "1h" # Time left out around a gap.
    MIN_FROZEN = "5min" # Shortest stretch where all analog sensors repeat their values that is left out like a gap (logger froze).

    # Load and clip the data.
    df = utils.load_data(PATH)
    df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 

    # Find the gaps.
    gaps = find_gaps(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, window_size=WINDOW_SIZE, train_stride=STRIDE, max_gap=MAX_GAP, gap=GAP_DATASETS,
                     gap_margin=GAP_MARGIN, frozen_columns=ANALOG_SENSORS, min_frozen=MIN_FROZEN, failures=ALL_FAILURES,
                     csv_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.csv"), png_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.png"))
    print(f"Find {len(gaps)} gaps: " + ", ".join(f"{count} {kind}" for kind, count in gaps["type"].value_counts().items()) + ".")

    # Plot the signals between two timestamps. Example includes a roughly 8 hours gap.
    plot_signals(df, start="2020-02-23 18:00:00", end="2020-02-24 12:00:00", max_gap=MAX_GAP, save_path=os.path.join(OUTPUT_DIR, "gaps", "signals.png"))