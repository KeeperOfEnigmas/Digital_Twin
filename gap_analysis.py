import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import utils



def find_gaps(df: pd.DataFrame, train_end: str, val_end: str, max_gap: float=60, csv_path: str | None=None, png_path: str | None=None,
              failures: tuple[tuple[str, str], ...]=(("2020-04-18 00:00", "2020-04-18 23:59"),
                                                     ("2020-05-29 23:30", "2020-05-30 06:00"),
                                                     ("2020-06-05 10:00", "2020-06-07 14:30"),
                                                     ("2020-07-15 14:30", "2020-07-15 19:00")),
              val2_end: str | None=None, gap: str | pd.Timedelta | float=0) -> pd.DataFrame:
    """
    Find the gaps in the recording.

    A gap is a step between two consecutive rows that is longer than a certain period in seconds (the logger was off).
    The gaps can be saved as a CSV file and plotted in a figure (meant for the whole dataset):

        top: recording coverage, blue = data, white = gap, red = reported air leak
        bottom: one stem per gap at its start time, as high as the gap is long in hours (log scale)

    The figure also marks where split_data splits the data into train, validation, (second validation) and test.

    Arguments
    ---------
    df: pandas.DataFrame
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
    gap: str, pandas.Timedelta or float, optional
        Time split_data leaves out after every split point, for the figure, e.g. "2D", "6h", "30min", "45s", or a number of seconds.
        Defaults to 0, which leaves nothing out.

    Returns
    -------
    gaps: pandas.DataFrame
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
        bounds = [start] + [split["timestamp"].iloc[0] for split in utils.split_data(df, train_end, val_end, failures, val2_end, gap=gap)[1:]] + [end]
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
    PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
    OUTPUT_DIR = "output"

    FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
                ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))

    COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
    TRAIN_END = "2020-03-01"
    VAL_END = "2020-04-15"
    VAL2_END = "2020-06-01"
    MAX_GAP = 60 # In seconds, defaults to 60 seconds.
    GAP_DATASETS = "1D"

    # Load and clip the data.
    df = utils.load_data(PATH)
    df = utils.clip_columns(df, COLS_TO_CLIP, lower=0) 

    # Find the gaps.
    gaps = find_gaps(df, train_end=TRAIN_END, val_end=VAL_END, val2_end=VAL2_END, max_gap=MAX_GAP, gap=GAP_DATASETS, csv_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.csv"),
                     png_path=os.path.join(OUTPUT_DIR, "gaps", "gaps.png"), failures=FAILURES)
    print(f"Find {len(gaps)} gaps longer than {MAX_GAP}s.")

    # Plot the signals between two timestamps. Example includes a roughly 8 hours gap.
    plot_signals(df, start="2020-02-23 18:00:00", end="2020-02-24 12:00:00", max_gap=MAX_GAP, save_path=os.path.join(OUTPUT_DIR, "gaps", "signals.png"))