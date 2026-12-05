import utils
import gap_analysis
import matplotlib.pyplot as plt
import pandas as pd
import os



"""This is only a script for testing functions."""



PATH = "metropt+3+dataset/MetroPT3(AirCompressor).csv"
OUTPUT_DIR = "output"

FAILURES = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"), 
            ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))
FOUND_FAILURES = (("2020-03-06 21:42", "2020-03-06 23:01"), ("2020-03-11 05:15", "2020-03-11 06:11"),
                  ("2020-03-12 00:15", "2020-03-12 12:14"), ("2020-03-26 04:02", "2020-03-26 04:53"),
                  ("2020-03-27 07:12", "2020-03-27 11:39"), ("2020-03-28 07:19", "2020-03-28 08:50"),
                  ("2020-03-28 23:05", "2020-03-29 19:49"), ("2020-04-12 11:50", "2020-04-12 23:36"),
                  ("2020-04-29 03:25", "2020-04-29 04:03"), ("2020-05-13 13:43", "2020-05-14 01:18"),
                  ("2020-05-19 22:20", "2020-05-20 19:48"), ("2020-06-08 11:48", "2020-06-08 13:07"),
                  ("2020-03-09 07:25", "2020-03-09 07:54"))

COLS_TO_CLIP = ("TP2", "H1", "DV_pressure")
TRAIN_END = "2020-03-01"
VAL_END = "2020-04-15"
VAL2_END = "2020-06-01"
MAX_GAP = 60 # In seconds, defaults to 60 seconds.
GAP_DATASETS = "1D"
ANALOG_SENSORS = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
MIN_FROZEN = "5min"

# Load and clip the data.
df = utils.load_data(PATH)
df = utils.clip_columns(df, COLS_TO_CLIP, lower=0)

# Compare the signals before and after removing the frozen rows, around every frozen stretch.
frozen = utils.find_frozen(df, ANALOG_SENSORS, MIN_FROZEN)
run_numbers = (frozen!=frozen.shift()).cumsum() # Each run of frozen rows gets its own number
stretches = df.loc[frozen, "timestamp"].groupby(run_numbers[frozen]).agg(["min", "max"]) # First and last frozen row of every stretch

for first, last in zip(stretches["min"], stretches["max"]):
    start, end = first - pd.Timedelta("6h"), last + pd.Timedelta("6h") # Some normal operation on both sides
    before = gap_analysis.plot_signals(df, start=start, end=end, max_gap=MAX_GAP)
    before.suptitle(f"Before removing the frozen rows: {start} to {end}")
    after = gap_analysis.plot_signals(df[~frozen], start=start, end=end, max_gap=MAX_GAP)
    after.suptitle(f"After removing the frozen rows: {start} to {end}")
    plt.show()
exit()

period = ["2020-02-01 00:00:00", "2020-02-16 00:00:00",
          "2020-03-01 00:00:00", "2020-03-16 00:00:00",
          "2020-04-01 00:00:00", "2020-04-16 00:00:00",
          "2020-05-01 00:00:00", "2020-05-16 00:00:00",
          "2020-06-01 00:00:00", "2020-06-16 00:00:00",
          "2020-07-01 00:00:00", "2020-07-16 00:00:00",
          "2020-08-01 00:00:00", "2020-08-16 00:00:00",
          "2020-08-31 00:00:00"]
figure = gap_analysis.plot_signals(df, start="2020-03-01 00:00:00", end="2020-03-16 00:00:00", max_gap=MAX_GAP)
plt.show()
exit()
for date in zip(period[:-1], period[1:]):
    start = date[0]
    end = date[1]
    # figure = gap_analysis.plot_signals(df, start=start, end=end, max_gap=MAX_GAP, save_path=os.path.join(OUTPUT_DIR, "signals", f"{start.replace(":", "_")}_{end.replace(":", "_")}.png"))
    figure = gap_analysis.plot_signals(df, start=start, end=end, max_gap=MAX_GAP)
    plt.show()