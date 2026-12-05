# Threshold on the Mahalanobis Distance, Evaluated on Val2

## Settings

| Setting | Value |
|---|---|
| Quantile of the held-out val distances | 99% |
| Blocks of val | 5 |
| Threshold | 16.62 $\sigma$ |

## Window by window

A window is a failure if it overlaps a reported failure, and an alarm if its score is above the threshold.

| | Predicted normal | Predicted failure (alarm) |
|---|---:|---:|
| **Reported normal** | 1728 (TN) | 5 (FP, false alarms) |
| **Reported failure** | 6 (FN, missed) | 151 (TP) |

| Metric | Value | Meaning |
|---|---:|---|
| Precision | 0.968 | Share of the alarms that are failures: TP/(TP + FP) |
| Recall | 0.962 | Share of the failure windows with an alarm: TP/(TP + FN) |
| F1 | 0.965 | Precision and recall in one number |
| False alarm rate | 0.29% | Share of the normal windows with an alarm: FP/(FP + TN) |
| False alarms per day | 0.14 | False alarm windows per day of normal operation |

## Failure by failure

| Metric | Value | Meaning |
|---|---:|---|
| Failures detected | 11 of 11 | Failures with at least one alarm, out of the failures with any window |
| False alarm episodes | 3 | Runs of alarms that touch no failure |

First alarm of each detected failure, in the order of the failure list, in hours from its reported start (negative: before it):

| Detected failure | First alarm (h) |
|---:|---:|
| 1 | +1.40 |
| 2 | +0.11 |
| 3 | +0.03 |
| 4 | -0.11 |
| 5 | +0.11 |
| 6 | +0.20 |
| 7 | -0.12 |
| 8 | +1.01 |
| 9 | -0.14 |
| 10 | -0.16 |
| 11 | +0.03 |
