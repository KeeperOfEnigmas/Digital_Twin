# Mean Baseline: Threshold on the Mahalanobis Distance, Evaluated on Val2

## Settings

| Setting | Value |
|---|---|
| Reconstruction | Mean of every window |
| Quantile of the held-out val distances | 99% |
| Blocks of val | 5 |
| Threshold | 10.77 $\sigma$ |

## Window by window

A window is a failure if it overlaps a reported failure, and an alarm if its score is above the threshold.

| | Predicted normal | Predicted failure (alarm) |
|---|---:|---:|
| **Reported normal** | 1720 (TN) | 13 (FP, false alarms) |
| **Reported failure** | 5 (FN, missed) | 152 (TP) |

| Metric | Value | Meaning |
|---|---:|---|
| Precision | 0.921 | Share of the alarms that are failures: TP/(TP + FP) |
| Recall | 0.968 | Share of the failure windows with an alarm: TP/(TP + FN) |
| F1 | 0.944 | Precision and recall in one number |
| False alarm rate | 0.75% | Share of the normal windows with an alarm: FP/(FP + TN) |
| False alarms per day | 0.36 | False alarm windows per day of normal operation |

## Failure by failure

| Metric | Value | Meaning |
|---|---:|---|
| Failures detected | 11 of 11 | Failures with at least one alarm, out of the failures with any window |
| False alarm episodes | 9 | Runs of alarms that touch no failure |

First alarm of each detected failure, in the order of the failure list, in hours from its reported start (negative: before it):

| Detected failure | First alarm (h) |
|---:|---:|
| 1 | +1.40 |
| 2 | +0.11 |
| 3 | +0.03 |
| 4 | -0.11 |
| 5 | +0.11 |
| 6 | +0.20 |
| 7 | -0.62 |
| 8 | +1.01 |
| 9 | -0.14 |
| 10 | -0.16 |
| 11 | +0.03 |
