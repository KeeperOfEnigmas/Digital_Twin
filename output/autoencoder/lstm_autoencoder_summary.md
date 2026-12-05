# Training Summary: lstm_autoencoder

Saved at 2026-12-05T18:46:23. Floats are rounded to 4 significant digits, the json has them in full.

## Results

| Name | Value |
|---|---|
| Epochs run | 100 |
| Best epoch | 90 |
| Best val loss | 0.02558 |
| Train loss at best | 0.002619 |
| Training time | 0 h 19 min 38 s |
| Mean epoch time | 11.8 s |
| Learning rate at best | 1.563e-05 |
| Learning rate cuts | 8 |

## Model

627,535 parameters.

| Layer | Type | Units | Activation | Input shape |
|---|---|---:|---|---|
| input_layer | InputLayer |  |  | (None, 180, 15) |
| encoder_lstm | LSTM | 256 | tanh | (None, 180, 15) |
| latent | Dense | 64 | relu | (None, 256) |
| repeat | RepeatVector | 180 |  | (None, 64) |
| decoder_lstm | LSTM | 256 | tanh | (None, 180, 64) |
| output | TimeDistributed(Dense) | 15 | linear | (None, 180, 256) |

The full Keras configuration of the model is under "architecture" in the json.

## Settings

| Name | Value |
|---|---|
| Analog sensors | TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current |
| Digital sensors | COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses |
| Train end | 2020-02-20 |
| Val end | 2020-03-04 |
| Val2 end | 2020-05-01 |
| Max gap | 60 |
| Window size | 180 |
| Stride | 6 |
| Gap between splits | 1D |
| Gap margin | 1h |
| Min frozen | 5min |
| Hidden units | 256 |
| Latent units | 64 |
| Epochs | 100 |
| Batch size | 256 |
| Initial learning rate | 0.001 |
| Lr factor | 0.5 |
| Lr patience | 5 |
| Min lr | 1e-06 |
| Earlystopping patience | 10 |
| N train rows theoretical | 144184 |
| N val rows theoretical | 85638 |
| N val2 rows theoretical | 398429 |
| N test rows theoretical | 871954 |

### Failures

| Start | End |
|---|---|
| 2020-04-18 00:00 | 2020-04-18 23:59 |
| 2020-05-29 23:30 | 2020-05-30 06:00 |
| 2020-06-05 10:00 | 2020-06-07 14:30 |
| 2020-07-15 14:30 | 2020-07-15 19:00 |

### Found failures

| Start | End |
|---|---|
| 2020-03-06 21:42 | 2020-03-06 23:01 |
| 2020-03-11 05:15 | 2020-03-11 06:11 |
| 2020-03-12 00:15 | 2020-03-12 12:14 |
| 2020-03-26 04:02 | 2020-03-26 04:53 |
| 2020-03-27 07:12 | 2020-03-27 11:39 |
| 2020-03-28 07:19 | 2020-03-28 08:50 |
| 2020-03-28 23:05 | 2020-03-29 19:49 |
| 2020-04-12 11:50 | 2020-04-12 23:36 |
| 2020-04-29 03:25 | 2020-04-29 04:03 |
| 2020-05-13 13:43 | 2020-05-14 01:18 |
| 2020-05-19 22:20 | 2020-05-20 19:48 |
| 2020-06-08 11:48 | 2020-06-08 13:07 |
| 2020-03-09 07:25 | 2020-03-09 07:54 |

### Analog units

| Name | Value |
|---|---|
| TP2 | bar |
| TP3 | bar |
| H1 | bar |
| DV_pressure | bar |
| Reservoirs | bar |
| Oil_temperature | $^\circ$C |
| Motor_current | A |

### Train

| Name | Value |
|---|---|
| N train rows | 3830400 |
| N windows | 21280 |
| Skipped pieces | 10 |
| Skipped percentage | 9.274 |

### Val

| Name | Value |
|---|---|
| N val rows | 79200 |
| N windows | 440 |
| Skipped pieces | 3 |
| Skipped percentage | 7.518 |

### Val2

| Name | Value |
|---|---|
| N val2 rows | 340200 |
| N windows | 1890 |
| Skipped pieces | 46 |
| Skipped percentage | 14.61 |

### Test

| Name | Value |
|---|---|
| N test rows | 722880 |
| N windows | 4016 |
| Skipped pieces | 84 |
| Skipped percentage | 17.1 |

## Optimizer at the Best Epoch

| Name | Value |
|---|---|
| Name | adam |
| Learning rate | 1.563e-05 |
| Weight decay | none |
| Clipnorm | none |
| Global clipnorm | 1 |
| Clipvalue | none |
| Use ema | False |
| Ema momentum | 0.99 |
| Ema overwrite frequency | none |
| Loss scale factor | none |
| Gradient accumulation steps | none |
| Beta 1 | 0.9 |
| Beta 2 | 0.999 |
| Epsilon | 1e-07 |
| Amsgrad | False |

## Versions

| Name | Value |
|---|---|
| Keras | 3.15.1 |
| Torch | 2.15.0+cu132 |
