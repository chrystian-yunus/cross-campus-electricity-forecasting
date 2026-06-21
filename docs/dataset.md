# Dataset Contract

This repository assumes the prepared dataset is already available and ready to use.

## Dataset Location

The main dataset is located at:

`data/processed/c1c2_to_c3/input48/`

## Required Files

- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_train.npz`
- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_val.npz`
- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_test.npz`
- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_train_metadata.csv`
- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_val_metadata.csv`
- `dg_c1c2_to_c3_sequence_input48_h6_weather_calendar_time_test_metadata.csv`
- `dg_c1c2_to_c3_scaler_config.json`

## Required NPZ Keys

- `X_electricity`
- `X_weather`
- `X_calendar_history`
- `X_calendar_future`
- `X_time_history`
- `X_time_future`
- `Y`

## Notes

- The current scope only covers the `input48` experiment.
- The loader assumes each split has a matching `npz` file and `metadata.csv`.
