# Data

`data2_complete.xlsx` holds the time series used for training and evaluation.

- The full series is on the **`Sheet1`** tab (the first tab is only a small sample).
- Columns (in order): **Time**, **Velocity**, **Nusselt**.
- Trailing `Max`/`Min` summary rows are ignored automatically by the loader
  (`transformer_encoder.data.load_arrays`).

The model uses `(Time, Velocity, Nusselt)` as inputs and predicts the **Nusselt**
number one step ahead.
