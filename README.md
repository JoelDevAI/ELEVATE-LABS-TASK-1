# Task 1: Data Cleaning & Preprocessing (Penguins Dataset)

## Summary
Cleaned and preprocessed the Palmer Penguins dataset using Python, Pandas, Matplotlib, Seaborn, and scikit-learn.

## What Was Done
- Inspected dataset shape, data types, and missing entries across features.
- Filled missing values in `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, and `body_mass_g` using column medians, and filled `sex` using the mode.
- Mapped `species` to numeric codes and applied one-hot encoding to `island` and `sex`.
- Checked `body_mass_g` outliers using the IQR rule, generated `body_mass_outliers.png`, and filtered out extreme values.
- Scaled numerical features to `[0, 1]` with `MinMaxScaler` and exported `penguins_preprocessed.csv`.
