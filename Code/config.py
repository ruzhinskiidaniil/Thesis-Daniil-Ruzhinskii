# config.py

# Shared sample boundaries, inclusive.
training_sample_start_date = "2008-09-05"
training_sample_end_date = "2025-10-31"

forecast_sample_start_date = "2025-11-03"
forecast_sample_end_date = "2026-10-30"

# Standardized model clock.
model_periods_per_year = 260

# Yield maturities, ordered from shortest to longest.
maturity_months = {
    "3M": 3,
    "6M": 6,
    "1Y": 12,
    "2Y": 24,
    "3Y": 36,
    "4Y": 48,
    "5Y": 60,
    "6Y": 72,
    "7Y": 84,
    "8Y": 96,
    "9Y": 108,
    "10Y": 120,
    "15Y": 180,
    "20Y": 240,
    "30Y": 360,
}

estimation_maturity_labels = list(maturity_months)

inversion_maturity_labels = ["3M", "2Y", "10Y"]

inversion_maturity_months = [
    maturity_months[label]
    for label in inversion_maturity_labels
]

# Set difference identifies the remaining maturities.
measurement_error_maturity_set = (
    set(estimation_maturity_labels)
    - set(inversion_maturity_labels)
)

# Preserve maturity ordering for DataFrame and matrix columns.
measurement_error_maturity_labels = [
    label
    for label in estimation_maturity_labels
    if label in measurement_error_maturity_set
]