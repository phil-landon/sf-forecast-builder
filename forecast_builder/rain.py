"""Rain as the map shows it: the average in mm an hour since the previous
forecast time.

Models give rain as a running total since the start of the run (ECMWF
"tp", GFS "APCP" from hour 0), so the rain between two forecast times is
the difference of the two totals. An average over the time since the
last forecast catches showers that a rate at one moment would miss.
"""

import numpy as np


def previous_hour(hour):
    """The forecast time before [hour] (None at 0): every 3 hours to 48,
    then every 6 (models.forecast_hours)."""
    if hour <= 0:
        return None
    return hour - 3 if hour <= 48 else hour - 6


def rain_rate(total_now, total_before, hours):
    """Average rain in mm an hour between two forecast times, from the
    rain that has fallen since the start of the run at each (mm). Small
    negative differences (rounding in the model's files) read as dry."""
    return np.maximum((total_now - total_before) / float(hours), 0.0).astype(np.float32)
