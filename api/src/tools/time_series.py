"""Time-series forecasting tool — demand forecasting, trend prediction, seasonality.

Supports:
- ARIMA / SARIMAX for short-term forecasting
- Exponential smoothing (Holt-Winters)
- Decomposition (trend, seasonal, residual)
- Anomaly detection in time-series data
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def forecast_demand(
    time_series: list[dict[str, Any]],
    date_column: str = "date",
    value_column: str = "value",
    periods: int = 90,
    frequency: str = "D",
    include_seasonality: bool = True,
) -> dict[str, Any]:
    """Generate demand forecast using exponential smoothing.

    Args:
        time_series: List of dicts with date and value columns
        date_column: Name of the date field
        value_column: Name of the value field
        periods: Number of periods to forecast
        frequency: Time frequency ("D"=daily, "W"=weekly, "M"=monthly)
        include_seasonality: Whether to model seasonal patterns

    Returns:
        dict with forecast values, confidence intervals, and diagnostics
    """
    if not time_series or len(time_series) < 14:
        return {
            "forecast": [],
            "diagnostics": {"error": "Insufficient data (need >= 14 observations)"},
            "confidence": 0.3,
        }

    logger.info(f"Forecasting demand: {len(time_series)} observations, {periods} periods ahead")

    try:
        # Build pandas Series
        df = pd.DataFrame(time_series)
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column).set_index(date_column)
        series = df[value_column].astype(float)

        # Resample to regular frequency
        series = series.resample(frequency).sum().fillna(method="ffill")

        if len(series) < 14:
            return {
                "forecast": [],
                "diagnostics": {"error": "Insufficient data after resampling"},
                "confidence": 0.3,
            }

        # Use Holt-Winters exponential smoothing
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        seasonal_periods = _infer_seasonal_periods(frequency)

        if include_seasonality and len(series) >= 2 * seasonal_periods:
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            )
        else:
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal=None,
                initialization_method="estimated",
            )

        fitted = model.fit(optimized=True)
        forecast = fitted.forecast(periods)

        # Confidence intervals (approximation using residual std)
        residuals = fitted.resid
        std_resid = float(residuals.std())

        forecast_values = []
        for i, (date, value) in enumerate(forecast.items()):
            ci_width = std_resid * 1.96 * np.sqrt(1 + i * 0.01)
            forecast_values.append({
                "date": date.isoformat(),
                "forecast": round(float(value), 2),
                "lower_ci": round(float(value) - ci_width, 2),
                "upper_ci": round(float(value) + ci_width, 2),
            })

        # Diagnostics
        mape = float(np.mean(np.abs(residuals / series.replace(0, np.nan).dropna())) * 100)
        confidence = max(0.5, min(0.95, 1.0 - mape / 100))

        return {
            "forecast": forecast_values,
            "diagnostics": {
                "model": "Holt-Winters Exponential Smoothing",
                "observations": len(series),
                "frequency": frequency,
                "seasonal_periods": seasonal_periods if include_seasonality else None,
                "mape_pct": round(mape, 2),
                "residual_std": round(std_resid, 2),
                "trend_direction": "increasing" if forecast.iloc[-1] > forecast.iloc[0] else "decreasing",
            },
            "confidence": round(confidence, 3),
        }

    except Exception as e:
        logger.error(f"Forecasting failed: {e}")
        return {
            "forecast": [],
            "diagnostics": {"error": str(e), "model": "Holt-Winters"},
            "confidence": 0.3,
        }


def detect_anomalies(
    time_series: list[dict[str, Any]],
    date_column: str = "date",
    value_column: str = "value",
    sensitivity: float = 2.0,
) -> dict[str, Any]:
    """Detect anomalies in time-series data using statistical methods.

    Args:
        time_series: List of dicts with date and value columns
        date_column: Name of the date field
        value_column: Name of the value field
        sensitivity: Z-score threshold (lower = more sensitive)

    Returns:
        dict with detected anomalies and statistics
    """
    if not time_series or len(time_series) < 7:
        return {"anomalies": [], "statistics": {"error": "Insufficient data"}}

    logger.info(f"Detecting anomalies: {len(time_series)} observations, sensitivity={sensitivity}")

    try:
        df = pd.DataFrame(time_series)
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column)
        values = df[value_column].astype(float).values

        # Rolling statistics (window = 7 for weekly patterns)
        window = min(7, len(values) // 3)
        rolling_mean = pd.Series(values).rolling(window=window, center=True).mean().fillna(method="bfill").fillna(method="ffill")
        rolling_std = pd.Series(values).rolling(window=window, center=True).std().fillna(method="bfill").fillna(method="ffill")

        # Z-scores
        z_scores = np.abs((values - rolling_mean.values) / np.maximum(rolling_std.values, 1e-10))

        # Detect anomalies
        anomalies = []
        for i, (z, val) in enumerate(zip(z_scores, values)):
            if z > sensitivity:
                anomalies.append({
                    "date": df.iloc[i][date_column].isoformat() if hasattr(df.iloc[i][date_column], "isoformat") else str(df.iloc[i][date_column]),
                    "value": round(float(val), 2),
                    "expected": round(float(rolling_mean.iloc[i]), 2),
                    "z_score": round(float(z), 2),
                    "direction": "above" if val > rolling_mean.iloc[i] else "below",
                    "severity": "high" if z > sensitivity * 1.5 else "medium",
                })

        return {
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "statistics": {
                "total_observations": len(values),
                "mean": round(float(np.mean(values)), 2),
                "std": round(float(np.std(values)), 2),
                "sensitivity_threshold": sensitivity,
                "anomaly_rate_pct": round(len(anomalies) / len(values) * 100, 2),
            },
        }

    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        return {"anomalies": [], "statistics": {"error": str(e)}}


def decompose_series(
    time_series: list[dict[str, Any]],
    date_column: str = "date",
    value_column: str = "value",
    frequency: str = "D",
) -> dict[str, Any]:
    """Decompose time-series into trend, seasonal, and residual components.

    Args:
        time_series: List of dicts with date and value columns
        date_column: Name of the date field
        value_column: Name of the value field
        frequency: Time frequency

    Returns:
        dict with decomposed components
    """
    if not time_series or len(time_series) < 14:
        return {"components": {}, "error": "Insufficient data for decomposition"}

    try:
        from statsmodels.tsa.seasonal import seasonal_decompose

        df = pd.DataFrame(time_series)
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column).set_index(date_column)
        series = df[value_column].astype(float).resample(frequency).sum().fillna(method="ffill")

        period = _infer_seasonal_periods(frequency)

        if len(series) < 2 * period:
            period = max(2, len(series) // 4)

        result = seasonal_decompose(series, model="additive", period=period)

        return {
            "components": {
                "trend": [
                    {"date": d.isoformat(), "value": round(float(v), 2)}
                    for d, v in result.trend.dropna().items()
                ],
                "seasonal": [
                    {"date": d.isoformat(), "value": round(float(v), 2)}
                    for d, v in result.seasonal.dropna().items()
                ],
                "residual": [
                    {"date": d.isoformat(), "value": round(float(v), 2)}
                    for d, v in result.resid.dropna().items()
                ],
            },
            "diagnostics": {
                "period": period,
                "frequency": frequency,
                "observations": len(series),
                "seasonal_strength": round(float(1 - result.resid.dropna().var() / (result.seasonal + result.resid).dropna().var()), 3),
            },
        }

    except Exception as e:
        logger.error(f"Decomposition failed: {e}")
        return {"components": {}, "error": str(e)}


def _infer_seasonal_periods(frequency: str) -> int:
    """Infer seasonal period from frequency string."""
    freq_map = {
        "D": 7,    # Weekly seasonality
        "W": 52,   # Yearly seasonality
        "M": 12,   # Yearly seasonality
        "H": 24,   # Daily seasonality
        "Q": 4,    # Yearly seasonality
    }
    return freq_map.get(frequency, 7)
