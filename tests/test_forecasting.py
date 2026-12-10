import numpy as np
import pandas as pd
import pytest

import forecasting as F


def make_df(days=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days)
    weekly = np.array([1.0, 1.0, 1.1, 1.1, 1.3, 1.8, 0.6])[dates.dayofweek]
    y = 1000 * weekly + rng.normal(0, 30, days)
    return pd.DataFrame({"order_date": dates, "sales": y})


def test_prepare_daily_fills_missing_days_with_zero():
    df = make_df(10).drop(index=[3])
    d = F.prepare_daily(df)
    assert len(d) == 10 and d.iloc[3] == 0


def test_wape():
    assert F.wape(np.array([100.0, 100.0]), np.array([90.0, 110.0])) == pytest.approx(0.1)


def test_weekday_pattern_is_learned():
    d = F.prepare_daily(make_df())
    pred = F.weekday_average(d, 7)
    assert len(pred) == 7 and np.all(pred > 0)


def test_baseline_models_beat_nothing_and_backtest_runs():
    d = F.prepare_daily(make_df())
    baselines = {k: v for k, v in F.MODELS.items() if k != "Prophet"}
    scores, _ = F.backtest(d, 30, 3, baselines)
    assert len(scores) == 3
    # the weekly pattern is strong, so the weekday model must beat the flat average
    assert scores["Weekday average (last 4 weeks)"] < scores["Recent average (last 28 days)"]


def test_too_little_data_raises():
    with pytest.raises(ValueError):
        F.choose_and_forecast(F.prepare_daily(make_df(10)))


def test_weekly_needs_12_weeks():
    with pytest.raises(ValueError):
        F.choose_and_forecast_weekly(F.prepare_daily(make_df(50)))
