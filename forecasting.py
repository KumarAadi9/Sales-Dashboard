"""Sales forecasting: compare simple models with Prophet and use the one
that makes the smallest error on recent history.

No Streamlit code here, so everything can be tested on its own.
"""
import numpy as np
import pandas as pd

HORIZON = 30          # days to forecast
MIN_DAYS = 30         # below this we do not forecast at all


def prepare_daily(df, date_col="order_date", value_col="sales"):
    """Daily total sales. Days with no orders count as 0 sales."""
    s = df.groupby(df[date_col].dt.normalize())[value_col].sum().sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full, fill_value=0.0).astype(float)


# ---------- models: each takes a daily Series and returns `h` numbers ----------

def seasonal_naive(train, h):
    """Repeat the last 7 days."""
    last = train.iloc[-7:].to_numpy()
    return np.resize(last, h)


def weekday_average(train, h):
    """For each weekday, average of its last 4 values."""
    out = []
    for i in range(1, h + 1):
        day = train.index[-1] + pd.Timedelta(days=i)
        same = train[train.index.dayofweek == day.dayofweek].iloc[-4:]
        out.append(same.mean())
    return np.array(out)


def recent_mean(train, h):
    """Average of the last 28 days, flat."""
    return np.full(h, train.iloc[-28:].mean())


def prophet_model(train, h):
    """Prophet. Yearly pattern only when there are 2+ years of data."""
    import logging
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    yearly = len(train) >= 730
    m = Prophet(yearly_seasonality=yearly, weekly_seasonality=True,
                daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    fc = m.predict(m.make_future_dataframe(periods=h)).iloc[-h:]
    return fc["yhat"].to_numpy(), fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy()


MODELS = {
    "Seasonal naive (repeat last week)": seasonal_naive,
    "Weekday average (last 4 weeks)": weekday_average,
    "Recent average (last 28 days)": recent_mean,
    "Prophet": prophet_model,
}


def _point(model, train, h):
    out = model(train, h)
    return out[0] if isinstance(out, tuple) else out


def wape(actual, forecast):
    """Weighted absolute percentage error: sum|error| / sum|actual|."""
    denom = np.abs(actual).sum()
    return float(np.abs(actual - forecast).sum() / denom) if denom else float("nan")


def backtest(daily, h=HORIZON, folds=3, models=None):
    """Rolling-origin test. Each fold hides the last `h` days (then earlier
    blocks), trains on what came before, and scores the forecast.
    Returns ({model: mean WAPE}, {model: list of residuals actual-forecast}).
    """
    models = models or MODELS
    min_train = 60
    folds = max(0, min(folds, (len(daily) - min_train) // h))
    scores = {k: [] for k in models}
    resid = {k: [] for k in models}
    for f in range(folds):
        end = len(daily) - f * h
        train, test = daily.iloc[: end - h], daily.iloc[end - h: end]
        for name, fn in models.items():
            try:
                pred = _point(fn, train, h)
            except Exception:
                continue
            scores[name].append(wape(test.to_numpy(), pred))
            resid[name].extend((test.to_numpy() - pred).tolist())
    mean = {k: float(np.nanmean(v)) for k, v in scores.items() if v}
    return mean, resid


def choose_and_forecast(daily, h=HORIZON, folds=3):
    """Pick the model with the lowest backtest WAPE and forecast `h` days.

    Returns a dict: forecast (DataFrame ds, yhat, lower, upper), best,
    scores (WAPE per model), folds_used.
    """
    if len(daily) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} days of data.")
    scores, resid = backtest(daily, h, folds)
    if scores:
        best = min(scores, key=scores.get)
    else:   # too little history to test: use the safest simple model
        best = "Weekday average (last 4 weeks)"
    out = MODELS[best](daily, h)
    dates = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=h)
    if isinstance(out, tuple):
        yhat, lo, hi = out
    else:
        yhat = out
        r = np.array(resid.get(best) or [0.0])
        lo, hi = yhat + np.percentile(r, 10), yhat + np.percentile(r, 90)
    fc = pd.DataFrame({"ds": dates, "yhat": np.clip(yhat, 0, None),
                       "lower": np.clip(lo, 0, None), "upper": np.clip(hi, 0, None)})
    return {"forecast": fc, "best": best, "scores": scores,
            "folds_used": len(next(iter(resid.values()), [])) // h if resid else 0}


# ---------- weekly mode: much less noisy than daily ----------

def to_weekly(daily):
    """Weekly totals (weeks end on Sunday). Drops the last week if partial."""
    w = daily.resample("W").sum()
    if daily.index[-1].dayofweek != 6:
        w = w.iloc[:-1]
    return w


def _w_recent4(t, h):
    return np.full(h, t.iloc[-4:].mean())


def _w_recent8(t, h):
    return np.full(h, t.iloc[-8:].mean())


def _w_prophet(t, h):
    import logging
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    m = Prophet(yearly_seasonality=len(t) >= 104, weekly_seasonality=False,
                daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": t.index, "y": t.values}))
    fc = m.predict(m.make_future_dataframe(periods=h, freq="W")).iloc[-h:]
    return fc["yhat"].to_numpy(), fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy()


WEEKLY_MODELS = {
    "Recent average (last 4 weeks)": _w_recent4,
    "Recent average (last 8 weeks)": _w_recent8,
    "Prophet": _w_prophet,
}


def choose_and_forecast_weekly(daily, h=4, folds=4):
    """Same idea as choose_and_forecast, but on weekly totals."""
    w = to_weekly(daily)
    if len(w) < 12:
        raise ValueError("Need at least 12 full weeks for a weekly forecast.")
    scores, resid = {}, {}
    n = max(1, min(folds, (len(w) - 8) // h))
    tmp = {k: [] for k in WEEKLY_MODELS}
    resid = {k: [] for k in WEEKLY_MODELS}
    for f in range(n):
        end = len(w) - f * h
        tr, te = w.iloc[: end - h], w.iloc[end - h: end]
        for name, fn in WEEKLY_MODELS.items():
            try:
                p = _point(fn, tr, h)
            except Exception:
                continue
            tmp[name].append(wape(te.to_numpy(), p))
            resid[name].extend((te.to_numpy() - p).tolist())
    scores = {k: float(np.nanmean(v)) for k, v in tmp.items() if v}
    best = min(scores, key=scores.get)
    out = WEEKLY_MODELS[best](w, h)
    dates = pd.date_range(w.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W")
    if isinstance(out, tuple):
        yhat, lo, hi = out
    else:
        yhat = out
        r = np.array(resid[best] or [0.0])
        lo, hi = yhat + np.percentile(r, 10), yhat + np.percentile(r, 90)
    fc = pd.DataFrame({"ds": dates, "yhat": np.clip(yhat, 0, None),
                       "lower": np.clip(lo, 0, None), "upper": np.clip(hi, 0, None)})
    return {"forecast": fc, "best": best, "scores": scores, "history": w, "folds_used": n}
