"""Forecast models and the two evaluation protocols.

Models (1 hour ahead, 15-minute data):
  persistence    : forecast = latest observed value
  seasonal naive : forecast = value at the same time yesterday
  linear         : least-squares regression on recent lags + same time yesterday

Evaluation protocols:
  naive     : missing slots are dropped and rows are treated as if they were
              consecutive, so a "lag" or "yesterday" can silently reach across
              a gap. This is the common shortcut.
  gap-aware : a test point is used only if its target and every input lie in
              the same continuous segment, so no gap is ever bridged.
"""
import numpy as np
import pandas as pd
import config

H, DAY, LAGS = config.HORIZON, config.DAY, config.LAGS
NEEDED = LAGS + [DAY - H]


def _features(y):
    X = pd.DataFrame({f"lag{l}": y.shift(l) for l in LAGS})
    X["day"] = y.shift(DAY - H)      # same clock time as the target, one day earlier
    return X, y.shift(-H)


def gap_aware_set(y, seg):
    X, t = _features(y)
    valid = seg.shift(-H) >= 0
    for l in NEEDED:
        valid &= seg.shift(l) == seg.shift(-H)
    X, t = X[valid], t[valid]
    ok = X.notna().all(axis=1) & t.notna()
    return X[ok], t[ok]


def naive_set(y):
    v = y.dropna()                   # gaps removed, rows treated as consecutive
    X, t = _features(v)
    ok = X.notna().all(axis=1) & t.notna()
    return X[ok], t[ok]


def evaluate(X, t, split_time):
    tr, te = X.index < split_time, X.index >= split_time
    if tr.sum() < 200 or te.sum() < 50:
        return None
    A = np.column_stack([X[tr].values, np.ones(tr.sum())])
    coef, *_ = np.linalg.lstsq(A, t[tr].values, rcond=None)
    pred_lin = np.column_stack([X[te].values, np.ones(te.sum())]) @ coef
    truth = t[te].values
    mae = {
        "persistence": np.mean(np.abs(X.loc[te, "lag0"].values - truth)),
        "seasonal_naive": np.mean(np.abs(X.loc[te, "day"].values - truth)),
        "linear": np.mean(np.abs(pred_lin - truth)),
    }
    return {
        "n_test": int(te.sum()),
        "mae_persistence_kw": mae["persistence"],
        "mae_seasonal_kw": mae["seasonal_naive"],
        "mae_linear_kw": mae["linear"],
        # skill = % improvement in MAE over persistence (positive = better)
        "skill_linear_pct": 100 * (1 - mae["linear"] / mae["persistence"]),
        "skill_seasonal_pct": 100 * (1 - mae["seasonal_naive"] / mae["persistence"]),
        "_pred": pred_lin, "_truth": truth, "_index": X.index[te],
        "_persist": X.loc[te, "lag0"].values,
    }


def split_time(index):
    return index[0] + config.TRAIN_FRACTION * (index[-1] - index[0])
