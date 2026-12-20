"""Load PRECON house files, resample to 15 minutes and label data gaps.

A slot is marked missing when too few 1-minute readings exist for it.
Gaps of up to MAX_GAP_FILL slots are interpolated; longer gaps stay missing.
Every run of non-missing slots gets a segment number; missing slots get -1.
"""
import glob
import os
import re
import numpy as np
import pandas as pd
import config

TIME_CANDIDATES = ["Date_Time", "DateTime", "Date Time", "Timestamp", "timestamp", "time"]


def house_files():
    files = glob.glob(os.path.join(config.DATA_DIR, "House*.csv"))
    files = sorted(files, key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
    if not files:
        raise SystemExit(f"No House*.csv files found in {config.DATA_DIR}. See data/README.md.")
    return files


def house_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def _time_column(cols):
    for c in TIME_CANDIDATES:
        if c in cols:
            return c
    for c in cols:
        if "date" in c.lower() or "time" in c.lower():
            return c
    raise ValueError(f"No timestamp column found among {list(cols)[:10]}")


def load_raw(path):
    df = pd.read_csv(path)
    tcol = _time_column(df.columns)
    df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
    df = df.dropna(subset=[tcol]).set_index(tcol).sort_index()
    df = df[~df.index.duplicated()]
    df = df.select_dtypes("number")
    if config.TOTAL_COL not in df.columns:
        raise ValueError(f"{path}: column {config.TOTAL_COL} not found; edit TOTAL_COL in config.py")
    return df


def frozen_mask(raw):
    """True for minutes inside an outage: reading frozen and near zero."""
    u = raw[config.TOTAL_COL]
    same = u.diff().eq(0)
    flat = same | same.shift(-1, fill_value=False)      # include each run's first minute
    run = (flat != flat.shift()).cumsum()
    run_len = flat.groupby(run).transform("sum")
    return (flat & (run_len >= config.FROZEN_MIN_MINUTES) & (u < config.FROZEN_MAX_KW)) | u.isna()


def fill_short_gaps(s, limit):
    """Interpolate only NaN runs no longer than `limit` slots."""
    isn = s.isna()
    run = (isn != isn.shift()).cumsum()
    run_len = isn.groupby(run).transform("sum")
    interp = s.interpolate(limit_area="inside")
    out = s.copy()
    mask = isn & (run_len <= limit)
    out[mask] = interp[mask]
    return out


def segment_ids(s):
    ok = s.notna()
    seg = (ok != ok.shift()).cumsum()
    seg[~ok] = -1
    return seg


def to_slots(raw, mask_outages=True):
    """mask_outages=False keeps frozen outage readings as if they were real
    consumption, which is what happens when PRECON is used as recorded."""
    if mask_outages:
        raw = raw.mask(frozen_mask(raw), axis=0)
    step = raw.index.to_series().diff().median()
    expected = pd.Timedelta(config.RESAMPLE) / step
    counts = raw[config.TOTAL_COL].resample(config.RESAMPLE).count()
    slots = raw.resample(config.RESAMPLE).mean()
    slots[counts < config.MIN_COVERAGE * expected] = np.nan
    full = pd.date_range(slots.index[0], slots.index[-1], freq=config.RESAMPLE)
    slots = slots.reindex(full)
    slots = slots.apply(lambda c: fill_short_gaps(c, config.MAX_GAP_FILL))
    slots["segment"] = segment_ids(slots[config.TOTAL_COL])
    return slots


def load_house(path, mask_outages=True):
    return to_slots(load_raw(path), mask_outages)


def load_house_both(path):
    raw = load_raw(path)
    return to_slots(raw, True), to_slots(raw, False)


def completeness(slots):
    y = slots[config.TOTAL_COL]
    seg = slots["segment"]
    lens = seg[seg >= 0].value_counts()
    return {
        "days": round((y.index[-1] - y.index[0]).total_seconds() / 86400, 1),
        "missing_pct": round(100 * y.isna().mean(), 2),
        "n_segments": int(len(lens)),
        "median_segment_h": round(float(lens.median()) * config.SLOT_H, 1) if len(lens) else 0.0,
    }
