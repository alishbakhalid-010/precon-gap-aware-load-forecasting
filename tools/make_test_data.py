"""Make FAKE files in PRECON's format to test the code without the real data.

Output goes to data/test_precon/. These numbers are invented: never report
them. Run the real study on PRECON only.

Usage:
  python tools/make_test_data.py
  PRECON_DIR=data/test_precon python run_all.py
"""
import os
import numpy as np
import pandas as pd

out = "data/test_precon"
os.makedirs(out, exist_ok=True)
for h in range(1, 4):
    rng = np.random.default_rng(h)
    idx = pd.date_range("2018-06-01", periods=120 * 1440, freq="1min")
    hr = np.asarray(idx.hour + idx.minute / 60)
    base = 0.25 + 0.5 * np.exp(-((hr - 22) ** 2) / 8) + 0.3 * np.exp(-((hr - 8) ** 2) / 4)
    base = base * (1 + 0.2 * rng.standard_normal(len(idx))).clip(0.3)
    pump = np.where((hr >= 19) & (hr < 19.75), 0.75, 0.0)
    iron = np.where((hr >= 20.5) & (hr < 21), 1.0, 0.0) * (rng.random(len(idx)) > 0.1)
    df = pd.DataFrame({"Date_Time": idx.strftime("%Y-%m-%d %H:%M:%S"),
                       "Usage_kW": base + pump + iron, "WP_kW": pump, "Iron_kW": iron})
    keep = np.ones(len(df), bool)
    for s in rng.choice(np.arange(40 * 1440, len(df) - 400), 30 + 15 * h, replace=False):
        keep[s:s + rng.integers(60, 360)] = False        # simulated outages
    df[keep].to_csv(f"{out}/House{h}.csv", index=False)
print(f"Wrote 3 FAKE houses to {out}/ (testing only)")
