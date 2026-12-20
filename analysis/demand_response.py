"""Study 3: demand response with measured appliance data.

For every complete day in every house, each flexible appliance's measured
profile (water pump, iron, laundry) is moved as a block to the start time
that minimises energy cost, within the hours a household would accept.
Ties are broken by lower household peak, then by the smallest move.
Results are reported per house and for all houses combined, which shows
the effect a group of homes on one feeder would have.

Outputs: results/demand_response_by_house.csv, results/fig4_community_profile.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from load_precon import house_files, house_name, load_house

S, SH = config.DAY, config.SLOT_H
HOUR = (np.arange(S) * SH).astype(int)
PEAK = np.isin(HOUR, list(config.PEAK_HOURS))
PRICE = np.where(PEAK, config.PEAK_RATE, config.OFF_PEAK_RATE)


def runs_of(mask):
    """List of (start, end) index pairs for each run of True values."""
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(idx[::2], idx[1::2]))


def shift_day(base, flex):
    """flex: list of (profile, earliest_h, latest_h). Returns new total profile.

    Each appliance's standby draw stays where it is. Every separate run of
    the appliance (e.g. each time the pump switches on) that overlaps peak
    hours is moved on its own to the cheapest start inside the allowed
    window, without overlapping the appliance's other runs. Ties go to the
    lower household peak, then the smallest move. Runs outside peak stay.
    """
    total = base.copy()
    for p, lo, hi in flex:
        standby = np.percentile(p, 10)
        e = np.clip(p - standby, 0, None)
        total += standby
        if e.sum() * SH < config.MIN_DAILY_KWH:
            total += e
            continue
        lo_s, hi_s = int(lo / SH), int(hi / SH)
        events = runs_of(e > config.ACTIVE_KW)
        in_events = np.zeros(S, bool)
        for a, b in events:
            in_events[a:b] = True
        total += np.where(in_events, 0, e)            # small leftovers stay put
        occupied = np.zeros(S, bool)
        movable = [(a, b) for a, b in events if PEAK[a:b].any()]
        for a, b in events:
            if (a, b) not in movable:
                total[a:b] += e[a:b]; occupied[a:b] = True
        for a, b in sorted(movable, key=lambda ev: -e[ev[0]:ev[1]].sum()):
            seg, L = e[a:b], b - a
            best, best_key = a, None
            for s in range(0, S - L + 1):
                if s != a and (s < lo_s or s + L > hi_s or occupied[s:s + L].any()):
                    continue
                if s == a and occupied[s:s + L].any():
                    continue
                key = ((seg * PRICE[s:s + L]).sum(), (total[s:s + L] + seg).max(), abs(s - a))
                if best_key is None or key < best_key:
                    best, best_key = s, key
            total[best:best + L] += seg
            occupied[best:best + L] = True
    return total


def main():
    rows, before_all, after_all = [], [], []
    for path in house_files():
        name = house_name(path)
        slots = load_house(path)
        cols = [c for c in config.FLEXIBLE if c in slots.columns]
        for c in list(cols):
            daily = slots[c].clip(lower=0).mean() * 24
            if daily > config.MAX_FLEX_DAILY_KWH:
                print(f"{name}: {c} averages {daily:.1f} kWh/day, treated as a whole circuit and excluded")
                cols.remove(c)
        if not cols:
            continue
        need = [config.TOTAL_COL] + cols
        slots["date"] = slots.index.date
        before, after = [], []
        for _, d in slots.groupby("date"):
            if len(d) != S or d[need].isna().any().any():
                continue
            total = d[config.TOTAL_COL].values
            flex = [(d[c].clip(lower=0).values, *config.FLEXIBLE[c][1:]) for c in cols]
            base = total - sum(f[0] for f in flex)
            before.append(total)
            after.append(shift_day(base, flex))
        if len(before) < 7:
            continue
        b, a = np.array(before), np.array(after)
        cost_b, cost_a = (b * SH * PRICE).sum(1), (a * SH * PRICE).sum(1)
        pk_b, pk_a = (b[:, PEAK] * SH).sum(1), (a[:, PEAK] * SH).sum(1)
        rows.append({"house": name, "days": len(b),
                     "flexible_appliances": ", ".join(config.FLEXIBLE[c][0] for c in cols),
                     "peak_kwh_day_before": pk_b.mean(), "peak_kwh_day_after": pk_a.mean(),
                     "peak_energy_cut_pct": 100 * (1 - pk_a.sum() / pk_b.sum()) if pk_b.sum() else 0,
                     "max_kw_before": b.max(1).mean(), "max_kw_after": a.max(1).mean(),
                     "cost_cut_pct": 100 * (1 - cost_a.sum() / cost_b.sum())})
        before_all.append(b.mean(0)); after_all.append(a.mean(0))
        print(f"{name}: {len(b)} days, peak-hour energy cut {rows[-1]['peak_energy_cut_pct']:.1f}%")

    if not rows:
        print("No house has flexible appliance columns with 7+ complete days.")
        return
    df = pd.DataFrame(rows).round(3)
    df.to_csv("results/demand_response_by_house.csv", index=False)
    cb, ca = np.sum(before_all, 0), np.sum(after_all, 0)   # sum of average house profiles
    lines = [f"Houses with flexible appliance data: {len(df)}",
             f"Median peak-hour energy cut per house: {df.peak_energy_cut_pct.median():.1f}%",
             f"Median cost cut per house (placeholder tariff): {df.cost_cut_pct.median():.1f}%",
             f"Combined houses, average peak-hour demand: {cb[PEAK].mean():.2f} -> {ca[PEAK].mean():.2f} kW "
             f"({100*(1-ca[PEAK].mean()/cb[PEAK].mean()):.1f}% lower)",
             f"Combined houses, highest average slot: {cb.max():.2f} -> {ca.max():.2f} kW"]
    text = "\n".join(lines)
    print("\n" + text)
    open("results/demand_response_summary.txt", "w").write(text + "\n")

    x = np.arange(S) * SH
    plt.figure(figsize=(9, 3.6))
    for h in config.PEAK_HOURS:
        plt.axvspan(h, h + 1, color="orange", alpha=0.15, lw=0)
    plt.plot(x, cb, label="measured")
    plt.plot(x, ca, label="with appliance shifting")
    plt.xlim(0, 24); plt.xlabel("Hour of day"); plt.ylabel("Combined load (kW)")
    plt.title(f"Average daily load of {len(df)} houses combined (orange: peak hours)")
    plt.legend(); plt.tight_layout()
    plt.savefig("results/fig4_community_profile.png", dpi=150); plt.close()
    print("Saved results/demand_response_by_house.csv, demand_response_summary.txt, fig4")


if __name__ == "__main__":
    main()
