"""Study 2: controlled gap injection.

Real gaps differ house to house, so Study 1 cannot isolate their effect.
Here we take each house's longest continuous stretch (no gaps), measure the
"true" skill on it, then delete random 1 to 6 hour blocks (like load-shedding)
until a target share of data is missing, and measure skill again with both
protocols, plus a third where the gap is written as a frozen near-zero
reading, the way PRECON records outages. Bias = measured minus true skill.

Outputs: results/gap_injection.csv, results/fig3_gap_injection.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from load_precon import house_files, house_name, load_house, segment_ids
from models import gap_aware_set, naive_set, evaluate, split_time


def inject(y, fraction, rng):
    y = y.copy()
    target = int(fraction * len(y))
    removed = 0
    lo, hi = config.GAP_LEN_SLOTS
    while removed < target:
        L = int(rng.integers(lo, hi + 1))
        s = int(rng.integers(config.DAY, len(y) - L))   # keep first day intact
        removed += int(y.iloc[s:s + L].notna().sum())
        y.iloc[s:s + L] = np.nan
    return y


def main():
    rows = []
    for path in house_files():
        name = house_name(path)
        slots = load_house(path)
        y, seg = slots[config.TOTAL_COL], slots["segment"]
        lens = seg[seg >= 0].value_counts()
        if lens.empty or lens.max() < config.MIN_CLEAN_DAYS * config.DAY:
            continue
        clean = y[seg == lens.idxmax()]
        clean_seg = pd.Series(0, index=clean.index)
        st = split_time(clean.index)
        truth = evaluate(*gap_aware_set(clean, clean_seg), st)
        if truth is None:
            continue
        rng = np.random.default_rng(int("".join(filter(str.isdigit, name)) or 0))
        for f in config.GAP_FRACTIONS:
            for rep in range(config.INJECTION_REPEATS):
                g = inject(clean, f, rng)
                aware = evaluate(*gap_aware_set(g, segment_ids(g)), st)
                naive = evaluate(*naive_set(g), st)
                # PRECON-style recording: outage written as a frozen near-zero value
                recorded = evaluate(*naive_set(g.fillna(0.005)), st)
                if aware is None or naive is None or recorded is None:
                    continue
                rows.append({"house": name, "gap_fraction": f, "repeat": rep,
                             "true_skill": truth["skill_linear_pct"],
                             "recorded_bias_pp": recorded["skill_linear_pct"] - truth["skill_linear_pct"],
                             "naive_bias_pp": naive["skill_linear_pct"] - truth["skill_linear_pct"],
                             "aware_bias_pp": aware["skill_linear_pct"] - truth["skill_linear_pct"]})
        print(f"{name}: clean stretch {lens.max() * config.SLOT_H / 24:.0f} days, "
              f"true skill {truth['skill_linear_pct']:.1f}%")

    if not rows:
        print(f"No house has a {config.MIN_CLEAN_DAYS}-day continuous stretch; lower MIN_CLEAN_DAYS.")
        return
    df = pd.DataFrame(rows)
    df.to_csv("results/gap_injection.csv", index=False)
    g = df.groupby("gap_fraction")[["recorded_bias_pp", "naive_bias_pp", "aware_bias_pp"]]
    mean, sd = g.mean(), g.std()
    lines = [f"Houses used: {df.house.nunique()}",
             "Error in reported skill (pp), mean ± sd across houses and repeats",
             "Gap share | as recorded     | drop and join   | gap-aware"]
    for f in mean.index:
        lines.append(f"{100*f:>8.0f}% | " + " | ".join(
            f"{mean.loc[f, c]:+6.2f} ± {sd.loc[f, c]:5.2f}" for c in ["recorded_bias_pp", "naive_bias_pp", "aware_bias_pp"]))
    text = "\n".join(lines)
    print("\n" + text)
    open("results/gap_injection_summary.txt", "w").write(text + "\n")

    x = 100 * mean.index.values
    plt.figure(figsize=(6, 3.8))
    plt.errorbar(x, mean.recorded_bias_pp, sd.recorded_bias_pp, marker="^", capsize=3, label="as recorded")
    plt.errorbar(x, mean.naive_bias_pp, sd.naive_bias_pp, marker="o", capsize=3, label="drop and join")
    plt.errorbar(x, mean.aware_bias_pp, sd.aware_bias_pp, marker="s", capsize=3, label="gap-aware")
    plt.axhline(0, color="k", lw=0.6)
    plt.xlabel("Share of data removed (%)"); plt.ylabel("Error in reported skill (pp)")
    plt.title("Controlled gap injection: bias in reported skill")
    plt.legend(); plt.tight_layout()
    plt.savefig("results/fig3_gap_injection.png", dpi=150); plt.close()
    print("Saved results/gap_injection.csv, gap_injection_summary.txt, fig3")


if __name__ == "__main__":
    main()
