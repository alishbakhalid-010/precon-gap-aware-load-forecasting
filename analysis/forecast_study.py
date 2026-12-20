"""Study 1: how the handling of outages changes reported forecast skill.

Three evaluation protocols on every PRECON house:
  as recorded       : outage minutes are kept as if they were real (frozen,
                      near-zero) consumption. This is what happens when the
                      files are used as downloaded.
  drop and join     : outage minutes are removed and the remaining rows are
                      treated as consecutive, so inputs can reach across a gap.
  gap-aware         : outages removed, and a test point is used only if its
                      target and all inputs lie in one continuous stretch.

Outputs: results/forecast_by_house.csv, results/forecast_summary.txt,
         results/fig1_skill_by_house.png, results/fig2_example_forecast.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from load_precon import house_files, house_name, load_house_both, completeness
from models import gap_aware_set, naive_set, evaluate, split_time

PROTOCOLS = [("recorded", "as recorded"), ("joined", "drop and join"), ("aware", "gap-aware")]


def main():
    rows, example = [], None
    for path in house_files():
        name = house_name(path)
        masked, recorded = load_house_both(path)
        y, seg = masked[config.TOTAL_COL], masked["segment"]
        st = split_time(y.index)
        res = {"recorded": evaluate(*naive_set(recorded[config.TOTAL_COL]), st),
               "joined": evaluate(*naive_set(y), st),
               "aware": evaluate(*gap_aware_set(y, seg), st)}
        if any(r is None for r in res.values()):
            print(f"{name}: not enough continuous data, skipped")
            continue
        row = {"house": name, **completeness(masked)}
        for tag, r in res.items():
            row.update({f"{tag}_{k}": round(v, 4) if isinstance(v, float) else v
                        for k, v in r.items() if not k.startswith("_")})
        for tag in ("recorded", "joined"):
            row[f"{tag}_minus_aware_pp"] = round(res[tag]["skill_linear_pct"] - res["aware"]["skill_linear_pct"], 2)
        rows.append(row)
        print(f"{name}: outage/missing {row['missing_pct']:>5.1f}% | skill as recorded "
              f"{res['recorded']['skill_linear_pct']:5.1f}%, drop and join {res['joined']['skill_linear_pct']:5.1f}%, "
              f"gap-aware {res['aware']['skill_linear_pct']:5.1f}%")
        if example is None or row["missing_pct"] > example[0]:
            example = (row["missing_pct"], name, res["aware"])

    df = pd.DataFrame(rows)
    df.to_csv("results/forecast_by_house.csv", index=False)
    lines = [f"Houses analysed: {len(df)}",
             f"Share of data in outages or missing: median {df.missing_pct.median():.1f}%, "
             f"range {df.missing_pct.min():.1f}% to {df.missing_pct.max():.1f}%",
             "Mean 1-hour-ahead skill of the linear model vs persistence:"]
    for tag, label in PROTOCOLS:
        lines.append(f"  {label:<14}: {df[f'{tag}_skill_linear_pct'].mean():5.1f}%  "
                     f"(seasonal naive {df[f'{tag}_skill_seasonal_pct'].mean():6.1f}%)")
    for tag, label in PROTOCOLS[:2]:
        d = df[f"{tag}_minus_aware_pp"]
        lines.append(f"{label} minus gap-aware: mean {d.mean():+.1f} pp, median {d.median():+.1f} pp, "
                     f"range {d.min():+.1f} to {d.max():+.1f} pp, |diff| > 2 pp in {(d.abs() > 2).sum()} of {len(df)} houses, "
                     f"correlation of |diff| with outage share {np.corrcoef(d.abs(), df.missing_pct)[0, 1]:.2f}")
    text = "\n".join(lines)
    print("\n" + text)
    open("results/forecast_summary.txt", "w").write(text + "\n")

    order = df.sort_values("missing_pct")
    x = np.arange(len(order))
    plt.figure(figsize=(max(7, 0.3 * len(order) + 3), 4))
    for i, (tag, label) in enumerate(PROTOCOLS):
        plt.bar(x + (i - 1) * 0.28, order[f"{tag}_skill_linear_pct"], 0.28, label=label)
    plt.xticks(x, order["house"].str.replace("House", "H"), rotation=90, fontsize=7)
    plt.ylabel("Skill vs persistence (%)")
    plt.title("Linear model skill by house and evaluation protocol (sorted by outage share)")
    plt.axhline(0, color="k", lw=0.6); plt.legend(); plt.tight_layout()
    plt.savefig("results/fig1_skill_by_house.png", dpi=150); plt.close()

    _, name, r = example
    n = min(3 * config.DAY, len(r["_truth"]))
    plt.figure(figsize=(10, 3.5))
    plt.plot(r["_index"][:n], r["_truth"][:n], label="measured", lw=1.2)
    plt.plot(r["_index"][:n], r["_pred"][:n], label="linear forecast", lw=1)
    plt.plot(r["_index"][:n], r["_persist"][:n], label="persistence", lw=0.8, alpha=0.6)
    plt.ylabel("Load (kW)"); plt.title(f"{name}: 1-hour-ahead forecast on gap-aware test points")
    plt.legend(); plt.tight_layout()
    plt.savefig("results/fig2_example_forecast.png", dpi=150); plt.close()
    print("Saved results/forecast_by_house.csv, forecast_summary.txt, fig1, fig2")


if __name__ == "__main__":
    main()
