"""Run all three studies in order: python run_all.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
os.makedirs("results", exist_ok=True)

import forecast_study, gap_injection, demand_response  # noqa: E402

for title, mod in [("Study 1: how outage handling changes reported skill", forecast_study),
                   ("Study 2: controlled gap injection", gap_injection),
                   ("Study 3: demand response", demand_response)]:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)
    mod.main()
