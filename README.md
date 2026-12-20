# Gap-Aware Load Forecasting and Demand Response for Pakistani Households

**Does the data-gap evaluation bias found in wind forecasting also affect
household load forecasting, and how much evening-peak demand could
Pakistani homes shift?**

This project uses PRECON, a public dataset of about one year of smart-meter
data from 42 houses in Lahore (Nadeem and Arshad, LUMS, 2019). It extends my
research on data-gap evaluation bias in short-term wind speed forecasting to
the demand side of the grid.

## Key finding about the data
PRECON has a row for every minute, so at first glance it looks complete. It
isn't. During outages, every channel freezes at one exact near-zero value
(for example 0.0074 kW, unchanged for an hour), and some houses have whole
months of zeros. Detecting readings frozen for 10+ minutes below 0.1 kW
shows that **0.6% to 30.5% of each house's data (median 1.9%) is outage,
not consumption**. Used as downloaded, these periods are silently treated as
real demand.

## Three studies

| Study | Question | Script |
|---|---|---|
| 1. Real outages | On each house, how does reported forecast skill change with how outages are handled? | `analysis/forecast_study.py` |
| 2. Controlled gaps | On gap-free stretches, if 2% to 20% of data is removed in 1 to 6 hour blocks (like load-shedding), how wrong does reported skill become? | `analysis/gap_injection.py` |
| 3. Demand response | If measured water-pump and laundry runs that fall in peak hours are moved to acceptable off-peak times, how much does peak-hour demand fall? | `analysis/demand_response.py` |

**Forecasting setup:** 15-minute data, 1 hour ahead. Models: persistence,
seasonal naive (same time yesterday) and a linear regression on recent lags.
Skill = % reduction in mean absolute error compared with persistence.
Chronological 70/30 train/test split.

**Three ways to handle outages:**
- *As recorded:* frozen outage readings kept as if they were real consumption.
- *Drop and join:* outage readings removed and the remaining rows treated as
  consecutive, so a model input can reach across a gap.
- *Gap-aware:* outage readings removed, and a test point is used only if its
  target and every input lie in one continuous stretch.

## Results

**Study 1: real outages (42 houses).** Mean skill of the linear model over
persistence: gap-aware 6.9%, as recorded 5.4%, drop and join 4.5%. Mishandling
outages made the model look worse than it is: drop and join understated skill
by 2.5 percentage points on average (about a third of the true advantage),
by more than 2 pp in 22 of 42 houses, and by up to 17.8 pp in one house.

![Skill by house](results/fig1_skill_by_house.png)

**Study 2: controlled gap injection (25 houses with a 4-week gap-free
stretch, 5 repeats per level).** Error in reported skill, mean across houses:

| Data removed | As recorded | Drop and join | Gap-aware |
|---|---|---|---|
| 2% | -1.6 pp | -1.2 pp | -0.1 pp |
| 5% | -3.2 pp | -3.0 pp | -1.0 pp |
| 10% | -5.8 pp | -4.9 pp | +0.2 pp |
| 20% | -10.5 pp | -6.6 pp | -4.2 pp |

The error from mishandling grows steadily with the share of missing data,
while gap-aware evaluation stays close to the true value up to 10%. At 20%,
gap-aware evaluation has few valid test points left, so its estimate becomes
noisy (standard deviation 19 pp): it avoids the systematic error but needs
enough continuous data to be precise.

![Gap injection](results/fig3_gap_injection.png)

**Study 3: demand response (7 houses with separately metered water pump or
laundry, 282 to 351 complete days each).** Moving appliance runs out of the
18:00 to 22:00 window cut peak-window energy by a median of 4.9% per house
(0.3% to 11.4%) and by 5.2% for the seven houses combined. The combined load
of these homes actually peaks around 23:00, driven by night-time AC, so the
highest demand of the day barely changed (6.44 to 6.41 kW): shifting pumps
helps the evening window, but the late-night cooling peak needs a different
solution.

![Community profile](results/fig4_community_profile.png)

## How to run
```
pip install -r requirements.txt
# put PRECON House1.csv ... House42.csv in data/precon/ (see data/README.md)
python run_all.py
```
Takes about 2 minutes. Results and figures go to `results/`. Settings are in
`analysis/config.py`. To test without the real data:
`python tools/make_test_data.py` then
`PRECON_DIR=data/test_precon python run_all.py` (invented numbers, not results).

## Limitations
- 42 houses in one city, mostly June 2018 to May 2019; demand and tariffs have changed since.
- The outage rule (frozen for 10+ minutes below 0.1 kW) is a heuristic; it
  cannot separate grid outages from meter faults.
- Models are deliberately simple; skill over persistence is small for
  household load at a 1-hour horizon, and negative for a few houses.
- Demand response is simulated on measured profiles, assumes households accept
  the time windows in `config.py`, and covers only appliances PRECON meters
  separately. The 18:00 to 22:00 peak window and PKR rates are placeholders, so
  PKR results are not reported.

## Data citation
Ahmad Nadeem and Naveed Arshad. 2019. PRECON: Pakistan Residential
Electricity Consumption Dataset. In Proceedings of the Tenth ACM
International Conference on Future Energy Systems (e-Energy '19).
https://doi.org/10.1145/3307772.3328317

## Author
Alishba Khalid, Electrical Engineer
