# Gull & Grind Sales Dashboard

## What the app does

A Streamlit dashboard for Gull & Grind Café & Creamery's head office. It lets an analyst explore four years of daily sales (2022 to 2025) for the five stores without writing code, and shows a 2026 sales forecast by store and week with a weather "what if" control.

The sidebar controls apply across the pages: which **stores**, which **date range** (default: calendar 2025), and which **measure** (customers, total sales, or coffee, ice-cream or food sales).

To run it:

```
pip install -r requirements.txt
streamlit run app.py
```

Files in this repository:

- `app.py`: the dashboard
- `grind_data.py`: loads and cleans the data (used by the app and the forecast)
- `forecast.py`: the forecasting model; running `python forecast.py` regenerates `forecast_2026.csv`
- `forecast_2026.csv`: the 2026 forecast under typical weather (1,825 rows)
- `exploration.ipynb`: the notebook used to explore the data and test the model (not needed to run the app)
- `data/`: the three CSV files and the data description

## How to use each page

Every chart has a title, labelled axes with units, and a one-sentence note on how to read it. Note: changing a sidebar control returns the page to the Overview tab, so click your tab again.

- **Overview:** total sales, customers, sales per customer and customers per staff hour for your stores and dates, each compared with the same dates a year earlier. A map shows the stores, with bigger dots for higher sales.
- **Trends:** the chosen measure over time as daily, weekly or monthly totals, one line per store. A note appears when Downtown's 14-day closure in February 2023 is in view.
- **Patterns:** the average open day by day of week, month, holiday, festival or Brock session. A table shows how many days sit behind each bar.
- **Weather:** a scatter of the measure against the day's high temperature, with a smooth curve for each store, and a comparison of rainy and dry days. The slider sets how much precipitation (mm) counts as a rainy day.
- **Efficiency:** sales per customer and customers per staff hour, weekly or monthly, by store. A second chart compares promotion days with ordinary days on the same weekday, as a percentage change per store.
- **2026 forecast:** weekly 2025 actual sales and 2026 forecast on one chart, with the numbers in a table. Two sliders change the weather for the whole year: warmer or cooler (-5 to +5 °C) and more or less rain and snow (50% to 200% of typical). It also shows how well the model fits and how the price increase is handled.
- **About the data:** closed days, missing values and what was done about them.

## Forecast method and model fit

**Method.** Each store has its own regression. The dependent variable is the log of daily total sales, fitted on open days only. The explanatory variables are day of week, month, holiday, festival, promotion, Brock session, daily high temperature (and its square), precipitation, and year. Terms that do not vary within a store are left out (Brock is closed on every holiday, so it has no holiday term). Predictions are converted back to dollars with Duan's smearing correction, which avoids the downward bias from exponentiating a log prediction.

**Why one model per store.** An F-test (Chow-type) rejects a single pooled model with store dummies (F = 306.9, p < 0.001). The pooled model's R-squared is 0.38, against 0.79 to 0.96 for the per-store models, because the stores have different weekly and seasonal patterns.

**The 2026 forecast.**

- Calendar features (open or closed, holidays, festivals, promotions, Brock session) come from the 2026 calendar. A day the calendar shows as closed is forecast at exactly zero.
- Weather is typical by default: each 2026 date gets the average high and precipitation for that calendar date in 2022 to 2025. The sliders shift this.
- Each store's year effect is held at its 2025 level, so no growth is extrapolated. Niagara Falls is fitted on 2025 only, because 2024 was its opening ramp-up.

**The 3% price increase.** The model is fitted on historical sales and holds 2026 at the 2025 level, so it contains neither 2026 prices nor extrapolated growth. The 3% is applied once, as a multiplier on forecasts from 1 April 2026, so it is not counted twice.

**How well it fits.** R-squared of log daily sales: Downtown 0.79, Port Dalhousie 0.88, Niagara-on-the-Lake 0.93, Brock 0.95, Niagara Falls 0.96. It is the share of day-to-day variation in sales that the model explains, so 0.95 means 95%.

**Backtest.** To test the method, models were trained on 2022 to 2024 and used to forecast 2025 with typical weather and the year effect held at 2024 (Niagara Falls is excluded, as its only fitting year is 2025). The average weekly error was 9.1%, against 11.4% for copying last year's same weekday. With actual 2025 weather the error was 7.9%, so assuming typical weather costs about 1.2 points, mostly at Port Dalhousie (12.7% with typical weather, 8.8% with actual).

**Limitations.**

- Holding growth at zero left the 2025 backtest 5% too high at Downtown, which was shrinking, and 4% to 7% too low at the three stores that were growing. If 2025 trends continue, expect similar patterns in 2026.
- Sales per customer rose every year at the four established stores, so past growth may include price-like drift. The model assumes no price changes in the history, and the 2025 level reflects 2025 prices.
- Niagara Falls' 2025 fitting sample has only 9 holiday days, 17 festival days and 26 promotion days, so those effects are uncertain.
- Typical weather rests on four observations per calendar date.

## Closed days and missing values

**Closed days (1,111 store-days in total).** Downtown 22, Port Dalhousie 605, Niagara-on-the-Lake 4, Brock 478, Niagara Falls 2.

- Port Dalhousie is closed from November to March.
- Brock is closed every weekend (418 of its closed days), plus holidays and a winter break of about 22 December to 2 January.
- Downtown was closed for 14 days, 13 to 26 February 2023, which was not a holiday.
- The other closures are Christmas Day and New Year's Day.
- Niagara Falls opened on 17 May 2024, so it has no records before then.

Closed days are recorded as zeros. They stay as zeros in weekly and monthly totals, so totals are right, but they are left out of every average, ratio and the model. A closed day is not a slow day.

**Missing values.**

- **Sales and customers:** 8 open days have no customer count or sales. They are left out of averages, ratios and the model, and never treated as zero. Weekly and monthly totals for those weeks are slightly low.
- **Daily high temperature:** missing on 7 dates (30 store-days). Weather is one regional series, so every store is missing on those dates. They are left out of the weather charts and the model, but still count in sales totals and averages.
- **Holiday and festival:** a blank means there was none, so it is recoded as "None" and is not treated as missing.

## AI-use statement

I used one AI tool: **Claude Sonnet 5.5** (Anthropic), in the Claude chat interface. I used it to explain Python and Streamlit concepts, and draft code for `grind_data.py`, `forecast.py`, `app.py` and the cells in `exploration.ipynb`. I made the data and modelling decisions myself: how to treat closed days and missing values, fitting Niagara Falls on 2025 only, logs for sales, one regression per store, year dummies with zero growth in 2026, Duan smearing, and applying the 3% increase once after the model. I ran and tested the code in GitHub Codespaces.