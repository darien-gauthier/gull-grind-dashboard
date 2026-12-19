"""Forecast 2026 daily sales for each Gull & Grind store."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from grind_data import load_sales, load_calendar, open_days

PRICE_INCREASE = 1.03                      # +3% on all items
PRICE_DATE = pd.Timestamp("2026-04-01")    # first day at the new prices

def build_training_data(df):
    """Open days with recorded sales and temperature. S05 is fitted on 2025 only."""
    d = open_days(df).dropna(subset=["temp_high_c"]).copy()
    d["is_holiday"] = (d["holiday"] != "None").astype(int)
    d = d[~((d["store_id"] == "S05") & (d["year"] == 2024))]
    return d

def store_formula(d):
    """Regression formula using only terms that vary within this store's data."""
    terms = ["C(weekday)", "C(month)", "temp_high_c", "I(temp_high_c**2)", "precip_mm"]
    if d["is_holiday"].nunique() > 1:
        terms.append("is_holiday")
    if d["event"].nunique() > 1:
        terms.append("C(event)")
    if d["promo"].nunique() > 1:
        terms.append("promo")
    if d["brock_session"].nunique() > 1:
        terms.append("C(brock_session)")
    if d["year"].nunique() > 1:
        terms.append("C(year)")
    return "np.log(total_sales) ~ " + " + ".join(terms)

def fit_models(train):
    """Fit one log-sales regression per store. Returns a dict keyed by store_id."""
    models = {}
    for store, d in train.groupby("store_id"):
        formula = store_formula(d)
        fit = smf.ols(formula, data=d).fit()
        models[store] = {
            "fit": fit,
            "formula": formula,
            "smear": float(np.exp(fit.resid).mean()),   # Duan smearing factor
            "r2": float(fit.rsquared),
            "n": int(fit.nobs),
            "levels": {c: set(d[c].unique()) for c in ["weekday", "month", "event", "brock_session"]},
        }
    return models

def typical_weather(df):
    """Average high and precipitation for each calendar date (month-day), 2022-2025."""
    w = df.drop_duplicates("date")[["date", "temp_high_c", "precip_mm"]].copy()
    w["md"] = w["date"].dt.strftime("%m-%d")
    return w.groupby("md")[["temp_high_c", "precip_mm"]].mean()

def make_forecast(models, cal, weather, temp_offset=0.0, rain_multiplier=1.0,
                  offset_months=None, apply_price=True):
    """Forecast daily sales for every row of the 2026 calendar.

    temp_offset: degrees C added to the typical high (the 'warmer/cooler' slider)
    rain_multiplier: 1.0 = typical rain, 1.5 = 50% more
    offset_months: months the temperature offset applies to (None = all months)
    """
    f = cal.copy()
    f["md"] = f["date"].dt.strftime("%m-%d")
    f = f.join(weather, on="md")

    shift = f["month"].isin(offset_months) if offset_months else True
    f["temp_high_c"] = f["temp_high_c"] + np.where(shift, temp_offset, 0.0)
    f["precip_mm"] = f["precip_mm"] * rain_multiplier

    f["is_holiday"] = (f["holiday"] != "None").astype(int)
    f["year"] = 2025                       # hold 2026 at the 2025 level (decision: zero growth)
    f["forecast_total_sales"] = 0.0        # closed days stay at exactly 0

    for store, m in models.items():
        rows = (f["store_id"] == store) & f["is_open"]
        x = f.loc[rows]
        # Stop if 2026 has a category the store's model never saw
        for col, seen in m["levels"].items():
            if f"C({col})" in m["formula"]:
                new = set(x[col].unique()) - seen
                if new:
                    raise ValueError(f"{store}: 2026 has {col} values not in training: {new}")
        f.loc[rows, "forecast_total_sales"] = np.exp(m["fit"].predict(x)) * m["smear"]

    if apply_price:                        # the 3% is applied once, here, after the model
        f.loc[f["date"] >= PRICE_DATE, "forecast_total_sales"] *= PRICE_INCREASE

    f["forecast_total_sales"] = f["forecast_total_sales"].round(2)
    return f

def check_forecast(out, cal):
    """Stop with a clear message if the forecast file would be invalid."""
    assert len(out) == 1825, f"Expected 1825 rows, got {len(out)}"
    assert out["forecast_total_sales"].notna().all(), "Forecast has missing values"
    closed = cal["open"].values == 0
    assert (out.loc[closed, "forecast_total_sales"] == 0).all(), "Closed days must be 0"
    assert (out.loc[~closed, "forecast_total_sales"] > 0).all(), "Open days must be above 0"
    print("Forecast file checks passed.")


if __name__ == "__main__":
    df = load_sales()
    cal = load_calendar().sort_values(["date", "store_id"]).reset_index(drop=True)

    models = fit_models(build_training_data(df))
    result = make_forecast(models, cal, typical_weather(df))

    out = result[["date", "store_id", "forecast_total_sales"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    check_forecast(out, cal)
    out.to_csv("forecast_2026.csv", index=False, float_format="%.2f")

    print("\nModel fit (R-squared of log daily sales):")
    for store, m in models.items():
        print(f"  {store}: n={m['n']}  R2={m['r2']:.3f}")

    actual25 = df[df["year"] == 2025].groupby("store_id")["total_sales"].sum()
    fc26 = result.groupby("store_id")["forecast_total_sales"].sum()
    print("\n2026 forecast / 2025 actual, by store:")
    print((fc26 / actual25).round(3))