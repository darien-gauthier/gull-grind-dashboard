"""Gull & Grind Sales Dashboard."""
from datetime import date

import pandas as pd
import streamlit as st
import plotly.express as px
from forecast import build_training_data, fit_models, make_forecast, typical_weather
from grind_data import load_sales, load_stores, open_days, load_calendar

st.set_page_config(page_title="Gull & Grind Sales Dashboard", layout="wide")

# Plain-language measure names -> column names (so no raw column names show)
MEASURES = {
    "Customers": "customers",
    "Total sales ($)": "total_sales",
    "Coffee sales ($)": "coffee_sales",
    "Ice-cream sales ($)": "ice_cream_sales",
    "Food sales ($)": "food_sales",
}


@st.cache_data
def get_sales():
    return load_sales()


@st.cache_data
def get_stores():
    return load_stores()


def period_summary(df, start, end):
    """Totals and ratios for one set of stores over one date range."""
    p = df[(df["date"] >= start) & (df["date"] <= end)]
    # Ratios use only days with recorded sales (closed days and the 8 missing days are excluded)
    v = p[p["customers"].notna() & p["is_open"]]
    return {
        "sales": p["total_sales"].sum(),
        "customers": p["customers"].sum(),
        "spc": v["total_sales"].sum() / v["customers"].sum() if len(v) else None,
        "cph": v["customers"].sum() / v["staff_hours"].sum() if len(v) else None,
    }


def delta_text(now, before):
    """Percent change versus a year earlier, or None if there is nothing to compare."""
    if now is None or before is None or before == 0:
        return None
    return f"{(now / before - 1) * 100:+.1f}% vs a year earlier"

FREQUENCIES = {          # menu label -> (pandas frequency, word for the axis)
    "Daily": ("D", "day"),
    "Weekly": ("W-SUN", "week"),
    "Monthly": ("MS", "month"),
}


def trend_table(df, start, end, measure, freq, name_map):
    """Totals per period, one column per store (this is where .resample() is used)."""
    p = df[(df["date"] >= start) & (df["date"] <= end)]
    # pivot keeps missing days as NaN, so they are not turned into zeros
    wide = p.pivot(index="date", columns="store_id", values=measure)
    # min_count=1: a period with no data at all (e.g. Niagara Falls before it opened) stays blank
    wide = wide.resample(freq).sum(min_count=1)
    return wide.rename(columns=name_map)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SESSIONS = {"classes": "Classes", "exams": "Exams", "reading_week": "Reading week",
            "summer_session": "Summer session", "break": "Break"}
GROUPINGS = ["Day of week", "Month", "Holiday", "Festival", "Brock session"]


def pattern_table(df, start, end, measure, group, name_map):
    """Average per OPEN day for each group, one column per store (plus the day counts)."""
    p = open_days(df)    # open days with recorded sales only: closed days are not slow days
    p = p[(p["date"] >= start) & (p["date"] <= end) & p[measure].notna()].copy()

    if group == "Day of week":
        p["g"], order = p["weekday"], WEEKDAYS
    elif group == "Month":
        p["g"], order = p["month"].map(lambda m: MONTHS[m - 1]), MONTHS
    elif group == "Holiday":
        p["g"] = p["holiday"].replace("None", "Ordinary day")
        order = ["Ordinary day"] + sorted(set(p["g"]) - {"Ordinary day"})
    elif group == "Festival":
        p["g"] = p["event"].replace("None", "No festival")
        order = ["No festival"] + sorted(set(p["g"]) - {"No festival"})
    else:  # Brock session
        p["g"], order = p["brock_session"].map(SESSIONS), list(SESSIONS.values())

    avg = p.pivot_table(index="g", columns="store_id", values=measure, aggfunc="mean")
    days = p.pivot_table(index="g", columns="store_id", values=measure, aggfunc="count")
    order = [g for g in order if g in avg.index]       # keep only groups that exist
    return (avg.reindex(order).rename(columns=name_map),
            days.reindex(order).rename(columns=name_map), order)

def rain_table(df, start, end, measure, threshold, name_map):
    """Average per open day on dry vs rainy days, one row per store, plus the day counts."""
    p = open_days(df)    # open days with recorded sales only
    p = p[(p["date"] >= start) & (p["date"] <= end) & p[measure].notna()].copy()
    p["day_type"] = p["precip_mm"].ge(threshold).map({True: "Rainy days", False: "Dry days"})
    cols = ["Dry days", "Rainy days"]
    avg = p.pivot_table(index="store_id", columns="day_type", values=measure, aggfunc="mean")
    days = p.pivot_table(index="store_id", columns="day_type", values=measure, aggfunc="count")
    return (avg.reindex(columns=cols).rename(index=name_map),
            days.reindex(columns=cols).rename(index=name_map))

EFFICIENCY_VIEWS = {
    "Sales per customer ($)": ("total_sales", "customers", "Sales per customer ($)"),
    "Customers per staff hour": ("customers", "staff_hours", "Customers per staff hour"),
}


def efficiency_table(df, start, end, view_name, freq, name_map):
    """Ratio of totals per period (sales / customers, or customers / staff hours), one column per store."""
    num_col, den_col, _ = EFFICIENCY_VIEWS[view_name]
    # open days with recorded sales only: closed days and the 8 missing days never enter a ratio
    p = df[(df["date"] >= start) & (df["date"] <= end) & df["is_open"] & df["customers"].notna()]
    if p.empty:
        return pd.DataFrame()
    num = p.pivot(index="date", columns="store_id", values=num_col).resample(freq).sum(min_count=1)
    den = p.pivot(index="date", columns="store_id", values=den_col).resample(freq).sum(min_count=1)
    return (num / den).rename(columns=name_map)


def promo_lift(df, start, end, measure, name_map):
    """Promo-day average vs the average of ordinary days on the SAME weekday, per store."""
    p = open_days(df)
    p = p[(p["date"] >= start) & (p["date"] <= end) & p[measure].notna()]
    # average ordinary (non-promo) open day for each store and weekday
    ordinary = (p[p["promo"] == 0].groupby(["store_id", "weekday"])[measure].mean()
                .rename("ordinary_avg"))
    # attach that benchmark to every promo day with the same store and weekday
    promo = p[p["promo"] == 1].join(ordinary, on=["store_id", "weekday"]).dropna(subset=["ordinary_avg"])
    if promo.empty:
        return pd.DataFrame()
    g = promo.groupby("store_id").agg(promo_total=(measure, "sum"),
                                       benchmark_total=("ordinary_avg", "sum"),
                                       promo_days=(measure, "count"))
    out = pd.DataFrame({
        "Change on promotion days (%)": (g["promo_total"] / g["benchmark_total"] - 1) * 100,
        "Average on promotion days": g["promo_total"] / g["promo_days"],
        "Average on ordinary days (same weekdays)": g["benchmark_total"] / g["promo_days"],
        "Promotion days counted": g["promo_days"],
    })
    return out.rename(index=name_map)

@st.cache_resource
def get_models():
    """Fit the per-store regressions once and keep them for the whole session."""
    df = load_sales()
    return fit_models(build_training_data(df)), typical_weather(df)


@st.cache_data
def get_calendar():
    return load_calendar().sort_values(["date", "store_id"]).reset_index(drop=True)


@st.cache_data
def run_forecast(temp_offset, rain_multiplier):
    """2026 daily forecast for every store under one weather scenario."""
    models, weather = get_models()
    out = make_forecast(models, get_calendar(), weather,
                        temp_offset=temp_offset, rain_multiplier=rain_multiplier)
    return out[["date", "store_id", "forecast_total_sales"]]


def week_start(dates):
    """Monday of each date's week (weeks run Monday to Sunday, as in the scoring)."""
    return dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")

sales = get_sales()
stores = get_stores()
store_names = dict(zip(stores["store_id"], stores["store_name"]))

# ---------- Sidebar controls ----------
st.sidebar.header("Choose what to look at")
chosen = st.sidebar.multiselect(
    "Stores", options=list(store_names), default=list(store_names),
    format_func=lambda s: store_names[s],
)
dates = st.sidebar.date_input(
    "Date range",
    value=(date(2025, 1, 1), date(2025, 12, 31)),
    min_value=sales["date"].min().date(),
    max_value=sales["date"].max().date(),
)
measure_label = st.sidebar.selectbox("Measure", list(MEASURES))
measure = MEASURES[measure_label]

if not chosen:
    st.warning("Pick at least one store in the sidebar.")
    st.stop()
if len(dates) != 2:
    st.info("Pick both a start and an end date in the sidebar.")
    st.stop()

start, end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])
view = sales[sales["store_id"].isin(chosen)]

# ---------- Tabs ----------
st.title("Gull & Grind Sales Dashboard")
tabs = st.tabs(["Overview", "Trends", "Patterns", "Weather", "Efficiency",
                "2026 forecast", "About the data"])

with tabs[0]:
    now = period_summary(view, start, end)
    year_ago = period_summary(view, start - pd.DateOffset(years=1), end - pd.DateOffset(years=1))

    st.subheader("How are we doing?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales", f"${now['sales']:,.0f}", delta_text(now["sales"], year_ago["sales"]))
    c2.metric("Customers", f"{now['customers']:,.0f}", delta_text(now["customers"], year_ago["customers"]))
    if now["spc"] is not None:
        c3.metric("Sales per customer", f"${now['spc']:.2f}", delta_text(now["spc"], year_ago["spc"]))
        c4.metric("Customers per staff hour", f"{now['cph']:.1f}", delta_text(now["cph"], year_ago["cph"]))
    st.caption("Each number covers the stores and dates you chose. The figure underneath "
               "compares it with the same dates one year earlier.")

    st.subheader("Where our stores are")
    by_store = (view[(view["date"] >= start) & (view["date"] <= end)]
                .groupby("store_id")["total_sales"].sum())
    map_df = stores[stores["store_id"].isin(chosen)].copy()
    map_df["sales"] = map_df["store_id"].map(by_store).fillna(0)
    map_df["size"] = 300 + 3000 * map_df["sales"] / max(map_df["sales"].max(), 1)
    st.map(map_df, latitude="latitude", longitude="longitude", size="size")
    st.caption("Each dot is a store. Bigger dots had more total sales in the dates you chose.")

with tabs[1]:
    st.subheader("How is the measure changing over time?")
    level = st.radio("Show totals by", list(FREQUENCIES), horizontal=True, key="trend_level")
    freq, unit_word = FREQUENCIES[level]

    trend = trend_table(view, start, end, measure, freq, store_names)
    y_unit = "Customers" if measure == "customers" else "Sales ($)"

    st.subheader(f"{measure_label}, {level.lower()} totals, by store")
    st.line_chart(trend, x_label=f"{unit_word.capitalize()} (date)",
                  y_label=f"{y_unit} per {unit_word}")
    st.caption("Each line is one store. Higher means more per "
               f"{unit_word}; a line that drops to zero means the store was closed.")

    if freq != "D":
        st.caption("The first and last " + unit_word + " of your date range may be partial, "
                   "so they can look lower than the rest.")
    if "S01" in chosen and start <= pd.Timestamp("2023-02-26") and end >= pd.Timestamp("2023-02-13"):
        st.info("Downtown St. Catharines was closed from 13 to 26 February 2023, "
                "so its line drops to zero there.")

with tabs[2]:
    st.subheader("When are we busy and when are we quiet?")
    group = st.selectbox("Compare the average open day by", GROUPINGS, key="pattern_group")

    avg, days, order = pattern_table(view, start, end, measure, group, store_names)
    if avg.empty:
        st.info("No open days with recorded sales in this date range for the stores you chose.")
    else:
        y_text = f"Average {measure_label.lower()} per open day"
        st.subheader(f"{y_text}, by {group.lower()}")
        chart_data = avg.copy()
        chart_data.index = pd.CategoricalIndex(chart_data.index, categories=order, ordered=True)
        st.bar_chart(chart_data, x_label=group, y_label=y_text[0].upper() + y_text[1:],
                     stack=False)
        st.caption("Each bar is the average for one kind of open day; taller bars mean busier days. "
                   "Closed days are left out.")
        if group == "Brock session":
            st.caption("Brock's academic calendar should matter mostly for the Brock store; "
                       "the other stores are shown for comparison.")
        if group == "Holiday":
            st.caption("A store with no bar for a holiday was closed that day.")
        with st.expander("How many open days sit behind each bar?"):
            st.dataframe(days.fillna(0).astype(int))
            st.caption("Bars based on only a few days are less reliable.")

with tabs[3]:
    st.subheader("How much does the weather matter?")
    st.caption("Use the Measure menu in the sidebar to switch between customers, total sales "
               "and coffee, ice-cream or food sales.")
    per_day = f"{measure_label} per open day"

    # ----- Temperature scatter -----
    pts = open_days(view)
    pts = pts[(pts["date"] >= start) & (pts["date"] <= end)
              & pts["temp_high_c"].notna() & pts[measure].notna()]
    pts = pd.DataFrame({"Store": pts["store_id"].map(store_names),
                        "Daily high temperature (°C)": pts["temp_high_c"],
                        per_day: pts[measure]})

    st.subheader(f"{per_day} against the day's high temperature")
    if len(pts) < 10:
        st.info("Not enough open days with a recorded temperature in this date range.")
    else:
        fig = px.scatter(pts, x="Daily high temperature (°C)", y=per_day,
                         color="Store", trendline="lowess")
        fig.update_traces(marker=dict(size=5, opacity=0.35), selector=dict(mode="markers"))
        fig.update_traces(line=dict(width=4), selector=dict(mode="lines"))
        fig.update_layout(legend_title_text="Store")
        st.plotly_chart(fig, width="stretch")
        st.caption("Each dot is one open day and each line is that store's typical response; "
                   "a line that rises to the right means the store sells more on warmer days.")

    # ----- Rainy vs dry -----
    st.subheader("Rainy days compared with dry days")
    threshold = st.slider("Count a day as rainy when precipitation is at least (mm)",
                          min_value=0.1, max_value=20.0, value=1.0, step=0.1)
    avg, days = rain_table(view, start, end, measure, threshold, store_names)

    if avg.dropna(how="all").empty:
        st.info("No open days with recorded sales in this date range.")
    else:
        st.bar_chart(avg, x_label="Store", y_label="Average per open day", stack=False)
        st.caption(f"Each pair of bars compares the average open day with at least {threshold:.1f} mm "
                   "of rain or snow against the average open day with less. Weather is the same "
                   "for every store on a given day.")
        with st.expander("How big is the difference, and how many days sit behind each bar?"):
            diff = ((avg["Rainy days"] / avg["Dry days"] - 1) * 100).round(1)
            st.dataframe(pd.DataFrame({
                "Rainy vs dry (%)": diff,
                "Dry days counted": days["Dry days"].fillna(0).astype(int),
                "Rainy days counted": days["Rainy days"].fillna(0).astype(int)}))
            st.caption("These are raw averages. They don't adjust for season or day of the week, "
                       "so a rainy summer day is compared with the average dry day in your whole "
                       "date range. Treat small differences with caution, especially when few "
                       "rainy days are counted.")

with tabs[4]:
    st.subheader("Are we running efficiently?")

    # ----- Efficiency over time -----
    e_view = st.radio("Show", list(EFFICIENCY_VIEWS), horizontal=True, key="eff_view")
    e_level = st.radio("Averaged by", ["Weekly", "Monthly"], horizontal=True, key="eff_level")
    e_freq, e_unit = FREQUENCIES[e_level]
    y_name = EFFICIENCY_VIEWS[e_view][2]

    eff = efficiency_table(view, start, end, e_view, e_freq, store_names)
    st.subheader(f"{y_name}, by {e_unit}, for each store")
    if eff.empty:
        st.info("No open days with recorded sales in this date range for the stores you chose.")
    else:
        st.line_chart(eff, x_label=f"{e_unit.capitalize()} (date)", y_label=y_name)
        if e_view == "Sales per customer ($)":
            st.caption("Each line shows what the average customer spends; a higher line means "
                       "more spent per visit. Closed days are left out.")
        else:
            st.caption("Each line shows how many customers one paid staff hour serves; a higher "
                       "line means busier staff. Staff hours have a floor of about 16 a day, so "
                       "this rises and falls mostly with how busy the day is. Compare each store "
                       "with its own history, not with other stores.")

    # ----- Promotion days vs ordinary days -----
    st.subheader("Do promotion days pay off?")
    lift = promo_lift(view, start, end, measure, store_names)
    if lift.empty:
        st.info("No promotion days with recorded sales in this date range for the stores you chose.")
    else:
        st.subheader(f"Change in {measure_label.lower()} on promotion days")
        st.bar_chart(lift[["Change on promotion days (%)"]], x_label="Store",
                     y_label="Change vs ordinary days (%)")
        st.caption("Each bar compares promotion days with ordinary days on the same weekday; "
                   "a bar above zero means promotion days did better. Choose 'Total sales ($)' "
                   "in the sidebar to judge whether the 10% coffee discount pays for itself.")
        with st.expander("Show the averages and the number of promotion days"):
            st.dataframe(lift.round(1))
            st.caption("These are raw comparisons. They don't adjust for season, weather or "
                       "holidays, and promotions may not have been run on randomly chosen days, "
                       "so treat them as a guide, not proof. Stores with few promotion days "
                       "are less reliable.")

with tabs[5]:
    st.subheader("What should we expect in 2026?")
    models, _ = get_models()

    # ----- Weather what-if (applies to the whole year) -----
    c1, c2 = st.columns(2)
    temp_offset = c1.slider("Warmer or cooler than a typical year, all year (°C)",
                            min_value=-5.0, max_value=5.0, value=0.0, step=0.5)
    rain_pct = c2.slider("Rain and snow compared with a typical year (%)",
                         min_value=50, max_value=200, value=100, step=10)
    scenario = run_forecast(temp_offset, rain_pct / 100)
    typical = run_forecast(0.0, 1.0)

    sc = scenario[scenario["store_id"].isin(chosen)]
    ty = typical[typical["store_id"].isin(chosen)]
    act25 = sales[(sales["year"] == 2025) & sales["store_id"].isin(chosen)]

    m1, m2, m3 = st.columns(3)
    m1.metric("2026 forecast, stores chosen", f"${sc['forecast_total_sales'].sum():,.0f}",
              delta_text(sc["forecast_total_sales"].sum(), act25["total_sales"].sum()))
    m2.metric("2025 actual sales", f"${act25['total_sales'].sum():,.0f}")
    m3.metric("Effect of your weather choice", f"${sc['forecast_total_sales'].sum() - ty['forecast_total_sales'].sum():+,.0f}",
              delta_text(sc["forecast_total_sales"].sum(), ty["forecast_total_sales"].sum()).replace(
                  "vs a year earlier", "vs typical weather") if ty["forecast_total_sales"].sum() else None)
    st.caption("The sliders start at 'typical' weather: each 2026 date gets the average high and "
               "rainfall for that time of year in 2022 to 2025. Move them to see a hotter, cooler, "
               "wetter or drier year. The stores come from the sidebar; the date range does not apply here.")

    # ----- Weekly chart: 2025 actual vs 2026 forecast -----
    a = act25.assign(week=week_start(act25["date"]) + pd.Timedelta(days=364))
    f = sc.assign(week=week_start(sc["date"]))
    weekly = pd.DataFrame({
        "2025 actual": a.groupby("week")["total_sales"].sum(),
        "2026 forecast": f.groupby("week")["forecast_total_sales"].sum(),
    }).dropna(how="all")

    st.subheader("Weekly sales: 2025 actual and 2026 forecast")
    st.line_chart(weekly, x_label="Week starting (Monday), shown on 2026 dates",
                  y_label="Sales per week ($)")
    st.caption("Each point is one week of sales for the stores you chose, with 2025 lined up on the "
               "same weekday as 2026. Where the lines differ, 2026 is expected to do better or "
               "worse than 2025. The first and last weeks are partial, and a store's closed "
               "days count as zero.")

    table = weekly.copy()
    table["Change (%)"] = (table["2026 forecast"] / table["2025 actual"] - 1) * 100
    table.index = table.index.strftime("%Y-%m-%d")
    table.index.name = "Week starting"
    with st.expander("Show the weekly numbers"):
        st.dataframe(table.round({"2025 actual": 0, "2026 forecast": 0, "Change (%)": 1}))
        st.caption("2025 weeks with missing sales records are slightly understated.")

    # ----- Model fit -----
    st.subheader("How well does the model fit the history?")
    fit_table = pd.DataFrame({
        "R-squared": {store_names[s]: round(m["r2"], 2) for s, m in models.items()},
        "Days used to fit": {store_names[s]: m["n"] for s, m in models.items()},
    })
    st.dataframe(fit_table)
    st.caption("R-squared is the share of the day-to-day ups and downs in sales (on a log scale) "
               "that the model explains: 0.95 means 95%. Brock and Niagara Falls fit best, and "
               "Downtown is lowest because its trend shifted during 2025. Tested on 2025, the "
               "forecast's average weekly error was about 9%, against about 11% for copying "
               "last year.")
    st.caption("Niagara Falls is fitted on 2025 only, since 2024 was its opening ramp-up, so its "
               "holiday, festival and promotion effects rest on few days and are less certain.")

    # ----- Price increase -----
    st.subheader("How the 3% price increase is handled")
    st.write("The model is fitted on past sales and holds 2026 at each store's 2025 level, so it "
             "contains neither 2026 prices nor extrapolated growth. The 3% increase is then "
             "applied once, as a multiplier on forecasts from 1 April 2026, so it is not counted twice.")

with tabs[6]:
    st.subheader("About the data")
    st.write("Gull & Grind's daily sales for five stores, 2022 to 2025, plus the 2026 calendar. ")

    # ----- Closed days -----
    st.subheader("Closed days")
    closed = (sales.groupby("store_id")
              .agg(**{"Days on record": ("date", "size"),
                      "Days closed": ("is_open", lambda s: int((~s).sum()))}))
    closed["Share of days closed (%)"] = (closed["Days closed"] / closed["Days on record"] * 100).round(1)
    st.dataframe(closed.rename(index=store_names))
    st.caption(f"{int(closed['Days closed'].sum()):,} store-days were closed. "
               "Closed days are recorded as zero sales, customers and staff hours.")
    st.markdown(
        "- **Port Dalhousie** is seasonal and closes from November to March.\n"
        "- **Brock University Campus** is closed every weekend, plus holidays and a winter break "
        "from about 22 December to 2 January.\n"
        "- **Downtown St. Catharines** was closed for 14 days, 13 to 26 February 2023, which was "
        "not a holiday. The other closures at Downtown, Niagara-on-the-Lake and Niagara Falls "
        "are Christmas Day and New Year's Day.\n"
        "- **Niagara Falls** opened on 17 May 2024, so it has no records before then.")
    st.write("**What I did:** closed days stay as zeros in weekly and monthly totals, so totals "
             "are right. They are left out of every average, ratio and the forecast model, because "
             "a closed day is not a slow day.")

    # ----- Missing values -----
    st.subheader("Missing values")
    miss_sales = sales[sales["total_sales"].isna()]
    miss_temp = sales[sales["temp_high_c"].isna()]
    st.markdown(
        f"- **Sales and customers:** {len(miss_sales)} open days have no customer count or sales "
        "of any kind (they are listed below). Staff hours are recorded.\n"
        f"- **Daily high temperature:** missing on {miss_temp['date'].nunique()} dates "
        f"({len(miss_temp)} store-days). Weather is one regional series, so every store is "
        "missing on those dates.\n"
        "- **Holiday and festival:** blank simply means there was no holiday or festival that day. "
        "This is not missing data.")
    with st.expander("Show the days with missing sales"):
        listing = pd.DataFrame({"Date": miss_sales["date"].dt.strftime("%Y-%m-%d"),
                                "Store": miss_sales["store_id"].map(store_names)})
        st.dataframe(listing.reset_index(drop=True))
    st.write("**What I did:** nothing was filled in or guessed. A missing value is never treated "
             "as zero. The eight days with missing sales are left out of averages, ratios and the "
             "forecast model, so weekly and monthly totals for those weeks are slightly low. The "
             "dates with no temperature are left out of the weather charts and the model, but "
             "they still count in sales totals and averages.")

    # ----- Modelling choices -----
    st.subheader("Choices behind the forecast")
    st.markdown(
        "- **Niagara Falls** is fitted on 2025 only. 2024 was its opening ramp-up, but it still "
        "appears in the history pages.\n"
        "- **Prices:** I assumed no price changes in the history. Sales per customer did rise "
        "each year at the established stores, so some of the past growth may be price-related. "
        "The only price change modelled is the 3% increase on 1 April 2026.\n"
        "- **Typical weather** for a 2026 date is the average for that calendar date in 2022 to 2025.")