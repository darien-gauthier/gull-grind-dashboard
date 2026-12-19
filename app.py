"""Gull & Grind Sales Dashboard."""
from datetime import date

import pandas as pd
import streamlit as st

from grind_data import load_sales, load_stores, open_days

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

for tab in tabs[3:]:
    with tab:
        st.info("This page is coming next.")