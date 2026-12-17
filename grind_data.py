import pandas as pd

SALES_PATH = "data/gull_grind_daily_sales.csv"
STORES_PATH = "data/gull_grind_stores.csv"
CALENDAR_PATH = "data/gull_grind_calendar_2026.csv"


def load_sales():
    """Load daily sales and add the helper columns the app needs."""
    df = pd.read_csv(SALES_PATH, parse_dates=["date"])

    # Blank holiday/event means "none", not missing data
    df["holiday"] = df["holiday"].fillna("None")
    df["event"] = df["event"].fillna("None")

    # Open-day flag; closed days stay as zeros so weekly/monthly totals are right
    df["is_open"] = df["open"] == 1

    # Calendar helpers
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.day_name()

    # Ratios exist only on open days with recorded sales
    # (missing sales stay NaN, never zero)
    valid = df["is_open"] & df["customers"].notna() & (df["customers"] > 0)
    df["sales_per_customer"] = (df["total_sales"] / df["customers"]).where(valid)
    df["customers_per_staff_hour"] = (df["customers"] / df["staff_hours"]).where(
        valid & (df["staff_hours"] > 0)
    )
    return df


def open_days(df):
    """Rows to use for averages: open days with recorded sales."""
    return df[df["is_open"] & df["total_sales"].notna()]


def load_stores():
    return pd.read_csv(STORES_PATH)


def load_calendar():
    cal = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    cal["holiday"] = cal["holiday"].fillna("None")
    cal["event"] = cal["event"].fillna("None")
    cal["is_open"] = cal["open"] == 1
    cal["month"] = cal["date"].dt.month
    cal["weekday"] = cal["date"].dt.day_name()
    return cal