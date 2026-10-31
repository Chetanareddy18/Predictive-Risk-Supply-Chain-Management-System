"""
Builds the Power BI star schema (galaxy schema) from the cleaned source files.

Every fact table carries a date_key that joins to one shared dim_date, and the
cyber fact also joins to region, environment and attack-type dimensions.
Each run also writes powerbi_model/qa_report.md with row-count, total,
date-range, null and key-integrity checks against the source files.

Run from the project root:  python build_powerbi_model.py
"""
import os
import logging
from datetime import datetime

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")

SRC = os.path.join("DATA", "Cleaned_data")
OUT = "powerbi_model"
os.makedirs(OUT, exist_ok=True)

LOGISTICS_FILE = os.path.join(SRC, "cleaned_dynamic_supply_chain_logistics.csv")
CYBER_FILE = os.path.join(SRC, "cleaned_supply_chain_attacks.csv")
STORM_FILE = os.path.join(SRC, "cleaned_stormevent_locations.csv")

LOGISTICS_COLS = [
    "delay_probability", "lead_time_days", "delivery_time_deviation", "eta_variation_hours",
    "order_fulfillment_status", "supplier_reliability_score", "shipping_costs",
    "port_congestion_level", "traffic_congestion_level", "customs_clearance_time",
    "warehouse_inventory_level", "disruption_likelihood_score", "route_risk_level",
    "weather_condition_severity",
]
RISK_ORDER = {"low_risk": 1, "moderate_risk": 2, "high_risk": 3}

checks = []  # (check, expected, actual, passed)


def check(name, expected, actual):
    checks.append((name, expected, actual, expected == actual))


def date_key(s):
    return s.dt.strftime("%Y%m%d").astype(int)


def save(df, name):
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    logging.info(f"  {name}: {len(df):,} rows")


def build_dim(values, name, label):
    dim = pd.DataFrame({label: sorted(values)})
    dim.insert(0, f"{name}_key", range(1, len(dim) + 1))
    return dim


# ---------------------------------------------------------------- sources
logging.info("Loading cleaned sources...")
logi = pd.read_csv(LOGISTICS_FILE, parse_dates=["timestamp"])
cyber = pd.read_csv(CYBER_FILE, usecols=["event_time", "region", "environment", "attack_type",
                                          "is_supply_chain_attack", "response_required",
                                          "anomaly_score"], parse_dates=["event_time"])
storms = pd.read_csv(STORM_FILE, usecols=["yearmonth", "episode_id", "event_id"])
storms["month_start"] = pd.to_datetime(storms["yearmonth"].astype(str), format="%Y%m")

# ---------------------------------------------------------------- dim_date
start = min(logi["timestamp"].min(), cyber["event_time"].min(), storms["month_start"].min()).normalize()
end = max(logi["timestamp"].max(), cyber["event_time"].max(), storms["month_start"].max()).normalize()
end = (end + pd.offsets.MonthEnd(0)).normalize()
dates = pd.date_range(start, end, freq="D")
dim_date = pd.DataFrame({"date": dates})
dim_date.insert(0, "date_key", date_key(dim_date["date"]))
dim_date["year"] = dim_date["date"].dt.year
dim_date["quarter"] = "Q" + dim_date["date"].dt.quarter.astype(str)
dim_date["month_num"] = dim_date["date"].dt.month
dim_date["month_name"] = dim_date["date"].dt.strftime("%b")
dim_date["year_month"] = dim_date["date"].dt.strftime("%Y-%m")
dim_date["weekday"] = dim_date["date"].dt.strftime("%a")
dim_date["is_weekend"] = dim_date["date"].dt.dayofweek >= 5
dim_date["date"] = dim_date["date"].dt.date

# ---------------------------------------------------------------- logistics (hourly grain)
dim_risk = pd.DataFrame({"risk_class": list(RISK_ORDER), "risk_sort": list(RISK_ORDER.values())})
dim_risk.insert(0, "risk_class_key", dim_risk["risk_sort"])

fact_logi = pd.DataFrame({
    "date_key": date_key(logi["timestamp"]),
    "hour": logi["timestamp"].dt.hour,
    "risk_class_key": logi["risk_classification"].map(RISK_ORDER),
})
for c in LOGISTICS_COLS:
    fact_logi[c] = logi[c].round(4)

check("logistics: fact rows = source rows", len(logi), len(fact_logi))
check("logistics: unmapped risk classes", 0, int(fact_logi["risk_class_key"].isna().sum()))
check("logistics: high-risk hours = source", int((logi["risk_classification"] == "high_risk").sum()),
      int((fact_logi["risk_class_key"] == 3).sum()))

# ---------------------------------------------------------------- cyber (daily x region x env x attack grain)
dim_region = build_dim(cyber["region"].unique(), "region", "region")
dim_env = build_dim(cyber["environment"].unique(), "environment", "environment")
dim_attack = build_dim(cyber["attack_type"].unique(), "attack_type", "attack_type")

cyber["date_key"] = date_key(cyber["event_time"])
grp = cyber.groupby(["date_key", "region", "environment", "attack_type"])
fact_cyber = grp.agg(
    events=("attack_type", "size"),
    supply_chain_attacks=("is_supply_chain_attack", "sum"),
    response_required=("response_required", "sum"),
    sum_anomaly_score=("anomaly_score", "sum"),
).reset_index()
fact_cyber["sum_anomaly_score"] = fact_cyber["sum_anomaly_score"].round(4)
fact_cyber = (fact_cyber
              .merge(dim_region, on="region").merge(dim_env, on="environment").merge(dim_attack, on="attack_type")
              .drop(columns=["region", "environment", "attack_type"]))
fact_cyber = fact_cyber[["date_key", "region_key", "environment_key", "attack_type_key",
                         "events", "supply_chain_attacks", "response_required", "sum_anomaly_score"]]

check("cyber: total events = source rows", len(cyber), int(fact_cyber["events"].sum()))
check("cyber: supply-chain attacks = source", int(cyber["is_supply_chain_attack"].sum()),
      int(fact_cyber["supply_chain_attacks"].sum()))
check("cyber: anomaly-score total = source (2 dp)", round(cyber["anomaly_score"].sum(), 2),
      round(fact_cyber["sum_anomaly_score"].sum(), 2))

# ---------------------------------------------------------------- storms (monthly grain)
fact_storm = storms.groupby("month_start").agg(
    storm_events=("event_id", "nunique"),
    storm_episodes=("episode_id", "nunique"),
    location_reports=("event_id", "size"),
).reset_index()
fact_storm.insert(0, "date_key", date_key(fact_storm["month_start"]))
fact_storm = fact_storm.drop(columns="month_start")

check("storms: location reports = source rows", len(storms), int(fact_storm["location_reports"].sum()))
check("storms: distinct events = source", int(storms["event_id"].nunique()), int(fact_storm["storm_events"].sum()))

# ---------------------------------------------------------------- key integrity
keys = set(dim_date["date_key"])
check("dim_date: no duplicate date_key", 0, int(dim_date["date_key"].duplicated().sum()))
check("dim_date: continuous days", (end - start).days + 1, len(dim_date))
for name, df in [("fact_logistics_hourly", fact_logi), ("fact_cyber_daily", fact_cyber),
                 ("fact_storm_monthly", fact_storm)]:
    check(f"{name}: orphan date_keys", 0, int((~df["date_key"].isin(keys)).sum()))
    check(f"{name}: null cells", 0, int(df.isna().sum().sum()))
check("fact_cyber_daily: duplicate grain rows", 0,
      int(fact_cyber.duplicated(["date_key", "region_key", "environment_key", "attack_type_key"]).sum()))

# ---------------------------------------------------------------- save
logging.info("Writing Power BI model tables...")
for df, name in [(dim_date, "dim_date"), (dim_risk, "dim_risk_class"), (dim_region, "dim_region"),
                 (dim_env, "dim_environment"), (dim_attack, "dim_attack_type"),
                 (fact_logi, "fact_logistics_hourly"), (fact_cyber, "fact_cyber_daily"),
                 (fact_storm, "fact_storm_monthly")]:
    save(df, name)


def span(s):
    return f"{s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}"


passed = sum(c[3] for c in checks)
lines = [
    "# Data QA Report",
    "",
    f"Generated by `build_powerbi_model.py` on {datetime.now():%Y-%m-%d %H:%M}.",
    "",
    f"**{passed} of {len(checks)} checks passed.**",
    "",
    "| Check | Expected | Actual | Result |",
    "|---|---|---|---|",
] + [f"| {n} | {e:,} | {a:,} | {'PASS' if p else 'FAIL'} |" if isinstance(e, int)
     else f"| {n} | {e} | {a} | {'PASS' if p else 'FAIL'} |" for n, e, a, p in checks] + [
    "",
    "## Source date ranges",
    "",
    "| Source | Rows | Date range | Grain in model |",
    "|---|---|---|---|",
    f"| Logistics telemetry | {len(logi):,} | {span(logi['timestamp'])} | hourly |",
    f"| Cloud supply-chain security events | {len(cyber):,} | {span(cyber['event_time'])} | daily x region x environment x attack type |",
    f"| NOAA storm event locations | {len(storms):,} | {span(storms['month_start'])} (monthly) | monthly |",
    "",
    "All three sources overlap from 2023-01 to 2024-08; cross-source comparisons should use that window.",
]
with open(os.path.join(OUT, "qa_report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

logging.info(f"QA: {passed}/{len(checks)} checks passed -> {OUT}/qa_report.md")
if passed != len(checks):
    raise SystemExit("QA failed - see qa_report.md")
