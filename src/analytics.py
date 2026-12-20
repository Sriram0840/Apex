from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest


def load_data(data_dir: str = "data"):
    hourly = pd.read_csv(f"{data_dir}/homes_hourly_2019_2021.csv", parse_dates=["datetime"])
    meters = pd.read_csv(f"{data_dir}/homes_meters.csv")
    hourly["kwh"] = pd.to_numeric(hourly["kwh"], errors="coerce")
    hourly["avg_voltage"] = pd.to_numeric(hourly["avg_voltage"], errors="coerce")
    hourly["minutes_with_power"] = pd.to_numeric(hourly["minutes_with_power"], errors="coerce")
    hourly["readings"] = pd.to_numeric(hourly["readings"], errors="coerce")
    hourly = hourly.drop_duplicates(subset=["meter_id", "datetime"]).sort_values(["meter_id", "datetime"])
    return hourly, meters


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy().sort_values("datetime")
    x["hour"] = x.datetime.dt.hour
    x["day_of_week"] = x.datetime.dt.dayofweek
    x["rolling_mean_24h"] = x.kwh.rolling(24, min_periods=3).mean()
    x["rolling_std_24h"] = x.kwh.rolling(24, min_periods=3).std().fillna(0)
    x["usage_deviation"] = x.kwh - x.rolling_mean_24h
    return x


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.025) -> pd.DataFrame:
    """Fit an Isolation Forest to one household's observed hourly patterns."""
    x = add_features(df)
    features = ["kwh", "avg_voltage", "minutes_with_power", "readings", "hour", "day_of_week", "rolling_mean_24h", "rolling_std_24h", "usage_deviation"]
    train = x[features].replace([np.inf, -np.inf], np.nan)
    medians = train.median(numeric_only=True).fillna(0)
    train = train.fillna(medians)
    if len(x) < 30:
        x["ai_anomaly"] = False
        x["anomaly_score"] = 0.0
        return x
    model = IsolationForest(n_estimators=120, contamination=contamination, random_state=42, n_jobs=-1)
    model.fit(train)
    x["ai_anomaly"] = model.predict(train) == -1
    x["anomaly_score"] = -model.score_samples(train)
    return x


def build_alerts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        # The dataset defines any hour with <60 powered minutes as an interruption.
        if pd.notna(r.minutes_with_power) and r.minutes_with_power < 60:
            mins = max(0, 60 - int(r.minutes_with_power))
            rows.append((r.datetime, "Power interruption", "High" if mins >= 15 else "Medium",
                         f"Supply was unavailable for approximately {mins} minutes during this hour.",
                         "Check whether the interruption is isolated or recurring."))
        # Screening heuristic, not an electrical safety certification.
        if pd.notna(r.avg_voltage) and (r.avg_voltage < 216 or r.avg_voltage > 253):
            rows.append((r.datetime, "Unusual voltage reading", "High",
                         f"The recorded average voltage was {r.avg_voltage:.1f} V, outside the app's 216–253 V screening band.",
                         "Review repeated readings and contact the electricity provider if the pattern persists."))
        if bool(r.ai_anomaly):
            rows.append((r.datetime, "Unusual consumption pattern", "Medium",
                         f"AI detected an unusual usage pattern ({r.kwh:.3f} kWh in this hour) compared with this meter's historical pattern.",
                         "Review the surrounding hours; an anomaly is a prompt to investigate, not proof of a fault."))
    out = pd.DataFrame(rows, columns=["datetime", "type", "severity", "explanation", "action"])
    if not out.empty:
        out = out.sort_values("datetime", ascending=False).drop_duplicates(subset=["datetime", "type"])
    return out

def detect_collective_anomalies(
    df: pd.DataFrame,
    min_households: int = 3,
    min_share: float = 0.10
) -> pd.DataFrame:
    """
    Identify timestamps when multiple households show
    simultaneous power interruptions or unusual voltage.

    This is a screening mechanism for possible regional
    events, not confirmation of a grid failure.
    """

    columns = [
        "datetime",
        "affected_households",
        "power_interruption_households",
        "voltage_anomaly_households",
        "event_type",
        "affected_meters"
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    required = {
        "datetime", "meter_id",
        "minutes_with_power", "avg_voltage"
    }

    if not required.issubset(df.columns):
        return pd.DataFrame(columns=columns)

    x = df[
        ["datetime", "meter_id", "minutes_with_power", "avg_voltage"]
    ].copy()

    x = x.dropna(subset=["datetime", "meter_id"])

    if x.empty:
        return pd.DataFrame(columns=columns)

    total_households = x["meter_id"].nunique()

    # Collective detection requires multiple households.
    if total_households < min_households:
        return pd.DataFrame(columns=columns)

    # Identify household-level supply irregularities.
    x["power_issue"] = (
        x["minutes_with_power"].notna()
        & (x["minutes_with_power"] < 60)
    )

    x["voltage_issue"] = (
        x["avg_voltage"].notna()
        & (
            (x["avg_voltage"] < 216)
            | (x["avg_voltage"] > 253)
        )
    )

    x["any_issue"] = x["power_issue"] | x["voltage_issue"]

    # Keep only households with at least one issue.
    affected = x[x["any_issue"]].copy()

    if affected.empty:
        return pd.DataFrame(columns=columns)

    # Count distinct affected households at each timestamp.
    events = (
        affected.groupby("datetime")
        .agg(
            affected_households=("meter_id", "nunique"),
            power_interruption_households=("power_issue", "sum"),
            voltage_anomaly_households=("voltage_issue", "sum"),
            affected_meters=(
                "meter_id",
                lambda values: ", ".join(
                    sorted(set(values.astype(str)))
                )
            )
        )
        .reset_index()
    )

    # At least 3 households and 10% of selected households.
    required_households = max(
        min_households,
        int(np.ceil(total_households * min_share))
    )

    events = events[
        events["affected_households"] >= required_households
    ].copy()

    if events.empty:
        return pd.DataFrame(columns=columns)

    def classify_event(row):
        if (
            row["power_interruption_households"] > 0
            and row["voltage_anomaly_households"] > 0
        ):
            return "Combined supply irregularity"

        if row["power_interruption_households"] > 0:
            return "Collective power interruption"

        return "Collective voltage irregularity"

    events["event_type"] = events.apply(
        classify_event,
        axis=1
    )

    return (
        events[columns]
        .sort_values("datetime", ascending=False)
        .reset_index(drop=True)
    )

##TWIST ROUND 

def build_quick_brief(
    df: pd.DataFrame,
    reference_time=None,
    monitored_households=None
) -> dict:

    if df.empty:
        return {
            "status": "No data available",
            "households": 0,
            "affected_households": 0,
            "power_issues": 0,
            "voltage_issues": 0,
            "collective_events": 0,
            "latest_time": None,
            "window_start": None,
            "window_end": None,
            "message": "No readings are available for this selection.",
            "events": pd.DataFrame()
        }

    x = df.copy()

    x["datetime"] = pd.to_datetime(
        x["datetime"], errors="coerce"
    )

    x = x.dropna(subset=["datetime", "meter_id"])

    if x.empty:
        return {
            "status": "No valid readings",
            "households": 0,
            "affected_households": 0,
            "power_issues": 0,
            "voltage_issues": 0,
            "collective_events": 0,
            "latest_time": None,
            "window_start": None,
            "window_end": None,
            "message": "No valid readings were found.",
            "events": pd.DataFrame()
        }

    # Use a COMMON reference timestamp for every city.
    if reference_time is None:
        latest_time = x["datetime"].max()
    else:
        latest_time = pd.Timestamp(reference_time)

    # Same 24-hour window regardless of selected city.
    window_start = latest_time - pd.Timedelta(hours=24)

    recent = x[
        (x["datetime"] > window_start)
        & (x["datetime"] <= latest_time)
    ].copy()

    if monitored_households is None:
        households = int(x["meter_id"].nunique())
    else:
        households = int(monitored_households)

    if recent.empty:
        return {
            "status": "No readings in the common analysis window",
            "households": households,
            "affected_households": 0,
            "power_issues": 0,
            "voltage_issues": 0,
            "collective_events": 0,
            "latest_time": latest_time,
            "window_start": window_start,
            "window_end": latest_time,
            "message": (
                "No readings were available for this selection "
                "during the common 24-hour analysis window."
            ),
            "events": pd.DataFrame()
        }

    recent["minutes_with_power"] = pd.to_numeric(
        recent["minutes_with_power"], errors="coerce"
    )

    recent["avg_voltage"] = pd.to_numeric(
        recent["avg_voltage"], errors="coerce"
    )

    recent["power_issue"] = (
        recent["minutes_with_power"].notna()
        & (recent["minutes_with_power"] < 60)
    )

    recent["voltage_issue"] = (
        recent["avg_voltage"].notna()
        & (
            (recent["avg_voltage"] < 216)
            | (recent["avg_voltage"] > 253)
        )
    )

    affected = recent[
        recent["power_issue"] | recent["voltage_issue"]
    ]

    affected_households = int(
        affected["meter_id"].nunique()
    )

    power_issues = int(recent["power_issue"].sum())
    voltage_issues = int(recent["voltage_issue"].sum())

    collective_events = detect_collective_anomalies(recent)

    event_count = len(collective_events)

    if event_count > 0:
        status = "Possible collective supply issue"
        message = (
            "Multiple households show simultaneous supply "
            "irregularities. This may indicate a regional issue "
            "and requires investigation."
        )

    elif affected_households > 0:
        status = "Household-level irregularities detected"
        message = (
            "Some households show power or voltage irregularities, "
            "but no qualifying collective event was identified."
        )

    else:
        status = "No qualifying irregularities detected"
        message = (
            "No qualifying power or voltage irregularities were "
            "detected in this window. This does not guarantee "
            "that the electricity supply is fault-free."
        )

    return {
        "status": status,
        "households": households,
        "affected_households": affected_households,
        "power_issues": power_issues,
        "voltage_issues": voltage_issues,
        "collective_events": event_count,
        "latest_time": latest_time,
        "window_start": window_start,
        "window_end": latest_time,
        "message": message,
        "events": collective_events
    }