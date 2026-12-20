from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

from src.analytics import (
    load_data,
    detect_anomalies,
    build_alerts,
    detect_collective_anomalies,
    build_quick_brief
)

st.set_page_config(
    page_title="GridPulse | Energy Intelligence",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.stDeployButton,
[data-testid = "stAppDeployButton"] {display: none!important;vsisibility: hidden!important;height: 0!important; width: 0!important; position: absolute !important;overflow: hidden!important;}
.stApp {background: #0b1220; color: #e8eef9;}
[data-testid="stSidebar"] {background: #111c30;}
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {
    background:#14223a;
    border:1px solid #263a59;
    padding:14px;
    border-radius:12px;
}
.gp-sub {color:#9fb1cc; font-size:0.95rem;}
.gp-pill {
    display:inline-block;
    padding:5px 10px;
    border-radius:20px;
    background:#173b46;
    color:#70e0c0;
    font-size:12px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ GridPulse")
st.markdown("**Know the pattern. Detect the anomaly. Act before it matters.**")
st.markdown(
    '<span class="gp-pill">AI-powered household electricity intelligence</span>',
    unsafe_allow_html=True
)
st.caption(
    "Historical smart-meter analysis • Mathura & Bareilly, Uttar Pradesh • 2019–2021"
)

DATA_DIR = Path(__file__).parent / "data"


@st.cache_data(show_spinner="Loading smart-meter dataset…")
def get_data():
    return load_data(str(DATA_DIR))


try:
    raw, meters = get_data()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.info("Keep both CSV files inside the project's data/ folder.")
    st.stop()

# DATA NORMALIZATION
raw = raw.copy()
meters = meters.copy()

raw["meter_id"] = raw["meter_id"].astype(str)
meters["meter_id"] = meters["meter_id"].astype(str)

raw["datetime"] = pd.to_datetime(raw["datetime"], errors="coerce")
meters["city"] = meters["city"].astype(str).str.strip()

raw = raw.dropna(subset=["datetime", "meter_id"])

# SIDEBAR FILTERS
with st.sidebar:

    st.header("Monitoring controls")

    city_options = ["All cities"] + sorted(
        meters["city"].dropna().unique().tolist()
    )

    city = st.selectbox("City", city_options)

    if city == "All cities":
        available = meters.copy()
    else:
        available = meters[meters["city"] == city].copy()

    household_options = ["All households"] + sorted(
        available["meter_id"].unique().tolist()
    )

    selected_household = st.selectbox(
        "Household meter",
        household_options
    )

    # Get the correct meter IDs for the selected filters
    if selected_household == "All households":
        selected_ids = available["meter_id"].tolist()
    else:
        selected_ids = [selected_household]

    st.divider()

    sensitivity = st.select_slider(
        "AI sensitivity",
        options=["Low", "Balanced", "High"],
        value="Balanced"
    )

    contamination = {
        "Low": 0.01,
        "Balanced": 0.025,
        "High": 0.05
    }[sensitivity]

    alert_mode = st.radio(
        "Alert preference",
        ["Important alerts only", "All detected alerts"],
        index=0
    )

    st.caption(
        "Designed for a user who values preparedness "
        "and prefers fewer, meaningful notifications."
    )

# CORRECT HOUSEHOLD AND CITY FILTERING


selected_raw = raw[
    raw["meter_id"].isin(selected_ids)
].copy()

if selected_raw.empty:
    st.warning("No readings available for this selection.")
    st.stop()

selected_raw = selected_raw.sort_values(
    ["meter_id", "datetime"]
)

min_date = raw["datetime"].min().date()
max_date = raw["datetime"].max().date()

with st.sidebar:
    date_range = st.date_input(
        "Analysis period",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# Filter the actual household records by date
selected_view = selected_raw[
    (selected_raw["datetime"].dt.date >= start_date)
    & (selected_raw["datetime"].dt.date <= end_date)
].copy()

if selected_view.empty:
    st.warning("No records available for the selected date range.")
    st.stop()

#TWIST ROUND 
# 60-SECOND INTELLIGENCE BRIEFING

st.markdown("---")
st.subheader("⚡ 60-Second Intelligence Briefing")

# Common timestamp for every city selection
brief_reference_time = min(
    raw["datetime"].max(),
    pd.Timestamp(end_date) + pd.Timedelta(days=1)
    - pd.Timedelta(microseconds=1)
)

brief = build_quick_brief(
    selected_view,
    reference_time=brief_reference_time,
    monitored_households=selected_raw["meter_id"].nunique()
)

st.caption(
    "Based on the latest available historical readings"
)

if brief["latest_time"] is not None:

    st.caption(
        f"Analysis window: {brief['window_start']:%d %b %Y, %H:%M} "
        f"to {brief['window_end']:%d %b %Y, %H:%M}"
    )

    # Four quick metrics
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Households monitored",
        brief["households"]
    )

    c2.metric(
        "Households affected",
        brief["affected_households"]
    )

    c3.metric(
        "Collective events",
        brief["collective_events"]
    )

    c4.metric(
        "Power interruptions",
        brief["power_issues"]
    )

    # Main status
    st.markdown("### Regional assessment")

    if brief["collective_events"] > 0:
        st.warning(f"⚠️ {brief['status']}")
    elif brief["affected_households"] > 0:
        st.info(f"🔎 {brief['status']}")
    else:
        st.success(f"✓ {brief['status']}")

    st.write(brief["message"])

    if brief["collective_events"] > 0:
        st.markdown("**Latest possible collective event**")

        st.dataframe(
            brief["events"].head(5),
            use_container_width=True,
            hide_index=True
        )

    elif brief["affected_households"] > 0:
        st.write(
            "Recommended action: Review the affected household readings "
            "and check whether the irregularities repeat."
        )

    else:
        st.write(
            "Recommended action: Continue monitoring and review "
            "future readings for recurring irregularities."
        )

else:
    st.info(brief["message"])

st.markdown("---")


# HOUSEHOLD-LEVEL AND CITY-LEVEL AGGREGATION

is_all_households = selected_household == "All households"

if is_all_households:

    # Sum consumption across households at each timestamp.
    # Average voltage and powered minutes across households.
    analysis_data = (
        selected_raw.groupby("datetime")
        .agg(
            kwh=("kwh", "sum"),
            avg_voltage=("avg_voltage", "mean"),
            minutes_with_power=("minutes_with_power", "mean"),
            readings=("readings", "mean")
        )
        .reset_index()
        .sort_values("datetime")
    )

    display_name = (
        "All cities" if city == "All cities"
        else city
    )

    heading = f"Regional overview · {display_name}"

else:

    analysis_data = selected_raw[
        selected_raw["meter_id"] == selected_household
    ].copy()

    analysis_data = analysis_data.sort_values("datetime")

    meta = available[
        available["meter_id"] == selected_household
    ].iloc[0]

    display_name = meta["city"]
    heading = f"Household overview · {selected_household}"

# AI ANOMALY DETECTION
with st.spinner("Analysing electricity consumption patterns..."):

    analysed = detect_anomalies(
        analysis_data,
        contamination
    )

view = analysed[
    (analysed["datetime"].dt.date >= start_date)
    & (analysed["datetime"].dt.date <= end_date)
].copy()



# ALERT GENERATION
# Generate AI consumption alerts from the selected
# household or aggregated regional consumption series.

ai_alerts = build_alerts(view)

# We generate power and voltage alerts separately
# from original household-level records.
# This prevents averaging from hiding problems.

if not ai_alerts.empty:
    ai_alerts = ai_alerts[
        ai_alerts["type"] == "Unusual consumption pattern"
    ].copy()

    if is_all_households:
        ai_alerts["meter_id"] = "Regional aggregate"
    else:
        ai_alerts["meter_id"] = selected_household

    ai_alerts["severity"] = "Medium"


# Generate actual household-level alerts
household_alert_rows = []

for r in selected_view.itertuples(index=False):

    # Power interruption
    if pd.notna(r.minutes_with_power) and r.minutes_with_power < 60:

        mins = max(0, 60 - int(r.minutes_with_power))

        household_alert_rows.append({
            "datetime": r.datetime,
            "type": "Power interruption",
            "severity": "High" if mins >= 15 else "Medium",
            "explanation": (
                f"Household {r.meter_id} experienced "
                f"approximately {mins} minutes without power."
            ),
            "action": (
                "Check whether the interruption is isolated "
                "or recurring."
            ),
            "meter_id": r.meter_id
        })

    # Voltage screening
    if pd.notna(r.avg_voltage) and (
        r.avg_voltage < 216 or r.avg_voltage > 253
    ):

        household_alert_rows.append({
            "datetime": r.datetime,
            "type": "Unusual voltage reading",
            "severity": "High",
            "explanation": (
                f"Household {r.meter_id} recorded "
                f"{r.avg_voltage:.1f} V, outside the "
                "216–253 V screening band."
            ),
            "action": (
                "Review repeated readings and contact "
                "the electricity provider if the pattern persists."
            ),
            "meter_id": r.meter_id
        })


household_alerts = pd.DataFrame(household_alert_rows)

if household_alerts.empty:
    household_alerts = pd.DataFrame(
        columns=[
            "datetime", "type", "severity",
            "explanation", "action", "meter_id"
        ]
    )

alerts = pd.concat(
    [ai_alerts, household_alerts],
    ignore_index=True
)

if not alerts.empty:

    alerts = alerts.sort_values(
        "datetime",
        ascending=False
    )

    if alert_mode == "Important alerts only":
        alerts = alerts[
            alerts["severity"] == "High"
        ]
# COLLECTIVE ANOMALY INTELLIGENCE (CAI)

if is_all_households:
    cai_events = detect_collective_anomalies(selected_view)
else:
    cai_events = pd.DataFrame()

# CAI DIAGNOSTICS

with st.expander("🔍 CAI Detection Diagnostics"):

    diagnostic = selected_view.copy()

    diagnostic["power_issue"] = (
        diagnostic["minutes_with_power"].notna()
        & (diagnostic["minutes_with_power"] < 60)
    )

    diagnostic["voltage_issue"] = (
        diagnostic["avg_voltage"].notna()
        & (
            (diagnostic["avg_voltage"] < 216)
            | (diagnostic["avg_voltage"] > 253)
        )
    )

    diagnostic["any_issue"] = (
        diagnostic["power_issue"]
        | diagnostic["voltage_issue"]
    )

    st.write(
        "Households monitored:",
        diagnostic["meter_id"].nunique()
    )

    st.write(
        "Household-hours with power interruptions:",
        int(diagnostic["power_issue"].sum())
    )

    st.write(
        "Household-hours with unusual voltage:",
        int(diagnostic["voltage_issue"].sum())
    )

    st.write(
        "Household-hours with either issue:",
        int(diagnostic["any_issue"].sum())
    )

    simultaneous = (
        diagnostic[diagnostic["any_issue"]]
        .groupby("datetime")
        .agg(
            affected_households=("meter_id", "nunique")
        )
        .sort_values(
            "affected_households",
            ascending=False
        )
    )

    if not simultaneous.empty:

        st.metric(
            "Maximum households affected simultaneously",
            int(simultaneous["affected_households"].max())
        )

        st.write("Top 10 timestamps with simultaneous irregularities")

        st.dataframe(
            simultaneous.head(10),
            use_container_width=True
        )

    else:

        st.warning(
            "No power or voltage irregularities were detected "
            "in this selected period."
        )

# METRICS
# Total energy consumption:
# Sum individual household consumption.
total = float(selected_view["kwh"].fillna(0).sum())

# Average hourly energy per household
household_count = selected_view["meter_id"].nunique()

avg = (
    total / (len(view) * household_count)
    if len(view) and household_count
    else 0
)

# Count actual household interruption-hours
cuts = int(
    (selected_view["minutes_with_power"] < 60).sum()
)

anoms = int(view["ai_anomaly"].sum())

# DASHBOARD HEADER

st.subheader(heading)

st.markdown(
    f'<p class="gp-sub">'
    f'{display_name} · {start_date} to {end_date}'
    f'</p>',
    unsafe_allow_html=True
)

st.caption(
    f"Monitoring {household_count} household(s) "
    f"across {selected_view['meter_id'].nunique()} selected meter(s)."
)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Energy consumed",
    f"{total:,.1f} kWh"
)

c2.metric(
    "Average hourly use / household",
    f"{avg:.3f} kWh"
)

c3.metric(
    "Power-cut household-hours",
    f"{cuts:,}"
)

c4.metric(
    "AI anomalies",
    f"{anoms:,}"
)

c5.metric(
    "Actionable alerts",
    f"{len(alerts):,}"
)
# CONSUMPTION AND VOLTAGE CHARTS

st.divider()

left, right = st.columns([1.6, 1])

with left:

    st.subheader("Consumption pattern")

    daily = (
        view.set_index("datetime")["kwh"]
        .resample("D")
        .sum()
        .reset_index()
    )

    fig = px.line(
        daily,
        x="datetime",
        y="kwh",
        labels={
            "datetime": "Date",
            "kwh": "Daily consumption (kWh)"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)


with right:

    st.subheader("Supply voltage")

    voltage = selected_view.dropna(
        subset=["avg_voltage"]
    ).copy()

    if not voltage.empty:

        vf = px.scatter(
            voltage,
            x="datetime",
            y="avg_voltage",
            color="meter_id" if is_all_households else None,
            labels={
                "avg_voltage": "Average voltage (V)",
                "datetime": "Time",
                "meter_id": "Household"
            }
        )

        vf.add_hrect(
            y0=216,
            y1=253,
            fillcolor="green",
            opacity=0.06,
            line_width=0
        )

        vf.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(vf, use_container_width=True)

    else:
        st.info("No voltage readings in this period.")

# ALERT CENTRE

st.divider()

st.subheader("🚨 Intelligent alert centre")

st.caption(
    "Alerts combine household-level meter signals "
    "with Isolation Forest consumption anomaly detection. "
    "AI anomalies are indicators for review, not confirmed faults."
)

if alerts.empty:

    st.success(
        "No alerts match the current filters. "
        "GridPulse continues monitoring the selected historical period."
    )

else:

    for r in alerts.head(40).itertuples(index=False):

        with st.container(border=True):

            a, b = st.columns([1, 5])

            a.markdown(
                "🔴 **HIGH**"
                if r.severity == "High"
                else "🟠 **MEDIUM**"
            )

            b.markdown(
                f"**{r.type}** · "
                f"{r.datetime:%d %b %Y, %H:%M}"
            )

            b.caption(f"Household: {r.meter_id}")

            b.write(r.explanation)

            b.caption(
                "Suggested action: " + r.action
            )

    if len(alerts) > 40:
        st.caption(
            f"Showing the 40 most recent alerts "
            f"out of {len(alerts)}."
        )

# COLLECTIVE ANOMALY INTELLIGENCE DASHBOARD

st.divider()

st.subheader("🌐 Collective Anomaly Intelligence")

st.caption(
    "CAI compares household-level power availability and voltage "
    "at matching timestamps to identify possible shared regional events."
)

if not is_all_households:

    st.info(
        "Select 'All households' to activate Collective Anomaly "
        "Intelligence. CAI requires multiple household readings."
    )

elif cai_events.empty:

    st.success(
        "No qualifying collective supply irregularities were "
        "identified in the selected historical period."
    )

else:

    peak_households = int(
        cai_events["affected_households"].max()
    )

    total_events = len(cai_events)

    ca1, ca2, ca3 = st.columns(3)

    ca1.metric(
        "Possible collective events",
        f"{total_events:,}"
    )

    ca2.metric(
        "Maximum affected households",
        f"{peak_households:,}"
    )

    ca3.metric(
        "Households monitored",
        f"{household_count:,}"
    )

    st.warning(
        "Possible shared electricity irregularities detected. "
        "These signals require verification and do not confirm "
        "a regional grid failure."
    )

    st.markdown("**Detected collective events**")

    cai_display = cai_events.rename(
        columns={
            "datetime": "Timestamp",
            "affected_households": "Affected households",
            "power_interruption_households": "Power interruption households",
            "voltage_anomaly_households": "Voltage anomaly households",
            "event_type": "Event classification",
            "affected_meters": "Affected meter IDs"
        }
    )

    st.dataframe(
        cai_display,
        use_container_width=True,
        hide_index=True
    )

# DATA QUALITY
st.divider()

st.subheader("📊 Data quality & context")

q1, q2, q3 = st.columns(3)

q1.metric(
    "Meter readings",
    f"{len(selected_view):,}"
)

q2.metric(
    "Incomplete household-hours",
    f"{int((selected_view.readings < 20).sum()):,}"
)

q3.metric(
    "Missing voltage values",
    f"{int(selected_view.avg_voltage.isna().sum()):,}"
)

st.info(
    "GridPulse analyses historical hourly readings. "
    "This dataset does not contain appliance-level usage "
    "or live meter connectivity. The notification centre "
    "is a demonstrator; it does not send real SMS, email "
    "or push messages."
)

# RECENT RECORDS

with st.expander("View recent meter records"):

    st.dataframe(
        selected_view[
            [
                "datetime",
                "meter_id",
                "kwh",
                "avg_voltage",
                "minutes_with_power",
                "readings"
            ]
        ].tail(100),
        use_container_width=True,
        hide_index=True
    )


st.caption(
    "Dataset: CEEW smart-meter study, "
    "Harvard Dataverse DOI: 10.7910/DVN/GOCHJH. "
    "Voltage band is an app screening heuristic, "
    "not a safety certification."
)
