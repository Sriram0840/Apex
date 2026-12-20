# GridPulse 

**Know the pattern. Detect the anomaly. Act before it matters.**

GridPulse is an AI-assisted household electricity monitoring and alert prototype. It analyses historical hourly smart-meter readings, detects unusual consumption patterns using Isolation Forest, identifies recorded power interruptions and flags unusual voltage readings for review.

## Features
- Household and city selection
- Daily electricity-consumption trend
- Voltage trend visualization
- Isolation Forest anomaly detection trained on each selected meter's history
- Rule-based power interruption and voltage screening alerts
- Alert sensitivity and notification-preference controls
- Data-quality indicators and recent-record explorer

## Run locally

1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Start the app:
   ```powershell
   streamlit run app.py
   ```

The two CSV files must remain in `data/`.

## Tech stacks:
Python, Pandas, Numpy, scikit-learn, plotly and streamlit.

## Dataset
Real hourly smart-meter data from 84 homes in Mathura and Bareilly, Uttar Pradesh, from 2019–2021. Fields include meter ID, timestamp, hourly kWh, average voltage, minutes with power and number of 3-minute readings received.

## Important limitations
- This is historical data, not a live smart-meter connection. The app analyses and replays historical observations; it does not claim real-time monitoring.
- No appliance-level breakdown exists in the dataset.
- AI anomalies are statistical flags for human review, not confirmed faults or theft.
- The voltage band used by the demo is a screening heuristic, not a safety certification.
- The current alert centre is in-app only; it does not send SMS, email or push notifications.

## Future enhancements:
-Instead of simply identifying an unusual reading, GridPulse compares individual household behaviour with patterns across the selected region.
-Introducing a Collective Anamoly Intelligence -- if several households experience unusual consumption or voltage behaviour around the same period, it identifies a possible shared regional event.
- Persona-driven alert intelligence. 

