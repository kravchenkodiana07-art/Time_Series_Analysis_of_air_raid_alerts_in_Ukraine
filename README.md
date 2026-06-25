# Air Raid Tactical Analytics Dashboard

## Project Overview

This repository features a defense-grade analytics pipeline (`tactical_pipeline.py`) simulating nationwide air raid alerts. Because real-world tactical logs are heavily restricted, this project constructs realistic synthetic data by employing a **Multivariate Wave-First Point Process**. 

Instead of generating unrelated random events, the pipeline mathematically models "strike waves"—coordinated multi-region attacks initiated by a global operational tempo. Regional airspace propagation (jitter) and strict inter-event de-confliction are calculated to synthesize a chronologically perfect timeline where multiple geographic areas are targeted coherently, matching modern warfare patterns.

## Architectural Rationale: Why not ARIMA?

When dealing with time-series forecasting, standard linear models like **ARIMA** (Auto-Regressive Integrated Moving Average) are frequently the default choice. However, applying ARIMA to defense-level point processes fails due to:
1. **Structural Breaks:** Warfare consists of extended operational pauses broken by intense, explosive surges. ARIMA assumes an underlying continuous function or stationary structure, which breaks when event generation stops entirely for days at a time.
2. **Extreme Zero-Inflation:** Discretized time buckets (e.g., hourly frequency) contain almost exclusively zeros during pauses, skewing standard moving averages and variances.
3. **Non-Linear Point Process Dynamics:** The core metric is an event occurring at a *discrete timestamp* with an exact start and end duration, rather than a continuous metric (like temperature) sampled over regular intervals. Event-driven multivariate point processes mathematically handle clustering, non-uniform durations, and categorical risk profiles far better.

## Technical Specifications

The solution utilizes pure Python with the following libraries:
- `pandas` (for highly optimized temporal data manipulation and feature engineering)
- `numpy` (for exponential distributions, Poisson thinning, and mathematical vectorization)
- `plotly` (for constructing interactive, executive-ready HTML visualization matrices)

## How to Execute

1. Clone this repository and navigate to the project root.
2. Ensure you have Python 3 installed.
3. Set up a virtual environment and install the required dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install pandas numpy plotly
   ```
4. Run the data generator and dashboard builder:
   ```bash
   python3 tactical_pipeline.py
   ```
5. Open the generated `defense_dashboard.html` file in your preferred web browser to view the interactive visualizations. You can do this by double-clicking the file in your file explorer or by opening it directly from your browser.

## Output

Running the script outputs an interactive file named `defense_dashboard.html` in the root directory. 

This dashboard is fully self-contained (requires no backend server) and is designed for offline intelligence review. It provides three critical panes of tactical comprehension:
- **KPI Row:** Executive summary containing Total Simulated Alerts, Night Strike Ratio, and Max Operational Pause.
- **Alert Intensity Heatmap:** Hour-by-Day clustering to reveal "Tactical Windows."
- **Weapon System Profiling:** Distribution of incident lengths categorized strictly by suspected strike platform (Tactical Aviation, Cruise Missile, Loitering Swarm).
- **Operational Tempo:** A temporal decay scatter plot showing the raw "Inter-Arrival" gap leading into a subsequent strike, illustrating the exhaustion of operational pauses over time.