import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def generate_tactical_data(n_alerts=1000, days=90):
    """
    Phase 1: Generates synthetic tactical air raid alert data.
    Uses a Multivariate Wave-First Point Process to simulate coordinated
    nationwide strikes with airspace propagation delay and strict
    regional de-confliction.
    """
    regions = [
        "Kyiv", "Kharkiv", "Lviv", "Odesa", "Dnipropetrovsk", 
        "Donetsk", "Zaporizhzhia", "Mykolaiv", "Kherson", "Poltava", 
        "Chernihiv", "Sumy", "Cherkasy", "Zhytomyr", "Vinnytsia"
    ]
    
    high_intensity = ["Kyiv", "Kharkiv", "Odesa", "Zaporizhzhia", "Dnipropetrovsk", "Donetsk"]
    # Create probabilities for regions
    region_weights = [3.0 if r in high_intensity else 1.0 for r in regions]
    region_probs = np.array(region_weights) / np.sum(region_weights)
    
    end_date = pd.Timestamp.now().floor('D')
    start_date = end_date - pd.Timedelta(days=days)
    
    # 1. Global Operational Tempo (Active vs Pause days)
    global_tempo = []
    current_day = 0
    while current_day < days:
        active_days = np.random.randint(1, 4)
        for _ in range(active_days):
            if current_day < days:
                global_tempo.append('active')
                current_day += 1
        
        pause_days = np.random.randint(2, 6)
        for _ in range(pause_days):
            if current_day < days:
                global_tempo.append('pause')
                current_day += 1

    all_alerts = []
    
    # Track last end time per region to ensure strict chronology
    last_end_time = {r: start_date for r in regions}
    
    # 2. Global Wave Generation
    current_time = start_date
    while current_time < end_date:
        day_idx = (current_time - start_date).days
        if day_idx >= days:
            break
            
        intensity = global_tempo[day_idx]
        
        if intensity == 'active':
            mean_gap_hours = np.random.uniform(2, 4)
        else:
            mean_gap_hours = np.random.uniform(6, 12)
            
        gap = pd.Timedelta(hours=np.random.exponential(mean_gap_hours))
        wave_start_time = current_time + gap
        
        if wave_start_time >= end_date:
            break
            
        # Cyclical Shift: 65% probability of a night strike (22:00 - 05:00) applied at wave level
        if np.random.rand() < 0.65:
            if not (wave_start_time.hour >= 22 or wave_start_time.hour <= 5):
                target_hour = np.random.choice([22, 23, 0, 1, 2, 3, 4, 5])
                next_time = wave_start_time.replace(hour=target_hour, minute=np.random.randint(0, 60), second=0)
                if next_time < wave_start_time:
                    next_time += pd.Timedelta(days=1)
                wave_start_time = next_time
        else:
            if wave_start_time.hour >= 22 or wave_start_time.hour <= 5:
                target_hour = np.random.randint(6, 22)
                next_time = wave_start_time.replace(hour=target_hour, minute=np.random.randint(0, 60), second=0)
                if next_time < wave_start_time:
                    next_time += pd.Timedelta(days=1)
                wave_start_time = next_time
                
        # Advance global time tracker to this wave's start time
        current_time = wave_start_time
        
        # Wave Characteristics: Threat Type
        prob = np.random.rand()
        if prob < 0.70:
            wave_duration = np.random.randint(20, 41)    # Tactical aviation
        elif prob < 0.90:
            wave_duration = np.random.randint(45, 91)    # Cruise missiles
        else:
            wave_duration = np.random.randint(120, 301)  # Loitering swarms
            
        # 3. Coordinated Regional Selection
        n_regions = np.random.randint(3, 13) # Sample between 3 and 12 regions
        wave_regions = np.random.choice(regions, size=n_regions, replace=False, p=region_probs)
        
        # 4 & 5. Airspace Propagation Jitter & Strict Regional De-confliction
        for region in wave_regions:
            jitter = pd.Timedelta(minutes=np.random.randint(5, 41))
            region_start = wave_start_time + jitter
            
            # De-confliction: Ensure alert doesn't overlap with previous alert in this region
            if region_start <= last_end_time[region]:
                region_start = last_end_time[region] + pd.Timedelta(minutes=5)
                
            region_end = region_start + pd.Timedelta(minutes=wave_duration)
            last_end_time[region] = region_end
            
            all_alerts.append({
                'Region': region,
                'Start_Time': region_start,
                'End_Time': region_end,
                'Duration_Mins': wave_duration
            })
            
    df = pd.DataFrame(all_alerts)
    
    # 6. Poisson Thinning: Randomly downsample to hit the exact target number of alerts
    if len(df) > n_alerts:
        df = df.sample(n=n_alerts, random_state=42)
    elif len(df) < n_alerts:
        # In rare cases where less alerts were generated, we warn and return all available
        print(f"Warning: Generated {len(df)} alerts, which is less than requested {n_alerts}.")
    
    # Sort chronologically per region first, then globally
    df = df.sort_values(by=['Region', 'Start_Time']).reset_index(drop=True)
    
    return df[['Region', 'Start_Time', 'End_Time']]

def engineer_defense_features(df):
    """
    Phase 2: Feature Engineering Pipeline.
    Generates non-linear and tactical features from raw logs.
    """
    df_feat = df.copy()
    
    # Feature 1: Duration_Minutes
    df_feat['Duration_Minutes'] = (df_feat['End_Time'] - df_feat['Start_Time']).dt.total_seconds() / 60.0
    
    # Feature 2: Threat_Profile
    def categorize_threat(duration):
        if duration < 40:
            return '< 40m (High-Speed/Aviation)'
        elif duration <= 120:
            return '40-120m (Missile Salvo)'
        else:
            return '> 120m (Loitering Swarm)'
            
    df_feat['Threat_Profile'] = df_feat['Duration_Minutes'].apply(categorize_threat)
    
    # Feature 3: Cyclical_Hour_Sin & Cyclical_Hour_Cos
    hour_continuous = df_feat['Start_Time'].dt.hour + (df_feat['Start_Time'].dt.minute / 60.0)
    df_feat['Cyclical_Hour_Sin'] = np.sin(2 * np.pi * hour_continuous / 24.0)
    df_feat['Cyclical_Hour_Cos'] = np.cos(2 * np.pi * hour_continuous / 24.0)
    
    # Feature 4: Inter_Arrival_Minutes
    df_feat = df_feat.sort_values(by=['Region', 'Start_Time']).reset_index(drop=True)
    df_feat['Prev_End_Time'] = df_feat.groupby('Region')['End_Time'].shift(1)
    df_feat['Inter_Arrival_Minutes'] = (df_feat['Start_Time'] - df_feat['Prev_End_Time']).dt.total_seconds() / 60.0
    
    # Drop temp column and restore chronological order overall
    df_feat = df_feat.drop(columns=['Prev_End_Time'])
    df_feat = df_feat.sort_values('Start_Time').reset_index(drop=True)
    
    return df_feat

def build_plotly_dashboard(df):
    """
    Phase 3: The Interactive Defense Dashboard.
    Generates an HTML dashboard combining three key tactical visualizations.
    """
    # KPI Calculations
    total_alerts = len(df)
    night_alerts = df['Start_Time'].dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).mean() * 100
    
    valid_pauses = df['Inter_Arrival_Minutes'].dropna()
    max_pause_hrs = (valid_pauses.max() / 60.0) if not valid_pauses.empty else 0.0
    
    # Strategic Color Mapping
    threat_colors = {
        '< 40m (High-Speed/Aviation)': '#1f77b4',  # Deep Blue
        '40-120m (Missile Salvo)': '#ff7f0e',      # Warning Orange
        '> 120m (Loitering Swarm)': '#d62728'      # Critical Red
    }

    # 1. Structural Hierarchy (Fixed-Grid)
    fig = make_subplots(
        rows=3, cols=6,
        specs=[
            [{"type": "indicator", "colspan": 2}, None, {"type": "indicator", "colspan": 2}, None, {"type": "indicator", "colspan": 2}, None],
            [{"colspan": 3}, None, None, {"colspan": 3}, None, None],
            [{"colspan": 6}, None, None, None, None, None]
        ],
        subplot_titles=(
            "", "", "", 
            "Tactical Windows: Alert Intensity Heatmap", 
            "Weapon System Profiling: Alert Duration Distribution", 
            "Operational Tempo: Inter-Arrival Decay in Kyiv"
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.15, # Increased horizontal spacing
        row_heights=[0.15, 0.40, 0.45]
    )

    # ROW 1: KPIs
    fig.add_trace(go.Indicator(
        mode="number",
        value=total_alerts,
        title={"text": "Total Simulated Alerts"}
    ), row=1, col=1)

    fig.add_trace(go.Indicator(
        mode="number",
        value=night_alerts,
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Night Strike Ratio"}
    ), row=1, col=3)

    fig.add_trace(go.Indicator(
        mode="number",
        value=max_pause_hrs,
        number={"suffix": "h", "valueformat": ".1f"},
        title={"text": "Max Operational Pause"}
    ), row=1, col=5)

    # ROW 2: Heatmap
    df_heat = df.copy()
    df_heat['DayOfWeek'] = df_heat['Start_Time'].dt.day_name()
    df_heat['HourOfDay'] = df_heat['Start_Time'].dt.hour
    
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heatmap_data = df_heat.groupby(['HourOfDay', 'DayOfWeek']).size().reset_index(name='Count')
    heatmap_pivot = heatmap_data.pivot(index='HourOfDay', columns='DayOfWeek', values='Count').reindex(columns=days_order).fillna(0)
    
    fig.add_trace(go.Heatmap(
        z=heatmap_pivot.values,
        x=heatmap_pivot.columns,
        y=heatmap_pivot.index,
        colorscale='Reds',
        colorbar=dict(
            title="Alert Frequency", 
            x=0.45, 
            y=0.55, 
            len=0.38, 
            thickness=15, 
            yanchor="middle",  # Anchor correctly vertically
            xpad=10            # Use xpad to prevent overlap instead of outward
        ),
        hovertemplate="Day: %{x}<br>Hour: %{y}:00<br>Alerts: %{z}<extra></extra>"
    ), row=2, col=1)

    # ROW 2: Histogram (Threat Distributions)
    for threat, color in threat_colors.items():
        subset = df[df['Threat_Profile'] == threat]
        fig.add_trace(go.Histogram(
            x=subset['Duration_Minutes'],
            name=threat,
            marker_color=color,
            opacity=0.75,
            xbins=dict(start=0, end=350, size=10),
            legendgroup=threat,
            showlegend=True
        ), row=2, col=4)
        
    fig.update_layout(barmode='overlay')
    fig.update_yaxes(title_text="Gap (min)", row=3, col=1, rangemode="tozero", range=[0, 4000])

    # ROW 3: Operational Tempo (Scatter)
    df_kyiv = df[df['Region'] == 'Kyiv'].copy().dropna(subset=['Inter_Arrival_Minutes'])
    
    if not df_kyiv.empty:
        median_pause = df_kyiv['Inter_Arrival_Minutes'].median()
        
        for threat, color in threat_colors.items():
            subset = df_kyiv[df_kyiv['Threat_Profile'] == threat]
            customdata = np.stack((subset['Region'], subset['Threat_Profile']), axis=-1) if not subset.empty else []
            fig.add_trace(go.Scatter(
                x=subset['Start_Time'],
                y=subset['Inter_Arrival_Minutes'],
                mode='markers',
                marker=dict(color=color, size=8, opacity=0.7),
                name=threat,
                customdata=customdata,
                hovertemplate=(
                    "<b>Region:</b> %{customdata[0]}<br>"
                    "<b>Date:</b> %{x}<br>"
                    "<b>Pause Before Strike:</b> %{y:.1f} minutes<br>"
                    "<extra></extra>"
                ),
                showlegend=False, # Hide duplicate legend
                legendgroup=threat
            ), row=3, col=1)

        # Add Median H-Line for Operational Tempo (Using Scatter to avoid add_hline indicator bug)
        x_min = df_kyiv['Start_Time'].min()
        x_max = df_kyiv['Start_Time'].max()
        fig.add_trace(go.Scatter(
            x=[x_min, x_max],
            y=[median_pause, median_pause],
            mode="lines+text",
            line=dict(color="gray", dash="dot"),
            text=[f"Median Tempo: {median_pause:.1f}m", ""],
            textposition="top right",
            textfont=dict(color="gray"),
            showlegend=False,
            hoverinfo="skip",
            opacity=0.5
        ), row=3, col=1)
    else:
        print("Warning: No alerts found for Kyiv to plot operational tempo.")

    # 4. Layout & Polish
    fig.update_layout(
        height=1100,
        title_text="Air Raid Tactical Analytics Dashboard",
        title_x=0.5,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5), # Moved legend up and centered it to avoid clipping KPI titles
        margin=dict(t=150) # Added top margin to give room for legend and titles
    )
    
    # Explicit Axis Titles & Formatting
    # Heatmap axes
    fig.update_yaxes(title_text="Hour of Day", autorange="reversed", tickmode="linear", tick0=0, dtick=4, row=2, col=1)
    fig.update_xaxes(title_text="Tactical Window (Day of Week)", row=2, col=1)
    
    # Histogram axes
    fig.update_yaxes(title_text="Count of Alerts", row=2, col=4)
    fig.update_xaxes(title_text="Duration (Minutes)", row=2, col=4)
    
    # Scatter axes
    fig.update_yaxes(title_text="Inter-Arrival Gap (Minutes)", rangemode="tozero", autorange=True, row=3, col=1)
    fig.update_xaxes(title_text="Timeline", row=3, col=1)

    # Export HTML
    output_path = "defense_dashboard.html"
    fig.write_html(output_path, include_plotlyjs='cdn')
    print(f"\nDashboard generated successfully! Open '{output_path}' in your browser to view.")

if __name__ == "__main__":
    # 1. Increase sample size to guarantee visual density
    print("Generating Tactical Data...")
    raw_data = generate_tactical_data(5000, 90) # Increased to 5000
    
    print("\nEngineering Defense Features...")
    engineered_data = engineer_defense_features(raw_data)
    
    # Debug print
    kyiv_data = engineered_data[engineered_data['Region'] == 'Kyiv']
    print(f"Kyiv alerts found: {len(kyiv_data)}")
    print(f"Valid Kyiv inter-arrival gaps: {kyiv_data['Inter_Arrival_Minutes'].notna().sum()}")
    
    if kyiv_data['Inter_Arrival_Minutes'].notna().sum() < 5:
        print("CRITICAL: Not enough data points in Kyiv to render scatter plot.")
    
    print("\nBuilding Plotly Dashboard...")
    build_plotly_dashboard(engineered_data)

    # --- EVALUATOR DIAGNOSTIC TEST ---
    print("\n--- Running Operational Data Integrity Checks ---")

    # Check 1: Negative or overly zero-inflated Inter-Arrival Gaps
    short_gaps = (engineered_data['Inter_Arrival_Minutes'] <= 5).sum()
    print(f"Alerts with an inter-arrival gap of under 5 minutes: {short_gaps}")

    # Check 2: Did chronology correction break the night-strike rule?
    night_alerts = engineered_data['Start_Time'].dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).mean()
    print(f"Percentage of alerts actually occurring at night: {night_alerts * 100:.2f}% (Expected ~60%)")
