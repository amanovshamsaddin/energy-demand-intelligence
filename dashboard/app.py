"""DataVery | Energy Demand Intelligence — historical forecasting dashboard.

Run from the project root: python -m streamlit run dashboard/app.py
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
NAVY, TEAL, BLUE, AMBER = "#16324F", "#168C87", "#4D7EA8", "#B66B17"
MUTED, GRID = "#64748B", "#E3EAF1"
RISK = {"NORMAL": "#378C76", "ELEVATED": "#D9A041", "HIGH": "#C45F54"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
METRIC_LABELS = {"model": "Model", "mae_mw": "MAE (MW)", "rmse_mw": "RMSE (MW)",
                 "mape_pct": "MAPE (%)", "r2": "R²", "peak_mae_mw": "Daily peak MAE (MW)"}
FEATURE_LABELS = {"hour_sin": "Hour (sine)", "hour_cos": "Hour (cosine)",
                  "weekday_sin": "Weekday (sine)", "weekday_cos": "Weekday (cosine)",
                  "month_sin": "Month (sine)", "month_cos": "Month (cosine)",
                  "is_weekend": "Weekend", "is_public_holiday": "Public holiday",
                  "forecast_horizon_hours": "Forecast horizon", "demand_lag_24h": "Demand 24h earlier",
                  "demand_lag_48h": "Demand 48h earlier", "demand_lag_168h": "Demand 7 days earlier",
                  "previous_day_mean": "Previous day mean", "previous_day_max": "Previous day maximum",
                  "previous_week_mean": "Previous week mean"}

st.set_page_config(page_title="Energy Demand Intelligence | DataVery", page_icon="⚡", layout="wide")


@st.cache_data
def load_data():
    forecasts = pd.read_parquet(DATA / "forecast_intelligence.parquet")
    market = pd.read_parquet(DATA / "energy_weather_hourly.parquet")
    for frame in (forecasts, market):
        frame["hour_start_aest"] = pd.to_datetime(frame["hour_start_aest"])
    forecasts = forecasts.sort_values("hour_start_aest").reset_index(drop=True)
    market = market.sort_values("hour_start_aest").reset_index(drop=True)
    validation = pd.read_csv(REPORTS / "validation_metrics.csv")
    test = pd.read_csv(REPORTS / "test_metrics.csv")
    risk = pd.read_csv(REPORTS / "risk_metrics.csv").iloc[0]
    horizon = pd.read_csv(REPORTS / "horizon_metrics.csv")
    return forecasts, market, validation, test, risk, horizon


@st.cache_data
def load_importance():
    path = REPORTS / "feature_importance.csv"
    return pd.read_csv(path) if path.exists() else None


def chart(fig, height=380, hover="closest"):
    fig.update_layout(template="plotly_white", height=height,
                      paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(color=NAVY, size=13),
                      title_font=dict(size=17),
                      margin=dict(l=12, r=18, t=55, b=35),
                      hovermode=hover,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def risk_style(value):
    return {"NORMAL": "background-color:#DCFCE7;color:#166534;font-weight:bold",
            "ELEVATED": "background-color:#FEF3C7;color:#92400E;font-weight:bold",
            "HIGH": "background-color:#FEE2E2;color:#991B1B;font-weight:bold"}.get(value, "")


def display_table(frame, risk_column=None, height=None):
    numeric = frame.select_dtypes(include="number").columns
    formats = {column: "{:,.2f}" for column in numeric}
    if "R²" in formats:
        formats["R²"] = "{:.4f}"
    styled = frame.style.format(formats, na_rep="—")
    if risk_column:
        styled = styled.map(risk_style, subset=[risk_column])
    options = dict(hide_index=True, width="stretch")
    if height is not None:
        options["height"] = height
    st.dataframe(styled, **options)


def policy_stats(frame, broad=False):
    actual = frame["actual_high_demand"].astype(bool)
    flagged = frame["risk_level"].isin(["HIGH", "ELEVATED"] if broad else ["HIGH"])
    tp, fp, fn = int((actual & flagged).sum()), int((~actual & flagged).sum()), int((actual & ~flagged).sum())
    return {"Precision (%)": 100 * tp / max(tp + fp, 1), "Recall (%)": 100 * tp / max(tp + fn, 1),
            "Detected high-demand hours": tp, "Missed high-demand hours": fn,
            "False alerts": fp, "Hours requiring review": int(flagged.sum())}, flagged


try:
    forecasts, market, validation, test, risk, horizon = load_data()
except FileNotFoundError as exc:
    st.error(f"Required project output missing: {exc.filename}")
    st.stop()

model = str(forecasts["model"].iloc[0])
selected = test.loc[test["model"].eq(model)].iloc[0]
baseline = test.loc[test["model"].eq("Previous-Day Naive")].iloc[0]
seasonal = test.loc[test["model"].eq("Seasonal Naive")].iloc[0]
improvement = 100 * (1 - selected["mae_mw"] / baseline["mae_mw"])
threshold = float(risk["high_demand_threshold_mw"])

with st.sidebar:
    st.markdown("### ⚡ DataVery")
    st.caption("ENERGY ANALYTICS / VICTORIA")
    st.divider()
    st.markdown("**Study region** · VIC1")
    st.markdown("**Market history** · 2022–2025")
    st.markdown("**Forecast backtest** · 2025")
    st.markdown(f"**Selected model** · {model}")
    st.markdown("**Forecast origin** · 00:00 AEST")
    st.markdown("**Horizon** · 24 hourly intervals")
    st.divider()
    st.markdown("**Data sources**")
    st.markdown("[AEMO market data](https://aemo.com.au/)  \n[Open-Meteo / ERA5](https://open-meteo.com/en/docs/historical-weather-api)")
    st.divider()
    st.caption("Independent portfolio project. Historical backtest only; not affiliated with AEMO and not intended for live grid dispatch.")

st.title("⚡ Energy Demand Intelligence")
st.caption("DATAVERY  /  VICTORIAN ELECTRICITY MARKET  /  DAY-AHEAD FORECASTING")
st.info("Historical decision-support prototype · 365 daily forecasts from 2025 · Not a live forecasting service.")
cols = st.columns(4)
for col, label, value, help_text in zip(cols,
        ["Forecast MAE", "Benchmark improvement", "Test MAPE", "Interval coverage"],
        [f"{selected['mae_mw']:,.2f} MW", f"{improvement:.2f}%", f"{selected['mape_pct']:.2f}%", f"{risk['interval_coverage_pct']:.2f}%"],
        ["Mean absolute hourly error in 2025.", "MAE reduction versus yesterday's demand.",
         "Mean absolute percentage error, not prediction accuracy.", "Observed coverage of approximate 90% empirical intervals."]):
    col.metric(label, value, border=True, help=help_text)

forecast_tab, market_tab, risk_tab, model_tab = st.tabs([
    "Forecast Explorer", "Market Intelligence", "Risk Monitor", "Model Performance"])

# FORECAST EXPLORER
with forecast_tab:
    st.header("Day-ahead demand outlook")
    a, b, c = st.columns([2, 1, 1])
    chosen = a.date_input("Forecast date (fixed AEST)", date(2025, 7, 14),
                          min_value=date(2025, 1, 1), max_value=date(2025, 12, 31))
    show_actual = b.toggle("Reveal actual demand", value=True)
    show_baseline = c.toggle("Compare previous day", value=False)
    day = forecasts.loc[forecasts["hour_start_aest"].dt.date.eq(chosen)].copy()
    if len(day) != 24:
        st.error("Incomplete forecast day: expected 24 hourly records.")
        st.stop()
    peak = day.loc[day["predicted_demand_mw"].idxmax()]
    high = int(day["risk_level"].eq("HIGH").sum())
    elevated = int(day["risk_level"].eq("ELEVATED").sum())
    a, b, c, d = st.columns(4)
    a.metric("Forecast peak", f"{peak['predicted_demand_mw']:,.0f} MW")
    b.metric("Peak hour start", peak["hour_start_aest"].strftime("%H:%M") + " AEST")
    c.metric("High alert hours", high)
    d.metric("Elevated alert hours", elevated)
    with st.container(border=True):
        st.markdown(f"**Operational outlook · {chosen:%d %B %Y}**")
        message = (f"Predicted peak: {peak['predicted_demand_mw']:,.0f} MW at "
                   f"{peak['hour_start_aest']:%H:%M} AEST. "
                   f"{high} high and {elevated} elevated alert hours relative to the {threshold:,.0f} MW threshold.")
        if high or elevated:
            st.warning(message)
        else:
            st.success(message)
        if show_actual:
            st.caption(f"Retrospective check: daily MAE {day['absolute_error_mw'].mean():,.2f} MW · "
                       f"Actual peak {day['actual_demand_mw'].max():,.2f} MW · "
                       f"{int(day['actual_high_demand'].sum())} actual high-demand hours.")
    fig = go.Figure()
    x = day["hour_start_aest"]
    fig.add_trace(go.Scatter(x=x, y=day["upper_bound_mw"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=day["lower_bound_mw"], line=dict(width=0), fill="tonexty",
                            fillcolor="rgba(77,126,168,0.20)", name="Approx. 90% interval", hoverinfo="skip"))
    if show_actual:
        fig.add_trace(go.Scatter(x=x, y=day["actual_demand_mw"], name="Actual demand", line=dict(color=NAVY, width=3), hovertemplate="%{y:,.0f} MW"))
    if show_baseline:
        fig.add_trace(go.Scatter(x=x, y=day["previous_day_naive_mw"], name="Previous day", line=dict(color=MUTED, dash="dot"), hovertemplate="%{y:,.0f} MW"))
    fig.add_trace(go.Scatter(x=x, y=day["predicted_demand_mw"], name=f"{model} forecast",
                            line=dict(color=AMBER, width=3, dash="dash"), hovertemplate="%{y:,.0f} MW"))
    fig.add_hline(y=threshold, line_dash="dot", line_color="#B45309", annotation_text="High-demand threshold")
    fig.update_xaxes(title="Hour start — fixed AEST", tickformat="%H:%M", range=[x.iloc[0], x.iloc[-1]])
    fig.update_yaxes(title="Demand (MW)", tickformat=",.0f")
    chart(fig, height=440, hover="x unified")
    st.subheader("Hourly forecast and alert register")
    labels = {"hour_start_aest": "Hour start (AEST)", "predicted_demand_mw": "Forecast (MW)",
              "lower_bound_mw": "Lower estimate (MW)", "upper_bound_mw": "Upper estimate (MW)", "risk_level": "Risk level"}
    if show_actual:
        labels.update({"actual_demand_mw": "Actual (MW)", "absolute_error_mw": "Absolute error (MW)"})
    if show_baseline:
        labels["previous_day_naive_mw"] = "Previous day (MW)"
    table = day[list(labels)].rename(columns=labels)
    display_table(table, "Risk level", height=430)
    st.download_button("Download hourly forecast CSV", table.to_csv(index=False),
                       file_name=f"energy_forecast_{chosen}.csv", mime="text/csv")

# MARKET INTELLIGENCE
with market_tab:
    st.header("Historical market intelligence")
    year = st.selectbox("Analysis period — applies to all charts in this tab", ["All years", 2022, 2023, 2024, 2025])
    filtered = market if year == "All years" else market.loc[market["hour_start_aest"].dt.year.eq(year)]
    period = "2022–2025" if year == "All years" else str(year)
    hourly = filtered.assign(hour=filtered["hour_start_aest"].dt.hour).groupby("hour", as_index=False).agg(
        demand=("demand_mw", "mean"), price=("price_aud_mwh", "mean"),
        negative=("negative_price_intervals", "sum"), total=("observations", "sum"))
    hourly["negative_pct"] = 100 * hourly["negative"] / hourly["total"]
    a, b, c, d = st.columns(4)
    a.metric("Average demand", f"{filtered['demand_mw'].mean():,.0f} MW", border=True)
    b.metric("Highest five-minute demand", f"{filtered['peak_demand_mw'].max():,.0f} MW", border=True)
    c.metric("Average wholesale price", f"${filtered['price_aud_mwh'].mean():,.2f}/MWh", border=True)
    d.metric("Negative price intervals", f"{100*hourly['negative'].sum()/hourly['total'].sum():.1f}%", border=True)
    peak_h = hourly.loc[hourly["demand"].idxmax()]
    low_h = hourly.loc[hourly["demand"].idxmin()]
    st.markdown(f"**Market insight:** Average demand peaks at {int(peak_h['hour']):02d}:00 AEST "
                f"({peak_h['demand']:,.0f} MW), {100*(peak_h['demand']/low_h['demand']-1):.1f}% above the lowest average hour.")
    fig = px.line(hourly, x="hour", y="demand", markers=True, title=f"Typical daily demand · {period}",
                  color_discrete_sequence=[NAVY], labels={"hour": "Hour start (AEST)", "demand": "Average MW"})
    fig.update_xaxes(dtick=1, range=[-.5, 23.5]); fig.update_yaxes(tickformat=",.0f")
    chart(fig, 320, "x unified")
    left, right = st.columns(2)
    with left:
        fig = px.bar(hourly, x="hour", y="price", title="Average wholesale price", color_discrete_sequence=[BLUE], labels={"hour": "Hour (AEST)", "price": "AUD/MWh"})
        fig.update_xaxes(dtick=3, range=[-.5, 23.5]); chart(fig, 320)
    with right:
        fig = px.bar(hourly, x="hour", y="negative_pct", title="Negative-price frequency", color_discrete_sequence=[TEAL], labels={"hour": "Hour (AEST)", "negative_pct": "Five-minute intervals (%)"})
        fig.update_xaxes(dtick=3, range=[-.5, 23.5]); chart(fig, 320)
    st.subheader("Weather and demand")
    sample = filtered.sample(n=min(12000, len(filtered)), random_state=42)
    bins = filtered.assign(temp_bin=filtered["temperature_c"].round()).groupby("temp_bin", as_index=False).agg(
        demand=("demand_mw", "mean"), n=("demand_mw", "size"))
    bins = bins[bins["n"] >= 30]
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=sample["temperature_c"], y=sample["demand_mw"], mode="markers", name="Hourly observations (sample)", marker=dict(color=BLUE, size=4, opacity=.16), hovertemplate="%{x:.1f}°C · %{y:,.0f} MW"))
    fig.add_trace(go.Scatter(x=bins["temp_bin"], y=bins["demand"], customdata=bins["n"], mode="lines+markers", name="Mean by temperature bin", line=dict(color=AMBER, width=3), hovertemplate="%{x:.0f}°C · %{y:,.0f} MW<br>%{customdata} hours"))
    fig.update_xaxes(title="Melbourne temperature (°C)"); fig.update_yaxes(title="Hourly demand (MW)", tickformat=",.0f")
    chart(fig, 400)
    st.caption(f"{period}: {len(sample):,} displayed hourly points; bin averages use all selected records and require at least 30 observations. Melbourne is a proxy for Victoria; association is not causation.")
    st.subheader("Weekly operational demand profile")
    local = filtered["hour_start_aest"].dt.tz_localize("Etc/GMT-10").dt.tz_convert("Australia/Melbourne")
    heat = filtered.assign(day=local.dt.day_name(), hour=local.dt.hour).pivot_table(index="day", columns="hour", values="demand_mw", aggfunc="mean").reindex(index=DAYS, columns=range(24))
    fig = go.Figure(go.Heatmap(z=heat.to_numpy(), x=list(range(24)), y=DAYS, colorscale="YlGnBu", colorbar=dict(title="MW"), hovertemplate="%{y} %{x}:00<br>%{z:,.0f} MW<extra></extra>"))
    fig.update_xaxes(title="Hour — Melbourne local time", dtick=1); fig.update_yaxes(autorange="reversed")
    chart(fig, 335)
    st.caption("Year selection uses fixed AEST market timestamps; the heatmap converts to Melbourne local time, including daylight saving.")

# RISK MONITOR
with risk_tab:
    st.header("High-demand risk monitor")
    st.caption(f"Threshold: {threshold:,.2f} MW · 95th percentile of training and validation hourly demand (2022–2024, excluding warm-up).")
    counts = forecasts["risk_level"].value_counts().reindex(list(RISK), fill_value=0)
    for col, level in zip(st.columns(3), RISK):
        col.metric(f"{level.title()} hours", f"{counts[level]:,}", border=True)
    fig = go.Figure()
    for level, color in RISK.items():
        n = int(counts[level]); pct = 100*n/len(forecasts)
        fig.add_trace(go.Bar(x=[pct], y=["2025"], orientation="h", name=level, marker_color=color,
                             customdata=[n], text=[f"{pct:.1f}%"], textposition="inside", hovertemplate="%{customdata:,} hours · %{x:.1f}%"))
    fig.update_layout(barmode="stack"); fig.update_xaxes(range=[0,100], title="Share of forecast hours (%)"); fig.update_yaxes(showticklabels=False)
    chart(fig, 170)
    st.subheader("Alert policy trade-off")
    strict, strict_flags = policy_stats(forecasts)
    broad, broad_flags = policy_stats(forecasts, True)
    comparison = pd.DataFrame([strict, broad], index=["HIGH only", "HIGH + ELEVATED"]).rename_axis("Policy").reset_index()
    display_table(comparison)
    left, right = st.columns(2)
    with left:
        fig = px.bar(comparison, x="Policy", y=["Precision (%)", "Recall (%)"], barmode="group", title="Detection performance", color_discrete_sequence=[BLUE, TEAL], labels={"value": "Percent", "variable": "Metric"})
        fig.update_yaxes(range=[0,100]); chart(fig, 315)
    with right:
        fig = px.bar(comparison, x="Policy", y=["Detected high-demand hours", "False alerts"], barmode="stack", title="Review workload", color_discrete_sequence=[TEAL, AMBER], labels={"value": "Hours", "variable": "Outcome"})
        chart(fig, 315)
    extra = broad["Hours requiring review"] - strict["Hours requiring review"]
    recovered = broad["Detected high-demand hours"] - strict["Detected high-demand hours"]
    st.markdown(f"**Decision insight:** Expanding to ELEVATED alerts recovers **{recovered:,}** additional actual high-demand hours, at the cost of **{extra:,}** extra hours requiring review.")
    st.subheader("Priority review register")
    policy = st.radio("Review policy", ["HIGH only", "HIGH + ELEVATED"], horizontal=True)
    flagged = strict_flags if policy == "HIGH only" else broad_flags
    labels = {"hour_start_aest": "Hour start (AEST)", "risk_level": "Risk level", "predicted_demand_mw": "Forecast (MW)", "upper_bound_mw": "Upper estimate (MW)", "actual_demand_mw": "Actual (MW)"}
    priority = forecasts.loc[flagged, list(labels)].sort_values("predicted_demand_mw", ascending=False).rename(columns=labels)
    st.caption(f"Showing the 100 highest point forecasts among {len(priority):,} flagged hours. Actual demand is shown for retrospective evaluation only.")
    display_table(priority.head(100), "Risk level", height=360)
    st.download_button("Download complete review register CSV", priority.to_csv(index=False), "risk_review_2025.csv", "text/csv")
    st.warning("Analytical high-demand alerts only. They are not official grid reliability or blackout warnings.")

# MODEL PERFORMANCE
with model_tab:
    st.header("Forecast validation and explainability")
    st.caption("Train: 2022–2023 · Model selection: 2024 · Refit: 2022–2024 · Test: 2025")
    a, b, c = st.columns(3)
    a.metric("Test R²", f"{selected['r2']:.4f}", border=True)
    b.metric("Daily peak MAE", f"{selected['peak_mae_mw']:,.2f} MW", border=True)
    c.metric("MAE reduction vs previous week", f"{100*(1-selected['mae_mw']/seasonal['mae_mw']):.2f}%", border=True)
    ordered = validation.sort_values("mae_mw")
    fig = go.Figure(go.Bar(x=ordered["mae_mw"], y=ordered["model"], orientation="h", marker_color=[TEAL if n == model else BLUE for n in ordered["model"]], text=ordered["mae_mw"].map(lambda v: f"{v:,.1f} MW"), textposition="outside", cliponaxis=False))
    fig.update_layout(title="2024 validation leaderboard — lower is better"); fig.update_yaxes(autorange="reversed"); fig.update_xaxes(title="MAE (MW)", range=[0, float(ordered["mae_mw"].max())*1.25]); chart(fig, 320)
    with st.expander("Complete model comparison tables", expanded=True):
        st.markdown("**2024 validation — five approaches**"); display_table(ordered.rename(columns=METRIC_LABELS))
        st.markdown("**2025 final test — selected approach and benchmarks**"); display_table(test.rename(columns=METRIC_LABELS))
    st.subheader("Monthly forecasting performance — 2025")
    monthly = forecasts.assign(month=forecasts["hour_start_aest"].dt.to_period("M").dt.to_timestamp(),
        model_error=(forecasts["actual_demand_mw"]-forecasts["predicted_demand_mw"]).abs(),
        previous_error=(forecasts["actual_demand_mw"]-forecasts["previous_day_naive_mw"]).abs(),
        seasonal_error=(forecasts["actual_demand_mw"]-forecasts["seasonal_naive_mw"]).abs()).groupby("month", as_index=False).agg(
            selected=("model_error", "mean"), previous=("previous_error", "mean"), seasonal=("seasonal_error", "mean"))
    fig = go.Figure()
    for key, name, color in [("selected", model, TEAL), ("previous", "Previous day", BLUE), ("seasonal", "Previous week", MUTED)]:
        fig.add_trace(go.Scatter(x=monthly["month"], y=monthly[key], mode="lines+markers", name=name, line=dict(color=color, width=3 if key=="selected" else 2), hovertemplate="%{y:,.1f} MW"))
    fig.update_xaxes(tickformat="%b", dtick="M1"); fig.update_yaxes(title="MAE (MW)"); chart(fig, 350, "x unified")
    worst_month = monthly.loc[monthly["selected"].idxmax()]
    st.caption(f"Highest selected-model monthly error: {worst_month['month']:%B %Y} ({worst_month['selected']:,.1f} MW). This is retrospective analysis, not a basis for reselecting the model.")
    left, right = st.columns(2)
    with left:
        fig = px.line(horizon, x="forecast_horizon_hours", y="mae_mw", markers=True, title="Error by forecast horizon", color_discrete_sequence=[NAVY], labels={"forecast_horizon_hours": "Hours ahead (from midnight)", "mae_mw": "MAE (MW)"})
        fig.update_xaxes(dtick=3, range=[.5,24.5]); chart(fig, 340)
        st.caption("Horizon and time of day are linked in this midnight-issued forecast design.")
    with right:
        daily = forecasts.groupby("forecast_origin_aest", as_index=False).agg(actual=("actual_demand_mw","max"), predicted=("predicted_demand_mw","max"))
        lo = float(daily[["actual","predicted"]].min().min()); hi = float(daily[["actual","predicted"]].max().max())
        fig = go.Figure(go.Scatter(x=daily["actual"], y=daily["predicted"], mode="markers", name="Forecast days", marker=dict(color=TEAL, opacity=.55, size=6), customdata=daily["forecast_origin_aest"].dt.strftime("%d %b %Y"), hovertemplate="%{customdata}<br>Actual %{x:,.0f} MW<br>Forecast %{y:,.0f} MW"))
        fig.add_trace(go.Scatter(x=[lo,hi], y=[lo,hi], mode="lines", name="Perfect forecast", line=dict(color=NAVY,dash="dash")))
        fig.update_layout(title="Daily peak forecasting accuracy"); fig.update_xaxes(title="Actual peak (MW)", range=[lo-100,hi+100]); fig.update_yaxes(title="Predicted peak (MW)", range=[lo-100,hi+100], scaleanchor="x", scaleratio=1); chart(fig, 340)
        st.caption("Points below the diagonal indicate underestimated daily hourly peaks.")
    st.subheader("What drives the model's forecasts?")
    importance = load_importance()
    if importance is None:
        st.info("Feature importance report not generated yet. Run `python src/explain_model.py` from the project root and restart the app.")
    else:
        imp = importance.sort_values("importance_mean_mw", ascending=True).copy()
        imp["label"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
        fig = go.Figure(go.Bar(x=imp["importance_mean_mw"], y=imp["label"], orientation="h", marker_color=TEAL, error_x=dict(type="data", array=imp["importance_std_mw"], visible=True, color=MUTED)))
        fig.update_layout(title="Permutation importance · 2024 validation"); fig.update_xaxes(title="Increase in MAE after shuffling feature (MW)"); chart(fig, 490)
        st.caption("Five permutations per feature; whiskers show the standard deviation across repeats. Computed on a recreated 2022–2023 training model, not the final refitted model. Correlated time-series features can share importance; shuffling is a diagnostic, not causal evidence.")
    with st.expander("Methodology and limitations"):
        st.markdown("""- Forecasts are issued at midnight fixed AEST, assuming the previous day's demand is available without delay.
- Historical ERA5 weather is used for exploration only; actual future weather is excluded from prediction features.
- The 2025 test year was explored descriptively, but withheld from model fitting and selection.
- Approximate prediction intervals use 2024 residuals from the pre-refit model; nominal coverage is not guaranteed.
- Extreme peaks may be underestimated. A high-demand threshold is not a measure of available supply or grid reliability.
- No live data, archived day-ahead weather forecasts, or commercial dispatch benchmarking are included.""")

st.divider()
st.caption("DataVery · Energy Demand Intelligence | AEMO + Open-Meteo ERA5 | Python · SQL · DuckDB · scikit-learn · Plotly · Streamlit")
