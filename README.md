# Energy Demand Intelligence

Electricity demand forecasting and market analysis for Victoria, Australia (2022–2025).

[Explore the live dashboard](https://datavery-energy.streamlit.app)

![Energy Demand Intelligence — Project Overview](energy-demand-intelligence-overview.png)

I wanted to work on a forecasting problem with a real business use. I chose Victoria's electricity market to see how well historical demand could predict the next day's electricity use, and whether those predictions could help identify periods of unusually high demand.

## Data and approach

I used four years of electricity market data from [AEMO](https://www.aemo.com.au/) and historical Melbourne weather data from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) (ERA5).

The original electricity dataset contains 420,768 five-minute observations across 48 monthly CSV files. I checked the data for missing values and duplicate timestamps, aggregated it to hourly intervals and combined it with the weather data in DuckDB. The resulting dataset contains 35,064 hourly records.

For the forecasting model, I created 15 features based on past electricity demand, calendar patterns and public holidays. Each daily forecast predicts the next 24 hours from midnight AEST (UTC+10). Weather is used for market analysis only, not as a forecasting input. I also excluded wholesale prices from the model to avoid using information unavailable at forecast time.

I trained the models on 2022–2023 data, compared them on 2024 data and refitted the selected model using data through 2024. The 2025 records were reserved for final model evaluation, although I had already explored them descriptively.

## Forecasting results

I compared Linear Regression, Random Forest and Histogram Gradient Boosting against two simple benchmarks: demand at the same hour yesterday and at the same hour last week. Random Forest had the lowest validation MAE, so I selected it for the final test.

| Model (2025 test) | MAE (MW) | MAPE (%) | R² |
| --- | ---: | ---: | ---: |
| Random Forest | 410.18 | 9.43 | 0.7367 |
| Previous day | 515.56 | 11.62 | 0.5944 |
| Previous week | 615.87 | 14.16 | 0.3996 |

Across 8,760 hourly test predictions, Random Forest reduced mean absolute error (MAE) by **20.44% compared with the previous day and 33.40% compared with the previous week**.

![Actual and forecast electricity demand](assets/charts/09_actual_vs_forecast.png)

*Forecasts for 14–20 July 2025. The shaded area shows an approximate prediction interval.*

## What I found

- Winter had the highest average demand, while summer recorded the highest individual five-minute demand (9,887 MW).
- At midday AEST, just over half of the five-minute wholesale price observations were negative. Average prices were considerably higher in the evening.
- Demand was generally lowest around 20°C and increased in both colder and hotter conditions. Melbourne weather is only a proxy for the whole region, and this relationship does not establish causation.
- Yesterday's demand was the most influential individual feature in the Random Forest validation model, followed by demand a week earlier, based on permutation importance.

![Temperature and electricity demand in Victoria](assets/charts/07_temperature_demand.png)

I also tested two high-demand alert policies using a threshold of 6,607 MW, based on the 95th percentile of pre-test hourly demand. Including elevated alerts increased recall from 62.14% to 91.95%, but also increased false alerts from 122 to 1,110. This is a useful trade-off to consider when deciding which forecast hours warrant further review.

## Dashboard

The Streamlit app brings the analysis together in four sections:

- **Forecast Explorer:** choose a day in 2025, compare forecasts with actual demand and download the results.
- **Market Intelligence:** explore demand, prices, negative-price frequency and weather patterns by year.
- **Risk Monitor:** compare alert policies and inspect high-demand periods.
- **Model Performance:** review forecasting errors, daily peaks and feature importance.

## Run locally

The project uses Python 3.12, pandas, NumPy, DuckDB, SQL, scikit-learn, Plotly, Matplotlib, Seaborn and Streamlit. I used PyCharm and DataGrip for development.

From the project directory (macOS/Linux):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To reproduce the results from the source data, run these scripts in order. An internet connection is required for data acquisition. Close any writable DuckDB sessions before rebuilding the database.

```bash
python src/download_aemo.py
python src/inspect_aemo.py
python src/build_database.py
python src/exploratory_analysis.py
python src/download_weather.py
python src/integrate_datasets.py
python src/feature_engineering.py
python src/train_models.py
python src/evaluate_model.py
python src/explain_model.py
python -m pytest tests/ -v
```

All 10 automated data and model integrity tests passed locally. The SQL queries are available in `sql/business_analysis.sql`.

To open the dashboard once the analytical files have been generated:

```bash
python -m streamlit run dashboard/app.py
```

## Limitations

The model struggles most around midday and early afternoon and tends to underestimate extreme demand peaks. Its approximate prediction intervals, estimated from validation errors before the final refit, covered 87.52% of test observations rather than the intended 90%. The backtest also assumes previous-day electricity data is available at midnight.

If I extend the project, I would start by incorporating archived day-ahead weather forecasts and assessing whether they improve performance during extreme temperatures.

This is a historical forecasting project, not a live forecasting service or an operational grid warning system.

## About

**Shamsaddin Amanov** | DataVery — personal data science portfolio. Electricity and weather data are credited to AEMO and Open-Meteo / ERA5 respectively and remain subject to the providers' terms. This is an independent project with no affiliation with either provider.
