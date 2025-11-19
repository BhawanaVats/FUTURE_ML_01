import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
from plotly.offline import plot
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_csv_path = os.path.join(BASE_DIR, "data", "raw", "Sample - Superstore.csv")
output_plot_forecast = os.path.join(BASE_DIR, "reports", "prophet_forecast_plot.html")
output_plot_components = os.path.join(BASE_DIR, "reports", "prophet_components_plot.html")
output_csv_path = os.path.join(BASE_DIR, "data", "processed", "Final_Retail_Forecast_for_PowerBI.csv")


try:
    data = pd.read_csv(input_csv_path, encoding = "windows-1252")
except UnicodeDecodeError:
    data = pd.read_csv(input_csv_path, encoding = 'utf-8')
# print(data.info())
# print(data.isnull().sum())
# print(data.isna().sum())

data['Order Date'] = pd.to_datetime(data['Order Date'])
data = data.sort_values('Order Date')
# print(data.head())

monthly_sales = data.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
# print(f"Aggregated data to {len(monthly_sales)} monthly data points.")
# print(monthly_sales.tail())

df_prophet = monthly_sales.rename(columns = {'Order Date':'ds', 'Sales':'y'})


#Training Prophet Model
# yearly_seasonality=True: Look for patterns that repeat every year (e.g. Holiday spikes)
model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)

# Add US holidays
model.add_country_holidays(country_name='US')

model.fit(df_prophet)

# Create a placeholder dataframe for the next 12 months
future_dates = model.make_future_dataframe(periods=12, freq='MS')


forecast = model.predict(future_dates)


try:

    # Save the main forecast interactive plot
    fig1 = plot_plotly(model, forecast)
    plot(fig1, filename=output_plot_forecast, auto_open=False)
    print(f"Saved forecast plot to: {output_plot_forecast}")

    # Save the components plot (shows trend vs seasonality)
    fig2 = plot_components_plotly(model, forecast)
    plot(fig2, filename=output_plot_components, auto_open=False)
    print(f"Saved components plot to: {output_plot_components}")
except Exception as e:
    print(f"Warning: Could not save interactive plots. Error: {e}")


# We only need specific columns for the dashboard
export_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()

# Merge with the actual historical data so we have one master file
# Left Join: Keep all forecast dates, attach actual sales where they exist
final_df = pd.merge(export_df, df_prophet, on='ds', how='left')

# Rename columns to be business-friendly for Power BI
final_df.columns = ['Date', 'Forecast', 'Lower_Confidence_Bound', 'Upper_Confidence_Bound', 'Actual_Sales']

# Reorder columns for neatness
final_df = final_df[['Date', 'Actual_Sales', 'Forecast', 'Lower_Confidence_Bound', 'Upper_Confidence_Bound']]

# Save to CSV
final_df.to_csv(output_csv_path, index=False)

print(f"SUCCESS! File saved to: {output_csv_path}")
print("You can now load this file into Power BI.")
