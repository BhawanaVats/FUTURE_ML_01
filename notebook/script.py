import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
from plotly.offline import plot
import os
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import numpy as np
import calendar



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_csv_path = os.path.join(BASE_DIR, "data", "raw", "Sample - Superstore.csv")
output_csv_path = os.path.join(BASE_DIR, "data", "processed", "Retail_Forecast_Insights.csv")

output_plot_forecast = os.path.join(BASE_DIR, "reports", "prophet_forecast_plot.html")
output_plot_components = os.path.join(BASE_DIR, "reports", "prophet_components_plot.html")




try:
    data = pd.read_csv(input_csv_path, encoding="windows-1252")
except UnicodeDecodeError:
    data = pd.read_csv(input_csv_path, encoding="utf-8")



# Cleaning & Feature Engineering
data["Order Date"] = pd.to_datetime(data["Order Date"])
data = data.sort_values("Order Date")

data["Month"] = data["Order Date"].dt.month
data["Year"] = data["Order Date"].dt.year
data["Quarter"] = data["Order Date"].dt.quarter



# Forecasting Helper
def run_prophet(df, periods=12, group_col=None, group_value=None):
    """
    Runs Prophet on a single dataframe (filtered or global).
    Returns forecast + evaluation metrics.
    """

    df_prophet = df.rename(columns={"Order Date": "ds", "Sales": "y"}).copy()

    model = Prophet(
        yearly_seasonality=True, 
        weekly_seasonality=False, 
        daily_seasonality=False
    )
    model.add_country_holidays(country_name="US")
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=periods, freq="MS")
    forecast = model.predict(future)

    # Evaluation on history only
    actual = df_prophet["y"]
    predicted = forecast.loc[: len(df_prophet)-1, "yhat"]

    mape = mean_absolute_percentage_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    forecast["MAPE"] = mape
    forecast["RMSE"] = rmse

    if group_col:
        forecast[group_col] = group_value

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "MAPE", "RMSE"] + ([group_col] if group_col else [])]




# MAIN FORECASTING LOOPS

# Total Sales Forecast
monthly_total = data.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"].sum().reset_index()
forecast_total = run_prophet(monthly_total)
forecast_total["Category"] = "All"
forecast_total["Region"] = "All"

# Merge actuals
forecast_total = forecast_total.merge(
    monthly_total.rename(columns={"Order Date": "ds", "Sales": "Actual_Sales"}),
    on="ds",
    how="left"
)


# Category Forecast
monthly_cat = data.groupby([pd.Grouper(key="Order Date", freq="MS"), "Category"])["Sales"].sum().reset_index()
forecast_category_list = []

for c in monthly_cat["Category"].unique():
    df_c = monthly_cat[monthly_cat["Category"] == c]
    fc = run_prophet(df_c, group_col="Category", group_value=c)
    fc["Region"] = "All"
    forecast_category_list.append(fc)

forecast_category = pd.concat(forecast_category_list)
actual_cat = monthly_cat.rename(columns={"Order Date": "ds", "Sales": "Actual_Sales"})
forecast_category = forecast_category.merge(actual_cat, on=["ds", "Category"], how="left")


# Region Forecast
monthly_reg = data.groupby([pd.Grouper(key="Order Date", freq="MS"), "Region"])["Sales"].sum().reset_index()
forecast_region_list = []

for r in monthly_reg["Region"].unique():
    df_r = monthly_reg[monthly_reg["Region"] == r]
    fr = run_prophet(df_r, group_col="Region", group_value=r)
    fr["Category"] = "All"
    forecast_region_list.append(fr)

forecast_region = pd.concat(forecast_region_list)
actual_reg = monthly_reg.rename(columns={"Order Date": "ds", "Sales": "Actual_Sales"})
forecast_region = forecast_region.merge(actual_reg, on=["ds", "Region"], how="left")


# Combination Forecast (Region + Category)
monthly_combo = data.groupby(
    [pd.Grouper(key="Order Date", freq="MS"), "Region", "Category"]
)["Sales"].sum().reset_index()

forecast_combo_list = []

for r, c in monthly_combo[["Region", "Category"]].drop_duplicates().values:
    df_rc = monthly_combo[(monthly_combo["Region"] == r) & (monthly_combo["Category"] == c)]
    fc = run_prophet(df_rc, periods=12)
    fc["Region"] = r
    fc["Category"] = c
    forecast_combo_list.append(fc)

forecast_combo = pd.concat(forecast_combo_list)
actual_combo = monthly_combo.rename(columns={"Order Date": "ds", "Sales": "Actual_Sales"})
forecast_combo = forecast_combo.merge(actual_combo, on=["ds", "Region", "Category"], how="left")



# Combine All Forecasts
all_forecasts = pd.concat(
    [forecast_total, forecast_category, forecast_region, forecast_combo],
    ignore_index=True
)

all_forecasts = all_forecasts.rename(columns={
    "ds": "Date",
    "yhat": "Forecast",
    "yhat_lower": "Lower_Confidence_Bound",
    "yhat_upper": "Upper_Confidence_Bound"
})



# Top Selling Products
top_products = (
    data.groupby(["Year", "Product Name"])["Sales"]
    .sum()
    .reset_index()
    .sort_values(["Year", "Sales"], ascending=[True, False])
)

top_products["Rank"] = top_products.groupby("Year")["Sales"].rank(method="first", ascending=False)
top5_summary = (
    top_products[top_products["Rank"] <= 5]
    .groupby("Year")["Product Name"]
    .apply(lambda x: ", ".join(x))
    .reset_index()
    .rename(columns={"Product Name": "Top_Products"})
)

# Low-season Months
monthly_sales = data.groupby(["Year", "Month"])["Sales"].sum().reset_index()
monthly_sales["LowRank"] = monthly_sales.groupby("Year")["Sales"].rank(method="first", ascending=True)

low3_summary = (
    monthly_sales[monthly_sales["LowRank"] <= 3]
    .groupby("Year")["Month"]
    .apply(lambda x: ", ".join([calendar.month_abbr[m] for m in x])) # <--- THE FIX
    .reset_index()
    .rename(columns={"Month": "Low_Season_Months"})
)

# Merging insights
all_forecasts["Year"] = all_forecasts["Date"].dt.year
all_forecasts = all_forecasts.merge(top5_summary, on="Year", how="left")
all_forecasts = all_forecasts.merge(low3_summary, on="Year", how="left")



# Saving Final CSV
all_forecasts.to_csv(output_csv_path, index=False)



# Generating Interactive Plots
model_total = Prophet(yearly_seasonality=True)
model_total.fit(monthly_total.rename(columns={"Order Date": "ds", "Sales": "y"}))
future_total = model_total.make_future_dataframe(periods=12, freq="MS")
forecast_plot = model_total.predict(future_total)

fig1 = plot_plotly(model_total, forecast_plot)
plot(fig1, filename=output_plot_forecast, auto_open=False)

fig2 = plot_components_plotly(model_total, forecast_plot)
plot(fig2, filename=output_plot_components, auto_open=False)
