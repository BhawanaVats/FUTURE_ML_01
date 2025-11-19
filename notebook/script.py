import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
from plotly.offline import plot
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_csv_path = os.path.join(BASE_DIR, "data", "raw", "Sample - Superstore.csv")
output_csv_path = os.path.join(BASE_DIR, "data", "processed", "Retail_Forecast_Insights.csv")
output_plot_forecast = os.path.join(BASE_DIR, "reports", "prophet_forecast_plot.html")
output_plot_components = os.path.join(BASE_DIR, "reports", "prophet_components_plot.html")


try:
    data = pd.read_csv(input_csv_path, encoding="windows-1252")
except UnicodeDecodeError:
    data = pd.read_csv(input_csv_path, encoding='utf-8')

# Convert dates
data['Order Date'] = pd.to_datetime(data['Order Date'])
data = data.sort_values('Order Date')



# Feature engineering
data['Month'] = data['Order Date'].dt.month
data['Year'] = data['Order Date'].dt.year
data['Quarter'] = data['Order Date'].dt.quarter



# Forecasting helper 
def forecast_prophet(df, group_col=None, periods=12):
    results = []
    groups = [None] if group_col is None else df[group_col].unique()
    
    for g in groups:
        if g:
            df_group = df[df[group_col] == g].copy()
            name = g
        else:
            df_group = df.copy()
            name = "Total"

        df_prophet = df_group.rename(columns={'Order Date':'ds', 'Sales':'y'})
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.add_country_holidays(country_name='US')
        model.fit(df_prophet)

        future = model.make_future_dataframe(periods=periods, freq='MS')
        forecast = model.predict(future)
        forecast['Group'] = name
        results.append(forecast[['ds','yhat','yhat_lower','yhat_upper','Group']])

    return pd.concat(results, ignore_index=True)




# Forecasts

# Total sales
monthly_total = data.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
forecast_total = forecast_prophet(monthly_total)

# By Category
monthly_category = data.groupby([pd.Grouper(key='Order Date', freq='MS'),'Category'])['Sales'].sum().reset_index()
forecast_category = forecast_prophet(monthly_category, 'Category')

# By Region
monthly_region = data.groupby([pd.Grouper(key='Order Date', freq='MS'),'Region'])['Sales'].sum().reset_index()
forecast_region = forecast_prophet(monthly_region, 'Region')



# Insights: Top-selling products
top_products = (data.groupby(['Year','Product Name'])['Sales']
                .sum()
                .reset_index()
                .sort_values(['Year','Sales'], ascending=[True,False]))
top_products['Top_Rank'] = top_products.groupby('Year')['Sales'].rank(method='first', ascending=False)
top_products = top_products[top_products['Top_Rank'] <= 5]



# Insights: Low-season months
monthly_sales_year = data.groupby(['Year','Month'])['Sales'].sum().reset_index()
monthly_sales_year['Low_Rank'] = monthly_sales_year.groupby('Year')['Sales'].rank(method='first', ascending=True)
low_season = monthly_sales_year[monthly_sales_year['Low_Rank'] <= 3]



# Merging all forecasts
all_forecasts = pd.concat([
    forecast_total.rename(columns={'ds':'Date','yhat':'Forecast','yhat_lower':'Lower_Confidence_Bound','yhat_upper':'Upper_Confidence_Bound'}),
    forecast_category.rename(columns={'ds':'Date','yhat':'Forecast','yhat_lower':'Lower_Confidence_Bound','yhat_upper':'Upper_Confidence_Bound'}),
    forecast_region.rename(columns={'ds':'Date','yhat':'Forecast','yhat_lower':'Lower_Confidence_Bound','yhat_upper':'Upper_Confidence_Bound'})
], ignore_index=True)

# Merge with total actual sales
monthly_actuals = data.groupby('Order Date')['Sales'].sum().reset_index()
all_forecasts = all_forecasts.merge(monthly_actuals.rename(columns={'Order Date':'Date','Sales':'Actual_Sales'}), on='Date', how='left')




# Merging top-selling and low-season info
top_products_summary = top_products.groupby('Year')['Product Name'].apply(lambda x: ', '.join(x)).reset_index()
low_season_summary = low_season.groupby('Year')['Month'].apply(lambda x: ', '.join(x.astype(str))).reset_index()

all_forecasts['Year'] = all_forecasts['Date'].dt.year
all_forecasts = all_forecasts.merge(top_products_summary, on='Year', how='left')
all_forecasts = all_forecasts.merge(low_season_summary, on='Year', how='left')

# Rename columns for clarity in Power BI
all_forecasts = all_forecasts.rename(columns={
    'Product Name':'Top_Products',
    'Month':'Low_Season_Months'
})



# final CSV
all_forecasts.to_csv(output_csv_path, index=False)



# interactive plots for Total Sales
monthly_total_prophet = monthly_total.rename(columns={'Order Date':'ds','Sales':'y'})
model_total = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
model_total.add_country_holidays(country_name='US')
model_total.fit(monthly_total_prophet)

forecast_total_for_plot = model_total.predict(model_total.make_future_dataframe(periods=12, freq='MS'))

# Forecast plot
fig1 = plot_plotly(model_total, forecast_total_for_plot)
plot(fig1, filename=output_plot_forecast, auto_open=False)

# Components plot
fig2 = plot_components_plotly(model_total, forecast_total_for_plot)
plot(fig2, filename=output_plot_components, auto_open=False)

