import pandas as pd
from prophet import Prophet
import numpy as np

def forecast_workforce_demand(df: pd.DataFrame, datetime_col: str, target_col: str, periods: int = 30) -> dict:
    """
    TOOL 5: Forecast workforce demand using Prophet.
    """
    if df is None or datetime_col not in df.columns or target_col not in df.columns:
        return {"error": "Invalid dataset or columns for forecasting"}
        
    data = df[[datetime_col, target_col]].copy()
    data.columns = ['ds', 'y']
    data = data.dropna()
    
    # Sort and remove duplicates or group by date (average for day)
    data['ds'] = pd.to_datetime(data['ds'])
    data = data.groupby('ds').mean().reset_index()
    
    if len(data) < 14:
        return {"error": "Insufficient records for forecasting (minimum 14 required)"}
        
    try:
        model = Prophet(daily_seasonality=True, yearly_seasonality=True, weekly_seasonality=True)
        model.fit(data)
        
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        
        # Merge original data with forecast for plotting
        merged_df = forecast.copy()
        # Add actual y values where they exist
        merged_df = pd.merge(merged_df, data, on='ds', how='left')
        
        summary = {
            "model": "Prophet",
            "forecast_df": merged_df, # Contains ds, yhat, yhat_lower, yhat_upper, y (actual)
            "forecast_mean": forecast['yhat'].tail(periods).mean(),
            "forecast_max": forecast['yhat'].tail(periods).max(),
            "forecast_min": forecast['yhat'].tail(periods).min(),
        }
        
        return summary
    except Exception as e:
        return {"error": f"Forecasting failed: {str(e)}"}
