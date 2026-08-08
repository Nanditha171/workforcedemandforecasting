import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import streamlit as st

def create_operational_visualizations(df: pd.DataFrame, selected_cols: list, datetime_col: str = None):
    """
    TOOL 3: Generate dynamic charts based on column types.
    Limit to maximum 4 visualizations.
    """
    if df is None or df.empty or not selected_cols:
        return []
        
    figs = []
    viz_count = 0
    
    # Time-series trend if datetime is available
    if datetime_col and datetime_col in df.columns:
        for col in selected_cols:
            if viz_count >= 4:
                break
            if pd.api.types.is_numeric_dtype(df[col]):
                # Group by date for cleaner trends if there are many rows
                temp_df = df.copy()
                temp_df = temp_df.dropna(subset=[datetime_col, col])
                temp_df = temp_df.sort_values(by=datetime_col)
                
                fig = px.line(temp_df, x=datetime_col, y=col, 
                              title=f"Time-Series Trend: {col}",
                              template="plotly_white")
                fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
                figs.append(("trend", fig))
                viz_count += 1
                
    # Other visualizations
    for col in selected_cols:
        if viz_count >= 4:
            break
            
        if pd.api.types.is_numeric_dtype(df[col]):
            # Histogram for distribution
            fig = px.histogram(df, x=col, title=f"Distribution of {col}", 
                               template="plotly_white", nbins=30)
            fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
            figs.append(("histogram", fig))
            viz_count += 1
            
        elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == 'object':
            # Bar chart for categorical, if unique values are reasonable
            if df[col].nunique() < 20:
                val_counts = df[col].value_counts().reset_index()
                val_counts.columns = [col, 'Count']
                fig = px.bar(val_counts, x=col, y='Count', 
                             title=f"Count of {col}",
                             template="plotly_white")
                fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
                figs.append(("bar", fig))
                viz_count += 1
                
    return figs

def plot_forecast(forecast_df: pd.DataFrame, target_col: str):
    """Plot Prophet forecast results."""
    fig = go.Figure()

    # Actual data
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'], 
        y=forecast_df['y'], 
        mode='lines', 
        name='Actual',
        line=dict(color='#1f77b4')
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'], 
        y=forecast_df['yhat'], 
        mode='lines', 
        name='Forecast',
        line=dict(color='#ff7f0e', dash='dash')
    ))

    # Uncertainty intervals
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df['ds'], forecast_df['ds'][::-1]]),
        y=pd.concat([forecast_df['yhat_upper'], forecast_df['yhat_lower'][::-1]]),
        fill='toself',
        fillcolor='rgba(255,127,14,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='Uncertainty Interval'
    ))

    fig.update_layout(
        title=f"{target_col} Forecast",
        xaxis_title="Date",
        yaxis_title=target_col,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def plot_correlation_heatmap(corr_matrix: pd.DataFrame):
    """Plot correlation heatmap."""
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                    title="Correlation Heatmap",
                    color_continuous_scale='RdBu_r')
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig
