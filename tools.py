import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

def profile_operational_data(df: pd.DataFrame) -> dict:
    """
    TOOL 1: Profile operational dataset to understand structure.
    Detects datetime columns, numeric/categorical features, missing values.
    """
    if df is None or df.empty:
        return {"error": "Empty or invalid dataset"}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number, 'datetime', 'datetimetz']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    
    missing_data = df.isnull().sum()
    missing_percentage = (missing_data / len(df) * 100).to_dict()
    
    # Identify potential KPIs/forecasting candidates (mostly numeric)
    kpi_candidates = [col for col in numeric_cols if missing_percentage.get(col, 0) < 50]
    
    # Identify workforce related columns via basic keyword matching
    workforce_keywords = ['staff', 'headcount', 'employee', 'worker', 'hours', 'fte', 'demand', 'workload', 'utilization']
    workforce_cols = [col for col in df.columns if any(kw in str(col).lower() for kw in workforce_keywords)]
    
    return {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "missing_percentage": missing_percentage,
        "kpi_candidates": kpi_candidates,
        "workforce_candidates": workforce_cols
    }

def smart_workforce_column_selector(df: pd.DataFrame, goal: str, profile: dict) -> list:
    """
    TOOL 2: Dynamically select relevant columns based on variance, missing %, and operational importance.
    """
    if df is None or df.empty:
        return []
        
    numeric_cols = profile.get("numeric_columns", [])
    
    # Filter numeric cols with < 30% missing
    valid_cols = [col for col in numeric_cols if profile["missing_percentage"].get(col, 0) < 30]
    
    if not valid_cols:
        return []
        
    # Calculate variances to find columns with actual signal
    variances = {col: df[col].var() for col in valid_cols if pd.api.types.is_numeric_dtype(df[col])}
    
    # Sort by variance descending, but prioritize workforce keyword columns
    workforce_candidates = profile.get("workforce_candidates", [])
    
    scored_cols = []
    for col in valid_cols:
        score = 0
        # Give a boost to workforce columns
        if col in workforce_candidates:
            score += 1000
        # Add scaled variance score
        if col in variances and not pd.isna(variances[col]) and max(variances.values()) > 0:
            score += (variances[col] / max(variances.values())) * 100
            
        scored_cols.append((col, score))
        
    # Sort by score and return top 5
    scored_cols.sort(key=lambda x: x[1], reverse=True)
    return [col for col, score in scored_cols][:5]

def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    TOOL 4: Run correlation analysis if numeric columns > 1.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        return corr_matrix
    return None

def detect_anomalies(df: pd.DataFrame, target_col: str, datetime_col: str = None) -> dict:
    """
    TOOL 6: Detect anomalies using Isolation Forest and Z-score.
    """
    if df is None or target_col not in df.columns or df[target_col].isnull().all():
        return {"error": "Invalid target column for anomaly detection"}
        
    data = df.copy()
    data = data.dropna(subset=[target_col])
    
    if len(data) < 20:
        return {"error": "Not enough data points for anomaly detection"}
        
    X = data[[target_col]].values
    
    # Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42)
    data['anomaly_iso'] = iso.fit_predict(X)
    
    # Z-score
    mean = data[target_col].mean()
    std = data[target_col].std()
    data['z_score'] = (data[target_col] - mean) / std
    data['anomaly_z'] = np.where(np.abs(data['z_score']) > 3, -1, 1)
    
    # Combine signals (-1 is anomaly)
    anomalies = data[(data['anomaly_iso'] == -1) | (data['anomaly_z'] == -1)]
    
    summary = {
        "total_anomalies": len(anomalies),
        "anomaly_percentage": (len(anomalies) / len(data)) * 100,
        "mean_value": mean,
        "std_dev": std,
        "anomalous_data": anomalies.to_dict(orient='records')
    }
    
    if datetime_col and datetime_col in data.columns:
        summary["anomalous_dates"] = anomalies[datetime_col].astype(str).tolist()
        
    return summary
