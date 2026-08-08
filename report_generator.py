def generate_operational_report(profile: dict, anomalies: dict, forecast: dict, ai_insights: str) -> str:
    """
    Generate dynamic operational report based ONLY on computed outputs.
    """
    report = "========================================================\n"
    report += "          WORKFORCE OPERATIONAL INTELLIGENCE REPORT       \n"
    report += "========================================================\n\n"
    
    report += "--- 1. DATASET OVERVIEW ---\n"
    report += f"Total Records: {profile.get('total_records', 0)}\n"
    report += f"Total Columns: {profile.get('total_columns', 0)}\n"
    report += f"Numeric Features: {len(profile.get('numeric_columns', []))}\n"
    report += f"Categorical Features: {len(profile.get('categorical_columns', []))}\n"
    report += f"Datetime Features: {len(profile.get('datetime_columns', []))}\n\n"
    
    report += "--- 2. WORKFORCE KPIs ---\n"
    report += f"Potential KPIs: {', '.join(profile.get('kpi_candidates', []))}\n"
    report += f"Workforce-related Columns: {', '.join(profile.get('workforce_candidates', []))}\n\n"
    
    report += "--- 3. FORECAST ANALYSIS ---\n"
    if "error" in forecast:
        report += f"Forecasting Error: {forecast['error']}\n\n"
    else:
        report += f"Model Used: {forecast.get('model', 'Unknown')}\n"
        report += f"Forecast Mean (Next Period): {forecast.get('forecast_mean', 0):.2f}\n"
        report += f"Forecast Max: {forecast.get('forecast_max', 0):.2f}\n"
        report += f"Forecast Min: {forecast.get('forecast_min', 0):.2f}\n\n"
        
    report += "--- 4. ANOMALY DETECTION RESULTS ---\n"
    if "error" in anomalies:
        report += f"Anomaly Detection Error: {anomalies['error']}\n\n"
    else:
        report += f"Total Anomalies Detected: {anomalies.get('total_anomalies', 0)}\n"
        report += f"Anomaly Percentage: {anomalies.get('anomaly_percentage', 0):.2f}%\n"
        report += f"Mean Value of Target: {anomalies.get('mean_value', 0):.2f}\n"
        report += f"Standard Deviation: {anomalies.get('std_dev', 0):.2f}\n\n"
        
    report += "--- 5. AI EXECUTIVE INSIGHTS ---\n"
    report += f"{ai_insights}\n\n"
    
    report += "========================================================\n"
    report += "          END OF REPORT       \n"
    report += "========================================================\n"
    
    return report
