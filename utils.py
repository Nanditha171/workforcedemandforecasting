import pandas as pd
import numpy as np
import io
import streamlit as st

@st.cache_data
def load_data(file) -> pd.DataFrame:
    """Loads dataset from an uploaded file."""
    if file is None:
        return None
        
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            st.error("Unsupported file format. Please upload CSV or Excel files.")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic data cleaning operations."""
    if df is None or df.empty:
        return df
        
    # Drop rows that are completely empty
    df = df.dropna(how='all')
    
    # Try to convert date strings to datetime objects
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Basic check to avoid converting non-date strings that might parse
                sample = df[col].dropna().head(10).astype(str)
                if sample.str.match(r'\d{2,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}:\d{2}').any():
                    df[col] = pd.to_datetime(df[col])
            except Exception:
                pass
                
    return df
