import streamlit as st
import pandas as pd
import time
from utils import load_data, clean_data
from tools import profile_operational_data, smart_workforce_column_selector, detect_anomalies, correlation_analysis
from visualization import create_operational_visualizations, plot_forecast, plot_correlation_heatmap
from forecasting import forecast_workforce_demand
from agent import generate_ai_insights
from report_generator import generate_operational_report

# Must be the first Streamlit command
st.set_page_config(page_title="Workforce Intelligence SaaS", layout="wide", page_icon="📈")

# Premium CSS styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border-left: 4px solid #1f77b4;
    }
    .metric-title {
        color: #6c757d;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        color: #212529;
        font-size: 1.8rem;
        font-weight: 700;
    }
    h1, h2, h3 {
        color: #1f2937;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 6px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #155784;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .tagline {
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown("<h1>Workforce Demand & Operational Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>AI-powered forecasting and staffing optimization platform.</p>", unsafe_allow_html=True)
    
    # Initialize session state variables
    if 'data_profile' not in st.session_state:
        st.session_state.data_profile = None
    if 'selected_cols' not in st.session_state:
        st.session_state.selected_cols = []
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'forecast_result' not in st.session_state:
        st.session_state.forecast_result = None
    if 'anomaly_result' not in st.session_state:
        st.session_state.anomaly_result = None
    if 'ai_insights' not in st.session_state:
        st.session_state.ai_insights = None
        
    # Sidebar
    with st.sidebar:
        st.header("Control Panel")
        uploaded_file = st.file_uploader("1. Upload Operational Dataset (CSV/Excel)", type=['csv', 'xlsx', 'xls'])
        
        goal_input = st.text_area("2. Business Goal", "Optimize workforce scheduling to minimize overtime while meeting demand.")
        
        horizon_input = st.number_input("3. Forecast Horizon (Periods)", min_value=1, max_value=365, value=30)
        
        target_col = None
        datetime_col = None
        
        if uploaded_file is not None:
            # Load and clean data if not already done for this file
            if st.session_state.df is None or 'file_name' not in st.session_state or st.session_state.file_name != uploaded_file.name:
                raw_df = load_data(uploaded_file)
                st.session_state.df = clean_data(raw_df)
                st.session_state.file_name = uploaded_file.name
                
                # Run profile tool
                with st.spinner("Profiling Data..."):
                    st.session_state.data_profile = profile_operational_data(st.session_state.df)
                    st.session_state.selected_cols = smart_workforce_column_selector(
                        st.session_state.df, goal_input, st.session_state.data_profile
                    )
            
            # Show dynamic selectors based on profile
            if st.session_state.data_profile and not "error" in st.session_state.data_profile:
                candidates = st.session_state.data_profile.get("kpi_candidates", [])
                date_candidates = st.session_state.data_profile.get("datetime_columns", [])
                
                if candidates:
                    target_col = st.selectbox("4. Select Target for Forecasting/Anomalies", candidates)
                else:
                    st.warning("No numeric KPIs found for targeting.")
                    
                if date_candidates:
                    datetime_col = st.selectbox("5. Select Datetime Column", date_candidates)
                else:
                    st.warning("No datetime columns detected. Forecasting may be limited.")
                    
        run_analysis = st.button("Run AI Analysis", type="primary")
        
    # Main Analysis Flow
    if run_analysis and st.session_state.df is not None:
        if not target_col:
            st.error("Please select a target column before running analysis.")
            return
            
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step 1: Visualizations
        status_text.text("Generating Operational Visualizations...")
        time.sleep(0.5)
        progress_bar.progress(20)
        
        # Step 2: Forecasting
        status_text.text("Forecasting Workforce Demand...")
        st.session_state.forecast_result = forecast_workforce_demand(
            st.session_state.df, datetime_col, target_col, horizon_input
        )
        progress_bar.progress(50)
        
        # Step 3: Anomaly Detection
        status_text.text("Detecting Operational Anomalies...")
        st.session_state.anomaly_result = detect_anomalies(
            st.session_state.df, target_col, datetime_col
        )
        progress_bar.progress(70)
        
        # Step 4: AI Insights
        status_text.text("Generating AI Intelligence Report...")
        st.session_state.ai_insights = generate_ai_insights(
            st.session_state.data_profile, 
            st.session_state.anomaly_result,
            st.session_state.forecast_result,
            goal_input
        )
        progress_bar.progress(100)
        status_text.text("Analysis Complete!")
        time.sleep(1)
        status_text.empty()
        progress_bar.empty()
        
    # Display Results if available
    if st.session_state.df is not None and st.session_state.data_profile:
        
        # Summary Cards
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-title'>Total Records</div>
                <div class='metric-value'>{st.session_state.data_profile.get('total_records', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            missing = sum(st.session_state.data_profile.get('missing_percentage', {}).values()) / max(1, len(st.session_state.df.columns))
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-title'>Avg Missing %</div>
                <div class='metric-value'>{missing:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-title'>KPI Candidates</div>
                <div class='metric-value'>{len(st.session_state.data_profile.get('kpi_candidates', []))}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-title'>Target Metric</div>
                <div class='metric-value' style='font-size: 1.2rem; margin-top: 10px;'>{target_col if target_col else 'N/A'}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col5:
            anom_count = st.session_state.anomaly_result.get('total_anomalies', 0) if st.session_state.anomaly_result and not "error" in st.session_state.anomaly_result else 0
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-title'>Anomalies Detected</div>
                <div class='metric-value'>{anom_count}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        
        # Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Overview", "📈 Forecasting", "⚠️ Operational Intelligence", "📊 Visualizations", "🧠 AI Insights"
        ])
        
        with tab1:
            st.subheader("Dataset Preview")
            st.dataframe(st.session_state.df.head(10), use_container_width=True)
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Workforce Summary")
                st.write("**Identified Workforce Columns:**")
                st.write(st.session_state.data_profile.get('workforce_candidates', []))
                
                st.write("**Top Selected Columns (AI Selected):**")
                st.write(st.session_state.selected_cols)
            with col_b:
                st.subheader("Data Types")
                st.write(f"**Numeric:** {len(st.session_state.data_profile.get('numeric_columns', []))}")
                st.write(f"**Categorical:** {len(st.session_state.data_profile.get('categorical_columns', []))}")
                st.write(f"**Datetime:** {len(st.session_state.data_profile.get('datetime_columns', []))}")
                
        with tab2:
            st.subheader("Demand Forecasting")
            if st.session_state.forecast_result:
                if "error" in st.session_state.forecast_result:
                    st.error(st.session_state.forecast_result["error"])
                else:
                    fig = plot_forecast(st.session_state.forecast_result["forecast_df"], target_col)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.write("**Forecast Summary (Next Horizon):**")
                    f_col1, f_col2, f_col3 = st.columns(3)
                    f_col1.metric("Expected Mean", f"{st.session_state.forecast_result['forecast_mean']:.2f}")
                    f_col2.metric("Maximum Demand", f"{st.session_state.forecast_result['forecast_max']:.2f}")
                    f_col3.metric("Minimum Demand", f"{st.session_state.forecast_result['forecast_min']:.2f}")
            else:
                st.info("Run Analysis to view forecasting results.")
                
        with tab3:
            st.subheader("Anomaly Detection & Correlation")
            if st.session_state.anomaly_result:
                if "error" in st.session_state.anomaly_result:
                    st.error(st.session_state.anomaly_result["error"])
                else:
                    st.warning(f"Detected {st.session_state.anomaly_result['total_anomalies']} anomalous events ({st.session_state.anomaly_result['anomaly_percentage']:.1f}% of data).")
                    if 'anomalous_dates' in st.session_state.anomaly_result:
                        st.write("Recent Anomalous Dates:")
                        st.write(st.session_state.anomaly_result['anomalous_dates'][-5:])
            else:
                st.info("Run Analysis to view anomalies.")
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Correlation Analysis")
            corr_matrix = correlation_analysis(st.session_state.df)
            if corr_matrix is not None:
                fig = plot_correlation_heatmap(corr_matrix)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough numeric columns for correlation analysis.")
                
        with tab4:
            st.subheader("Adaptive Visualizations")
            if st.session_state.selected_cols:
                figs = create_operational_visualizations(
                    st.session_state.df, 
                    st.session_state.selected_cols,
                    datetime_col
                )
                
                if figs:
                    # Display max 4 charts in a 2x2 grid
                    viz_cols = st.columns(2)
                    for i, (viz_type, fig) in enumerate(figs[:4]):
                        with viz_cols[i % 2]:
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Could not generate visualizations for selected columns.")
            else:
                st.info("Upload dataset to generate visualizations.")
                
        with tab5:
            st.subheader("AI Executive Insights")
            if st.session_state.ai_insights:
                st.markdown(st.session_state.ai_insights)
                
                st.write("---")
                report_txt = generate_operational_report(
                    st.session_state.data_profile,
                    st.session_state.anomaly_result,
                    st.session_state.forecast_result,
                    st.session_state.ai_insights
                )
                
                st.download_button(
                    label="📥 Download Executive Report",
                    data=report_txt,
                    file_name="workforce_intelligence_report.txt",
                    mime="text/plain"
                )
                
                if st.session_state.forecast_result and not "error" in st.session_state.forecast_result:
                    csv = st.session_state.forecast_result["forecast_df"].to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Export Forecast Data (CSV)",
                        data=csv,
                        file_name="forecast_results.csv",
                        mime="text/csv"
                    )
            else:
                st.info("Run Analysis to generate AI insights.")

if __name__ == "__main__":
    main()
