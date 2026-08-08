import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    """Initialize Gemini LLM."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
        
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=api_key
    )
    return llm

def generate_ai_insights(profile_summary: dict, anomalies: dict, forecast_summary: dict, goal: str) -> str:
    """
    Generate AI-powered operational insights & recommendations.
    """
    llm = get_llm()
    if not llm:
        return "⚠️ Google API Key not found. Please set GOOGLE_API_KEY in your .env file or environment variables to generate AI insights."
        
    prompt = PromptTemplate(
        input_variables=["profile", "anomalies", "forecast", "goal"],
        template="""
You are an expert Workforce Demand Forecasting and Operational Intelligence Assistant.

Based on the analytical results below, generate an executive-level operational intelligence report.

User Business Goal: {goal}

Data Profile Summary:
{profile}

Anomaly Detection Results:
{anomalies}

Forecasting Summary:
{forecast}

Please format your response clearly in Markdown.
Include the following sections:
1. Executive Summary
2. Workforce Overview & Key KPI Drivers
3. Operational Risks & Anomaly Explanations
4. Staffing Forecast Summary
5. Workforce Optimization Recommendations

Ensure recommendations are actionable, data-driven, and aligned with the user's business goal.
Do not hallucinate data; base your insights purely on the provided summaries.
"""
    )
    
    chain = prompt | llm
    
    # Clean up summaries to prevent passing too much token data (e.g., removing large lists of anomalous data)
    safe_anomalies = {k: v for k, v in anomalies.items() if k != 'anomalous_data'} if isinstance(anomalies, dict) else anomalies
    
    safe_forecast = {}
    if isinstance(forecast_summary, dict) and 'forecast_df' in forecast_summary:
        safe_forecast = {k: v for k, v in forecast_summary.items() if k != 'forecast_df'}
    else:
        safe_forecast = forecast_summary
        
    try:
        response = chain.invoke({
            "profile": str(profile_summary),
            "anomalies": str(safe_anomalies),
            "forecast": str(safe_forecast),
            "goal": goal
        })
        return response.content
    except Exception as e:
        return f"⚠️ Error generating insights: {str(e)}"
