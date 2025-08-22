# combined.py
import streamlit as st
st.set_page_config(page_title="🧠 Walmart AI Platform", layout="wide", initial_sidebar_state="expanded")

from demand import main as demand_main
from forecast import main as forecast_main
from chatbot import main as chatbot_main
from app1 import main as verify_main
# Custom Styling (optional)
st.markdown("""
    <style>
    /* Make the main background light */
    .main { background-color: #f9f9f9; }

    /* Style for buttons */
    .stButton>button {
        background-color: #0d6efd;
        color: white;
        border-radius: 8px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] > div:first-child {
        background-color: #0d6efd;  /* Blue sidebar */
        padding: 10px;
    }

    /* Sidebar text color */
    .css-1d391kg, .css-1c7y2kd, .stRadio label {
        color: white !important;  /* Force white text for contrast */
    }

    /* Headings */
    h1, h2, h3 {
        color: #0d6efd;
    }
    </style>
""", unsafe_allow_html=True)


st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Go to:", [
    "📊 Sales Forecasting",
    "🛍️ Demand Forecasting",
    "🚚 Driver Assignment AI",
    "🛍️Driver Chatbot",
    "🧬 Identity Verification"
])

if page == "📊 Sales Forecasting":
    demand_main()
elif page == "🛍️ Demand Forecasting":
    demand_main()
elif page == "🚚 Driver Assignment AI":
    forecast_main()
elif page == "🛍️Driver Chatbot":
    chatbot_main()
elif page == "🧬 Identity Verification":
    verify_main()

