import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from streamlit_folium import st_folium
from math import radians, sin, cos, sqrt, atan2
import logging
import time
import urllib.parse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Custom CSS for styling
#st.set_page_config(page_title="📦 Walmart Driver AI Dashboard", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        .stButton>button { background-color: #007bff; color: white; border-radius: 8px; }
        .stMetric { background-color: grey; border-radius: 8px; padding: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .sidebar .sidebar-content { background-color: #e9ecef; }
        .stSpinner { display: none; }
        .dataframe td, .dataframe th { font-weight: bold !important; font-size: 16px !important; }
        .metric-delta-positive { color: green !important; font-weight: bold !important; font-size: 20px !important; }
        .metric-delta-positive::before { content: "↑ "; }
        .metric-delta-negative { color: red !important; font-weight: bold !important; font-size: 20px !important; }
        .metric-delta-negative::before { content: "↓ "; }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Helper Functions
# -------------------------------
@st.cache_data
def load_data(_timestamp):
    """Load data with timestamp dependency to allow refresh"""
    try:
        df = pd.read_csv(r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\final_deliveries_processed1.csv")
        # Validate coordinates (India: 8–37°N, 68–97°E)
        df = df[
            (df['store_lat'].between(8, 37)) & (df['store_lng'].between(68, 97)) &
            (df['driver_lat'].between(8, 37)) & (df['driver_lng'].between(68, 97)) &
            (df['order_lat'].between(8, 37)) & (df['order_lng'].between(68, 97))
        ]
        logger.info("Data loaded successfully")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        st.error("Failed to load data. Please check the file path.")
        return pd.DataFrame()

@st.cache_data
def preprocess_data(df, _timestamp):
    """Preprocess data with feature engineering"""
    store_inventory = df[['store_id']].drop_duplicates()
    store_inventory['inventory_score'] = np.random.uniform(0.4, 1.0, len(store_inventory))
    df = df.merge(store_inventory, on='store_id', how='left')
    df['inventory_weighted_score'] = df['urgency_score'] * (1 + (1 - df['inventory_score']))
    df['distance_driver_to_store'] = df.apply(lambda row: haversine(row['driver_lat'], row['driver_lng'], row['store_lat'], row['store_lng']), axis=1)
    df['distance_store_to_order'] = df.apply(lambda row: haversine(row['store_lat'], row['store_lng'], row['order_lat'], row['order_lng']), axis=1)
    df['total_km'] = df['distance_driver_to_store'] + df['distance_store_to_order']
    df['estimated_minutes'] = df['total_km'] / 40 * 60
    df = df[df['estimated_minutes'] <= 120]
    # Generate Google Maps links
    df['driver_to_store_link'] = df.apply(
        lambda row: f"https://www.google.com/maps/dir/{row['driver_lat']},{row['driver_lng']}/{row['store_lat']},{row['store_lng']}",
        axis=1
    )
    df['store_to_order_link'] = df.apply(
        lambda row: f"https://www.google.com/maps/dir/{row['store_lat']},{row['store_lng']}/{row['order_lat']},{row['order_lng']}",
        axis=1
    )
    return df, store_inventory

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth's radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

def generate_recommendation(metric, value, context):
    """Generate actionable recommendations"""
    if metric == "inventory_score":
        return f"Prioritize stores with inventory scores above {value:.2f} to enhance fulfillment efficiency."
    elif metric == "estimated_minutes":
        return f"Reduce deliveries exceeding {value:.0f} minutes by clustering orders or reassigning drivers."
    elif metric == "rural_urban_split":
        return f"Train separate MADDPG agents for {context} routes to optimize for unique constraints."
    elif metric == "store_fulfillment":
        return f"Incentivize drivers near stores with scores above {value:.2f} to improve service levels."
    elif metric == "driver_allocation":
        return f"Adjust allocation: {value:.2f} orders/driver is {context}. Consider redistributing drivers to balance load."
    return "Optimize based on real-time insights."

@st.cache_resource
def create_map(filtered_df, center_lat, center_lng, _timestamp):
    """Cache Folium map"""
    m = folium.Map(location=[center_lat, center_lng], zoom_start=10)
    for _, row in filtered_df.sample(min(50, len(filtered_df))).iterrows():
        folium.Marker(
            [row['store_lat'], row['store_lng']],
            popup=f"Store {row['store_id']}<br>Inventory: {row['inventory_score']:.2f}",
            icon=folium.Icon(color='blue', icon='shop')
        ).add_to(m)
        folium.Marker(
            [row['driver_lat'], row['driver_lng']],
            popup=f"Driver {row['driver_id']}<br><a href='{row['driver_to_store_link']}' target='_blank'>Navigate to Store</a>",
            icon=folium.Icon(color='green', icon='car')
        ).add_to(m)
        folium.Marker(
            [row['order_lat'], row['order_lng']],
            popup=f"Order {row['order_id']}<br><a href='{row['store_to_order_link']}' target='_blank'>Navigate to Order</a>",
            icon=folium.Icon(color='red', icon='home')
        ).add_to(m)
    return m

# -------------------------------
# Main Dashboard
# -------------------------------
def main():
    st.title("🚚 Walmart Crowdsourced Driver AI Dashboard")
    st.markdown("""
        **Welcome to the Real-Time Walmart+ Driver Assignment Platform!**  
        Powered by SCOR, Lean, TOC, and MADDPG (Multi-Agent RL), this dashboard optimizes driver assignments with live updates every minute.  
        Explore insights and navigate routes via Google Maps links.
    """)

    # Initialize session state for real-time updates
    if 'last_update' not in st.session_state:
        st.session_state.last_update = 0
    if 'data' not in st.session_state:
        st.session_state.data = pd.DataFrame()
    if 'store_inventory' not in st.session_state:
        st.session_state.store_inventory = pd.DataFrame()

    # Check for data refresh (every 60 seconds)
    current_time = time.time()
    if current_time - st.session_state.last_update >= 60:
        st.session_state.data = load_data(current_time)
        if not st.session_state.data.empty:
            st.session_state.data, st.session_state.store_inventory = preprocess_data(st.session_state.data, current_time)
        st.session_state.last_update = current_time
        st.rerun()

    df = st.session_state.data
    store_inventory = st.session_state.store_inventory
    if df.empty:
        st.warning("No data available after filtering. Please check the CSV file or adjust filters.")
        return

    # Sidebar Filters
    with st.sidebar:
        st.header("🔎 Filters")
        urgency_min = st.slider("Min Urgency Score", 0.0, 1.0, 0.0, 0.1, key="urgency_slider")
        max_distance = st.slider("Max Total Distance (km)", 0, 100, 100, 5, key="distance_slider")
        area_type = st.selectbox("Area Type", ["All", "Rural", "Urban"], key="area_select")
        store_ids = st.multiselect("Select Stores", df['store_id'].unique(), default=df['store_id'].unique()[:3], key="store_multi")

    # Apply Filters
    filtered_df = df[
        (df['inventory_weighted_score'] >= urgency_min) &
        (df['total_km'] <= max_distance) &
        (df['store_id'].isin(store_ids))
    ]
    if area_type != "All":
        filtered_df = filtered_df[filtered_df['is_rural'] == (area_type == "Rural")]

    rural_df = filtered_df[filtered_df['is_rural'] == True]
    urban_df = filtered_df[filtered_df['is_rural'] == False]

    # -------------------------------
    # Metrics
    # -------------------------------
    st.subheader("📊 Key Metrics")
    col1, col2, col3 = st.columns(3)
    # Custom delta styling
    total_change = len(filtered_df) - len(df)

    # CSS enhancements for a brighter, stock-style look
    st.markdown("""
        <style>
            .metric-card {
                border-radius: 12px;
                padding: 20px;
                background: linear-gradient(135deg, #00c6ff, #0072ff);
                color: white;
                box-shadow: 0 4px 12px rgba(0,0,0,0.2);
                text-align: center;
            }
            .metric-card.green {
                background: linear-gradient(135deg, #38ef7d, #11998e);
            }
            .metric-card.red {
                background: linear-gradient(135deg, #f85032, #e73827);
            }
            .metric-value {
                font-size: 28px;
                font-weight: bold;
                margin-top: 5px;
            }
            .metric-label {
                font-size: 16px;
                font-weight: 600;
            }
            .metric-delta {
                font-size: 18px;
                margin-top: 5px;
            }
        </style>
    """, unsafe_allow_html=True)

    # Column 1: Active Deliveries
    col1.markdown(
        f"""
        <div class='metric-card {"green" if total_change >= 0 else "red"}'>
            <div class='metric-label'>🚚 Active Deliveries</div>
            <div class='metric-value'>{len(filtered_df)}</div>
            <div class='metric-delta'>{'📈' if total_change >= 0 else '📉'} {total_change:+d}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Column 2: Rural Deliveries
    rural_percent = len(rural_df)/len(filtered_df)*100 if len(filtered_df) > 0 else 0
    col2.markdown(
        f"""
        <div class='metric-card green'>
            <div class='metric-label'>📍 Rural Deliveries</div>
            <div class='metric-value'>{len(rural_df)}</div>
            <div class='metric-delta'>🟢 {rural_percent:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Column 3: Urban Deliveries
    urban_percent = len(urban_df)/len(filtered_df)*100 if len(filtered_df) > 0 else 0
    col3.markdown(
        f"""
        <div class='metric-card green'>
            <div class='metric-label'>🏙️ Urban Deliveries</div>
            <div class='metric-value'>{len(urban_df)}</div>
            <div class='metric-delta'>🟢 {urban_percent:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------
    # Visualizations
    # -------------------------------
    st.subheader("🧪 Inventory Distribution")
    fig1 = px.histogram(store_inventory, x='inventory_score', nbins=20, color_discrete_sequence=['#2ca02c'],
                        hover_data={'inventory_score': ':.2f'})
    fig1.update_layout(title="Store Inventory Distribution", xaxis_title="Inventory Score", yaxis_title="Count")
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown(f"✅ **Recommendation:** {generate_recommendation('inventory_score', store_inventory['inventory_score'].mean(), 'inventory')}")

    st.subheader("🕒 Estimated Delivery Times")
    fig2 = px.histogram(filtered_df, x='estimated_minutes', nbins=30, color_discrete_sequence=['#800080'],
                        hover_data={'estimated_minutes': ':.0f'})
    fig2.update_layout(title="Estimated Delivery Time (<= 2 hours)", xaxis_title="Minutes", yaxis_title="Count")
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown(f"✅ **Recommendation:** {generate_recommendation('estimated_minutes', filtered_df['estimated_minutes'].quantile(0.9), 'delivery')}")

    st.subheader("🏘️ Rural vs. Urban Split")
    pie_data = pd.DataFrame({'Area': ['Rural', 'Urban'], 'Count': [len(rural_df), len(urban_df)]})
    fig3 = px.pie(pie_data, values='Count', names='Area', color_discrete_sequence=['#ff9999', '#66b3ff'])
    fig3.update_layout(title="Data Split for RL Training")
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown(f"✅ **Recommendation:** {generate_recommendation('rural_urban_split', 0, 'rural/urban')}")

    st.subheader("📈 Store Fulfillment Capability")
    store_group = filtered_df.groupby('store_id')['inventory_score'].mean().reset_index()
    fig4 = px.bar(store_group, x='store_id', y='inventory_score', color='inventory_score', color_continuous_scale='Viridis',
                  hover_data={'inventory_score': ':.2f'})
    fig4.update_layout(title="Store Inventory Capability", xaxis_title="Store ID", yaxis_title="Inventory Score")
    st.plotly_chart(fig4, use_container_width=True)
    st.markdown(f"✅ **Recommendation:** {generate_recommendation('store_fulfillment', store_group['inventory_score'].mean(), 'stores')}")

    # -------------------------------
    # Map Visualization
    # -------------------------------
    st.subheader("🗺️ Driver Allocation Map")
    center_lat = filtered_df['store_lat'].mean() if not filtered_df.empty else 20.5937
    center_lng = filtered_df['store_lng'].mean() if not filtered_df.empty else 78.9629
    m = create_map(filtered_df, center_lat, center_lng, st.session_state.last_update)
    st_folium(m, width=700, height=500, key="folium_map")
    st.markdown("✅ **Recommendation:** Optimize routes by clustering orders near stores and high-density driver zones.")

    # -------------------------------
    # Live Simulation
    # -------------------------------
    st.subheader("🚦 Live Order Assignment Simulation")
    order_sample = filtered_df.sample(min(10, len(filtered_df)))[
        ['order_id', 'driver_id', 'urgency_score', 'inventory_score', 'total_km', 'estimated_minutes', 'is_rural', 'store_id',
         'driver_to_store_link', 'store_to_order_link', 'distance_driver_to_store', 'distance_store_to_order']
    ]
    # Format links as clickable HTML
    styled_df = order_sample.style.format({
        'urgency_score': '{:.2f}',
        'inventory_score': '{:.2f}',
        'total_km': '{:.2f}',
        'estimated_minutes': '{:.0f}',
        'store_id': '{}',
        'distance_driver_to_store': '{:.2f}',
        'distance_store_to_order': '{:.2f}',
        'driver_to_store_link': lambda x: f'<a href="{x}" target="_blank">To Store</a>',
        'store_to_order_link': lambda x: f'<a href="{x}" target="_blank">To Order</a>'
    }).highlight_max(subset=['urgency_score', 'total_km'], color='#ffcccb')
    st.markdown(styled_df.to_html(escape=False), unsafe_allow_html=True)

    # Textual summary of driver allocations
    st.markdown("### Current Driver Allocations")
    if order_sample.empty:
        st.warning("No allocations available. Adjust filters to view assignments.")
    else:
        allocation_text = ""
        for _, row in order_sample.iterrows():
            allocation_text += f"""
            - **Driver {row['driver_id']}** assigned to **Order {row['order_id']}** (Store {row['store_id']}, {'Rural' if row['is_rural'] else 'Urban'}):  
              - **Urgency Score**: {row['urgency_score']:.2f}  
              - **Distance (Driver to Store)**: {row['distance_driver_to_store']:.2f} km ([Navigate]({row['driver_to_store_link']}))  
              - **Distance (Store to Order)**: {row['distance_store_to_order']:.2f} km ([Navigate]({row['store_to_order_link']}))  
              - **Total Distance**: {row['total_km']:.2f} km  
              - **Estimated Time**: {row['estimated_minutes']:.0f} minutes  
            """
        st.markdown(allocation_text)
    st.markdown("✅ **Live View:** Real-time assignments with navigation links and detailed allocation info.")

    # -------------------------------
    # Dynamic Driver Allocation Recommendation
    # -------------------------------
    st.subheader("🚗 Driver Allocation Insights")
    driver_count = filtered_df['driver_id'].nunique()
    order_count = len(filtered_df)
    orders_per_driver = order_count / driver_count if driver_count > 0 else 0
    context = "high" if orders_per_driver > 2 else "low" if orders_per_driver < 1 else "balanced"
    st.markdown(f"""
        **Driver Allocation Metrics:**  
        - Unique Drivers: {driver_count}  
        - Total Orders: {order_count}  
        - Orders per Driver: {orders_per_driver:.2f}  
        ✅ **Recommendation:** {generate_recommendation('driver_allocation', orders_per_driver, context)}
    """)

    # -------------------------------
    # Download Buttons
    # -------------------------------
    st.subheader("🧠 RL Simulation Data")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Download Rural Agent Data", rural_df.to_csv(index=False).encode(), "agent_data_rural.csv")
    with col2:
        st.download_button("Download Urban Agent Data", urban_df.to_csv(index=False).encode(), "agent_data_urban.csv")
    st.markdown("✅ **Next Step:** Train MADDPG agents in PyTorch for optimal routing.")

if __name__ == '__main__':
    main()