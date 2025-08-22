import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objs as go
import plotly.io as pio
from prophet import Prophet
from prophet.plot import plot_plotly
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from lightgbm import LGBMRegressor
from scipy import stats
import pickle
import os

# Set page config
#st.set_page_config(page_title="🛒 APCDROP Forecast Dashboard", layout="wide")

# Data Loading Functions
@st.cache_data
def load_sales_data():
    """Load and preprocess Walmart sales data."""
    try:
        train_path = r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\train (1).csv"
        stores_path = r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\stores.csv"
        features_path = r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\features.csv"

        for path in [train_path, stores_path, features_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Dataset not found at {path}")

        data = pd.read_csv(train_path)
        stores = pd.read_csv(stores_path)
        features = pd.read_csv(features_path)

        # Normalize isHoliday column name in features
        if 'isHoliday' in features.columns and 'isHoliday' not in features.columns:
            features.rename(columns={'isHoliday': 'isHoliday'}, inplace=True)
        print(f"Features columns: {features.columns.tolist()}")

        # Handle missing values
        features["CPI"].fillna(features["CPI"].median(), inplace=True)
        features["Unemployment"].fillna(features["Unemployment"].median(), inplace=True)
        for i in range(1, 6):
            features[f"MarkDown{i}"] = features[f"MarkDown{i}"].apply(lambda x: 0 if x < 0 else x)
            features[f"MarkDown{i}"].fillna(0, inplace=True)

        # Merge datasets
        data = pd.merge(data, stores, on='Store', how='left')
        data = pd.merge(data, features, on=['Store', 'Date'], how='left')
        data['Date'] = pd.to_datetime(data['Date'])
        data.sort_values(by=['Date'], inplace=True)
        print(f"Merged data columns: {data.columns.tolist()}")

        # Validate isHoliday
        if 'isHoliday' not in data.columns:
            if 'isHoliday_y' in data.columns:
                data.rename(columns={'isHoliday_y': 'isHoliday'}, inplace=True)
                data.drop(columns=['isHoliday_x'], inplace=True, errors='ignore')
            else:
                data['isHoliday'] = 0  # Default to non-holiday
                st.warning("isHoliday column missing in features.csv; defaulting to 0.")
        data['isHoliday'] = data['isHoliday'].fillna(0).astype(bool)

        # Save original time series
        original_time_series = data[['Date', 'Weekly_Sales']].copy()

        # Extract temporal features
        data['Year'] = data['Date'].dt.year
        data['Month'] = data['Date'].dt.month
        data['Week'] = data['Date'].dt.isocalendar().week

        # Aggregate stats
        agg_data = data.groupby(['Store', 'Dept']).Weekly_Sales.agg(['mean', 'median', 'max', 'min', 'std']).reset_index()
        store_data = pd.merge(data, agg_data, on=['Store', 'Dept'], how='left')
        store_data.dropna(inplace=True)

        # Total markdown
        store_data['Total_MarkDown'] = store_data['MarkDown1'] + store_data['MarkDown2'] + store_data['MarkDown3'] + store_data['MarkDown4'] + store_data['MarkDown5']
        store_data.drop([f'MarkDown{i}' for i in range(1, 6)], axis=1, inplace=True)

        # Outlier removal
        numeric_col = ['Weekly_Sales', 'Size', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 'Total_MarkDown']
        store_data_numeric = store_data[numeric_col].copy()
        for col in numeric_col:
            if not np.issubdtype(store_data_numeric[col].dtype, np.number):
                raise ValueError(f"Non-numeric column {col} detected: {store_data_numeric[col].dtype}")
        store_data = store_data[(np.abs(stats.zscore(store_data_numeric)) < 2.5).all(axis=1)]
        store_data = store_data[store_data['Weekly_Sales'] >= 0]
        store_data['isHoliday'] = store_data['isHoliday'].astype('int')

        # Drop Date before one-hot encoding
        store_data = store_data.drop(columns=['Date'], errors='ignore')

        # One-hot encoding
        store_data = pd.get_dummies(store_data, columns=['Store', 'Dept', 'Type'])

        # Normalize
        num_col = ['Weekly_Sales', 'Size', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 'Total_MarkDown', 'mean', 'median', 'max', 'min', 'std']
        target_scaler = MinMaxScaler()
        store_data['Weekly_Sales'] = target_scaler.fit_transform(store_data[['Weekly_Sales']])
        with open('scaler_sales.pkl', 'wb') as f:
            pickle.dump(target_scaler, f)

        other_cols = [col for col in num_col if col != 'Weekly_Sales']
        scaler = MinMaxScaler()
        store_data[other_cols] = scaler.fit_transform(store_data[other_cols])
        with open('scaler_all.pkl', 'wb') as f:
            pickle.dump(scaler, f)

        # Debug
        print(f"Sales data shape: {store_data.shape}, Columns: {store_data.columns.tolist()}")
        print(f"Column dtypes: {store_data.dtypes}")
        return store_data, scaler, target_scaler, original_time_series

    except Exception as e:
        st.error(f"Error loading sales data: {e}")
        return None, None, None, None

@st.cache_data
def load_demand_data(features_data=None):
    """Load and preprocess synthetic multi-state demand data."""
    try:
        demand_path = r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\weekly_demand_with_location.csv"
        if not os.path.exists(demand_path):
            raise FileNotFoundError(f"Dataset not found at {demand_path}")

        df = pd.read_csv(demand_path)
        # Map columns
        column_mapping = {
            'Date': 'date',
            'Order_Amount': 'order_volume',
            'Latitude': 'lat',
            'Longitude': 'lng',
            'State': 'State',
            'Store': 'Store'
        }
        df = df.rename(columns=column_mapping)

        # Add synthetic Dept column if missing
        if 'Dept' not in df.columns:
            df['dept'] = df["State"]#np.random.choice(['Dept1', 'Dept2', 'Dept3'], size=len(df))
            st.warning("Dept column missing in demand data; added synthetic departments ['Dept1', 'Dept2', 'Dept3'].")

        # Validate required columns
        required_cols = ['date', 'order_volume', 'lat', 'lng', 'State', 'dept']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns: {set(required_cols) - set(df.columns)}")

        # Parse dates with dayfirst=True
        df['date'] = pd.to_datetime(df['date'], dayfirst=True)

        # Add missing columns
        if features_data is not None:
            features_means = features_data[['Temperature', 'Fuel_Price']].mean()
            df['Temperature'] = features_means['Temperature']
            df['Fuel_Price'] = features_means['Fuel_Price']
            df['Total_MarkDown'] = 0
            df['isHoliday'] = 0
        else:
            df['Temperature'] = 60.0
            df['Fuel_Price'] = 3.5
            df['Total_MarkDown'] = 0
            df['isHoliday'] = 0

        print(f"Demand data shape: {df.shape}, Columns: {df.columns.tolist()}")
        return df

    except Exception as e:
        st.error(f"Error loading demand data: {e}")
        return None

    except Exception as e:
        st.error(f"Error loading demand data: {e}")
        return None

# Sales Forecasting Functions
def train_lightgbm_regressor(X, y, model_path="lightgbm_regressor.pkl"):
    """Train LightGBM regressor."""
    try:
        if 'Date' in X.columns:
            raise ValueError("Date column found in features; should have been dropped")
        for col in X.columns:
            if X[col].dtype == 'datetime64[ns]':
                raise ValueError(f"Datetime column {col} found in features")
            if X[col].dtype.name in ['UInt32', 'Int64', 'Int32']:
                X[col] = X[col].astype(float)
            elif not np.issubdtype(X[col].dtype, np.number):
                X[col] = X[col].astype(float)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=50)
        model = LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=7, random_state=50, verbose=-1)
        model.fit(X_train, y_train)

        if not os.path.exists(model_path):
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)

        y_pred = model.predict(X_test)
        return model, X_test, y_test, y_pred
    except Exception as e:
        st.error(f"Error training LightGBM: {e}")
        return None, None, None, None

def evaluate_model(y_test, y_pred, target_scaler):
    """Evaluate LightGBM model with unscaled metrics."""
    try:
        y_test_rescaled = target_scaler.inverse_transform(y_test.to_numpy().reshape(-1, 1))
        y_pred_rescaled = target_scaler.inverse_transform(y_pred.reshape(-1, 1))

        mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)
        rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred_rescaled))
        r2 = r2_score(y_test_rescaled, y_pred_rescaled)

        st.write(f"**MAE:** {mae:.2f}")
        st.write(f"**RMSE:** {rmse:.2f}")
        st.write(f"**R² Score:** {r2:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=y_test_rescaled.flatten()[:100], mode='lines', name='Actual', line=dict(color='blue')))
        fig.add_trace(go.Scatter(y=y_pred_rescaled.flatten()[:100], mode='lines', name='Predicted', line=dict(color='orange')))
        fig.update_layout(title="Actual vs Predicted Weekly Sales (First 100 Samples)", xaxis_title="Sample", yaxis_title="Weekly Sales ($)", height=400)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error evaluating model: {e}")

def forecast_with_prophet_sales(raw_data, target_scaler, data_full, periods=12):
    """Forecast sales using Prophet with regressors."""
    try:
        data_full = data_full.copy()
        data_full['Date'] = pd.to_datetime(data_full['Date'])
        data_full.set_index('Date', inplace=True)
        ts = data_full[['Weekly_Sales', 'Temperature', 'Fuel_Price', 'Total_MarkDown', 'isHoliday']].resample('W').agg({
            'Weekly_Sales': 'sum',
            'Temperature': 'mean',
            'Fuel_Price': 'mean',
            'Total_MarkDown': 'mean',
            'isHoliday': 'max'
        }).reset_index()
        ts.columns = ['ds', 'y', 'temperature', 'fuel_price', 'total_markdown', 'is_holiday']

        ts['y'] = target_scaler.inverse_transform(ts[['y']])

        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=0.5)
        model.add_regressor('temperature')
        model.add_regressor('fuel_price')
        model.add_regressor('total_markdown')
        model.add_regressor('is_holiday')
        model.fit(ts)

        future = model.make_future_dataframe(periods=periods, freq='W')
        future['temperature'] = ts['temperature'].mean()
        future['fuel_price'] = ts['fuel_price'].mean()
        future['total_markdown'] = ts['total_markdown'].mean()
        future['is_holiday'] = 0
        forecast = model.predict(future)

        return model, forecast
    except Exception as e:
        st.error(f"Error in Prophet sales forecast: {e}")
        return None, None

# Demand Forecasting Functions
def decompose_demand_data(df, period=7):
    """Perform seasonal decomposition using differencing and return an interactive plot."""
    try:
        df_agg = df.groupby('date')['order_volume'].mean().reset_index()
        df_agg = df_agg.sort_values('date')

        df_agg['diff_order_volume'] = df_agg['order_volume'].diff(periods=period).fillna(0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_agg['date'],
            y=df_agg['diff_order_volume'],
            mode='lines+markers',
            name='Differenced Demand',
            line=dict(color='green')
        ))
        fig.update_layout(
            title="Seasonal Component of Demand (First-Order Differencing)",
            xaxis_title="Date",
            yaxis_title="Differenced Order Volume",
            height=400
        )
        return fig
    except Exception as e:
        st.error(f"Error in seasonal decomposition: {e}")
        return None

def prepare_prophet_input(df):
    """Prepare demand data for Prophet."""
    try:
        df_daily = df.groupby(['date', 'dept'])[['order_volume', 'Temperature', 'Fuel_Price', 'Total_MarkDown', 'isHoliday']].mean().reset_index()
        df_daily = df_daily.rename(columns={
            'date': 'ds',
            'order_volume': 'y',
            'Temperature': 'temperature',
            'Fuel_Price': 'fuel_price',
            'Total_MarkDown': 'total_markdown',
            'isHoliday': 'is_holiday'
        })
        return df_daily
    except Exception as e:
        st.error(f"Error preparing Prophet input: {e}")
        return None

def train_prophet_model(df_daily):
    """Train Prophet model for demand."""
    try:
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True, changepoint_prior_scale=0.5, seasonality_mode='multiplicative')
        model.add_regressor('temperature')
        model.add_regressor('fuel_price')
        model.add_regressor('total_markdown')
        model.add_regressor('is_holiday')
        model.fit(df_daily)
        return model
    except Exception as e:
        st.error(f"Error training Prophet model: {e}")
        return None

def forecast_future(model, df_daily, periods, target_scaler=None):
    """Forecast demand using Prophet."""
    try:
        future = model.make_future_dataframe(periods=periods)
        future['temperature'] = df_daily['temperature'].mean()
        future['fuel_price'] = df_daily['fuel_price'].mean()
        future['total_markdown'] = df_daily['total_markdown'].mean()
        future['is_holiday'] = 0
        forecast = model.predict(future)
        if target_scaler:
            forecast['yhat'] = target_scaler.inverse_transform(forecast[['yhat']])
            forecast['yhat_lower'] = target_scaler.inverse_transform(forecast[['yhat_lower']])
            forecast['yhat_upper'] = target_scaler.inverse_transform(forecast[['yhat_upper']])
        return forecast
    except Exception as e:
        st.error(f"Error in demand forecast: {e}")
        return None

# Main App
def main():
    """Main function for APCDROP Forecast Dashboard."""
    st.title("🛒 APCDROP Forecast Dashboard")
    st.markdown("Interactive dashboard for Walmart sales and multi-state demand forecasting.")

    # Sidebar Navigation
    page = st.sidebar.selectbox("Select Page", ["Sales Forecasting", "Demand Forecasting"])

    if page == "Sales Forecasting":
        st.header("📊 Walmart Weekly Sales Forecasting")
        with st.spinner("Loading sales data..."):
            store_data, scaler, target_scaler, original_time_series = load_sales_data()

        if store_data is not None:
            # Data Preview
            with st.expander("🔍 View Preprocessed Sales Data"):
                st.dataframe(store_data.head(100))

            # Sidebar Options
            st.sidebar.header("🔍 Sales Options")
            show_predictions = st.sidebar.checkbox("Show Predictions", value=True, key="sales_predictions")
            forecast_model = st.sidebar.radio("Choose Forecast Model", ["LightGBM"], key="sales_forecast_model")
            future_forecast = st.sidebar.checkbox("Forecast next 3 months", value=True, key="sales_future_forecast")

            # Predictions
            if show_predictions:
                st.subheader("🤖 LightGBM Model Evaluation & Predictions")
                feature_col = store_data.columns.difference(['Weekly_Sales'])
                X = store_data[feature_col]
                y = store_data['Weekly_Sales']
                model, X_test, y_test, y_pred = train_lightgbm_regressor(X, y)
                if model:
                    evaluate_model(y_test, y_pred, target_scaler)
                else:
                    st.error("LightGBM training failed. Check console logs for details.")

            # Future Forecast
            if future_forecast:
                st.subheader("🔮 3-Month Future Sales Forecast")
                if forecast_model == "LightGBM":
                    if model:
                        future_dates = pd.date_range(start=pd.to_datetime('2012-11-02'), periods=12, freq='W')
                        sample_input = X.mean().to_frame().T
                        future_inputs = pd.concat([sample_input] * 12, ignore_index=True)
                        future_inputs.index = future_dates
                        future_inputs['Month'] = future_inputs.index.month
                        future_inputs['Week'] = future_inputs.index.isocalendar().week.astype(int)
                        future_inputs['Year'] = future_inputs.index.year

                        historical_means = store_data[['Temperature', 'Fuel_Price', 'Total_MarkDown', 'isHoliday']].mean()
                        for col in ['Temperature', 'Fuel_Price', 'Total_MarkDown', 'isHoliday']:
                            if col in future_inputs.columns:
                                future_inputs[col] = historical_means[col]

                        future_scaled_preds = model.predict(future_inputs)
                        future_preds = target_scaler.inverse_transform(future_scaled_preds.reshape(-1, 1))

                        future_df = pd.DataFrame({
                            "Date": future_dates,
                            "Predicted Weekly Sales": future_preds.flatten()
                        })

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=future_df['Date'], y=future_df['Predicted Weekly Sales'],
                            mode='lines+markers', name='Predicted Weekly Sales', line=dict(color='orange')
                        ))
                        fig.update_layout(title="Forecasted Sales (Next 3 Months, LightGBM)",
                                          xaxis_title="Date", yaxis_title="Weekly Sales ($)",
                                          yaxis=dict(tick0=0, dtick=5000), height=500)
                        st.plotly_chart(fig, use_container_width=True)
                        st.dataframe(future_df.style.format({"Predicted Weekly Sales": "{:,.0f}"}))
                    else:
                        st.warning("LightGBM model not trained. Please enable predictions to train the model.")

                

    elif page == "Demand Forecasting":
        st.header("📍 Multi-State Store Demand Forecasting")
        with st.spinner("Loading demand data..."):
            features_path = r"C:\Users\Asus\OneDrive - vit.ac.in\Desktop\DEEPAN FOLDER\sales\features.csv"
            features_data = pd.read_csv(features_path) if os.path.exists(features_path) else None
            data = load_demand_data(features_data)

        if data is not None:
            # Data Preview
            with st.expander("🔍 View Raw Demand Data"):
                st.dataframe(data.tail(100))

            # Sidebar Options
            st.sidebar.header("🔎 Demand Options")
            selected_state = st.sidebar.selectbox("Choose a State:", sorted(data['Store'].unique()), key="demand_state")
            selected_dept = st.sidebar.selectbox("Choose a Department:", sorted(data['dept'].unique()), key="demand_dept")

            # Filter data by state and department
            filtered_data = data[(data['Store'] == selected_state) & (data['dept'] == selected_dept)]

            # Prophet Forecast
            st.subheader(f"📊 Prophet Demand Forecast for {selected_state} (Dept: {selected_dept})")
            df_prophet_input = prepare_prophet_input(filtered_data)
            if df_prophet_input is not None:
                # Load scaler
                scaler_path = 'scaler_sales.pkl'
                target_scaler = None
                if os.path.exists(scaler_path) and data['order_volume'].max() <= 1.0:
                    with open(scaler_path, 'rb') as f:
                        target_scaler = pickle.load(f)
                    data['order_volume'] = target_scaler.inverse_transform(data[['order_volume']])
                    df_prophet_input['y'] = target_scaler.inverse_transform(df_prophet_input[['y']])

                model = train_prophet_model(df_prophet_input)
                if model:
                    forecast = forecast_future(model, df_prophet_input, periods=30, target_scaler=target_scaler)
                    if forecast is not None:
                        # Merge actual and forecasted
                        plot_data = forecast[['ds', 'yhat']].merge(df_prophet_input[['ds', 'y']], on='ds', how='left')
                        print(f"Demand forecast yhat range: {plot_data['yhat'].min()} to {plot_data['yhat'].max()}")
                        fig_forecast = go.Figure()

                        # Actual demand
                        fig_forecast.add_trace(go.Scatter(
                            x=plot_data['ds'],
                            y=plot_data['y'],
                            mode='lines',
                            name='Actual Demand',
                            line=dict(color='blue')
                        ))

                        # Forecasted upper bound (invisible, used for fill)
                        fig_forecast.add_trace(go.Scatter(
                            x=forecast['ds'],
                            y=forecast['yhat_upper'],
                            mode='lines',
                            name='Upper Bound',
                            line=dict(width=0),
                            showlegend=False
                        ))

                        # Forecasted lower bound (green fill to upper)
                        fig_forecast.add_trace(go.Scatter(
                            x=forecast['ds'],
                            y=forecast['yhat_lower'],
                            mode='lines',
                            name='Confidence Interval',
                            line=dict(width=0),
                            fill='tonexty',
                            fillcolor='rgba(0, 200, 0, 0.2)',  # Green shade with transparency
                            showlegend=True
                        ))

                        # Forecasted central prediction
                        fig_forecast.add_trace(go.Scatter(
                            x=plot_data['ds'],
                            y=plot_data['yhat'],
                            mode='lines',
                            name='Forecasted Demand',
                            line=dict(color='orange')
                        ))

                        fig_forecast.update_layout(
                            title=f'Actual and Forecasted Daily Demand in {selected_state} (Dept: {selected_dept})',
                            xaxis_title='Date',
                            yaxis_title='Demand',
                            height=500
                        )
                        st.plotly_chart(fig_forecast, use_container_width=True)

                        fig_forecast.update_layout(
                            title=f'Actual and Forecasted Daily Demand in {selected_state} (Dept: {selected_dept}) (Unscaled)',
                            xaxis_title='Date', yaxis_title='Demand', height=500
                        )
                        st.plotly_chart(fig_forecast, use_container_width=True)

            # Bar Chart of Average Demand by State and Department
            st.subheader("📊 Average Demand by State and Department")
            avg_demand = data.groupby(['State', 'dept'])['order_volume'].mean().reset_index()
            avg_demand['state_dept'] = avg_demand.apply(lambda x: f"{x['State']} - {x['dept']}", axis=1)
            fig_bar = px.bar(
                avg_demand,
                x='state_dept',
                y='order_volume',
                title="Average Demand by State and Department",
                labels={'state_dept': 'State - Department', 'order_volume': 'Average Order Volume'},
                color='order_volume',
                color_continuous_scale='Viridis'
            )
            fig_bar.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

            # Seasonal Decomposition Plot
            st.subheader(f"📈 Seasonal Decomposition for {selected_state} (Dept: {selected_dept})")
            decomp_fig = decompose_demand_data(filtered_data, period=7)
            if decomp_fig:
                st.plotly_chart(decomp_fig, use_container_width=True)

            

            # Map Visualization
            st.subheader("🗺️ Store Demand by Location")
            map_data = data.copy()
            if target_scaler and map_data['order_volume'].max() <= 1.0:
                map_data['order_volume'] = target_scaler.inverse_transform(map_data[['order_volume']])

            map_data['order_volume_size'] = map_data['order_volume'].clip(lower=0)
            size_scaler = MinMaxScaler(feature_range=(5, 50))
            map_data['order_volume_size'] = size_scaler.fit_transform(map_data[['order_volume_size']])

            state_data = map_data[map_data['Store'] == selected_state]
            center_lat = state_data['lat'].mean() if not state_data.empty else 37.0
            center_lon = state_data['lng'].mean() if not state_data.empty else -95.0
            zoom_level = 6 if not state_data.empty else 3

            fig_map = px.scatter_mapbox(
                map_data,
                lat="lat",
                lon="lng",
                color="order_volume",
                size="order_volume_size",
                hover_name="State",
                hover_data=['Store', 'order_volume', 'dept'],
                color_continuous_scale="viridis",
                title="Store Demand Across All Dates (Unscaled)",
                center={"lat": center_lat, "lon": center_lon},
                zoom=zoom_level
            )
            fig_map.update_layout(mapbox_style="carto-positron")
            fig_map.update_layout(margin={"r":0,"t":40,"l":0,"b":0}, height=800)
            st.plotly_chart(fig_map, use_container_width=True)

if __name__ == '__main__':
    main()