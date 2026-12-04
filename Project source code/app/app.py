import sys
from pathlib import Path

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Add project root to Python path
sys.path.insert(0, str(BASE_DIR))
from src.segmentation.predictor import predict_customer_segment
from src.churn.predictor import predict_customer_churn
import pandas as pd

from src.forecasting.predictor import forecast_sales
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="E-Commerce Intelligence Platform",
    page_icon="📊",
    layout="wide"
)


# Main title
st.title("📊 E-Commerce Intelligence Platform")

st.markdown("""
Welcome to the E-Commerce Intelligence Platform.

An integrated platform that combines data analysis and machine
learning to help businesses understand customers, predict churn,
and forecast future demand.
""")


# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Module",
    [
        "Home",
        "Customer Segmentation",
        "Customer Churn Prediction",
        "Sales Forecasting"
    ]
)


# Home page
if page == "Home":

    st.header("Welcome!")

    st.write(
        "Choose one of the modules from the sidebar "
        "to explore the platform's capabilities."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👥 Customer Segmentation")
        st.write(
            "Group customers based on their purchasing "
            "behavior and identify valuable customer segments."
        )

    with col2:
        st.subheader("🔍 Churn Prediction")
        st.write(
            "Estimate the probability that a customer "
            "will stop purchasing."
        )

    with col3:
        st.subheader("📈 Sales Forecasting")
        st.write(
            "Forecast future monthly demand for different "
            "product categories."
        )



elif page == "Customer Segmentation":

    st.header("👥 Customer Segmentation")

    st.write(
        "Enter customer purchasing behavior to identify "
        "which segment the customer belongs to."
    )

    with st.form("segmentation_form"):

        col1, col2 = st.columns(2)

        with col1:
            recency = st.number_input(
                "Recency (days)",
                min_value=0.0,
                value=15.0
            )

            frequency = st.number_input(
                "Frequency (number of purchases)",
                min_value=0.0,
                value=20.0
            )

            monetary = st.number_input(
                "Monetary (total spending)",
                min_value=0.0,
                value=5000.0
            )

        with col2:
            avg_order_value = st.number_input(
                "Average Order Value",
                min_value=0.0,
                value=250.0
            )

            tenure = st.number_input(
                "Tenure (days)",
                min_value=0.0,
                value=300.0
            )

            unique_products = st.number_input(
                "Unique Products",
                min_value=0.0,
                value=15.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Segment"
        )

    if submitted:

        customer_data = {
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
            "AvgOrderValue": avg_order_value,
            "Tenure": tenure,
            "UniqueProducts": unique_products
        }

        try:
            result = predict_customer_segment(customer_data)

            st.success("Prediction completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Cluster ID",
                    result["cluster_id"]
                )

            with col2:
                st.metric(
                    "Customer Segment",
                    result["segment_name"]
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")




elif page == "Customer Churn Prediction":

    st.header("🔍 Customer Churn Prediction")

    st.write(
        "Enter customer purchasing behavior to estimate "
        "the probability of churn."
    )

    with st.form("churn_form"):

        col1, col2 = st.columns(2)

        with col1:
            recency = st.number_input(
                "Recency (days)",
                min_value=0.0,
                value=100.0
            )

            frequency = st.number_input(
                "Frequency (number of purchases)",
                min_value=0.0,
                value=1.0
            )

            monetary = st.number_input(
                "Monetary (total spending)",
                min_value=0.0,
                value=250.0
            )

        with col2:
            avg_order_value = st.number_input(
                "Average Order Value",
                min_value=0.0,
                value=250.0
            )

            total_quantity = st.number_input(
                "Total Quantity",
                min_value=0.0,
                value=100.0
            )

            tenure = st.number_input(
                "Tenure (days)",
                min_value=0.0,
                value=120.0
            )

        submitted = st.form_submit_button(
            "Predict Churn"
        )

    if submitted:

        customer_data = {
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
            "AverageOrderValue": avg_order_value,
            "TotalQuantity": total_quantity,
            "Tenure": tenure
        }

        try:
            result = predict_customer_churn(customer_data)

            st.success("Prediction completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{result['churn_probability']:.2%}"
                )

            with col2:
                st.metric(
                    "Prediction",
                    result["churn_label"]
                )

            if result["predicted_class"] == 1:
                st.warning(
                    "This customer is predicted to churn. "
                    "Consider targeted retention strategies."
                )
            else:
                st.info(
                    "This customer is predicted not to churn."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")




elif page == "Sales Forecasting":

    st.header("📈 Sales Forecasting")

    st.write(
        "Forecast future monthly demand using historical "
        "sales data."
    )

    uploaded_file = st.file_uploader(
        "Upload your historical sales CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file, encoding="latin-1")

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Preview")
            st.dataframe(df.head())

            required_columns = {
                "Order Date",
                "Category",
                "Quantity"
            }

            if not required_columns.issubset(df.columns):
                st.error(
                    "Dataset must contain Order Date, "
                    "Category, and Quantity columns."
                )

            else:

                df["Order Date"] = pd.to_datetime(
                    df["Order Date"],
                    errors="coerce"
                )

                df["Quantity"] = pd.to_numeric(
                    df["Quantity"],
                    errors="coerce"
                )

                df = df.dropna(
                    subset=["Order Date", "Category", "Quantity"]
                )

                category = st.selectbox(
                    "Select Product Category",
                    ["Furniture", "Office Supplies", "Technology"]
                )

                if st.button("Generate Forecast"):

                    try:
                        monthly = (
                            df.groupby([
                                pd.Grouper(
                                    key="Order Date",
                                    freq="MS"
                                ),
                                "Category"
                            ])
                            .agg(Quantity=("Quantity", "sum"))
                            .reset_index()
                            .rename(
                                columns={"Order Date": "Month"}
                            )
                            .sort_values(["Category", "Month"])
                        )

                        forecast = forecast_sales(
                            history=monthly,
                            category=category
                        )

                        st.success(
                            "12-month forecast generated successfully!"
                        )

                        st.subheader(
                            f"{category} — Forecast Results"
                        )

                        st.dataframe(
                            forecast,
                            use_container_width=True
                        )

                        st.subheader("Forecast Visualization")

                        chart_data = forecast.set_index("Month")

                        st.line_chart(
                            chart_data["Predicted_Quantity"]
                        )

                        st.metric(
                            "Total Forecasted Quantity",
                            f"{forecast['Predicted_Quantity'].sum():,.0f}"
                        )

                        st.download_button(
                            "Download Forecast CSV",
                            data=forecast.to_csv(index=False),
                            file_name=f"{category}_forecast.csv",
                            mime="text/csv"
                        )

                    except Exception as e:
                        st.error(f"Forecast failed: {e}")

        except Exception as e:
            st.error(f"Could not read dataset: {e}")

    else:
        st.info(
            "Upload the Sample - Superstore.csv dataset "
            "to generate a forecast."
        )

