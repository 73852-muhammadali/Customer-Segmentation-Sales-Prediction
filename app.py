from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "customer_sales_pipeline.joblib"

st.set_page_config(
    page_title="Customer & Sales Analytics",
    page_icon="📊",
    layout="wide",
)

st.title("Customer Segmentation & Sales Prediction")
st.caption("Pakistan Largest Ecommerce Dataset | K-Means RFM + Regression")

if not ARTIFACT_PATH.exists():
    st.error(
        "Trained pipeline file nahi mili. Pehle terminal mein "
        "`python training.py` run karein. Is se "
        "`customer_sales_pipeline.joblib` generate hogi."
    )
    st.stop()

@st.cache_resource
def load_pipeline(path):
    return joblib.load(path)

try:
    bundle = load_pipeline(str(ARTIFACT_PATH))
except Exception as error:
    st.error(f"Pipeline load nahi ho saki: {error}")
    st.stop()

customer = bundle["customer"]
sales = bundle["sales"]

# Sidebar information
st.sidebar.header("Project Information")
st.sidebar.write(f"Dataset rows used: {bundle['dataset_rows']:,}")
st.sidebar.write(f"Dataset date range: {bundle['date_start']} to {bundle['date_end']}")
page = st.sidebar.radio(
    "Choose Page",
    [
        "Home Dashboard",
        "Customer Segmentation",
        "Sales Prediction",
        "Model Evaluation",
    ],
)

if page == "Home Dashboard":
    st.subheader("Project Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{customer['rfm']['Customer ID'].nunique():,}")
    c2.metric("Customer Clusters", customer["best_k"])
    c3.metric("Best Sales Model", sales["best_model_name"])
    c4.metric(
        "Next Month Forecast",
        f"{sales['next_month_prediction']:,.0f}",
    )

    st.markdown("### Monthly Sales Trend")
    chart_data = sales["monthly_sales"].set_index("Month")[["Sales"]]
    st.line_chart(chart_data)

    st.markdown("### Customer Segment Summary")
    st.dataframe(customer["segment_summary"], use_container_width=True)

elif page == "Customer Segmentation":
    st.subheader("Customer Segmentation using K-Means")
    st.write(
        "RFM ka matlab Recency (aakhri shopping ko kitne din hue), "
        "Frequency (kitne orders), aur Monetary (total spending) hai."
    )

    c1, c2 = st.columns(2)
    c1.metric("Selected K", customer["best_k"])
    c2.metric("Silhouette Score", f"{customer['silhouette']:.4f}")

    st.markdown("### Customer Groups")
    st.dataframe(customer["segment_summary"], use_container_width=True)

    st.markdown("### Customers by Segment")
    segment_counts = (
        customer["rfm"]["Segment"].value_counts().rename_axis("Segment").to_frame("Customers")
    )
    st.bar_chart(segment_counts)

    st.markdown("### Customer Spending vs Orders")
    st.scatter_chart(
        customer["rfm"],
        x="Frequency",
        y="Monetary",
        color="Segment",
    )

    st.markdown("### Customer Records")
    st.dataframe(customer["rfm"], use_container_width=True)

elif page == "Sales Prediction":
    st.subheader("Next Month Sales Forecast")
    next_month_label = sales["next_month"].strftime("%B %Y")
    st.metric(
        f"Predicted Sales for {next_month_label}",
        f"{sales['next_month_prediction']:,.2f}",
    )
    st.caption(f"Selected model: {sales['best_model_name']} (lowest test RMSE)")

    st.markdown("### Historical Monthly Sales")
    monthly = sales["monthly_sales"].set_index("Month")[["Sales"]]
    st.line_chart(monthly)

    st.markdown("### Actual vs Predicted Sales (Test Months)")
    predictions = sales["test_predictions"].set_index("Month")
    st.line_chart(predictions)

    st.markdown("### Forecast Note")
    st.info(
        "Forecast historical monthly transaction totals ke basis par hai. "
        "Ye educational prediction hai, guaranteed business result nahi."
    )

elif page == "Model Evaluation":
    st.subheader("Linear Regression vs Decision Tree Regression")
    st.dataframe(sales["metrics"], use_container_width=True)

    st.markdown("### RMSE Comparison (lower is better)")
    rmse_chart = sales["metrics"].set_index("Model")[["RMSE"]]
    st.bar_chart(rmse_chart)

    st.markdown("### Test Set Predictions")
    st.dataframe(sales["test_predictions"], use_container_width=True)

    st.markdown("### K-Means K Evaluation")
    st.dataframe(customer["k_evaluation"], use_container_width=True)
    st.line_chart(
        customer["k_evaluation"].set_index("k")[["silhouette"]]
    )

st.divider()
st.caption("Customer Segmentation & Sales Prediction System | Programming for AI")
