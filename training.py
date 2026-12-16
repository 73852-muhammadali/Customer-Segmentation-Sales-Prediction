from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

# -------------------------------------------------
# PROJECT SETTINGS
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Change this path if your CSV is stored somewhere else.

DATA_PATH = Path(r"G:\73852-Muhammad Ali\Semester-03\Programming-for-AI-2026\Semester-Project-PFAI\Pakistan Largest Ecommerce Dataset.csv")



ARTIFACT_PATH = BASE_DIR / "customer_sales_pipeline.joblib"

REQUIRED_COLUMNS = [
    "status",
    "created_at",
    "grand_total",
    "increment_id",
    "Customer ID",
]

RANDOM_STATE = 42


def load_and_clean_data():
    """Load the ecommerce CSV and keep valid completed transactions."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}\n"
            "Please update DATA_PATH in training.py."
        )

    print("1/4 Loading and cleaning dataset...")
    df = pd.read_csv(DATA_PATH, usecols=REQUIRED_COLUMNS, low_memory=False)

    original_rows = len(df)
    df = df.dropna(how="all").copy()

    # Parse dates. This accepts common date formats in the source CSV.
    df["created_at"] = pd.to_datetime(
        df["created_at"], errors="coerce"
    )

    for col in ["grand_total", "Customer ID", "increment_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["status"] = (
        df["status"].astype("string").str.strip().str.lower()
    )

    df = df.dropna(
        subset=["created_at", "Customer ID", "increment_id", "grand_total"]
    )

    df = df[
        (df["grand_total"] > 0)
    ].copy()

    # Completed orders only, matching the original project logic.
    completed = df[df["status"] == "complete"].copy()

    if completed.empty:
        raise ValueError(
            "No completed records found. Check the status values in your CSV."
        )

    print(f"   Original rows: {original_rows:,}")
    print(f"   Completed valid rows: {len(completed):,}")
    return completed


def train_customer_segmentation(df):
    """Create RFM features and train the K-Means clustering model."""
    print("2/4 Training K-Means customer segmentation...")

    snapshot_date = df["created_at"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("Customer ID").agg(
        Recency=("created_at", lambda x: (snapshot_date - x.max()).days),
        Frequency=("increment_id", "nunique"),
        Monetary=("grand_total", "sum"),
    ).reset_index()

    rfm = rfm.replace([np.inf, -np.inf], np.nan).dropna()
    rfm = rfm[
        (rfm["Frequency"] > 0) & (rfm["Monetary"] > 0)
    ].copy()

    if len(rfm) < 10:
        raise ValueError(
            "At least 10 valid customers are needed for K-Means clustering."
        )

    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"] = np.log1p(features["Monetary"])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    # Select K using the best silhouette score from K=2 to K=8.
    max_k = min(8, len(rfm) - 1)
    evaluations = []

    for k in range(2, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
        )
        labels = model.fit_predict(scaled)

        # Silhouette score requires at least 2 distinct clusters.
        if len(np.unique(labels)) > 1:
            score = silhouette_score(
                scaled,
                labels,
                sample_size=min(10000, len(rfm)),
                random_state=RANDOM_STATE,
            )
            evaluations.append({"k": k, "silhouette": score})

    if not evaluations:
        raise ValueError("Could not find a valid K-Means clustering solution.")

    evaluation_df = pd.DataFrame(evaluations)
    best_k = int(
        evaluation_df.loc[evaluation_df["silhouette"].idxmax(), "k"]
    )

    kmeans = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    rfm["Cluster"] = kmeans.fit_predict(scaled)

    means = rfm.groupby("Cluster")[
        ["Recency", "Frequency", "Monetary"]
    ].mean()

    recency_mid = means["Recency"].median()
    frequency_mid = means["Frequency"].median()
    monetary_mid = means["Monetary"].median()

    segment_names = {}
    for cluster, row in means.iterrows():
        if (
            row["Recency"] <= recency_mid
            and row["Frequency"] >= frequency_mid
            and row["Monetary"] >= monetary_mid
        ):
            segment = "Best Customers"
        elif (
            row["Recency"] > recency_mid
            and row["Frequency"] < frequency_mid
        ):
            segment = "At Risk / Inactive"
        elif row["Frequency"] >= frequency_mid:
            segment = "Loyal Customers"
        else:
            segment = "Regular / New Customers"

        segment_names[int(cluster)] = segment

    rfm["Segment"] = rfm["Cluster"].map(segment_names)

    segment_summary = rfm.groupby(
        ["Cluster", "Segment"]
    ).agg(
        Customers=("Customer ID", "count"),
        Avg_Recency_Days=("Recency", "mean"),
        Avg_Orders=("Frequency", "mean"),
        Avg_Spending=("Monetary", "mean"),
    ).reset_index()

    return {
        "rfm": rfm,
        "segment_summary": segment_summary,
        "scaler": scaler,
        "kmeans": kmeans,
        "best_k": best_k,
        "silhouette": float(
            evaluation_df.loc[
                evaluation_df["k"] == best_k, "silhouette"
            ].iloc[0]
        ),
        "k_evaluation": evaluation_df,
    }


def train_sales_models(df):
    """Train and compare Linear Regression and Decision Tree Regression."""
    print("3/4 Training monthly sales prediction models...")

    monthly_sales = (
        df.set_index("created_at")
        .resample("MS")["grand_total"]
        .sum()
        .reset_index()
    )
    monthly_sales.columns = ["Month", "Sales"]
    monthly_sales = monthly_sales[
        monthly_sales["Sales"] > 0
    ].copy().sort_values("Month")

    if len(monthly_sales) < 8:
        raise ValueError(
            "At least 8 months of sales data are required for model comparison."
        )

    monthly_sales["Time_Index"] = np.arange(len(monthly_sales))
    monthly_sales["Month_Number"] = monthly_sales["Month"].dt.month
    monthly_sales["Year"] = monthly_sales["Month"].dt.year

    feature_columns = ["Time_Index", "Month_Number", "Year"]
    X = monthly_sales[feature_columns]
    y = monthly_sales["Sales"]

    # Keep chronological order: older months train, later months test.
    split_index = max(4, int(len(monthly_sales) * 0.8))
    if split_index >= len(monthly_sales):
        split_index = len(monthly_sales) - 1

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regression": DecisionTreeRegressor(
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }

    metrics_rows = []
    test_predictions = monthly_sales.iloc[split_index:][
        ["Month", "Sales"]
    ].copy()

    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        test_predictions[name] = predicted

        mse = mean_squared_error(y_test, predicted)
        metrics_rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predicted),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_test, predicted) if len(y_test) > 1 else np.nan,
        })

    metrics = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    best_model_name = str(metrics.iloc[0]["Model"])

    # Refit both models on all available months for future prediction.
    for model in models.values():
        model.fit(X, y)

    next_month = monthly_sales["Month"].max() + pd.offsets.MonthBegin(1)
    next_features = pd.DataFrame([{
        "Time_Index": len(monthly_sales),
        "Month_Number": next_month.month,
        "Year": next_month.year,
    }])

    best_prediction = max(
        0.0,
        float(models[best_model_name].predict(next_features)[0]),
    )

    return {
        "monthly_sales": monthly_sales,
        "metrics": metrics,
        "test_predictions": test_predictions,
        "models": models,
        "best_model_name": best_model_name,
        "next_month": next_month,
        "next_month_prediction": best_prediction,
        "feature_columns": feature_columns,
    }


def main():
    df = load_and_clean_data()
    customer_results = train_customer_segmentation(df)
    sales_results = train_sales_models(df)

    print("4/4 Saving trained pipeline...")
    bundle = {
        "project_name": "Customer Segmentation & Sales Prediction",
        "customer": customer_results,
        "sales": sales_results,
        "dataset_rows": int(len(df)),
        "date_start": str(df["created_at"].min().date()),
        "date_end": str(df["created_at"].max().date()),
    }

    joblib.dump(bundle, ARTIFACT_PATH)
    print("\nTraining completed successfully!")
    print(f"Trained pipeline saved at:\n{ARTIFACT_PATH}")
    print(
        "Next-month forecast: "
        f"{sales_results['next_month'].strftime('%B %Y')} = "
        f"{sales_results['next_month_prediction']:,.2f}"
    )
    print(f"Selected regression model: {sales_results['best_model_name']}")


if __name__ == "__main__":
    main()
