"""
Retail Sales Forecasting Pipeline
==================================
End-to-end pipeline: SQLite storage -> SQL analytics -> feature engineering
-> XGBoost vs Random Forest -> evaluation plots.

Dataset: Kaggle "Store Sales - Time Series Forecasting"
https://www.kaggle.com/competitions/store-sales-time-series-forecasting

Expected files (download from Kaggle and place in ./data/):
    - train.csv   (columns: id, date, store_nbr, family, sales, onpromotion)
    - stores.csv  (columns: store_nbr, city, state, type, cluster)

If these files are not found, the script generates a realistic synthetic
dataset so you can run and test the full pipeline immediately.

Usage:
    python sales_forecasting_pipeline.py
"""

import os
import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    warnings.warn("xgboost not installed -> run: pip install xgboost")

DATA_DIR = "data"
DB_PATH = "retail_sales.db"
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. DATA LOADING (real Kaggle data or synthetic fallback)
# ---------------------------------------------------------------------------
def load_raw_data():
    train_path = os.path.join(DATA_DIR, "train.csv")
    stores_path = os.path.join(DATA_DIR, "stores.csv")

    if os.path.exists(train_path) and os.path.exists(stores_path):
        print("Loading real Kaggle dataset...")
        train = pd.read_csv(train_path, parse_dates=["date"])
        stores = pd.read_csv(stores_path)
        df = train.merge(stores, on="store_nbr", how="left")
        return df

    print("Kaggle files not found -> generating synthetic dataset for demo...")
    return generate_synthetic_data()


def generate_synthetic_data(n_stores=10, n_families=5, n_days=730, seed=42):
    """Generates a realistic synthetic retail sales dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    families = [f"FAMILY_{i}" for i in range(n_families)]
    cities = ["Quito", "Guayaquil", "Cuenca", "Manta", "Loja"]

    rows = []
    for store in range(1, n_stores + 1):
        base_level = rng.uniform(200, 800)
        city = rng.choice(cities)
        for family in families:
            family_factor = rng.uniform(0.5, 1.5)
            for date in dates:
                # seasonality: weekly + yearly + trend + noise
                dow_factor = 1.3 if date.dayofweek >= 5 else 1.0
                month_factor = 1.0 + 0.2 * np.sin(2 * np.pi * date.dayofyear / 365)
                trend = 1.0 + 0.0003 * (date - dates[0]).days
                noise = rng.normal(0, 15)
                onpromo = rng.integers(0, 1) if rng.random() > 0.85 else 0
                promo_boost = 1.25 if onpromo else 1.0

                sales = max(
                    0,
                    base_level
                    * family_factor
                    * dow_factor
                    * month_factor
                    * trend
                    * promo_boost
                    + noise,
                )

                rows.append(
                    {
                        "date": date,
                        "store_nbr": store,
                        "family": family,
                        "sales": round(sales, 2),
                        "onpromotion": onpromo,
                        "city": city,
                        "type": rng.choice(["A", "B", "C", "D"]),
                        "cluster": rng.integers(1, 17),
                    }
                )

    df = pd.DataFrame(rows)
    print(f"Synthetic data generated: {len(df):,} rows")
    return df


# ---------------------------------------------------------------------------
# 2. LOAD INTO SQLITE
# ---------------------------------------------------------------------------
def load_to_sqlite(df, db_path=DB_PATH, table_name="sales"):
    print(f"Loading data into SQLite ({db_path})...")
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_date ON {table_name}(date)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_store ON {table_name}(store_nbr)")
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# 3. SQL ANALYTICS
# ---------------------------------------------------------------------------
def run_sql_analytics(conn):
    print("\n--- SQL Analytics ---")

    queries = {
        "Total sales by store (top 10)": """
            SELECT store_nbr, ROUND(SUM(sales), 2) AS total_sales
            FROM sales
            GROUP BY store_nbr
            ORDER BY total_sales DESC
            LIMIT 10
        """,
        "Top product families by sales": """
            SELECT family, ROUND(SUM(sales), 2) AS total_sales
            FROM sales
            GROUP BY family
            ORDER BY total_sales DESC
        """,
        "Monthly sales trend": """
            SELECT strftime('%Y-%m', date) AS month,
                   ROUND(SUM(sales), 2) AS total_sales
            FROM sales
            GROUP BY month
            ORDER BY month
        """,
        "Promotion impact (avg sales)": """
            SELECT onpromotion, ROUND(AVG(sales), 2) AS avg_sales
            FROM sales
            GROUP BY onpromotion
        """,
        "Store ranking using window function": """
            SELECT store_nbr,
                   ROUND(SUM(sales), 2) AS total_sales,
                   RANK() OVER (ORDER BY SUM(sales) DESC) AS sales_rank
            FROM sales
            GROUP BY store_nbr
        """,
    }

    results = {}
    for name, query in queries.items():
        result = pd.read_sql_query(query, conn)
        results[name] = result
        print(f"\n{name}:")
        print(result.head(10).to_string(index=False))
        # save to csv
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        result.to_csv(os.path.join(PLOTS_DIR, f"{fname}.csv"), index=False)

    return results


# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def engineer_features(conn):
    print("\n--- Feature Engineering ---")
    df = pd.read_sql_query("SELECT * FROM sales", conn, parse_dates=["date"])

    # aggregate to daily total sales per store+family (in case of dupes)
    df = (
        df.groupby(["date", "store_nbr", "family"], as_index=False)
        .agg({"sales": "sum", "onpromotion": "max"})
    )

    df = df.sort_values(["store_nbr", "family", "date"])

    # date-based features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # lag features (per store+family series)
    grp = df.groupby(["store_nbr", "family"])["sales"]
    df["lag_1"] = grp.shift(1)
    df["lag_7"] = grp.shift(7)
    df["rolling_mean_7"] = grp.transform(lambda x: x.shift(1).rolling(7).mean())
    df["rolling_mean_30"] = grp.transform(lambda x: x.shift(1).rolling(30).mean())

    # encode categoricals
    df["family_code"] = df["family"].astype("category").cat.codes

    # drop rows with NaNs created by lag/rolling
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    after = len(df)
    print(f"Dropped {before - after:,} rows with missing lag/rolling values "
          f"({after:,} rows remain)")

    return df


# ---------------------------------------------------------------------------
# 5. TRAIN / EVALUATE MODELS
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "store_nbr",
    "family_code",
    "onpromotion",
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_30",
]
TARGET_COL = "sales"


def train_models(df):
    print("\n--- Model Training ---")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # time-based split: last 20% of dates = test set
    cutoff = df["date"].quantile(0.8)
    train_mask = df["date"] <= cutoff
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")

    results = {}

    # --- Random Forest ---
    rf = RandomForestRegressor(
        n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    results["Random Forest"] = evaluate(y_test, rf_preds, "Random Forest")

    # --- XGBoost ---
    if XGB_AVAILABLE:
        xgb = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        xgb.fit(X_train, y_train)
        xgb_preds = xgb.predict(X_test)
        results["XGBoost"] = evaluate(y_test, xgb_preds, "XGBoost")
    else:
        xgb, xgb_preds = None, None
        print("Skipping XGBoost (not installed)")

    return {
        "models": {"rf": rf, "xgb": xgb},
        "X_test": X_test,
        "y_test": y_test,
        "predictions": {"Random Forest": rf_preds, "XGBoost": xgb_preds},
        "metrics": results,
    }


def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{name}: MAE = {mae:.2f} | RMSE = {rmse:.2f}")
    return {"MAE": mae, "RMSE": rmse}


# ---------------------------------------------------------------------------
# 6. PLOTS
# ---------------------------------------------------------------------------
def make_plots(df, train_output):
    print("\n--- Generating Plots ---")
    y_test = train_output["y_test"].values
    preds = train_output["predictions"]

    # 1. Actual vs Predicted (XGBoost preferred, else RF)
    model_name = "XGBoost" if preds.get("XGBoost") is not None else "Random Forest"
    y_pred = preds[model_name]

    plt.figure(figsize=(10, 5))
    plt.plot(y_test[:200], label="Actual", linewidth=1.5)
    plt.plot(y_pred[:200], label=f"Predicted ({model_name})", linewidth=1.5, alpha=0.8)
    plt.title(f"Actual vs Predicted Sales ({model_name}) - First 200 Test Points")
    plt.xlabel("Time index")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"), dpi=120)
    plt.close()

    # 2. Residuals
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 4))
    plt.scatter(range(len(residuals[:300])), residuals[:300], alpha=0.5, s=10)
    plt.axhline(0, color="red", linestyle="--")
    plt.title(f"Residuals ({model_name}) - First 300 Test Points")
    plt.xlabel("Time index")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "residuals.png"), dpi=120)
    plt.close()

    # 3. Feature importance
    model = train_output["models"]["xgb"] or train_output["models"]["rf"]
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=True)

    plt.figure(figsize=(8, 6))
    importances.plot(kind="barh")
    plt.title(f"Feature Importance ({model_name})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=120)
    plt.close()

    # 4. Monthly sales trend
    monthly = df.groupby(df["date"].dt.to_period("M"))["sales"].sum()
    plt.figure(figsize=(10, 4))
    monthly.plot(kind="line", marker="o")
    plt.title("Monthly Total Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Total Sales")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "monthly_trend.png"), dpi=120)
    plt.close()

    print(f"Plots saved to ./{PLOTS_DIR}/")


# ---------------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------------
def main():
    df_raw = load_raw_data()

    conn = load_to_sqlite(df_raw)
    run_sql_analytics(conn)

    df_features = engineer_features(conn)
    conn.close()

    train_output = train_models(df_features)
    make_plots(df_features, train_output)

    print("\n--- Summary ---")
    for model_name, metrics in train_output["metrics"].items():
        print(f"{model_name}: MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}")

    print("\nPipeline complete.")
    print(f"  - SQLite DB: {DB_PATH}")
    print(f"  - Plots/CSVs: ./{PLOTS_DIR}/")


if __name__ == "__main__":
    main()
