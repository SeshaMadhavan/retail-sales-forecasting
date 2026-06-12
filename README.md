# Retail Sales Forecasting Pipeline

End-to-end data engineering + ML pipeline that ingests retail sales data into
SQLite, runs SQL analytics, engineers time-series features, and trains
XGBoost/Random Forest models to forecast daily sales.

## Business problem

Retailers need to forecast demand at the store-product level to optimize
inventory, staffing, and promotions. This pipeline demonstrates an
end-to-end solution: raw data -> database -> analytics -> ML forecast.

## Pipeline stages

1. **Ingest** — load raw sales data (Kaggle "Store Sales" dataset, or
   synthetic data if unavailable)
2. **Store** — load into SQLite with indexes on date and store
3. **Analyze** — run SQL queries: top stores, top product families,
   monthly trends, promotion impact, store ranking via window functions
4. **Feature engineer** — lag features (1-day, 7-day), rolling 7/30-day
   averages, calendar features
5. **Model** — train Random Forest and XGBoost, evaluate with MAE/RMSE
   on a time-based train/test split
6. **Visualize** — actual vs predicted, residuals, feature importance,
   monthly trend plots

## How to run

```bash
pip install -r requirements.txt

# Optional: place Kaggle dataset in ./data/train.csv and ./data/stores.csv
# Download from: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
# If not provided, the script auto-generates a realistic synthetic dataset.

python sales_forecasting_pipeline.py
```

## Output

- `retail_sales.db` — SQLite database with the sales table
- `plots/` — analytics CSVs and evaluation plots (PNG)

## Results (synthetic dataset baseline)

| Model         | MAE  | RMSE |
|---------------|------|------|
| Random Forest | ~XX  | ~XX  |
| XGBoost       | ~XX  | ~XX  |

*(Run the script to populate with your actual numbers — use these in your
resume bullets.)*

## Tech stack

Python, Pandas, NumPy, SQLite, Scikit-learn, XGBoost, Matplotlib
