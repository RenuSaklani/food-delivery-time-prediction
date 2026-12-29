# Food Delivery Time Prediction 🛵⏱️
**Portfolio project · Synthetic data (disclosed) · Python / pandas / scikit-learn**

## Problem
Customers abandon orders when ETAs are wrong. Predict delivery time (minutes) from distance, weather, traffic, order hour/peak, restaurant prep time, riders available and weekend — so an app can show an honest ETA and operations can staff peak hours.

## Data disclosure
`data/synthetic_food_delivery.csv` — **3,000 fully synthetic orders generated in the script (seed 42). No Swiggy/Zomato or any real company data.** The generating formula is visible in `predict_delivery_time.py` — that transparency is the point: I can explain every assumption.

## Step-by-step (interview-ready)
1. **Generate/load data** with realistic distributions: distance (gamma), hour 8–23, weather Clear/Rain/Fog, traffic Low/Medium/High, prep time, riders, weekend, peak-hour flag (12–14, 19–22).
2. **EDA:** `describe()`, group means (High traffic 43.5 min vs Low 32.9; Rain 41.4 vs Clear 34.9), correlations (distance 0.74 — strongest driver).
3. **Features/target:** X = 8 features, y = delivery_time_min. Categorical weather/traffic → One-Hot Encoding inside a `ColumnTransformer` so preprocessing is fitted only on train data (no leakage).
4. **Split:** 80/20 train/test, `random_state=42` for reproducibility.
5. **Models:** Linear Regression (interpretable baseline) vs Random Forest (non-linear, 300 trees), each in a sklearn `Pipeline`.
6. **Evaluate:** MAE (avg minutes wrong), RMSE (penalises big misses), R² (variance explained).
7. **Interpret:** Random Forest feature importance; actual-vs-predicted chart; example prediction.

## Results (actually running the script)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** | **3.36 min** | **4.27** | **0.867** |
| Random Forest | 3.75 min | 4.66 | 0.842 |

Linear wins because the synthetic relationship is mostly additive/linear — an honest, explainable result, not a failure of Random Forest. Top drivers: distance (~59% importance), prep time, peak hour, traffic.
Example: 5 km + rain + high traffic + peak + 15 min prep → **55.9 min predicted**.

![Actual vs Predicted](outputs/actual_vs_predicted.png)
![Feature importance](outputs/feature_importance.png)
![Time by traffic](outputs/time_by_traffic.png)

## Limitations / next steps
Synthetic data → metrics won't transfer to production. Real version needs GPS distance, restaurant load, rider assignment delay, cross-validation, hyperparameter tuning, and monitoring drift. Never claim this as industry experience — it is a learning/portfolio project.

## Run
```bash
pip install -r requirements.txt
python predict_delivery_time.py
```
Outputs: `outputs/model_metrics.csv`, `feature_importance.csv`, 3 charts.
