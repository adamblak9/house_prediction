# 🏡 Melbourne Home Value Explorer

A customer-facing Streamlit app that turns `Melbourne_project_last_step.ipynb` into an
interactive property-valuation experience.

- **Click the map** (or pick a suburb) to pin a location.
- Choose the **property type**, bedrooms, bathrooms, car spaces, land / building area
  and year built.
- Press **Estimate my property** to get an instant price, a calibrated range, a
  local-sales histogram and a suburb benchmark.
- Explore market insights, model performance and a plain-English explanation of the
  pipeline.

The app loads the exact preprocessing and Random Forest recipe from the notebook:
`GroupImputer` → `OutlierCapper` → date features → `ColumnTransformer`
(`StandardScaler`, `OneHotEncoder`, target-encoded `Suburb` / `SellerG`) →
200-tree `RandomForestRegressor` on `log(Price)`.

---

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can double-click **`run_app.bat`** instead.

The trained artifacts are already included in `artifacts/`, so the app starts
immediately. If you change the data or want to reproduce training:

```bash
python train_model.py
```

Training takes about a minute and rewrites everything in `artifacts/`.

---

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | The Streamlit UI (map, inputs, results, insights). |
| `melbourne_model.py` | Shared preprocessing classes + the end-to-end model pipeline. |
| `train_model.py` | Reproduces the notebook cleaning/split, trains the model, exports app data. |
| `artifacts/model.joblib` | Full pipeline: imputers, capper, encoder, forest. |
| `artifacts/suburbs.csv` | 338 suburb profiles used by the map and autofill. |
| `artifacts/suburb_type_stats.csv` | Median price by suburb + property type. |
| `artifacts/suburb_sales.csv` | Individual sales for the comparison charts. |
| `artifacts/test_predictions.csv` | Hold-out predictions for the performance tab. |
| `artifacts/metadata.json` | Metrics, market dates, options. |
| `.streamlit/config.toml` | Purple theme matching the app design. |

---

## Model card

| Metric | Value |
| --- | --- |
| Model | Random Forest, 200 trees (`max_depth=30`, `min_samples_leaf=2`, `max_features=0.3`) |
| Training rows | 21,793 |
| Hold-out rows | 5,449 |
| R² (hold-out) | 0.810 |
| MAE | about $156k |
| MAPE | 14.0% |
| Baseline MAPE | 42.4% (predict the train median) |
| Market data | 2016-01-28 → 2018-03-17 |

The app's price range is calibrated from the 10th–90th percentile of hold-out
relative errors, so "80% error band" means roughly 8 in 10 unseen sales fall inside it.

> **Disclaimer:** this is a data-science demo, not a professional valuation. It was
> trained on 2016–2017 auction records and knows nothing about renovations, views,
> school catchments or the current market.
