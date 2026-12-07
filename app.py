'import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Laptop Price Prediction", page_icon="💻")
st.title("💻 Laptop Price Prediction")
st.subheader("K-Nearest Neighbors (KNN) Regression")
st.write("Estimate a laptop's price using its hardware specifications.")

DATA_PATH = Path(__file__).parent / "Laptop_Cleaned.csv"
FEATURES = ["Processor_Speed", "RAM_Size", "Storage_Capacity", "Screen_Size", "Weight"]
TARGET = "Price"


@st.cache_data
def load_dataset(path, modified_time):
    data = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data = data[required].copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[TARGET])
    return data


@st.cache_resource
def train_models(path, modified_time):
    data = load_dataset(path, modified_time)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    metric_options = {
        "Minkowski (p=2)": {"metric": "minkowski", "p": 2},
        "Manhattan": {"metric": "manhattan"},
        "Chebyshev": {"metric": "chebyshev"}
    }

    models = {}
    metric_rows = []

    for name, settings in metric_options.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=5, **settings))
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mse = mean_squared_error(y_test, predictions)
        models[name] = pipeline
        metric_rows.append({
            "Distance Metric": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2 Score": r2_score(y_test, predictions)
        })

    return data, models, pd.DataFrame(metric_rows)


if not DATA_PATH.exists():
    st.error("Laptop_Cleaned.csv was not found. Put it in the same folder as app.py.")
    st.stop()

try:
    data, models, results = train_models(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Could not train the models: {error}")
    st.stop()

st.markdown("### Distance metric performance")
st.caption("All metrics use the same 80:20 train-test split.")
st.dataframe(results.round(4), use_container_width=True)

best_metric = results.loc[results["MAE"].idxmin(), "Distance Metric"]
st.info(f"Lowest MAE on this test split: {best_metric}")

metric_choice = st.selectbox("Select distance metric", list(models.keys()))

st.markdown("### Enter laptop specifications")
values = {}
for feature in FEATURES:
    low = float(data[feature].min())
    high = float(data[feature].max())
    default = float(data[feature].median())
    if low == high:
        values[feature] = st.number_input(feature, value=default, format="%.3f")
    else:
        values[feature] = st.number_input(
            feature, min_value=low, max_value=high, value=default, format="%.3f"
        )

if st.button("Predict Laptop Price", type="primary"):
    new_laptop = pd.DataFrame([values], columns=FEATURES)
    prediction = models[metric_choice].predict(new_laptop)[0]
    st.success(f"Estimated Laptop Price: {prediction:,.2f}")
    st.write("Selected distance metric:", metric_choice)
    st.dataframe(new_laptop, use_container_width=True)

st.caption("The predicted price is an estimate based on the supplied dataset.")
