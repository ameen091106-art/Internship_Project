import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

DATA_PATH = "house_price.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df.drop(columns=["Price"])
    y = df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    scores = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        scores[name] = {
            "R2": r2_score(y_test, preds),
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        }

    best_name = max(scores, key=lambda k: scores[k]["R2"])
    best_model = candidates[best_name]
    # Refit the winning model on the FULL dataset for the best real-world predictions
    best_model.fit(X, y)

    return best_model, best_name, scores, list(X.columns)


# ---------------- App layout ----------------

st.title("🏠 House Price Predictor")
st.write(
    "This app trains a regression model on historical house sales data and "
    "predicts the price of a house from the features you enter below."
)

df = load_data()
model, best_name, scores, feature_cols = train_models(df)

with st.expander("📊 Dataset preview & model performance", expanded=False):
    st.subheader("Sample of training data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Model comparison (on held-out test data)")
    scores_df = pd.DataFrame(scores).T
    scores_df = scores_df.rename(
        columns={"R2": "R² (higher is better)", "MAE": "MAE ($)", "RMSE": "RMSE ($)"}
    )
    st.dataframe(scores_df.style.format("{:.3f}"), use_container_width=True)
    st.success(f"Best model selected: **{best_name}**")

st.header("Enter house details")

col1, col2 = st.columns(2)
with col1:
    area = st.number_input(
        "Area (sq ft)",
        min_value=int(df["Area"].min()),
        max_value=int(df["Area"].max()) * 2,
        value=int(df["Area"].median()),
        step=50,
    )
    bedrooms = st.number_input(
        "Bedrooms", min_value=0, max_value=10, value=int(df["Bedrooms"].median()), step=1
    )
    bathrooms = st.number_input(
        "Bathrooms", min_value=0, max_value=10, value=int(df["Bathrooms"].median()), step=1
    )

with col2:
    house_age = st.number_input(
        "House Age (years)",
        min_value=0,
        max_value=100,
        value=int(df["HouseAge"].median()),
        step=1,
    )
    garage_spaces = st.number_input(
        "Garage Spaces", min_value=0, max_value=5, value=int(df["GarageSpaces"].median()), step=1
    )

if st.button("Predict Price", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [[area, bedrooms, bathrooms, house_age, garage_spaces]],
        columns=feature_cols,
    )
    prediction = model.predict(input_df)[0]
    prediction = max(prediction, 0)  # prices shouldn't be negative

    st.markdown("### Estimated Price")
    st.markdown(f"## 💰 ${prediction:,.2f}")

    st.caption(
        f"Prediction made using the {best_name} model, trained on {len(df)} historical records."
    )

st.divider()
st.caption(
    "Note: This is a demo model trained on a small sample dataset. "
    "Predictions are estimates and should not be used for real financial decisions."
)
