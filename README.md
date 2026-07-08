# House Price Predictor

A Streamlit web app that trains a regression model on `house_price.csv`
and predicts house prices from user input.

## Files
- `app.py` — Streamlit application (trains model + serves UI)
- `house_price.csv` — training dataset (Area, Bedrooms, Bathrooms, HouseAge, GarageSpaces, Price)
- `requirements.txt` — Python dependencies

## How it works
1. Loads `house_price.csv`.
2. Trains and compares three models: Linear Regression, Random Forest, and
   Gradient Boosting (80/20 train-test split).
3. Picks the model with the best R² on the test set, then refits it on the
   full dataset for the most accurate real-world predictions.
4. Lets the user enter Area, Bedrooms, Bathrooms, House Age, and Garage
   Spaces, and shows the predicted price.

On this dataset, **Linear Regression** performs best (R² ≈ 0.98), since
price scales in a fairly linear way with the features.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL Streamlit prints (usually http://localhost:8501).

## Deploy
Push this folder to a GitHub repo and deploy for free on
[Streamlit Community Cloud](https://streamlit.io/cloud) by pointing it at
`app.py`.
