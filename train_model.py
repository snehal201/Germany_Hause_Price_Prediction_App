import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import json
import os

# Ensure model directory exists
if not os.path.exists('model'):
    os.makedirs('model')


def train():
    print("1. Loading data...")
    try:
        # Load dataset with original encoding
        df = pd.read_csv("data/immo_data.csv", encoding='latin1')
    except FileNotFoundError:
        print("Error: 'data/immo_data.csv' not found.")
        return

    # --- Preprocessing ---
    print("2. Preprocessing data...")

    if 'regio1' in df.columns:
        df = df.rename(columns={'regio1': 'state'})
    elif 'state' not in df.columns:
        print("Error: Dataset missing 'regio1' or 'state' column.")
        return

    # Two state names arrive double-encoded (e.g. "Baden_WÃ¼rttemberg"), so the
    # app's "Baden_Wuerttemberg" / "Thueringen" never matched them. Use ASCII names.
    df['state'] = df['state'].astype(str)
    df.loc[df['state'].str.startswith('Baden_W'), 'state'] = 'Baden_Wuerttemberg'
    df.loc[df['state'].str.startswith('Th') & df['state'].str.endswith('ringen'), 'state'] = 'Thueringen'

    df = df.drop_duplicates()
    df = df[df["livingSpace"] != 0]

    df['totalRent'] = pd.to_numeric(df['totalRent'], errors='coerce')
    df['baseRent'] = pd.to_numeric(df['baseRent'], errors='coerce')

    df = df[df['totalRent'] > df['baseRent']]
    df = df.dropna(subset=['totalRent', 'livingSpace', 'noRooms', 'yearConstructed'])

    # Remove impossible listings (typos such as a 15.7 million EUR rent or a
    # 66,100 m2 flat). A handful of these dominate squared error and pushed the
    # test R^2 to ~0. Bounds match the inputs api/predict.py accepts.
    before = len(df)
    df = df[
        df['totalRent'].between(100, 10_000)
        & df['livingSpace'].between(10, 500)
        & df['noRooms'].between(1, 10)
        & df['yearConstructed'].between(1800, 2021)
    ]
    rent_per_m2 = df['totalRent'] / df['livingSpace']
    df = df[rent_per_m2.between(2, 60)]
    print(f"   Removed {before - len(df):,} implausible listings, kept {len(df):,}")

    # Standardize boolean columns for scikit-learn
    bool_cols = ['balcony', 'newlyConst']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)

    feature_cols = ['livingSpace', 'noRooms', 'heatingType', 'balcony', 'newlyConst', 'yearConstructed', 'state']
    target_col = 'totalRent'

    X = df[feature_cols]
    y = df[target_col]

    # --- Pipeline ---
    print("3. Building Model Pipeline...")

    numeric_features = ['livingSpace', 'noRooms', 'yearConstructed']
    numeric_transformer = SimpleImputer(strategy='median')

    categorical_features = ['heatingType', 'state']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    boolean_features = ['balcony', 'newlyConst']
    boolean_transformer = SimpleImputer(strategy='most_frequent')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('bool', boolean_transformer, boolean_features)
        ])

    # OPTIMIZATION: Pruning parameters added to reduce model size below 40MB
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=50,
            max_depth=12,          # Critical for reducing node count and file size
            min_samples_leaf=5,    # Prevents over-complex tree structures
            random_state=42,
            n_jobs=-1
        ))
    ])

    # --- Train and Save ---
    print("4. Training Model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    mae = float(np.mean(np.abs(model.predict(X_test) - y_test)))
    print(f"   Model R^2 Score: {score:.2f}")
    print(f"   Mean absolute error: {mae:.0f} EUR")

    # OPTIMIZATION: Use compress=3 to shrink the .pkl file
    # This is essential for meeting Streamlit deployment size limits
    joblib.dump(model, 'model/housing_model.pkl', compress=3)

    # SAVE ACCURACY SCORE
    with open('model/metrics.json', 'w') as f:
        json.dump({"r2_score": score, "mae_eur": mae,
                   "n_train": len(X_train), "n_test": len(X_test)}, f)

    print("5. Success! Optimized model and metrics saved.")


if __name__ == "__main__":
    train()