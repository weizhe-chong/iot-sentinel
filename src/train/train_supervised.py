from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.util_data_cleaning import (
    get_numerical_cols,
    get_imputer,
    get_preprocessor
)

# Load processed dataset
PROCESSED_DIR = Path().resolve() / 'data' / 'processed'
df = pd.read_csv(PROCESSED_DIR / 'benign_processed.csv')

# Clean dataset and retrieve features and target
X = df.drop(columns='device_mac')
y = df.device_mac

# # Ablation - drop all IP/MAC-derived features
# Drops every column derived from src_ip/dst_ip/mac and retrains, to
# test if the model depends on device identity rather than behaviour.
print('\nAblation test: dropping IP/MAC-derived features')

suspect_cols = [
    col for col in X.columns
    if 'src_ip' in col or 'dst_ip' in col or 'mac' in col.lower()
]
print('Dropping columns:', suspect_cols)

X = X.drop(columns=suspect_cols)

# Create training and testing + application sets (70/30)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Split 30% equally into testing and application sets (15/15)
X_test, X_app, y_test, y_app = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

# Get preprocessing transformers
numerical_cols = get_numerical_cols(X_train)
imputer = get_imputer(numerical_cols)
preprocessor = get_preprocessor(imputer)

# Create random forest pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        random_state=42
    ))
])

# Train the rf model on training set
model.fit(X_train, y_train)
joblib.dump(model, 'models/random_forest.pkl')

## Save testing data with parquet
# Testing data
X_test.to_parquet(PROCESSED_DIR / 'x_test.parquet', index=False)
y_test.to_frame('device_mac').to_parquet(PROCESSED_DIR / 'y_test.parquet', index=False)
# Application data
X_app.to_parquet(PROCESSED_DIR / 'x_app.parquet', index=False)
y_app.to_frame('device_mac').to_parquet(PROCESSED_DIR / 'y_app.parquet', index=False)
