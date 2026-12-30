from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import cross_val_score

# Load RF model
model = joblib.load('models/random_forest.pkl')

# Load test data
PROCESSED_DIR = Path().resolve() / 'data' / 'processed'
X_test = pd.read_parquet(PROCESSED_DIR / 'x_test.parquet')
y_test = pd.read_parquet(PROCESSED_DIR / 'y_test.parquet').device_mac

# Main model evaluation
y_pred = model.predict(X_test)

print('\nAccuracy:')
print(accuracy_score(y_test, y_pred))

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

print('\nConfusion Matrix:')
print(sorted(y_test.unique()))
print(confusion_matrix(y_test, y_pred))

## Random Forest Feature Importance
# Get all feature names
feature_names = (model.named_steps['preprocessor'].get_feature_names_out())

# Get the importance of all features (MDI)
importances = (model.named_steps['classifier'].feature_importances_)

# Combine the feature names and importances in a series
feature_importance = (
    pd.Series(importances, index=feature_names)
    .sort_values(ascending=False)
)

print('\nFeature Importance:')
print('Top 20')
print(feature_importance.head(20))
print()
print('Importance of 0')
print(feature_importance[feature_importance == 0])
