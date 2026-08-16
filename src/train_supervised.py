import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from data_cleaning import (
    clean,
    get_numerical_cols,
    get_imputer,
    get_preprocessor
)

# Load dataset
df = pd.read_csv('data/filtered_benign_devices.csv')

# Clean dataset and retrieve features and target
x, y = clean(df)

# Used to check for any imbalances
# print(pd.crosstab(df.highest_layer, df.device_mac))
# print()
# print(pd.crosstab(df.handshake_version, df.device_mac))
# print()
# print(pd.crosstab(df.source_file, df.device_mac))
# print()
# print(df.device_mac.value_counts())
# print()

# Create training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get preprocessing transformer
numerical_cols = get_numerical_cols(x_train)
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
model.fit(x_train, y_train)

# Make predictions
y_pred = model.predict(x_test)

# Utilise metrics to evaluate the model
print('\nAccuracy:')
print(accuracy_score(y_test, y_pred))

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

print('\nConfusion Matrix:')
print(sorted(y_test.unique()))
print(confusion_matrix(y_test, y_pred))

# The accuracy is 100%, which is very odd. After checking with AI, 
# the next step would be to use random forest feature importance
# to see if any feature is having a high importance but is not network behaviour
feature_names = ( # Get all feature names
    model.named_steps['preprocessor'].get_feature_names_out()
)

importances = ( # Get the importance of all features
    model.named_steps['classifier'].feature_importances_
)

feature_importance = ( # Combine the feature names and importances in a series
    pd.Series(importances, index=feature_names)
    .sort_values(ascending=False)
)

print('\nFeature Importance:')
print('Top 20')
print(feature_importance.head(20))
print()
print('Importance of 0')
print(feature_importance[feature_importance == 0])
