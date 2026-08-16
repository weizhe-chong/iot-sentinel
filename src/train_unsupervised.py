import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from data_cleaning import (
    clean,
    get_numerical_cols,
    get_imputer,
    get_preprocessor
)

# Load dataset
df = pd.read_csv("data/filtered_benign_devices.csv")

# Clean dataset and retrieve
x, y = clean(df)

# Divide the dataset based on the device
def get_device(device_name: str):
    """
    Get rows where the device is device_name. 
    """
    return x.loc[df.device_mac == device_name]

x_lightbulb = get_device('LIFX Lightbulb')
x_camera = get_device('TP-Link Tapo Camera')
x_plug = get_device('Amazon Plug')

# Get train/test split
def get_split(df_x: pd.DataFrame):
    """
    Get the training and test sets from only the features.
    An unsupervised model is used here thus there will be no targets.
    """
    x_train, x_test = train_test_split(
        df_x,
        test_size=0.2,
        random_state=42
    )
    return x_train, x_test

x_train_lightbulb, x_test_lightbulb = get_split(x_lightbulb)
x_train_camera, x_test_camera = get_split(x_camera)
x_train_plug, x_test_plug = get_split(x_plug)

# Preprocess and obtain the isolation forest
def get_model(x_train: pd.DataFrame):
    """
    Get the isolation forest model to be used for fitting and predicting.
    """
    numerical_cols = get_numerical_cols(x_train)
    imputer = get_imputer(numerical_cols)
    preprocessor = get_preprocessor(imputer)

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('isolation_forest', IsolationForest(
            random_state=42
        ))
    ])

    return model

model_lightbulb = get_model(x_train_lightbulb)
model_camera = get_model(x_train_camera)
model_plug = get_model(x_train_plug)

# Train the iforest model on the feature training set only
model_lightbulb.fit(x_train_lightbulb)
model_camera.fit(x_train_camera)
model_plug.fit(x_train_plug)

# Get predictions
predictions_lightbulb = model_lightbulb.predict(x_test_lightbulb)
predictions_camera = model_camera.predict(x_test_camera)
predictions_plug = model_plug.predict(x_test_plug)

# Count number of normal and anomalous predictions
def get_pred_counts(predictions):
    """
    See the number of predicted normals and anomalies.
    """
    return pd.Series(predictions).value_counts()

def false_postive_rate(predictions):
    """
    Obtain the number of false positives as a proportion of 
    the number of true postives.
    """
    predictions = list(predictions)
    return f'False Positive Rate: {round(predictions.count(-1) / len(predictions) * 100,2)}%'

print('\nLightbulb:')
print(get_pred_counts(predictions_lightbulb))
print(false_postive_rate(predictions_lightbulb))
print('\nCamera:')
print(get_pred_counts(predictions_camera))
print(false_postive_rate(predictions_camera))
print('\nSmart Plug:')
print(get_pred_counts(predictions_plug))
print(false_postive_rate(predictions_plug))

# The number of false positives is quite high (1 in 8 Camera streams)
# are being flagged as malicious wrongly.
