import pandas as pd

import numpy as np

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
df_benign = pd.read_csv("data/filtered_benign_devices.csv")
df_attack = pd.read_csv("data/filtered_attack_devices.csv")

print(df_benign.shape)
print(df_benign['device_mac'].value_counts())


# Clean dataset and retrieve
x, y = clean(df_benign)
x_attack, y_attack = clean(df_attack)

# Divide the dataset based on the device
def get_device(device_name: str):
    """
    Get rows where the device is device_name. 
    """
    return x.loc[df_benign.device_mac == device_name]

def get_attack_device(device_name: str):
    """
    Get rows where the device is device_name. 
    """
    return x_attack.loc[df_attack.device_mac == device_name]

x_lightbulb = get_device('LIFX Lightbulb')
x_camera = get_device('TP-Link Tapo Camera')
x_plug = get_device('Amazon Plug')

x_attack_lightbulb = get_attack_device('LIFX Lightbulb')
x_attack_camera = get_attack_device('TP-Link Tapo Camera')
x_attack_plug = get_attack_device('Amazon Plug')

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
def get_model(x_train: pd.DataFrame, contamination="auto"):
    """
    Get the isolation forest model to be used for fitting and predicting.
    """
    numerical_cols = get_numerical_cols(x_train)
    imputer = get_imputer(numerical_cols)
    preprocessor = get_preprocessor(imputer)

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('isolation_forest', IsolationForest(
            random_state=42, n_estimators=200, 
            max_samples=512, contamination=contamination
        ))
    ])

    return model

model_lightbulb = get_model(x_train_lightbulb, contamination=0.1)
model_camera = get_model(x_train_camera)
model_plug = get_model(x_train_plug, contamination=0.1)

# Train the forest model on the feature training set only
model_lightbulb.fit(x_train_lightbulb)
model_camera.fit(x_train_camera)
model_plug.fit(x_train_plug)

# Get predictions
predictions_lightbulb = model_lightbulb.predict(x_test_lightbulb)
predictions_camera = model_camera.predict(x_test_camera)
predictions_plug = model_plug.predict(x_test_plug)

# Predictions for attack data
predictions_attack_lightbulb = model_lightbulb.predict(x_attack_lightbulb)
predictions_attack_camera = model_camera.predict(x_attack_camera)
predictions_attack_plug = model_plug.predict(x_attack_plug)

# Count number of normal and anomalous predictions
def get_pred_counts(predictions):
    """
    See the number of predicted normals and anomalies.
    """
    return pd.Series(predictions).value_counts()

def false_positive_rate(predictions):
    """
    Obtain the number of false positives as a proportion of 
    the number of true positives.
    """
    predictions = list(predictions)
    return f'False Positive Rate: {round(predictions.count(-1) / len(predictions) * 100,2)}%'

def true_positive_rate(predictions):
    """
    Obtain the number of true positives as a proportion of 
    the number of true positives.
    """
    predictions = list(predictions)
    return f'True Positive Rate: {round(predictions.count(-1) / len(predictions) * 100,2)}%'


# Results for the benign test set (FPR)
print('Results for the benign test set (FPR):')
print('\nLightbulb:')
print(get_pred_counts(predictions_lightbulb))
print(false_positive_rate(predictions_lightbulb))
print('\nCamera:')
print(get_pred_counts(predictions_camera))
print(false_positive_rate(predictions_camera))
print('\nSmart Plug:')
print(get_pred_counts(predictions_plug))
print(false_positive_rate(predictions_plug))

# Results for the attack test set (TPR)
print('\n\nResults for the attack test set (TPR):')
print('\nLightbulb:')
print(get_pred_counts(predictions_attack_lightbulb))
print(true_positive_rate(predictions_attack_lightbulb))
print('\nCamera:')
print(get_pred_counts(predictions_attack_camera))
print(true_positive_rate(predictions_attack_camera))
print('\nSmart Plug:')
print(get_pred_counts(predictions_attack_plug))
print(true_positive_rate(predictions_attack_plug))

# The number of false positives is quite high (1 in 8 Camera streams)
# are being flagged as malicious wrongly.


def contamination_test(x_train, x_test_benign, x_test_attack, contamination_values):
    """
    Test different contamination levels to see how it affects the false positive rate.
    Contamination defaults to "auto" unless explicitly set on the IsolationForest before .fit() is invoked.
    """
    results = []
    for level in contamination_values:
        model = get_model(x_train)
        model.set_params(isolation_forest__contamination=level)
        model.fit(x_train)
        
        # Benign test predictions (FPR)
        preds_benign = model.predict(x_test_benign)
        fp_count = (preds_benign == -1).sum()
        fpr = round(fp_count / len(preds_benign) * 100, 2)
        
        # Attack test predictions (TPR)
        preds_attack = model.predict(x_test_attack)
        tp_count = (preds_attack == -1).sum()
        tpr = round(tp_count / len(preds_attack) * 100, 2)

        results.append({
            "contamination": level,
            "fpr": fpr,
            "tpr": tpr,
            })
    return results

# Testing out different contamination levels to achieve lower FPR (By )
contamination_values = [0.01, 0.02, 0.05, 0.075, 0.1, 0.2, 0.35] # These values are percentages.

# Upon inspection, lightbulb's isolation forest model was modified to have a contamination value of 0.1 to achieve greater TPR (77.03% -> 87.47%), despite a slight FPR increase (7.14% -> 9.74).
print('\nLightbulb Contamination Test:')
for result in contamination_test(x_train_lightbulb, x_test_lightbulb, x_attack_lightbulb, contamination_values):
        print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")

# Increasing the contamination value for the camera's isolation forest increases FPR drastically while slightly increasing TPR. Thus, feature selection process will be done again to select features that exhibit distinct patterns between benign and attack dataset.
print('\nCamera Contamination Test:')
for result in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values):
    print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")
    
# Contamination value for smart plug's isolation forest model was modified to have a contamination value of 0.1 to achieve greater TPR (91.83% -> 92.72%), despite a slight FPR increase (7.54% -> 8.73%).
print('\nSmart Plug Contamination Test:')
for result in contamination_test(x_train_plug, x_test_plug, x_attack_plug, contamination_values):
    print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")
