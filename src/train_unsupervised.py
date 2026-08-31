import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from scipy.stats import ks_2samp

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
def get_model(x_train: pd.DataFrame, numerical_cols: list = None, contamination="auto"):
    """
    Get the isolation forest model to be used for fitting and predicting.
    """
    if numerical_cols is None:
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


def contamination_test(x_train, x_test_benign, x_test_attack, contamination_values, numerical_cols=None):
    """
    Test different contamination levels to see how it affects the false positive rate.
    Contamination defaults to "auto" unless explicitly set on the IsolationForest before .fit() is invoked.
    """
    results = []
    for level in contamination_values:
        model = get_model(x_train, numerical_cols=numerical_cols)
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


# Testing out different contamination levels to achieve lower FPR
contamination_values = [0.01, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35] # These values are percentages.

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

def compare_values(x_benign: pd.DataFrame, x_attack: pd.DataFrame, numerical_cols: list):
    """
    Compare the values of the benign and attack datasets using the Kolmogorov-Smirnov test.
    """
    results = []
    
    for col in numerical_cols:
        # Drop columns with empty values
        benign_values = x_benign[col].dropna()
        attack_values = x_attack[col].dropna()

        if len(benign_values) == 0 or len(attack_values) == 0:
            continue  # Skip this column if either dataset has no values
        
        # Perform the Kolmogorov-Smirnov test
        ks_stat, p_value = ks_2samp(benign_values, attack_values)
        
        # Calculate the standardized mean difference
        pooled_std = np.sqrt((benign_values.var() + attack_values.var()) / 2)
        mean_diff = abs(benign_values.mean() - attack_values.mean())
        standardized_diff = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results.append({
            "feature": col,
            "ks_stat": round(ks_stat, 4),
            "p_value": round(p_value, 6),
            "standardized_mean_diff": round(standardized_diff, 4),
            "benign_mean": round(benign_values.mean(), 4),
            "attack_mean": round(attack_values.mean(), 4)
        })
    
    df_results = pd.DataFrame(results)
    return df_results.sort_values(by="ks_stat", ascending=False).reset_index(drop=True)


numerical_cols_camera = get_numerical_cols(x_train_camera)

comparison_camera_result = compare_values(x_train_camera, x_attack_camera, numerical_cols_camera)
print(comparison_camera_result.to_string(index=False))

# FEATURE SELECTION
# Select features with a ks_stat greater than the provided threshold (e.g., 0.1) to create a new dataset for the camera device.
def select_features(comparison_df, ks_threshold):
    """
    Select features with a ks_stat greater than the provided threshold to create a new dataset.
    """
    selected_features = comparison_df[comparison_df['ks_stat'] > ks_threshold]['feature'].tolist()
    return selected_features

# Cutoff value 0.2
selected_features_02 = select_features(comparison_camera_result, 0.2)
print(f"Length of selected features with ks_stat > 0.2: {len(selected_features_02)}")

# Cutoff value 0.3 (stricter)
selected_features_03 = select_features(comparison_camera_result, 0.3)
print(f"Length of selected features with ks_stat > 0.3: {len(selected_features_03)}")

# Cutoff value 0.35 (even stricter)
selected_features_035 = select_features(comparison_camera_result, 0.35)
print(f"Length of selected features with ks_stat > 0.35: {len(selected_features_035)}")

# TESTER - HIGHER KS_STAT CUTOFF
# Cutoff value 0.38
selected_features_038 = select_features(comparison_camera_result, 0.38)
print(f"Length of selected features with ks_stat > 0.38: {len(selected_features_038)}")

# Cutoff value 0.4
selected_features_04 = select_features(comparison_camera_result, 0.4)
print(f"Length of selected features with ks_stat > 0.4: {len(selected_features_04)} and Filtered features: {selected_features_04}")

# Cutoff value 0.45
selected_features_045 = select_features(comparison_camera_result, 0.45)
print(f"Length of selected features with ks_stat > 0.45: {len(selected_features_045)}")

# Cutoff value 0.5
selected_features_05 = select_features(comparison_camera_result, 0.5)
print(f"Length of selected features with ks_stat > 0.5: {len(selected_features_05)}")

# Build both camera device models with the selected features and compare their performance on the attack dataset.
model_camera_02 = get_model(x_train_camera, numerical_cols=selected_features_02)
model_camera_02.fit(x_train_camera)

model_camera_03 = get_model(x_train_camera, numerical_cols=selected_features_03)
model_camera_03.fit(x_train_camera)

model_camera_035 = get_model(x_train_camera, numerical_cols=selected_features_035)
model_camera_035.fit(x_train_camera)

model_camera_038 = get_model(x_train_camera, numerical_cols=selected_features_038)
model_camera_038.fit(x_train_camera)

model_camera_04 = get_model(x_train_camera, numerical_cols=selected_features_04)
model_camera_04.fit(x_train_camera)

model_camera_045 = get_model(x_train_camera, numerical_cols=selected_features_045)
model_camera_045.fit(x_train_camera)

model_camera_05 = get_model(x_train_camera, numerical_cols=selected_features_05)
model_camera_05.fit(x_train_camera)

print("Camera Model with ks_stat > 0.2 (74 features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_02):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")

print("\nCamera Model with ks_stat > 0.3 (36 features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_03):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")

print("\nCamera Model with ks_stat > 0.35 (11 features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_035):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")
    
print("\nCamera Model with ks_stat > 0.38 (_ features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_038):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")
    
print("\nCamera Model with ks_stat > 0.4 (5 features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_04):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")
    
print("\nCamera Model with ks_stat > 0.45 (2 features):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_045):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")
    
print("\nCamera Model with ks_stat > 0.5 (1 feature):")
for r in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values, numerical_cols=selected_features_05):
    print(f"Contamination: {r['contamination']}, FPR: {r['fpr']}, TPR: {r['tpr']}")
    
# Currently the best model contain features with a ks_stat > 0.4 (5 features) and a contamination value of 0.1.
# FPR: 9.87% and TPR: 74.74%, however there is a possibility of overfitting.
# The 5 features listed: most_freq_spot, 13_ip_dst_count, src_ip_mac_60_mean, stream, q1_p