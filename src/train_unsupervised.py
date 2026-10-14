import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
import joblib
import os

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
x_attack_plug = get_attack_device('Amazon Plug')

x_attack_camera = get_attack_device('TP-Link Tapo Camera')
# ---------------------------------------------------------
# Split attack data into:
#
# 1. Attack-selection: used ONLY for feature selection
# 2. Attack-validation: used ONLY for contamination tuning
# 3. Attack-test: used ONLY for final evaluation
# ---------------------------------------------------------

# =========================================================
# DATASET-LEVEL ATTACK SPLIT
# =========================================================
#
# IMPORTANT:
# We split by source_file rather than individual rows.
# This prevents rows from the same attack dataset appearing
# in both feature-selection and final testing.
#
# 25 attack datasets:
# 4 datasets -> feature selection
# 3 datasets -> contamination tuning / validation
# 18 datasets -> final testing
# =========================================================

def split_attack_by_dataset(df_attack, x_attack, device_name):
    """
    Split attack traffic by complete source datasets.

    No individual source_file is allowed to appear in more
    than one split.
    """

    # Get rows belonging to the selected device
    device_mask = df_attack["device_mac"] == device_name

    df_device = df_attack.loc[device_mask].copy()
    x_device = x_attack.loc[device_mask].copy()

    # Check that source_file exists
    if "source_file" not in df_device.columns:
        raise ValueError(
            "source_file column not found in filtered_attack_devices.csv. "
            "Dataset-level splitting requires source_file."
        )

    # Get unique attack datasets
    source_files = sorted(
        df_device["source_file"].astype(str).unique()
    )

    print("\n========================================")
    print(f"{device_name} ATTACK DATASET SPLIT")
    print("========================================")

    print(f"Total attack datasets: {len(source_files)}")

    for i, source in enumerate(source_files, start=1):
        print(f"{i:2}. {source}")

    if len(source_files) < 3:
        raise ValueError(
            "Not enough attack datasets for selection, validation and testing."
        )

    # Shuffle DATASET NAMES, not rows
    rng = np.random.default_rng(42)
    shuffled = source_files.copy()
    rng.shuffle(shuffled)

    # For 25 datasets:
    # 4 selection
    # 3 validation
    # 18 final test
    n_selection = 4
    n_validation = 3

    selection_files = shuffled[:n_selection]
    validation_files = shuffled[
        n_selection:n_selection + n_validation
    ]
    test_files = shuffled[n_selection + n_validation:]

    print("\nFeature-selection datasets:")
    for f in selection_files:
        print(f"  {f}")

    print("\nValidation datasets:")
    for f in validation_files:
        print(f"  {f}")

    print("\nFINAL test datasets:")
    for f in test_files:
        print(f"  {f}")

    # Create masks using source_file
    selection_mask = df_device["source_file"].astype(str).isin(
        selection_files
    )

    validation_mask = df_device["source_file"].astype(str).isin(
        validation_files
    )

    test_mask = df_device["source_file"].astype(str).isin(
        test_files
    )

    # Keep the exact same rows in x_attack
    x_selection = x_device.loc[selection_mask].copy()
    x_validation = x_device.loc[validation_mask].copy()
    x_test = x_device.loc[test_mask].copy()

    print("\nRows:")
    print(f"Feature selection: {len(x_selection):,}")
    print(f"Validation:        {len(x_validation):,}")
    print(f"FINAL test:        {len(x_test):,}")

    return (
        x_selection,
        x_validation,
        x_test,
        selection_files,
        validation_files,
        test_files
    )


(
    x_attack_camera_selection,
    x_attack_camera_validation,
    x_attack_camera_test,
    camera_selection_files,
    camera_validation_files,
    camera_test_files
) = split_attack_by_dataset(
    df_attack,
    x_attack,
    "TP-Link Tapo Camera"
)

print("\nCamera attack split:")
print(f"Feature-selection attack data: {len(x_attack_camera_selection)} rows")
print(f"Final attack-test data: {len(x_attack_camera_test)} rows")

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

model_lightbulb = get_model(x_train_lightbulb, contamination=0.075)
model_plug = get_model(x_train_plug, contamination=0.05)
model_camera = get_model(x_train_camera, contamination=0.05)

# Train the forest model on the feature training set only
model_lightbulb.fit(x_train_lightbulb)
model_plug.fit(x_train_plug)
model_camera.fit(x_train_camera)

# Get predictions
predictions_lightbulb = model_lightbulb.predict(x_test_lightbulb)
predictions_plug = model_plug.predict(x_test_plug)
predictions_camera = model_camera.predict(x_test_camera)

# Predictions for attack data
predictions_attack_lightbulb = model_lightbulb.predict(x_attack_lightbulb)
predictions_attack_plug = model_plug.predict(x_attack_plug)
predictions_attack_camera = model_plug.predict(x_attack_camera)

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
print('\nSmart Plug:')
print(get_pred_counts(predictions_plug))
print(false_positive_rate(predictions_plug))
print('\nCamera:')
print(get_pred_counts(predictions_camera))
print(false_positive_rate(predictions_camera))

# Results for the attack test set (TPR)
print('\n\nResults for the attack test set (TPR):')
print('\nLightbulb:')
print(get_pred_counts(predictions_attack_lightbulb))
print(true_positive_rate(predictions_attack_lightbulb))
print('\nSmart Plug:')
print(get_pred_counts(predictions_attack_plug))
print(true_positive_rate(predictions_attack_plug))
print('\nCamera:')
print(get_pred_counts(predictions_attack_camera))
print(true_positive_rate(predictions_attack_camera))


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

def choose_contamination(
    x_train,
    x_test_benign,
    x_validation_attack,
    contamination_values,
    numerical_cols,
    max_fpr=15.0
):
    """
    Select contamination using VALIDATION attack data only.

    Selection rule:
        1. Only consider models with FPR <= max_fpr.
        2. Among those, choose the model with the highest TPR.
        3. If TPR is tied, choose the lower FPR.
    """

    results = contamination_test(
        x_train,
        x_test_benign,
        x_validation_attack,
        contamination_values,
        numerical_cols=numerical_cols
    )

    valid_results = [
        r for r in results
        if r["fpr"] <= max_fpr
    ]

    if not valid_results:
        # If nothing satisfies the FPR limit,
        # choose the result with the best TPR/FPR trade-off.
        chosen = max(
            results,
            key=lambda r: r["tpr"] - 0.5 * r["fpr"]
        )

        print(
            "\nWARNING: No contamination value achieved "
            f"FPR <= {max_fpr}%."
        )

        print("Using best TPR/FPR trade-off instead.")

    else:
        chosen = sorted(
            valid_results,
            key=lambda r: (-r["tpr"], r["fpr"])
        )[0]

    print("\n========================================")
    print("SELECTED CONTAMINATION")
    print("========================================")
    print(f"Contamination: {chosen['contamination']}")
    print(f"Validation FPR: {chosen['fpr']}%")
    print(f"Validation TPR: {chosen['tpr']}%")

    return chosen["contamination"], results



# Testing out different contamination levels to achieve lower FPR
contamination_values = [0.08,
    0.09,
    0.10,
    0.11,
    0.12,
    0.13,
    0.14,
    0.15,
    0.16,
    0.17] # Contamination proportions (8% to 17%).

# Upon inspection, lightbulb's isolation forest model was modified to have a contamination value of 0.1 to achieve greater TPR (77.03% -> 87.47%), despite a slight FPR increase (7.14% -> 9.74).
print('\nLightbulb Contamination Test:')
for result in contamination_test(x_train_lightbulb, x_test_lightbulb, x_attack_lightbulb, contamination_values):
        print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")

# Contamination value for smart plug's isolation forest model was modified to have a contamination value of 0.1 to achieve greater TPR (91.83% -> 92.72%), despite a slight FPR increase (7.54% -> 8.73%).
print('\nSmart Plug Contamination Test:')
for result in contamination_test(x_train_plug, x_test_plug, x_attack_plug, contamination_values):
    print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")

print('\nCamera Contamination Test:')
for result in contamination_test(x_train_camera, x_test_camera, x_attack_camera, contamination_values):
    print(f"Contamination: {result['contamination']}, FPR: {result['fpr']}, TPR: {result['tpr']}")

# =========================================================
# AUC + EFFECT SIZE FEATURE SELECTION
# =========================================================

def rank_features_auc_effect(
    x_benign: pd.DataFrame,
    x_attack: pd.DataFrame,
    numerical_cols: list
):
    """
    Rank features according to:
    1. Univariate ROC-AUC
    2. Absolute standardized mean difference

    Benign = 0
    Attack = 1

    AUC values below 0.5 are flipped so that:
        1.0 = strong separation
        0.5 = no separation
    """

    results = []

    for col in numerical_cols:

        benign_values = x_benign[col].dropna()
        attack_values = x_attack[col].dropna()

        if len(benign_values) == 0 or len(attack_values) == 0:
            continue

        # -------------------------------------------------
        # AUC
        # -------------------------------------------------

        values = pd.concat([
            benign_values,
            attack_values
        ])

        labels = np.concatenate([
            np.zeros(len(benign_values)),
            np.ones(len(attack_values))
        ])

        # Skip features with no variation
        if values.nunique() <= 1:
            continue

        try:
            auc = roc_auc_score(labels, values)

            # AUC of 0.2 is equally useful as AUC of 0.8.
            # Flip it so higher = stronger separation.
            auc = max(auc, 1 - auc)

        except ValueError:
            continue

        # -------------------------------------------------
        # Standardized mean difference
        # -------------------------------------------------

        pooled_std = np.sqrt(
            (benign_values.var() + attack_values.var()) / 2
        )

        mean_diff = abs(
            benign_values.mean() - attack_values.mean()
        )

        effect_size = (
            mean_diff / pooled_std
            if pooled_std > 0
            else 0
        )

        results.append({
            "feature": col,
            "auc": round(auc, 4),
            "effect_size": round(effect_size, 4),
            "benign_mean": round(benign_values.mean(), 4),
            "attack_mean": round(attack_values.mean(), 4)
        })

    results_df = pd.DataFrame(results)

    # Rank separately
    results_df["auc_rank"] = (
        results_df["auc"]
        .rank(method="min", ascending=False)
    )

    results_df["effect_rank"] = (
        results_df["effect_size"]
        .rank(method="min", ascending=False)
    )

    # Combined rank
    results_df["combined_rank"] = (
        results_df["auc_rank"] +
        results_df["effect_rank"]
    )

    return results_df.sort_values(
        "combined_rank"
    ).reset_index(drop=True)
    
# =========================================================
# CAMERA FEATURE RANKING
# =========================================================

numerical_cols_camera = get_numerical_cols(x_train_camera)

# Exclude inter_arrival_time because it may be highly
# dependent on dataset timing/position rather than stable
# traffic behaviour.
excluded_camera_features = [
    "inter_arrival_time"
]

numerical_cols_camera = [
    col for col in numerical_cols_camera
    if col not in excluded_camera_features
]

camera_feature_ranking = rank_features_auc_effect(
    x_train_camera,
    x_attack_camera_selection,
    numerical_cols_camera
)

print("\n=== Camera Feature Ranking: AUC + Effect Size ===")
print(
    camera_feature_ranking[
        [
            "feature",
            "auc",
            "effect_size",
            "auc_rank",
            "effect_rank",
            "combined_rank"
        ]
    ].head(30).to_string(index=False)
)

# =========================================================
# TOP-K FEATURE SELECTION
# =========================================================

def get_top_features(ranking_df, k, method="combined"):
    """
    Get the top k features.

    method:
        "auc"      -> highest AUC
        "effect"   -> highest effect size
        "combined" -> best combined ranking
    """

    if method == "auc":
        return (
            ranking_df
            .sort_values("auc", ascending=False)
            .head(k)["feature"]
            .tolist()
        )

    elif method == "effect":
        return (
            ranking_df
            .sort_values("effect_size", ascending=False)
            .head(k)["feature"]
            .tolist()
        )

    elif method == "combined":
        return (
            ranking_df
            .sort_values("combined_rank", ascending=True)
            .head(k)["feature"]
            .tolist()
        )

    else:
        raise ValueError(
            "method must be 'auc', 'effect', or 'combined'"
        )
        
# =========================================================
# CORRELATION PRUNING
# =========================================================

def correlation_prune(
    x_train: pd.DataFrame,
    selected_features: list,
    threshold=0.90
):
    """
    Remove highly correlated features.

    Correlation is calculated ONLY using benign training data.
    This avoids using the final attack-test data during feature
    selection.
    """

    data = x_train[selected_features].copy()

    correlation_matrix = data.corr().abs()

    # Upper triangle only
    upper = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    to_drop = [
        column
        for column in upper.columns
        if any(upper[column] > threshold)
    ]

    remaining_features = [
        feature
        for feature in selected_features
        if feature not in to_drop
    ]

    return remaining_features, to_drop

# =========================================================
# FINAL CAMERA MODEL SELECTION
# =========================================================

# Use the top 10 features ranked by effect size.
# Feature ranking was performed using:
#   - benign training data
#   - attack selection datasets only
#
# The final attack test datasets are NOT used here.

k = 11
selected_features = get_top_features(
    camera_feature_ranking,
    k,
    method="effect"
)

print("\n==============================================")
print("FINAL CAMERA FEATURE SELECTION")
print("==============================================")

print(f"Top {k} before pruning: {len(selected_features)}")

# Remove highly correlated features using benign training data only
selected_features, removed_features = correlation_prune(
    x_train_camera,
    selected_features,
    threshold=0.95
)

print(f"After correlation pruning: {len(selected_features)}")

print(f"Final features: {selected_features}")

print("\nRemoved correlated features:")
print(removed_features)


# =========================================================
# CONTAMINATION TUNING
# =========================================================

# IMPORTANT:
# Use the VALIDATION attack datasets here.
# Do NOT use x_attack_camera_test.
#
# x_attack_camera_test is reserved for the final evaluation.

selected_contamination, validation_results = choose_contamination(
    x_train_camera,
    x_test_camera,
    x_attack_camera_validation,
    contamination_values,
    numerical_cols=selected_features,
    max_fpr=15.0
)


# =========================================================
# FINAL CAMERA EVALUATION
# =========================================================

# Build the final model using the feature set and
# contamination value selected using the validation data.

final_camera_model = get_model(
    x_train_camera,
    numerical_cols=selected_features,
    contamination=selected_contamination
)

final_camera_model.fit(x_train_camera)


# ---------------------------------------------------------
# FINAL BENIGN EVALUATION
# ---------------------------------------------------------

final_benign_predictions = final_camera_model.predict(
    x_test_camera
)

final_fpr = (
    (final_benign_predictions == -1).sum()
    / len(final_benign_predictions)
    * 100
)


# ---------------------------------------------------------
# FINAL ATTACK EVALUATION
# ---------------------------------------------------------

# This is the ONLY place where the final attack datasets
# are used.

final_attack_predictions = final_camera_model.predict(
    x_attack_camera_test
)

final_tpr = (
    (final_attack_predictions == -1).sum()
    / len(final_attack_predictions)
    * 100
)


# =========================================================
# FINAL RESULTS
# =========================================================

print("\n==============================================")
print("FINAL CAMERA MODEL")
print("==============================================")

print(f"Features: {selected_features}")
print(f"Number of features: {len(selected_features)}")

print(f"\nContamination: {selected_contamination}")

print(f"\nFINAL FPR: {final_fpr:.2f}%")
print(f"FINAL TPR: {final_tpr:.2f}%")

print("\nFinal attack datasets:")
for f in camera_test_files:
    print(f"  {f}")

# =========================================================
# SAVE TRAINED MODELS
# =========================================================

os.makedirs("models", exist_ok=True)

joblib.dump(model_lightbulb, "models/isolation_forest_lightbulb.pkl")
joblib.dump(model_plug, "models/isolation_forest_plug.pkl")

# Save Camera model together with its selected features
camera_bundle = {
    "model": final_camera_model,
    "features": selected_features
}

joblib.dump(
    camera_bundle,
    "models/isolation_forest_camera.pkl"
)

print("\nModels saved successfully.")