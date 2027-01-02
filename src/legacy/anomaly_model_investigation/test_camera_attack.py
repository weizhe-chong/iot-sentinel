# ============================================================
# test_camera_attack.py
#
# PURPOSE
# -------
# Test the CURRENT Camera Isolation Forest model against
# the complete held-out Camera attack dataset.
#
# Dataset:
#   data/simulation dataset/testing_filtered_attack_devices.csv
#
# This script DOES NOT retrain the model.
#
# It:
#   1. Loads the held-out attack dataset
#   2. Filters TP-Link Tapo Camera
#   3. Loads the CURRENT Camera Isolation Forest
#   4. Uses the features stored with the model
#   5. Calculates anomaly scores
#   6. Calculates overall TPR
#   7. Breaks performance down by attack source file
#   8. Shows individual attack predictions
#   9. Saves the results
#
# ============================================================


import os
import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


ATTACK_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "simulation dataset",
    "testing_filtered_attack_devices.csv"
)


CAMERA_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "isolation_forest_camera.pkl"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "simulation dataset",
    "camera feature analysis"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# 2. CAMERA INFORMATION
# ============================================================

CAMERA_NAME = "TP-Link Tapo Camera"


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def check_file_exists(path):
    """
    Stop the script if a required file does not exist.
    """

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nRequired file was not found:\n{path}"
        )


def filter_camera(df):
    """
    Keep only TP-Link Tapo Camera rows.
    """

    if "device" not in df.columns:

        raise ValueError(
            "The dataset does not contain a 'device' column."
        )

    return df[
        df["device"]
        .astype(str)
        .str.strip()
        == CAMERA_NAME
    ].copy()


def prepare_features(df, features):
    """
    Convert the numerical Camera features to numeric
    and remove rows with missing values.

    The categorical features are handled separately.
    """

    df = df.copy()

    numerical_features = [
        feature
        for feature in features
        if feature not in [
            "handshake_version",
            "highest_layer"
        ]
    ]

    for feature in numerical_features:

        if feature not in df.columns:

            raise ValueError(
                f"Missing required Camera feature: {feature}"
            )

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    before = len(df)

    df = df.dropna(
        subset=numerical_features
    ).copy()

    removed = before - len(df)

    return df, removed


# ============================================================
# 4. CHECK REQUIRED FILES
# ============================================================

print("=" * 70)
print("CHECKING REQUIRED FILES")
print("=" * 70)


check_file_exists(ATTACK_FILE)
check_file_exists(CAMERA_MODEL_FILE)


print(
    f"✓ Attack dataset: {ATTACK_FILE}"
)

print(
    f"✓ Camera model: {CAMERA_MODEL_FILE}"
)


# ============================================================
# 5. LOAD ATTACK DATASET
# ============================================================

print("\n" + "=" * 70)
print("LOADING ATTACK DATASET")
print("=" * 70)


attack_all = pd.read_csv(
    ATTACK_FILE
)


print(
    f"Full attack dataset: {attack_all.shape}"
)


if "device" in attack_all.columns:

    print("\nDevice counts:")

    print(
        attack_all["device"]
        .value_counts()
        .to_string()
    )


# ============================================================
# 6. FILTER CAMERA DATA
# ============================================================

print("\n" + "=" * 70)
print("FILTERING CAMERA ATTACK DATA")
print("=" * 70)


camera_attack = filter_camera(
    attack_all
)


print(
    f"Camera attack observations: "
    f"{len(camera_attack):,}"
)


# ============================================================
# 7. LOAD CURRENT CAMERA MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING CURRENT CAMERA ISOLATION FOREST")
print("=" * 70)


camera_bundle = joblib.load(
    CAMERA_MODEL_FILE
)


if isinstance(
    camera_bundle,
    dict
):

    camera_model = camera_bundle[
        "model"
    ]

    saved_features = camera_bundle.get(
        "features",
        []
    )

else:

    camera_model = camera_bundle

    saved_features = []


print(
    "Camera model loaded successfully."
)


print(
    "\nFeatures stored with model:"
)


for feature in saved_features:

    print(
        f"  - {feature}"
    )


# ============================================================
# 8. DETERMINE MODEL INPUT COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("PREPARING MODEL INPUT")
print("=" * 70)


# The current Camera model uses:
#
#   saved numerical features
#   +
#   handshake_version
#   highest_layer
#
# These are the raw columns expected by the saved pipeline.

camera_model_input = (
    saved_features
    + [
        "handshake_version",
        "highest_layer"
    ]
)


missing_model_columns = [
    column
    for column in camera_model_input
    if column not in camera_attack.columns
]


if missing_model_columns:

    print(
        "\nERROR: Missing model input columns:"
    )

    for column in missing_model_columns:

        print(
            f"  - {column}"
        )

    raise ValueError(
        "The attack dataset does not contain "
        "all features required by the Camera model."
    )


print(
    "\nModel input columns:"
)

for column in camera_model_input:

    print(
        f"  - {column}"
    )


# ============================================================
# 9. PREPARE CAMERA FEATURES
# ============================================================

print("\n" + "=" * 70)
print("PREPARING CAMERA FEATURES")
print("=" * 70)


camera_attack, removed = prepare_features(
    camera_attack,
    saved_features
)


print(
    f"Rows removed because of missing numerical "
    f"features: {removed}"
)

print(
    f"Rows remaining: {len(camera_attack):,}"
)


# ============================================================
# 10. BUILD MODEL INPUT
# ============================================================

X_attack = camera_attack[
    camera_model_input
].copy()


# Handle categorical columns in the same way
# as the existing test_camera_features.py script.

X_attack[
    "handshake_version"
] = (
    X_attack[
        "handshake_version"
    ]
    .fillna("missing")
    .astype(str)
)


X_attack[
    "highest_layer"
] = (
    X_attack[
        "highest_layer"
    ]
    .fillna("missing")
    .astype(str)
)


# ============================================================
# 11. RUN CAMERA ISOLATION FOREST
# ============================================================

print("\n" + "=" * 70)
print("RUNNING CURRENT CAMERA ISOLATION FOREST")
print("=" * 70)


scores = camera_model.decision_function(
    X_attack
)


predictions = np.where(
    scores < 0,
    "Anomaly",
    "Normal"
)


camera_attack[
    "camera_if_score"
] = scores


camera_attack[
    "camera_if_prediction"
] = predictions


# ============================================================
# 12. OVERALL PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("CAMERA ATTACK DETECTION PERFORMANCE")
print("=" * 70)


total_attack = len(
    camera_attack
)


detected_attack = (
    camera_attack[
        "camera_if_prediction"
    ]
    == "Anomaly"
).sum()


missed_attack = (
    camera_attack[
        "camera_if_prediction"
    ]
    == "Normal"
).sum()


tpr = (
    detected_attack
    / total_attack
    * 100
    if total_attack > 0
    else np.nan
)


fnr = (
    missed_attack
    / total_attack
    * 100
    if total_attack > 0
    else np.nan
)


print(
    f"\nTotal Camera attack observations : "
    f"{total_attack:,}"
)

print(
    f"Detected as Anomaly             : "
    f"{detected_attack:,}"
)

print(
    f"Missed as Normal                : "
    f"{missed_attack:,}"
)

print(
    f"\nTrue Positive Rate (TPR)        : "
    f"{tpr:.2f}%"
)

print(
    f"False Negative Rate (FNR)       : "
    f"{fnr:.2f}%"
)


# ============================================================
# 13. SCORE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CAMERA ATTACK SCORE DISTRIBUTION")
print("=" * 70)


print(
    camera_attack[
        "camera_if_score"
    ]
    .describe()
    .to_string()
)


# ============================================================
# 14. PERFORMANCE BY ATTACK SOURCE FILE
# ============================================================

print("\n" + "=" * 70)
print("PERFORMANCE BY ATTACK SOURCE FILE")
print("=" * 70)


if "source_file" in camera_attack.columns:

    attack_file_results = []


    for source_file, group in (
        camera_attack
        .groupby("source_file")
    ):

        total = len(group)

        detected = (
            group[
                "camera_if_prediction"
            ]
            == "Anomaly"
        ).sum()

        missed = (
            group[
                "camera_if_prediction"
            ]
            == "Normal"
        ).sum()

        group_tpr = (
            detected
            / total
            * 100
            if total > 0
            else np.nan
        )


        attack_file_results.append({

            "source_file": source_file,

            "observations": total,

            "detected_anomaly": detected,

            "missed_normal": missed,

            "TPR_percent": group_tpr

        })


    attack_file_results_df = (
        pd.DataFrame(
            attack_file_results
        )
        .sort_values(
            "TPR_percent",
            ascending=False
        )
    )


    print(
        attack_file_results_df.to_string(
            index=False
        )
    )


else:

    attack_file_results_df = pd.DataFrame()

    print(
        "source_file column not found."
    )


# ============================================================
# 15. PERFORMANCE BY ATTACK CATEGORY
# ============================================================

print("\n" + "=" * 70)
print("PERFORMANCE BY ATTACK CATEGORY")
print("=" * 70)


if "source_file" in camera_attack.columns:

    category_results = []


    for source_file, group in (
        camera_attack
        .groupby("source_file")
    ):

        # Get only the filename rather than
        # the complete path.

        attack_name = os.path.basename(
            str(source_file)
        )

        total = len(group)

        detected = (
            group[
                "camera_if_prediction"
            ]
            == "Anomaly"
        ).sum()

        missed = (
            group[
                "camera_if_prediction"
            ]
            == "Normal"
        ).sum()

        group_tpr = (
            detected
            / total
            * 100
            if total > 0
            else np.nan
        )


        category_results.append({

            "attack": attack_name,

            "observations": total,

            "detected": detected,

            "missed": missed,

            "TPR_percent": group_tpr

        })


    category_results_df = (
        pd.DataFrame(
            category_results
        )
        .sort_values(
            "TPR_percent",
            ascending=False
        )
    )


    print(
        category_results_df.to_string(
            index=False
        )
    )


else:

    category_results_df = pd.DataFrame()


# ============================================================
# 16. SHOW MISSED ATTACKS
# ============================================================

print("\n" + "=" * 70)
print("MISSED CAMERA ATTACK OBSERVATIONS")
print("=" * 70)


missed = camera_attack[
    camera_attack[
        "camera_if_prediction"
    ]
    == "Normal"
].copy()


print(
    f"\nTotal missed attacks: "
    f"{len(missed):,}"
)


if len(missed) > 0:

    display_columns = [

        "source_file",

        "camera_if_score",

        "stream",

        "med_p",

        "stream_jitter_60_sum",

        "q1_e",

        "q1_p"

    ]


    display_columns = [

        column

        for column in display_columns

        if column in missed.columns

    ]


    print(
        missed[
            display_columns
        ]
        .sort_values(
            "camera_if_score",
            ascending=False
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# 17. SHOW DETECTED ATTACKS
# ============================================================

print("\n" + "=" * 70)
print("DETECTED CAMERA ATTACK OBSERVATIONS")
print("=" * 70)


detected = camera_attack[
    camera_attack[
        "camera_if_prediction"
    ]
    == "Anomaly"
].copy()


print(
    f"\nTotal detected attacks: "
    f"{len(detected):,}"
)


if len(detected) > 0:

    display_columns = [

        "source_file",

        "camera_if_score",

        "stream",

        "med_p",

        "stream_jitter_60_sum",

        "q1_e",

        "q1_p"

    ]


    display_columns = [

        column

        for column in display_columns

        if column in detected.columns

    ]


    print(
        detected[
            display_columns
        ]
        .sort_values(
            "camera_if_score"
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# 18. SAVE FULL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SAVING RESULTS")
print("=" * 70)


output_scores = os.path.join(
    OUTPUT_DIR,
    "camera_full_attack_test_scores.csv"
)


camera_attack.to_csv(
    output_scores,
    index=False
)


print(
    f"Saved: {output_scores}"
)


# ------------------------------------------------------------
# Save per-source-file results
# ------------------------------------------------------------

if not attack_file_results_df.empty:

    output_attack_files = os.path.join(
        OUTPUT_DIR,
        "camera_full_attack_test_by_source.csv"
    )


    attack_file_results_df.to_csv(
        output_attack_files,
        index=False
    )


    print(
        f"Saved: {output_attack_files}"
    )


# ------------------------------------------------------------
# Save summary
# ------------------------------------------------------------

summary = pd.DataFrame([
    {
        "total_attack_observations":
            total_attack,

        "detected_anomaly":
            detected_attack,

        "missed_normal":
            missed_attack,

        "TPR_percent":
            tpr,

        "FNR_percent":
            fnr
    }
])


output_summary = os.path.join(
    OUTPUT_DIR,
    "camera_full_attack_test_summary.csv"
)


summary.to_csv(
    output_summary,
    index=False
)


print(
    f"Saved: {output_summary}"
)


# ============================================================
# 19. FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL INTERPRETATION")
print("=" * 70)


print(
    f"""
Camera attack observations tested : {total_attack:,}

Detected as Anomaly              : {detected_attack:,}
Missed as Normal                 : {missed_attack:,}

True Positive Rate (TPR)         : {tpr:.2f}%
False Negative Rate (FNR)        : {fnr:.2f}%

Interpretation:
- TPR tells us how many held-out Camera attack
  observations the current Isolation Forest detects.
- FNR tells us how many attacks the model misses.
- This dataset contains attack traffic only, so
  FPR cannot be calculated from this dataset alone.
"""
)


print(
    "\nCamera attack test complete."
)