# ============================================================
# test_camera_features.py
#
# PURPOSE
# -------
# Diagnose why the Camera Isolation Forest performs poorly
# on the simulation data.
#
# We compare four things:
#
#   1. Camera training benign data
#      data/filtered_benign_devices.csv
#
#   2. Camera held-out benign data
#      data/simulation dataset/testing_filtered_benign_devices.csv
#
#   3. Camera held-out attack data
#      data/simulation dataset/testing_filtered_attack_devices.csv
#
#   4. Camera rows actually used in the simulation timeline
#      data/simulation dataset/simulation_timeline.csv
#
# The goal is to determine whether the problem is:
#
#   A. Training vs simulation distribution shift
#   B. Attack traffic not being sufficiently different
#      from normal traffic
#   C. Isolation Forest configuration/model behaviour
#
# IMPORTANT
# ---------
# This script DOES NOT retrain the model.
#
# ============================================================


import os
import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# ------------------------------------------------------------
# Original benign data used for model development/training
# ------------------------------------------------------------

TRAIN_BENIGN_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "filtered_benign_devices.csv"
)

# ------------------------------------------------------------
# Held-out benign data used for simulation
# ------------------------------------------------------------

TEST_BENIGN_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "simulation dataset",
    "testing_filtered_benign_devices.csv"
)

# ------------------------------------------------------------
# Held-out attack data used for simulation
# ------------------------------------------------------------

TEST_ATTACK_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "simulation dataset",
    "testing_filtered_attack_devices.csv"
)

# ------------------------------------------------------------
# Final simulation timeline
# ------------------------------------------------------------

SIMULATION_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "simulation dataset",
    "simulation_timeline.csv"
)

# ------------------------------------------------------------
# Current saved Camera Isolation Forest
# ------------------------------------------------------------

CAMERA_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "isolation_forest_camera.pkl"
)

# ------------------------------------------------------------
# Output folder
# ------------------------------------------------------------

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

CAMERA_FEATURES = [
    "inter_arrival_time",
    "stream",
    "med_p",
    "stream_jitter_60_sum",
    "q1_e"
]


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


def prepare_features(df):
    """
    Convert Camera features to numeric and remove rows
    with missing values in the five selected features.
    """

    df = df.copy()

    for feature in CAMERA_FEATURES:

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
        subset=CAMERA_FEATURES
    ).copy()

    removed = before - len(df)

    return df, removed


def calculate_effect_size(
    values_a,
    values_b
):
    """
    Calculate standardized mean difference.

    Positive:
        B mean > A mean

    Negative:
        B mean < A mean
    """

    values_a = pd.Series(values_a).dropna()
    values_b = pd.Series(values_b).dropna()

    if len(values_a) < 2 or len(values_b) < 2:

        return np.nan

    std_a = values_a.std()
    std_b = values_b.std()

    pooled_std = np.sqrt(
        (
            std_a ** 2
            +
            std_b ** 2
        ) / 2
    )

    if pooled_std == 0:

        return np.nan

    return (
        values_b.mean()
        -
        values_a.mean()
    ) / pooled_std


def compare_distributions(
    df_a,
    df_b,
    name_a,
    name_b
):
    """
    Compare the five Camera features between two datasets.
    """

    results = []

    for feature in CAMERA_FEATURES:

        a = df_a[feature].dropna()
        b = df_b[feature].dropna()

        if len(a) > 0 and len(b) > 0:

            ks_stat, ks_pvalue = ks_2samp(
                a,
                b
            )

        else:

            ks_stat = np.nan
            ks_pvalue = np.nan

        effect = calculate_effect_size(
            a,
            b
        )

        results.append({

            "feature": feature,

            f"{name_a}_count":
                len(a),

            f"{name_b}_count":
                len(b),

            f"{name_a}_mean":
                a.mean(),

            f"{name_b}_mean":
                b.mean(),

            f"{name_a}_median":
                a.median(),

            f"{name_b}_median":
                b.median(),

            f"{name_a}_std":
                a.std(),

            f"{name_b}_std":
                b.std(),

            "effect_size":
                effect,

            "ks_statistic":
                ks_stat,

            "ks_pvalue":
                ks_pvalue
        })

    return pd.DataFrame(results)


# ============================================================
# 4. CHECK REQUIRED FILES
# ============================================================

print("=" * 70)
print("CHECKING REQUIRED FILES")
print("=" * 70)

required_files = {
    "Training benign":
        TRAIN_BENIGN_FILE,

    "Testing benign":
        TEST_BENIGN_FILE,

    "Testing attack":
        TEST_ATTACK_FILE,

    "Simulation timeline":
        SIMULATION_FILE,

    "Camera model":
        CAMERA_MODEL_FILE
}

for name, path in required_files.items():

    check_file_exists(path)

    print(
        f"✓ {name}: {path}"
    )


# ============================================================
# 5. LOAD DATASETS
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASETS")
print("=" * 70)

train_benign_all = pd.read_csv(
    TRAIN_BENIGN_FILE
)

test_benign_all = pd.read_csv(
    TEST_BENIGN_FILE
)

test_attack_all = pd.read_csv(
    TEST_ATTACK_FILE
)

simulation_all = pd.read_csv(
    SIMULATION_FILE
)

print(
    f"Training benign dataset : "
    f"{train_benign_all.shape}"
)

print(
    f"Testing benign dataset  : "
    f"{test_benign_all.shape}"
)

print(
    f"Testing attack dataset  : "
    f"{test_attack_all.shape}"
)

print(
    f"Simulation timeline     : "
    f"{simulation_all.shape}"
)


# ============================================================
# 6. FILTER CAMERA DATA
# ============================================================

print("\n" + "=" * 70)
print("FILTERING CAMERA DATA")
print("=" * 70)

train_camera = filter_camera(
    train_benign_all
)

test_benign_camera = filter_camera(
    test_benign_all
)

test_attack_camera = filter_camera(
    test_attack_all
)

simulation_camera = filter_camera(
    simulation_all
)

print(
    f"Training Camera benign : "
    f"{len(train_camera):,}"
)

print(
    f"Testing Camera benign  : "
    f"{len(test_benign_camera):,}"
)

print(
    f"Testing Camera attack  : "
    f"{len(test_attack_camera):,}"
)

print(
    f"Simulation Camera rows : "
    f"{len(simulation_camera):,}"
)


# ============================================================
# 7. PREPARE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("PREPARING CAMERA FEATURES")
print("=" * 70)

train_camera, train_removed = prepare_features(
    train_camera
)

test_benign_camera, test_benign_removed = (
    prepare_features(
        test_benign_camera
    )
)

test_attack_camera, test_attack_removed = (
    prepare_features(
        test_attack_camera
    )
)

simulation_camera, simulation_removed = (
    prepare_features(
        simulation_camera
    )
)

print(
    f"Training benign removed : {train_removed}"
)

print(
    f"Testing benign removed  : {test_benign_removed}"
)

print(
    f"Testing attack removed  : {test_attack_removed}"
)

print(
    f"Simulation removed      : {simulation_removed}"
)


# ============================================================
# 8. DATASET SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CAMERA DATASET SUMMARY")
print("=" * 70)

print(
    f"Training benign : {len(train_camera):,}"
)

print(
    f"Testing benign : {len(test_benign_camera):,}"
)

print(
    f"Testing attack : {len(test_attack_camera):,}"
)

print(
    f"Simulation     : {len(simulation_camera):,}"
)


# ============================================================
# 9. ATTACK TYPES IN HELD-OUT ATTACK DATA
# ============================================================

print("\n" + "=" * 70)
print("HELD-OUT CAMERA ATTACK TYPES")
print("=" * 70)

if "source_file" in test_attack_camera.columns:

    print(
        test_attack_camera[
            "source_file"
        ]
        .astype(str)
        .value_counts()
        .to_string()
    )

else:

    print(
        "source_file column not found."
    )


# ============================================================
# 10. ATTACK TYPES IN SIMULATION
# ============================================================

print("\n" + "=" * 70)
print("CAMERA ATTACK TYPES IN SIMULATION")
print("=" * 70)

if "attack_scenario" in simulation_camera.columns:

    simulation_attacks = simulation_camera[
        simulation_camera[
            "traffic_type"
        ]
        .astype(str)
        .str.lower()
        == "attack"
    ]

    print(
        simulation_attacks[
            "attack_scenario"
        ]
        .value_counts()
        .to_string()
    )

else:

    print(
        "attack_scenario column not found."
    )


# ============================================================
# 11. TRAINING BENIGN VS TESTING BENIGN
# ============================================================

print("\n" + "=" * 70)
print("1. TRAINING BENIGN VS TESTING BENIGN")
print("=" * 70)

train_vs_test_benign = compare_distributions(
    train_camera,
    test_benign_camera,
    "training",
    "testing_benign"
)

print(
    train_vs_test_benign.to_string(
        index=False
    )
)


# ============================================================
# 12. TRAINING BENIGN VS TESTING ATTACK
# ============================================================

print("\n" + "=" * 70)
print("2. TRAINING BENIGN VS TESTING ATTACK")
print("=" * 70)

train_vs_test_attack = compare_distributions(
    train_camera,
    test_attack_camera,
    "training",
    "testing_attack"
)

print(
    train_vs_test_attack.to_string(
        index=False
    )
)


# ============================================================
# 13. TESTING BENIGN VS TESTING ATTACK
# ============================================================

print("\n" + "=" * 70)
print("3. TESTING BENIGN VS TESTING ATTACK")
print("=" * 70)

test_benign_vs_attack = compare_distributions(
    test_benign_camera,
    test_attack_camera,
    "testing_benign",
    "testing_attack"
)

print(
    test_benign_vs_attack.to_string(
        index=False
    )
)


# ============================================================
# 14. TRAINING BENIGN VS SIMULATION BENIGN
# ============================================================

print("\n" + "=" * 70)
print("4. TRAINING BENIGN VS SIMULATION BENIGN")
print("=" * 70)

simulation_benign = simulation_camera[
    simulation_camera[
        "traffic_type"
    ]
    .astype(str)
    .str.lower()
    == "benign"
].copy()

simulation_attack = simulation_camera[
    simulation_camera[
        "traffic_type"
    ]
    .astype(str)
    .str.lower()
    == "attack"
].copy()

train_vs_simulation_benign = compare_distributions(
    train_camera,
    simulation_benign,
    "training",
    "simulation_benign"
)

print(
    train_vs_simulation_benign.to_string(
        index=False
    )
)


# ============================================================
# 15. TRAINING BENIGN VS SIMULATION ATTACK
# ============================================================

print("\n" + "=" * 70)
print("5. TRAINING BENIGN VS SIMULATION ATTACK")
print("=" * 70)

train_vs_simulation_attack = compare_distributions(
    train_camera,
    simulation_attack,
    "training",
    "simulation_attack"
)

print(
    train_vs_simulation_attack.to_string(
        index=False
    )
)


# ============================================================
# 16. TESTING BENIGN VS SIMULATION BENIGN
# ============================================================

print("\n" + "=" * 70)
print("6. TESTING BENIGN VS SIMULATION BENIGN")
print("=" * 70)

test_vs_simulation_benign = compare_distributions(
    test_benign_camera,
    simulation_benign,
    "testing_benign",
    "simulation_benign"
)

print(
    test_vs_simulation_benign.to_string(
        index=False
    )
)


# ============================================================
# 17. SIMULATION BENIGN VS SIMULATION ATTACK
# ============================================================

print("\n" + "=" * 70)
print("7. SIMULATION BENIGN VS SIMULATION ATTACK")
print("=" * 70)

simulation_benign_vs_attack = compare_distributions(
    simulation_benign,
    simulation_attack,
    "simulation_benign",
    "simulation_attack"
)

print(
    simulation_benign_vs_attack.to_string(
        index=False
    )
)


# ============================================================
# 18. ATTACK-TYPE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("8. TRAINING BENIGN VS EACH SIMULATION ATTACK TYPE")
print("=" * 70)

attack_type_results = []

if "attack_scenario" in simulation_attack.columns:

    attack_types = (
        simulation_attack[
            "attack_scenario"
        ]
        .dropna()
        .astype(str)
        .unique()
    )

    for attack_type in sorted(
        attack_types
    ):

        attack_subset = simulation_attack[
            simulation_attack[
                "attack_scenario"
            ]
            .astype(str)
            == attack_type
        ].copy()

        print("\n" + "-" * 70)

        print(
            f"Attack type: {attack_type}"
        )

        print(
            f"Rows in simulation: "
            f"{len(attack_subset)}"
        )

        print("-" * 70)

        for feature in CAMERA_FEATURES:

            training_values = (
                train_camera[feature]
                .dropna()
            )

            attack_values = (
                attack_subset[feature]
                .dropna()
            )

            if (
                len(training_values) > 0
                and len(attack_values) > 0
            ):

                ks_stat, ks_pvalue = ks_2samp(
                    training_values,
                    attack_values
                )

            else:

                ks_stat = np.nan
                ks_pvalue = np.nan

            effect = calculate_effect_size(
                training_values,
                attack_values
            )

            print(
                f"{feature:25s} | "
                f"Training mean: "
                f"{training_values.mean():+.6f} | "
                f"Attack mean: "
                f"{attack_values.mean():+.6f} | "
                f"Effect: "
                f"{effect:+.4f} | "
                f"KS: "
                f"{ks_stat:.4f}"
            )

            attack_type_results.append({

                "attack_type":
                    attack_type,

                "feature":
                    feature,

                "training_mean":
                    training_values.mean(),

                "attack_mean":
                    attack_values.mean(),

                "training_median":
                    training_values.median(),

                "attack_median":
                    attack_values.median(),

                "effect_size":
                    effect,

                "ks_statistic":
                    ks_stat,

                "ks_pvalue":
                    ks_pvalue
            })


attack_type_results_df = pd.DataFrame(
    attack_type_results
)


# ============================================================
# 19. LOAD CURRENT CAMERA MODEL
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
        CAMERA_FEATURES
    )

else:

    camera_model = camera_bundle

    saved_features = CAMERA_FEATURES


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
# 20. RUN CURRENT IF ON SIMULATION DATA
# ============================================================

print("\n" + "=" * 70)
print("CURRENT CAMERA ISOLATION FOREST ON SIMULATION")
print("=" * 70)

camera_model_input = saved_features + [
    "handshake_version",
    "highest_layer"
]

missing_model_columns = [
    column
    for column in camera_model_input
    if column not in simulation_camera.columns
]

if missing_model_columns:

    print(
        "\nCannot calculate Isolation Forest scores."
    )

    print(
        "Missing columns:"
    )

    for column in missing_model_columns:

        print(
            f"  - {column}"
        )

else:

    X_simulation = simulation_camera[
        camera_model_input
    ].copy()

    X_simulation[
        "handshake_version"
    ] = (
        X_simulation[
            "handshake_version"
        ]
        .fillna("missing")
        .astype(str)
    )

    X_simulation[
        "highest_layer"
    ] = (
        X_simulation[
            "highest_layer"
        ]
        .fillna("missing")
        .astype(str)
    )

    scores = camera_model.decision_function(
        X_simulation
    )

    simulation_camera[
        "camera_if_score"
    ] = scores

    simulation_camera[
        "camera_if_prediction"
    ] = np.where(
        scores < 0,
        "Anomaly",
        "Normal"
    )

    print(
        simulation_camera[
            [
                "traffic_type",
                "camera_if_score"
            ]
        ]
        .groupby(
            "traffic_type"
        )
        .describe()
        .to_string()
    )


# ============================================================
# 21. CAMERA SIMULATION PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("CAMERA ISOLATION FOREST PERFORMANCE")
print("=" * 70)

if "camera_if_prediction" in simulation_camera.columns:

    actual_attack = (
        simulation_camera[
            "traffic_type"
        ]
        .astype(str)
        .str.lower()
        == "attack"
    )

    predicted_anomaly = (
        simulation_camera[
            "camera_if_prediction"
        ]
        == "Anomaly"
    )

    tn = (
        (~actual_attack)
        & (~predicted_anomaly)
    ).sum()

    fp = (
        (~actual_attack)
        & predicted_anomaly
    ).sum()

    tp = (
        actual_attack
        & predicted_anomaly
    ).sum()

    fn = (
        actual_attack
        & (~predicted_anomaly)
    ).sum()

    benign_count = (
        (~actual_attack)
    ).sum()

    attack_count = (
        actual_attack
    ).sum()

    fpr = (
        fp / benign_count * 100
        if benign_count > 0
        else np.nan
    )

    tpr = (
        tp / attack_count * 100
        if attack_count > 0
        else np.nan
    )

    print(
        f"Observations checked : "
        f"{len(simulation_camera)}"
    )

    print(
        f"TN: {tn}"
    )

    print(
        f"FP: {fp}"
    )

    print(
        f"TP: {tp}"
    )

    print(
        f"FN: {fn}"
    )

    print(
        f"False Positive Rate: "
        f"{fpr:.2f}%"
    )

    print(
        f"True Positive Rate: "
        f"{tpr:.2f}%"
    )


# ============================================================
# 22. SHOW INDIVIDUAL ATTACK PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("INDIVIDUAL CAMERA ATTACK PREDICTIONS")
print("=" * 70)

if "camera_if_score" in simulation_camera.columns:

    attack_display = simulation_camera[
        simulation_camera[
            "traffic_type"
        ]
        .astype(str)
        .str.lower()
        == "attack"
    ].copy()

    display_columns = [
        "simulation_batch",
        "row_in_batch",
        "attack_scenario",
        "source_file",
        "inter_arrival_time",
        "stream",
        "med_p",
        "stream_jitter_60_sum",
        "q1_e",
        "camera_if_score",
        "camera_if_prediction"
    ]

    display_columns = [
        column
        for column in display_columns
        if column in attack_display.columns
    ]

    print(
        attack_display[
            display_columns
        ].to_string(
            index=False
        )
    )


# ============================================================
# 23. SAVE ALL ANALYSIS RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SAVING ANALYSIS RESULTS")
print("=" * 70)


output_1 = os.path.join(
    OUTPUT_DIR,
    "camera_training_vs_testing_benign.csv"
)

train_vs_test_benign.to_csv(
    output_1,
    index=False
)

print(
    f"Saved: {output_1}"
)


output_2 = os.path.join(
    OUTPUT_DIR,
    "camera_training_vs_testing_attack.csv"
)

train_vs_test_attack.to_csv(
    output_2,
    index=False
)

print(
    f"Saved: {output_2}"
)


output_3 = os.path.join(
    OUTPUT_DIR,
    "camera_testing_benign_vs_attack.csv"
)

test_benign_vs_attack.to_csv(
    output_3,
    index=False
)

print(
    f"Saved: {output_3}"
)


output_4 = os.path.join(
    OUTPUT_DIR,
    "camera_training_vs_simulation_benign.csv"
)

train_vs_simulation_benign.to_csv(
    output_4,
    index=False
)

print(
    f"Saved: {output_4}"
)


output_5 = os.path.join(
    OUTPUT_DIR,
    "camera_training_vs_simulation_attack.csv"
)

train_vs_simulation_attack.to_csv(
    output_5,
    index=False
)

print(
    f"Saved: {output_5}"
)


output_6 = os.path.join(
    OUTPUT_DIR,
    "camera_testing_benign_vs_simulation_benign.csv"
)

test_vs_simulation_benign.to_csv(
    output_6,
    index=False
)

print(
    f"Saved: {output_6}"
)


output_7 = os.path.join(
    OUTPUT_DIR,
    "camera_simulation_benign_vs_attack.csv"
)

simulation_benign_vs_attack.to_csv(
    output_7,
    index=False
)

print(
    f"Saved: {output_7}"
)


if not attack_type_results_df.empty:

    output_8 = os.path.join(
        OUTPUT_DIR,
        "camera_training_vs_each_attack_type.csv"
    )

    attack_type_results_df.to_csv(
        output_8,
        index=False
    )

    print(
        f"Saved: {output_8}"
    )


if "camera_if_score" in simulation_camera.columns:

    output_9 = os.path.join(
        OUTPUT_DIR,
        "camera_if_scores.csv"
    )

    simulation_camera.to_csv(
        output_9,
        index=False
    )

    print(
        f"Saved: {output_9}"
    )


# ============================================================
# 24. FINAL INTERPRETATION GUIDE
# ============================================================

print("\n" + "=" * 70)
print("WHAT WE ARE LOOKING FOR")
print("=" * 70)

print("""
1. TRAINING BENIGN VS TESTING BENIGN
   ---------------------------------
   These should be reasonably similar.

   If they are very different, the simulation/test benign
   traffic may have distribution shift from the data used
   to train the Camera model.

2. TRAINING BENIGN VS TESTING ATTACK
   ----------------------------------
   Large differences suggest the attack traffic is
   distinguishable from the normal traffic learned by
   the model.

3. TRAINING BENIGN VS SIMULATION ATTACK
   ------------------------------------
   This tells us whether the actual attack rows being
   injected into the demo are unusual relative to the
   model's normal training distribution.

4. TRAINING BENIGN VS EACH ATTACK TYPE
   -----------------------------------
   This tells us which attacks are most different from
   normal Camera traffic.

5. CURRENT ISOLATION FOREST SCORES
   --------------------------------
   Ideally:

       benign  -> mostly positive
       attack  -> mostly negative

   If the feature distributions are clearly different
   but the Isolation Forest still gives attacks positive
   scores, we may need to investigate the model training
   or feature-selection process.

6. DO NOT RETRAIN YET
   ------------------
   We first want to understand the source of the problem.
""")


print("\nCamera diagnostic complete.")