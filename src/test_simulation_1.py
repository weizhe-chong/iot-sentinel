# Testing ALL partitions to diagnose supervised classifier
# and Isolation Forest models separately

from pathlib import Path
import pandas as pd
import joblib

# Use the same cleaning method in both models
from data_cleaning import clean


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIMULATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "simulation dataset"
    / "simulation_timeline.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"


# =========================================================
# LOAD SIMULATION DATA
# =========================================================

simulation = pd.read_csv(SIMULATION_FILE)

batch_numbers = sorted(
    simulation["simulation_batch"].unique()
)

print("\n========================================")
print("SIMULATION DATA")
print("========================================")

print(f"Total rows: {len(simulation)}")
print(f"Total batches: {len(batch_numbers)}")
print(f"Batch numbers: {batch_numbers}")


# =========================================================
# LOAD MODELS
# =========================================================

# Supervised device classifier
supervised_model = joblib.load(
    MODEL_DIR / "rf_4class_final.pkl"
)

# Isolation Forest models
lightbulb_model = joblib.load(
    MODEL_DIR / "isolation_forest_lightbulb.pkl"
)

plug_model = joblib.load(
    MODEL_DIR / "isolation_forest_plug.pkl"
)

# Camera model bundle
camera_bundle = joblib.load(
    MODEL_DIR / "isolation_forest_camera.pkl"
)

camera_model = camera_bundle["model"]
camera_features = camera_bundle["features"]


# =========================================================
# SIMULATION-ONLY COLUMNS
# =========================================================

simulation_columns = [
    "simulation_batch",
    "simulation_time",
    "row_in_batch",
    "traffic_type",
    "attack_scenario"
]


# =========================================================
# STORE RESULTS FROM ALL BATCHES
# =========================================================

all_results = []

all_supervised_results = []


# =========================================================
# PROCESS EVERY BATCH
# =========================================================

for batch_number in batch_numbers:

    print("\n\n")
    print("========================================")
    print(f"BATCH {batch_number}")
    print("========================================")

    # -----------------------------------------------------
    # GET CURRENT BATCH
    # -----------------------------------------------------

    batch = simulation[
        simulation["simulation_batch"] == batch_number
    ].copy()

    print(f"Rows: {len(batch)}")

    print(
        batch[
            [
                "simulation_batch",
                "simulation_time",
                "device",
                "traffic_type",
                "source_file"
            ]
        ].to_string(index=False)
    )


    # -----------------------------------------------------
    # REMOVE SIMULATION-ONLY COLUMNS
    # -----------------------------------------------------

    batch_for_model = batch.drop(
        columns=simulation_columns,
        errors="ignore"
    )


    # -----------------------------------------------------
    # SAME CLEANING AS TRAINING
    # -----------------------------------------------------

    X_batch, _ = clean(batch_for_model)


    # =====================================================
    # SUPERVISED DEVICE CLASSIFICATION
    # =====================================================

    print("\n========================================")
    print("SUPERVISED CLASSIFICATION")
    print("========================================")

    predicted_devices = supervised_model.predict(
        X_batch
    )

    batch["predicted_device"] = predicted_devices


    # -----------------------------------------------------
    # DISPLAY DEVICE PREDICTIONS
    # -----------------------------------------------------

    print("\nDevice predictions:")

    print(
        batch[
            [
                "row_in_batch",
                "device",
                "predicted_device"
            ]
        ].to_string(index=False)
    )


    # -----------------------------------------------------
    # SUPERVISED RESULTS
    # -----------------------------------------------------

    for index, row in batch.iterrows():

        all_supervised_results.append({
            "batch": batch_number,
            "row": row["row_in_batch"],
            "actual_device": row["device"],
            "predicted_device": row["predicted_device"],
            "traffic_type": row["traffic_type"]
        })


    # =====================================================
    # DIRECT ISOLATION FOREST TEST
    # =====================================================

    print("\n========================================")
    print("DIRECT ISOLATION FOREST TEST")
    print("========================================")

    print(
        "\nNOTE: Isolation Forest is routed using the "
        "ACTUAL device for this diagnostic test."
    )

    results = []


    for index, row in batch.iterrows():

        # IMPORTANT:
        # We deliberately use ACTUAL device here.
        #
        # This bypasses the supervised classifier so we
        # can determine whether each Isolation Forest
        # model works by itself.

        actual_device = row["device"]

        row_features = batch_for_model.loc[[index]].copy()


        # -------------------------------------------------
        # CAMERA
        # -------------------------------------------------

        if actual_device == "TP-Link Tapo Camera":

            camera_input_columns = camera_features + [
                "handshake_version",
                "highest_layer"
            ]

            row_features = row_features[
                camera_input_columns
            ]

            prediction = camera_model.predict(
                row_features
            )[0]


        # -------------------------------------------------
        # LIGHTBULB
        # -------------------------------------------------

        elif actual_device == "LIFX Lightbulb":

            prediction = lightbulb_model.predict(
                row_features
            )[0]


        # -------------------------------------------------
        # SMART PLUG
        # -------------------------------------------------

        elif actual_device == "Amazon Plug":

            prediction = plug_model.predict(
                row_features
            )[0]


        # -------------------------------------------------
        # UNKNOWN
        # -------------------------------------------------

        else:

            prediction = None


        # -------------------------------------------------
        # CONVERT ISOLATION FOREST OUTPUT
        # -------------------------------------------------

        if prediction == 1:

            anomaly_result = "Normal"

        elif prediction == -1:

            anomaly_result = "Anomaly"

        else:

            anomaly_result = "Not checked"


        results.append({
            "batch": batch_number,
            "row": row["row_in_batch"],
            "actual_device": actual_device,
            "predicted_device": row["predicted_device"],
            "actual_traffic": row["traffic_type"],
            "anomaly_result": anomaly_result
        })


    # -----------------------------------------------------
    # RESULTS DATAFRAME
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    all_results.extend(
        results
    )


    # =====================================================
    # DISPLAY BATCH RESULTS
    # =====================================================

    print("\nAnomaly detection results:")

    print(
        results_df[
            [
                "row",
                "actual_device",
                "predicted_device",
                "actual_traffic",
                "anomaly_result"
            ]
        ].to_string(index=False)
    )


    # =====================================================
    # BATCH STATISTICS
    # =====================================================

    print("\nBatch statistics:")

    total_rows = len(results_df)

    normal_count = (
        results_df["anomaly_result"] == "Normal"
    ).sum()

    anomaly_count = (
        results_df["anomaly_result"] == "Anomaly"
    ).sum()

    not_checked_count = (
        results_df["anomaly_result"] == "Not checked"
    ).sum()

    supervised_correct = (
        batch["device"] ==
        batch["predicted_device"]
    ).sum()

    print(f"Total observations: {total_rows}")

    print(
        f"Supervised correct: "
        f"{supervised_correct}/{total_rows}"
    )

    if total_rows > 0:

        print(
            f"Supervised accuracy: "
            f"{supervised_correct / total_rows * 100:.2f}%"
        )

    print(f"Normal: {normal_count}")
    print(f"Anomaly: {anomaly_count}")
    print(f"Not checked: {not_checked_count}")


# =========================================================
# OVERALL SUPERVISED MODEL RESULTS
# =========================================================

supervised_results_df = pd.DataFrame(
    all_supervised_results
)

print("\n\n")
print("========================================")
print("OVERALL SUPERVISED MODEL RESULTS")
print("========================================")

supervised_correct = (
    supervised_results_df["actual_device"] ==
    supervised_results_df["predicted_device"]
).sum()

supervised_total = len(
    supervised_results_df
)

supervised_accuracy = (
    supervised_correct /
    supervised_total *
    100
)

print(
    f"Correct predictions: "
    f"{supervised_correct}/{supervised_total}"
)

print(
    f"Overall accuracy: "
    f"{supervised_accuracy:.2f}%"
)


# =========================================================
# PER-DEVICE SUPERVISED ACCURACY
# =========================================================

print("\nPer-device supervised accuracy:")

devices = [
    "TP-Link Tapo Camera",
    "LIFX Lightbulb",
    "Amazon Plug"
]

for device in devices:

    device_results = supervised_results_df[
        supervised_results_df["actual_device"] == device
    ]

    total = len(device_results)

    if total == 0:
        print(f"{device}: No data")
        continue

    correct = (
        device_results["actual_device"] ==
        device_results["predicted_device"]
    ).sum()

    accuracy = correct / total * 100

    print(
        f"{device}: "
        f"{correct}/{total} "
        f"({accuracy:.2f}%)"
    )


# =========================================================
# OVERALL ISOLATION FOREST RESULTS
# =========================================================

if len(all_results) > 0:

    all_results_df = pd.DataFrame(
        all_results
    )

else:

    all_results_df = pd.DataFrame()


print("\n\n")
print("========================================")
print("ISOLATION FOREST RESULTS")
print("========================================")


# =========================================================
# PER-DEVICE ISOLATION FOREST PERFORMANCE
# =========================================================

for device in devices:

    print("\n")
    print("----------------------------------------")
    print(device)
    print("----------------------------------------")

    device_results = all_results_df[
        all_results_df["actual_device"] == device
    ].copy()

    if len(device_results) == 0:

        print("No observations.")

        continue


    # Only observations actually passed to the IF
    checked = device_results[
        device_results["anomaly_result"] != "Not checked"
    ]


    if len(checked) == 0:

        print("No observations were checked.")

        continue


    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    true_negative = (
        (checked["actual_traffic"] == "benign") &
        (checked["anomaly_result"] == "Normal")
    ).sum()


    false_positive = (
        (checked["actual_traffic"] == "benign") &
        (checked["anomaly_result"] == "Anomaly")
    ).sum()


    true_positive = (
        (checked["actual_traffic"] == "attack") &
        (checked["anomaly_result"] == "Anomaly")
    ).sum()


    false_negative = (
        (checked["actual_traffic"] == "attack") &
        (checked["anomaly_result"] == "Normal")
    ).sum()


    # -----------------------------------------------------
    # FPR / TPR
    # -----------------------------------------------------

    benign_total = (
        true_negative +
        false_positive
    )

    attack_total = (
        true_positive +
        false_negative
    )


    if benign_total > 0:

        fpr = (
            false_positive /
            benign_total *
            100
        )

    else:

        fpr = None


    if attack_total > 0:

        tpr = (
            true_positive /
            attack_total *
            100
        )

    else:

        tpr = None


    # -----------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------

    print(
        f"Observations checked: "
        f"{len(checked)}"
    )

    print(
        f"True Negative:  "
        f"{true_negative}"
    )

    print(
        f"False Positive: "
        f"{false_positive}"
    )

    print(
        f"True Positive:  "
        f"{true_positive}"
    )

    print(
        f"False Negative: "
        f"{false_negative}"
    )


    if fpr is not None:

        print(
            f"False Positive Rate: "
            f"{fpr:.2f}%"
        )

    else:

        print(
            "False Positive Rate: No benign data"
        )


    if tpr is not None:

        print(
            f"True Positive Rate:  "
            f"{tpr:.2f}%"
        )

    else:

        print(
            "True Positive Rate: No attack data"
        )


# =========================================================
# ROUTING SUMMARY
# =========================================================

print("\n\n")
print("========================================")
print("ROUTING SUMMARY")
print("========================================")

print(
    supervised_results_df[
        "predicted_device"
    ].value_counts()
)


# =========================================================
# ATTACK ROUTING
# =========================================================

attack_rows = supervised_results_df[
    supervised_results_df["traffic_type"] == "attack"
]

total_attacks = len(attack_rows)

attacks_to_unknown = (
    attack_rows["predicted_device"] == "Unknown"
).sum()

print(
    f"\nTotal attacks: "
    f"{total_attacks}"
)

print(
    f"Attacks routed to Unknown / not checked: "
    f"{attacks_to_unknown}"
)

if total_attacks > 0:

    print(
        f"Percentage of attacks not checked: "
        f"{attacks_to_unknown / total_attacks * 100:.2f}%"
    )


# =========================================================
# FINAL DIAGNOSTIC SUMMARY
# =========================================================

print("\n\n")
print("========================================")
print("FINAL DIAGNOSTIC SUMMARY")
print("========================================")

print(
    f"Supervised classifier accuracy: "
    f"{supervised_accuracy:.2f}%"
)

print("\nIsolation Forest performance:")

for device in devices:

    device_results = all_results_df[
        all_results_df["actual_device"] == device
    ]

    checked = device_results[
        device_results["anomaly_result"] != "Not checked"
    ]

    if len(checked) == 0:

        print(
            f"{device}: No data"
        )

        continue


    true_negative = (
        (checked["actual_traffic"] == "benign") &
        (checked["anomaly_result"] == "Normal")
    ).sum()

    false_positive = (
        (checked["actual_traffic"] == "benign") &
        (checked["anomaly_result"] == "Anomaly")
    ).sum()

    true_positive = (
        (checked["actual_traffic"] == "attack") &
        (checked["anomaly_result"] == "Anomaly")
    ).sum()

    false_negative = (
        (checked["actual_traffic"] == "attack") &
        (checked["anomaly_result"] == "Normal")
    ).sum()


    benign_total = (
        true_negative +
        false_positive
    )

    attack_total = (
        true_positive +
        false_negative
    )


    if benign_total > 0:

        fpr = (
            false_positive /
            benign_total *
            100
        )

    else:

        fpr = 0


    if attack_total > 0:

        tpr = (
            true_positive /
            attack_total *
            100
        )

    else:

        tpr = 0


    print(
        f"{device}: "
        f"FPR={fpr:.2f}%, "
        f"TPR={tpr:.2f}%, "
        f"FP={false_positive}, "
        f"FN={false_negative}"
    )


print("\n========================================")
print("ALL BATCHES TEST COMPLETE")
print("========================================")