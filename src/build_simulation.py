from pathlib import Path
import pandas as pd
import numpy as np

# =========================================================
# SIMULATION DATASET APPROACH
# =========================================================
#
# The simulation uses filtered benign and attack traffic
# from the three target IoT devices:
#   - TP-Link Tapo Camera
#   - LIFX Lightbulb
#   - Amazon Smart Plug
#
# First, the benign traffic is examined separately for each
# device to understand its natural traffic density over
# approximately 10-second periods.
#
# The devices have different traffic densities, so the
# simulation does not use a fixed number of observations
# for every 10-second batch.
#
# Instead:
# 1. Measure the natural 10-second traffic density.
# 2. Use the original benign traffic to form batches.
# 3. Allow each batch to contain one, two, or all devices.
# 4. Inject a small number of attack observations into
#    selected batches.
# 5. Mix attacks with benign traffic.
# 6. Keep the original ML features.
#
# This creates a simulated stream of IoT traffic rather than
# a dataset where every batch has the same number of rows.
#
# For the short dashboard demo:
#   Batch 1 = normal traffic
#   Batch 2 = Camera + Smart Plug attacks
#   Batch 3 = Lightbulb + Camera attacks
#
# This means all three supported devices have an attack
# demonstrated by the end of Batch 3.
#
# traffic_type and attack_scenario are ground-truth labels
# for checking the simulation only. They are NOT given to
# the ML models.
#
# =========================================================


# =========================================================
# PATHS
# =========================================================

# This script is inside the "src" folder.
# Go up two levels to find the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder containing the simulation input and output CSVs.
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation dataset"

# Input CSV files.
BENIGN_FILE = SIMULATION_DIR / "testing_filtered_benign_devices.csv"
ATTACK_FILE = SIMULATION_DIR / "testing_filtered_attack_devices.csv"

# Output CSV files.
#
# simulation_timeline.csv:
# Main simulation dataset containing the traffic that will
# be processed by the ML models.
#
# simulation_batch_summary.csv:
# Summary of each 10-second batch for checking the simulation.
#
# simulation_10s_traffic_stats.csv:
# Statistics showing the natural traffic density of each
# device over 10-second periods.
OUTPUT_FILE = SIMULATION_DIR / "simulation_timeline.csv"
SUMMARY_FILE = SIMULATION_DIR / "simulation_batch_summary.csv"
STATS_FILE = SIMULATION_DIR / "simulation_10s_traffic_stats.csv"


# =========================================================
# SIMULATION SETTINGS
# =========================================================

# Each simulation batch represents approximately 10 seconds.
WINDOW_SECONDS = 10

# Number of batches generated for the full simulation.
DEMO_WINDOWS = 12

# Fixed seed so the same simulation can be reproduced.
RANDOM_SEED = 42


# =========================================================
# SOURCE FILE NAME CLEANING
# =========================================================

def clean_source_name(value):
    """
    Keep only the filename without the folder path
    or .csv extension.

    Example:
    C:\\...\\BenignTraffic.csv
    -> BenignTraffic

    C:\\...\\DoS-SYN_Flood4.csv
    -> DoS-SYN_Flood4
    """
    value = str(value)
    value = value.replace("\\", "/")
    filename = Path(value).name
    return Path(filename).stem


# =========================================================
# LOAD DATA
# =========================================================

print("Loading simulation datasets...")
print(f"Benign dataset: {BENIGN_FILE}")
print(f"Attack dataset: {ATTACK_FILE}")

benign = pd.read_csv(BENIGN_FILE)
attack = pd.read_csv(ATTACK_FILE)

print(f"\nBenign shape: {benign.shape}")
print(f"Attack shape: {attack.shape}")


# =========================================================
# CLEAN SOURCE FILE NAMES
# =========================================================

# Convert the full source file paths into short filenames.
#
# Example:
# C:\\...\\BenignTraffic.csv
# -> BenignTraffic
#
# C:\\...\\DoS-SYN_Flood4.csv
# -> DoS-SYN_Flood4

for df in (benign, attack):
    if "source_file" in df.columns:
        df["source_file"] = df["source_file"].apply(
            clean_source_name
        )


# =========================================================
# CHECK REQUIRED COLUMNS
# =========================================================

required_columns = {
    "inter_arrival_time",
    "device"
}

if not required_columns.issubset(benign.columns):
    missing = required_columns - set(benign.columns)
    raise ValueError(
        f"Missing benign columns: {missing}"
    )

if not required_columns.issubset(attack.columns):
    missing = required_columns - set(attack.columns)
    raise ValueError(
        f"Missing attack columns: {missing}"
    )


# =========================================================
# CALCULATE NATURAL 10-SECOND TRAFFIC DENSITY
# =========================================================

# Create a temporary window number to measure how many
# observations naturally occur within each 10-second period.
benign["sim_window"] = np.floor(
    benign["inter_arrival_time"] / WINDOW_SECONDS
).astype(int)

stats_rows = []

for device, group in benign.groupby("device"):
    counts = group.groupby(
        np.floor(
            group["inter_arrival_time"] / WINDOW_SECONDS
        ).astype(int)
    ).size()

    stats_rows.append({
        "device": device,
        "rows": len(group),
        "active_10s_windows": len(counts),
        "mean_rows_per_active_window": round(
            counts.mean(), 2
        ),
        "median_rows_per_active_window": round(
            counts.median(), 2
        ),
        "p25": round(counts.quantile(0.25), 2),
        "p75": round(counts.quantile(0.75), 2),
        "p90": round(counts.quantile(0.90), 2),
        "max": int(counts.max())
    })

stats = pd.DataFrame(stats_rows)


# =========================================================
# SELECT DEMO WINDOWS
# =========================================================

# Use the first 12 active natural traffic windows.
# These are renamed as Batch 1, Batch 2, Batch 3, etc.
windows = sorted(
    benign["sim_window"].unique()
)[:DEMO_WINDOWS]

demo = benign[
    benign["sim_window"].isin(windows)
].copy()


# =========================================================
# ATTACK SCHEDULE
# =========================================================

# Decide which batches will contain attacks.
#
# Batch 1:
#   Normal traffic only.
#
# Batch 2:
#   One Camera attack + one Smart Plug attack.
#
# Batch 3:
#   One Lightbulb attack + one Camera attack.
#
# Therefore, all three supported devices have an attack
# demonstrated by the end of Batch 3.
#
# Later batches contain additional attack scenarios for
# testing the simulation beyond the short demo.

attack_schedule = {
    1: [],
    2: [
        "TP-Link Tapo Camera",
        "Amazon Plug"
    ],
    3: [
        "LIFX Lightbulb",
        "TP-Link Tapo Camera"
    ],
    4: [
        "LIFX Lightbulb"
    ],
    5: [
        "TP-Link Tapo Camera",
        "Amazon Plug"
    ],
    6: [],
    7: [
        "Amazon Plug"
    ],
    8: [],
    9: [
        "TP-Link Tapo Camera",
        "LIFX Lightbulb"
    ],
    10: [],
    11: [
        "Amazon Plug"
    ],
    12: [
        "TP-Link Tapo Camera"
    ]
}


# =========================================================
# RANDOM NUMBER GENERATOR
# =========================================================

rng = np.random.default_rng(RANDOM_SEED)

# Create an attack pool for each device.
pools = {
    device: group.copy()
    for device, group in attack.groupby("device")
}


# =========================================================
# BUILD SIMULATION BATCHES
# =========================================================

parts = []

for batch, win in enumerate(windows, 1):

    # -----------------------------------------------------
    # BENIGN TRAFFIC
    # -----------------------------------------------------

    # Get the normal observations for this batch.
    batch_benign = demo[
        demo["sim_window"] == win
    ].copy()

    batch_benign["traffic_type"] = "benign"
    batch_benign["simulation_batch"] = batch
    batch_benign["simulation_time"] = (
        (batch - 1) * WINDOW_SECONDS
    )
    batch_benign["attack_scenario"] = "normal"

    parts.append(batch_benign)


    # -----------------------------------------------------
    # ATTACK INJECTION
    # -----------------------------------------------------

    # Add one attack observation for each scheduled device.
    for device in attack_schedule[batch]:

        pool = pools.get(device)

        if pool is None or len(pool) == 0:
            continue

        # Exactly one attack observation is added for
        # each scheduled device.
        chosen_idx = rng.choice(
            pool.index.to_numpy(),
            size=1,
            replace=False
        )

        chosen = pool.loc[chosen_idx].copy()

        chosen["traffic_type"] = "attack"
        chosen["simulation_batch"] = batch
        chosen["simulation_time"] = (
            (batch - 1) * WINDOW_SECONDS
        )
        chosen["attack_scenario"] = device

        parts.append(chosen)


# =========================================================
# COMBINE BENIGN + ATTACK TRAFFIC
# =========================================================

simulation = pd.concat(
    parts,
    ignore_index=True
)


# =========================================================
# SHUFFLE OBSERVATIONS WITHIN EACH BATCH
# =========================================================

# Mix attack observations with normal observations so that
# attacks do not appear as a separate block.

shuffled_parts = []

for batch_number, batch_data in simulation.groupby(
    "simulation_batch",
    sort=True
):
    batch_data = batch_data.sample(
        frac=1,
        random_state=RANDOM_SEED + int(batch_number)
    )
    shuffled_parts.append(batch_data)

simulation = pd.concat(
    shuffled_parts,
    ignore_index=True
)


# Give every observation its position inside its batch.
simulation["row_in_batch"] = (
    simulation
    .groupby("simulation_batch")
    .cumcount() + 1
)


# =========================================================
# ORGANISE FINAL COLUMNS
# =========================================================

# These columns describe the simulation itself.
metadata_columns = [
    "simulation_batch",
    "simulation_time",
    "row_in_batch",
    "device",
    "traffic_type",
    "attack_scenario",
    "source_file"
]

# sim_window was only used internally to create the
# 10-second batches, so it is removed from the final CSV.
helper_columns = {
    "sim_window"
}

# Keep the simulation metadata first, followed by all
# original dataset features.
simulation = simulation[
    metadata_columns
    + [
        column
        for column in simulation.columns
        if column not in metadata_columns
        and column not in helper_columns
    ]
]


# =========================================================
# CREATE BATCH SUMMARY
# =========================================================

# This CSV is NOT used as ML input.
# It is only a quick summary showing what happens in
# each simulation batch.

summary = (
    simulation
    .groupby(
        [
            "simulation_batch",
            "simulation_time"
        ],
        as_index=False
    )
    .agg(
        total_rows=(
            "device",
            "size"
        ),
        benign_rows=(
            "traffic_type",
            lambda s: (s == "benign").sum()
        ),
        attack_rows=(
            "traffic_type",
            lambda s: (s == "attack").sum()
        ),
        devices=(
            "device",
            lambda s: ", ".join(
                sorted(set(s))
            )
        ),
        attack_devices=(
            "attack_scenario",
            lambda s: ", ".join(
                sorted(
                    set(
                        x for x in s
                        if x != "normal"
                    )
                )
            )
        )
    )
)


# =========================================================
# CREATE OUTPUT DIRECTORY
# =========================================================

SIMULATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# SAVE ALL 3 CSV FILES
# =========================================================

# 1. simulation_timeline.csv
#
# MAIN SIMULATION FILE.
# Contains the actual normal and attack traffic that will
# be processed by the supervised model and Isolation Forests.

simulation.to_csv(
    OUTPUT_FILE,
    index=False
)


# 2. simulation_batch_summary.csv
#
# SUMMARY FILE.
# Shows what each 10-second batch contains, such as the
# number of benign/attack observations and affected devices.

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# 3. simulation_10s_traffic_stats.csv
#
# TRAFFIC STATISTICS FILE.
# Shows the natural traffic amount for each device within
# 10-second windows. It helps explain how the batch sizes
# for the simulation were chosen.

stats.to_csv(
    STATS_FILE,
    index=False
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n========================================")
print("Natural 10-second traffic statistics")
print("========================================")
print(stats.to_string(index=False))

print("\n========================================")
print("Simulation batch summary")
print("========================================")
print(summary.to_string(index=False))

print("\n========================================")
print("Simulation files created")
print("========================================")
print(f"1. {OUTPUT_FILE}")
print(f"2. {SUMMARY_FILE}")
print(f"3. {STATS_FILE}")

print("\nSimulation generation complete!")