from pathlib import Path

import pandas as pd
import numpy as np


# =========================================================
# SIMULATION DATASET APPROACH
# =========================================================
#
# THIS SCRIPT BUILDS THE SIMULATION DATASET -> simulation_timeline.csv
# The simulation uses filtered benign and attack traffic
# from the three target IoT devices:
#   - TP-Link Tapo Camera
#   - LIFX Lightbulb
#   - Amazon Smart Plug
#
# The simulation is designed as a longer stream of traffic
# rather than only a short 12-batch demonstration.
#
# Each batch represents approximately 10 seconds.
#
# The batch size is intentionally variable:
#   - Minimum: 8 observations
#   - Maximum: 35 observations
#
# Benign observations are sampled from the full benign
# simulation dataset.
#
# Attack observations are injected into selected batches
# using different attack observations from the attack dataset.
#
# traffic_type and attack_scenario are ground-truth labels
# for checking the simulation only. They are NOT given to
# the ML models.
#
# =========================================================


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


SIMULATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "simulation dataset"
)


BENIGN_FILE = (
    SIMULATION_DIR
    / "testing_filtered_benign_devices.csv"
)


ATTACK_FILE = (
    SIMULATION_DIR
    / "testing_filtered_attack_devices.csv"
)


OUTPUT_FILE = (
    SIMULATION_DIR
    / "simulation_timeline.csv"
)


SUMMARY_FILE = (
    SIMULATION_DIR
    / "simulation_batch_summary.csv"
)


STATS_FILE = (
    SIMULATION_DIR
    / "simulation_10s_traffic_stats.csv"
)


# =========================================================
# SIMULATION SETTINGS
# =========================================================

WINDOW_SECONDS = 10

# Longer simulation
DEMO_WINDOWS = 40

# Each batch contains between 8 and 35 observations
MIN_BATCH_ROWS = 8
MAX_BATCH_ROWS = 35

RANDOM_SEED = 42


# =========================================================
# TARGET DEVICES
# =========================================================

TARGET_DEVICES = [
    "TP-Link Tapo Camera",
    "LIFX Lightbulb",
    "Amazon Plug"
]


# =========================================================
# SOURCE FILE NAME CLEANING
# =========================================================

def clean_source_name(value):
    """
    Keep only the filename without the folder path
    or .csv extension.
    """

    value = str(value)

    value = value.replace("\\", "/")

    filename = Path(value).name

    return Path(filename).stem


# =========================================================
# LOAD DATA
# =========================================================

print("Loading simulation datasets...")

print(
    f"Benign dataset: {BENIGN_FILE}"
)

print(
    f"Attack dataset: {ATTACK_FILE}"
)


benign = pd.read_csv(
    BENIGN_FILE
)


attack = pd.read_csv(
    ATTACK_FILE
)


print(
    f"\nBenign shape: {benign.shape}"
)


print(
    f"Attack shape: {attack.shape}"
)


# =========================================================
# CLEAN SOURCE FILE NAMES
# =========================================================

for df in (benign, attack):

    if "source_file" in df.columns:

        df["source_file"] = (
            df["source_file"]
            .apply(clean_source_name)
        )


# =========================================================
# CHECK REQUIRED COLUMNS
# =========================================================

required_columns = {
    "inter_arrival_time",
    "device"
}


if not required_columns.issubset(
    benign.columns
):

    missing = (
        required_columns
        - set(benign.columns)
    )

    raise ValueError(
        f"Missing benign columns: {missing}"
    )


if not required_columns.issubset(
    attack.columns
):

    missing = (
        required_columns
        - set(attack.columns)
    )

    raise ValueError(
        f"Missing attack columns: {missing}"
    )


# =========================================================
# FILTER TO TARGET DEVICES
# =========================================================

benign = benign[
    benign["device"].isin(TARGET_DEVICES)
].copy()


attack = attack[
    attack["device"].isin(TARGET_DEVICES)
].copy()


# =========================================================
# CALCULATE NATURAL 10-SECOND TRAFFIC DENSITY
# =========================================================

benign["sim_window"] = np.floor(
    benign["inter_arrival_time"]
    / WINDOW_SECONDS
).astype(int)


stats_rows = []


for device, group in benign.groupby(
    "device"
):

    counts = group.groupby(
        np.floor(
            group["inter_arrival_time"]
            / WINDOW_SECONDS
        ).astype(int)
    ).size()


    stats_rows.append({

        "device": device,

        "rows": len(group),

        "active_10s_windows": len(counts),

        "mean_rows_per_active_window": round(
            counts.mean(),
            2
        ),

        "median_rows_per_active_window": round(
            counts.median(),
            2
        ),

        "p25": round(
            counts.quantile(0.25),
            2
        ),

        "p75": round(
            counts.quantile(0.75),
            2
        ),

        "p90": round(
            counts.quantile(0.90),
            2
        ),

        "max": int(
            counts.max()
        )

    })


stats = pd.DataFrame(
    stats_rows
)


# =========================================================
# RANDOM NUMBER GENERATOR
# =========================================================

rng = np.random.default_rng(
    RANDOM_SEED
)


# =========================================================
# REMOVE MITM + HTTP FROM SIMULATION ATTACK POOL
# =========================================================
#
# IMPORTANT:
#
# These attack datasets are excluded ONLY from the
# dashboard simulation.
#
# The original:
#
# testing_filtered_attack_devices.csv
#
# remains unchanged.
#
# Therefore, your proper held-out model evaluation can
# still include these attack types.
#
# =========================================================

EXCLUDED_SIMULATION_ATTACKS = {
    "mitm-arpspoofing1",
    "dos-http_flood1"
}


attack_for_simulation = attack[
    ~(
        attack["source_file"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            EXCLUDED_SIMULATION_ATTACKS
        )
    )
].copy()


print(
    "\nExcluded the following attack "
    "datasets from simulation:"
)

print(
    "  - MITM-ArpSpoofing1"
)

print(
    "  - DoS-HTTP_Flood1"
)


print(
    f"\nAttack rows available for simulation: "
    f"{len(attack_for_simulation)}"
)


# =========================================================
# SHOW REMAINING ATTACK SOURCES
# =========================================================

print(
    "\nRemaining attack sources available "
    "for simulation:"
)


print(
    sorted(
        attack_for_simulation[
            "source_file"
        ]
        .dropna()
        .unique()
        .tolist()
    )
)


# =========================================================
# CREATE BENIGN DEVICE POOLS
# =========================================================

benign_pools = {}


for device in TARGET_DEVICES:

    device_data = benign[
        benign["device"] == device
    ].copy()


    device_data = device_data.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


    benign_pools[device] = device_data


# Track which benign observation should be used next.

benign_positions = {
    device: 0
    for device in TARGET_DEVICES
}


# =========================================================
# CREATE ATTACK POOLS
# =========================================================

attack_pools = {}


for device in TARGET_DEVICES:

    device_data = attack_for_simulation[
        attack_for_simulation["device"] == device
    ].copy()


    device_data = device_data.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)


    attack_pools[device] = device_data


# Track attack observations already used.

attack_positions = {
    device: 0
    for device in TARGET_DEVICES
}


# =========================================================
# HELPER: GET BENIGN OBSERVATIONS
# =========================================================

def get_benign_rows(
    device,
    number_of_rows
):

    """
    Get benign observations from a device pool.

    Observations are used without replacement until the
    available pool is exhausted.

    If the pool is exhausted, the pool is reshuffled and
    sampling starts again.
    """

    pool = benign_pools[device]

    if len(pool) == 0:

        return pd.DataFrame()


    selected_parts = []

    remaining = number_of_rows


    while remaining > 0:

        position = benign_positions[device]

        available = len(pool) - position


        # -------------------------------------------------
        # Enough unused observations remain
        # -------------------------------------------------

        if available >= remaining:

            selected = pool.iloc[
                position:
                position + remaining
            ].copy()


            selected_parts.append(
                selected
            )


            benign_positions[device] = (
                position + remaining
            )


            remaining = 0


        # -------------------------------------------------
        # Not enough observations remain
        # -------------------------------------------------

        else:

            if available > 0:

                selected = pool.iloc[
                    position:
                ].copy()


                selected_parts.append(
                    selected
                )


                remaining -= available


            # Reshuffle the pool

            pool = pool.sample(
                frac=1,
                random_state=(
                    RANDOM_SEED
                    + device.__hash__() % 10000
                    + benign_positions[device]
                )
            ).reset_index(drop=True)


            benign_pools[device] = pool

            benign_positions[device] = 0


    if len(selected_parts) == 0:

        return pd.DataFrame(
            columns=pool.columns
        )


    return pd.concat(
        selected_parts,
        ignore_index=True
    )


# =========================================================
# HELPER: GET ATTACK OBSERVATIONS
# =========================================================

def get_attack_rows(
    device,
    number_of_rows
):

    """
    Get attack observations from a device pool.

    Attack observations are used without replacement.

    If the pool is exhausted, the pool is reshuffled so
    the simulation can continue.
    """

    pool = attack_pools[device]

    if len(pool) == 0:

        return pd.DataFrame()


    selected_parts = []

    remaining = number_of_rows


    while remaining > 0:

        position = attack_positions[device]

        available = len(pool) - position


        # -------------------------------------------------
        # Enough unused attack observations remain
        # -------------------------------------------------

        if available >= remaining:

            selected = pool.iloc[
                position:
                position + remaining
            ].copy()


            selected_parts.append(
                selected
            )


            attack_positions[device] = (
                position + remaining
            )


            remaining = 0


        # -------------------------------------------------
        # Not enough observations remain
        # -------------------------------------------------

        else:

            if available > 0:

                selected = pool.iloc[
                    position:
                ].copy()


                selected_parts.append(
                    selected
                )


                remaining -= available


            pool = pool.sample(
                frac=1,
                random_state=(
                    RANDOM_SEED
                    + device.__hash__() % 10000
                    + attack_positions[device]
                    + 5000
                )
            ).reset_index(drop=True)


            attack_pools[device] = pool

            attack_positions[device] = 0


    if len(selected_parts) == 0:

        return pd.DataFrame(
            columns=pool.columns
        )


    return pd.concat(
        selected_parts,
        ignore_index=True
    )


# =========================================================
# ATTACK SCHEDULE
# =========================================================
#
# Every 5th batch is attack-free.
#
# Every 3rd batch contains attacks from all three devices.
#
# Even batches contain Camera + Plug attacks.
#
# Remaining batches contain Camera + Lightbulb attacks.
#
# =========================================================

attack_schedule = {}


for batch in range(
    1,
    DEMO_WINDOWS + 1
):

    # -----------------------------------------------------
    # Normal-only batch
    # -----------------------------------------------------

    if batch % 5 == 1:

        attack_schedule[batch] = []


    # -----------------------------------------------------
    # All three devices
    # -----------------------------------------------------

    elif batch % 3 == 0:

        attack_schedule[batch] = [

            "TP-Link Tapo Camera",

            "LIFX Lightbulb",

            "Amazon Plug"

        ]


    # -----------------------------------------------------
    # Camera + Plug
    # -----------------------------------------------------

    elif batch % 2 == 0:

        attack_schedule[batch] = [

            "TP-Link Tapo Camera",

            "Amazon Plug"

        ]


    # -----------------------------------------------------
    # Camera + Lightbulb
    # -----------------------------------------------------

    else:

        attack_schedule[batch] = [

            "TP-Link Tapo Camera",

            "LIFX Lightbulb"

        ]


# =========================================================
# BUILD SIMULATION BATCHES
# =========================================================

parts = []


for batch in range(
    1,
    DEMO_WINDOWS + 1
):

    # =====================================================
    # DETERMINE TOTAL BATCH SIZE
    # =====================================================

    target_total_rows = rng.integers(
        MIN_BATCH_ROWS,
        MAX_BATCH_ROWS + 1
    )


    # =====================================================
    # DETERMINE ATTACK OBSERVATIONS
    # =====================================================

    scheduled_devices = attack_schedule[
        batch
    ]


    # Each scheduled device receives either
    # 1 or 2 attack observations.

    attack_counts = {}

    total_attack_rows = 0


    for device in scheduled_devices:

        count = int(
            rng.integers(
                1,
                3
            )
        )


        attack_counts[device] = count

        total_attack_rows += count


    # -----------------------------------------------------
    # Make sure there is enough room for attacks
    # -----------------------------------------------------

    if total_attack_rows > (
        MAX_BATCH_ROWS - MIN_BATCH_ROWS
    ):

        excess = (
            total_attack_rows
            - (MAX_BATCH_ROWS - MIN_BATCH_ROWS)
        )


        for device in reversed(
            scheduled_devices
        ):

            while (
                excess > 0
                and attack_counts[device] > 1
            ):

                attack_counts[device] -= 1

                total_attack_rows -= 1

                excess -= 1


    # =====================================================
    # DETERMINE BENIGN ROW COUNT
    # =====================================================

    benign_row_count = (
        target_total_rows
        - total_attack_rows
    )


    # Ensure enough benign observations remain.

    if benign_row_count < MIN_BATCH_ROWS:

        benign_row_count = MIN_BATCH_ROWS

        target_total_rows = (
            benign_row_count
            + total_attack_rows
        )


    # Ensure the total does not exceed maximum.

    if target_total_rows > MAX_BATCH_ROWS:

        benign_row_count -= (
            target_total_rows
            - MAX_BATCH_ROWS
        )


        target_total_rows = (
            benign_row_count
            + total_attack_rows
        )


    # =====================================================
    # BENIGN TRAFFIC
    # =====================================================

    # Ensure every batch contains benign traffic from
    # all three target devices.

    base_per_device = (
        benign_row_count
        // len(TARGET_DEVICES)
    )


    remainder = (
        benign_row_count
        % len(TARGET_DEVICES)
    )


    benign_parts = []


    for device_index, device in enumerate(
        TARGET_DEVICES
    ):

        count = base_per_device


        if device_index < remainder:

            count += 1


        if count > 0:

            device_benign = get_benign_rows(
                device,
                count
            )


            benign_parts.append(
                device_benign
            )


    batch_benign = pd.concat(
        benign_parts,
        ignore_index=True
    )


    batch_benign["traffic_type"] = (
        "benign"
    )


    batch_benign["simulation_batch"] = (
        batch
    )


    batch_benign["simulation_time"] = (
        (batch - 1)
        * WINDOW_SECONDS
    )


    batch_benign["attack_scenario"] = (
        "normal"
    )


    parts.append(
        batch_benign
    )


    # =====================================================
    # ATTACK INJECTION
    # =====================================================

    for device in scheduled_devices:

        number_of_attacks = (
            attack_counts[device]
        )


        if number_of_attacks <= 0:

            continue


        pool = attack_pools.get(
            device
        )


        if pool is None or len(pool) == 0:

            continue


        chosen = get_attack_rows(
            device,
            number_of_attacks
        ).copy()


        if len(chosen) == 0:

            continue


        chosen["traffic_type"] = (
            "attack"
        )


        chosen["simulation_batch"] = (
            batch
        )


        chosen["simulation_time"] = (
            (batch - 1)
            * WINDOW_SECONDS
        )


        # The actual attack source is retained.

        chosen["attack_scenario"] = (
            chosen["source_file"]
        )


        parts.append(
            chosen
        )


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

shuffled_parts = []


for batch_number, batch_data in simulation.groupby(
    "simulation_batch",
    sort=True
):

    batch_data = batch_data.sample(
        frac=1,
        random_state=(
            RANDOM_SEED
            + int(batch_number)
        )
    )


    shuffled_parts.append(
        batch_data
    )


simulation = pd.concat(
    shuffled_parts,
    ignore_index=True
)


# =========================================================
# GIVE EACH OBSERVATION A POSITION INSIDE ITS BATCH
# =========================================================

simulation["row_in_batch"] = (
    simulation
    .groupby("simulation_batch")
    .cumcount()
    + 1
)


# =========================================================
# VERIFY BATCH SIZES
# =========================================================

batch_sizes = (
    simulation
    .groupby("simulation_batch")
    .size()
)


if (
    batch_sizes < MIN_BATCH_ROWS
).any():

    raise ValueError(
        "One or more batches contain fewer "
        f"than {MIN_BATCH_ROWS} rows."
    )


if (
    batch_sizes > MAX_BATCH_ROWS
).any():

    raise ValueError(
        "One or more batches contain more "
        f"than {MAX_BATCH_ROWS} rows."
    )


# =========================================================
# ORGANISE FINAL COLUMNS
# =========================================================

metadata_columns = [

    "simulation_batch",

    "simulation_time",

    "row_in_batch",

    "device",

    "traffic_type",

    "attack_scenario",

    "source_file"

]


helper_columns = {
    "sim_window"
}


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
            lambda s:
                (s == "benign").sum()
        ),

        attack_rows=(
            "traffic_type",
            lambda s:
                (s == "attack").sum()
        ),

        devices=(
            "device",
            lambda s:
                ", ".join(
                    sorted(
                        set(s)
                    )
                )
        ),

        attack_devices=(
            "device",
            lambda s:
                ", ".join(
                    sorted(
                        set(

                            simulation.loc[
                                s.index,
                                "device"
                            ][

                                simulation.loc[
                                    s.index,
                                    "traffic_type"
                                ] == "attack"

                            ]

                        )
                    )
                )
        ),

        attack_scenarios=(
            "attack_scenario",
            lambda s:
                ", ".join(
                    sorted(
                        set(

                            x

                            for x in s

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
# SAVE OUTPUT FILES
# =========================================================

simulation.to_csv(
    OUTPUT_FILE,
    index=False
)


summary.to_csv(
    SUMMARY_FILE,
    index=False
)


stats.to_csv(
    STATS_FILE,
    index=False
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print(
    "\n========================================"
)

print(
    "Natural 10-second traffic statistics"
)

print(
    "========================================"
)


print(
    stats.to_string(
        index=False
    )
)


# =========================================================
# SIMULATION CONFIGURATION
# =========================================================

print(
    "\n========================================"
)

print(
    "Simulation configuration"
)

print(
    "========================================"
)


print(
    f"Number of batches: "
    f"{DEMO_WINDOWS}"
)


print(
    f"Rows per batch: "
    f"{MIN_BATCH_ROWS}-{MAX_BATCH_ROWS}"
)


print(
    f"Total simulation rows: "
    f"{len(simulation)}"
)


print(
    f"Total benign rows: "
    f"{(
        simulation["traffic_type"]
        == "benign"
    ).sum()}"
)


print(
    f"Total attack rows: "
    f"{(
        simulation["traffic_type"]
        == "attack"
    ).sum()}"
)


# =========================================================
# ATTACK OBSERVATIONS BY DEVICE
# =========================================================

print(
    "\n========================================"
)

print(
    "Attack observations by device"
)

print(
    "========================================"
)


attack_device_counts = (
    simulation[
        simulation["traffic_type"]
        == "attack"
    ]["device"]
    .value_counts()
    .reindex(
        TARGET_DEVICES,
        fill_value=0
    )
)


print(
    attack_device_counts.to_string()
)


# =========================================================
# ATTACK OBSERVATIONS BY SOURCE
# =========================================================

print(
    "\n========================================"
)

print(
    "Attack observations by source"
)

print(
    "========================================"
)


attack_source_counts = (
    simulation[
        simulation["traffic_type"]
        == "attack"
    ]["source_file"]
    .value_counts()
)


print(
    attack_source_counts.to_string()
)


# =========================================================
# SIMULATION BATCH SUMMARY
# =========================================================

print(
    "\n========================================"
)

print(
    "Simulation batch summary"
)

print(
    "========================================"
)


print(
    summary.to_string(
        index=False
    )
)


# =========================================================
# BATCH SIZE STATISTICS
# =========================================================

print(
    "\n========================================"
)

print(
    "Batch size statistics"
)

print(
    "========================================"
)


print(
    f"Minimum batch size: "
    f"{batch_sizes.min()}"
)


print(
    f"Maximum batch size: "
    f"{batch_sizes.max()}"
)


print(
    f"Mean batch size: "
    f"{batch_sizes.mean():.2f}"
)


print(
    f"Median batch size: "
    f"{batch_sizes.median():.2f}"
)


# =========================================================
# OUTPUT FILES
# =========================================================

print(
    "\n========================================"
)

print(
    "Simulation files created"
)

print(
    "========================================"
)


print(
    f"1. {OUTPUT_FILE}"
)


print(
    f"2. {SUMMARY_FILE}"
)


print(
    f"3. {STATS_FILE}"
)


print(
    "\nSimulation generation complete!"
)