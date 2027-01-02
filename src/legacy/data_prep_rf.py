"""
Prepare the datasets used to train and check the four-class Random Forest.

The training pool contains the three known devices plus sampled traffic
labelled as "Unknown". Separate device families are held out for an
unseen-device check.

Outputs in data/processed/:
- composed_train_pool.csv: data used to train the final model
- unknown_heldout.csv: data from device families excluded from training
- device_family_split.csv: record of the family-level split
"""

import re
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Resolve project folders relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Import the shared helper that filters raw CSV files by device label.
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data_prep import filter_files

RANDOM_SEED = 42
# Folder containing the raw benign-traffic CSV files; update for your machine.
# Modification: Using my own local directory for the raw data files. - Asher
RAW_DIR = Path(r"C:\Users\Joon\OneDrive\Desktop\Degree\Year 3 Sem 2\FIT3164\CIC-IoT-DIAD2024\Behaviour Based Feature\Benign\Training")
#RAW_DIR = PROJECT_ROOT / "data" / "raw"
#FILTERED_3_DEVICE_CSV = PROJECT_ROOT / "data" / "filtered_benign_devices.csv"

# CHANGES 14/10/26 - ASHER
FILTERED_BENIGN_CSV = (
    PROJECT_ROOT / "data" / "filtered_benign_devices.csv"
)
FILTERED_ATTACK_CSV = (
    PROJECT_ROOT / "data" / "filtered_attack_devices.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DEVICE_COL = "device_mac"
TARGET_DEVICES = ['TP-Link Tapo Camera', 'LIFX Lightbulb', 'Amazon Plug']

HELDOUT_FRACTION = 0.3   # ~30% of FAMILIES (not raw devices) reserved for generalization test

# Target Unknown rows relative to the combined number of known-device rows.
UNKNOWN_TOTAL_RATIO = 1.0

MAC_PATTERN = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$", re.IGNORECASE)


# Treat numbered units and casing variants of a product as one device family.
def normalize_family(device_name: str) -> str:
    """Collapse unit-number suffixes and casing so e.g. 'GoSund Smart Plug WP2 (1)'
    and 'Gosund Smart Plug WP2 (2)' map to the same family."""
    name = device_name.strip().lower()
    name = re.sub(r"\s*\(\d+\)\s*$", "", name)   # strip trailing "(1)", "(2)", etc.
    name = re.sub(r"\s+", " ", name)
    return name


# Optional helper function to inspect how many rows are available for each device.
def exploration():
    # Total unique devices across raw files: 72
    # Devices available for 'Unknown' pool: 69
    # Row count range across them: 9 to 463361
    # Median rows per other-device: 4543
    # Modification: Using my own local directory for the raw data files. - Asher
    raw_files = sorted(RAW_DIR.glob("*.csv"))
    #raw_files = sorted(RAW_DIR.glob("BenignTraffic*.csv"))
    print(f"Raw files found: {[f.name for f in raw_files]}")

    counts = pd.Series(dtype=int)
    for f in raw_files:
        df = pd.read_csv(f, usecols=[DEVICE_COL], low_memory=False)
        counts = counts.add(df[DEVICE_COL].value_counts(), fill_value=0)

    counts = counts.astype(int).sort_values(ascending=False)
    print(f"\nTotal unique devices across raw files: {counts.shape[0]}")

    other_devices = counts.drop(labels=TARGET_DEVICES, errors="ignore")
    print(f"Devices available for 'Unknown' pool: {len(other_devices)}")
    print(f"Row count range across them: {int(other_devices.min())} to {int(other_devices.max())}")
    print(f"Median rows per other-device: {other_devices.median():.0f}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    other_devices.to_csv(PROCESSED_DIR / "other_device_counts.csv")


# Main workflow: prepare the training data and the separate held-out data.
def main():
    rng = np.random.default_rng(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # # Load the three known-device classes prepared in the earlier data-preparation step.
    # known = pd.read_csv(FILTERED_3_DEVICE_CSV, low_memory=False)
    # known_total = len(known)
    # print(f"Known classes total: {known_total:,} rows -> "
    #       f"{known[DEVICE_COL].value_counts().to_dict()}")
    
    # CHANGES 14/10/26 - ASHER
    # Load the known-device benign and attack datasets.
    benign = pd.read_csv(FILTERED_BENIGN_CSV,low_memory=False)
    attack = pd.read_csv(FILTERED_ATTACK_CSV,low_memory=False)

    # Combine benign and attack traffic for the known-device training pool.
    known = pd.concat([benign,attack],ignore_index=True)
    known_total = len(known)

    print(
        f"Known classes total: {known_total:,} rows -> "
        f"{known[DEVICE_COL].value_counts().to_dict()}"
    )
    
    # Create a separate reference-only metadata dataset.
    #
    # This does NOT modify the original filtered CSVs.
    # This dataset is NOT used for Random Forest training.

    benign_metadata = benign.copy()
    attack_metadata = attack.copy()

    benign_metadata["traffic_type"] = "benign"
    attack_metadata["traffic_type"] = "attack"

    mixed_devices_metadata = pd.concat(
        [
            benign_metadata,
            attack_metadata
        ],
        ignore_index=True
    )

    mixed_devices_metadata.to_csv(
        PROCESSED_DIR / "mixed_devices_metadata.csv",
        index=False
    )

    print(
        f"Reference metadata dataset written: "
        f"{PROCESSED_DIR / 'mixed_devices_metadata.csv'}"
    )
    # CHANGES DONE

    # 1. Collect all device labels in the raw files, excluding the three known classes.
    all_devices = set()
    # Modification: Using my own local directory for the raw data files. - Asher
    for f in sorted(RAW_DIR.glob("*.csv")):
    #for f in sorted(RAW_DIR.glob("BenignTraffic*.csv")):
        all_devices.update(pd.read_csv(f, usecols=[DEVICE_COL])[DEVICE_COL].unique())
    other_devices = sorted(all_devices - set(TARGET_DEVICES))

    # Flag labels that look like MAC addresses so they can be reviewed manually.
    raw_mac_devices = [d for d in other_devices if MAC_PATTERN.match(d)]
    if raw_mac_devices:
        print(f"\nNOTE: {len(raw_mac_devices)} devices are raw MAC addresses, not model names:")
        for d in raw_mac_devices:
            print(f"  {d}")
        print("Review these manually -- they may be unlabeled duplicates of a named device above.")


    # 2. Group related device labels so units from the same family stay together.
    # Refer to normalize_family() documentations for more information.
    families = {}
    for d in other_devices:
        families.setdefault(normalize_family(d), []).append(d)

    multi_member = {fam: members for fam, members in families.items() if len(members) > 1}
    print(f"\n{len(other_devices)} raw device labels collapsed into {len(families)} families")
    if multi_member:
        print("Families with multiple units (kept together on one side of the split):")
        for fam, members in multi_member.items():
            print(f"  {fam}: {members}")


    # 3. Split by family to keep related units out of both training and held-out sets.
    family_names = list(families.keys())
    rng.shuffle(family_names)
    n_heldout = int(len(family_names) * HELDOUT_FRACTION)
    heldout_families = family_names[:n_heldout]
    train_families = family_names[n_heldout:]

    train_devices = [d for fam in train_families for d in families[fam]]
    heldout_devices = [d for fam in heldout_families for d in families[fam]]
    print(f"\nFamilies: {len(train_families)} train / {len(heldout_families)} held out")
    print(f"Devices:  {len(train_devices)} train / {len(heldout_devices)} held out")

    # Save the split assignments so they can be reviewed later.
    split_review = pd.concat([
        pd.DataFrame({"device": train_devices, "family": [normalize_family(d) for d in train_devices], "split": "train"}),
        pd.DataFrame({"device": heldout_devices, "family": [normalize_family(d) for d in heldout_devices], "split": "heldout"}),
    ], ignore_index=True)
    split_review.to_csv(PROCESSED_DIR / "device_family_split.csv", index=False)


    # 4. Set the Unknown-row budget relative to the combined number of known-device rows.
    target_unknown_total = int(known_total * UNKNOWN_TOTAL_RATIO)
    rows_per_device = max(1, target_unknown_total // len(train_devices))
    print(f"\nTarget Unknown-train total: {target_unknown_total:,} rows "
          f"({rows_per_device:,} rows/device across {len(train_devices)} devices)")

    # Collect rows for training-side devices and sample up to the per-device limit.
    # Modification: Using my own local directory for the raw data files. - Asher
    unknown_train_raw = filter_files(RAW_DIR, train_devices, pattern="*.csv", verbose=False)
    #unknown_train_raw = filter_files(RAW_DIR, train_devices, pattern="BenignTraffic*.csv", verbose=False)
    capped = (
        unknown_train_raw.groupby(DEVICE_COL, group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), rows_per_device), random_state=RANDOM_SEED))
    )
    capped[DEVICE_COL] = "Unknown"  # Use one shared label for all these devices.
    print(f"Unknown-train rows after per-device cap: {len(capped):,}")

    # Combine known-device rows and sampled Unknown rows to create the training pool.
    composed_train_pool = pd.concat([known, capped], ignore_index=True)
    composed_train_pool.to_csv(PROCESSED_DIR / "composed_train_pool.csv", index=False)
    print(f"composed_train_pool.csv written: {len(composed_train_pool):,} rows, "
          f"classes: {composed_train_pool[DEVICE_COL].value_counts().to_dict()}")

    # 5. Collect rows from the held-out device families; these are not used for training.
    # Modification: Using my own local directory for the raw data files. - Asher
    heldout_raw = filter_files(RAW_DIR, heldout_devices, pattern="*.csv", verbose=False)
    #heldout_raw = filter_files(RAW_DIR, heldout_devices, pattern="BenignTraffic*.csv", verbose=False)
    heldout_raw[DEVICE_COL] = "Unknown"
    heldout_raw.to_csv(PROCESSED_DIR / "unknown_heldout.csv", index=False)
    print(f"unknown_heldout.csv written: {len(heldout_raw):,} rows from {len(heldout_devices)} unseen devices")


if __name__ == "__main__":
    # exploration()
    main()