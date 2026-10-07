"""
Builds the 4-class dataset: 3 known devices + a curated 'Unknown' class.
Reuses filter_files() from data_prep.py.

Fixes applied in this version:
  - Train/held-out split now happens at the DEVICE FAMILY level (normalized name,
    stripping unit-number suffixes like "(1)/(2)/(3)" and casing differences), so
    multiple units of the same model stay entirely on one side of the split.
    Without this, e.g. "GoSund Smart Plug WP2 (1)" in held-out and "(2)/(3)" in
    train means held-out isn't testing a genuinely novel device.
  - Unknown-train row budget is now sized relative to the known classes' actual
    total, not a flat per-device cap. A flat 4500-row cap across ~48 train
    devices produced 166k Unknown rows against ~8k known rows combined --
    a ~20x imbalance that would push the model toward always predicting Unknown.
  - Known-devices CSV path uses PROJECT_ROOT instead of a machine-specific
    absolute path, so it runs on any teammate's machine.

Outputs:
  - composed_train_pool.csv : filtered_benign_devices.csv (3 known) + capped Unknown-train sample
  - unknown_heldout.csv     : Unknown-test devices, held out entirely from training
  - device_family_split.csv : which family each device landed in, train or heldout (for review)
"""

import re
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data_prep import filter_files

RANDOM_SEED = 42
# Modification: Using my own local directory for the raw data files. - Asher
RAW_DIR = Path(r"C:\Users\Joon\OneDrive\Desktop\Degree\Year 3 Sem 2\FIT3164\CIC-IoT-DIAD2024\Behaviour Based Feature\Benign\Training")
#RAW_DIR = PROJECT_ROOT / "data" / "raw"
FILTERED_3_DEVICE_CSV = PROJECT_ROOT / "data" / "filtered_benign_devices.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DEVICE_COL = "device_mac"
TARGET_DEVICES = ['TP-Link Tapo Camera', 'LIFX Lightbulb', 'Amazon Plug']

HELDOUT_FRACTION = 0.3   # ~30% of FAMILIES (not raw devices) reserved for generalization test

# How large Unknown-train should be relative to the combined known-class total.
# 1.0 = roughly matched size; raise toward ~2-3x only if the model ends up
# over-predicting the 3 known classes instead, and re-check per-class recall either way.
UNKNOWN_TOTAL_RATIO = 1.0

MAC_PATTERN = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$", re.IGNORECASE)


def normalize_family(device_name: str) -> str:
    """Collapse unit-number suffixes and casing so e.g. 'GoSund Smart Plug WP2 (1)'
    and 'Gosund Smart Plug WP2 (2)' map to the same family."""
    name = device_name.strip().lower()
    name = re.sub(r"\s*\(\d+\)\s*$", "", name)   # strip trailing "(1)", "(2)", etc.
    name = re.sub(r"\s+", " ", name)
    return name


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


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # load the 3 known devices, which are already filtered and labeled in filtered_benign_devices.csv
    known = pd.read_csv(FILTERED_3_DEVICE_CSV, low_memory=False)
    known_total = len(known)
    print(f"Known classes total: {known_total:,} rows -> "
          f"{known[DEVICE_COL].value_counts().to_dict()}")

    # Step 1: get the list of every "other" device across all raw files
    all_devices = set()
    # Modification: Using my own local directory for the raw data files. - Asher
    for f in sorted(RAW_DIR.glob("*.csv")):
    #for f in sorted(RAW_DIR.glob("BenignTraffic*.csv")):
        all_devices.update(pd.read_csv(f, usecols=[DEVICE_COL])[DEVICE_COL].unique())
    other_devices = sorted(all_devices - set(TARGET_DEVICES))

    # flag devices labeled by raw MAC address instead of a real name, to review manually later
    raw_mac_devices = [d for d in other_devices if MAC_PATTERN.match(d)]
    if raw_mac_devices:
        print(f"\nNOTE: {len(raw_mac_devices)} devices are raw MAC addresses, not model names:")
        for d in raw_mac_devices:
            print(f"  {d}")
        print("Review these manually -- they may be unlabeled duplicates of a named device above.")

    # Step 2: group into families so multi-unit product lines stay on one side of the split. 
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

    # Step 3: split FAMILIES into train vs. held-out groups.
    # This keeps every unit of the same product on the same side of the split.
    family_names = list(families.keys())
    rng.shuffle(family_names)
    n_heldout = int(len(family_names) * HELDOUT_FRACTION)
    heldout_families = family_names[:n_heldout]
    train_families = family_names[n_heldout:]

    train_devices = [d for fam in train_families for d in families[fam]]
    heldout_devices = [d for fam in heldout_families for d in families[fam]]
    print(f"\nFamilies: {len(train_families)} train / {len(heldout_families)} held out")
    print(f"Devices:  {len(train_devices)} train / {len(heldout_devices)} held out")

    # Save the splits into CSV
    split_review = pd.concat([
        pd.DataFrame({"device": train_devices, "family": [normalize_family(d) for d in train_devices], "split": "train"}),
        pd.DataFrame({"device": heldout_devices, "family": [normalize_family(d) for d in heldout_devices], "split": "heldout"}),
    ], ignore_index=True)
    split_review.to_csv(PROCESSED_DIR / "device_family_split.csv", index=False)

    # Step 4: Work out how many rows per device to keep, ensuring Unknown doesn't dominate the 3 known classes combined.
    # --- Unknown-train: budget sized relative to the known-class total ---
    target_unknown_total = int(known_total * UNKNOWN_TOTAL_RATIO)
    rows_per_device = max(1, target_unknown_total // len(train_devices))
    print(f"\nTarget Unknown-train total: {target_unknown_total:,} rows "
          f"({rows_per_device:,} rows/device across {len(train_devices)} devices)")

    # pull rows from the raw files for the train devices, then cap each device to the calculated per-device limit
    # Modification: Using my own local directory for the raw data files. - Asher
    unknown_train_raw = filter_files(RAW_DIR, train_devices, pattern="*.csv", verbose=False)
    #unknown_train_raw = filter_files(RAW_DIR, train_devices, pattern="BenignTraffic*.csv", verbose=False)
    capped = (
        unknown_train_raw.groupby(DEVICE_COL, group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), rows_per_device), random_state=RANDOM_SEED))
    )
    capped[DEVICE_COL] = "Unknown"  # relabel to Unknown
    print(f"Unknown-train rows after per-device cap: {len(capped):,}")

    # combine the known devices with the capped Unknown-train sample, and save to CSV
    composed_train_pool = pd.concat([known, capped], ignore_index=True)
    composed_train_pool.to_csv(PROCESSED_DIR / "composed_train_pool.csv", index=False)
    print(f"composed_train_pool.csv written: {len(composed_train_pool):,} rows, "
          f"classes: {composed_train_pool[DEVICE_COL].value_counts().to_dict()}")

    # Step 5: build the held-out set from the devices set aside in Step 3
    # This will not be touched by the training process
    # --- Unknown held-out: kept raw and unsampled, for the generalization check ---
    # Modification: Using my own local directory for the raw data files. - Asher
    heldout_raw = filter_files(RAW_DIR, heldout_devices, pattern="*.csv", verbose=False)
    #heldout_raw = filter_files(RAW_DIR, heldout_devices, pattern="BenignTraffic*.csv", verbose=False)
    heldout_raw[DEVICE_COL] = "Unknown"
    heldout_raw.to_csv(PROCESSED_DIR / "unknown_heldout.csv", index=False)
    print(f"unknown_heldout.csv written: {len(heldout_raw):,} rows from {len(heldout_devices)} unseen devices")


if __name__ == "__main__":
    # exploration()
    main()