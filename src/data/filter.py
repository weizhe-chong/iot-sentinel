import pandas as pd
from config import RAW_DIR, TARGETS, FILTERED_DIR

# Obtain all benign dataset filenames in sorted order for consistency
benign_datasets = sorted(file.name for file in RAW_DIR.iterdir()
                         if file.is_file())
if not benign_datasets:
    raise ValueError(f'No dataset provided in {RAW_DIR}.')

# Read all datasets to dataframes and store as list
dfs = [pd.read_csv(RAW_DIR / file) for file in benign_datasets]

# Check that device_mac column is present in either src_mac or dst_mac columns
device_mac = {'device_mac'}
dfs_keep = []
for i, df in enumerate(dfs):
    df_columns = set(df.columns)
    missing_device_mac = device_mac - df_columns
    if missing_device_mac: # device_mac column missing
        raise ValueError(f'{benign_datasets[i]} missing {device_mac} column.')

    # check that device_mac is either one of the three target devices
    device_mac_mask = df['device_mac'].isin(TARGETS)
    if not device_mac_mask.any():
        continue
    dfs_keep.append(df[device_mac_mask])

    # check that src_mac and dst_mac columns exist
    if {'src_mac', 'dst_mac'} - df_columns:
        continue
    matched = df["device_mac"].eq(df["src_mac"]) | df[
        "device_mac"].eq(df["dst_mac"])
    if not matched.all():
        bad = (~matched).sum()
        raise ValueError(f'{benign_datasets[i
            ]} has {bad} rows where device_mac is neither src_mac nor dst_mac.')
dfs = dfs_keep

# Check that all datasets have the same columns
expected = dfs[0].columns
for i, df in enumerate(dfs[1:], start=1):
    if not df.columns.equals(expected):
        missing = sorted(set(expected) - set(df.columns))
        extra = sorted(set(df.columns) - set(expected))
        raise ValueError(
            f'Column mismatch at {
                benign_datasets[i]}: missing={missing}, extra={extra}'
        )

# Combine all dataframes
combined = pd.concat(dfs, ignore_index=True)
combined.to_csv(FILTERED_DIR / 'benign_filtered.csv', index=False)
