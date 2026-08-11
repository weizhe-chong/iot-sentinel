# Chosen IoT devices are TP-Link Tapo Camera, LIFX Lightbulb, and Amazon Plug

import pandas as pd
import numpy as np
from pathlib import Path

# Directory containing benign and attack CSV dataset files
benign_dataset_dir = r"C:\Users\Joon\OneDrive\Desktop\Degree\Year 3 Sem 2\FIT3164\CIC-IoT-DIAD2024\Behaviour Based Feature\Benign"
attack_dataset_dir = r"C:\Users\Joon\OneDrive\Desktop\Degree\Year 3 Sem 2\FIT3164\CIC-IoT-DIAD2024\Behaviour Based Feature\Attacks"

# Devices to keep
selected_devices = ['TP-Link Tapo Camera', 'LIFX Lightbulb', 'Amazon Plug']


def filter_files(directory_or_files, selected_devices, include_dst=False, pattern='*.csv', verbose=True):
    """Parse CSV files and return rows where `selected_devices` appear.

    Parameters
    - directory_or_files: directory path, single file path, glob pattern, or list of file paths
    - selected_devices: iterable of device identifiers to match (values in src/dst columns)
    - include_dst: if True, keep rows where device appears in `dst` as well as `src`
    - pattern: glob pattern to find CSV files when a directory is provided

    Returns a combined pandas DataFrame with an added `device` column (which device matched)
    and `source_file` column indicating which file the row came from.
    """
    files = []
    if isinstance(directory_or_files, (str, Path)):
        p = Path(directory_or_files)
        if p.is_dir():
            files = list(p.rglob(pattern))
        elif p.is_file():
            files = [p]
        else:
            # treat as glob pattern relative to cwd
            files = list(Path('.').glob(directory_or_files))
    elif isinstance(directory_or_files, (list, tuple)):
        files = [Path(f) for f in directory_or_files]
    else:
        raise ValueError("directory_or_files must be a dir path, file path, glob, or list of files")

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            if verbose:
                print(f"Skipping {f}: {e}")
            continue

        # Find best matching src/dst column names (case-insensitive)
        cols_lower = {c.lower(): c for c in df.columns}
        src_col = None
        dst_col = None
        for name in ('src_mac', 'src ip', 'src_ip'):
            if name in cols_lower:
                src_col = cols_lower[name]
                break
        for name in ('dst_mac', 'dst ip', 'dst_ip'):
            if name in cols_lower:
                dst_col = cols_lower[name]
                break

        if src_col is None:
            if verbose:
                print(f"file {f} has no src-like column, skipping")
            continue
        if dst_col is None:
            # ensure dst column exists so vectorized code can run
            df['dst_mac'] = None
            dst_col = 'dst_mac'

        mask_src = df[src_col].isin(selected_devices)
        if include_dst:
            mask_dst = df[dst_col].isin(selected_devices)
            mask = mask_src | mask_dst
        else:
            mask = mask_src

        df_filtered = df[mask].copy()
        # Vectorized device label: prefer src match, otherwise dst match
        df_filtered['device'] = np.where(df_filtered[src_col].isin(selected_devices),
                                         df_filtered[src_col],
                                         np.where(df_filtered[dst_col].isin(selected_devices), df_filtered[dst_col], None))
        df_filtered['source_file'] = str(f)
        dfs.append(df_filtered)
        if verbose:
            print(f"Processed {f}: kept {len(df_filtered)} rows")

    if dfs:
        combined = pd.concat(dfs, ignore_index=True)
    else:
        combined = pd.DataFrame()
    return combined


if __name__ == '__main__':
    # Example usage: include both source and destination matches
    # # Benign
    # combined = filter_files(benign_dataset_dir, selected_devices, include_dst=True)
    # output_path = Path(__file__).with_name('filtered_benign_devices.csv')
    # combined.to_csv(output_path, index=False)
    
    # Attack
    combined = filter_files(attack_dataset_dir, selected_devices, include_dst=True)
    output_path = Path(__file__).with_name('filtered_attack_devices.csv')
    combined.to_csv(output_path, index=False)
    
    print(f'Saved filtered dataset to: {output_path}')
    print(combined.shape)
    if not combined.empty and 'device' in combined.columns:
        print(combined['device'].value_counts())
    print(combined.head(30))