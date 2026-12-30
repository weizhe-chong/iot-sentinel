from pathlib import Path
import pandas as pd
from src.data.util_data_cleaning import (remove_cols_with_none, 
                                remove_identification_cols, remove_high_missing_cols)

DATA_DIR = Path().resolve() / 'data'
FILTERED_DIR = DATA_DIR / 'filtered'

df_filtered = pd.read_csv(FILTERED_DIR / 'benign_filtered.csv')
without_none = remove_cols_with_none(df_filtered)
without_iden = remove_identification_cols(without_none)
df_processed = remove_high_missing_cols(without_iden)

df_processed.to_csv(DATA_DIR / 'processed' / 'benign_processed.csv', index=False)
