from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Data directories
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
FILTERED_DIR = DATA_DIR / 'filtered'
PROCESSED_DIR = DATA_DIR / 'processed'

# Three in-scope devices
TARGETS = ('Amazon Plug', 'LIFX Lightbulb', 'TP-Link Tapo Camera')

# ML training parameters
RANDOM_STATE = 42
TRAIN_TEMP_SPLIT = 0.3
TEST_APP_SPLIT = 0.15 / TRAIN_TEMP_SPLIT
