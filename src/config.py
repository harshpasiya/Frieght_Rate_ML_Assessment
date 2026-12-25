from pathlib import Path

# data and output paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train_test.csv"
VAL_PATH = DATA_DIR / "validation.csv"
DEC_PATH = DATA_DIR / "december_chart_inputs.csv"
EDA_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"

# Column groups
ID_COL = "load_id"
TARGET_COL = "posted_rate"
DATE_COL = "date"
CAT_COLS = ["pickup", "delivery", "equipment"]
GEO_COLS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
NUM_COLS = ["distance", "weight", "market_index", "quote_signal"]
DEC_AVAILABLE_COLS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]

