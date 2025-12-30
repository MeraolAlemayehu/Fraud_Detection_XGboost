"""Central settings. Author: Meraol Alemayehu"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions.csv.gz"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SEED = 42
CATEGORIES = ["grocery", "fuel", "restaurant", "travel", "electronics",
              "online_retail", "gaming", "cash_withdrawal"]
CHANNELS = ["pos", "online", "atm"]

# Business costs used to choose the decision threshold
REVIEW_COST = 5.0       # cost of one analyst review
CHARGEBACK_FEE = 15.0   # extra cost of a missed fraud, on top of the amount

# Time-ordered split: train | validation | calibration | test
SPLITS = (0.60, 0.75, 0.85, 1.00)
