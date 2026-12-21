"""Project settings in one place. Change values here, not inside the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

SEED = 42

# Churn ("lapse") definition, see src/features.py
OBSERVATION_WEEKS = 12   # a household is "at risk" if it bought at least once in the last 12 weeks
PREDICTION_WEEKS = 8     # churn = 1 if it does not buy in the next 8 weeks
SNAPSHOT_STEP = 8        # one snapshot every 8 weeks, so label windows never overlap
FIRST_CUTOFF = 30        # earlier weeks are still "warming up" (households are still appearing)

# Time-based split over the snapshot cutoff weeks: train = 30 .. 78, validation = 86, test = 94
VALID_CUTOFF = 86   # choose each model's settings here (the models only learn from the earlier snapshots)
TEST_CUTOFF = 94    # report the final result here, once

# Model used by src/predict.py. On the validation week logistic regression and random forest tie (their bootstrap
# intervals overlap) and their probabilities are equally well calibrated, so we keep the simpler one: its
# coefficients explain the risk directly. The test week later confirmed the tie. See notebook 02.
FINAL_MODEL = "logistic"

TOP_FRACTION = 0.10      # assumed budget: we can send a coupon to 10% of at-risk households
