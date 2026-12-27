from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
LABELS_DIR = EVAL_DIR / "labels"

ACCOUNTS_CSV = ROOT / "accounts.csv"
TRANSFERS_CSV = ROOT / "transfers.csv"

# Thresholds (INR)
THRESHOLD_10K = 10_000
THRESHOLD_HIGH = 50_000
THRESHOLD_CTR = 1_000_000  # PMLA CTR reference

# Time windows
WINDOW_MINUTES = 60
ROUNDTRIP_HOURS = 48

# Reproducibility & Split
SEED = 7
TEST_RING_COUNT = 4
FREEZE_TOP_K = 2

# 24 numeric features (generalizable to unseen rings)
FEATURE_COLS = [
    "out_degree", "in_degree",
    "out_amount", "in_amount",
    "passthrough_ratio",
    "below_10k_count", "below_high_count",
    "structuring_score",
    "device_shared_count", "ip_shared_count",
    "fast_passthrough_count",
    "is_dormant_hard", "dormancy_score",
    "unique_senders", "unique_receivers",
    "fan_in_score", "velocity_score",
    "in_cycle", "cycle_count",
    "betweenness",
    "cluster_size", "cluster_density",
    "beneficiary_fanin_count",
    "roundtrip_within_48h",
]