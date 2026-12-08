"""Central configuration. Everything path-like can be overridden via env vars (see scripts/env.sh)."""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
IS_WINDOWS = os.name == "nt"


def to_uri(path) -> str:
    """Local path -> URI Spark/Hadoop accept on Linux (file:///home/..) and Windows (file:///C:/..)."""
    p = str(path)
    if "://" in p:
        return p
    p = p.replace("\\", "/")
    return f"file:///{p.lstrip('/')}" if IS_WINDOWS else f"file://{p}"


# Storage root: HDFS when the pseudo-distributed cluster is running, local FS otherwise.
# On Windows the runtime scripts point this at a space-free folder (Spark/Hadoop dislike spaces in paths).
DATA_ROOT = to_uri(os.environ.get("FRAUD_DATA_ROOT", PROJECT_ROOT / "data"))
RAW_CSV_DIR = os.environ.get(
    "FRAUD_RAW_CSV_DIR",
    str(Path.home() / "Downloads/ResearchContext/healthcare-provider-fraud-detection-analysis"),
)

# When data lives on HDFS, raw CSVs are expected under <root>/raw (scripts/hdfs_ingest.sh).
RAW_DIR = f"{DATA_ROOT}/raw" if DATA_ROOT.startswith("hdfs://") else to_uri(RAW_CSV_DIR)
# Smoke mode (FRAUD_SMOKE=1): the ETL keeps ~15 % of providers (hash-sampled, all their claims) and every
# model is shrunk, so the whole pipeline runs in minutes. All outputs go to separate smoke/ locations.
SMOKE = os.environ.get("FRAUD_SMOKE", "0") == "1"
SMOKE_PROVIDER_PCT = int(os.environ.get("FRAUD_SMOKE_PROVIDER_PCT", "15"))
_OUT_ROOT = f"{DATA_ROOT}/smoke" if SMOKE else DATA_ROOT

PARQUET_DIR = f"{_OUT_ROOT}/parquet"
MODEL_DIR = f"{_OUT_ROOT}/models"
STREAM_DIR = f"{_OUT_ROOT}/stream"

RAW_FILES = {
    "labels": "Train-1542865627584.csv",
    "beneficiary": "Train_Beneficiarydata-1542865627584.csv",
    "inpatient": "Train_Inpatientdata-1542865627584.csv",
    "outpatient": "Train_Outpatientdata-1542865627584.csv",
    # Kaggle "Test" split: same schema, NO fraud labels. Used only as extra (label-free) network context.
    "test_inpatient": "Test_Inpatientdata-1542969243754.csv",
    "test_outpatient": "Test_Outpatientdata-1542969243754.csv",
}

# Deployment simulation (Novelty 2): everything the system knows comes from claims before this date;
# the held-out providers' claims from this date on are streamed.
DEPLOY_CUTOFF = os.environ.get("FRAUD_DEPLOY_CUTOFF", "2009-07-01")

RESULTS_DIR = PROJECT_ROOT / "results" / ("smoke" if SMOKE else "")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR = f"{_OUT_ROOT}/checkpoints"

SEED = 42
N_FOLDS = 5

# Spark resources (tuned for a laptop with ~8 GB RAM; raise on a real cluster).
SPARK_MASTER = os.environ.get("SPARK_MASTER", "local[4]")
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "3g")
# GPU switches. Claim-level XGBoost-on-Spark (450k rows) benefits from CUDA; the provider-level models
# train on ~4k rows, where GPU start-up usually costs more than it saves, so they have their own flag.
# xgboost.spark on CUDA needs NCCL, which XGBoost does not ship on Windows -> claim level stays on CPU there.
USE_GPU = os.environ.get("FRAUD_USE_GPU", "0") == "1" and not IS_WINDOWS  # Spark XGBoost (claim level)
USE_GPU_PROVIDER = os.environ.get("FRAUD_USE_GPU_PROVIDER", "0") == "1"   # XGB/CatBoost/LGBM (provider level)
GRAPHFRAMES_PACKAGE = os.environ.get("GRAPHFRAMES_PACKAGE", "io.graphframes:graphframes-spark4_2.13:0.10.0")


def parquet(name: str) -> str:
    return f"{PARQUET_DIR}/{name}"
