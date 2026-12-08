# Source me:  source scripts/env.sh   (Linux, or WSL2 on Windows)
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT="$_ROOT"

# Runtime (venv, JDK, Hadoop, HDFS blocks, logs). When the code sits on a Windows drive under WSL
# (/mnt/c/...), keep the runtime on WSL's native ext4 filesystem: much faster, and HDFS needs POSIX
# permissions that NTFS mounts don't provide.
if [[ "$_ROOT" == /mnt/* ]]; then
  export FRAUD_RUNTIME="${FRAUD_RUNTIME:-$HOME/.local/share/healthcare-fraud-bda}"
else
  export FRAUD_RUNTIME="${FRAUD_RUNTIME:-$_ROOT}"
fi
export JAVA_HOME="$FRAUD_RUNTIME/.tools/jdk"
export HADOOP_HOME="$FRAUD_RUNTIME/.tools/hadoop"
export HADOOP_CONF_DIR="$_ROOT/conf/hadoop"
export HADOOP_LOG_DIR="$FRAUD_RUNTIME/.tools/logs"
export HADOOP_PID_DIR="$FRAUD_RUNTIME/.tools/pids"
export HADOOP_HEAPSIZE_MAX=1g
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$FRAUD_RUNTIME/.venv/bin:$PATH"
export PYSPARK_PYTHON="$FRAUD_RUNTIME/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="$FRAUD_RUNTIME/.venv/bin/python"
export PYTHONPATH="$_ROOT/src:${PYTHONPATH:-}"

# Data. Raw CSVs: <project>/data/raw if present, else ~/Downloads/...; override with FRAUD_RAW_CSV_DIR.
# Pipeline storage: HDFS once it is up; set FRAUD_DATA_ROOT=file:///some/dir to run without HDFS.
export FRAUD_DATA_ROOT="${FRAUD_DATA_ROOT:-hdfs://localhost:9000/fraud}"
if [ -z "${FRAUD_RAW_CSV_DIR:-}" ]; then
  # the folder under data/raw that actually holds the Kaggle files (Kaggle zips unpack into archive/)
  _LBL=$(find "$_ROOT/data/raw" -maxdepth 2 -name "Train-1542865627584.csv" 2>/dev/null | head -1)
  if [ -n "$_LBL" ]; then export FRAUD_RAW_CSV_DIR="$(dirname "$_LBL")"
  else export FRAUD_RAW_CSV_DIR="$HOME/Downloads/ResearchContext/healthcare-provider-fraud-detection-analysis"; fi
fi

# Spark resources: leave 2 cores and half the RAM for the OS / HDFS / Python workers.
_CORES=$(nproc)
_MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
export SPARK_MASTER="${SPARK_MASTER:-local[$(( _CORES > 4 ? _CORES - 2 : _CORES ))]}"
export SPARK_DRIVER_MEMORY="${SPARK_DRIVER_MEMORY:-$(( _MEM_GB / 2 > 3 ? _MEM_GB / 2 : 3 ))g}"

# GPU: claim-level XGBoost-on-Spark goes to CUDA when an NVIDIA GPU is visible (WSL2 passes it through).
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  export FRAUD_USE_GPU="${FRAUD_USE_GPU:-1}"
else
  export FRAUD_USE_GPU="${FRAUD_USE_GPU:-0}"
fi
export FRAUD_USE_GPU_PROVIDER="${FRAUD_USE_GPU_PROVIDER:-0}"  # provider-level models are ~4k rows: CPU is faster

export PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"
export SPARK_LOCAL_IP=127.0.0.1
export PYTHONUNBUFFERED=1
