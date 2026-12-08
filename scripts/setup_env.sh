#!/usr/bin/env bash
# One-time, sudo-free environment setup (Linux or WSL2):
#   * Temurin JDK 17 (Spark 4 requirement)          -> $FRAUD_RUNTIME/.tools/jdk
#   * Apache Hadoop 3.4.1 (HDFS, pseudo-distributed) -> $FRAUD_RUNTIME/.tools/hadoop
#   * Python 3.12 venv with PySpark 4.0 + ML stack   -> $FRAUD_RUNTIME/.venv
# FRAUD_RUNTIME is the project folder on plain Linux, and ~/.local/share/healthcare-fraud-bda
# when the project lives on a Windows drive under WSL (see scripts/env.sh).
set -euo pipefail
source "$(dirname "$0")/env.sh"
ROOT="$PROJECT_ROOT"
TOOLS="$FRAUD_RUNTIME/.tools"
VENV="$FRAUD_RUNTIME/.venv"
mkdir -p "$TOOLS"
cd "$TOOLS"

HADOOP_VER=3.4.1
# Amazon Corretto 17 (OpenJDK 17). Adoptium's GitHub-hosted binary was ~100x slower on some networks;
# set JDK_URL to swap the distribution.
JDK_URL="${JDK_URL:-https://corretto.aws/downloads/latest/amazon-corretto-17-x64-linux-jdk.tar.gz}"
HADOOP_URL="https://dlcdn.apache.org/hadoop/common/hadoop-${HADOOP_VER}/hadoop-${HADOOP_VER}-lean.tar.gz"

if [ ! -x "$TOOLS/jdk/bin/java" ]; then
  echo ">> Downloading JDK 17 (Corretto)"
  curl -fsSL -C - -o jdk17.tar.gz "$JDK_URL"
  mkdir -p jdk && tar -xzf jdk17.tar.gz -C jdk --strip-components=1 && rm jdk17.tar.gz
fi

if [ ! -x "$TOOLS/hadoop/bin/hdfs" ]; then
  echo ">> Downloading Hadoop ${HADOOP_VER} (lean)"
  curl -fsSL -C - -o hadoop.tar.gz "$HADOOP_URL"
  mkdir -p hadoop && tar -xzf hadoop.tar.gz -C hadoop --strip-components=1 && rm hadoop.tar.gz
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo ">> Creating Python 3.12 venv"
  if python3.12 -c "import ensurepip" 2>/dev/null; then
    python3.12 -m venv "$VENV"
  else
    # Ubuntu without the python3.12-venv package (and no sudo): bootstrap pip ourselves.
    python3.12 -m venv --without-pip "$VENV"
    curl -fsSL -o "$TOOLS/get-pip.py" https://bootstrap.pypa.io/get-pip.py
    "$VENV/bin/python" "$TOOLS/get-pip.py" -q && rm "$TOOLS/get-pip.py"
  fi
fi
"$VENV/bin/python" -m pip install -q --upgrade pip
"$VENV/bin/python" -m pip install -q -r "$ROOT/requirements.txt"
echo ">> Done (runtime in $FRAUD_RUNTIME). Run:  source scripts/env.sh"
