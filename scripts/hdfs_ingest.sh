#!/usr/bin/env bash
# Put the raw Kaggle CSVs into HDFS under /fraud/raw. Train_* carries the labels; the Test_* claim files
# (no labels) are used only as extra, label-free network context for the graph.
set -euo pipefail
source "$(dirname "$0")/env.sh"
hdfs dfs -mkdir -p /fraud/raw
for f in Train-1542865627584.csv Train_Beneficiarydata-1542865627584.csv \
         Train_Inpatientdata-1542865627584.csv Train_Outpatientdata-1542865627584.csv \
         Test_Inpatientdata-1542969243754.csv Test_Outpatientdata-1542969243754.csv; do
  hdfs dfs -put -f - "/fraud/raw/$f" < "$FRAUD_RAW_CSV_DIR/$f"   # stdin: local paths with spaces break hdfs put
done
hdfs dfs -ls -h /fraud/raw
