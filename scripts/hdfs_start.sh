#!/usr/bin/env bash
# Start a pseudo-distributed HDFS (NameNode + DataNode) without ssh/sudo.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cp -n "$HADOOP_HOME/etc/hadoop/log4j.properties" "$HADOOP_CONF_DIR/" 2>/dev/null || true
cp -n "$HADOOP_HOME/etc/hadoop/hadoop-env.sh" "$HADOOP_CONF_DIR/" 2>/dev/null || true
mkdir -p "$HADOOP_LOG_DIR" "$HADOOP_PID_DIR"
if [ ! -d "$FRAUD_RUNTIME/.tools/hdfs/namenode/current" ]; then
  hdfs namenode -format -nonInteractive -force
fi
hdfs --daemon start namenode || true
hdfs --daemon start datanode || true
for i in $(seq 1 30); do
  if hdfs dfsadmin -safemode get 2>/dev/null | grep -q "OFF"; then echo "HDFS up: hdfs://localhost:9000  (UI http://localhost:9870)"; exit 0; fi
  sleep 2
done
echo "HDFS did not leave safemode in time; check $HADOOP_LOG_DIR" >&2; exit 1
