#!/usr/bin/env bash
# End-to-end reproduction. Each stage writes CSV/JSON into results/ and logs into logs/<stage>.log.
# Usage: bash scripts/run_all.sh [stage ...]
#   stages: etl baseline1 baseline2 graph_features novelty1 novelty2_stream novelty2_essence novelty2_essence_time
#   (default: all, in this order)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs
bash scripts/hdfs_start.sh
bash scripts/hdfs_ingest.sh
declare -A TITLE=(
  [etl]="ETL (CSV on HDFS -> parquet)"
  [baseline1]="Baseline 1 (Fourkiotis & Tsadiras)"
  [baseline2]="Baseline 2 (Prova)"
  [graph_features]="Novelty 1a (GraphFrames link analysis)"
  [novelty1]="Novelty 1b (graph-enriched ensemble)"
  [novelty2_stream]="Novelty 2 (batch layer at cutoff + ID-keyed Bloom/ensemble streaming)"
  [novelty2_essence]="Novelty 2b (essence-keyed legit/fraud Bloom filters, random-shuffle stream)"
  [novelty2_essence_time]="Novelty 2b (essence-keyed legit/fraud Bloom filters, time-based stream)"
)
declare -A CMD=(
  [novelty2_essence_time]="fraud.novelty2_essence --protocol time"
)
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(etl baseline1 baseline2 graph_features novelty1 novelty2_stream novelty2_essence novelty2_essence_time)
for st in "${STAGES[@]}"; do
  echo ">> ${TITLE[$st]} [$(date +%H:%M:%S)]"
  ( time python -m ${CMD[$st]:-fraud.$st} ) > "logs/$st.log" 2>&1
done
python -m fraud.report
echo "done -> results/RESULTS.md [$(date +%H:%M:%S)]"
