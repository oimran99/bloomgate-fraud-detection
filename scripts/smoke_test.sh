#!/usr/bin/env bash
# Smoke test of the whole pipeline: ~15 % of providers, tiny models, 6 streamed weeks.
# Outputs: hdfs:///fraud/smoke/... (or $FRAUD_DATA_ROOT/smoke), results/smoke/, logs/smoke/.
# Usage: bash scripts/smoke_test.sh [stage ...]   stages: etl baseline1 baseline2 graph_features novelty1 novelty2_stream report
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export FRAUD_SMOKE=1
mkdir -p logs/smoke
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(etl baseline1 baseline2 graph_features novelty1 novelty2_stream report)
if [[ "$FRAUD_DATA_ROOT" == hdfs://* ]]; then
  bash scripts/hdfs_start.sh >/dev/null
  hdfs dfs -test -e /fraud/raw/Test_Outpatientdata-1542969243754.csv 2>/dev/null || bash scripts/hdfs_ingest.sh >/dev/null
fi
status=0
for st in "${STAGES[@]}"; do
  t0=$(date +%s)
  if python -m "fraud.$st" > "logs/smoke/$st.log" 2>&1; then r=PASS; else r=FAIL; status=1; fi
  printf "%-16s %s  (%ss)  logs/smoke/%s.log\n" "$st" "$r" "$(( $(date +%s) - t0 ))" "$st"
  [ "$r" = FAIL ] && { grep -E "Error|Exception|Traceback" "logs/smoke/$st.log" | tail -5; break; }
done
exit $status
