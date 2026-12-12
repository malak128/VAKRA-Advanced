#!/usr/bin/env bash
# Failure test: steady load, switch the MODEL OFF at 60 s, back ON at 120 s.
# The API must keep answering (source=fallback) with <1% errors.
# Usage: ADMIN_TOKEN=... bash deploy/loadtest/run_failure_test.sh https://YOUR-SERVICE-URL
set -euo pipefail
HOST=${1:?give the service URL}
: "${ADMIN_TOKEN:?set ADMIN_TOKEN}"
USERS=${USERS:-50}
OUT=deploy/loadtest/results/failure_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
( sleep 60;  curl -s -X POST -H "X-Admin-Token: $ADMIN_TOKEN" "$HOST/admin/model/off"; echo " <- model OFF at 60s" | tee -a "$OUT/events.txt"
  sleep 60;  curl -s -X POST -H "X-Admin-Token: $ADMIN_TOKEN" "$HOST/admin/model/on";  echo " <- model ON at 120s"  | tee -a "$OUT/events.txt" ) &
STEPS="$USERS" STEP_SECONDS=180 locust -f deploy/loadtest/locustfile.py --host "$HOST" --headless \
  --csv "$OUT/locust" --csv-full-history --html "$OUT/report.html" --only-summary
wait
python deploy/loadtest/plot_results.py "$OUT" --failure
