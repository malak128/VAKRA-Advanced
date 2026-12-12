#!/usr/bin/env bash
# Stepped capacity test. Usage: bash deploy/loadtest/run_step_test.sh https://YOUR-SERVICE-URL
set -euo pipefail
HOST=${1:?give the service URL}
OUT=deploy/loadtest/results/step_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
locust -f deploy/loadtest/locustfile.py --host "$HOST" --headless \
  --csv "$OUT/locust" --csv-full-history --html "$OUT/report.html" --only-summary
python deploy/loadtest/plot_results.py "$OUT" --slo-ms "${SLO_MS:-1000}"
