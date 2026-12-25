#!/bin/bash
# Recompute every number and figure in the paper from the harness cells, in dependency order.
# usage: KILOBOT_CELLS=/path/to/cells ./run_all.sh     (default: ../data/experiments)
# Takes a few minutes on CPU. Writes results/ and figures/; results/audit.md must report no FIX rows.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
for s in extract_r2_curves analyze_cells toy_calibrate toy_model \
         fig1_teaser fig2_credit fig3_dose fig4_capacity fig5_toy fig6_r2_curves audit_numbers; do
    echo "== $s"
    "$PY" "$s.py" > "results/$s.log"
    tail -n 1 "results/$s.log"
done
