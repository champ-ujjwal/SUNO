#!/usr/bin/env bash
# Smoke test of the SUNO reproducibility package: checks every code path on tiny data in a few minutes
# (CPU is enough). Numbers from a smoke run are meaningless.
#
#   export SUNO_DATA_ROOT=/path/to/Homonym18K          # folder with train/ and test/
#   bash scripts/smoke_test.sh
#
# What it runs (suno.utils.SMOKE: 12 train / 6 test images per class, 1 seed, 1 epoch, 2 steps per loop):
#   1. one tiny SUNO run (sense discovery + Eq. 9 unlearning), one baseline (GA) and the Stage-1 'Original' model
#      on ONE homonym (default bat), each evaluated (A_f / A_t / A_g), through the Table-1 driver and the engine;
#   2. a check that results.json and the LaTeX tables were written.
# Optional (SMOKE_ALL=1): the other drivers in smoke mode (CIFAR-100 is downloaded to $SUNO_CIFAR_ROOT; the
# retrieval and apple-MIA drivers need the apple exemplar folders in $SUNO_EXEMPLAR_ROOT; the LiRA driver trains
# 4 tiny shadows).
#
# Environment: SUNO_DATA_ROOT (required), SUNO_OUTPUT_ROOT (default ./outputs), SUNO_CIFAR_ROOT,
# SUNO_EXEMPLAR_ROOT, PYTHON (default python), SMOKE_HOMONYM (default bat), SMOKE_ALL (default 0).
set -euo pipefail

cd "$(dirname "$0")/.."
: "${SUNO_DATA_ROOT:?set SUNO_DATA_ROOT to the Homonym18K folder that contains train/ and test/}"
export SUNO_OUTPUT_ROOT="${SUNO_OUTPUT_ROOT:-./outputs}"
PY="${PYTHON:-python}"
HOMONYM="${SMOKE_HOMONYM:-bat}"
OUT="${SUNO_OUTPUT_ROOT}/smoke_test"

echo "== [1/2] SUNO + GA + Original on '${HOMONYM}' (Table-1 driver, --smoke)"
"$PY" scripts/table1_homonym18k.py --smoke --homonyms "${HOMONYM}" --methods original ga suno \
    --set "exemplar_folder_senses=[]" --num_workers 0 --output_dir "${OUT}/table1"

echo "== [2/2] checking outputs"
"$PY" - "${OUT}/table1" <<'PYEOF'
import json, os, sys
d = sys.argv[1]
res = json.load(open(os.path.join(d, "results.json")))
methods = {r["method"] for r in res["runs"]}
assert {"original", "ga", "suno"} <= methods, methods
for f in ("table1.tex", "table_summary.tex", "runs.jsonl", "log.txt", "config_resolved.yaml"):
    assert os.path.exists(os.path.join(d, f)), f
for m, v in res["summary"].items():
    print(f"  {m:<10} " + " ".join(f"{k}={v[k]['mean']:.3f}" for k in ("A_f", "A_t", "A_g") if k in v))
print("  smoke outputs OK:", d)
PYEOF

if [ "${SMOKE_ALL:-0}" = "1" ]; then
    echo "== [optional] other drivers in smoke mode"
    "$PY" scripts/table4_bat_bidirectional.py --smoke --methods original suno_p cliperase graddiff --num_workers 0 \
        --output_dir "${OUT}/table4"
    "$PY" scripts/table2_cifar100.py --smoke --methods original suno_p suno kl --num_workers 0 \
        --output_dir "${OUT}/table2"
    "$PY" scripts/table3_reptile.py --smoke --methods original suno emmn --num_workers 0 --output_dir "${OUT}/table3"
    "$PY" scripts/appendix_elephant_whale.py --smoke --methods pretrained original suno fisher --num_workers 0 \
        --output_dir "${OUT}/elephant_whale"
    if [ -n "${SUNO_EXEMPLAR_ROOT:-}" ] && [ -d "${SUNO_EXEMPLAR_ROOT}/apple_fruit" ] \
            && [ -d "${SUNO_EXEMPLAR_ROOT}/apple_company" ]; then
        "$PY" scripts/table5_6_retrieval.py --smoke --methods original suno ga --num_workers 0 \
            --output_dir "${OUT}/retrieval"
        "$PY" scripts/apple_mia_learned.py --smoke --methods original retrain suno --num_workers 0 \
            --output_dir "${OUT}/apple_mia_learned"
    else
        echo "   (skipping retrieval and apple MIA: \$SUNO_EXEMPLAR_ROOT/apple_fruit and/or \$SUNO_EXEMPLAR_ROOT/apple_company not found)"
    fi
    "$PY" scripts/table12_mia_lira.py --smoke --methods original suno --num_workers 0 --output_dir "${OUT}/lira"
fi
echo "== smoke test passed"
