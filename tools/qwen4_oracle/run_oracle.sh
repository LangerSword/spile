#!/bin/sh
# Regenerate the tiny reference model, run spile's forward over the same weights
# and print the stage-by-stage diff, for each variant:
#
#   full      the model as configured  (finds the first divergence)
#   last-tap  PLE conv keeps only the last tap  (what spile applies)
#   no-conv   PLE conv kernel zeroed           (isolates the conv from the rest)
#
# Usage: ./run_oracle.sh
# The python interpreter defaults to the venv holding transformers; override
# with PYTHON=/path/to/python.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here" || exit 1
py=${PYTHON:-/home/lakshaya/projects/halo-muse-gate/.venv/bin/python}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/spile-target-20}

for variant in full last-tap no-conv; do
    case $variant in
        full) dir=data ;;
        last-tap) dir=data_last_tap ;;
        no-conv) dir=data_no_conv ;;
    esac
    echo "================ $variant -> $dir"
    "$py" reference_dump.py --variant "$variant" --out "$dir" 2>&1 | grep -v '^\[transformers\]'
    cargo run --offline --release --quiet -- "$dir" || exit 1
    python3 compare.py "$dir" || true
done
