#!/usr/bin/env bash
# Time `spile forward` on a small model: 128 tokens per run, 3 runs, median.
# Exits 0 with a note when the model is not present.
set -euo pipefail

MODEL="$HOME/Models/tinyllamas/stories15M-q4_0.gguf"

if [[ ! -f "$MODEL" ]]; then
    echo "model missing: $MODEL"
    exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/target/release/spile"
if [[ ! -x "$BIN" ]]; then
    echo "building spile (release)..." >&2
    cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
fi

# 128 token ids (well inside the model's vocabulary); -n 0 keeps the run to
# exactly 128 forward passes.
TOKENS="$(seq -s, 1 128)"

times=()
for run in 1 2 3; do
    start=$(date +%s%N)
    "$BIN" forward "$MODEL" --tokens "$TOKENS" -n 0 >/dev/null 2>&1
    end=$(date +%s%N)
    ms=$(( (end - start) / 1000000 ))
    echo "run $run: ${ms} ms" >&2
    times+=("$ms")
done

median=$(printf '%s\n' "${times[@]}" | sort -n | sed -n '2p')
echo "median: ${median} ms (128 tokens, 3 runs)"
