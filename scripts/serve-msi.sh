#!/bin/bash
# Build spile, host Qwen4-35B-A3B on the MSI laptop (lakshaya-gpt, RTX 3050),
# forward it to a local port here, wait for health, then run live completions.
# Idempotent: existing spile-serve and port-forward are restarted.
# Env knobs: SPILE_PORT (8080 remote), SPILE_FWD_PORT (18096 local),
# SPILE_CTX (65536), SPILE_CUDA_DELTA_MB (1536; 0=off — prefix snapshots capture GPU delta state since wave22, verified restore with delta resident),
# SPIKE_CUDA_HEAD_MB (768; 0=off — CUDA lm-head residency, measured +16% decode, ids
# identical; see docs/FRD.md R3.4/evidence). SPILE_CUDA_ATTN_MB stays off: the
# attention projections of this GGUF are BF16 and CudaAttn refuses them.
# SPILE_QUANT_ACT (empty/off by default): pass-through to the engine's
# int8-quantized-activation dots for the Q8_0/Q6_K/Q5_K matvecs. Numerics drift
# (token-level ids can diverge); set =1 to opt in. Default leaves it unset.
# SPILE_SERVE_CACHE_MB (0): expert cache for serve. Measured on the 3050
# (2026-12-16, same box/binary, interleaved): serve decode with the engine's
# 1024 MiB default was 7.1-7.8 tok/s vs 9.1-9.3 tok/s at 0 — the cache costs
# ~20% decode on this box (same direction as the wave-13 sweep). Default 0.
# SPILE_PREFILL_CHUNK (64): batched-prefill step. Measured at this script's own
# serve thread count (6) on a 512-token prefill, spile-w26e, two interleaved
# rounds with the order reversed: chunk 64 = 13.26 / 10.54 tok/s, 256 =
# 9.79 / 9.80, 512 = 9.24 / 9.24 — 64 wins and all three are bit-exact (same
# 513 ids). The 1.28x chunk-256 win measured at 12 threads does not transfer,
# so 64 stays the default; override only with your own measurement.
set -eu

cd "$(dirname "$0")/.."
export CUDA_HOME="${CUDA_HOME:-/opt/cuda}" CARGO_BUILD_JOBS=2
SSH_CFG="${SPILE_SSH_CONFIG:-$HOME/.hermes/cache/scratch/spile.ssh}"
REMOTE_HOST="${SPILE_REMOTE_HOST:-lakshaya-gpt}"
PORT="${SPILE_PORT:-8080}"
FWD_PORT="${SPILE_FWD_PORT:-18096}"
CTX="${SPILE_CTX:-65536}"
CUD="${SPILE_CUDA_DELTA_MB:-1536}"
HEAD="${SPIKE_CUDA_HEAD_MB:-768}"
BIN="${TMPDIR:-/tmp}/spile-serve"
FWD_PID_FILE="${TMPDIR:-/tmp}/spile-fwd.pid"
MODEL="$HOME/Models/turbofit/weights/IQ3_XXS/Qwen4-35B-A3B-IQ3_XXS.gguf"
LOG="$HOME/.cache/spile-bench/spile-serve.log"
LOCAL="http://127.0.0.1:$FWD_PORT"

echo "building spile (release, --features cuda)..."
cargo build -q --release --features cuda
strip -o "$BIN" target/release/spile
ssh -F "$SSH_CFG" "$REMOTE_HOST" 'pkill -x spile-serve 2>/dev/null || true; sleep 1'
scp -q -F "$SSH_CFG" "$BIN" "$REMOTE_HOST:.cache/spile-bench/spile-serve"

echo "starting spile serve on $REMOTE_HOST..."
ssh -F "$SSH_CFG" "$REMOTE_HOST" "
set -eu
mkdir -p ~/.cache/spile-bench
setsid nohup nice -n 10 env LD_LIBRARY_PATH=/opt/cuda/lib64 SPILE_KV=f16 RAYON_NUM_THREADS=${SPILE_THREADS:-6} SPILE_QUANT_ACT=${SPILE_QUANT_ACT:-} SPILE_PREFIX_MIN=${SPILE_PREFIX_MIN:-1024} SPILE_SERVE_MAX_SECS=${SPILE_SERVE_MAX_SECS:-3600} SPILE_PREFILL_CHUNK=${SPILE_PREFILL_CHUNK:-64} SPILE_CUDA_DELTA_MB=$CUD SPILE_CUDA_MB=${SPIKE_CUDA_HEAD_MB:-768} ~/.cache/spile-bench/spile-serve serve '$MODEL' --host 0.0.0.0 --port $PORT --ctx $CTX --expert-cache-mb ${SPILE_SERVE_CACHE_MB:-0} > '$LOG' 2>&1 < /dev/null &
echo \$! > ~/.cache/spile-bench/spile-serve.pid
for i in \$(seq 1 60); do
  curl -fsS http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS http://127.0.0.1:$PORT/health
echo
"

echo "forwarding localhost:$FWD_PORT -> $REMOTE_HOST:$PORT..."
if [ -f "$FWD_PID_FILE" ]; then
  kill "$(cat "$FWD_PID_FILE")" 2>/dev/null || true
  sleep 1
fi
setsid nohup ssh -F "$SSH_CFG" -o ExitOnForwardFailure=yes -N -L "$FWD_PORT:127.0.0.1:$PORT" "$REMOTE_HOST" >/dev/null 2>&1 < /dev/null &
echo $! > "$FWD_PID_FILE"
for i in $(seq 1 15); do
  curl -fsS "http://127.0.0.1:$FWD_PORT/health" >/dev/null 2>&1 && break
  sleep 2
done

echo "--- health from here ($LOCAL) ---"
curl -fsS "$LOCAL/health"
echo

echo "--- live completion from here (spile serve /completion) ---"
curl -fsS "$LOCAL/completion" \
  -d '{"prompt":"Once upon a time","n_predict":48,"temperature":0}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["content"]); t=d.get("timings",{}); print("predicted: %.2f tok/s (%s tokens, %.0f ms)" % (t.get("predicted_per_second",0), t.get("predicted_n"), t.get("predicted_ms",0)))'

echo "--- live chat completion from here (/v1/chat/completions) ---"
curl -fsS "$LOCAL/v1/chat/completions" \
  -d '{"model":"qwen4-local","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":32,"temperature":0}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"]); print("usage:", d.get("usage"))'
