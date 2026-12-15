# spile

A Rust inference engine for GGUF models, built to run MoE models on machines
where the weights do not fit in memory.

Named for the spile - the tap driven into a cask to draw out only what is
needed. The engine is being built around that idea: read the experts a token
touches, not the whole model.

## What works today

- GGUF v2/v3 reader: metadata (all value types), tensor table, alignment, mmap
- Quant types: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL,
  IQ4_XS
- llama-family forward pass, dense and MoE: RMSNorm, RoPE, GQA attention
  with a KV cache, SwiGLU MLP
- MoE blocks: softmax router, top-k with llama.cpp renormalization, stacked
  3D expert tensors, optional shared expert
- Qwen4 forward pass (`spile qwen4`): hyper-connection residual streams,
  Gated DeltaNet linear attention on recurrent blocks, gated full attention,
  hashed n-gram per-layer embeddings (PLE) with their dilated convolution, MoE
  experts with a byte-budgeted expert cache
- SPM and BPE tokenizers read from GGUF metadata
- mmap-backed tensors: run from a mapping instead of RAM
- AVX2 dot kernels (runtime-detected, scalar fallback), rayon row parallelism

## Parity

The CPU and Vulkan output paths have been checked against llama.cpp on a real model
(`stories15M-q4_0`), comparing raw output bytes, not text:

- greedy generation from `Once upon a time`: same completion through 64 tokens;
  in a 128-token run both Spile paths agreed but diverged from llama.cpp
- tokenizer: identical ids for all test prompts
- MoE: byte-identical on a synthetic 2-layer 4-expert GGUF, including
  byte-token output

On the real Qwen4 checkpoint greedy output tracks llama.cpp token for token
for a run, then flips where the top-2 margin is tight: llama.cpp dots against
8-bit quantized activations (its kernels' `vec_dot_type`), while spile
dequantizes the weights and multiplies exact f32, so the two engines cannot be
bit-identical. Per-stage activation dumps against `llama-eval-callback` agree
to that noise floor.

## Speed

Phase timing: `SPILE_PROFILE=1 spile forward model.gguf -p TEXT -n N`

```
profile over 135 forwards (195 ms):
  embed              0.1 ms   0.1%
  attn_proj         36.8 ms  18.8%
  attn_core         19.5 ms  10.0%
  attn_out          10.6 ms   5.4%
  ffn_norm           0.2 ms   0.1%
  ffn_router         0.0 ms   0.0%
  ffn_experts       84.1 ms  43.1%
  head              44.0 ms  22.5%
```

Measured on stories15M over the session: 1556 ms -> 195 ms (8x) from fused
dequant dots, AVX2 kernels and rayon. Numbers are for this machine; nothing is
claimed without a run.

On the real Qwen4 35B-A3B checkpoint (i5-11400H, 15 GiB RAM, 1 GiB expert
cache) `SPILE_PROFILE=1` splits one token roughly 46% attention half, 47% MoE,
6% head; generation went 0.53 -> 4.06 tok/s over one session by reusing the
fused AVX2 kernels for cached experts, row-parallelizing from 256 rows up, and
running the delta-rule heads in parallel. llama.cpp on the same box does
6.3 tok/s; the gap is the remaining scalar work (delta rule inner loops, the
expert-entry copies).

## Usage

```sh
cargo build --release

spile inspect model.gguf --metadata --tensors
spile forward model.gguf -p "Once upon a time" -n 32
spile forward model.gguf --tokens 1,9038,2501 -n 32 --ctx 512 --mmap
spile qwen4 model.gguf -p "Once upon a time" -n 32 --expert-cache-mb 4096
```

`SPILE_PROFILE=1` prints per-phase timings for the forward pass;
`SPILE_DEBUG_MARGIN=1` prints the top-2 logit margin at every step.

Internals, module by module: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Optional Vulkan output projection

```sh
CARGO_BUILD_JOBS=2 cargo build --release --features gpu
SPILE_GPU_MB=512 SPILE_PROFILE=1 target/release/spile qwen4 model.gguf -p 'Once upon a time' -n 64 --expert-cache-mb 256
```

`SPILE_GPU_MB` sets a MiB budget for packed output weights and activation,
logit and readback buffers, excluding driver overhead. Default: 0 (CPU).
Both `forward` and `qwen4` support Q8_0, Q4_0, Q6_K, F16 and F32 heads.
Look for `GPU head:` on stderr. If the matrix doesn't fit, the type isn't
supported or no Vulkan adapter is available, Spile warns and uses CPU.
Only the output projection moves; experts and attention remain on CPU.
Compare with `SPILE_GPU_MB=0`: synchronization can outweigh the savings on
small models. Qwen4 reports decode separately from prompt processing.

## Qwen4 context and stability

`SPILE_KV=f16` halves key/value storage but can change generated tokens. The
default is `f32`. Indexer pools stay in f32. `SPILE_KV_MB` (default 2048)
limits the KV and index payload, not total process RAM. Spile checks the
requested prompt and decode length before allocating it. `--ctx` is a
position ceiling, not a reservation. `--expert-cache-mb 0` reads routed
weights directly from mmap without making temporary expert copies.

Linux soak test (prints sampled anonymous RSS and system memory available):

```sh
SPILE_KV=f16 RAYON_NUM_THREADS=6 python3 scripts/soak.py target/release/spile model.gguf --tokens 256 --expert-mb 0
```

The harness stops its child below 1024 MiB available or after 600 seconds
by default. Anonymous RSS excludes file-backed weight pages. A short run
does not establish long-context stability.

## Five performance paths (all opt-in, CPU remains the default)

1. **Vulkan DeltaNet** (`SPILE_DELTA_MB=1024`, needs `--features gpu`): whole
   recurrent blocks — projections, conv history and delta state — stay on the
   GPU across tokens. Token ids matched CPU in hardware tests, but per-layer
   synchronization made it slower than CPU on both test laptops (clean remote
   run: 2.51 vs 4.69 tok/s). Placement is partial: blocks placed before an
   out-of-memory stop stay resident, the rest run on CPU. The submission path
   is now split (`run_async`/`finish`); measured breakdown on a 4096x2048 Q8_0
   projection: poll-wait is 62-80% of each synchronized call, 30 waits per
   token on this model. The split exists so a future block.rs wiring can
   overlap CPU work with the wait; the current call site still runs sync.
2. **Parallel streamed MoE**: with `--expert-cache-mb 0`, all routed experts
   run in two rayon regions (gate/up, then down) instead of one expert at a
   time; reduction stays in route order so results are unchanged.
3. **Q8 activation packing** (`SPILE_INT8=1`): experimental. It changed
   generated tokens and was not faster in tests; kept as a research switch,
   off by default.
4. **MTP drafting** (`SPILE_MTP=1`, depth via `SPILE_MTP_DEPTH`): the NextN
   block drafts from an independent KV cache; the full model verifies by
   argmax, so output ids are unchanged (depth-1: 15/25 accepted on the test
   prompt). A speculative first-block prefix is reused when the draft is
   accepted and discarded on rejection. Depth-K chaining (`SPILE_MTP_DEPTH=3`)
   is wired through the decode loop with KV rollback on mismatch and measured
   12/36 accepted with identical output ids — acceptance decays with depth
   and sequential verification is slower, so depth-K is measurement mode
   until verification is batched.
5. **Adaptive expert cache**: experts are admitted only after repeated use
   (EMA affinity per layer/expert), and the cache budget shrinks under memory
   pressure (keeping a 256 MiB reserve) and regrows slowly. The cache is
   transparent: hit or miss, results are identical.

GPU IQ expert kernels exist as a probe (`examples/expert_gpu_probe.rs`,
`--features gpu`): IQ3_XXS and IQ4_XS dequant-dot are bit-exact against the
CPU kernels, but at 512-row batches they run at 0.46-0.76x of rayon — a GPU
win needs many rows batched per dispatch, which is unverified. One expert is
1.4453 MiB packed (gate+up+down), so 512 MiB of VRAM holds ~354 experts.

The 6.3 tok/s figure in the Speed section is llama.cpp on the same box, not
a spile baseline; the previous spile baseline is the 4.06 tok/s session
recorded there.

## Optional CUDA backend (`--features cuda`)

```sh
CUDA_HOME=/opt/cuda CARGO_BUILD_JOBS=2 cargo build --release --features cuda
SPILE_CUDA_MB=768 target/release/spile qwen4 model.gguf -p "Once upon a time" -n 64
```

Kernels are NVIDIA CUDA C++ compiled at runtime with NVRTC via cudarc (no
nvcc needed; runtime libs under `CUDA_HOME`). `SPILE_CUDA_MB` budgets packed
output weights plus activation/result buffers, excluding driver overhead;
both `forward` and `qwen4` support F32/F16/Q4_0/Q8_0/Q6_K/Q5_K heads, with
automatic CPU fallback on any CUDA error. Measured honestly: on the RTX 5060
a 4096x2048 Q8_0 matvec runs end-to-end in 65 us vs 175 us through wgpu
(sync wait 48.5 us vs 140.1 us poll), and CUDA IQ3_XXS/IQ4_XS expert kernels
(`examples/cuda_expert_probe.rs`) are bit-exact vs CPU at 44.0/43.5 ns/row
kernel time locally. But the resident CUDA *head* alone does not beat the
rayon CPU head end-to-end on the RTX 3050 laptop (20.0 vs 14.9 ms/token,
identical ids) — its value is as the foundation for device-resident
DeltaNet/expert work. Green clocks matter: idle-clock 3050 numbers are
lower bounds. Recurrent blocks can also reside on CUDA
(`SPILE_CUDA_DELTA_MB=1024`, all 30 placed on the test checkpoint): correct
after fixing an f16-subnormal scale decode bug the real Q6_K weights exposed
(95% of those block scales are subnormal; fixtures with normal scales passed
while real data halved every projection). It predicts the same tokens but
still trails warm CPU on the 3050 (4.18 vs ~5.0 tok/s) — per-layer launch
and copy overhead at idle clocks. The **lm-head**, by contrast, now pays off
on CUDA: `SPILE_CUDA_MB=768` keeps the ~515 MiB Q8_0 output head resident and
measured **8.10 tok/s vs 6.96 tok/s** with a CPU head (24-step decode,
`RAYON_NUM_THREADS=6`, `--expert-cache-mb 0`, 34/34 ids identical, +16%). The
win is the head's weight traffic leaving the per-token path, and `628 MiB` of
device memory at `ctx 65536` is the whole cost. That is why
`scripts/serve-msi.sh` now launches with `SPILE_CUDA_MB=${SPIKE_CUDA_HEAD_MB:-768}`
(`0` turns it off); attention residency remains impossible for this checkpoint
because its q/k/v/o tensors are BF16 and `CudaAttn` refuses them. The Vulkan Delta's two-phase overlapped
submission (`run_overlapped`) was removed after wave-5 measurement: at the
real dt_rank the hideable CPU window (~2 us of factors, now fast after the
F32 dot fix) is smaller than the extra submit (~7 us) — a structural loss,
not noise. `run_async`/`finish` remain for any future cross-layer wiring.
Wave 4 root-caused that: the factors were never submission-bound — the F32
`beta_alpha` dot itself ran one dequantize call per multiply (115-930 us for
a 16-64 KiB row). An unrolled one-element-block fast path in `dot_row`
(F32/F16/BF16) cut it 47x and lifted warm CPU decode on the 3050 from
~5.0 to 6.76 tok/s. Two more CUDA modules landed wired-but-unintegrated:
`cuda_attention` (device-resident KV + GQA core, 15-38x the CPU attention
step in isolation on both GPUs; sparse-indexer configs are rejected to CPU
fallback) and `cuda_expert` (resident batched SwiGLU, bit-exact fixtures).
Block wiring for both is the next wave. Wave 5 landed that wiring for
attention (`SPILE_CUDA_ATTN_MB`): placement correctly refuses sparse-indexer
(QSA) blocks — which is every attention block in the real checkpoint — so
end-to-end it currently falls back to CPU there (dense fixtures measure
15-38x). The CUDA expert MoE wiring was reverted on the same evidence:
correct and token-identical, but 15-30% slower decode on the RTX 3050
(per-expert context/launch overhead); it returns only as a batched
top-k launch design. Wave 6 added the sparse path itself (pooled-key
scoring/selection on device, matching CPU `select_tokens` to ~1e-6):
placement now succeeds on the real checkpoint (10 resident layers,
token-identical), though end-to-end gain is within noise under load —
the isolated step measures 0.47ms vs 7.2ms CPU. The expert registry was
rebuilt as one shared-context batched dispatch (local 1.4-2.4x vs rayon,
remote 3050 0.44-0.51x: kernel-throughput-bound at ~7.6 GB/s, not
dispatch-bound) and stays unwired until kernels are bandwidth-optimized.
Chunked prefill landed bit-identical to sequential but measured 0.65x on
the contended 3050 (expert traffic dominates and cannot batch), so it
stays unwired pending a clean remeasure.

## Measured throughput (RTX 3050 Laptop 4 GB, Qwen4-35B-A3B-IQ3_XXS)

Every number below was measured on the MSI 3050 host with `RAYON_NUM_THREADS=6`,
`SPILE_KV=f16`, CUDA DeltaNet 1536 MiB and, where marked, the CUDA head at 768 MiB.
Bands, not single samples: the box is shared and repeated runs move ±20%.

| path | arm | decode |
|---|---|---|
| `spile qwen4 … --expert-cache-mb 0` (CLI) | repack default | **8.6-10.7 tok/s** |
| `spile qwen4 … --expert-cache-mb 0` (CLI) | `SPILE_QUANT_ACT=1` (drifts) | **10.9-11.7 tok/s** |
| `spile serve` + `/completion` over HTTP | repack default | **7.4-7.6 tok/s** |
| `spile serve` + `/completion` over HTTP | `SPILE_QUANT_ACT=1` (drifts) | **7.7-8.0 tok/s** |

The serve path is the slower one (13-30% under the CLI band) even though it is the arm
that has the CUDA head: it runs with a 1024 MiB expert cache where the CLI numbers use
`--expert-cache-mb 0`, under `nice -n 10`, and per-token cost also grows with position
(7.8 tok/s at 32 tokens, 6.9 at 128). Quantized activations help the CLI path much more
than the serve path. Honest llama.cpp reference on the same box: **~12-20 tok/s decode,
~70-130 tok/s prompt** — spile is roughly 55-60% of llama's best median and near parity
with its slower runs.

Prefill is the weak half: batched prefill ships at `SPILE_PREFILL_CHUNK=64` (the default
because it wins at this thread count — 13.26/10.54 tok/s vs 9.79 for chunk 256 and 9.24
for 512 on a 512-token prompt, all bit-exact), so a 28k-token prompt still costs tens of
minutes to first byte. Chunk 256 is faster only at 12 threads and does not transfer.

## Serving

`spile serve <model.gguf> [--host H] [--port P] [--ctx N]` runs a minimal
HTTP server (`GET /health`, `/v1/models`, `POST /completion`,
`POST /v1/chat/completions` with streaming and ChatML assembly) for
interactive use from other tools. `scripts/serve-msi.sh` builds spile,
hosts Qwen4-35B-A3B on the MSI laptop over Tailscale, forwards it to
`127.0.0.1:18096` here (register that as a custom provider to select it in
a new session), and runs a demo completion. Caveat: prefill is batched at
`SPILE_PREFILL_CHUNK=64` (~10-13 tok/s on the 3050 at 6 threads), so long prompts
still dominate: a ~28k-token agent prompt needs tens of minutes to first byte,
and the prefix cache (`SPILE_PREFIX_MIN=1024`) only helps repeat turns. Decode
on that forward is 7.4-7.6 tok/s (see Measured throughput).

## Roadmap

GPU attention and expert kernels, additional quant types and serving with tool calls.

## Status

Early, but the Qwen4 forward pass runs a real 35B-A3B checkpoint end to end
and produces coherent text that tracks llama.cpp. Exact byte parity with
llama.cpp is not reachable while spile keeps exact-f32 activations (see
Parity); performance and further quant kernels are the open work.
