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

## Roadmap

GPU attention and expert kernels, additional quant types and serving with tool calls.

## Status

Early, but the Qwen4 forward pass runs a real 35B-A3B checkpoint end to end
and produces coherent text that tracks llama.cpp. Exact byte parity with
llama.cpp is not reachable while spile keeps exact-f32 activations (see
Parity); performance and further quant kernels are the open work.
