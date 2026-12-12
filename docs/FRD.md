# spile FRD — functional requirements and definition of done

## Definition of final

A stranger on a low-end laptop (4–8 GB VRAM, 16 GB RAM, no swap) can
install spile, serve a 35B-class GGUF model from a target GPU box over
Tailscale, and drive it from Hermes at usable speed — without the engine
wedging the host machine or silently answering wrong.

## Requirements

### R1 — Engine correctness

| ID | Requirement | Check |
|---|---|---|
| R1.1 | GGUF v2/v3 read (metadata, tensor table, alignment, mmap) incl. truncated-file rejection | `cargo test` green; `spile inspect` on real checkpoints |
| R1.2 | Quant types F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS/IQ4_NL/IQ4_XS dequantize exactly (incl. f16 subnormal scales) | kernel equivalence tests vs CPU reference on both GPUs; subnormal regression test |
| R1.3 | llama + Qwen4 forward passes produce llama.cpp-tracking greedy output | byte-identical greedy vs llama.cpp on stories15M (64 tokens, recorded) |
| R1.4 | Tokenizers (SPM + BPE) read from GGUF metadata, ids match llama.cpp | tokenizer tests + `llama-tokenize` comparison on test prompts |

### R2 — CPU decode performance

| ID | Requirement | Check |
|---|---|---|
| R2.1 | Warm CPU decode speed on the MSI RTX 3050 host for Qwen4-35B-A3B-IQ3_XXS | remote bench: `spile qwen4 … -n 25 --expert-cache-mb 0`, decode line reported |
| R2.2 | One-element-block (F32/F16/BF16) dots are not per-element dequant calls | `dot_row` fast path; measured beta_alpha matvec improvement recorded |

### R3 — GPU decode path is the best path

| ID | Requirement | Check |
|---|---|---|
| R3.1 | CUDA/Vulkan decode ≥ CPU decode end-to-end on the target GPU, token-identical | remote bench CPU vs `SPILE_CUDA_*` envs, ids compared exactly |
| R3.2 | Every GPU path falls back to CPU on any device error, never panics or corrupts state | code paths return `None`/`Err` → CPU; hardware tests incl. refusal cases |
| R3.3 | Budgeted VRAM: env budgets (`SPILE_*_MB`) bound device allocations, partial placement keeps placed layers | placement logs + budget refusal tests |

### R4 — Prefill / first-token usability

| ID | Requirement | Check |
|---|---|---|
| R4.1 | A ~28k-token agent prompt reaches first token in minutes, not an hour | remote timing of a 4096-token prefill, sequential vs chunked |
| R4.2 | Repeated requests with a shared prefix reuse cached prefill state | serve prefix-cache hit: second identical request ≥5× faster, byte-identical content |

### R5 — Serving surface

| ID | Requirement | Check |
|---|---|---|
| R5.1 | `spile serve` exposes `/health`, `/v1/models`, `/completion`, `/v1/chat/completions` (streaming + non-streaming) | curl each endpoint from another machine over Tailscale |
| R5.2 | Monitors (ttfttop-class) can poll liveness during generation: `/health`, `/props`, `/slots` stay instant and honest | curl during a running generation: all respond <1s, `/slots` reports busy |
| R5.3 | One generation at a time; no request can wedge the server for hours | per-request wall-clock cap (`SPILE_SERVE_MAX_SECS`), chat token cap (`SPILE_SERVE_CHAT_MAX`) |

### R6 — Hermes integration

| ID | Requirement | Check |
|---|---|---|
| R6.1 | A new Hermes session can select the spile-serve provider/model and infer through spile | `hermes -z … --provider spile-msi -m qwen4-local` completes with model text |
| R6.2 | Chat requests are assembled with the model's chat template and stop at EOS/im_end | curl chat completion ends before max_tokens on a short prompt |

### R7 — Resource friendliness on low-end hosts

| ID | Requirement | Check |
|---|---|---|
| R7.1 | Serving leaves headroom: capped threads, lower priority, bounded KV, no swap thrash | launch env in `scripts/serve-msi.sh`; KV budget guard refuses oversized requests before allocation |
| R7.2 | Sustained generation does not grow memory unboundedly | scripts/soak.py run: peak anon RSS + available memory reported over ≥256 tokens |

### R8 — Low-end viability

| ID | Requirement | Check |
|---|---|---|
| R8.1 | A model larger than RAM runs from mmap (28 GB checkpoint on a 16 GB host) | remote run completes generations (recorded tok/s) |
| R8.2 | Context allocation is checked before it is allocated (KV budget guard) | oversized `--ctx`/prompt request rejected with a named error, no OOM kill |

## Non-requirements (1.0 does not do these)

- Training or fine-tuning of any kind.
- Non-GGUF weight formats.
- Concurrent multi-user serving (one generation at a time is by design).
- Cloud deployment, auth, or TLS termination (tailnet/host network is the trust boundary).
- Beating llama.cpp on datacenter GPUs — the target is low-end laptops.

## Open numbers

| ID | Number needed | State |
|---|---|---|
| ON1 | Decode tok/s target on the MSI 3050 host | User has stated 20 tok/s (earlier 25, then 50). Recorded as target, not yet a gate. |
| ON2 | First-token budget for a ~28k-token prompt | Undecided. Prefix cache + batched prefill are the mechanisms; a number must be picked before R4.1 can gate. |
| ON3 | Sustained-soak duration for R7.2 | Undecided (256 tokens recorded so far). |

## Evidence (recorded outcomes, newest first)

### 2026-12-12 — wave 8 integration (`60b10d4`, local, unpushed at time of writing beyond `df12907`)

- R1: test suites green (default + all-features), clippy clean both, 29/29 hardware
  tests in-suite (2 marathon benches skipped in-suite, lane-verified individually).
- R2: warm CPU decode 6.76 tok/s (remote, F32-dot fix); ATTN+DELTA combined 6.69.
- R3: **not met** — GPU end-to-end parity, not better; isolated kernels win
  (attn step 0.47ms vs 7.2ms CPU; experts 682µs vs 693µs CPU top-8 remote).
- R4: prefix cache verified (cold 41.2s → warm 5.9s, byte-identical, at
  `SPILE_PREFIX_MIN=64` test setting); cold 28k prefill still ~135ms/token sequential.
- R5: all endpoints curl-verified live from this machine via forward; `/slots`
  honest busy during generation.
- R6: `hermes -z --provider spile-msi` request reaches spile and generates;
  completion is prefill-bound (see R4). **Not accepted as usable yet.**
- R7: caps implemented (600s wall, 512 chat tokens, threads=4, nice 10, KV guard);
  256-token soak recorded earlier (peak anon 197 MiB); long soak unverified.
- R8: 28 GB checkpoint served/generated on 16 GB host; KV guard rejects oversize.

## How this becomes a rule

- A requirement is done only when its check has been executed and recorded in
  the Evidence section (or a linked lane evidence file) with the command and
  the numbers. Commits cite requirement IDs where they land one.
- A requirement whose check cannot run automatically gets a written procedure
  (host, binary, command) in its row before it can be marked done.
- Adding a requirement means adding its check in the same commit. Groups are
  appended, never renumbered.
