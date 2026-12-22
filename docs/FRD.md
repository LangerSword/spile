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
| R4.3 | A prefill killed by the per-request cap leaves resumable progress behind, so an identical retry resumes instead of restarting at token 0 | `SPILE_PREFILL_CHECKPOINT_TOKENS` (default 1024, `0` = off): three identical requests on a live serve under a cap that cannot cover the prompt — log shows `restored 178 tokens` → `restored 373 tokens` → completion |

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
| R7.2 | Sustained generation does not grow memory unboundedly | exclusive-serve mixed-load soak (30 min target, 25-60 s samples): RSS plus `/proc/<pid>/smaps_rollup` — `Anonymous`/`Private_Dirty` (KV, snapshot, expert cache) split from `Private_Clean` (the `MAP_PRIVATE` GGUF page cache) — with device MiB, `/health` latency and `/slots` state. Leak = monotone `Anonymous` rise across cycles; benign = `Private_Clean`-only movement |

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
| ON1 | Decode tok/s target on the MSI 3050 host | User has stated 20 tok/s (earlier 25, then 50). **Measured 6.96 tok/s CPU / 8.10 tok/s all-GPU (waves 15-18 + wave 20 re-measure) — not met.** Recorded as target, not a gate. |
| ON2 | First-token budget for a ~28k-token prompt | Undecided. Prefix cache + batched prefill are the mechanisms; a number must be picked before R4.1 can gate. Prefill measures 4.4-10 tok/s sequential. Chunked prefill **is** a win at 12 threads (chunk 256 is 1.28x chunk 64, bit-exact) but a **loss at the serve's 6 threads** (chunk 256 is 0.74-0.93x chunk 64), so the serve keeps chunk 64 and the mechanism is real but small. |
| ON3 | Sustained-soak duration for R7.2 | **Still undecided.** 30 min chosen by the owner. Wave 21 got **14.3 min of continuous exclusive-serve sampling** (two segments: 5.7 min, then 8.6 min after an external kill), 27 samples, `Anonymous` flat at 2.44-2.79 GiB — **no leak, but no 30-min run either**. Wave 20 reached 3.7 min. See R7 evidence. |

## Evidence (recorded outcomes, newest first)

### 2026-12-14 — wave 22 lane C: checkpointed prefill, cap-killed prefills resume (`cbbd634` + uncommitted `src/serve.rs`, no commits)

Host: MSI `lakshaya-gpt`, RTX 3050 Laptop (4096 MiB), 15.7 GB RAM. Test instance (never prod): the
wave-22 lane-C binary `~/.cache/spile-bench/spile-serve-w21c` (release, `--features cuda`, built from
`cbbd634` + the change below; `CARGO_TARGET_DIR` lane-local, `CARGO_BUILD_JOBS=2`), on **port 8081**,
ctx 8192, `SPILE_KV=f16`, `RAYON_NUM_THREADS=6`, `--expert-cache-mb 512`, **no `SPILE_CUDA_*`** (device-
resident layers make `ModelState::snapshot_state` return `None`, so the prefix cache needs an all-CPU
state), `SPILE_PREFIX_MIN=64`, `SPILE_PREFILL_CHECKPOINT_TOKENS=64`, `SPILE_SERVE_MAX_SECS=60`.
Prompt: 563 tokens of deterministic repeated text. Raw evidence:
`spile-lanes22/laneC/evidence.md`, `resume.log`.

- **Mechanism (R4.3).** `generate()` now stores the prefix snapshot (`tokens[..pos]` +
  `st.snapshot_state()`) every `SPILE_PREFILL_CHECKPOINT_TOKENS` tokens (default 1024, `0` = the old
  end-of-prefill-only behaviour) instead of only once at `prefill_end`, and once more on the timeout path
  for whatever it reached. One slot, overwritten in place — the memory story is unchanged (the snapshot
  was already a full-capacity KV clone; `src/serve.rs:85-88`, `src/qwen4/block.rs:637-651`). The chunked
  path (`SPILE_PREFILL_CHUNK`) runs in checkpoint-sized steps so it checkpoints too; `prefill_tokens` is
  chunk-size independent (`block.rs:781-787`), so the state is identical to one whole-prompt call.
- **MET end-to-end, one process, three identical requests under a cap that cannot cover the prompt.**
  Attempt 1: `400 generation timed out during prefill` after 60.2 s, log `stored 64 tokens (checkpoint)`,
  `stored 128 (checkpoint)`, `stored 178 (timeout)`. Attempt 2: **`restored 178 tokens, prefill 386 left`**,
  timed out at 60.3 s after storing 242/306/370 and `stored 373 (timeout)` — i.e. it advanced 195 tokens
  instead of re-doing 178. Attempt 3: **`restored 373 tokens, prefill 191 left`**, ran to
  `stored 563 tokens (prefill complete)`, HTTP 200 in 60.6 s (cap hit during decode, so an empty
  completion — pre-existing cap behaviour, not the cache). Tokens prefilled in total: 178 + 195 + 190 =
  563, **zero repeated**. Without checkpoints each attempt restarted at 0 and none of the three could
  ever finish (measured prefill 3.6-4.6 tok/s, 563 tokens ≈ 125-155 s > 60 s cap).
- **Checkpoint on the timeout path alone (attempt 1) is what makes progress monotone** — with a
  checkpoint interval of 64 the last 50 tokens of every attempt would otherwise be lost, and after a cap
  of 60 s the request never reaches a 1024-token boundary at all (the reason the default interval is
  documented as ~100-230 s of prefill, not a fixed fraction).
- **Cost.** One clone per checkpoint: `kv=178263040 bytes` (170 MiB) at ctx 8192, ~10-20 ms memcpy;
  at prod ctx 65536 the same clone is 1.33 GiB (~100 ms, wave-21 accounting), i.e. <0.2% of the 100-230 s
  of prefill between checkpoints at 4.4-10 tok/s. Bounded: one slot, overwritten.
- **The checkpoint lives in process memory, not on disk.** Verified the negative: a test instance
  restarted with the same env re-prefilled all 563 tokens (`stored 563 (prefill complete)`, no `restored`
  line, 153 s). So a cap change that requires a serve restart cannot resume — resume works across
  requests *within* one process, which is the case that was broken (Hermes retrying the same session).
- **Prod was not exercised, and was found down mid-run.** `/health` on the forward (18096) was 200 at
  04:04 and the prod port 8080 was healthy before the probe. After the probe, **no `spile-serve` was
  running on 8080** — no OOM (`journalctl -k` clean; the only kernel lines are another workload's
  `drop_caches: 3`), no core, the prod log ending on clean `/health` `/props` `/slots` polls. Lane C's
  test instance used a different binary name (`spile-serve-w21c`) and its pidfile; the prod stop matches
  a sibling `scripts/serve-msi.sh` run (`pkill -x spile-serve`). Prod was restored with the
  **already-deployed binary** (no rebuild, so the uncommitted lane change did not reach production),
  same env as `serve-msi.sh`, and `/health` on 8080 and on the 18096 forward both answer 200.
- **UNVERIFIED.** (a) A 28k-token prompt with the default 1024-token interval — the brief's `N>1500`
  restore number needs ~11 min of prefill at 4.4 tok/s, outside this lane's budget; the mechanism was
  proved at 563 tokens / 64-token interval. (b) Prod-context (ctx 65536, CUDA head) checkpoint cost —
  the prod log carries **0** `prefix cache:` lines over its whole history (and 0 prefill timeouts),
  which is what `snapshot_state` returning `None` for device-resident layers predicts: prod launches with
  `SPILE_CUDA_DELTA_MB=1536`, so neither checkpoints nor the R4.2 prefix reuse are live in production
  until the state is all-CPU or the snapshot learns device layers. (c) Abandoned-connection resume: the
  server never aborts on client disconnect, so "abandoned" was only exercised as a cap timeout.

### 2026-12-14 — wave 21: 30-min exclusive serve soak, RSS private-vs-shared split (`9557e37`, no commits)

Host: MSI `lakshaya-gpt`, RTX 3050 Laptop (4096 MiB), 15.7 GB RAM, no swap, production serve
(delta 1536 + CUDA head 768, `SPILE_KV=f16`, `RAYON_NUM_THREADS=6`, ctx 65536, expert cache
1024 MiB) driven through the 18096 forward by a scripted cycle (short chat, 2k-token prefill,
512-token generation, repeat-prefix, concurrent pair). Sampled every 25 s: `ps rss`,
`/proc/<pid>/smaps_rollup`, `nvidia-smi`, `/health`, `/slots`, serve-log error count. Lane
evidence: `spile-lanes21/laneC/evidence.md`, raw `samples.tsv`.

- **R7.2 — bounded, no leak proven.** `Anonymous` (the leak carrier: KV + prefix snapshot +
  expert cache) stepped 0.92 → 2.67 GiB on the first big request and then **stayed flat for
  3.1 min to within 56 kB** while prefill ran (segment 1); in segment 2 it sat at **2719-2720
  MiB for 4 m 45 s**, stepped +130 MiB at the prefill→decode boundary, dipped 347 MiB when a
  snapshot was released, and closed at 2848 MiB — a 2.44-2.85 GiB band with **no monotone
  growth**. RSS moved 8.40 → 13.04 GiB and back, tracking **`Private_Clean` 7.33 → 10.22 GiB**
  (the `MAP_PRIVATE` GGUF page cache, evictable; it also fell 10.86 → 8.78 GiB under reclaim),
  which is why wave 19's 9.10 → 13.47 GiB fell back to 13.03 GiB with no `free()`. Accounting
  fits the code: one request allocates ctx-sized K/V (boot log `kv=1426068480 bytes` = 1.33 GiB)
  plus a ≤1 GiB expert cache (`src/cache.rs:37`), and the prefix cache holds **exactly one**
  snapshot (`src/serve.rs:85-88`, replaced on every store) whose `snapshot_full()` clones
  full-capacity K/V rows (`src/qwen4/block.rs:172-178`) — another 1.33 GiB constant, doubled
  transiently during a restore. **No code change made; `src/serve.rs` untouched.**
- **Liveness held.** `/health` 4.6-13.8 ms typical (worst 417 ms and 154 ms during chunked
  prefill steps, all < 1 s), `/slots` honest on every in-flight sample (`is_processing:true`,
  `false` idle), device **620 MiB idle → 1428 MiB** under load, `AnonHugePages` 51 → 116 MiB,
  swap 0, **0 `request failed`, 0 panic**. One client-side `000` was my own `curl -m 300` cap on
  a 455 s prefill (4.4 tok/s, matching R4); the server finished that prefill and the next
  512-token generation normally (200, 151.6 s including queue time).
- **ON3 — still open, 14.3 min not 30.** Segment 1 ran 5.7 min and was **killed by a sibling
  lane**: at 02:38:33 the pid vanished with no core (`coredumpctl` clean), no kernel line
  (`journalctl -k` ends 01:36:14), no OOM, and the log ending mid-prefill at 1518 tokens —
  the wave-19 signature (silent external stop, lane B building at 02:37-02:39). Serve was
  restored with the production command and re-soaked from 02:42; that segment had 21 samples,
  a full 2k prefill and one 512-token generation when my wall clock ended, with the load and
  sampler left running detached to ~03:07 (`samples.tsv`, `soak.log`). Verdict: **no true leak
  to fix**, but R7.2 needs one uninterrupted 30-min window (≥3 full cycles) to close ON3.

### 2026-12-14 — waves 15-18 closeout: CUDA head in serve + sustained soak (`e2fbf9a`, no commits)

Host for every number below: MSI `lakshaya-gpt`, RTX 3050 Laptop (4096 MiB), `RAYON_NUM_THREADS=6`,
`--expert-cache-mb 0`, solo/idle unless stated. Lane evidence:
`spile-lanes20/laneC/evidence.md`.

- **R2 — decode tok/s.** CPU decode sits at **6.6-7.1 tok/s** across waves 15-18 (re-measured here:
  **6.96 tok/s**, 143.7 ms/token over 24 steps). All-GPU arms (DeltaNet 1536 MiB + CUDA head
  768 MiB) recorded **8.4-8.7 tok/s** in waves 15-18 and **8.10 tok/s** (123.5 ms/token) when
  re-measured here. **ON1 (20 tok/s) is NOT met**; the residual is expert-weight streaming, not the
  head.
- **R3.1 — MET** (supersedes the 2026-12-12 "not met"). GPU decode now beats CPU decode
  end-to-end on the target GPU *and* is token-identical. Interleaved A/B/A/B, one binary, only
  `SPILE_CUDA_MB` differing: CPU head **6.96** -> CUDA head **8.10 tok/s** (**+16.4%**,
  20.2 ms/token saved), 34/34 output ids byte-identical. Cold pair 5.88 -> 7.42 (+26%). Win is
  physical, not noise: the head is Q8_0 `248320x2048` ~= 515 MiB, i.e. ~20 ms of host-RAM traffic
  per token on the CPU arm.
- **R3.3 — budgets still bind.** `SPILE_CUDA_MB=768` places the ~515 MiB packed head and honours the
  budget; device use 84 MiB idle -> **628 MiB** with head resident at ctx 65536.
  `SPILE_CUDA_ATTN_MB` stays inert for this GGUF: the full-attention q/k/v/o tensors are BF16 and
  `CudaAttn` refuses them cleanly (`placement stopped at layer 3: unsupported weight type BF16`).
- **R3.4 (new) — head residency is the shipped serve default.** `scripts/serve-msi.sh` launches with
  `SPILE_CUDA_MB=${SPIKE_CUDA_HEAD_MB:-768}` (`0` = off, knob overridable). Verified end-to-end:
  script rebuild -> redeploy -> restart -> `CUDA: ... NVRTC` head line at boot -> `CUDA DeltaNet: 30
  resident layers` -> `GET /health` `{"status":"ok"}` -> live `/completion` 200 and
  `/v1/chat/completions` 200.
- **R4 — prefill stays sequential.** Measured sequential prefill **4.39 tok/s** (2048 ids, 466 s) and
  **6.81 tok/s** (128 ids, 18.8 s). `SPILE_PREFILL_CHUNK=64` is a **pessimization** (2.14 tok/s on
  128 ids, 3.2x slower; 2048-id arm abandoned at 870 s unfinished), so it stays opt-in and is not a
  default. Prefill, not decode, is what makes long prompts feel slow: a ~2.1k-token prompt needs
  ~8 min of prefill before the first token.
- **R7 — sustained soak: ATTEMPTED, TRUNCATED AT 3.7 MIN BY HOST INTERFERENCE, NOT A SPILE
  FAILURE.** Production serve (delta 1536 + head 768, `SPILE_KV=f16`, ctx 65536, expert_cache 1024)
  driven by a scripted mixed loop (short `/completion`, `/v1/chat/completions`, a ~2.1k-token
  `/completion` with `/health` + `/slots` probed mid-generation, a concurrent pair every third
  cycle), RSS/VRAM/`MemAvailable` sampled every 60 s. Baseline t=0: **RSS 9.10 GiB, device 628 MiB,
  MemAvailable 12,227 MB, 0 `request failed` lines**.

| t | event | reading |
|---|---|---|
| 0 s | baseline | RSS 9.10 GiB, device 628 MiB, avail 12,227 MB |
| 37 s | mid-prefill of the 2.1k-token request | RSS **13.47 GiB** (+4.4 GiB), device 1428 MiB, avail 10,602 MB, `/health` 200 in **0.28 ms**, `/slots` `is_processing:true` |
| 97 s | same | RSS 13.03 GiB, device 1504 MiB, avail 10,307 MB |
| 131 s | cycle 1 closed | short `/completion` 200 @ **5.82 tok/s**, chat 200, long request died with curl 000 |
| 147-220 s | cycles 2-4 | requests alternating 200/000; device back to **0 MiB** |
| 220 s | aborted | pidfile PID 1556046 gone; a foreign `spile-serve` (started 01:40:28, **no `SPILE_CUDA_MB`** in `/proc/<pid>/environ`) had taken port 8080 |

  Cause, stated plainly: the host is shared and **another lane killed and restarted the service
  under the soak** (`SPILE_CUDA_MB` disappeared from the new process's environment, and `dmesg`
  shows another workload calling `drop_caches: 3` every 30-60 s, which flushes the model's page
  cache). `journalctl -k` has **zero** OOM/killed-process lines, so the process was not
  OOM-killed. Throughput numbers after 01:39 are therefore **invalid, not reported**.
  Liveness properties that did hold while the service was mine: `/health` answered in
  **0.27-0.39 ms** while `is_processing` was true, `/slots` reported `is_processing` honestly
  across idle/busy transitions, and `grep -c 'request failed'` stayed **0**. Bounded-RSS over a
  full 30 min is **UNVERIFIED** — 2 samples is a floor, not a trend. **ON3 stays open**; the box
  needs exclusive use for the re-run (`bash soak20.sh 1800` on the host).

### 2026-12-22 — wave 61: device-chained hc mix (down → GPU silu → up, one readback): −8.6 µs/mix on the 3050 but the GPU silu cannot reproduce glibc `expf` bits reliably → decode ids drifted → reverted

- **Implementation**: `spile_silu_inplace` kernel in `cuda_matvec.cu`; `CudaHead` gained `func_silu`; the branch dispatch in `attempt` moved into a shared `launch_selected(...)`; new `cuda::hc_mix_chain(down, up, xn, inv, gate)` runs down launch → silu kernel → up launch on down's stream with one htod and one dtoh (no lo round-trip); `hc::mix_cuda` calls it first and keeps the two-call host path as fallback. Test `hc_mix_chain_matches_the_two_call_path` (ignored, CUDA): compares gate bits vs the two-call path and times 20 mixes.
- **Kernel-level measurements**: 5060: two-call 73.4 → chained **56.2 µs/mix** (−23 %). 3050: two-call 210.0 → chained **201.4 µs/mix** (−8.6 µs, −4.1 %) — 40 layers ⇒ ~0.34 ms/token. (The up site's warp-staged kernel and down generic kernel alone are 75 + 85 = 160 µs, so ~41 µs remains in per-call CUDA API/launch latency; chaining removed only the lo htod+dtoh pair, ~8.6 µs.)
- **Bit-exactness failed on ids**: with `expf(-v)` in the silu the synthetic gate diff vs CPU silu was max 6.1e-5 (e2e ids happened to stay `4bca9280bbd27d6a` once, but the diff is not ulp-safe). With `(float)exp(-(double)v)` the synthetic 256-value test matched bit-for-bit on both GPUs, yet **e2e decode ids changed on the 3050** (`1acfad050aa93308` vs `4bca9280bbd27d6a`; first 14 tokens same, divergence later) — glibc `expf` is not the correctly-rounded double result on every input. Since the gain is ≤0.5 % of decode and the shipped-speedup rule is identical ids / identical bits, **reverted** to `9fc8f27` (tree clean).
- **Side probe**: `SPILE_DEVICE_TOKEN_MB=1` (one shared per-token stream across heads): 3 decode rounds 11.44 / 12.71 / 12.37 vs base 8.76 / 12.33 / 12.94 tok/s — box noise, no clear effect; ids same. Box decode noise is now ±25 % run to run (8.8–13.5 tok/s), so sub-ms changes can't be resolved e2e without more rounds.
- **Environment note**: the scratch dir was pruned after a >24 h idle gap — `spile.ssh` and the `:18096` tunnel were gone; recreated the ssh config (with `StrictHostKeyChecking accept-new`, host key re-added) and the tunnel, serve healthy.

### 2026-12-21 — waves 59–60: hc GPU kernels probed at the real shapes — both wide-row kernel swaps lose; the hc mix pays ~52 µs/call in host round-trips; reverted

- **Wave 59 — global-only warp kernel on the 8192-column hc down row (negative)**: dropped the `cols <= 4096` gate on `warp_shape` so hc `down_inject` (256×8192 Q8_0) took `spile_matvec_q8_warp` instead of the generic kernel. Added ignored test `q8_warp_wide_rows_bit_exact` (bit-exact, 10/10 cuda ignored pass). E2E on 3050, 3 interleaved warm-decode rounds old w56 vs new w59: **12.64/13.13/13.10 → 12.35/12.85/12.17 tok/s**; hc mixes 8.27–8.71 → 9.64–10.75 ms/tok. Reverted.
- **Wave 60 — fewer rows per block for the staged row kernel (negative) + direct kernel timing**: `spile_matvec_q8_rows` now takes `rpb`; host picks `min(8, 48 KiB / row_bytes)` (5 at 8704-byte rows) so the wide hc down row could use the row-staged kernel. Test `q8_rows_wide_shape_uses_fewer_rows_per_block` (5 rows, bit-exact, pass); e2e ok but no gain. **Kernel probe on the 3050 (`q8_rows_wide_bandwidth`, 300 launches back-to-back)**: 256×8192 — generic **85.1 µs / 26.2 GB/s**, 5-row staged 127.0 µs / 17.5 GB/s; 8192×256 — generic 143.6 µs / 15.5 GB/s, 8-row staged 89.1 / 25.0, warp 74.6 / 29.9, warp-staged **74.8 / 29.8 GB/s** (≈ current pick). So the wide-row winner is the plain generic kernel — no swap helps; reverted to `750df69`.
- **Where the hc mix time actually goes**: the up site's kernel is 74.8 µs/call and the down site's 85.1 µs/call, but the e2e glue line reports mix_down 102–103 µs and mix_up 109–110 µs — ~**52 µs per mix** (≈ 2.1 ms/token over 40 layers) is host round-trips (upload x, launch, dtoh, CPU silu of 260 values, upload lo, launch up, dtoh gate) plus launch latency. Any real hc win needs a device-side chained mix (both matvecs on-stream with the silu between, one sync), not another single matvec kernel. Not done this wave.
- State: HEAD `750df69` == origin; prefill 28–31 tok/s, decode ~12.6–13.4 tok/s warm (box noise ±5 %), ids `18cddd26e78fdbc3` / `4bca9280bbd27d6a`.

### 2026-12-21 — wave 58: prefill prefetch (`SPILE_PF_AHEAD`) + GROUP_ROWS sweep are noise on the 3050; no source change

- **Software prefetch of the next weight row in `dot_rows_multi_k`**: env-gated `SPILE_PF_AHEAD` rows ahead, `_mm_prefetch` T0 over the whole next row (64 B stride). Measured via `grouped_stream_bench` on the 3050 (real expert-set shapes: IQ3 gate 131072×2048 = 103 MB, IQ4 down 524288×512 = 143 MB, 8 members × 256 experts, 3 reps, t10): PF 0 → gate 104.6 / down 137.9 GMAC/s; PF 1 → 106.5 / 138.9; PF 2 → 105.4 / 136.6; PF 4 → 103.4 / 139.9. All within ±2–3 % run noise → **no prefetch win**; reverted (tree clean at `c62c525`).
- **GROUP_ROWS sweep at t10**: 8 → 101.7 / 135.5; 16 → 94.5 / 127.9; 32 → 102.1 / 136.1; 64 → 104.7 / 137.5; 128 → 104.2 / 133.8 GMAC/s (gate / down). 32 stays; no lever in job-shape.
- Takeaway: the routed kernel is not latency/prefetch-bound in the streaming shape — at t10 it already runs 104–138 GMAC/s on the expert-set; decode MoE (`forward_rows` single-token dots) is now the next lever (~33–38 ms/token at ~13–15 GB/s effective weight traffic). Subagent quota still out until 12-22 16:00 UTC.

### 2026-12-21 — wave 57: wide-row staged-warp head kernel for hc down (260×8192) measured **slower** → reverted; subagent quota hit (token-plan 429, resets 12-22 16:00 UTC); tree back at `8add683`

- **cuda.rs wide-row staged warp — negative**: generalized the wave-55 warp kernel to pick the max warps (1..=8) that fit 48 KiB dynamic shared (`cols*4 + warps*row_bytes`), so the hc `down_inject` shape 260×8192 (1 warp = 41.5 KiB) and any other 256-multiple width could use it; kernel now derives warps from `blockDim.x >> 5`; new ignored test `q8_staged_warp_wide_rows_bit_exact` (260×8192, staged_warps==1, bit-identical to generic — 10/10 cuda ignored tests pass). **Measured on 3050** warm decode old w56 vs new w57 (3 interleaved rounds): 13.42/13.48/12.17 → 11.91/11.91/12.12 tok/s; **hc mixes 8.0/8.6 → 12.8/12.9 ms/tok** — one warp per block for the wide q8 row loses occupancy vs the old 8-rows/block `q8_rows` kernel. Reverted to `8add683`; ids unchanged throughout.
- **Subagent quota exhausted**: token-plan 429 ("1-month quota exhausted, resets 12-22 16:00 UTC") — the wave-57 prefetch lane never started. No further delegated lanes until the quota resets; local work continues.
- State: HEAD `8add683` (1 ahead of origin, push pending next prompted turn); prefill 28–31 tok/s (box cache state), decode ~13.4 tok/s warm, ids `18cddd26e78fdbc3` / `4bca9280bbd27d6a`.

### 2026-12-21 — wave 56: DeltaNet decode staged-warp kernels implemented + verified bit-exact but measured **slower** on the 3050 (0.64–0.99×) → reverted; prefill prefetch lane blocked (no result); no source change

- **cuda_delta staged-warp single-token matvec — negative**: split the four repack row bodies (`q8rp`, `q6rp`, `q6rp2`, `q5rp`) into one arithmetic copy templated on load tag (`LD<false>` = original `__ldg`, `LD<true>` = plain shared-safe load, `matvec_body_*` shims keep chunk arms byte-identical), added `spile_delta_matvec_{q8rp,q6rp,q6rp2,q5rp}_w` (block stages x once 8/16 KiB, warp stages its row with uint4, cooperative decode; same s0..s3 fold and shuffle tree), decode (`m==1`) prefers `_w` (`SPILE_DELTA_MV_STAGE=0` off, `SPILE_DELTA_MV_WARPS` pins depth), new ignored `bench_proj_mv_staged` (bit-exact staged-vs-global compare passes). On the 3050 real shapes (global → staged): qkv Q5_K 63.4→62.5 GB/s (0.99×), qkv Q6_K 91.2→86.1 (0.94×), qkv Q8_0 153.8→116.6 (0.76×), out Q5_K 94.8→87.8 (0.93×), out Q6_K 139.0→98.4 (0.71×), out Q8_0 139.9→90.1 (0.64×). Warm decode old/new r2: 12.71 vs 12.66 tok/s (attn.delta 11.73 vs 12.38 ms/tok). The existing global-load kernels already run at 63–154 GB/s; staging doesn't pay. **Reverted to 54f0067** (working tree clean).
- **Prefill MoE prefetch/GROUP_ROWS lane**: blocked on a wedged host terminal (no build/bench); its `quant.rs` edits were reverted by the lane itself. No result this wave. (Its "~70 GB/s routing roofline" arithmetic double-counts; real per-chunk-layer expert weight bytes are ~387 MB/layer × 40 ≈ 15.5 GB per 256-token chunk ≈ 1.9 GB/s at current chunk time — routed is not DRAM-bandwidth-bound at the chunk level, consistent with the flat 10-thread scaling observed in wave 55.)
- Verified state after revert: HEAD `54f0067` == origin/master; prefill 512-tok 30.1 tok/s (17.0 s, delta 4.89 ms/tok, ids `18cddd26e78fdbc3`); warm decode ~12.7–13.2 tok/s (ids `4bca9280bbd27d6a`).

### 2026-12-21 — wave 55: **GPU lm-head kernel rewritten warp-per-row staged (head 10.7→6.1 ms/tok, decode 12.2→13.3 tok/s warm +9%, bit-exact)**; router logits written in place; RAYON 10 best; prefill GPU hc rejected (PCIe readback)

- **cuda.rs / cuda_matvec.cu — GPU head kernel**: old `q8_rows` spent its memory pipeline on 16 `__syncthreads` per 8 rows, a uniform 2-byte scale load + branchy half→float decode per element, and re-read x from global per element. New `spile_matvec_q8_warp_staged` (default; `SPILE_Q8_WARP=0` opts out, old kernels kept): one warp per row, lane `l` keeps the 8 partials of `tid = 32v+l` over `j = tid+256k` ascending (same per-thread set and order), cross-warp reduce `((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7))` = exact lane tree; block stages x once (8 KiB), each warp stages its own 2176-B row with `uint4` loads, `__syncwarp` only; scale decode cooperative via `__shfl_sync`. Bit-exact: `q8_rows_bit_exact_at_head_shape` extended to all five kernels, bitwise f32 equality at 248320×2048 (hash `f710e34819de6395`). On the 3050: q8_warp_staged 6.8–6.9 ms (**79.5 GB/s**) vs q8_rows 9.4–12.1 ms (43–58 GB/s). E2E warm interleaved: head 10.7 → **6.1 ms/token**; decode **11.78 → 13.21 tok/s (+12%)** lane / my check: warm r2 12.19 → 13.25 (+8.7%), ids byte-identical. Bonus: the 80 GPU-hc CudaHead sites 11.7 → 9.6 ms/tok.
- **moe.rs — router in place**: `route_f32_tiled` split the row axis into a scratch + transpose; now workers split the token axis (`out.par_chunks_mut(32*rows)`), compute every router row for their window and write each logit in place (`route_tile_2x4` gained `ostride`); removed the 256 KiB scratch, zeroing, 2 MiB activation copy and transpose. Local microbench 2.43 → 1.29 ms/layer-chunk; box `moe.route` 2.50 → 2.40 ms/tok; `tiled_router_is_bit_exact` passes, ids identical (`SPILE_ROUTE_TILED=1` vs 0).
- **Thread sweep** (512-tok qact prefill, chunk 256): RAYON 6/8/10/12 → moe.compute 16.96/16.17/15.74/15.39, routed 14.45/13.59/13.22/12.87. **10 = best** (12 in noise); `taskset -c 0-5` ≡ full set at 6 → no SMT penalty; decode fine at ≥10. Serve default → `RAYON_NUM_THREADS=10`.
- **Prefill GPU hc — rejected**: added `spile_gemm_q8` (8-token × 32-row tiles, K staged 256) + `CudaHead::run_batch` + `hc::mix_batch_cuda` + `CudaHead::hc_mix_batch` sites in block.rs; hc mix stage 11.16 → 9.94 ms/tok but wall got worse (22.60 → 23.19 s) — per chunk mix ~8 MB xn up + 8 MB gate down over PCIe (~1.3 GB per prefill); and device f32 dequant changed ids. Reverted (block.rs/hc.rs unchanged; gemm parts stripped from cuda.rs/cu).
- Gates: fmt, clippy both sets, 176 default / 182 all-features. E2E prefill: 512-tok ids `18cddd26e78fdbc3`; decode ids identical old vs new.

### 2026-12-21 — wave 54 (decode probes): decode MoE already batched (stream-bound ~14 GB/s); MTP spec decode loses (−8%, depth-2 buggy); added test-only `bench_decode_moe_shapes`

- **Decode MoE premise false** (`moe.rs` untouched): `--expert-cache-mb 0` → `forward_cached` → `forward_rows` is already 2 parallel regions per layer (gate+up 4096 rows, down 16384); MoeTimes per-expert counters read 0. Bank-1 split (ms/layer-token ×40): gate+up 19.2, down 10.8, route 2.3, shared 4.9, act_q 1.2, unstamped (2 fork-joins + allocs + scatter) 2.8 → ≤8% of moe.compute. Bound: 392.8 MiB/token (320 expert matrices, 1.008 GMAC) in ~27 ms = ~14 GB/s, 37 GMAC/s aggregate (6.1/thread) vs 101.5 GMAC/s for the same kernels at chunk 256; hc proves ~24 GB/s DRAM → stream-bound. Also found: the 4-token prompt runs the chunked pass below `FLAT_MIN_TOKENS` → `grouped_windows` 5.37 ms/layer → 215 ms (7.68 ms/tok), explaining the 43.36 vs 36.5 ms profile gap.
- **MTP speculative decoding loses** (nothing enabled): base 7.74 tok/s (busy box) vs `SPILE_MTP=1` depth-1 7.11 (−8%) — ids identical, acceptance 68% (`17/25`); depth-2 batch 4.45 and **buggy** (ids duplicated: `ids.push(next)` at the top of the batch while in main.rs re-pushes what the previous iteration's rows emit loop pushed); a 3-token verify chunk falls below `FLAT_MIN_TOKENS=128` so MoE runs grouped_windows and nothing amortizes (405.9 ms per 3-token batch = 135 ms/verified token vs 129 ms/plain). NextN step runs a full-vocab head per token for a cloned layer-0 prefix. Serve already gates MTP out.
- **quant.rs**: added ignored `bench_decode_moe_shapes` (test-only, +200 lines; per shape IQ3_XXS 2048, IQ4_XS 2048/512, Q8_0 2048/512 × rows 512/2048: raw AVX2 single-token, dispatch, f32, AVX-512 single-act at 1 core and 6-thread pool + ns/row + a 256-col probe). Gates: 176/182, clippy/fmt clean.

### 2026-12-17 — wave 50: VNNI kernels rebuilt but slower (opt-in); Q4_K multi kernel (layer 39 off the window path); CUDA head was already on GPU (log flag bug fixed); decode attention proven DRAM-bound (230 MB/token at 29 GB/s) — no default-change wins this wave

- **quant.rs**: AVX-512 VNNI multi-act kernels rebuilt on the bias trick (`dpbusd_precharge` exact -128·Σw once per weight operand, `act_biased` xor 0x80, `iq3_neg_masks`), per-token int8 step = load + xor + vpdpbusd; `to_bits` equal to single-token kernels. Measured single-thread 2048×256×64acts: Q8_0 55.5 (AVX2) vs 50.9–52.7 (VNNI); IQ4_XS 61.8 vs 52.0–53.7; IQ3_XXS 40.6 vs 27.9 → **AVX2 still wins every type; stays opt-in**. Added `q8_act_dot_q4_k` + `multi_q8_act_q4_k` (Q4_K had no q8-act path; 36.5–38.0 vs 27.7 single-act = 1.32×; layer 39's Q4_K experts no longer fall to grouped_windows). Key finding: single-thread multi-act 41–62 GMAC/s vs routed implying 23–26 GMAC/s/thread → **routed is memory/latency bound**, width work is exhausted; gains must come from weight streaming.
- **cuda.rs**: the premise "Qwen4 never calls CUDA head" was wrong — `model.output.offload_cuda` is already called in main.rs:407 and serve.rs:232; the log line never appeared because `CudaHead::build` shared the `ANNOUNCED` flag that `CudaDevice::open` consumes. Fixed with a separate `HEAD_ANNOUNCED` → logs `CUDA head: Q8_0 248320x2048, 540344320 packed bytes (515 MiB resident)`. Measured head-on-GPU 12.5 ms/tok vs CPU 12.4 ms (both ≈43 GB/s; ids identical `cmp` IDENTICAL_IDS); variants (q8_rows 13.2, generic full-grid 20.8, q8 full-grid 22.3, byte 22.4). 4 ms would need ~127 GB/s; the 8-rows/block staged kernel is occupancy/latency-bound. Grid tuning regressed 1.7× and was reverted.
- **attention.rs (decode)**: no change — `attn.full` 7.96 ms/tok reproduces; decomposition (rescaled by mixes/calls) proj 4.85 (61%) + o 2.27 (29%) + idx_write 0.65 + core 0.39 + norm 0.08 ≈ 8.24 vs 7.96; decode projections already use the qact single-token path (`matvec_rows` gates Q8Act + par at ≥128/≥256 rows); cost is ~230 MB of attention weights per token at 29 GB/s aggregate = DRAM ceiling. Only ~3% bit-exact-safe win left (share one Q8Act across q/k/v/o — needs a tensor.rs API).
- Gates: fmt, clippy both sets, 176 default / 182 all-features. Tree: quant.rs +295, cuda.rs +15.

### 2026-12-17 — wave 49: **FLAT_MIN_TOKENS 256→128** — a 511-row prompt is chunks 256+255 and the 255 tail ran the slow window loop; routed 14.5–15.3→13.7–14.0, e2e **29.9→30.8 tok/s (+3%)**, verified; row-pair kernels slow (opt-in); decode profile corrected (hc 14.65, moe 36.7, delta 14.3, full 8.0, head 11.7 → 11.5 tok/s)

- **moe.rs — the tail-chunk bug**: `prefill_tokens` gets 511 rows → `chunks(256)` = 256 + 255; `flat_enabled` demanded `tokens >= 256`, so the whole second chunk ran `grouped_windows` (111.5 vs 93.1 ms per chunk-layer). `FLAT_MIN_TOKENS` → **128** (crossover: 64 loses ~50%, 128/192/512 win). Layer 39's experts are Q4_K (no multi-act kernel) → one legitimately windowed call per chunk, flagged. Timer readout hardened: bank 0 prints flat/windows call counts, new flat/dprep/put/prep slots, per-call min/max. routed 16.49→13.84 and 15.23→13.96; tok/s 26.90→30.92 / 29.57→30.70 (lane), my verify on quiet box old w48 30.43/29.36 → new w49 **31.05/30.57 tok/s**, routed 14.9→13.85, ids `18cddd26e78fdbc3`. Remaining ~13.9 ms/tok routed = gate 15.1 + up 14.0 + down 15.5 ms per 256-row chunk-layer (quant.rs kernels).
- **Row-pair kernels** (quant.rs/tensor.rs): two-row bodies for Q8_0/Q6_K/Q5_K (AVX2 + AVX-512 Q8_0) sharing activation loads, bit-exact gate extended (5 types × 3 block counts × ntok 1/3/4/5/8/9 × order); 6-thread 3050 bench (12288×2048×256): Q8_0 127.2→113.1 (−11%), Q6_K 124.0→97.7 (−21%), Q5_K 81.7→74.3 (−9%) → **shipped opt-in only** (`SPILE_ROW_PAIR=1`), default off. So that shape is not activation-read-bound.
- **Decode profile corrected** (spile-w48, 3050, 86.8 ms/token = 11.50 tok/s): `attn.delta 14.31 + attn.full 7.97` (separate lines), **hc mixes 14.65** (2 mixes/layer = 82/token; the glue line divided by LAYERS=41 and reported half), `moe.compute 36.73`, **head 11.65**, applies+ple 1.41. Both decode attempts (pair kernels for attention/hc, shared Q8Act) measured slower → reverted. HC streams 351 MB/token at 24 GB/s (DRAM-bound); full-attn tensors 218 MB at 27 GB/s.
- Gates: fmt, clippy both sets, 176 default / 182 all-features.

### 2026-12-17 — wave 48: prefetch gated to chunk ≥64 (fixes 12 GiB short-prompt thrash), blocked transpose 14.4→2.8 ms on 3050, scratch zero-fill gone; e2e **29.4→29.7 tok/s**, hc mixes −0.2; qact decode 11.8 warm (was cache-order artifact)

- **Prefetch thrash fixed** (`block.rs`): ReadAhead fired on every prefill chunk (a 5-token prompt advised 12,198 MiB over 39 layer windows, evicting the cache; decode right after fell to 4.75/7.58 tok/s vs 9.44/7.13 with `SPILE_PREFETCH=0`). Now `prefetch_min()` (`SPILE_PREFETCH_MIN`, default 64): no worker when `min(tokens.len(), chunk) < 64`, `issue()` skipped on short chunks (prompt-tail chunks too); chunk ≥ 256 keeps the cold-prefill overlap. Verified: short-prompt decode with default prefetch shows 0 readahead lines and 11.81 tok/s qact warm / 9.90 base.
- **Decode "regression" explained**: unmodified w46 on the quiet 3050 gives qact `moe.compute` 34.5–40.4 ms (wave-30's 34.8); the 58.9/85 ms readings were the 12 GiB advice's cache pollution seen from decode. Warm qact decode 11.81 tok/s (9.39 first run after a cold-ish cache; base 9.9), no tokens=1 dispatch change.
- **Routed timer truth**: the wave-45 stamps existed only in `grouped_flat` (qact + tokens ≥ 256); `grouped_windows` and `PerToken` were untimed while `moe.routed` wraps all — two different populations, both normalised right. `moe.rs` now has two stamp banks with call counts + wall clocks (`moe sub-stage profile [grouped|per-token]: N calls … sum S | wall W | unstamped G`), stamping `xs_q/gate/act_q/down/scatter` in the per-token path too.
- **transpose_token_major** (`tensor.rs`): strided 12.6 MB walk → 32×32 tile transpose in a 4 KB stack tile (contiguous loads/stores); windows ≤1024 elements keep the direct loop. Microbench 12288×256 bit-exact: **14.4–14.6 → 2.7–3.0 ms (4.9–5.4×)** on the 3050. **Scratch zero-fill** removed: `matmul_rows_scratch*` now grow-only `if scratch.len() < rows*tokens { resize(…, 0.0) }` and use `[..need]` (kernels write every slot; attention pools one tmp across q/k/v/o → was 4×12.6 MB memset per layer-chunk). Bit-exact (tests 176/182 green, clippy both, fmt).
- **E2E** (512 tok, 6T, qact, quiet 3050, 2 interleaved rounds): old w46 29.65/29.15 → new w48 **29.96/29.51 tok/s** (+1.2%); hc mixes 2.94/2.98 → 2.75/2.74; attn.full ~4.0 (flat); moe phase −394 ms/512 fwds per lane B (−3.5%), moe.routed 15.76→15.33; ids `18cddd26e78fdbc3` old==new.

### 2026-12-16 — wave 46: DeltaNet qkv used the per-token nt kernel for 29/30 layers (mixed Q5_K/Q6_K kinds; gemm gate only kind 3) → added weight-stationary Q6_Q8/Q5_K gemm kernels → **delta 9.5→4.9 ms/tok, e2e 25.5→28.6 tok/s (+12%)**; next-layer MADV_WILLNEED readahead (cold +19%, warm no-op); attention: no lever left in file

- **cuda_delta — the big one**: runtime log showed mixed kinds per layer (`attn_qkv_gate` 26×Q5_K, 3×Q6_K, 1×Q8_0; `ssm_out` 22×Q6_K, 8×Q8_0), and the gemm gate was `kind == 3`, so 29/30 qkv projections fell through to `q5rp_nt`/`q6rp_nt` with `grid.y = m` → one full 26.7 MB record read per token (110 GB/s = 3050 peak). New `matvec_body_q6rp_gr`/`_q5rp_gr` (NT=8 tokens × ROWS=2 rows/warp, decode + slot order + shuffle tree copied verbatim from the one-token bodies) + gate routes `4 → q6rp_g8r2`, `5 → q5rp_g8r2`; one-shot `proj arm:` log. 3050: **attn.delta 9.5 → 4.90 ms/tok** (proj 242 → 71–88 µs/lane-token), e2e **25.5 → 28.6 tok/s** (3 interleaved rounds: old 25.27/25.76, new 28.76/28.57; r1 old noisy 22.21), ids `18cddd26e78fdbc3` all six. 18 cuda_delta tests on-3050 pass. Next knob: GEMM_ROWS=1 or 16-token group; proj now decode/issue-bound at 71–88 µs.
- **MoE memory prefetch** (`tensor.rs` + `block.rs`): `MappedRange(Arc<Mmap>, start, len)` + `willneed()` (MADV_WILLNEED), `Qt::mapped_range()`; `ReadAhead` worker thread fed `mpsc` byte ranges from `prefill_core`, issuing layer i+1's gate/up/down expert ranges before computing layer i (wraps at chunk end, joined at prefill end); `SPILE_PREFETCH=0` disables; profile line `readahead: N MiB advised over K layer windows` (79 windows, ~24.8 GiB). 3050 (noisy box, load 2.15): cold round routed 24.80 → 20.05 ms/tok (8.83 → 10.44 tok/s, −19%); warm round a no-op as designed (16.03 vs 16.02; pgpgin frozen, Cached 13.0 GB flat, zero major faults). Warm routed in the clean w46 vs w45 A/B: ~15.5 (noise, same). Bit-exact.
- **attention.rs**: no edit — no bit-exact lever left in the file. Corrections recorded: `attn_qkv_gate` is the *linear-attention (DeltaNet)* qkv_gate, not full attention; full attention owns separate `attn_q` 8192×2048 (Q5_K/Q4_0), `attn_k`/`attn_v` 512×2048, `attn_output` 2048×4096, BF16 indexer; `idx_q` suffix is dormant at 512 tokens (`indexer.top_k = 2048`); the glue sub-timers only count the ~2 decode tokens (divisor bug in profile — published per-call µs are decode-sample, not prefill).
- Gates: fmt, clippy both sets, 176 default / 182 all-features; v46 A/B integrated old w45 vs new w46: attn.delta 9.63/9.56/9.63 → **4.92/4.89/4.91**, attn.compute ~13.6 → ~9.0, attn.full 3.88–4.12 → 4.07–4.13, routed ~15.2–15.7 (noise), tok/s 25.27/25.76 → 28.76/28.57.

### 2026-12-16 — wave 45: memory-supply truth for MoE routed (glue 0.7%, bench ≠ served stream); DeltaNet sub-stage split at performance governor (qkv read-bound; pinned staging −1.3 µs/lane-token); hc norm+Q8Act fused (stage pair 4.0→1.8 ms/mix); e2e flat at 25.7–25.8 tok/s

- **moe.rs**: `grouped_flat` gate/up/down buffers now thread-local `resize` (no 24 MiB alloc+zero-fill per layer-chunk); new `SPILE_MOE_PROFILE=1` sub-stage timers: per 43.4 ms chunk-layer: gate 14.2, up 12.8, down 14.2, act_q 0.86, scatter 1.04, xs_q 0.26 → **glue 0.7%**; mimic bench now also times the served path (60.9 vs 64.8 ms chunk-layer); the "10.2 ms predicted" was kernels on a 348 MB fake tensor in RAM, while serve streams 348 MB/layer-chunk from a 26 GiB mmap on the 15.7 GB box — same binary swung 43.4 → 91.6 ms/chunk-layer with page-cache state. Chunk 512 still a wash. No routed win landed (memory supply, not moe.rs).
- **cuda_delta**: pinned `x_host`/`y_host` staging in `ChunkScratch` + reused pinned buffer instead of per-sub-batch `vec!` (read 3.22 → 1.90 µs/lane-token, total 318 → 316); `chunk_rows()` + `SPILE_DELTA_CHUNK` knob (16 kept; 64/256 no change). Re-measured under governor=performance: upload 1.6, factors 3.1, **proj 241–242**, conv 1.8, delta 28.6, out 37.7, read 2.2 µs/layer-token — proj arm-invariant across sub-batch size and `SPILE_DELTA_GEMM=0` leaves it untouched (open puzzle: which arm qkv actually takes in situ; see wave 46). GPU clocks during prefill 1057/1462/1552 MHz p10/p50/p90, 16.4 W, 16.9 % util — not throttled.
- **hc.rs**: `norm_streams_quant_into` fuses RMS-norm with the `Q8Act` quantize of xn (same ascending sum order per stream — `to_bits` test vs two-pass norm and vs whole qact mix); `mix_batch` reuses thread-local `XN_BATCH` (no 8 MiB alloc/zero per mix); new tests `the_fused_norm_quantize_is_bit_exact_to_the_two_pass_norm`, `the_fused_activations_reproduce_the_two_pass_qact_mix`. Norm+acts stage pair 4.04/3.97 → 1.85/1.69 ms/mix (−2.2); mix-level e2e delta unproven (box noisy); down+up rowmajor (4.6–6.5 ms/mix) are tensor.rs kernels out of hc.rs's reach.
- **E2E 3 interleaved pairs w44→w45** (512 tok, 6T, qact, chunk 256, box quiet): old 26.67/25.43/25.35 (mean 25.82) vs new 26.00/25.67/25.45 (25.71) — **flat**; ids `18cddd26e78fdbc3`; gates 176 default / 182 all-features, clippy/fmt clean.

### 2026-12-16 — wave 44: THE projection-kernel root cause — attn qkv/q are Q6_K/Q5_K and `multi_q8_act_supported` lacked them (per-token decode 256×); added multi Q6_K/Q5_K kernels; attn.full 5.3→4.1 ms/tok, e2e 25.1→25.8; chunk 512 a wash; box governor powersave→performance

- **Root cause of the 53–66 GMATC/s projection path** (wave 43b lane): the checkpoint's `attn_qkv_gate` is Q6_K/Q5_K (Q8_0 only on blk.0) and `attn_q` is Q5_K; only `attn_o` is Q8_0. `wants_quant_act()` is true for K-quants but `multi_q8_act_supported` listed only Q8_0/IQ3_XXS/IQ4_XS → `matmul_rows_scratch_acts` fell back to the per-(row,token) `dot_row_q8_act`, re-decoding each weight row 256× per chunk (the transpose is only ~0.1 ms). New `multi_q8_act_q6_k` / `multi_q8_act_q5_k` (MULTI_TILE=4, block bytes decoded once per tile, per-token `acc0`/`acc1` + `hsum(acc0+acc1)` mirroring the single-token kernels), registered in `MultiActKernel`/dispatch; `multi_act_row_kernels_match_single_token_bits` extended to Q6_K/Q5_K; new `attn_proj_bench` (12288×2048×256 exact shape) in tensor.rs.
- **E2E** (512 tok, 6T, qact defaults, interleaved; box CPU governor switched from `powersave` to `performance` via passwordless sudo — removes the ±20% swing): old w42 25.67/24.46 → new w44 chunk256 **25.94/25.63 tok/s**; **attn.full 5.13/5.52 → 4.02/4.13 ms/tok (−22%)**; ids `18cddd26e78fdbc3`. **Chunk 512 a wash**: routed 14.9/15.3 → 13.85 (−8%, the stream halving did show) but hc mix +0.75 (bigger buffers), attn same; total 25.59/25.29 → keep chunk 256. Gates: fmt, clippy both sets, 174 default / 180 all-features.

### 2026-12-16 — wave 43b: attn.full profile — 89% is the two int8 projections (qkv 73%, o 16%), core 8%; hoisted act quantize (4→1 pass) + pooled chunk scratch + chunk-parallel norm/rotary (−5%, ~4.9–5.2 ms/tok)

- **attention.rs profile at chunk 256 qact** (per layer-chunk 256 tokens, 10 layers): attn_proj (q 12288×2048 + k/v + idx_k, int8 multi-act) 127–151 ms = **73%**; attn_o (2048×4096) 28–32 = **16%**; attn_core 6–22 (grows with pos) = 8%; norm_rope 2.4–4.0 = 2%; idx_write <0.5%. So everything attention.rs owns is already small; the wall is tensor.rs's qact projection kernels (~53–66 GMAC/s); the 4.5 ms/tok target is not reachable in attention.rs.
- **Shipped (bit-exact)**: q/k/v/idx_k share ONE `Q8Act::quantize` per chunk row via `matmul_rows_scratch_acts` (4→1 passes); pooled per-thread chunk scratch (qboth/kall/vall/idxk/q_all/gate_all/out_all + transpose scratch) instead of ~37 MB of fresh pages per layer-chunk; per-token norm+rotary runs chunk-parallel; KV rows written one pass; core allocates nothing per token. E2E frequency-controlled (`attn.full/moe.routed`): 0.370 → 0.348 = **−5.9%** (best state 5.38 → 5.29 ms/tok); ids `18cddd26e78fdbc3` all 8 runs. Note: the box's `powersave` governor makes attn.full swing ±20% between identical runs.
- Next bit-exact win noted: `w.idx_q.matvec` still per-token once ctx > indexer_top_k (batch the suffix; at 512 tokens vertex-free).

### 2026-12-16 — wave 43a: MADV_SEQUENTIAL on ≥64 MiB weight mappings (cold 512-tok prefill 86→39 s, routed 128→29 ms/tok, warm unaffected, bit-exact); hc reduce tiled 16×16 (2.76→1.84 ms/chunk; scalar expf is the floor)

- **tensor.rs — the 26 GiB weight map is 1.8× the 15.7 GB RAM** (not 14 GB as assumed): sampled meminfo/vmstat across 512-token chunk-256 qact prefills: cold fresh process 84.8 s, **126.5 ms/tok routed**, 2.14 M major faults, 9.8 GiB read; warm 21.7 s, 16.2 ms/tok, 0 major faults. mmap was plain `Mmap::map` (no madvise; `prefetch.rs` is an expert-prediction EMA, not memory prefetch) → every page faults at the 128 KiB readahead ceiling (~170 MB/s effective); the served 15 ms/tok is the warm state and the wave-42 29 ms/token outlier is a partial-cold event (serve holds ~2.4 GB RSS). `Qt::from_mapped` now `advise_range(Sequential)` for mapped windows ≥64 MiB (exactly the three per-layer expert tensors; small reused tensors keep default advice, else their pages get dropped), env `SPILE_MADVISE` (seq default/off/random/willneed/normal) + `SPILE_MADVISE_MIN_MB`, best-effort (never fails a load). Measured same binary, env-switched on the 3050: cold 90.2 s / 128.0 ms/tok → **39.0 s / 29.2 ms/tok** (e2e 5.9 → 14.9 tok/s); warm 26.1 s/19.2 → 22.6 s/17.1 (no drop-behind penalty); `ids [...]` byte-identical to w42 across all runs.
- **hc.rs reduce** (`reduce_batch_rowmajor`): tiles both axes at 16 — a 16-element band of 16×hc_count gate rows is gathered once into a [token][element] sigmoid tile so `xn` reads/FMA/`out` stores move 16-float chunks (scalar tail for non-multiples). Bit-identical (same ascending-s sum, `inv` last): 2.23–2.76 → **1.84 ms/chunk** (−17..−33%). Finding: the reduce's floor is the 2.1 M scalar `expf` per chunk — token-major reduce 1.55/0.92 ms = exp alone (0.95–1.5), row-major 2.76/2.23, and with exp removed 2.41/2.13 → the gap was the address pattern, not exp; any vector/approx sigmoid would break bit-exact/md5. Rejected: token-major gate via transpose (0.78 ms strided pass, wash); up via per-token window matmul (11.8 vs 5.1 ms). E2E 3050 four interleaved pairs: 24.06 vs 23.97 tok/s — a wash inside ±10% spread; mixes 3.00/3.01 → 3.03/3.05.

### 2026-12-16 — wave 42: MoE flat fusions (silu·up into quantize, prod buffer gone; flat bench 67.1→63.5 ms, −5.4%); DeltaNet m=1 arm disproven (never runs at chunk 256); hc qact test + rowmajor-reduce is 30% of mix (next lever)

- **moe.rs**: `silu(gate)*up` folded into the down-activation quantize (no `f*total` activated buffer), `prod` staging buffer removed (each pick's `down` column read straight from its expert block in route order; trailing zero row stands in for a missing expert so the slot still adds +0.0). Mimic bench on 3050 (256 tok/256 experts/k=8, SPILE_QUANT_ACT=1): flat **67.12 → 63.48 ms (96.0 → 101.5 GMAC/s, −5.4%)**, windows 80.1→86.0; glue is only 3.1% of a chunk-layer. `SPILE_GROUP_ROWS` 8/16/32/64/128 = 67.2/66.9/67.1/64.7/69.9 ms (±3%). **Where the bench→e2e gap is**: mimic = 0.248 ms/token-layer × 41 = 10.2 ms/token vs served routed 15.1–15.7, and the same binary hit 29.02 vs 15.14 ms routed minutes apart — a chunk touches 41 × 348 MB ≈ 14.3 GB of expert bytes on a 14 GB host, so served routed is dominated by the expert stream / page cache, not glue. E2E 24.66/24.67 → 24.57/24.14 (noise; ~1.3% ceiling), ids `18cddd26e78fdbc3`.
- **cuda_delta — no change (premise disproven)**: `block.rs:1151` passes the whole chunk to `run_chunk`; the per-token m=1 chain only runs for a <16-token tail (empty at 512/chunk 256), and both projections take `launch_gemm` (runtime `chunk on … gemm=true`). `SPILE_DELTA_HOST=1` in situ: upload 1.6, factors 3.2, proj 228–234, conv 1.9, delta 29, out 36–37, read 3.4 µs/lane-token. A `q8rp_g16r1` experiment (half the record bytes: 1.67 vs 3.34 MB/token, 18/18 tests bit-exact) measured **no change** (9.61/10.44 → 9.76/10.89 ms/tok) → not record-traffic bound; in-situ 243 vs isolated 66.6 µs/token = issue/latency-bound under the CPU expert stream's power budget. Reverted. Next: sample `nvidia-smi` clocks/throttle through a prefill.
- **hc.rs**: `mix_batch_quant_into` refactored → `mix_batch_quant_gated(…, qact: bool)` (same env decision); new tests `the_qact_batch_mix_tracks_the_per_token_mix` (int8 body asserted to run; tolerance — max abs diff 4.47e-2 from the int8 activation trade) and `the_rowmajor_reduce_is_bit_exact_to_the_scalar_sum` (`to_bits`). Profile (5060): whole mix 12.0–14.4 ms per 256-token mix = **reduce 3.4–4.7 (30%)** > up row-major 3.5 > down+acts 2.9 > norm 2.0 > acts 0.95; the same arithmetic token-major measured 1.8–2.0 ms vs 3.4–4.7 row-major (2.1 M expf/mix; row-major kills ILP). No optimisation landed (box unreachable from that lane); queued.

### 2026-12-16 — wave 41: hc quant-act batch path (mixes 8.3→6.0 ms/tok), DeltaNet projection truth (chunk path 66.6 µs/token isolated, not 240 — that was the m=1 arm), flat MoE default back on for chunk≥256; e2e qact **24.4 tok/s** (+5.8%), base 13.06

- **hc.rs** (+363): `mix_batch_quant_into` (SPILE_QUANT_ACT=1-gated, clean fallback): acts quantized in parallel → `matmul_rows_scratch_acts` (down) → silu → parallel low-rank acts → `matmul_groups_acts_rowmajor` (up, row-major, no 8 MiB tmp/transpose) → `reduce_batch_rowmajor` (16 tokens/task, same ascending-s sum order, verified 0 differing bits); chunk norm `par_chunks_exact_mut`; thread-local GATE_RM/MM. Cause found by `bench_hc_mix_batch`: both matmuls were already on int8 multi-act; the cost was serial per-row `Q8Act::quantize` inside the window call (≈6.6 ms of 11.2 ms per mix) + row-major tmp/transpose + serial norm/reduce. **attn.mix+moe.mix 8.14–8.43 → 5.96–6.01 ms/token (−26%)**; ids `18cddd26e78fdbc3` all arms. (Only correctness check is the ignored bench printing diff 0 — a real gated test is still owed.)
- **cuda_delta**: kernel-only bench on the 3050 (`bench_proj_kernel`/`launch_proj_cfg`/`spile_delta_read_probe`): read probe 19.7 µs/token (169.5 GB/s traffic ceiling), gemm g8r2 @256 66.6 µs/token (50.2 GB/s), @512/split4 57.7, **m=1 `stage_proj` 165.4 µs/token**. Wave-40's "proj 240 µs at 14 GB/s" was the m=1 arm (stage_proj) — the chunk path uses gemm; the three "invariant kernels" were only reachable from `launch_mv_nt`. Instruction-bound at ~1.6 instr/MAC (one scalar x load per MAC, forced by the bit-exact element map), not an occupancy wall; in-situ ≈2.9× isolated (power-capped clocks + expert DRAM traffic). `launch_gemm` tall projections (rows ≥ 4·cols, rows%32==0) → 512 threads, grid.x×4 (geometry only), chunk proj 86–89 → 83–85 µs/token. Next: remove the m=1 projection arm from the served prefill path (~100 µs/layer-token, delta ~7.3 ms/tok).
- **moe.rs**: flat pass default for chunk ≥ 256 again (`FLAT_MIN_TOKENS=256`; w37 fixed the layout and pinned bit-exactness; flat measured routed 13.77 vs 15.6 at w37), `SPILE_MOE_FLAT=0/1` override; new ignored `mimic_chunk256_bench` (real per-expert token sets: every expert 8 members) for the remaining bench→e2e gap (lane's code compiled/ran only at integration; gates green).
- **E2E w40→w41** (512 tok, 6T, env unset, qact, interleaved): 23.68/22.55 → **24.62/24.29 tok/s**, routed 15.2–16.7 → 15.4–15.7, attn.full/delta flat (delta 9.56), hc 8.3 → 6.0; ids `18cddd26e78fdbc3`; base 13.06 (`bbe42afc2aff24a7`). Gates: fmt, clippy both sets, 172 default / 178 all-features.

### 2026-12-16 — wave 40: MoE router tiled AVX2 (route 3.0→2.5 ms/tok, bit-exact); multi-acc qact kernels measured −11% e2e → reverted; 3050 DeltaNet stage split: proj 240 µs/layer-token invariant across 3 kernels (7.2 of 9.6 ms/tok, ~14 GB/s effective = latency wall)

- **MoE router** (`moe.rs`): `route_logits` was already chunk-batched, but `gate_inp` is F32 and `matmul_rows_scratch` has no F32 path → row-outer/token-inner scalar `dot_row` (one 8 KiB weight + 8 KiB activation read per output, 65536 pairs/layer). New `route_f32_tiled` + `route_tile_2x4`: AVX2 2-rows × 4-tokens register tile over 32-token L2 blocks, parallel over row pairs, row-major scratch + transpose; `SPILE_ROUTE_TILED=0` for the old path; new test `tiled_router_is_bit_exact` (vs per-token `Qt::matvec`, `to_bits`). 3050: moe.route 2.98/3.13 → **2.52/2.51 ms/tok (−18%)**. Remaining 2.5 ms is the non-FMA mul+add chain at ~28% of a 2-port FMA build (needs FMA = numerics change or wider than AVX2 allows).
- **llama-style 2-accumulator qact kernels**: re-applied all 12 recipe points (even→acc0/odd→acc1, single+multi lockstep, MULTI_TILE_IQ 8→4, MULTI_TILE_IQ_PAIR 4→2), gates green (171/177), multi-vs-single `to_bits` pass — but measured **slower**: IQ3 multi 47.2–47.8 → 34.1–34.5 GMAC/s (−28%), IQ4 56.6–63.2 → 48.7–49.5 (−18%), 3050 e2e qact 22.96/21.91 → 20.10/19.89 tok/s (−11%). Cause: group loop is decode-bound, not add-latency-bound, and the smaller tile halves tokens per row decode. **Reverted** `quant.rs` to `8671021` (recommendation followed; base arm untouched 12.77 vs 12.75).
- **DeltaNet 3050 stage split** (`SPILE_DELTA_HOST=1`, µs/layer-token): upload 1.6, factors 3.1, **proj 239–241**, conv 1.8, delta 28.6, out 37.1–37.6, read 2.9. gemm8r2 vs t4 vs gemm4r4: proj invariant to 0.5% — gemm only moves `out` (43.4→37.1). Not compute-bound (105 GMAC/s ≈ 2.7% fp32), not traffic-bound (3.3 MB/token ⇒ ~30 µs at t4's own implied 111 GB/s): runs at **~14 GB/s effective = latency/issue wall**. `g4r4` (ROWS=4/NT=4) +2.3% on 5060 but regressed on 3050 → reverted. Next: standalone 3050 kernel timing (block size/occupancy/vector loads); cuda_delta files left byte-identical to HEAD.
- **E2E w38→w40** (512 tok, 6T, env unset): qact 22.42 → 22.55 tok/s (route/attn/delta gains inside noise), ids `18cddd26e78fdbc3` all arms; base 12.78 (`bbe42afc2aff24a7`). Gates: fmt, clippy both sets, 172 default / 178 all-features tests.

### 2026-12-16 — wave 39: attention F16C + AVX2/512 KV decode/GQA core (attn_core 135→69 µs, attn.full 5.6→5.5); DeltaNet weight-stationary GEMM (q8rp_g8r2, 1.38× proj on 5060; 3050 e2e delta 9.7→9.6); multi-acc qact lane wiped by tree collision (recipe kept, re-dispatch)

- **attention.rs**: `decode_f16` runtime-dispatched `_mm256_cvtph_ps` (half 2.7.1 already runtime-detects f16c under std — the wave-38 "scalar half fallback" note was wrong; the real issue was the whole file compiling to baseline SSE2 without target features). New `k_row_scores_8`/`k_group_scores` (8-wide `add(mul(..))`, no FMA), `v_fold_16` (AVX-512F) / `v_fold_8` (AVX2) + scalar tails; tests: all 65536 f16 patterns F16C-vs-half `to_bits` (NaNs skipped), hd×group core bit-identity extended to group 8. 3050: **attn_core 135.8/142.8 → 69.6/68.6 µs/call (−49%)**, attn.full 5.64/6.09 → 5.47/5.65 ms/tok, ids `18cddd26e78fdbc3` all arms.
- **cuda_delta**: `spile_delta_matvec_q8rp_g8r2` (`matvec_body_q8rp_gr<NT=8, ROWS=2>`: shared activation loads across 2 weight records, 64-accum budget) + `matvec_gemm`/`gemm_on` (`SPILE_DELTA_GEMM=0` = t4 arm), `launch_gemm`, selection gate, `q8rp_gemm_bits_match_one_token`, `bench_gemm_ab`. 5060 real-shape chunk A/B: gemm8r2 1311.9 µs vs t4 1809.2 µs (**1.38×**, proj 113→82 µs/layer-token); the brief's 16-token one-record kernel measured 0.59× (activation-load bound) and is recorded as a dead end. 3050 e2e: delta 9.69/9.79 → **9.59/9.64 ms/tok** (marginal here; gemm=true in the chunk log).
- **Multi-accumulator qact kernels (llama-style)** were implemented and unit-tested by lane A (2 acc even/odd group, single+multi lockstep, MULTI_TILE_IQ 8→4, benches IQ3 multi 35 GMAC/s etc.) but the shared `quant.rs` was reverted mid-run by another lane's tree edit — not landed; the 12-point re-apply recipe is in `spile-lanes40/laneA/evidence.md` and is queued.
- **E2E w38→w39** (512 tok, 6T, env unset, qact): old 22.90/21.67 → new 22.39/22.14 (flat in noise; attn/delta gains ~0.4 ms of 46); base 12.79 (ids `bbe42afc2aff24a7`). Gates: fmt, clippy both sets, 171 default / 177 all-features tests.

### 2026-12-16 — wave 38: CUDA DeltaNet chunked prefill (delta 11.0→9.7 ms/tok) + 8-head SIMD GQA core (attn.full 6.5→6.1); row-pair kernels slower → opt-in; e2e qact **21.8 tok/s** (was 20.9), base **12.7**; ids unchanged

- **CUDA DeltaNet chunked prefill** (`cuda_delta.rs/.cu` + block.rs branch): `CudaDelta::run_chunk(w, x, n)` runs a chunk in 16-row sub-batches — one upload, four launches, one readback (was 5 graph nodes + 2 copies + 1 sync *per token*); new `_nt` kernels (token on grid.y), `spile_delta_matvec_{q8rp,q6rp,q6rp2}_t4` (4 tokens per decoded record), token-loop conv/update-gate kernels; per-token tail for non-multiples; fallback to per-token chain when kernels/VRAM missing. HW tests `chunk_matches_token_loop_bits`, `q8rp_t4_bits_match_one_token` (to_bits, state equal); 17 cuda_delta ignored tests pass. **attn.delta 10.99/11.10 → 9.78/9.72 ms/tok (−11.5%)**. Remaining delta cost is the input projection (240 µs/layer-token, DRAM-bound re-reading 26.7 MB per token) — needs a weight-stationary GEMM (shared-staged rows, 8–16 tokens, or persistent CTA streaming records once).
- **GQA core SIMD across the 8 query heads of a kv group** (`attention.rs`): queries transposed once per token (thread-local `qt`), the K pass runs one 8-lane accumulator over `d` — lane `j` adds `q[j][d]*k[d]` in the same order as `dot`, no FMA/reassociation → bit-exact. Lane measured attn_core 311→134 µs; e2e attn.full 6.52/6.87 → **6.10/6.07** ms/tok (attn.compute 17.5–18.0 → 15.8). Next: F16C runtime-dispatched KV decode (scalar `half` fallback is the remaining core cost).
- **Row-pair blocking of the multi-act IQ3/IQ4 kernels**: implemented (`multi_q8_act_*_rowpair`, `to_bits` test), measured **slower** (IQ3 −25%, IQ4 −1..−4%) — halving the act tile costs more independent chains than shared loads buy; gated `SPILE_ROW_PAIR=1`, default off. Thread scaling re-measured (pair off, local Zen4 streaming bench): t1 23 → t6 115–132 → t12 182–185 GMAC/s (5.0–5.7× / 7.9×), so the flat parallel region distributes fine; the 3050's ~4× is its environment/SMT.
- **E2E interleaved, 512-token prefill, 6T, env unset (qact)**: old w37 21.41/20.44 → **new w38 21.81/21.73 tok/s (+4%)**, routed noise, ids `18cddd26e7` both; base 12.00 → **12.68**, ids `bbe42afc2a`. (First w38 run was flat because `CARGO_TARGET_DIR` had leaked in the shell and the "new" binary was the stale w37 build — rebuilt clean; note for future builds.)

### 2026-12-16 — wave 37: flat MoE fixed & proven bit-exact (opt-in tie); per-window kernel resolve + memoised env (parity); hc mix_batch parallel tail (−1.2 ms/tok); e2e default qact **21.3 tok/s** (flat arm 21.8), base 12.0

- **grouped_flat layout bug fixed** (`moe.rs` only; kernel contract was right): flat read `gate[i*f..]`/`down[i*hidden..]` as member-major while `matmul_groups_acts_rowmajor` writes each block row-major `[row r][member j]` at `r*n+j`. Now non-empty experts get cumulative `f*n`/`hidden*n` block offsets, gate/up stay in block layout (silu·up fused), each member's activation is gathered from its strided column and quantized once for `down`, scatter reads `down[base + r*n]`. New test `flat_pass_is_bit_exact_to_the_windowed_reference` (to_bits, 40 tokens, 8 experts, top-3; negative control fails when stride reverted). 3050 chunk 256: flat 21.87/21.61 vs windows 21.63/20.55 tok/s (tie); chunk 512 both `18cddd26e7...`, last id 71; w36 flat reproduces the bug (last id 13). Stays opt-in (`SPILE_MOE_FLAT=1`).
- **quant/tensor**: `MultiActKernel` + `dot_row_q8_act_multi_k` resolve the kernel once per window instead of per row; `multi_avx512_forced()` memoised (was `std::env::var` per weight row); `SPILE_GROUP_ROWS` override. Local bench parity (t1 22.1/25.8, t6 131.7/158.5, t12 184/214 GMAC/s). AVX-512 re-test: IQ4_XS +7–10%, IQ3_XXS −27% t6; e2e neutral → opt-in stays. CPU freq on the 3050 box 800–4100 MHz (mean 3281) — no throttling; the 4× (not 5.5×) 6T scaling is memory + serial work.
- **hc mix_batch tail** (`hc.rs`): thread-local LO/GATE scratch via `scratch_len` (no 8 MiB memset/mix) + per-token parallel sigmoid reduction. attn.mix 4.76/4.82 → 4.22/4.22, moe.mix 4.73/4.84 → 4.05/4.14, hc total 10.40/10.58 → 9.21/9.33 ms/tok, bit-exact.
- **E2E verified w37** (512 tok, 6T, env unset): default qact **21.28 tok/s** (was 20.37 at w36; routed 15.64, moe 18.67, attn.mix 4.68), `SPILE_MOE_FLAT=1` 21.78 (routed 13.77), ids `18cddd26e7` everywhere; default base 12.00, ids `bbe42afc2a`.

### 2026-12-16 — wave 36: chunked prefill is now the default (no env needed); qact default = grouped chunk 256 windows → 20.1 tok/s (was 12.3), base default 12.0 (was 9.9); flat MoE demoted to opt-in (non-bit-exact gate layout, last token differed)

- **main.rs / serve.rs / block.rs**: chunked prefill used to be gated on `SPILE_PREFILL_CHUNK` being set (unset → sequential per-token loop). Now chunked is the default for any prompt >1 token; the chunk is `SPILE_PREFILL_CHUNK` or the arm's default (`block::default_prefill_chunk`: 256 under `SPILE_QUANT_ACT=1`, 64 otherwise). `prefill_core` also defaults mode to Grouped when the model's gate_exps wants quant-act (env `SPILE_PREFILL_GROUPED=0/1` still overrides), and reuses the hc mix norm (`mix_batch_with_norm` / `apply_batch_with_norm`) instead of recomputing it. Dump-stages and MTP-draft paths keep the sequential loop as before.
- **E2E 512-token prefill, 3050, RAYON 6, env unset** (ids md5 direct on the `ids` line — last generated token is what moves): default qact old (sequential) 12.28 → **new 20.13 tok/s (25.4 s, routed 17.0, moe 20.1), ids `18cddd26e7` bit-exact**; default base old 9.86 → new 12.00, ids `bbe42afc2a`; probe `17.06/18.58/20.35 tok/s` at chunk 64/64-grp/256-grp windows.
- **Flat MoE is NOT bit-exact**: with the flat path as default at chunk 256 the sampled token changed (510 vs 71 for windows; single 511-token chunk flat → 13) while windows is stable at 71 for chunks 32/128/256/384/511. Layout suspicion: flat treats the `matmul_groups_acts_rowmajor` output as member-major while the kernel doc says row-major per window block. `flat_enabled()` is now opt-in (`SPILE_MOE_FLAT=1`) only, and its doc records the finding.
- **Added ignored benches** in `tensor.rs` (`window_bench_real_shapes`, `grouped_stream_bench`): real gate 512×2048 IQ3 / down 2048×512 IQ4 / qkv Q8 windows, 1/6/12-thread pools. On the local Zen4 (Ryzen 7 260): streaming 244 MB chunk pass gives t1 23–26, t6 133–146, t12 180–201 GMAC/s (the "2×" in earlier kernel numbers was GFLOP/s). On the 3050's i5-11400H the same e2e routed is 13.1 GMAC/s 1T / 52.8 6T → kernel-side and scaling work continues.

### 2026-12-16 — wave 35: multi-act kernel throughput up (IQ3 +23%, IQ4 +55%, Q8 +15% GFLOP/s single-thread, bit-exact); grouped MoE "flat" single-region pass (tie at 64/256); qact prefill best 18.3 tok/s at chunk 256 grouped (+12% vs default) — kernel/GMAC math and thread scaling still unexplained (follow-up)

- **quant.rs multi-act kernels** (bit-exact to single-token tests): hoisted per-token act base pointers out of group loop; `MULTI_TILE_IQ = 8` for the single-accumulator IQ kernels (Q8_0 stays 4); IQ3/IQ4 decode two groups per step keeping each token's float order (group g then g+1); IQ3 index decode via 2×8-lane `vpgatherdd` (AVX2) / two joined 8-lane gathers (AVX-512); sign mask as `mask_sub(0,x)` under `movepi8_mask`. Single-thread bench (2048 cols, the bench's `2*cols*rows*tokens` counts GFLOP/s = 2×MAC): Q8_0 47.8→54.9, IQ3_XXS 32.6→40.1, IQ4_XS 39.7→61.6 @16 tok; AVX-512 arms 45.8/39.2/50.4 → AVX2 wins nearly everywhere, dispatch stays AVX2.
- **moe.rs/tensor.rs grouped "flat" MoE**: `ActGroup{start, rows, order}` + `Qt::matmul_groups_acts_rowmajor` run all expert windows of one family in ONE `par_iter_mut` over `(window, 32 rows)` jobs, output member-major (no transpose); `grouped_flat` does gate+up (one job list), silu·up parallel, down-activation quantize parallel, router-weighted scatter parallel; `SPILE_MOE_FLAT=1/0` override (default flat only ≥256 tokens). At chunk 64 flat trims routed 21.46→21.27 ms/tok; at 256 it is worse than windows (22.69 vs 20.41) — old per-window loop stays default under 256.
- **E2E 512-token prefill, quiet box (load 0.63), RAYON 6, qact, ids 18cddd26e7 all arms**: per-token chunk64 16.27 → grouped chunk64 17.13 → grouped chunk128 17.78 → **grouped chunk256 18.32 tok/s (27.94 s, routed 20.41 ms/tok)**; flat chunk256 17.06. So grouped+chunk256 is the best qact config: +12.5% over today's default. Default base arm unchanged (9.4 on loaded box; ids bbe42afc2a).
- **Open puzzle**: kernel bench single-thread 27–31 GMAC/s implies 6T ≈ 160+ GMAC/s, but e2e routed 20.4 ms/tok = ~50 GMAC/s total (1.03 GMAC/token) — ~3× gap; thread-scaling micro-test dispatched.

### 2026-12-16 — wave 34: delta-rule split kernel (bit-exact, opt-in; net loss → default stays fused); base-path grouped MoE 6.3→8.5 tok/s but still loses to per-token; default base prefill unchanged 11.8 tok/s

- **CUDA DeltaNet split kernel** (`src/cuda_delta.{rs,cu}`, +327, opt-in `SPILE_DELTA_TILES=n`, default 0 =
  fused): delta rule re-mapped from one block per value head (D rows) to grid.y = V × grid.x = tiles over
  state rows (128 threads/4 warps), key/q staged in shared once; gate tail split out as `spile_delta_gate2`.
  Bit-identical value/state at tiles 1/3/8/16/32 (`split_rule_bits_match_fused`). Kernel 12.2–12.6 µs →
  7.8–8.2 µs (tiles 8–16, −35%) — but a second graph node costs ~16 µs host dispatch → net ~12 µs/block
  **loss**; default stays fused. Wave-33's "upd+gate 72 µs, occupancy-bound" did not reproduce (whole
  upd+gate ≈ 12 µs, at its ~22 µs bandwidth floor; the 72 µs sample was a contended box) and the Q5_K upload
  bug did not reproduce either (13.1 vs 13.9 µs in the same run; 155 µs was one contended arm). Largest
  remaining delta lever: fold the 5 graph nodes → 3 (≈107 µs/block dispatch at wave-33's split; untouched).
- **Base-path grouped MoE** (`src/qwen4/moe.rs`, `src/tensor.rs`): `matmul_rows_scratch` tested
  `lattice::supported` before the register-tile branch, so `dot_row_multi` was dead on the base path;
  narrow windows (2..=8 tokens) now skip lattice and fall through to the bit-exact `multi_f32` kernels,
  plain path parallelises at rows >= 256, and `routed_mode` default follows the arm (Grouped only under
  quant-act). Grouped base arm 6.36 → 8.45 tok/s (routed 111.7 → 73.0 ms) — still slower than per-token
  (12.0 tok/s, routed 37.5), so the default stays PerToken. **Correction**: block.rs `prefill_core` already
  defaulted to PerToken (its own mode chooser), so the default base prefill was never the 6.3 tok/s grouped
  path — no default flip happened; verified w33 → w34 default base 11.67/11.82 → 11.84/11.86 tok/s
  (ids `bbe42afc2a`), i.e. unchanged.

### 2026-12-16 — wave 33: AVX-512/VNNI multi-act kernels (opt-in, e2e flat — default stays AVX2); CUDA DeltaNet profile: graph already on, upd+gate occupancy-bound, Q5_K upload fallback is 4.3 ms/token

- **AVX-512/VNNI multi-act kernels** in `quant.rs` (+663, opt-in `SPILE_MULTI_AVX512=1` / `=all`; default
  stays AVX2): `multi_q8_act_{q8_0,iq3_xxs,iq4_xs}_avx512` (512-bit `vpdpbusd`, 2 groups/iter, halves split
  before float math) and `multi_f32_{q8_0,iq4_xs}_avx512`; bit-exact test
  `multi_act_avx512_matches_single_token_bits`. Kernel bench (64 acts, 1T, GMAC/s): Q8_0 q8act 44.8→52.3
  (+17%), IQ4_XS 46.7→51.6 (+9%), IQ3_XXS 36.6→27.9 (**−24%**, no 512-bit vpsignb); f32 Q8_0 −2%, IQ4_XS
  −12%. E2E 3050 prefill chunk64 6T: qact moe.compute 29.2→29.0 ms/tok, prefill 15.96→15.76 / 15.81→15.59
  (flat; base arm round-1 +9% was cold-start bias). Target experts are IQ3_XXS (stays AVX2) and prefill is
  bandwidth-bound after the decode-once hoist. Also closed two dispatch traps (`SPILE_AVX512=1` no longer
  drops multi-token windows to the per-token loop; multi selection only reads `SPILE_MULTI_AVX512`).
- **CUDA DeltaNet step profile** (5060, real shape, no code change): wall 356.6 µs/block-token, device
  165.0 µs → kernels 46%; proj 43.0, conv 42.5, **upd+gate 72.1**, out 35.1, graph replay overhead ~107
  (~16 µs/node × 5), copies ~30. Graph capture is already ON (356 vs 526 µs with it off). Copies pinned,
  one sync/step, no per-step allocs. Levers left: upd+gate occupancy-bound (16 blocks, one per value head →
  block-split along state key rows); fold 5 graph nodes → 3 (~1 ms/token dispatch gap); fix the Q5_K
  generic-kind beta fallback upload (155.3 µs vs 10.7 µs → 4.3 ms/token if a real layer hits it).

### 2026-12-16 — wave 32: decode-once→dot-N multi-activation kernels (quant.rs, bit-exact) wired into `Qt::matmul_rows`; kv-head-outer GQA core; qact prefill 14.8→15.8 tok/s (+7%), base unchanged

- **Multi-activation row dots** (`src/quant.rs` +795): six AVX2 kernels `multi_{q8_act,f32}_{q8_0,iq3_xxs,iq4_xs}` behind
  `dot_row_q8_act_multi(ty, row, ActSel, out)` / `dot_row_multi(...)`: one weight group operand (widened quants,
  grid words + psignb masks, codebook slices, pre-scaled vectors) decoded **once** and dotted against
  `MULTI_TILE=4` activations; per-token accumulator/combine order equals the single-token kernel → `to_bits()`
  equality (test `multi_act_row_kernels_match_single_token_bits`, 3 types × 1/3/7 blocks × tokens 1..9, Q8Act +
  f32 + order). Declines when SPILE_AVX512=1 (different lane width). Wired transparently at the 4 `tensor.rs`
  matmul sites when `tokens >= 4` (per-token loop stays fallback). Kernel bench (2048×64, 64 acts):
  Q8_0 1.4–2.1×, IQ3_XXS 1.8–2.0×, IQ4_XS 1.2–1.7×; 38–48 GMAC/s int8. Q5_K/Q6_K multi kernels + AVX-512
  variants not done. Note `matmul_rows` is only on the quant-act path for these types — the base f32 path
  still uses lattice/dot_row loops, hence base unchanged.
- **kv-head-outer GQA core** (`src/qwen4/attention.rs`): new `Gqa::core` used by both `forward` and
  `forward_chunk`; each K/V cache row f16-decoded once per kv group (was once per query head, 8× at group 8);
  same dot/softmax/p·v order → bit-identical (`kv_head_outer_core_is_bit_identical_to_the_per_head_loop`
  covers group 1–3, f16+f32 caches, reordered keys). attn.core 895.9 → 642.0 µs/call (−28%), attn.full
  12.9 → 12.4 ms/tok in isolation — prefill e2e inside noise (decode was not the binding constraint).
- **E2E 512-token prefill, 3050, chunk 64, 6T, interleaved ×2** (w31 → w32): base 12.29/11.67 → 11.84/11.76
  (noise); `SPILE_QUANT_ACT=1` 14.86/14.71 → **15.85/15.73 tok/s (+7%)**; qact per-stage moe.compute
  30.1–30.5 → 29.4–29.5, attn.full 8.6 → 7.25, attn.mix 6.6 → 5.5. Ids md5 identical old vs new in both
  arms (`bbe42afc2a` base, `18cddd26e7` qact).

### 2026-12-16 — wave 31: prefill CPU attention row-parallel (attn.full 23.9→13.3 ms, prefill 10.7→11.8 tok/s, bit-exact); MoE grouped-order hoist + hc scratch reuse (both below bar); grouped MoE still a tie at chunk 64

- **wave 31 — `attention::forward_chunk` core now one chunk row per rayon job**
  (`par_chunks_mut(q_row)` + per-row K/V/score scratch; same per-head statements in
  the same order → bit-identical ids `bbe42afc2aff`). Verified on 3050 (512 tok,
  chunk 64, 6T, interleaved): old 47.84 / 48.22 s (attn.full 23.59 / 24.17 ms/tok)
  → new 43.35 / 43.25 s (13.32 / 13.37) = **10.7 → 11.8 tok/s (+11%), attn.full 1.8×**.
  Profile before: attn_core 54%, attn_proj 37% (already chunk-batched), o 7.5%,
  indexer/KV append 0.4% — the indexer was not the cost; dense GQA core was.
  Remaining levers: kv-head-outer iteration (each K/V row currently f16-decoded 8×
  for group=8, bit-exact, expected ~8× fewer core reads) and multi-accumulator dot
  (breaks dot-level bit equality — needs numerics call).
- **grouped MoE**: `matmul_rows_scratch_acts_ord` (pass `order` indices into the
  chunk's `xs_acts` instead of cloning one `Q8Act` per (token, expert): removes 512
  heap allocs + ~10 MB memcpy per MoE layer at chunk 64) — bit-exact, no default
  flip: chunk64 per-token vs grouped medians 8.49 vs 8.44 tok/s (box noise
  6.9–12.9 spans both); chunk256 grouped 7.06–10.86 vs per-token 9.14. With
  quant-act the routed stage is int8-kernel-bound (row bytes re-decoded per token),
  so grouping only buys L2 reuse at ~2 tok/expert; a real grouped win needs a
  decode-once → dot-N-acts IQ3_XXS×Q8_0 kernel in quant.rs.
- **hc**: breakdown 17.5 ms/token = mix_down 8.72 + mix_up 6.09 + tail 1.25 + norm
  0.86 (82 calls/token); the kernel is ~26–30 GB/s, not DRAM-bound (AVX2 headroom is
  in quant.rs `dot_row`). `scratch_len()` skips 65 KiB memset/mix (bit-exact,
  ids identical, e2e inside spread — sub-threshold, kept as strictly less work).
  `SPILE_QUANT_ACT=1` on hc: down unchanged, up 76.9→65.2 (drift → stays opt-in).

### 2026-12-16 — waves 29-30: decode attn split, templated CUDA attention (attn.full 18.6→13.2 ms), AVX-512 q8-act kernels (parity, opt-in), chunk-batched CPU attention prefill (+5%)

- **wave 29 — decode `attn.compute` now split** (`36f9602`): `step()` fills `attn.delta` /
  `attn.full` like the chunk path. Measured 3050 (-n 25, SPILE_PROFILE=1, delta 1536 + attn 1024
  + head 768): base 9.37-9.50 tok/s, attn.compute 32.05 = delta 13.46 + full 18.59 + other 0.02;
  `SPILE_QUANT_ACT=1` 10.79-11.76 tok/s, attn.compute 25.36 (10.78 + 14.58). Thread sweep
  6/8/10/12 flat on decode (8.3-8.6) and prefill (1.02-1.03x at 8-12); MoE rayon granularity and
  per-expert quantize hoist: no win (kernel-bound; reverted).
- **wave 30 — CUDA attention kernel templated on the weight kind + hardware `cvt.f32.f16`
  (asm) instead of the runtime kind branch and bit-twiddle half decode**: attn.full 18.59 →
  **13.21 ms/token** in decode (base decode 9.4 → 9.7-10.0 tok/s; qact arm 11.88 tok/s with
  attn.compute 22.31, moe.compute 34.80). 11/11 cuda_attention HW tests pass (ctx16384/65536
  marathons skipped in-suite).
- **AVX-512/VNNI quant-act kernels** added to quant.rs for IQ3_XXS/IQ4_XS/Q8_0/Q6_K/Q5_K, opt-in
  `SPILE_AVX512=1` (runtime dispatch, bit-exact vs AVX2 q8_act; default stays AVX2). Verdict on
  the i5-11400H: parity — single-thread GMAC/s AVX2 → AVX-512: IQ3_XXS 3.31→3.56, IQ4_XS
  14.99→15.08, Q8_0 14.82→15.80, Q6_K 17.96→17.82, Q5_K 13.33→13.43. Fixed a per-row
  `std::env::var` in `avx512_q8_act_available()` (cached via OnceLock; it had made
  SPILE_QUANT_ACT=1 moe.compute 127 ms/token).
- **Prefill chunk-batched CPU attention** (`attention::forward_chunk`, wired in block.rs chunk
  path for `LayerState::Attention` when n>1): q/k/v/o projections per chunk via matmul instead
  of per token; bit-exact (ids match); 512-token prefill 10.29 → **10.81 tok/s** (+5%) at 6
  threads vs the wave-29 binary on the same box. Modest, not the llama-sized win.

### 2026-12-16 — wave 27: serve-path decode measured, head hypothesis refuted, quantize skip for small rows (`e0d4644`, no commits)

Host for the serve numbers is the production MSI `lakshaya-gpt` (RTX 3050 Laptop, 4096 MiB) with
the shared box at load avg 2.6; kernel/CLI numbers are the sibling lanes' 3050/5060 runs named per
bullet. Lane evidence: `spile-lanes29/laneC/evidence.md` (serve path, this lane).

- **R2.1 / R3.1 (new evidence) — the serve path is now measured directly, and it is slower than
  the CLI band.** `curl http://127.0.0.1:18096/completion -d '{"prompt":"Once upon a time",
  "n_predict":32,"temperature":0}'`, warm, three repeats per arm, `predicted_per_second`:
  default serve (repack on, `SPILE_QUANT_ACT` unset) **7.38 / 7.47 / 7.50 / 7.62** tok/s
  (median **7.47**); `SPILE_QUANT_ACT=1` serve **7.68 / 7.84 / 7.99** (median **7.84**).
  The CUDA head really is in play — the live process carries `SPILE_CUDA_MB=768`,
  `SPILE_CUDA_DELTA_MB=1536`, `RAYON_NUM_THREADS=6`, `SPILE_KV=f16`, `SPILE_PREFILL_CHUNK=64`,
  boot log shows `CUDA: ... NVRTC 19 ms` + `CUDA DeltaNet: 30 resident layers`, and the device
  holds **628 MiB**. So serve decode **7.4-7.6** against CLI **8.6-10.7** (repack on) and
  **7.7-8.0** against CLI **10.9-11.7** (qact): serve sits **13-30% below** the CLI band and qact
  buys **+5%** here vs **+15-25%** there. qact output text differs from the default arm on the
  same prompt, matching the documented id drift.
- **R2.1 — why the two paths differ (diagnosed, `serve.rs` NOT changed).** The serve decode loop is
  `sample` → `block::forward` → `st.check()` with nothing extra per token; `predicted_ms` starts
  before prefill, and `prefix.store` only fires at 1024-token checkpoints (`SPILE_PREFIX_MIN=1024`),
  which a 4-token prompt never reaches. The gap is therefore configuration + environment, not a
  bug: serve runs the **expert cache at 1024 MiB** where the CLI arm is `--expert-cache-mb 0`,
  under `nice -n 10`, on a shared box, and per-token cost **grows with position** on the serve arm
  itself (7.84 at n=32 → **6.91** at n=128, same arm), so a 25-60-token CLI run and a long serve
  run are not the same quantity. No single small `serve.rs` edit covers that, so it is documented,
  not patched; the `cargo test --lib` gate did not apply.
- **R2.2 — `Q8Act::quantize` is skipped for small row counts (sibling lane, `tensor.rs`).**
  `Qt::matvec_rows` no longer builds an int8 activation when `out.len() < 128`, which is the
  4-row inject path: `apply_inj` **32.5 → 6.6 us/call** under `SPILE_QUANT_ACT=1`, giving back
  **+2.1 ms/token** on the opt-in arm. Flag-off (`SPILE_QUANT_ACT` unset) output is **bit-exact**
  against the pre-change binary, which is what makes it safe as a default-path change; the win
  exists only on the drifting arm.
- **R2.1 — the head hypothesis is refuted, and it was the second-ranked lever.** Profiling the CLI
  bench path attributed the head to **9-13 ms/token** even with a CPU IQ3 head, but the logits
  buffer (`vec![0.0; vocab]`, ~600 KB) is only **~60 us** to zero — so the cost is the Q8_0
  `248320x2048` matvec itself, not allocation or clearing, and the earlier "head is
  zero-fill-bound" reading is wrong. This is why the CUDA head wins **+16%** end-to-end (R3.4):
  it removes host-RAM streaming, not scalar glue.
- **R2.1 — parallel per-stream norm stays rejected.** Re-confirmed on this window's profile:
  **28.3 us/call** parallel vs **10.6 us serial** for the hc per-stream norm. The serial form
  ships; the parallel variant is not a lever and should not be revisited without a different
  decomposition.
- **R4.1 / ON2 — prefill chunk 64 re-confirmed as the serve default at 6 threads.** The wave-26
  interleaved two-round comparison (64: 13.26 / 10.54 tok/s; 256: 9.79 / 9.80; 512: 9.24 / 9.24,
  all bit-exact 513 ids) stands as the decision; nothing this wave moves it, and
  `scripts/serve-msi.sh` keeps `SPILE_PREFILL_CHUNK=${SPILE_PREFILL_CHUNK:-64}`. The 1.28x
  chunk-256 win remains a 12-thread-only effect.
- **R2.2 — Q6_K `repack2` e2e caveat carries forward.** The kernel win (**1.76x** proj, **2.02x**
  `ssm_out`) is real on the 5060, but the 3050 interleaved A/B (`SPILE_DELTA_Q6RP2=1` vs `0`,
  n=60) was **9.47 vs 9.61 tok/s** — a wash. Do not cite the kernel multiplier as an end-to-end
  gain on the 3050; the default keeps repack2 ON for bit-exactness, and the keep/flip decision is
  queued as wave-28 lane A.
- **UNVERIFIED, stated as such.** (a) The serve-vs-CLI gap is **attributed**, not isolated: no
  serve arm was run with `--expert-cache-mb 0`, so the expert-cache share of the 13-30% is
  inferred from configuration, not measured as an A/B. (b) Serve tok/s moved 7.38-7.99 across arms
  and sessions on a box at load 2.6, so read the qact +5% as "qact does not hurt on the serve
  path and may help slightly", not as a precise effect size. (c) `apply_inj` 32.5 → 6.6 us and the
  9-13 ms head split are the sibling lanes' measurements, quoted with their numbers, not re-run
  here.

### 2026-12-16 — wave 28: Q6RP2 default OFF (e2e wash), prefill quant-act 1.23x at 6T, serve expert cache 1024→0 (+22% serve decode) (`e00bba4` + serve script edit)

- **R2.1 — Q6_K repack2 default flipped OFF.** Interleaved 3050 A/B (run B, n=40, load logged):
  ON 6.67 vs OFF 6.62 tok/s (+0.8%), attn.compute 32.31 vs 33.12 ms (−2.4%) — both inside spread;
  wave 26's own A/B was 9.47 vs 9.61 the other way. Two vehicles, two binaries: no e2e gain,
  only the +23% Q6_K weight traffic is reproducible. `q6rp2_on()` now requires
  `SPILE_DELTA_Q6RP2=1|on`. 23/23 cuda_delta HW tests pass with the flip.
- **R2.1 — serve expert cache: 1024 MiB default → 0 (+22% serve decode).** Same box/binary
  interleaved, `/completion` n=48 predicted_per_second: with `--expert-cache-mb 1024`
  **7.08/7.65/7.82** then 7.53/7.55/7.49; with `--expert-cache-mb 0` **9.32/9.34/9.26** then
  9.12/9.07/9.14. `scripts/serve-msi.sh` now passes `--expert-cache-mb ${SPILE_SERVE_CACHE_MB:-0}`;
  after redeploy the script's own live completion read **9.35 tok/s**. This closes the wave-27
  serve-vs-CLI gap (CLI band repack-on 8.6-10.7): the 13-30% gap was the expert cache.
- **R4.1 — prefill quant-act at 6 threads: 1.23x** (base 10.24/10.43/10.51 → qact 12.72/12.74/12.81
  tok/s, 512 ids, chunk 64, ids byte-identical on this prompt). Below the 12T 1.45x — does not
  fully transfer. `matmul_rows_scratch_acts` added (tensor.rs) + grouped_routed quantizes chunk
  activations once (moe.rs) — bit-exact, no measurable extra gain (~0.03 ms/token).
  Profile at 6T: attn.compute 24.2 (delta 9.47 + full 14.68), moe.compute 51.4 (route 5.5 +
  routed 45.7); with qact moe 45.0 (gate_up 30.8→21.7, down 16.1→13.4).
- **Instrumentation gap:** `attn.delta`/`attn.full` are only filled by the chunk path
  (block.rs ~1136); decode's attn.compute has no kind split yet.

### 2026-12-15 — wave 26: Q6_K repack2 default ON, hc mix tail parallel, prefill chunk verdict at the serve thread count (`26e20b7`, no commits)

Host/arm for every 3050 number below is unchanged (`qwen4 … --expert-cache-mb 0`, DeltaNet 1536 MiB
+ `SPILE_CUDA_ATTN_MB=1024` + CUDA head 768 MiB, `RAYON_NUM_THREADS=6`, `SPILE_KV=f16`); kernel
numbers are the 5060 boxes in `spile-lanes27/laneA/evidence.md`. Lane evidence:
`spile-lanes27/laneC/evidence.md` (decode/glue), `spile-lanes28/laneC/evidence.md` (this window).

- **R2.1 / R3.1 — decode, two arms, unchanged by this wave.** Default (repack on): **10.70 tok/s
  bit-exact**. `SPILE_QUANT_ACT=1`: **11.96 tok/s**, ids **drift** (first divergence token ~11-33).
  Both numbers are wave25 measurements that wave26's two changes (repack2, mix tail) leave
  intact on their own arms (re-measured 2026-12-15 later in the day: repack-on 8.6-10.7,
  qact 10.9-11.7 — same ±20% band on the shared box).
  **llama.cpp reference, corrected 2026-12-15:** earlier single figure "12.62 tok/s" was one
  sample. Re-measured on the same host (llama-b13077 `llama-completion`, tf-llama.sh flags:
  `-ngl 99 --n-cpu-moe 40 --fit off -c 4096 -ctk q8_0 -ctv q8_0 -fa on -ub 512 -b 512 -t 6`,
  prompt "Once upon a time", -n 25): **12.18 and 17.42 tok/s** decode (prompt 14.5 / 23.6 tok/s).
  Its own server logs on the box: `llama-fast.log` median **12.56** tok/s decode (n=181, max
  25.25), prompt-eval median 69.3; `llama.log` median **19.9** tok/s decode (n=29, max 24.2),
  prompt-eval median 131. So the honest llama band on this box is **~12-20 tok/s decode,
  ~70-130 tok/s prompt** — spile is ~55-60% of llama's best median, near parity with its
  slower runs.
- **R2.2 / R3.3 — Q6_K `repack2` shipped ON by default, bit-exact, 1.76x on the projection.**
  The pack stores `d*q` as one product record (258 B per 256-value superblock vs 210 for the
  wave-25 repack), which removes the per-superblock scale multiply. Interleaved 3-round kernel
  bench, min of the reversed rounds: proj 12288x2048 **162.1 -> 92.1 us (1.76x** vs packed,
  1.14x vs wave-25), `ssm_out` 2048x4096 **59.6 -> 29.4 us (2.02x)**, ids and
  `state_roundtrip_bits` identical on every arm. Costs +23% bytes on Q6_K delta tensors only.
  The >=2.5x proj target is **NOT met**; what is left is the 6-bit unpack plus the `(p*q)*x` pair
  that bit-identity pins in place. **E2E caveat (2026-12-15):** a 3-round interleaved 3050 A/B
  (`SPILE_DELTA_Q6RP2=1` vs `0`, n=60) came out **9.47 vs 9.61 tok/s** — a wash; the kernel win is
  measured only on the 5060 (L2-resident) and has not translated to 3050 end-to-end. Verdict on
  the default (keep ON vs flip OFF) is queued as wave-28 lane A.
- **R2.1 — hc `mix_tail` parallelised over the output index (bit-exact, -0.83 ms/token).** One
  shared helper replaces the two hand-written serial tails; each element still accumulates over
  `s` in `0..hc_count` order then scales by `inv`, so every value is identical. `mix_tail`
  **25.3 -> 15.3 us/call** x 82 calls = **-0.82 ms/token** (attn.mix 7.70 -> 7.31), ids identical,
  29 ids printed before and after. A parallel *per-stream norm* was measured and **rejected**:
  28.3 us/call against 10.6 us serial.
- **R4.1 / ON2 — chunked prefill, chunk 256 vs 64, at 12 threads (wave-26 measurement).**
  512-token prefill, `SPILE_PREFILL_CHUNK` set, ids compared exactly:

  | chunk | prefill tok/s | ids |
  |---|---|---|
  | 64 | 8.83 | baseline |
  | 256 | **11.28 (1.28x)** | identical |
  | 256 + `SPILE_QUANT_ACT=1` | 12.80 | **drift** |

  GPU (CUDA delta) prefill arm: **1.25x** the CPU arm. Grouped prefill
  (`SPILE_PREFILL_GROUPED=1`) was **slower** and stays off.
- **R4.1 / ON2 — the same comparison at the thread count serve actually runs (RAYON 6), measured
  this window: 64 wins, so the default is unchanged.** 512 tokens (`~/spile-laneB/ids512.txt`),
  `spile-w26e`, two interleaved rounds with the order reversed (64,256,512 then 512,256,64),
  metric = the binary's own `512 positions in S s (X tok/s)` line:

  | chunk | round A | round B | ids vs 64 |
  |---|---|---|---|
  | 64 | **38.63 s / 13.26 tok/s** | **48.58 s / 10.54 tok/s** | baseline |
  | 256 | 52.29 s / 9.79 tok/s | 52.23 s / 9.80 tok/s | **identical** (513 ids) |
  | 512 | 55.41 s / 9.24 tok/s | 55.39 s / 9.24 tok/s | **identical** (513 ids) |

  Chunk 256 is **0.74x** of 64 in round A and **0.93x** in round B (means 9.80 vs 11.90), i.e.
  the 1.28x win at 12 threads **does not transfer** to 6 threads — 64 is the serve default for a
  reason. All three chunk sizes produce the same 512 prompt ids *and* the same generated token,
  so chunk size changes speed only, never outputs. `scripts/serve-msi.sh` keeps
  `SPILE_PREFILL_CHUNK=${SPILE_PREFILL_CHUNK:-64}`; the absolute 64-arm numbers are ~4 tok/s
  apart across rounds (box load), which is why the verdict is taken from the within-round pairs.
- **R3.4 — serve knob.** `scripts/serve-msi.sh` forwards `SPILE_QUANT_ACT=${SPILE_QUANT_ACT:-}`
  to the engine (empty = engine default = off), so the drifting arm is reachable but never
  implicit. `bash -n` clean.
- **Remaining decode levers, ranked by the same profile** (not attempted this wave): (1)
  `tensor.rs` / `Qt::matvec_rows` skipping `Q8Act::quantize` when `out.len() < 128` — `apply_inj`
  goes 6.6 -> **32.7 us/call** under quant-act purely to feed 4 rows, worth **+2.1 ms/token** on
  the opt-in arm; (2) the `head` phase, **10.1 ms/token (10% of decode)** — `hc::mix` + the
  output matvec + a 600 KB `vec![0.0; vocab]` zeroed every token; (3) the two Q8_0 hc
  projections, 13.9 ms/token, which need `matvec_rows` to stop paying a full 8192-element
  activation quantize.
- **UNVERIFIED, stated as such.** (a) The serve-thread chunk verdict above is a 2-round,
  one-binary measurement on a shared box: absolute tok/s moved 13.26 -> 10.54 for the *same*
  chunk 64, so treat "64 > 256 at 6 threads" as settled in direction but not in magnitude.
  (b) End-to-end decode with repack2 alone (no separate arm vs wave 25) was **not** re-measured;
  the 1.76x/2.02x are kernel numbers plus a bit-exactness check. (c) Prefill ids were compared
  chunk-vs-chunk, not against the unchunked sequential arm (a 512-token sequential run is
  ~2 min at 4.4 tok/s and did not fit the window).

### 2026-12-15 — waves 24-25: GPU delta repack + q8 activations (`99de284`, no commits)

Host/arm unchanged from the block above (`-n 25 --ctx 512 --expert-cache-mb 0`, DeltaNet 1536 MiB
+ `SPILE_CUDA_ATTN_MB=1024` + CUDA head 768 MiB, `RAYON_NUM_THREADS=6`, `SPILE_KV=f16`).
Lane evidence: `spile-lanes27/laneC/evidence.md`.

- **R2.1 / R3.1 — decode tok/s, repack default ON, ids identical.** Wave25 landed the Q8_0/Q6_K/
  Q5_K delta repack (1.6x/3.0x/…/4x on the delta matvecs) **on by default** and moved all-GPU
  decode from **8.6-8.8 tok/s to 10.70 tok/s** (attn.compute 46 -> 24.6 ms/token), with output ids
  **byte-identical** to the pre-repack arm. That is the shipped default: bit-exact, no knob.
- **R3.1 (opt-in, drifting) — `SPILE_QUANT_ACT=1`.** int8 activation dots for the Q8_0/Q6_K/Q5_K
  matvecs take the same arm to **11.96 tok/s** (attn.compute 23.0, moe.compute 32.6) but the ids
  **drift** (first divergence at token ~11-33 depending on arm); e2e 9.36 -> 11.96 when combined
  with the repack. Off by default, opt-in only; `scripts/serve-msi.sh` now forwards
  `SPILE_QUANT_ACT` (empty = engine default = off).
- **R2.1 — where the remaining host glue is** (wave26 lane C profile, same two arms): hc mix is
  **16.7 ms/token (16% of decode)** — `attn.mix 7.70 + moe.mix 8.96` — of which the two Q8_0
  low-rank projections (`96.9 us` down + `73.2 us` up per call x 82 calls) are 13.9 ms, the mix
  norm 1.7 and the mix tail 4.2. `head` is **10.1 ms/token**, `attn.apply + moe.apply` 0.79.
  Quant-act does **not** help the mix: `mix_down` is 99.4 us (worse) and `apply_inj` goes 6.6 ->
  **32.7 us/call** (+2.1 ms/token) because the 4-row inject matvec pays a full 8192-element
  `Q8Act::quantize` for nothing. Lane C shipped the elementwise half of the fix (per-stream norm
  and per-element mix tail across the rayon pool, bit-exact); the projection half needs
  `Qt::matvec_rows` (lane B).
- **R3.4 — serve knob.** `scripts/serve-msi.sh` passes `SPILE_QUANT_ACT=${SPILE_QUANT_ACT:-}`
  through to the engine; default empty keeps the engine's off default, so numerics are unchanged
  unless the operator opts in. `bash -n` clean.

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
