# Qwen4 oracle: first numerical divergence

**Verdict: `ple::forward` diverges. First failing stage `blk2.ple` at position 3:
max abs 0.30127, max rel 0.741 (tolerance 1e-4). It is the only diverging module
in this model.** The cause is the PLE short convolution: spile applies only the
last conv tap and keeps no convolution history, while the reference's dilated
depthwise conv (kernel 4, dilation 3) reads up to `(4-1)*3 = 9` previous positions
out of its cache.

## Setup

`reference_dump.py` builds a tiny `Qwen4ExpForCausalLM` from
`CONFIG_KWARGS` (fixed seed 20261211, every parameter randomised deterministically
by name):

| | |
|---|---|
| layers | 3: `linear_attention`, `indexed_attention`, `linear_attention` |
| hidden / heads | 32 / 4 query, 2 KV, head_dim 16 (rope_dim 8, partial 0.5) |
| DeltaNet | conv 4, key head dim 8, 2 key heads, 2 value heads, inner 16 |
| MoE | 4 experts, top-2, expert ffn 16, shared ffn 16 |
| hyper-connections | 2 streams, lowrank 8 |
| QSA indexer | 2 heads, kv 1, head dim 16, budget 4, compress ratio 2 |
| PLE | block 2 only, embed 32, n-gram 3, 2 heads per n-gram, conv 4 |
| tokens | `3 7 11 5 9 13`, fed one at a time with a `DynamicCache` |

The Rust side (`src/main.rs`) reads the dumped weights, assembles `Qwen4Model`
field by field, and replays `block::forward`'s orchestration stage by stage
(PLE delta, hyper-connection mix, attention/DeltaNet, hyper-connection apply, MoE).
The staged replay is checked against the shipped `block::forward`: their logits are
bit-identical (max abs 0) at all six positions.

Weight-mapping conventions (documented in `reference_dump.py`'s docstring): spile
norms that are plain `x*w` get `1 + w`; `ssm_a = -exp(A_log)`; merged tensors
concatenated in spile's split order.

## Per-module diffs (full model, worst position per stage)

`rel@max = max_abs / max|ref|`; `max_rel` is element-wise against each element's
own magnitude.

```
stage                  pos    n   max|ref|    max_abs    rel@max    max_rel  verdict
emb                      0   32     0.3729    1.3e-08  3.486e-08  4.745e-08  ok
blk0.pre_attn            0   64     0.3729    1.3e-08  3.486e-08  4.745e-08  ok
blk0.mix_attn            4   32      2.085    2.7e-07  1.295e-07  2.493e-07  ok
blk0.attn                0   32    0.04407   1.68e-08  3.812e-07  1.072e-05  ok
blk0.post_attn           2   64     0.5663    6.2e-08  1.095e-07  6.521e-06  ok
blk0.mix_ffn             1   32      1.173    2.8e-07  2.388e-07  4.597e-06  ok
blk0.moe                 3   32     0.3233   1.76e-07  5.445e-07  1.581e-05  ok
blk0.post_ffn            3   64     0.5835   2.93e-07  5.022e-07  1.392e-05  ok
blk1.pre_attn            3   64     0.5835   2.93e-07  5.022e-07  1.392e-05  ok
blk1.mix_attn            3   32      1.162   2.96e-07  2.547e-07   6.47e-06  ok
blk1.attn                1   32     0.7819   4.81e-07  6.152e-07  1.861e-05  ok
blk1.post_attn           1   64       1.06      6e-07  5.658e-07  5.593e-05  ok
blk1.mix_ffn             1   32      1.149   6.59e-07  5.733e-07  9.258e-06  ok
blk1.moe                 2   32     0.1437  1.569e-07  1.092e-06  9.957e-06  ok
blk1.post_ffn            1   64      1.287    8.6e-07  6.683e-07  7.149e-05  ok
blk2.ple                 4   64      0.864     0.7713     0.8927      7.757  FAIL
blk2.pre_attn            4   64     0.9722     0.7713     0.7934       7.29  FAIL
blk2.mix_attn            4   32      0.919     0.5415     0.5893      12.71  FAIL
blk2.attn                5   32    0.03667    0.03735      1.019       2.92  FAIL
blk2.post_attn           4   64     0.9539     0.7807     0.8184       4.786  FAIL
blk2.mix_ffn             4   32      1.031     0.2476     0.2402      60.25  FAIL
blk2.moe                 5   32     0.2722    0.08435     0.3099      48.62  FAIL
blk2.post_ffn            4   64      1.004     0.7858     0.7825       9.483  FAIL
final.mix                4   32      1.166     0.4831     0.4141       8.199  FAIL
logits                   4   64      1.282     0.3377     0.2635       15.95  FAIL
```

Every stage before `blk2.ple` is ok at every position: 90 stage/position tensors,
worst `rel@max` 1.09e-06 (`blk1.moe`, pos 2). 30 of 150 diverge overall, all of
them at or after `blk2.ple`.

## Bisection

`blk2.ple` per position (`rel@max`):

| pos | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| rel@max | 3.3e-08 | 7.3e-08 | 1.2e-07 | **0.741** | **0.893** | **0.699** |
| max abs | 3.3e-08 | 7.3e-08 | 1.2e-07 | 0.3013 | 0.7713 | 0.3539 |

Positions 0-2 match, 3-5 do not. Position 3 is exactly where the reference's
dilated convolution first reaches a real history token: with kernel 4 and dilation
3, the taps read `t, t-3, t-6, t-9`, so at `t = 0,1,2` they only hit zero padding.

Two confirming variants (same weights, only the PLE conv kernel changed):

| variant | what changed | result |
|---|---|---|
| `last-tap` | reference conv keeps only the last tap (what spile applies) | all 150 tensors agree, max `rel@max` 2.4e-06 |
| `no-conv` | reference conv kernel zeroed | all 150 tensors agree, max `rel@max` 1.9e-06 |

So with the history taps removed from the reference, spile matches it exactly -
including the PLE n-gram hash, key/value projections, gate, norms, and everything
downstream. The missing history taps are the whole difference.

## Diagnosis (reported, not fixed)

* `src/qwen4/ple.rs:273-279` - `let last = kernel - 1;` and
  `*o += silu(taps[last] * normalized);` apply only the last conv tap.
* `src/qwen4/ple.rs:188` - `ple::forward` takes no conv state, and
  `ModelState` (`src/qwen4/block.rs:35-42`) stores no PLE conv history, so the
  other `kernel - 1` taps can never be computed. The doc comment at
  `src/qwen4/ple.rs:184-187` justifies this with "exactly as the reference
  zero-pads when it runs without a cache" - but the reference keeps
  `(conv_kernel_size - 1) * ngram_size = 9` values per channel in its cache
  (`Qwen4ExpTextPLELayer._short_conv`, `state_idx=1`) on every decode step.

Expected vs got at the first failure (`blk2.ple`, pos 3, element 40 of 64):
reference `0.371142`, spile `0.0698724` (max abs 0.30127). At pos 4 the worst
element is 0.7713 off with the reference tensor peaking at 0.864.

Downstream effect: `logits` at pos 3/4/5 are off by `rel@max` 0.178 / 0.2635 /
0.1552 (max abs 0.2125 / 0.3377 / 0.2738), while pos 0-2 logits agree to 4.6e-07.

## What this does and does not show

Verified on this model (all positions, all stages): hyper-connections (mix and
apply, per block and the output mixer), Gated DeltaNet (causal conv with history,
L2 norms, beta/decay, delta rule, gated RMS norm), full attention (q/k/v, q/k
norms, partial RoPE, QSA indexer with block selection, GQA, output gate), the MoE
(router, top-2 renormalisation, expert SwiGLU, gated shared expert), and the lm
head.

Not covered:

* It is a tiny random model (hidden 32, 3 layers, 6 tokens). Agreement here says
  the code paths are right, not that the 27.9 GB checkpoint runs right.
* `linear_num_key_heads == linear_num_value_heads` here, so the HF
  grouped-V-head vs spile tiled-V-head layout (`src/qwen4/deltanet.rs` header) is
  not exercised - that permutation lives in the converter and is a separate
  suspect for the real checkpoint's degenerate output.
* F32 weights only; the quantized kernels (Q4_K, Q8_0, ...) are not covered.
* QSA at 6 tokens: only 3 compressed blocks, so the long-context masking path is
  lightly covered.
* One PLE layer (block 2), `ple_layer_index` 0 only; no sharded n-gram table.
* No padding / attention mask.

## Reproduce

```sh
cd tools/qwen4_oracle
./run_oracle.sh                    # all three variants, ~15 s
# or one variant:
PYTHON=/path/to/venv/bin/python reference_dump.py --variant full --out data
CARGO_TARGET_DIR=/tmp/spile-target-20 cargo run --offline --release -- data
python3 compare.py data            # exit 1 if any stage exceeds 1e-4
```
