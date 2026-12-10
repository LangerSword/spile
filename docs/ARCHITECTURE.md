# Architecture

How spile is put together, module by module, and what a change must not break.

## Modules

### `gguf` - the container reader

**Job:** parse a GGUF v2/v3 byte buffer into metadata, a tensor table and tensor data views; with `GgufFile`, open a file as a read-only `mmap` and hand out the shared mapping.

**Key types:**
- `Gguf<'a>` - a parsed view over a buffer: `version`, metadata pairs, `TensorInfo`s, the tensor data slice, the data-section offset and the alignment (from `general.alignment`, default 32).
- `Value` - one metadata value (all GGUF value types, arrays keep element types).
- `TensorInfo` - name, `dims` (as stored: `dims[0]` innermost), `GgmlType`, offset into the data section; `n_elements()`, `n_bytes()`.
- `GgufFile` - owns the `Arc<Mmap>`; `parse()` borrows it, `mapping()` clones it for tensors that read straight from the file.
- `GgufError` - `BadMagic`, `UnsupportedVersion`, `Truncated`, `BadUtf8`, `UnknownValueType`, `UnknownTensorType`, `InvalidTensorShape`, `Io`.

The parser validates every tensor's byte range against the buffer before anyone can slice it, and caps `Vec::with_capacity` by the remaining buffer so a corrupt count cannot allocate gigabytes.

### `quant` - block formats and the dot kernels

**Job:** know the GGML storage formats, dequantize them, and compute dot products without materializing dequantized data; dispatch whole-row dots to AVX2 kernels when the CPU has them.

**Key types:**
- `GgmlType` - `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, mapped from on-disk ids (0, 1, 30, 2, 8, 12); `block()` gives `(elements, bytes)` per storage block.
- `QuantError` - `UnsupportedType`, `BadLength`.

**Functions:** `dequantize(ty, src, dst)`, `dot(ty, src, x)` (one block against one slice of `x`), `dot_row(ty, row, x)` (a whole row: AVX2 `dot_q8_0_avx2` / `dot_q4_0_avx2` / `dot_q4_k_avx2` when `avx2_available()`, else the scalar block loop).

### `tensor` - quantized matrices and matvec

**Job:** a 2D matrix kept quantized, plus the matvec kernels that read it, parallelized with rayon over rows.

**Key types:**
- `Storage` - `Owned(Vec<u8>)` (copied at load) or `Mapped { map, start, len }` (a window of a mapped file: pages read on demand, evictable, which is what lets a model exceed RAM).
- `Qt` - `ty`, `rows`, `cols`, `Storage`; row-major, no padding, so every row is a whole number of blocks. Constructors `from_parts` / `from_mapped` reject data that is not exactly the size the shape and type call for. `row(r, out)` dequantizes one row; `matvec(x, out)` and `matvec_rows(start, x, out)` compute `out[r] = dot(row start + r, x)`, the latter for stacked expert tensors.

`matvec_rows` parallelizes only from 1024 output rows (`PAR_MIN_ROWS`): below that the rayon hand-off costs more than it saves.

### `ops` - numeric primitives

**Job:** the small float kernels the forward pass is built from.

- `rmsnorm(x, w, eps, out)` - `out = x / sqrt(mean(x^2) + eps) * w`.
- `silu(x)` - `x * sigmoid(x)`.
- `softmax(x)` - in place, shifted by the max so large logits cannot overflow.
- `Rope { theta, n_rot }` with `apply(x, n_heads, head_dim, pos)` - rotary embedding over adjacent pairs, whole pairs only, the tail past `n_rot` passes through.

### `model` - loading and the forward pass

**Job:** turn a parsed GGUF into a runnable llama-family model (dense or MoE) and run one token at a time through it.

**Key types:**
- `ModelConfig` - dimensions and hyperparameters read from the `llama.*` keys (`n_layers`, `hidden`, `n_heads`, `n_kv_heads`, `head_dim`, `rope_dim`, `ffn`, `n_experts`, `n_experts_used`, `ffn_expert`, `eps`, `theta`, `vocab`, `ctx`).
- `Model` - config plus weights: token embedding, output norm, lm head (`output.weight`, or the embedding transposed when tied), and per-layer `Layer`s.
- `Mlp` - `Dense { w_gate, w_up, w_down }` or `Moe(Box<MoeLayer>)`; `MoeLayer` holds the router, stacked 3D expert tensors (`w_gate_exps`, `w_up_exps`, `w_down_exps`), `n_expert`, `n_used`, `ffn_expert`, and an optional shared expert.
- `KvCache` - per-layer K/V history for one sequence: `ctx`, row width `n_kv_heads * head_dim`, current `len`.
- `Profile` - per-phase milliseconds, accumulated through a thread-local when `SPILE_PROFILE` is set (`profile_start` / `profile_take`).
- `ModelError` - `Gguf`, `Missing`, `BadShape`.

Loading is `Model::load` (copy every tensor) or `Model::load_mapped` (tensors read through the mapping). A 3D tensor is flattened to 2D with experts stacked along the row axis: expert `e` owns rows `e * ffn_expert ..` of the gate/up tensors (and `e * hidden ..` of down).

### `tokenizer` - SentencePiece from GGUF metadata

**Job:** SPM encode/decode matching llama.cpp's `llm_tokenizer_spm_session` + `normalize()`.

**Key types:** `Tokenizer` - pieces, scores, types, `piece_to_id`, the `"<0xNN>"` byte-fallback table (`byte_to_id`), `bos` / `eos` / `unk`, and `add_space_prefix`.

Encoding is llama.cpp's algorithm: normalize spaces to `▁` and prepend one `▁` before the first word, then repeatedly merge the highest-scoring adjacent pair (a binary heap over a linked list of symbols, ties broken by the lowest left index), then split each final symbol back on the recorded merges, falling back to byte tokens and finally `unk`. `decode_bytes` returns raw bytes - a byte-fallback token can be half of a UTF-8 sequence, so the bytes must survive until the end - and `decode` is its lossy-UTF-8 text form.

### `cache`, `prefetch`, `batch`, `spec` - stubs

These modules exist with their intended job documented but no implementation yet; they are being filled in.

- `cache` - a byte-budgeted cache of expert weights, so hot experts stay in RAM.
- `prefetch` - prefetch prediction: which experts the next token is likely to touch.
- `batch` - batched (multi-token) matvec and attention helpers, for prefill.
- `spec` - speculative decoding: drafting with the MTP head and verifying with the model.

### `quant_avx512` - AVX-512 kernels (stub)

Intended home of AVX-512 versions of the quantized dot products, behind runtime detection, alongside the AVX2 kernels in `quant`. Not implemented yet.

## Per-token data flow through `forward`

`Model::forward(token, pos, cache) -> Vec<f32>` (vocab logits) for one token at position `pos`:

1. **Embed.** `token_embd.row(token)` dequantizes one embedding row into `h` (hidden vector).
2. **Per layer** (`for layer in layers`):
   1. **Attn norm.** `rmsnorm(h, attn_norm, eps) -> x`.
   2. **Projections.** `x @ wq -> q`, `x @ wk -> k`, `x @ wv -> v` (`Qt::matvec`).
   3. **RoPE.** `Rope::apply` to `q` over `n_heads` and to `k` over `n_kv_heads`, at `pos`.
   4. **Cache write.** `k` / `v` are copied into the layer's K/V rows at `pos`.
   5. **Attention core.** For each query head: scaled dot of `q_head` against every cached K row of its KV group (`kv_group = n_heads / n_kv_heads`), `softmax`, then weighted sum of the cached V rows.
   6. **Output projection.** `attn @ wo -> attn_out`, added into `h` (residual).
   7. **FFN norm.** `rmsnorm(h, ffn_norm, eps) -> x`.
   8. **Feed-forward** (one of two):
      - *Dense:* `x @ w_gate -> gate`, `x @ w_up -> up`, `gate = silu(gate) * up`, `gate @ w_down -> ffn_out`.
      - *MoE:* `x @ router -> probs`, `softmax`, sort by probability (ties: lowest expert index), take the top `n_used`, renormalize their weights (llama.cpp default). For each picked expert: `x @ gate_exps[e] -> gate`, `x @ up_exps[e] -> up`, `silu(gate) * up`, `@ down_exps[e] -> down`, accumulated as `out += (prob / total) * down`. A shared expert, when present, is computed densely and added.
   9. **Residual.** `h += ffn_out`.
3. **Cache advance.** `cache.len += 1` (the assertions at the top require `pos == cache.len`, i.e. the cache holds exactly the previous positions).
4. **Head.** `rmsnorm(h, output_norm, eps)`, then `normed @ output -> logits[vocab]`.

`argmax` picks the next token: highest value, lowest index on a tie, like llama.cpp.

## How a quant block becomes a dot product

A row of a quantized tensor is a sequence of fixed-size blocks. For one block of `(be, bb) = ty.block()` bytes:

- **Q4_0** (32 values, 18 bytes): `d` is an f16 scale; 16 bytes pack 32 4-bit values, low nibble for values 0..15 and high nibble for 16..31, each stored as `q - 8`.
- **Q8_0** (32 values, 34 bytes): `d`, then 32 signed bytes.
- **Q4_K** (256 values, 144 bytes): super-block `d` and `dmin` (f16), 12 bytes of packed 6-bit scales/mins for 8 sub-blocks, 128 bytes of nibbles; each sub-block uses `d * scale` and `dmin * min`.
- **F32 / F16 / BF16**: one value per block, read directly (BF16 is the high half of an f32).

`dot(ty, block, x_block)` never builds the dequantized vector: it folds the scale (and min) into the accumulation, e.g. for Q8_0 `sum(d * q[j] as f32 * x[j])`, for Q4_K `sum((d1 * lo - n1) * xl + (d2 * hi - n2) * xh)` per 64-value group. `dot_row` sums this over the row's blocks, or hands the whole row to an AVX2 kernel that does the same arithmetic 8 lanes at a time and multiplies the horizontal sum by `d` once per block. `Qt::matvec_rows` calls `dot_row` once per output row - so a matvec is one dot per row, each reading a contiguous row slice of the tensor.

## Invariants a change must preserve

1. **Parity gate.** Output must stay byte-identical to llama.cpp: on `stories15M-q4_0` greedy generation (and tokenizer ids), and on the synthetic MoE fixture (`tests/moe.rs`) including byte-token output. Compare raw bytes, not text. Any change to arithmetic, rounding, merge order or tie-breaking is a parity risk and must be re-run against llama.cpp before it lands.
2. **Arithmetic order.** The scalar `dot` must remain bit-identical to `dequantize` followed by a dot product (`quant.rs` test `dot_matches_dequantize_then_dot`), and the AVX2 kernels must stay within the tested tolerance of the scalar loop (`dot_row_matches_the_scalar_loop`). Do not reassociate sums or change the f32/f64 promotions silently; the fast path is allowed to differ only within the checked epsilon.
3. **Byte-safe decode.** `decode_bytes` must return raw bytes; never route it through `String` before the end of the sequence, or a split UTF-8 character is corrupted. `decode` is the only lossy stage.
4. **Block arithmetic.** Every row must be a whole number of blocks (`Qt::from_parts` / `from_mapped` reject anything else); `dims[0]` in GGUF is the innermost axis; tensor byte ranges must be validated before slicing.
5. **Cache discipline.** `forward` requires `pos == cache.len` and `pos < cache.capacity()`; a change that lets the cache and the position drift produces silently wrong attention.

## Tests

- `tests/gguf.rs` - an independent hand-written GGUF v3 writer; parses every metadata value type, tensor infos, alignment, data resolution, error paths, and the `inspect` CLI.
- `tests/moe.rs` - writes a synthetic 2-layer 4-expert MoE GGUF byte by byte, runs it through `forward`, and checks mapped and copied loading compute identical logits.
- Unit tests next to each module (`quant`, `tensor`, `ops`, `tokenizer`) pin block decoding, matvec, RoPE, softmax and SPM merge behavior.
