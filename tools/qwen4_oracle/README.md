# qwen4_oracle

A numerical oracle for spile's Qwen4 forward: build a tiny random Qwen4 model in
transformers, dump its weights, load the same weights into spile's `Qwen4Model`,
and diff every intermediate stage with a 1e-4 relative tolerance.

The finding it produced is in [REPORT.md](REPORT.md).

## Files

| file | what it is |
|---|---|
| `reference_dump.py` | builds the tiny `Qwen4ExpForCausalLM`, randomises it by name from a fixed seed, dumps the weights (mapped to spile's tensor conventions) and hooks every stage of the reference forward |
| `src/main.rs` | helper crate: reads the dump, assembles `Qwen4Model` field by field, replays `block::forward` stage by stage and writes its own activations |
| `compare.py` | stage-by-stage diff of the two activation files, exit status 1 on any divergence |
| `run_oracle.sh` | the three variants end to end |
| `data/`, `data_last_tap/`, `data_no_conv/` | generated dumps (`full`, `last-tap`, `no-conv`) |
| `oracle_log.txt` | the full log of a `run_oracle.sh` run |

## Usage

```sh
cd tools/qwen4_oracle
./run_oracle.sh
```

`PYTHON` selects the interpreter (default: the halo-muse-gate venv that has
transformers). `CARGO_TARGET_DIR` is honoured; the runs above used
`/tmp/spile-target-20`.

One variant by hand:

```sh
PYTHON=/path/to/venv/bin/python ./reference_dump.py --variant full --out data
CARGO_TARGET_DIR=/tmp/spile-target-20 cargo run --offline --release -- data
python3 compare.py data          # --all for one line per stage and position
```

## Variants

| variant | PLE conv kernel | purpose |
|---|---|---|
| `full` | as configured | find the first divergence |
| `last-tap` | only the last tap kept | test whether the history taps are the difference |
| `no-conv` | zeroed | isolate the conv from the rest of PLE |

## The model

3 layers (`linear_attention`, `indexed_attention`, `linear_attention`), hidden
32, 4 query / 2 KV heads of width 16, 2 DeltaNet key and value heads, 4 experts
top-2, 2 hyper-connection streams, QSA indexer (2 heads, budget 4, compress 2),
PLE on block 2 (`ngram_size` 3, 2 heads per n-gram, conv kernel 4), vocab 64,
6 tokens fed one at a time through a `DynamicCache`. See `CONFIG_KWARGS` in
`reference_dump.py` for the exact values.

## Conventions applied when dumping weights

These are the GGUF converter's conventions, not model math (details in the
`reference_dump.py` docstring):

* gammas of norms that spile treats as pre-centred (`ops::rmsnorm` is a plain
  `x*w`) are dumped as `1 + w`; norms spile one-centres itself (`(1 + w)` in
  `attention.rs`) are dumped raw;
* `ssm_a = -exp(A_log)`;
* merged tensors (`[q|k|v]`+`z`, `beta`+`alpha`, hyper-connection `down`+`inject`)
  are concatenated in the order spile's forward splits them;
* `linear_num_key_heads == linear_num_value_heads`, so the reference's grouped
  V-head layout and spile's tiled one coincide and no permutation is needed;
* `eos_token_id = 0` and token 0 is never fed, so missing predecessors agree.
