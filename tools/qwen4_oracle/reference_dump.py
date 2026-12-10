#!/usr/bin/env python3
"""Dump a tiny Qwen4 reference model (transformers) and its per-stage activations.

Run with the venv that has transformers installed:

    /home/lakshaya/projects/halo-muse-gate/.venv/bin/python reference_dump.py

Everything is written into data/ next to this script:

  weights.bin         float32 little-endian, tensors concatenated in manifest order
  weights.json        spile tensor name -> {rows, cols, offset, count, source, transform}
  weights.tsv         name  rows  cols  offset        (the flat manifest the Rust oracle reads)
  cfg.txt             the Qwen4Config fields the Rust side needs
  tokens.txt          the token sequence, one id per line
  reference_acts.txt  stage pos v0 v1 ...             (one line per stage and position)

The token sequence is fed one token at a time with a DynamicCache, so the recurrence
runs the single-token path (the same math spile implements), not the chunked
prefill path.

Weight mapping notes (these are the conventions the GGUF converter applies, not
part of the model math -- they are applied here so the Rust side reads exactly
what it would read from a GGUF):

  * spile's Qwen4ExpTextRMSNorm in  src/qwen4/attention.rs  multiplies by (1 + w),
    matching the reference, so q_norm / k_norm / indexer norms are dumped raw.
  * spile's ops::rmsnorm is a plain `x * w`, but the reference's hyper-connection
    and PLE norms are also (1 + w) norms.  Those gammas are dumped as `1 + w`.
  * spile's GatedDeltaNet decay is  exp(a * softplus(alpha + dt))  while the
    reference is  exp(-exp(A_log) * softplus(alpha + dt)), so `a = -exp(A_log)`.
  * the reference keeps separate tensors where spile keeps one merged one
    (qkv+z, beta+alpha, hc down+inject); they are concatenated in the order
    spile's forward splits them.
  * linear_num_key_heads == linear_num_value_heads in this tiny config, so the
    reference's grouped-V-head layout and spile's tiled layout coincide and no
    V-head permutation is needed.
  * eos_token_id is 0 and token 0 is never fed, so the reference's "missing
    predecessor = eos" padding and spile's "missing predecessor = token 0"
    agree.
"""

import json
import zlib
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

SEED = 20261211
TOKENS = [3, 7, 11, 5, 9, 13]
OUT = Path(__file__).resolve().parent / "data"

# Variants: the same model and weights, but with the PLE short convolution
# neutralized, to isolate whether its missing history is the only divergence.
#   full      as configured
#   last-tap  keep only the last conv tap (what spile's ple::forward applies)
#   no-conv   zero the whole conv kernel
VARIANTS = ("full", "last-tap", "no-conv")

CONFIG_KWARGS = dict(
    vocab_size=64,
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=48,
    moe_intermediate_size=16,
    shared_expert_intermediate_size=16,
    num_experts=4,
    num_experts_per_tok=2,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    hc_count=2,
    hc_lowrank=8,
    # one recurrent block, one full-attention block, one recurrent block
    layer_types=["linear_attention", "indexed_attention", "linear_attention"],
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "mrope_section": [1, 1, 2],
        "mrope_interleaved": False,
    },
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=4,
    indexer_compress_ratio=2,
    # PLE on the last layer (one-based 3), a linear-attention layer
    ple_layer_ids=[3],
    ple_embed_dim=32,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=128,
    split_ngram_parts=1,
    max_position_embeddings=32,
    eos_token_id=[0],
    pad_token_id=0,
    bos_token_id=1,
)


def build_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(**CONFIG_KWARGS)


def randomize(model: Qwen4ExpForCausalLM) -> None:
    """Deterministic, name-seeded weights: every parameter non-trivial, and the
    recurrence kept well conditioned (A in [0.5, 2], dt_bias in [0.5, 1.5])."""

    def gen(name: str, salt: int = 0) -> torch.Generator:
        return torch.Generator().manual_seed((zlib.crc32(name.encode()) ^ SEED ^ salt) & 0xFFFFFFFF)

    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen(name)) * 0.2)
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(0.5 + 1.5 * torch.rand(p.shape, generator=gen(name, 1))))
            elif name.endswith("dt_bias"):
                p.copy_(0.5 + torch.rand(p.shape, generator=gen(name, 2)))


def entries(model):
    """(spile name, 2-D f32 tensor, source names, transform note) for every tensor
    the Rust Qwen4Model needs."""
    layers = model.model.layers
    out = []

    def add(name, t, source, transform="identity"):
        t = t.detach().to(torch.float32)
        if t.dim() == 1:
            t = t.reshape(-1, 1)
        elif t.dim() > 2:
            t = t.reshape(-1, t.shape[-1])
        out.append({"name": name, "t": t.contiguous(), "source": source, "transform": transform})

    centred = "1 + w (spile's ops::rmsnorm is a plain x*w)"

    add("token_embd.weight", model.model.embed_tokens.weight, ["model.embed_tokens.weight"])
    add("output.weight", model.lm_head.weight, ["lm_head.weight"])

    mixer = model.model.hyper_connection_mixer
    add("output_hc_norm.weight", 1.0 + mixer.hc_norm.weight, ["model.hyper_connection_mixer.hc_norm.weight"], centred)
    add("output_hc_up.weight", mixer.input_mix_weight_up.weight, ["model.hyper_connection_mixer.input_mix_weight_up.weight"])
    add("output_hc_down.weight", mixer.input_mix_weight_down.weight, ["model.hyper_connection_mixer.input_mix_weight_down.weight"])

    ple_layer = CONFIG_KWARGS["ple_layer_ids"][0] - 1
    ple = layers[ple_layer].ple
    add("per_layer_token_embd.weight", ple.ple_embedding.ngram_embedding.weight,
        [f"model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.weight"])
    add(f"blk.{ple_layer}.ple_key.weight", ple.key_proj.weight, [f"model.layers.{ple_layer}.ple.key_proj.weight"])
    add(f"blk.{ple_layer}.ple_value.weight", ple.value_proj.weight, [f"model.layers.{ple_layer}.ple.value_proj.weight"])
    add(f"blk.{ple_layer}.ple_conv1d.weight", ple.conv1d.weight.squeeze(1),
        [f"model.layers.{ple_layer}.ple.conv1d.weight"])
    for field in ("norm_conv", "norm_key", "norm_query"):
        add(f"blk.{ple_layer}.ple_{field}.weight", 1.0 + getattr(ple, field).weight,
            [f"model.layers.{ple_layer}.ple.{field}.weight"], centred)

    for i, layer in enumerate(layers):
        p = f"blk.{i}"
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            qkv_gate = torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight], dim=0)
            add(f"{p}.attn_qkv_gate.weight", qkv_gate,
                [f"model.layers.{i}.linear_attn.in_proj_qkv.weight", f"model.layers.{i}.linear_attn.in_proj_z.weight"],
                "[q|k|v] then z, concatenated")
            add(f"{p}.ssm_conv1d.weight", la.conv1d.weight.squeeze(1), [f"model.layers.{i}.linear_attn.conv1d.weight"])
            add(f"{p}.ssm_a", -torch.exp(la.A_log.float()), [f"model.layers.{i}.linear_attn.A_log"],
                "-exp(A_log) (spile multiplies a by softplus)")
            add(f"{p}.ssm_beta_alpha.weight", torch.cat([la.in_proj_b.weight, la.in_proj_a.weight], dim=0),
                [f"model.layers.{i}.linear_attn.in_proj_b.weight", f"model.layers.{i}.linear_attn.in_proj_a.weight"],
                "beta rows then alpha rows")
            add(f"{p}.ssm_dt.bias", la.dt_bias, [f"model.layers.{i}.linear_attn.dt_bias"])
            add(f"{p}.ssm_norm.weight", la.norm.weight, [f"model.layers.{i}.linear_attn.norm.weight"])
            add(f"{p}.ssm_out.weight", la.out_proj.weight, [f"model.layers.{i}.linear_attn.out_proj.weight"])
        else:
            sa = layer.self_attn
            add(f"{p}.attn_q.weight", sa.q_proj.weight, [f"model.layers.{i}.self_attn.q_proj.weight"],
                "[query|gate] per head")
            add(f"{p}.attn_k.weight", sa.k_proj.weight, [f"model.layers.{i}.self_attn.k_proj.weight"])
            add(f"{p}.attn_v.weight", sa.v_proj.weight, [f"model.layers.{i}.self_attn.v_proj.weight"])
            add(f"{p}.attn_output.weight", sa.o_proj.weight, [f"model.layers.{i}.self_attn.o_proj.weight"])
            add(f"{p}.attn_q_norm.weight", sa.q_norm.weight, [f"model.layers.{i}.self_attn.q_norm.weight"])
            add(f"{p}.attn_k_norm.weight", sa.k_norm.weight, [f"model.layers.{i}.self_attn.k_norm.weight"])
            rows = sa.indexer.index_n_heads * sa.indexer.index_head_dim
            add(f"{p}.indexer.q_proj.weight", sa.indexer.index_qk_proj.weight[:rows],
                [f"model.layers.{i}.self_attn.indexer.index_qk_proj.weight"], "first n_heads*head_dim rows")
            add(f"{p}.indexer.k_proj.weight", sa.indexer.index_qk_proj.weight[rows:],
                [f"model.layers.{i}.self_attn.indexer.index_qk_proj.weight"], "remaining kv_heads*head_dim rows")
            add(f"{p}.indexer.q_norm.weight", sa.indexer.q_layernorm.weight,
                [f"model.layers.{i}.self_attn.indexer.q_layernorm.weight"])
            add(f"{p}.indexer.k_norm.weight", sa.indexer.k_layernorm.weight,
                [f"model.layers.{i}.self_attn.indexer.k_layernorm.weight"])

        moe = layer.mlp
        add(f"{p}.ffn_gate_inp.weight", moe.gate.weight, [f"model.layers.{i}.mlp.gate.weight"])
        add(f"{p}.ffn_gate_inp_shexp.weight", moe.shared_expert_gate.weight[0],
            [f"model.layers.{i}.mlp.shared_expert_gate.weight"])
        inter = moe.experts.intermediate_dim
        add(f"{p}.ffn_gate_exps.weight", moe.experts.gate_up_proj[:, :inter, :],
            [f"model.layers.{i}.mlp.experts.gate_up_proj"], "rows [:, :inter, :]")
        add(f"{p}.ffn_up_exps.weight", moe.experts.gate_up_proj[:, inter:, :],
            [f"model.layers.{i}.mlp.experts.gate_up_proj"], "rows [:, inter:, :]")
        add(f"{p}.ffn_down_exps.weight", moe.experts.down_proj, [f"model.layers.{i}.mlp.experts.down_proj"])
        add(f"{p}.ffn_gate_shexp.weight", moe.shared_expert.gate_proj.weight, [f"model.layers.{i}.mlp.shared_expert.gate_proj.weight"])
        add(f"{p}.ffn_up_shexp.weight", moe.shared_expert.up_proj.weight, [f"model.layers.{i}.mlp.shared_expert.up_proj.weight"])
        add(f"{p}.ffn_down_shexp.weight", moe.shared_expert.down_proj.weight, [f"model.layers.{i}.mlp.shared_expert.down_proj.weight"])

        for half, attr in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            hc = getattr(layer, attr)
            add(f"{p}.hc_{half}_norm.weight", 1.0 + hc.hc_norm.weight,
                [f"model.layers.{i}.{attr}.hc_norm.weight"], centred)
            add(f"{p}.hc_{half}_up.weight", hc.input_mix_weight_up.weight,
                [f"model.layers.{i}.{attr}.input_mix_weight_up.weight"])
            add(f"{p}.hc_{half}_down_inject.weight",
                torch.cat([hc.input_mix_weight_down.weight, hc.block_inject_weight.weight], dim=0),
                [f"model.layers.{i}.{attr}.input_mix_weight_down.weight",
                 f"model.layers.{i}.{attr}.block_inject_weight.weight"],
                "down rows then inject rows")
    return out


def config_lines(model) -> list[str]:
    """The Qwen4Config fields, straight from the built reference model."""
    c = model.config
    lin = next(l for l in model.model.layers if getattr(l, "linear_attn", None) is not None).linear_attn
    att = next(l for l in model.model.layers if getattr(l, "self_attn", None) is not None).self_attn

    def fmt(v):
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(str(x) for x in v) + "]"
        return str(v)

    ple = next(l for l in model.model.layers if getattr(l, "ple", None) is not None).ple
    head_offsets = [int(x) for x in ple.ple_embedding.ngram_heads_offsets]
    head_sizes = [int(x) for x in ple.ple_embedding.ngram_heads_vocab_sizes]
    multipliers = [int(x) for x in ple.ple_embedding.layer_multipliers]
    vals = {
        "n_layers": c.num_hidden_layers,
        "hidden": c.hidden_size,
        "n_heads": c.num_attention_heads,
        "n_kv_heads": c.num_key_value_heads,
        "head_dim": c.head_dim,
        "value_dim": c.head_dim,
        "rope_dim": int(c.head_dim * c.rope_parameters["partial_rotary_factor"]),
        "rope_sections": c.rope_parameters["mrope_section"],
        "theta": c.rope_parameters["rope_theta"],
        "eps": c.rms_norm_eps,
        "n_experts": c.num_experts,
        "n_experts_used": c.num_experts_per_tok,
        "ffn_expert": c.moe_intermediate_size,
        "ffn_shared": c.shared_expert_intermediate_size,
        "n_nextn": 0,
        "ssm_conv": lin.conv_kernel_size,
        "ssm_state": lin.head_k_dim,
        "ssm_groups": lin.num_k_heads,
        "ssm_dt_rank": lin.num_v_heads,
        "ssm_inner": lin.value_dim,
        "recurrent": [1 if t == "linear_attention" else 0 for t in c.layer_types],
        "full_attn_interval": 2,
        "hc_count": c.hc_count,
        "hc_lowrank": c.hc_lowrank,
        "indexer_heads": att.indexer.index_n_heads,
        "indexer_key_dim": att.indexer.index_head_dim,
        "indexer_top_k": att.indexer.token_budget,
        "compress_ratios": [att.indexer.compress_ratio] * c.num_hidden_layers,
        "ple_layers": [i - 1 for i in c.ple_layer_ids],
        "ple_ngram": c.ngram_size,
        "ple_heads_per_ngram": c.heads_per_ngram,
        "ple_conv": c.ple_conv_kernel_size,
        "ple_embd": c.ple_embed_dim,
        "ple_head_offsets": head_offsets,
        "ple_head_vocab_sizes": head_sizes,
        "ple_layer_multipliers": multipliers,
        "ctx": 16,
        "vocab": c.vocab_size,
    }
    return [f"{k} = {fmt(v)}" for k, v in vals.items()]


def main() -> None:
    import sys

    variant = "full"
    out = OUT
    argv = sys.argv[1:]
    if "--variant" in argv:
        variant = argv[argv.index("--variant") + 1]
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    assert variant in VARIANTS, f"variant must be one of {VARIANTS}"
    torch.set_grad_enabled(False)
    out.mkdir(parents=True, exist_ok=True)
    cfg = build_config()
    model = Qwen4ExpForCausalLM(cfg).eval()
    randomize(model)
    if variant != "full":
        conv = next(l for l in model.model.layers if getattr(l, "ple", None) is not None).ple.conv1d
        with torch.no_grad():
            if variant == "last-tap":
                conv.weight[..., :-1] = 0.0
            else:
                conv.weight.zero_()

    # ---- weights -------------------------------------------------------
    ents = entries(model)
    blob = bytearray()
    manifest = {}
    tsv = []
    offset = 0
    for e in ents:
        t = e["t"]
        rows, cols = t.shape
        flat = t.reshape(-1).to(torch.float32).numpy().astype("<f4")
        blob += flat.tobytes()
        manifest[e["name"]] = {
            "rows": rows,
            "cols": cols,
            "offset": offset,
            "count": rows * cols,
            "source": e["source"],
            "transform": e["transform"],
        }
        tsv.append(f"{e['name']}\t{rows}\t{cols}\t{offset}")
        offset += rows * cols
    (out / "weights.bin").write_bytes(bytes(blob))
    (out / "weights.json").write_text(json.dumps(
        {"seed": SEED, "variant": variant, "tokens": TOKENS, "config": CONFIG_KWARGS, "weights": manifest}, indent=1) + "\n")
    (out / "weights.tsv").write_text("\n".join(tsv) + "\n")
    (out / "cfg.txt").write_text("\n".join(config_lines(model)) + "\n")
    (out / "tokens.txt").write_text("\n".join(str(t) for t in TOKENS) + "\n")

    # ---- activations ---------------------------------------------------
    acts: dict[tuple[str, int], torch.Tensor] = {}
    pending: dict[str, tuple] = {}
    pos = 0

    def rec(stage: str, t) -> None:
        acts[(stage, pos)] = t.detach().to(torch.float32).reshape(-1).clone()

    def hook(name: str):
        def fn(_mod, _inp, out):
            rec(name, out[0] if isinstance(out, tuple) else out)
        return fn

    def residual_hook(mix_name: str, inj_name: str):
        def fn(_mod, _inp, out):
            mixed, hyper_input, injection_weights = out
            rec(mix_name, mixed)
            rec(inj_name, injection_weights)
            pending[mix_name] = (hyper_input, injection_weights)
        return fn

    handles = [model.model.embed_tokens.register_forward_hook(hook("emb"))]
    layers = model.model.layers
    for i, layer in enumerate(layers):
        p = f"blk{i}"
        if getattr(layer, "ple", None) is not None:
            handles.append(layer.ple.register_forward_hook(hook(f"{p}.ple")))
        handles.append(layer.attn_hyper_connection.register_forward_pre_hook(
            lambda _m, inp, p=p: rec(f"{p}.pre_attn", inp[0])))
        handles.append(layer.attn_hyper_connection.register_forward_hook(
            residual_hook(f"{p}.mix_attn", f"{p}.inj_attn")))
        sub = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        handles.append(sub.register_forward_hook(hook(f"{p}.attn")))
        handles.append(layer.mlp_hyper_connection.register_forward_pre_hook(
            lambda _m, inp, p=p: rec(f"{p}.post_attn", inp[0])))
        handles.append(layer.mlp_hyper_connection.register_forward_hook(residual_hook(f"{p}.mix_ffn", f"{p}.inj_ffn")))
        handles.append(layer.mlp.register_forward_hook(hook(f"{p}.moe")))
    handles.append(model.model.hyper_connection_mixer.register_forward_hook(hook("final.mix")))
    handles.append(model.lm_head.register_forward_hook(hook("logits")))

    cache = DynamicCache(config=cfg)
    for pos in range(len(TOKENS)):
        model(input_ids=torch.tensor([[TOKENS[pos]]]), cache=cache, use_cache=True)
        # post_attn / post_ffn are the residual streams after each half's injection:
        # hyper_input + sublayer_out * injection_weights, per stream.
        for i in range(len(layers)):
            p = f"blk{i}"
            hyper, inj = pending[f"{p}.mix_attn"]
            hyper, inj = hyper.reshape(-1), inj.reshape(-1)
            rec(f"{p}.post_attn", hyper + (inj[:, None] * acts[(f"{p}.attn", pos)][None, :]).reshape(-1))
            hyper, inj = pending[f"{p}.mix_ffn"]
            hyper, inj = hyper.reshape(-1), inj.reshape(-1)
            rec(f"{p}.post_ffn", hyper + (inj[:, None] * acts[(f"{p}.moe", pos)][None, :]).reshape(-1))
    for h in handles:
        h.remove()

    # deterministic re-run check
    cache2 = DynamicCache(config=cfg)
    logits2 = []
    for t in TOKENS:
        logits2.append(model(input_ids=torch.tensor([[t]]), cache=cache2, use_cache=True).logits.reshape(-1))
    for p, l2 in enumerate(logits2):
        assert torch.equal(acts[("logits", p)], l2), f"reference is not deterministic at pos {p}"

    order = ["emb"]
    for i in range(len(layers)):
        p = f"blk{i}"
        order += [f"{p}.ple", f"{p}.pre_attn", f"{p}.mix_attn", f"{p}.inj_attn", f"{p}.attn",
                  f"{p}.post_attn", f"{p}.mix_ffn", f"{p}.inj_ffn", f"{p}.moe", f"{p}.post_ffn"]
    order += ["final.mix", "logits"]
    lines = []
    for stage in order:
        for p in range(len(TOKENS)):
            if (stage, p) not in acts:
                continue
            vals = acts[(stage, p)].numpy().astype("float32")
            lines.append(stage + " " + str(p) + " " + " ".join("%.9g" % v for v in vals))
    (out / "reference_acts.txt").write_text("\n".join(lines) + "\n")

    print(f"[{variant}] wrote {len(manifest)} tensors, {offset} values, {len(lines)} activation lines to {out}")
    print(f"logits at pos 0: {acts[('logits', 0)][:4].tolist()}")


if __name__ == "__main__":
    main()
