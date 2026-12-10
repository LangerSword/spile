#!/usr/bin/env python3
"""Compare the transformers reference activations with spile's, stage by stage.

    python3 compare.py [--all] [data_dir]

Both files are `stage pos v0 v1 ...` lines. For every stage and position this
prints the tensor size, the reference's largest magnitude, the max absolute
difference, and the max difference relative to that magnitude (the scale-aware
relative error the 1e-4 tolerance applies to), then the raw element-wise
relative error for reference.

Exit status is 1 if any compared stage exceeds the tolerance.
"""

import sys
from pathlib import Path

TOL = 1e-4
# Elements this small relative to the tensor's scale are compared on the
# absolute scale instead of their own magnitude: otherwise a reference element
# that happens to be ~0 reports a meaningless relative error.
REL_FLOOR = 1e-6


def load(path: Path):
    order, stages = [], {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        stage, pos, vals = parts[0], int(parts[1]), [float(v) for v in parts[2:]]
        if stage not in stages:
            stages[stage] = {}
            order.append(stage)
        stages[stage][pos] = vals
    return order, stages


def diff(a, b):
    assert len(a) == len(b), f"length mismatch {len(a)} vs {len(b)}"
    absd = [abs(x - y) for x, y in zip(a, b)]
    i = max(range(len(absd)), key=lambda j: absd[j])
    scale = max(abs(v) for v in a)
    max_abs = absd[i]
    rel = max(d / max(abs(x), REL_FLOOR) for x, d in zip(a, absd))
    rel_scaled = max_abs / max(scale, REL_FLOOR)
    return {
        "n": len(a),
        "scale": scale,
        "max_abs": max_abs,
        "at": i,
        "ref": a[i],
        "got": b[i],
        "rel": rel_scaled,
        "rel_raw": rel,
    }


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show_all = "--all" in sys.argv
    data = Path(args[0]) if args else Path(__file__).resolve().parent / "data"
    ref_order, ref = load(data / "reference_acts.txt")
    _, rust = load(data / "rust_acts.txt")

    rows, skipped, missing = [], [], []
    for stage in ref_order:
        if stage not in rust:
            skipped.append(stage)
            continue
        for pos in sorted(ref[stage]):
            if pos not in rust[stage]:
                missing.append((stage, pos))
                continue
            d = diff(ref[stage][pos], rust[stage][pos])
            d.update(stage=stage, pos=pos, ok=d["rel"] <= TOL)
            rows.append(d)

    header = f"{'stage':22s} {'pos':>3s} {'n':>4s} {'max|ref|':>10s} {'max_abs':>10s} {'rel@max':>10s} {'max_rel':>10s}  verdict"
    print(header)
    print("-" * len(header))
    if show_all:
        for r in rows:
            print(f"{r['stage']:22s} {r['pos']:3d} {r['n']:4d} {r['scale']:10.4g} {r['max_abs']:10.4g} "
                  f"{r['rel']:10.4g} {r['rel_raw']:10.4g}  {'ok' if r['ok'] else 'FAIL'}")
    else:
        # One line per stage: the worst position.
        seen = []
        for stage in ref_order:
            if stage in skipped:
                print(f"{stage:22s}   -    -          -          -          -          -  SKIP (not recorded by the Rust oracle)")
                continue
            rs = [r for r in rows if r["stage"] == stage]
            if not rs:
                continue
            seen.append(stage)
            r = max(rs, key=lambda r: r["rel"])
            print(f"{r['stage']:22s} {r['pos']:3d} {r['n']:4d} {r['scale']:10.4g} {r['max_abs']:10.4g} "
                  f"{r['rel']:10.4g} {r['rel_raw']:10.4g}  {'ok' if r['ok'] else 'FAIL'}")
    if skipped:
        print(f"\nnot compared (reference-only stages): {', '.join(skipped)}")
    if missing:
        print(f"\nmissing in the Rust oracle: {missing}")

    fails = [r for r in rows if not r["ok"]]
    print()
    if not fails:
        print(f"all {len(rows)} stage/position tensors agree within {TOL:g} relative")
    else:
        f = fails[0]
        print(f"FIRST DIVERGENCE: stage {f['stage']} at pos {f['pos']}: "
              f"max abs {f['max_abs']:.6g} at index {f['at']} (ref {f['ref']:.6g}, got {f['got']:.6g}), "
              f"rel@max {f['rel']:.6g} (tolerance {TOL:g}), raw max rel {f['rel_raw']:.6g}")
        print(f"{len(fails)} of {len(rows)} stage/position tensors diverge")
        worst = max(fails, key=lambda r: r["rel"])
        print(f"worst: stage {worst['stage']} at pos {worst['pos']}: rel@max {worst['rel']:.6g}")

    # The staged replay must agree with the shipped block::forward.
    if "logits.block" in rust:
        for pos in sorted(rust["logits.block"]):
            if pos not in rust.get("logits", {}):
                continue
            d = diff(rust["logits"][pos], rust["logits.block"][pos])
            print(f"staged vs block::forward, pos {pos}: max abs {d['max_abs']:.6g} (rel@max {d['rel']:.6g})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
