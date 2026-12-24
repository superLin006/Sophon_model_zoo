#!/usr/bin/env python3
"""Generate a TPU-MLIR quantize_table keeping small/unaligned MatMuls in BF16/F16.

BM1684X TPU-MLIR v1.28.1 A16MatMul weight-reorder aborts with
`invalid scale channel` when a quantized MatMul has weight dimension
`< group_size` or not divisible by `group_size` (e.g. K=48/96 or N=16/32/48).
"""

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print(
            f"usage: {sys.argv[0]} <top_mlir> <out_qtable.txt> [group_size=64] [fallback=BF16]",
            file=sys.stderr,
        )
        return 2

    mlir_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    group_size = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    fallback = sys.argv[4] if len(sys.argv) > 4 else "BF16"

    text = mlir_path.read_text(encoding="utf-8")
    locs = dict(re.findall(r'(#loc\d+)\s*=\s*loc\("([^"]+)"\)', text))

    # Track tensor shapes of top.Weight ops so we inspect real weight dims when
    # MatMul operands reference SSA weight values.
    weight_shapes = {}
    for m in re.finditer(r'(%\d+)\s*=\s*"top\.Weight"\(\).*?:\s*\(\)\s*->\s*tensor<([^>]+)>', text):
        dims = [int(d) for d in m.group(2).split("x")[:-1] if d.isdigit()]
        if dims:
            weight_shapes[m.group(1)] = dims

    keep = set()
    total_mm = 0
    for line in text.splitlines():
        if '"top.MatMul"' not in line:
            continue
        total_mm += 1
        lm = re.search(r"loc\((#loc\d+)\)", line)
        if not lm or lm.group(1) not in locs:
            continue
        name = locs[lm.group(1)]

        # Inspect operand shapes from the MatMul signature or referenced top.Weight
        sig = re.search(r":\s*\(([^)]+)\)\s*->\s*tensor<([^>]+)>", line)
        dims = None
        ops_m = re.search(r'"top\.MatMul"\(([^)]+)\)', line)
        if ops_m:
            args = [a.strip() for a in ops_m.group(1).split(",")]
            if len(args) >= 2 and args[1] in weight_shapes:
                dims = weight_shapes[args[1]]
        if dims is None and sig:
            t_list = re.findall(r"tensor<([^>]+)>", sig.group(1))
            if len(t_list) >= 2:
                cand = [int(d) for d in t_list[1].split("x")[:-1] if d.isdigit()]
                if len(cand) >= 2:
                    dims = cand

        if dims is not None and len(dims) >= 2:
            d0, d1 = dims[-2], dims[-1]
            if d0 < group_size or d0 % group_size != 0 or d1 < group_size or d1 % group_size != 0:
                keep.add(name)
        elif any(tag in name for tag in ("self_attn1/out_proj", "self_attn2/out_proj")):
            keep.add(name)

    out_path.write_text(
        "".join(f"{name} {fallback}\n" for name in sorted(keep)),
        encoding="utf-8",
    )
    print(f"[qtable] {mlir_path.name}: keep {len(keep)}/{total_mm} MatMul ops in {fallback} (g={group_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
