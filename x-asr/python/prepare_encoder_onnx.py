#!/usr/bin/env python3
"""Prepare offline X-ASR Zipformer2 encoder ONNX for TPU-MLIR BM1684X compilation.

Steps performed:
1. Evaluates the 44 static-shape `If` conditions for the given frame bucket `T`
   (must satisfy `(T - 7) // 2 % 8 == 0`, e.g. T=263, 519, 1031) and inlines
   the taken branch in place. Short `x_lens` padding masks stay fully dynamic.
2. Rewrites scalar-constant-`x` `Where(cond, const_x, y)` ops into equivalent
   `Cast + Sub + Mul (+ Add)` ops to avoid TPU-MLIR v1.28.1's `WhereBroadcast`
   duplicate-loc assertion when padding masks are shared across layers.
3. Verifies numerical parity against the original ONNX with ORT on both full
   `x_lens=T` and half `x_lens=T//2`.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort


def rewrite_const_x_where(model: onnx.ModelProto) -> int:
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    consts = {}
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)

    def get_scalar_float(name: str):
        arr = inits.get(name)
        if arr is None:
            arr = consts.get(name)
        if arr is None or arr.size != 1 or not np.issubdtype(arr.dtype, np.floating):
            return None
        return float(arr.reshape(-1)[0])

    one_name = "__rw_where_one_f32"
    one_added = False
    val_cache = {}
    mask_cache = {}

    def ensure_one():
        nonlocal one_added
        if not one_added:
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=one_name)
            )
            one_added = True
        return one_name

    def ensure_val(val: float):
        if val not in val_cache:
            vname = f"__rw_where_val_{len(val_cache)}"
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(val, dtype=np.float32), name=vname)
            )
            val_cache[val] = vname
        return val_cache[val]

    new_nodes = []
    rewritten = 0
    for idx, n in enumerate(model.graph.node):
        if n.op_type != "Where":
            new_nodes.append(n)
            continue
        cond, x_name, y_name = n.input[0], n.input[1], n.input[2]
        val = get_scalar_float(x_name)
        if val is None:
            new_nodes.append(n)
            continue

        out_name = n.output[0]
        if cond not in mask_cache:
            m_name = f"__rw_where_m_{len(mask_cache)}"
            keep_name = f"__rw_where_keep_{len(mask_cache)}"
            new_nodes.append(
                helper.make_node(
                    "Cast",
                    [cond],
                    [m_name],
                    to=onnx.TensorProto.FLOAT,
                    name=f"__rw_cast_{len(mask_cache)}",
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Sub",
                    [ensure_one(), m_name],
                    [keep_name],
                    name=f"__rw_sub_{len(mask_cache)}",
                )
            )
            mask_cache[cond] = (m_name, keep_name)
        m_name, keep_name = mask_cache[cond]

        if abs(val) == 0.0:
            new_nodes.append(
                helper.make_node(
                    "Mul", [y_name, keep_name], [out_name], name=f"__rw_mul0_{idx}"
                )
            )
        else:
            masked_y = f"__rw_where_my_{idx}"
            fill_term = f"__rw_where_fill_{idx}"
            new_nodes.append(
                helper.make_node(
                    "Mul", [y_name, keep_name], [masked_y], name=f"__rw_my_{idx}"
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Mul",
                    [ensure_val(val), m_name],
                    [fill_term],
                    name=f"__rw_fill_{idx}",
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Add",
                    [masked_y, fill_term],
                    [out_name],
                    name=f"__rw_add_{idx}",
                )
            )
        rewritten += 1

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return rewritten


def rewrite_unstable_softplus(model: onnx.ModelProto) -> tuple[int, int]:
    """Replace unstable Swoosh Softplus `Where(Equal(Cast(Log(Add(Exp(z),1))), +inf), z, ...)`
    with the universally finite form `Relu(z) + Log(1 + Exp(-Abs(z)))`.

    On BM1684X TPU, `Exp(z)` overflows/saturates and `Equal(..., +inf)` fails
    to catch it, leaking sporadic NaN frames into `encoder_out`.
    """
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    consts = {}
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)

    def is_inf_const(name: str) -> bool:
        arr = inits.get(name)
        if arr is None:
            arr = consts.get(name)
        if arr is None or not np.issubdtype(arr.dtype, np.floating):
            return False
        return bool(np.isinf(arr).any())

    by_out = {o: n for n in model.graph.node for o in n.output if o}
    one_name = "__rw_sp_one_f32"
    one_added = False

    def ensure_one():
        nonlocal one_added
        if not one_added:
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=one_name)
            )
            one_added = True
        return one_name

    new_nodes = []
    rewritten = 0
    for idx, n in enumerate(model.graph.node):
        if n.op_type != "Where" or len(n.input) < 3:
            new_nodes.append(n)
            continue
        cond, z_name, y_name = n.input[0], n.input[1], n.input[2]
        eq = by_out.get(cond)
        if not eq or eq.op_type != "Equal" or len(eq.input) != 2:
            new_nodes.append(n)
            continue
        a, b = eq.input[0], eq.input[1]
        if not ((a == y_name and is_inf_const(b)) or (b == y_name and is_inf_const(a))):
            new_nodes.append(n)
            continue

        out_name = n.output[0]
        pos = f"__rw_sp_pos_{idx}"
        az = f"__rw_sp_az_{idx}"
        naz = f"__rw_sp_naz_{idx}"
        ex = f"__rw_sp_ex_{idx}"
        one_p = f"__rw_sp_1p_{idx}"
        lg = f"__rw_sp_lg_{idx}"
        new_nodes.extend([
            helper.make_node("Relu", [z_name], [pos], name=f"__rw_sp_relu_{idx}"),
            helper.make_node("Abs", [z_name], [az], name=f"__rw_sp_abs_{idx}"),
            helper.make_node("Neg", [az], [naz], name=f"__rw_sp_neg_{idx}"),
            helper.make_node("Exp", [naz], [ex], name=f"__rw_sp_exp_{idx}"),
            helper.make_node("Add", [ensure_one(), ex], [one_p], name=f"__rw_sp_add1_{idx}"),
            helper.make_node("Log", [one_p], [lg], name=f"__rw_sp_log_{idx}"),
            helper.make_node("Add", [pos, lg], [out_name], name=f"__rw_sp_out_{idx}"),
        ])
        rewritten += 1

    # Prune dead nodes iteratively so zero +inf Constants remain.
    graph_outputs = {o.name for o in model.graph.output}
    changed = True
    while changed:
        changed = False
        used = set(graph_outputs)
        for node in new_nodes:
            for inp in node.input:
                if inp:
                    used.add(inp)
        kept = []
        for node in new_nodes:
            if any(o in used for o in node.output if o):
                kept.append(node)
            else:
                changed = True
        new_nodes = kept

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    remaining_inf = 0
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    if np.issubdtype(arr.dtype, np.floating) and np.isinf(arr).any():
                        remaining_inf += 1
    return rewritten, remaining_inf


def prepare_encoder_for_bucket(src_path: str, dst_path: str, T: int):
    if (T - 7) % 2 != 0 or ((T - 7) // 2) % 8 != 0:
        raise ValueError(
            f"Bucket T={T} must satisfy (T-7)%2==0 and ((T-7)//2)%8==0 "
            "(e.g. 263, 519, 1031)"
        )
    model = onnx.load(src_path)
    ifs = [n for n in model.graph.node if n.op_type == "If"]
    print(f"[T={T}] Found {len(ifs)} If nodes")

    probe = copy.deepcopy(model)
    cond_names = []
    seen = set()
    existing_outs = {o.name for o in probe.graph.output}
    for n in ifs:
        cname = n.input[0]
        if cname not in seen and cname not in existing_outs:
            probe.graph.output.append(
                helper.make_tensor_value_info(cname, onnx.TensorProto.BOOL, [])
            )
            seen.add(cname)
        cond_names.append(cname)

    tmp_probe = dst_path + ".probe.onnx"
    onnx.save(probe, tmp_probe)
    sess = ort.InferenceSession(tmp_probe, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, T, 80), dtype=np.float32)
    x_lens = np.array([T], dtype=np.int64)
    results = sess.run(cond_names, {"x": x, "x_lens": x_lens})
    cond_vals = {
        name: bool(np.asarray(val).item()) for name, val in zip(cond_names, results)
    }
    Path(tmp_probe).unlink(missing_ok=True)

    ref_sess = ort.InferenceSession(src_path, providers=["CPUExecutionProvider"])
    ref_out, ref_lens = ref_sess.run(None, {"x": x, "x_lens": x_lens})

    new_nodes = []
    then_cnt = else_cnt = 0
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "If":
            new_nodes.append(node)
            continue
        cond = cond_vals[node.input[0]]
        attr_name = "then_branch" if cond else "else_branch"
        if cond:
            then_cnt += 1
        else:
            else_cnt += 1
        branch = next(a.g for a in node.attribute if a.name == attr_name)
        prefix = f"__if_{idx}_"
        internal = set()
        for bn in branch.node:
            for o in bn.output:
                if o:
                    internal.add(o)
        for bi in branch.initializer:
            internal.add(bi.name)
            bi_copy = copy.deepcopy(bi)
            bi_copy.name = prefix + bi.name
            model.graph.initializer.append(bi_copy)
        for bn in branch.node:
            bn_copy = copy.deepcopy(bn)
            bn_copy.name = prefix + (bn.name or bn.op_type)
            for k, inp in enumerate(bn_copy.input):
                if inp in internal:
                    bn_copy.input[k] = prefix + inp
            for k, out in enumerate(bn_copy.output):
                if out in internal:
                    bn_copy.output[k] = prefix + out
            new_nodes.append(bn_copy)
        for bo, no in zip(branch.output, node.output):
            id_in = prefix + bo.name if bo.name in internal else bo.name
            new_nodes.append(
                helper.make_node("Identity", [id_in], [no], name=f"{prefix}out_{no}")
            )

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    rewritten_where = rewrite_const_x_where(model)
    rewritten_sp, remaining_inf = rewrite_unstable_softplus(model)

    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = T
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 80
    model.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 1

    onnx.save(model, dst_path)
    print(
        f"[T={T}] Inlined Ifs: then={then_cnt}, else={else_cnt}, "
        f"rewritten_where={rewritten_where}, rewritten_softplus={rewritten_sp}, "
        f"remaining_inf={remaining_inf}, nodes={len(model.graph.node)}"
    )
    assert rewritten_sp == 95, f"expected 95 softplus rewrites, got {rewritten_sp}"
    assert remaining_inf == 0, f"expected 0 remaining inf consts, got {remaining_inf}"

    new_sess = ort.InferenceSession(dst_path, providers=["CPUExecutionProvider"])
    new_out, new_lens = new_sess.run(None, {"x": x, "x_lens": x_lens})
    diff = float(np.max(np.abs(ref_out - new_out)))
    print(
        f"[T={T}] ORT check: ref_shape={ref_out.shape} new_shape={new_out.shape} "
        f"max_abs_diff={diff:.2e} lens_match={np.array_equal(ref_lens, new_lens)}"
    )
    assert diff < 1e-4, f"mismatch {diff}"
    assert np.array_equal(ref_lens, new_lens)

    short_len = max(16, T // 2)
    x_short = x.copy()
    x_short[:, short_len:, :] = 0.0
    xl_short = np.array([short_len], dtype=np.int64)
    r_o, r_l = ref_sess.run(None, {"x": x_short, "x_lens": xl_short})
    n_o, n_l = new_sess.run(None, {"x": x_short, "x_lens": xl_short})
    diff_s = float(np.max(np.abs(r_o - n_o)))
    print(
        f"[T={T}] ORT short x_lens={short_len}: max_abs_diff={diff_s:.2e} "
        f"lens={r_l.tolist()}=={n_l.tolist()}"
    )
    assert diff_s < 1e-4 and np.array_equal(r_l, n_l)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <src_encoder.onnx> <dst_encoder.onnx> <T>", file=sys.stderr)
        sys.exit(2)
    prepare_encoder_for_bucket(sys.argv[1], sys.argv[2], int(sys.argv[3]))
