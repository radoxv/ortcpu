#!/usr/bin/env python3
"""Pure Python stdlib deterministic ONNX test model generator (zero onnx package dependency).

Encodes canonical ONNX IR v8 (opset 13) ModelProto protobuf fixtures byte-deterministically
for ortcpu v0.1.0 acceptance testing and optionally cross-verifies them against Python
onnxruntime when --verify-python-ort is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

# ONNX TensorProto.DataType enum values
ELEM_FLOAT = 1
ELEM_INT64 = 7
ELEM_DOUBLE = 11

# ONNX TensorProto.DataLocation enum values
DATA_LOCATION_DEFAULT = 0
DATA_LOCATION_EXTERNAL = 1


def encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def field_varint(field_num: int, value: int) -> bytes:
    return encode_varint((field_num << 3) | 0) + encode_varint(value)


def field_bytes(field_num: int, payload: bytes) -> bytes:
    return encode_varint((field_num << 3) | 2) + encode_varint(len(payload)) + payload


def field_str(field_num: int, text: str) -> bytes:
    return field_bytes(field_num, text.encode("utf-8"))


def encode_tensor_proto(
    name: str,
    dims: list[int],
    elem_type: int,
    values: list[float],
    external_location: bool = False,
) -> bytes:
    buf = bytearray()
    for d in dims:
        buf += field_varint(1, d)  # dims
    buf += field_varint(2, elem_type)  # data_type
    buf += field_str(8, name)  # name
    if external_location:
        kv = field_str(1, "location") + field_str(2, "weights.bin")
        buf += field_bytes(13, kv)  # external_data
        buf += field_varint(14, DATA_LOCATION_EXTERNAL)  # data_location
    else:
        fmt = "<d" if elem_type == ELEM_DOUBLE else "<f"
        raw = b"".join(struct.pack(fmt, float(v)) for v in values)
        buf += field_bytes(9, raw)  # raw_data
    return bytes(buf)


def encode_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        if isinstance(d, int):
            dim_msg = field_varint(1, d)  # dim_value
        else:
            dim_msg = field_str(2, d)  # dim_param
        shape_buf += field_bytes(1, dim_msg)  # dim
    tensor_type = field_varint(1, elem_type) + field_bytes(2, bytes(shape_buf))
    type_proto = field_bytes(1, tensor_type)  # tensor_type
    return field_str(1, name) + field_bytes(2, type_proto)


def encode_node(
    inputs: list[str],
    outputs: list[str],
    op_type: str,
    name: str,
    domain: str = "",
) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += field_str(1, inp)
    for out in outputs:
        buf += field_str(2, out)
    buf += field_str(3, name)
    buf += field_str(4, op_type)
    if domain:
        buf += field_str(7, domain)
    return bytes(buf)


def encode_model_proto(
    graph_bytes: bytes,
    opset_version: int = 13,
    opset_domain: str = "",
    extra_opsets: list[tuple[str, int]] | None = None,
) -> bytes:
    buf = bytearray()
    buf += field_varint(1, 8)  # ir_version = 8
    buf += field_str(2, "radoxv.ortcpu")  # producer_name
    buf += field_str(3, "0.1.0")  # producer_version
    buf += field_bytes(7, graph_bytes)  # graph
    buf += field_bytes(8, field_str(1, opset_domain) + field_varint(2, opset_version))
    if extra_opsets:
        for dom, ver in extra_opsets:
            buf += field_bytes(8, field_str(1, dom) + field_varint(2, ver))
    return bytes(buf)


def build_affine_f64_1d() -> bytes:
    """RV12 canonical affine model: W = [[2, 0], [0, -1]], b = [1, 3], x:[2] -> y:[2].

    Computes y = x @ W^T + b. For x = [4.0, 5.0], produces exactly [9.0, -2.0].
    """
    init_wt = encode_tensor_proto("WT", [2, 2], ELEM_DOUBLE, [2.0, 0.0, 0.0, -1.0])
    init_b = encode_tensor_proto("b", [2], ELEM_DOUBLE, [1.0, 3.0])
    n_matmul = encode_node(["x", "WT"], ["xw"], "MatMul", "matmul_0")
    n_add = encode_node(["xw", "b"], ["y"], "Add", "add_0")
    vi_x = encode_value_info("x", ELEM_DOUBLE, [2])
    vi_y = encode_value_info("y", ELEM_DOUBLE, [2])
    graph = (
        field_bytes(1, n_matmul)
        + field_bytes(1, n_add)
        + field_str(2, "affine_f64_1d")
        + field_bytes(5, init_wt)
        + field_bytes(5, init_b)
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_affine_f64_2d() -> bytes:
    """2D batched affine f64 model: W = [[2, -1, 0.5], [0, 3, 4]], b = [1, -2], x:[2,3] -> y:[2,2]."""
    # W^T has shape [3, 2]
    wt_vals = [2.0, 0.0, -1.0, 3.0, 0.5, 4.0]
    init_wt = encode_tensor_proto("WT", [3, 2], ELEM_DOUBLE, wt_vals)
    init_b = encode_tensor_proto("b", [2], ELEM_DOUBLE, [1.0, -2.0])
    n_matmul = encode_node(["x", "WT"], ["xw"], "MatMul", "matmul_0")
    n_add = encode_node(["xw", "b"], ["y"], "Add", "add_0")
    vi_x = encode_value_info("x", ELEM_DOUBLE, [2, 3])
    vi_y = encode_value_info("y", ELEM_DOUBLE, [2, 2])
    graph = (
        field_bytes(1, n_matmul)
        + field_bytes(1, n_add)
        + field_str(2, "affine_f64_2d")
        + field_bytes(5, init_wt)
        + field_bytes(5, init_b)
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_affine_f32_static() -> bytes:
    """Invalid for ortcpu v1: static f32 model (must be rejected before first inference)."""
    init_wt = encode_tensor_proto("WT", [2, 2], ELEM_FLOAT, [2.0, 0.0, 0.0, -1.0])
    init_b = encode_tensor_proto("b", [2], ELEM_FLOAT, [1.0, 3.0])
    n_matmul = encode_node(["x", "WT"], ["xw"], "MatMul", "matmul_0")
    n_add = encode_node(["xw", "b"], ["y"], "Add", "add_0")
    vi_x = encode_value_info("x", ELEM_FLOAT, [2])
    vi_y = encode_value_info("y", ELEM_FLOAT, [2])
    graph = (
        field_bytes(1, n_matmul)
        + field_bytes(1, n_add)
        + field_str(2, "affine_f32_static")
        + field_bytes(5, init_wt)
        + field_bytes(5, init_b)
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_affine_f64_dynamic() -> bytes:
    """Invalid for ortcpu v1: f64 model with dynamic batch dimension [-1, 2]."""
    init_wt = encode_tensor_proto("WT", [2, 2], ELEM_DOUBLE, [2.0, 0.0, 0.0, -1.0])
    init_b = encode_tensor_proto("b", [2], ELEM_DOUBLE, [1.0, 3.0])
    n_matmul = encode_node(["x", "WT"], ["xw"], "MatMul", "matmul_0")
    n_add = encode_node(["xw", "b"], ["y"], "Add", "add_0")
    vi_x = encode_value_info("x", ELEM_DOUBLE, ["batch", 2])
    vi_y = encode_value_info("y", ELEM_DOUBLE, ["batch", 2])
    graph = (
        field_bytes(1, n_matmul)
        + field_bytes(1, n_add)
        + field_str(2, "affine_f64_dynamic")
        + field_bytes(5, init_wt)
        + field_bytes(5, init_b)
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_external_data_f64() -> bytes:
    """Invalid for ortcpu v1: self-contained check rejects EXTERNAL initializer data."""
    init_wt = encode_tensor_proto("WT", [2, 2], ELEM_DOUBLE, [], external_location=True)
    init_b = encode_tensor_proto("b", [2], ELEM_DOUBLE, [1.0, 3.0])
    n_matmul = encode_node(["x", "WT"], ["xw"], "MatMul", "matmul_0")
    n_add = encode_node(["xw", "b"], ["y"], "Add", "add_0")
    vi_x = encode_value_info("x", ELEM_DOUBLE, [2])
    vi_y = encode_value_info("y", ELEM_DOUBLE, [2])
    graph = (
        field_bytes(1, n_matmul)
        + field_bytes(1, n_add)
        + field_str(2, "external_data_f64")
        + field_bytes(5, init_wt)
        + field_bytes(5, init_b)
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_relu_f64_1d() -> bytes:
    """Standard ONNX f64 Relu model: rejected by strict_affine_v1, accepted by standard_onnx_v1."""
    n_relu = encode_node(["x"], ["y"], "Relu", "relu_0")
    vi_x = encode_value_info("x", ELEM_DOUBLE, [2])
    vi_y = encode_value_info("y", ELEM_DOUBLE, [2])
    graph = (
        field_bytes(1, n_relu)
        + field_str(2, "relu_f64_1d")
        + field_bytes(11, vi_x)
        + field_bytes(12, vi_y)
    )
    return encode_model_proto(graph, opset_version=13)


def build_all_models() -> dict[str, bytes]:
    return {
        "affine_f64_1d.onnx": build_affine_f64_1d(),
        "affine_f64_2d.onnx": build_affine_f64_2d(),
        "affine_f32_static.onnx": build_affine_f32_static(),
        "affine_f64_dynamic.onnx": build_affine_f64_dynamic(),
        "external_data_f64.onnx": build_external_data_f64(),
        "relu_f64_1d.onnx": build_relu_f64_1d(),
    }


def verify_with_python_ort(models: dict[str, bytes]) -> dict[str, object]:
    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore

    results: dict[str, object] = {}

    sess_1d = ort.InferenceSession(models["affine_f64_1d.onnx"], providers=["CPUExecutionProvider"])
    out_1d = sess_1d.run(None, {"x": np.array([4.0, 5.0], dtype=np.float64)})[0]
    if out_1d.dtype != np.float64 or out_1d.tolist() != [9.0, -2.0]:
        raise SystemExit(f"Unexpected affine_f64_1d oracle output: {out_1d!r}")
    results["affine_f64_1d"] = {"x": [4.0, 5.0], "y": out_1d.tolist(), "dtype": str(out_1d.dtype)}

    sess_2d = ort.InferenceSession(models["affine_f64_2d.onnx"], providers=["CPUExecutionProvider"])
    x2 = np.array([[1.5, 2.0, 4.0], [-1.0, 0.5, 2.0]], dtype=np.float64)
    out_2d = sess_2d.run(None, {"x": x2})[0]
    expected_2d = [[4.0, 20.0], [-0.5, 7.5]]
    if out_2d.dtype != np.float64 or not np.allclose(out_2d, expected_2d, atol=1e-12, rtol=0.0):
        raise SystemExit(f"Unexpected affine_f64_2d oracle output: {out_2d!r}")
    results["affine_f64_2d"] = {"y": out_2d.tolist(), "dtype": str(out_2d.dtype)}

    sess_f32 = ort.InferenceSession(models["affine_f32_static.onnx"], providers=["CPUExecutionProvider"])
    if sess_f32.get_inputs()[0].type != "tensor(float)":
        raise SystemExit(f"Expected f32 input type, got {sess_f32.get_inputs()[0].type!r}")
    results["affine_f32_static"] = {"input_type": sess_f32.get_inputs()[0].type}

    sess_dyn = ort.InferenceSession(models["affine_f64_dynamic.onnx"], providers=["CPUExecutionProvider"])
    dyn_shape = sess_dyn.get_inputs()[0].shape
    if dyn_shape[1] != 2 or isinstance(dyn_shape[0], int) and dyn_shape[0] > 0:
        raise SystemExit(f"Expected dynamic first dim, got {dyn_shape!r}")
    results["affine_f64_dynamic"] = {"input_shape": dyn_shape}

    sess_relu = ort.InferenceSession(models["relu_f64_1d.onnx"], providers=["CPUExecutionProvider"])
    out_relu = sess_relu.run(None, {"x": np.array([-3.0, 7.5], dtype=np.float64)})[0]
    if out_relu.tolist() != [0.0, 7.5]:
        raise SystemExit(f"Unexpected relu_f64_1d output: {out_relu!r}")
    results["relu_f64_1d"] = {"y": out_relu.tolist()}

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write .onnx fixtures and manifest.json")
    parser.add_argument("--verify-python-ort", action="store_true", help="Cross-check generated models with Python onnxruntime")
    args = parser.parse_args()

    models = build_all_models()
    manifest = {
        name: {
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
        for name, blob in models.items()
    }

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, blob in models.items():
            (args.out_dir / name).write_bytes(blob)
        (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    output: dict[str, object] = {"models": manifest}
    if args.verify_python_ort:
        output["python_ort_verification"] = verify_with_python_ort(models)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
