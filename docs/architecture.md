# Architecture & Import DAG

`radoxv/ortcpu` is an optional leaf provider outside the core `radoxv/ai` BOM.
`ai.inference` exposes `InferenceProviderRef` without depending on ONNX Runtime;
`ortcpu` implements that boundary on top of the pinned C API.

## Dependency Graph (Strictly Acyclic)

```text
base ─▶ memory ─▶ kernels ─▶ tensor ─┐
  │                                  ├─▶ ai (ai.inference, ai.models) ─┐
  └───────────────▶ inspect ─────────┘                                  ├─▶ ortcpu
                                                                        │
              pinned microsoft/onnxruntime v1.32.0 C API v32 ───────────┘
              (fetched via tools/fetch_ort.py into .build/ort/)
```

Enforced by `make check-imports` (`tools/check_imports.py`):
- Production files (`ortcpu.v`, `ort.c.v`, `onnx_proto.v`, `runtime.v`) may
  import only `ai.inference`, `ai.models`, `base.context`, `base.errors`,
  `base.resources`, `inspect`, `math`, `memory`, and `tensor`.
- `ortcpu` never modifies `radoxv/ai` and never imports DRIFT or vlib
  `log`/`context` in production code.

## Internal File Responsibilities

| File | Role |
| :--- | :--- |
| `bridge.h` | Self-contained C99 bridge over `OrtGetApiBase()->GetApi(32)` with keyed dynamic-library cache, `OrtEnv` global lock, `OrtcpuNativeHandle` quiescence monitor (`in_flight` + `closed`), `OrtApi::Run` output validation, `AllocatorGetStats`, and OS RSS reader |
| `ort.c.v` | Exact fixed-width V C-FFI declarations (`u32`, `i32`, `i64`, `u64`, `uint`) and OS-scoped `#flag linux -ldl -lpthread` |
| `onnx_proto.v` | Zero-allocation bounded protobuf wire inspector validating ONNX `ModelProto`, self-contained initializers (rejecting `external_data` / `data_location != 0`), opsets, and operators before calling ORT |
| `ortcpu.v` | Public constants, error codes (`272001..272018`), `LayoutPolicy`, `OpsetPolicy`, `RuntimeConfig`, `MemoryReport`, validation, and C status mapping |
| `runtime.v` | `Runtime` handle, `open()`, `provider_ref()`, `ortcpu_provider_run_fn` (layout/copy/NaN/context guards), `memory_report()`, `memory_report_with_budget()`, `close()`, `destroy()` |
| `tools/verify_ort_abi.c` | Compile-time `_Static_assert` verification proving all 44 `OrtApi` vtable slots and 9 enum constants in `bridge.h` match official `onnxruntime_c_api.h` v1.32.0 |
