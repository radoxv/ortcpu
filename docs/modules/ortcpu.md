# Module `ortcpu`

`import ortcpu`

Optional ONNX Runtime C API v32 CPU `f64` provider implementing
`ai.inference.InferenceProviderRef` without modifying `radoxv/ai` or bundling
native C++ binaries inside the Git repository.

## Constants & Error Codes (`272000..272099`)

| Constant | Value | Category | Meaning |
| :--- | :---: | :--- | :--- |
| `version` | `'0.1.1'` | — | Module version matching `v.mod` |
| `ort_api_version` | `u32(32)` | — | Pinned ONNX Runtime C API version |
| `pinned_ort_version` | `'1.32.0'` | — | Pinned upstream `microsoft/onnxruntime` release |
| `err_invalid_config` | `272001` | `.invalid_input` | Invalid `RuntimeConfig` or `.unset` policy/options |
| `err_uninitialized` | `272002` | `.invalid_input` | Zero-value or destroyed `Runtime` |
| `err_closed` | `272003` | `.closed` | `Runtime` has been closed |
| `err_runtime_unavailable` | `272004` | `.unavailable` | Shared library missing, unreadable, or missing `OrtGetApiBase` |
| `err_api_version_mismatch` | `272005` | `.unsupported` | Requested `api_version` != `32` or `GetApi(32)` returned `NULL` |
| `err_digest_mismatch` | `272006` | `.corrupt` / `.invalid_input` | SHA-256 of exact model bytes != `expected` (or invalid `expected`) |
| `err_model_invalid` | `272007` | `.invalid_input` | Empty/malformed protobuf, external data, unsafe name, or I/O count != 1 |
| `err_unsupported_opset` | `272008` | `.unsupported` | Custom domain, out-of-range opset (`11..=25`), or disallowed operator |
| `err_dtype_mismatch` | `272009` | `.invalid_input` | Model or request tensor dtype is not CPU `f64` (`DOUBLE`) |
| `err_dynamic_shape` | `272010` | `.unsupported` | Rank outside `1..=16`, dynamic/symbolic dimension, or dim `<= 0` |
| `err_layout_incompatible` | `272011` | `.invalid_input` | Non-contiguous layout rejected under `.require_contiguous` |
| `err_limit_exceeded` | `272012` | `.limit_exceeded` | Model > `max_model_bytes`, copy > `max_copy_bytes`, or overflow |
| `err_shape_mismatch` | `272013` | `.invalid_input` | Input/destination shape or tensor name mismatch |
| `err_nan_or_inf` | `272014` | `.invalid_input` | Non-finite value in input or model output (`dst` untouched) |
| `err_invalid_context` | `272015` | `.invalid_input` | Nil or uninitialized `base.context.Context` |
| `err_canceled` | `272016` | `.canceled` | Context canceled pre-run or post-run (late result discarded) |
| `err_deadline_exceeded` | `272017` | `.timeout` | Context deadline exceeded pre-run or post-run (late result discarded) |
| `err_execution_failed` | `272018` | `.unavailable` | Native `OrtApi::Run` or native ORT call failed |

## Public Types & Functions

### Configuration Policies

- `pub enum LayoutPolicy { unset, require_contiguous, copy_within_budget }`
- `pub enum OpsetPolicy { unset, strict_affine_v1, standard_onnx_v1 }`
  - `.strict_affine_v1`: default `ai.onnx` domain (`""` or `"ai.onnx"`), opset `11..=25`, self-contained initializers only (no external data, no sparse initializers, no subgraphs, no local functions), operators restricted to `{MatMul, Gemm, Add, Identity, Constant}`.
  - `.standard_onnx_v1`: default `ai.onnx` domain, opset `11..=25`, self-contained initializers only (recursive external-data check on subgraphs up to depth 4, no local functions), any standard domain operator.
- `pub struct RuntimeConfig`:
  - `api_version u32` (`32`), `intra_threads int` (`1..=256`), `inter_threads int` (`1..=256`), `max_model_bytes int` (`1..=256 MiB`), `max_copy_bytes int` (`1..=256 MiB`), `layout_policy LayoutPolicy`, `opset_policy OpsetPolicy`, `library_path string` (optional explicit path; when empty resolves `ORTCPU_LIB_PATH` then standard OS library name).
- `pub fn (cfg RuntimeConfig) validate() !`

### Memory Accounting

- `pub struct MemoryReport`:
  - `lease_bytes u64`: V-side `base.resources.Budget` lease bytes (`0` in `memory_report()`, populated from `budget.used()` in `memory_report_with_budget(&budget)`).
  - `copy_bytes u64`: peak layout-adaptation copy bytes charged against `max_copy_bytes` (`0` when both input and destination are C-contiguous; `in_bytes` for strided input packing into `in_scratch`, plus `out_bytes` when staging output for a strided destination; accounted at scratch allocation so failed strided packing is still recorded). Note: transient atomic output staging (`out_numel * 8`, bounded by `InferenceOptions.max_memory_bytes`) is separate from layout-adaptation `copy_bytes`.
  - `last_copy_bytes u64`, `total_copy_bytes u64`: most recent and cumulative layout-adaptation copy bytes.
  - `native_arena_bytes u64`, `native_in_use_bytes u64`, `has_native_arena bool`: live ONNX Runtime CPU arena stats via `OrtApi::AllocatorGetStats` (`TotalAllocated` / `InUse`).
  - `rss_bytes u64`, `has_rss bool`: process Resident Set Size via `/proc/self/statm` on Linux `x86_64` and `K32GetProcessMemoryInfo` on Windows `x86_64`.

### Runtime Lifecycle & Provider Binding

- `pub fn open(model []u8, expected inspect.Digest, cfg RuntimeConfig) !Runtime`
- `pub fn (rt &Runtime) provider_ref() !inference.InferenceProviderRef`
- `pub fn (rt &Runtime) memory_report() MemoryReport`
- `pub fn (rt &Runtime) memory_report_with_budget(budget &resources.Budget) MemoryReport`
- `pub fn (mut rt Runtime) close() !` (concurrency-safe quiescent close)
- `pub fn (mut rt Runtime) destroy()` (exclusive-ownership teardown; join all workers and retire borrowed sessions first)
- Inspection helpers (zero heap allocation): `is_valid()`, `model_digest()`, `input_shape()`, `output_shape()`, `output_bytes()`, `input_name_matches(name)`, `output_name_matches(name)`, `ort_version_matches(expected)`, `in_flight()`, `run_count()`, `provider_descriptor()`.
