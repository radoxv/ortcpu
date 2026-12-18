# API Design

`radoxv/ortcpu` follows the fail-closed, explicit-policy, explicit-ownership
conventions of the `radoxv` ecosystem.

## Design Principles

1. **Mechanism separated from policy:** `ortcpu` contains zero hardcoded file
   paths and zero silent fallback models. Callers pass an explicit
   `RuntimeConfig` (fail-closed on `.unset` enums and `<= 0` bounds), an
   explicit `expected inspect.Digest`, and either an explicit
   `cfg.library_path` or `ORTCPU_LIB_PATH` / standard OS dynamic-loader library
   name — in all cases requiring exact `GetVersionString() == "1.32.0"` and
   `GetApi(32)` before admission.
2. **True 0-TOCTOU model loading:** `open(model, expected, cfg)` copies `model`
   into a private bounded snapshot buffer, hashes that exact snapshot with
   `inspect.sha256_bytes`, validates its ONNX `ModelProto` wire format (strict
   minimal 32-bit tags, self-contained initializers, approved opsets/operators,
   and declared single-I/O static positive `DOUBLE` shapes with safe `<=128`
   ASCII names), and passes that exact private snapshot directly to
   `OrtApi::CreateSessionFromArray`.
3. **Pre-inference contract admission:** all v1 invariants are verified inside
   `open()` before the first inference can ever be attempted.
4. **Error-atomic execution & `Session.run_into` boundary:** `provider_ref()`
   implements `ai.inference.ProviderRunFn`. Native `OrtApi::Run` writes into a
   transient staging buffer and decrements `in_flight` before returning, so
   post-run `ctx.check()` callbacks invoking `rt.close()` never deadlock and
   context cancellation/deadline takes deterministic precedence over late native
   errors or non-finite outputs without touching `dst`. Note that
   `ai.inference.Session.run_into` allocates its own contiguous scratch tensor
   for the provider and later copies into the caller's destination, so
   `ortcpu`'s `LayoutPolicy` governs direct provider calls and `Session` inputs.
5. **Separated memory accounting:** `MemoryReport` refuses to conflate V-side
   `base.resources.Budget` leases (`lease_bytes`), `ortcpu` layout-adaptation
   copies (`copy_bytes`), ONNX Runtime native CPU arena allocations
   (`native_arena_bytes`), and OS process RSS (`rss_bytes`).

## Supported Platform Matrix

| Platform | Shared Library | Synchronization | OS RSS Source |
| :--- | :--- | :--- | :--- |
| Linux `x86_64` | `libonnxruntime.so.1.32.0` (`dlopen`) | `pthread_mutex_t` + `pthread_cond_t` | `/proc/self/statm` × `sysconf(_SC_PAGESIZE)` |
| Windows `x86_64` (MinGW GCC) | `onnxruntime.dll` (`LoadLibraryA`) | `CRITICAL_SECTION` + `CONDITION_VARIABLE` | `K32GetProcessMemoryInfo` (`kernel32.dll`) |

Unsupported operating systems or CPU architectures fail closed at `open()` with
`err_runtime_unavailable`.
