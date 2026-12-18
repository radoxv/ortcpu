# Ownership & Lifetime (`-gc none`)

`radoxv/ortcpu` is engineered for zero-leak manual memory management under
`v -gc none` and verified with Linux GCC ASan/LSan/UBSan (`make lsan` — `0`
leaks, zero suppressions) and GCC ThreadSanitizer (`make tsan` — `0` races).

## Ownership Boundaries

1. **`Runtime` single ownership:**
   - `Runtime` holds a single opaque native pointer `handle &C.OrtcpuNativeHandle`
     plus value-only metadata (`inspect.Digest`, `tensor.Shape` using scalar
     fields `d0..d15`, zero V-owned slices or fixed arrays).
   - `OrtcpuNativeHandle` owns `OrtEnv`, `OrtSessionOptions`, `OrtSession`,
     `OrtMemoryInfo`, `OrtAllocator`, copied NUL-terminated tensor name buffers,
     and the quiescence synchronization primitives (`mu`, `quiesce_cv`).
2. **Borrowed `InferenceProviderRef`:**
   - `rt.provider_ref()` returns a zero-allocation `inference.InferenceProviderRef`
     carrying `self: voidptr(rt.handle)` and static literal descriptor strings.
   - `rt` **must outlive** any `ai.inference.Session` referencing its provider.
   - Because `self` points to the heap-allocated `OrtcpuNativeHandle` rather
     than `&rt`, moving `Runtime` by value before calling `provider_ref()` does
     not invalidate the handle.
3. **Transient execution scratch & ORT output ownership:**
   - Contiguous inputs are borrowed zero-copy via `CreateTensorWithDataAsOrtValue`
     (`0` copy bytes). Non-contiguous inputs under `.copy_within_budget` allocate
     a single bounded `[]f64` scratch slice accounted at allocation time and freed
     unconditionally in `defer`.
   - `ortcpu_c_run_into_buf` runs `OrtApi::Run`, validates the ORT-allocated
     output `OrtValue*` (type, shape, finiteness), copies into a transient
     staging `[]f64`, calls `OrtApi::ReleaseValue`, and **decrements `in_flight`
     before returning to V**. Post-run `ctx.check()` callbacks invoking
     `rt.close()` therefore cannot deadlock, and `dst` is mutated only after
     all checks succeed.
4. **Two-phase teardown (`close()` vs `destroy()`):**
   - `close()` is **concurrency-safe**: it sets `closed = 1`, blocks on
     `quiesce_cv` until `in_flight == 0` (including any active native runs and
     `memory_report()` `AllocatorGetStats` queries), and releases all native
     ORT handles (`OrtAllocator`, `OrtMemoryInfo`, `OrtSession`,
     `OrtSessionOptions`, `OrtEnv`) while keeping `OrtcpuNativeHandle` alive so
     concurrent callers fail closed cleanly with `err_closed`.
   - `destroy()` requires **exclusive ownership**: callers must join all worker
     threads and retire all borrowed `ai.inference.Session` /
     `InferenceProviderRef` references before calling `destroy()`. Calling
     `destroy()` on an unclosed exclusively owned `Runtime` closes and releases
     native handles before destroying `quiesce_cv`/`mu`, freeing
     `OrtcpuNativeHandle`, and zeroing `Runtime`. Both `close()` and `destroy()`
     are strictly idempotent.
5. **Bounded canonical-path shared library cache:**
   - Loaded `libonnxruntime` handles (`dlopen(..., RTLD_NOW | RTLD_LOCAL)` /
     `LoadLibraryA`) are keyed by canonical path up to 16 entries (failing
     closed with `err_limit_exceeded` on overflow), verified for exact
     `GetVersionString() == "1.32.0"` and `GetApi(32)` before admission
     (releasing failed acquisitions immediately), and intentionally not
     `dlclose`d once admitted so C++ runtime statics and sanitizer symbols stay
     intact.
