# Mathematical & Concurrency Laws

Verified in `ortcpu_laws_test.v` (both default GC and `-gc none` under LSan and
GCC ThreadSanitizer):

1. **Affine Numerical Parity Law:**
   - For the canonical `RV12` affine model (`W = [[2, 0], [0, -1]]`, `b = [1, 3]`,
     `x = [4, 5]`), `ortcpu` produces exact `[9.0, -2.0]`, matching both
     `ai.inference.LinearModelProvider` and Python `onnxruntime`.
   - Across a 32-vector numeric corpus (positive, negative, zero, fractional,
     small and large magnitudes), `|y_ort[i] - y_linear[i]| <= 1e-12` and
     results are identical between `intra_threads = 1` and `intra_threads = 2`.
2. **Error Atomicity Law:**
   - On every rejected execution (`err_layout_incompatible`, `err_limit_exceeded`,
     `err_shape_mismatch`, `err_nan_or_inf`, `err_canceled`,
     `err_deadline_exceeded`, `err_closed`), the destination view `dst` is left
     bit-for-bit unchanged.
3. **Budget Lease Conservation Law:**
   - Under `ai.inference.Session.run_owned` and `Session.run_timed`,
     `budget.used()` equals the sum of `reserved_bytes()` across all live
     `TensorOutput` instances and returns to `0` after `destroy()`, while
     `MemoryReport` keeps `lease_bytes`, `copy_bytes`, `native_arena_bytes`, and
     `rss_bytes` strictly separated.
4. **Quiescence & Data-Race Freedom Law:**
   - Under 5× repeated stress rounds combining 4 concurrent inference +
     `memory_report()` workers with concurrent `close()` plus 4-thread parallel
     `open`/`run`/`close`/`destroy` lifecycles, `close()` never releases native
     ORT resources while `in_flight > 0`, `in_flight()` equals `0` upon return
     from `close()`, and GCC TSan reports `0` data races.
