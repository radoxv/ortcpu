# Evidence & Benchmarks

## Benchmark Methodology (`examples/basic/main.v`)

`examples/basic/main.v` separates cold session initialization (`ortcpu.open`,
covering SHA-256 hashing, protobuf inspection, dynamic library resolution,
`OrtEnv`/`OrtSession` creation, and metadata validation) from steady-state warm
execution (`ai.inference.Session.run_owned` and `Session.run_timed` averaged
over 200 iterations) and reports separated `MemoryReport` figures while a
`TensorOutput` lease is live:

- `lease_bytes`: exact logical V-side output lease (`16` B for `[2] f64`),
  returning to `0` upon `TensorOutput.destroy()`.
- `copy_bytes`: `0` B on contiguous inputs; exact packed scratch bytes (e.g.,
  `48` B for transposed `[2, 3] f64`) under `LayoutPolicy.copy_within_budget`.
- `native_arena_bytes`: live ONNX Runtime CPU arena allocation from
  `OrtApi::AllocatorGetStats` (`TotalAllocated`).
- `rss_bytes`: OS process Resident Set Size (`/proc/self/statm` on Linux;
  `K32GetProcessMemoryInfo` on Windows).

## Artifact Integrity

- Native ONNX Runtime binaries are never committed to Git; exact download URLs
  and SHA-256 digests are pinned in `tools/ort-version.json` and enforced by
  `tools/fetch_ort.py`.
- Source release tarballs built with `make package` (`tools/package.sh`) include
  `v.mod`, `*.v`, `bridge.h`, `examples/`, `docs/`, and deterministic inner and
  outer `SHA256SUMS`.
- Completion and release claims are independently audited with
  [`Assertide`](https://github.com/rad-ox/assertide).
