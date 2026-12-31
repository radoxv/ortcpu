# Changelog

All notable changes to `radoxv/ortcpu` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 80% line coverage in each executable library source file.


- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).
- **CI:** remove redundant hardcoded `vlint_version` pin so `v-library-ci.yml` resolves the latest schema-v2 `vlint` release consistently with the rest of `radoxv/*`.

## 0.1.1

- Align `.github/workflows/release.yml` DRIFT evidence gate with `radoxv/.github` `v-library-release.yml` (`enterprise-mutation-gate` vs `oss-contract-gate` capability probe) so releases using the public OSS `rad-ox/drift` CLI binary verify all 12 contract cases and publish SLSA v1 attested `drift-gate-evidence.json`.

## 0.1.0

- Initial `v0.1.0` optional ONNX Runtime C API v32 CPU `f64` inference provider for `radoxv/ai`.
- Pinned `microsoft/onnxruntime v1.32.0` (Linux x64 and Windows x64) with strict SHA-256 verification via `tools/ort-version.json` and `tools/fetch_ort.py`, plus compile-time C ABI `_Static_assert` verification (`tools/verify_ort_abi.c`).
- Added self-contained `bridge.h` + `ort.c.v` (`dlopen`/`LoadLibraryA` keyed library cache, `OrtGetApiBase()->GetApi(32)` version check, mutex+condvar quiescence monitor, `AllocatorGetStats` native arena reporting, and Linux `/proc/self/statm` + Windows `K32GetProcessMemoryInfo` RSS reporting).
- Added zero-allocation ONNX `ModelProto` policy inspector (`onnx_proto.v`) enforcing self-contained initializers (zero external data) and `OpsetPolicy` (`strict_affine_v1` / `standard_onnx_v1`).
- Implemented `Runtime`, `open()` (0-TOCTOU SHA-256 + static `f64` single-I/O admission), `provider_ref()` (`ai.inference.Session` integration with `run`, `run_owned`, `run_timed`, `run_into`), `memory_report()` / `memory_report_with_budget()`, and idempotent quiescent `close()` / `destroy()`.
- Added pure Python stdlib deterministic ONNX test model generator (`tools/make_test_models.py`), comprehensive unit/law suites (including 5x concurrent TSan stress and 0-leak LSan cycles), runnable cold-vs-warm benchmark (`examples/basic/main.v`), and owner-approved DRIFT behaviour contract `.drift/contracts/ortcpu-core.toml` (12 cases, 62 mutants killed).
