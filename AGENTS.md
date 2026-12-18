# AGENTS.md — radoxv/ortcpu

Optional ONNX Runtime C API CPU `f64` inference provider for `radoxv/ai`
(pinned V compiler in `.v-version` and `tools/v-commit`; pinned ONNX Runtime
archives and SHA-256 digests in `tools/ort-version.json`).

## Read by task

- **Orient:** start with `README.md`, `ortcpu.v`, `bridge.h`, `ort.c.v`,
  `onnx_proto.v`, `runtime.v`, and their tests.
- **Public API:** read `docs/api-design.md` and `docs/modules/ortcpu.md`.
- **Ownership, Concurrency & `-gc none` rules:** read
  `docs/ownership-lifetime.md` and `docs/laws.md`.
- **Covered behaviour:** read `.drift/contracts/ortcpu-core.toml` and
  `docs/contract.md`.
- **V compiler or `vlib` bugs:** follow the
  [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).
- **Evidence & release claims:** verify completion and release claims against
  fresh receipts using [`Assertide`](https://github.com/rad-ox/assertide).

## Hard invariants

- **Strict import DAG:** direct `v.mod` dependencies are `radoxv/base`,
  `radoxv/memory`, `radoxv/kernels`, `radoxv/tensor`, `radoxv/inspect`, and
  `radoxv/ai` (enforced by `tools/check_imports.py`). Never modify `ai` from
  this repository, never commit native runtime binaries into Git (keep all
  downloaded ORT archives inside gitignored `.build/ort/`), and never import
  DRIFT or vlib `log`/`context` in production code.
- **Error-code range:** all `ortcpu` error codes live in `272000..272099`
  (repo allocation `272000..273999`). Zero overlap, zero out-of-range codes.
- **Pinned C ABI & fail-closed admission:**
  - Pin `ORT_API_VERSION = 32` (`microsoft/onnxruntime v1.32.0`) for Linux x64
    and Windows x64; verify every `OrtApi` vtable slot and enum constant via
    `make verify-abi` (`tools/verify_ort_abi.c`).
  - Always release every non-null `OrtStatus*` via `ReleaseStatus`, every
    `OrtTypeInfo*` via `ReleaseTypeInfo`, and every allocated tensor name via
    `AllocatorFree`.
  - Compute SHA-256 on the exact same `model []u8` slice passed to
    `CreateSessionFromArray` (0 TOCTOU).
  - Inspect `ModelProto` wire format before session creation to reject external
    initializer data (`data_location != 0` / `external_data`), custom domains,
    and disallowed operators/opsets per `OpsetPolicy`.
  - Reject non-`DOUBLE` (`f32`, `i64`, etc.), non-single I/O, and dynamic/non-
    positive shapes strictly before the first inference.
- **Execution safety, layout & memory accounting:**
  - Reject `NaN`/`Inf` in both input and model output before writing `dst`.
  - Check `ctx` both pre-run and post-run; discard late outputs without writing
    a single byte to `dst` when canceled or past deadline.
  - Under `LayoutPolicy.require_contiguous`, reject non-contiguous layouts with
    `0` copies; under `copy_within_budget`, check total copy bytes against
    `max_copy_bytes` before allocating scratch.
  - Keep `MemoryReport` accounting strictly separated (`lease_bytes`,
    `copy_bytes`, `native_arena_bytes`, `rss_bytes`).
- **Supported platform & runtime pin:** Linux `x86_64` and Windows `x86_64`
  only; `bridge.h` enforces exact `GetVersionString() == "1.32.0"` and
  `GetApi(32)` before admitting a shared library handle into its bounded
  16-entry canonical-path cache.
- **Concurrency & `-gc none` safety:**
  - `close()` is safe to call concurrently with active provider runs and
    `memory_report()` calls: it stops new native runs, blocks until
    `in_flight == 0`, and releases native ORT handles (`OrtSession`,
    `OrtAllocator`, `OrtMemoryInfo`, `OrtSessionOptions`, `OrtEnv`).
  - `destroy()` requires **exclusive ownership** — callers must join all worker
    threads and retire all borrowed `ai.inference.Session` /
    `InferenceProviderRef` references before calling `destroy()`.
  - Keep `make lsan` at `0` leaks (zero suppressions needed) and `make tsan` at
    `0` races. Always set `V_C_ERROR_BUG_REPORT_DISABLED=1`.
- **Governance:** never weaken tests or oracles, fabricate or reuse stale
  evidence, edit trust roots, or run `drift approve` on the owner's behalf.
- Update `CHANGELOG.md` under `## [Unreleased]` for code, build, and contract
  PRs unless `skip-changelog` is applied.

## Verify

- Targeted: `make fetch-ort`, `make verify-abi`, `make check-imports`,
  `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`,
  `make test-tools`, `make lsan`, `make tsan`, `make lint`.
- CI-equivalent (pre-approval): `make check-ci`.
- Full (post-approval): `make check` adds `drift-gate` with contract mutants.
