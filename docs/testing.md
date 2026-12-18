# Testing & Sanitizer Verification

## Native & Tooling Suites

- `make fetch-ort` — downloads and SHA-256-verifies pinned
  `microsoft/onnxruntime v1.32.0` archives into `.build/ort/` (gitignored).
- `make verify-abi` — compiles and executes `tools/verify_ort_abi.c` with
  `-std=c11 -Wall -Wextra -Werror`, proving all 44 `OrtApi` vtable slots and 9
  enum constants in `bridge.h` match official `onnxruntime_c_api.h`.
- `make test-tools` — Python `unittest` suite validating `tools/fetch_ort.py`
  (manifest pin, SHA-256 tamper rejection, tar/zip path-traversal rejection) and
  `tools/make_test_models.py` (determinism, exact SHA-256 parity with V tests,
  cross-verification against Python `onnxruntime`).
- `make test` — runs `ortcpu_test.v`, `ortcpu_laws_test.v`, and
  `examples/basic` under default GC.
- `make ext-probe` — builds and executes an isolated external `VMODULES`
  consumer importing `ortcpu` and `ai.inference` under both default GC and
  `-gc none` + ASan/LSan/UBSan.

## Sanitizers & Static Policy

- `make lsan` — runs all `*_test.v` suites and `examples/basic` under
  `v -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined'`
  with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`,
  `LSAN_OPTIONS=exitcode=23`, and `UBSAN_OPTIONS=halt_on_error=1`. Verified
  with **0 leaks and 0 suppressions** (including repeated error-open rollback
  cycles).
- `make tsan` — runs `ortcpu_test.v` and `ortcpu_laws_test.v` (5× concurrent
  `open`/`run`/`memory_report`/`close` quiescence stress) under
  `v -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=thread'` with
  `TSAN_OPTIONS=halt_on_error=1 setarch "$(uname -m)" -R`. Verified with **0
  data races**.
- `make lint` — runs `vlint` against `vlint.toml` (`74/74` enabled rules,
  `--fail-on-warn --check-suppressions`).
- Cross-platform compile check: `v -os windows -W -gc none -check examples/basic`
  plus CI `run_windows: true` and `run_windows_gcc: 'true'`.
