# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use one of these private channels:

1. [GitHub Private Vulnerability Reporting](https://github.com/radoxv/ortcpu/security/advisories/new).
2. Email `rad-ox@users.noreply.github.com` with `[SECURITY] ortcpu` in the subject.

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.

## Security Model and Verification

- **0-TOCTOU model integrity.** `ortcpu.open` snapshots model bytes into a
  private bounded buffer, verifies SHA-256 against the caller's expected
  `inspect.Digest`, enforces strict minimal 32-bit protobuf tags, self-contained
  initializers (zero external data), approved opsets/operators, and static
  positive `DOUBLE` single-I/O declarations, and passes that exact private
  snapshot to `CreateSessionFromArray`.
- **Pinned native runtime verification.** `tools/fetch_ort.py` enforces exact
  SHA-256 digests from `tools/ort-version.json` on both the downloaded archive
  and the extracted library/header files, rejecting path-traversal and escaping
  symlinks. At load time, `bridge.h` enforces exact `GetVersionString() ==
  "1.32.0"` and `GetApi(32)` on supported `x86_64` platforms (Linux and
  Windows), verified via `make verify-abi`.
- **Execution & lifetime safety.** `ortcpu` rejects non-finite inputs/outputs
  and expired/canceled contexts without mutating `dst`, bounds layout-adaptation
  copies by `RuntimeConfig.max_copy_bytes`, and synchronizes native ORT teardown
  behind quiescent `close()`. `destroy()` requires exclusive ownership after
  joining worker threads and retiring borrowed provider references.
- **Memory & concurrency safety.** `make lsan` verifies ASan/LSan/UBSan (`0`
  leaks) under `-gc none`, and `make tsan` verifies concurrent inference,
  `memory_report()`, and quiescent `close()` under GCC ThreadSanitizer (`0` data
  races).
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` and `make bridge-provenance` checks the
  vendored MIT DRIFT V bridge against
  `tools/drift/bridges/drift_v/PROVENANCE.sha256`.
