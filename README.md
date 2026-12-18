# ortcpu

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/ortcpu/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/ortcpu/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Optional ONNX Runtime C API CPU `f64` inference provider for `radoxv/ai` with
0-TOCTOU SHA-256 model verification, static-shape fail-closed admission,
quiescent native teardown, and explicitly separated memory reporting.

- **0-TOCTOU integrity & fail-closed admission:** computes SHA-256 on the exact
  model byte slice passed to `CreateSessionFromArray`, inspects the ONNX
  `ModelProto` wire format for self-contained initializers and approved opsets,
  and verifies single-input/single-output static positive `DOUBLE` (`f64`)
  metadata strictly before the first inference.
- **Explicit memory & deadline discipline:** integrates with
  `ai.inference.Session` (`run`, `run_owned`, `run_timed`, `run_into`; note that
  `Session.run_into` allocates a contiguous scratch tensor before copying into
  the caller's destination, so provider `LayoutPolicy` governs direct provider
  views and `Session` inputs), discards late results without mutating `dst` on
  timeout/cancellation or non-finite values, and reports Lease, layout-copy,
  ONNX Runtime native arena, and OS RSS bytes separately in `MemoryReport`.
- **Quiescent native teardown:** dynamically resolves the pinned C API
  (`ORT_API_VERSION = 32`) on Linux x64 and Windows x64, waits for all in-flight
  runs to finish before releasing native session/environment handles, and is
  verified under `-gc none` with Linux ASan/LSan/UBSan (`0` leaks) and GCC TSan
  (`0` races).

## Installation

Add `ortcpu` and its direct dependencies to your `v.mod` (exact pinned refs and
transitive closure live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml);
pinned ONNX Runtime shared library archives and SHA-256 digests live in
[`tools/ort-version.json`](tools/ort-version.json)):

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/ortcpu',
		'https://github.com/radoxv/ai',
		'https://github.com/radoxv/inspect',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

Fetch and SHA-256-verify the pinned ONNX Runtime CPU archive into gitignored
`.build/ort/` (works from both a Git checkout and an unpacked release tarball
using Python stdlib only, or via `make fetch-ort` in a repository checkout),
then export `ORTCPU_LIB_PATH` (or pass `library_path` explicitly in
`RuntimeConfig`):

```sh
python3 tools/fetch_ort.py
export ORTCPU_LIB_PATH="$(python3 tools/fetch_ort.py --print-lib-path)"
```

## Quick Start

Open a verified ONNX `f64` model with explicit thread/memory/opset policies,
bind it to `ai.inference.Session`, and inspect separated `MemoryReport` metrics:

```v
module main

import base.errors
import inspect
import ortcpu
import os

fn run(model_path string) ! {
	model := os.read_bytes(model_path)!
	defer { unsafe { model.free() } }
	expected := inspect.sha256_bytes(model)

	mut rt := ortcpu.open(model, expected, ortcpu.RuntimeConfig{
		api_version:     ortcpu.ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
	})!
	defer { rt.destroy() }

	pref := rt.provider_ref()!
	assert pref.loaded_artifact_digest.equal(expected)

	rep := rt.memory_report()
	assert rep.copy_bytes == 0
	assert rep.has_native_arena

	rt.close()!
}

fn main() {
	run('model.onnx') or {
		errors.destroy_error(err)
		exit(1)
	}
}
```

See [`examples/basic/main.v`](examples/basic/main.v) for a self-contained
benchmark measuring cold `open()` latency vs warm `run_owned()` / `run_timed()`
latency alongside exact `[9.0, -2.0]` affine oracle verification and separated
`MemoryReport` output (verified leak-free under `-gc none` with `make lsan`).

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [ORTCPU](docs/modules/ortcpu.md) | `import ortcpu` | Pinned ONNX Runtime C API v32 CPU `f64` bridge, ONNX ModelProto policy inspector, `Runtime` lifecycle, `ai.inference.InferenceProviderRef` adapter, and separated `MemoryReport` accounting |

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical & Concurrency Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`tools/ort-version.json`](tools/ort-version.json), [`vlint.toml`](vlint.toml),
[`tools/drift/cli-version`](tools/drift/cli-version), and
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) (1 contract / 12 cases,
pending owner approval for `v0.1.0`). Install the dependencies listed in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) in `~/.vmodules` or as
sibling checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check-ci # full CI-equivalent gate (pre-approval)
V_C_ERROR_BUG_REPORT_DISABLED=1 make check    # full local gate including drift-gate
make package                                   # reproducible source archive + SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

```sh
make fetch-ort         # download and SHA-256-verify pinned ONNX Runtime into .build/ort/
make verify-abi        # compile-time _Static_assert check of bridge.h vs onnxruntime_c_api.h
make check-imports     # enforce acyclic DAG and strict runtime import allow-list
make check-docs        # version parity, Markdown links, DRIFT counts, Quick Start check
make ext-probe         # external VMODULES consumer build (GC default and -gc none + LSan)
make fmt               # check V formatting
make vet               # reject any v vet diagnostic
make test              # run native unit/law suites + example (GC default)
make test-tools        # run Python tests for fetch_ort.py and make_test_models.py
make lsan              # run suites + example under -gc none + ASan/LSan/UBSan
make tsan              # run unit/law suites under -gc none + GCC ThreadSanitizer
make lint              # run vlint against vlint.toml
make drift-check       # validate .drift/ config, profile, and contract
make drift-gate        # run bridge suite + contract mutants + drift gate
make bridge-provenance # verify SHA-256 digests of vendored tools/drift/bridges/drift_v
```

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests (including Windows MinGW GCC), Linux
ASan/LSan/UBSan checks, Linux TSan checks, `vlint`, and DRIFT schema
validation. The mutation-backed DRIFT gate runs locally and on protected
releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
