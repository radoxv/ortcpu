# Release Checklist

Before tagging a release `vX.Y.Z` of `radoxv/ortcpu`:

1. Confirm version parity across `v.mod`, `ortcpu.v` (`pub const version`),
   `CHANGELOG.md`, and `README.md`.
2. Confirm `tools/ort-version.json` pins exact upstream `microsoft/onnxruntime`
   archive URLs and SHA-256 digests and `make verify-abi` passes against the
   pinned `onnxruntime_c_api.h`.
3. Review `.drift/contracts/ortcpu-core.toml` with
   `drift review .drift/contracts/ortcpu-core.toml --brief` and record explicit
   owner approval with `drift approve`.
4. Run the full verification gate:
   ```sh
   V_C_ERROR_BUG_REPORT_DISABLED=1 make check
   v -os windows -W -gc none -check examples/basic
   ```
5. Build and verify the reproducible source archive:
   ```sh
   make package
   (cd .build/dist && sha256sum --strict -c SHA256SUMS)
   ```
6. Verify `.build/dist/ortcpu-<version>.tar.gz` includes `v.mod`, `*.v`,
   `bridge.h`, `examples/`, `docs/`, `tools/ort-version.json`, and
   `tools/fetch_ort.py`, and contains zero `.drift/` or native binary files.
7. Tag `vX.Y.Z` on `main` after green CI (`ci` + `ort-abi-and-tools`). Pushing
   the tag triggers the ORT-aware `.github/workflows/release.yml` pipeline
   (which verifies passing CI checks on the tagged SHA, provisions SHA-256-
   verified ONNX Runtime v1.32.0, runs the isolated consumer smoke test and
   read-only DRIFT gate, attests SLSA provenance, and creates the release).
