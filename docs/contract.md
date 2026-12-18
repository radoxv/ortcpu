# Behaviour Contracts (DRIFT)

`radoxv/ortcpu` declares its executable behaviour contract under `.drift/`:

- **Config:** `.drift/config.toml` (`drift = "0.3"`, `pack = "core@1"`, owner
  `Lukasz Radkiewicz`).
- **Profile:** `.drift/profiles/ortcpu-api@1.toml`.
- **Contract:** `.drift/contracts/ortcpu-core.toml` (`12` active cases covering
  the canonical affine oracle & `LinearModelProvider` parity, `run_owned` Lease
  & `MemoryReport` separation, `run_timed` deadline clamping, digest mismatch,
  `f32` rejection, dynamic-shape rejection, external-data & opset enforcement,
  layout copy-budget accounting, non-finite input/output atomicity, post-run
  deadline late-result discard, quiescent `close()`, and API version / missing
  library fail-closed checks).
- **Bridge test:** `tools/drift/tests/ortcpu_core_drift_test.v` using vendored
  `tools/drift/bridges/drift_v` (`PROVENANCE.sha256` verified).

## Approval Boundary

Only the repository owner may run `drift approve`. Automation validates
`make drift-check`, runs `tools/drift/tests/ortcpu_core_drift_test.v`, verifies
100% mutant kill rate (`62/62` killed, `0` survived), and exports
`drift review --brief` and `drift review --detail guided --as json` packets for
explicit owner review.
