# Governance

- **Owner:** Lukasz Radkiewicz.
- **Error-code allocation:** `272000..273999` reserved in
  `industrial_plan/error_ranges.json` (`272001..272018` currently assigned to
  root module `ortcpu`).
- **Toolchain pins:**
  - V compiler: `.v-version` (`0.5.3`) and `tools/v-commit`.
  - Static policy: `vlint.toml` (schema v2, 74 rules).
  - DRIFT CLI: `tools/drift/cli-version` (`0.16.2`) and verified bridge
    `tools/drift/bridges/drift_v/PROVENANCE.sha256`.
  - Upstream ONNX Runtime: `tools/ort-version.json` (`microsoft/onnxruntime`
    `1.32.0`, `api_version = 32`, Linux x64 and Windows x64 SHA-256 pins).
- **Mandatory human approval:** `.drift/config.toml` and
  `.drift/contracts/ortcpu-core.toml` require explicit owner `drift approve`
  before release tagging. No automated agent may approve contracts, bypass
  sanitizers, weaken test oracles, or push tags without owner authorization.
