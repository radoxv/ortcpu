SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# Pinned microsoft/onnxruntime v1.32.0 archives are SHA-256 verified by tools/fetch_ort.py
# into gitignored .build/ort/ (never commit native runtime binaries).
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
CC ?= gcc
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
FMT_TARGETS := $(wildcard *.v) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules
TSAN_TESTS := ortcpu_test.v ortcpu_laws_test.v

# ort.c.v contains only constants and C FFI declarations.
COVERAGE_FILES := onnx_proto.v ortcpu.v runtime.v

.PHONY: vmod-shim fetch-ort verify-abi test coverage test-tools fmt vet lsan tsan lint check-imports check-docs ext-probe drift-check drift-gate bridge-provenance check-ci check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/ortcpu'

fetch-ort:
	@python3 tools/fetch_ort.py >/dev/null

verify-abi: fetch-ort
	@inc_dir=$$(python3 tools/fetch_ort.py --print-include-dir); \
	'$(CC)' -std=c11 -Wall -Wextra -Werror -I. -isystem "$$inc_dir" tools/verify_ort_abi.c -ldl -lpthread -o .build/verify_ort_abi; \
	.build/verify_ort_abi

test: vmod-shim fetch-ort
	@ort_lib=$$(python3 tools/fetch_ort.py --print-lib-path); \
	V='$(V)' VMODULES='$(VMODULES_PATH)' ORTCPU_LIB_PATH="$$ort_lib" python3 tools/test.py

coverage: vmod-shim fetch-ort
	rm -rf -- .build/cover
	mkdir -p .build/cover
	@ort_lib=$$(python3 tools/fetch_ort.py --print-lib-path); \
	VMODULES='$(VMODULES_PATH)' ORTCPU_LIB_PATH="$$ort_lib" '$(V)' -coverage .build/cover test $(wildcard *_test.v)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@expected=(); for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file"); expected+=(--expect "$$path"); \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 80 "$${expected[@]}"

test-tools:
	python3 -m unittest -v tools/test_tools.py

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	@out=$$(VMODULES='$(VMODULES_PATH)' '$(V)' vet $(FMT_TARGETS) 2>&1); \
	if [ -n "$$out" ]; then echo "$$out" >&2; exit 1; fi

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim fetch-ort
	@mkdir -p .build/lsan
	@ort_lib=$$(python3 tools/fetch_ort.py --print-lib-path); \
	mapfile -t test_files < <(find . \( -path './tools' -o -path './.build' -o -path './.vendor' -o -path './.drift*' -o -path './.toolchain' \) -prune -o -type f -name '*_test.v' -print | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ORTCPU_LIB_PATH="$$ort_lib" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done; \
	shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ORTCPU_LIB_PATH="$$ort_lib" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Run unit + law test suites (including 5x concurrent open/run/close stress) under GCC TSan (-gc none).
tsan: vmod-shim fetch-ort
	@mkdir -p .build/tsan
	@ort_lib=$$(python3 tools/fetch_ort.py --print-lib-path); \
	for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		out=".build/tsan/$${slug//\//_}"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=thread' -o "$$out" "$$f"; \
		ORTCPU_LIB_PATH="$$ort_lib" TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify an isolated external VMODULES consumer can import ortcpu + ai.inference,
# compile AND execute cleanly under both default GC and -gc none + ASan/LSan/UBSan.
ext-probe: vmod-shim fetch-ort
	@ort_lib=$$(python3 tools/fetch_ort.py --print-lib-path); \
	tmp='$(CURDIR)/.build/ext-probe.'$$$$; mkdir "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	python3 tools/make_test_models.py --out-dir "$$tmp/models" >/dev/null; \
	printf 'module main\nimport ai\nimport ai.inference\nimport ai.models\nimport base.context as bctx\nimport base.errors\nimport base.resources\nimport inspect\nimport ortcpu\nimport os\nimport tensor\nfn probe() ! {\n\tassert ortcpu.version == \x27$(VERSION)\x27\n\tassert ortcpu.ort_api_version == u32(32)\n\tmodel_path := os.getenv(\x27ORTCPU_PROBE_MODEL\x27)\n\tdefer { unsafe { model_path.free() } }\n\tmodel := os.read_bytes(model_path)!\n\tdefer { unsafe { model.free() } }\n\tdig := inspect.sha256_bytes(model)\n\tmut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{\n\t\tapi_version: ortcpu.ort_api_version\n\t\tintra_threads: 1\n\t\tinter_threads: 1\n\t\tmax_model_bytes: 1024 * 1024\n\t\tmax_copy_bytes: 4096\n\t\tlayout_policy: .require_contiguous\n\t\topset_policy: .strict_affine_v1\n\t})!\n\tdefer { rt.destroy() }\n\tshp2 := tensor.shape_1d(2)!\n\tins := [models.TensorSpec{ name: \x27x\x27, shape: shp2, dtype: .f64, order: .row_major, quantization: .fp64 }]\n\touts := [models.TensorSpec{ name: \x27y\x27, shape: shp2, dtype: .f64, order: .row_major, quantization: .fp64 }]\n\tdefer { unsafe { ins.free(); outs.free() } }\n\tman := models.Manifest{\n\t\tmodel_id: \x27probe\x27, version: \x271.0.0\x27, format_version: 1, artifact_digest: dig,\n\t\tartifact_size_bytes: u64(model.len), tokenizer_id: \x27tok\x27, tokenizer_digest: ai.digest_str(\x27tok\x27),\n\t\tquantization: .fp64, license: models.ModelLicense{ spdx_id: \x27MIT\x27, class: .permissive_oss, origin_url: \x27https://example.org/m\x27, commercial_allowed: true, redistribution_allowed: true },\n\t\tinputs: ins, outputs: outs, max_context_tokens: 16,\n\t}\n\tmut pol := models.ModelPolicy{ allowed_licenses: [.permissive_oss], allowed_quantizations: [.fp64], commercial_policy: .require_commercial_allowed, max_artifact_bytes: 1024 * 1024, max_manifest_bytes: 65536, expected_tokenizer_id: \x27tok\x27 }\n\tdefer { unsafe { pol.allowed_licenses.free(); pol.allowed_quantizations.free() } }\n\topts := inference.InferenceOptions{ batch_size: 1, precision: .fp64_strict, fp_mode: .strict, nan_policy: .reject, max_memory_bytes: 65536, timeout_ms: 5000, device: tensor.cpu_device() }\n\tmut sess := inference.new_session(man, model, pol, rt.provider_ref()!, opts)!\n\tdefer { sess.destroy() }\n\tx_data := [4.0, 5.0]\n\tdefer { unsafe { x_data.free() } }\n\tmut xt := tensor.from_slice(x_data, shp2, .row_major)!\n\tdefer { xt.destroy() }\n\tinputs := [inference.bind_view(\x27x\x27, xt.as_view()!)!]\n\tdefer { unsafe { inputs.free() } }\n\tmut budget := resources.new_budget(resources.BudgetOptions{ limits: resources.Limits{ soft: resources.finite_limit(64), hard: resources.finite_limit(64) }, max_active_leases: 4 })!\n\tdefer { budget.destroy() }\n\tmut bg := bctx.background()\n\tmut ctx_box := []bctx.Context{cap: 1}\n\tunsafe { ctx_box.flags.set(.noslices) }\n\tctx_box << bg\n\tdefer { ctx_box[0].destroy(); unsafe { ctx_box.free() } }\n\tmut out := sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget)!\n\tov := out.view()!\n\tassert ov.at_1d(0)! == 9.0 && ov.at_1d(1)! == -2.0\n\tassert out.reserved_bytes() == u64(16)\n\trep := rt.memory_report_with_budget(&budget)\n\tassert rep.lease_bytes == u64(16) && rep.copy_bytes == u64(0) && rep.has_native_arena\n\tout.destroy()\n\trt.close()!\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -o "$$tmp/ext_gc" "$$tmp/ext_probe.v"; \
	ORTCPU_LIB_PATH="$$ort_lib" ORTCPU_PROBE_MODEL="$$tmp/models/affine_f64_1d.onnx" "$$tmp/ext_gc"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$tmp/ext_lsan" "$$tmp/ext_probe.v"; \
	ORTCPU_LIB_PATH="$$ort_lib" ORTCPU_PROBE_MODEL="$$tmp/models/affine_f64_1d.onnx" \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/ext_lsan"

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim bridge-provenance fetch-ort
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	ORTCPU_LIB_PATH="$$(python3 tools/fetch_ort.py --print-lib-path)" VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check-ci: fetch-ort verify-abi check-imports check-docs ext-probe fmt vet test test-tools lsan tsan lint drift-check bridge-provenance

check: check-ci drift-gate

package:
	tools/package.sh ortcpu '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
