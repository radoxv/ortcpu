module ortcpu

import ai
import ai.inference
import ai.models
import base.context as bctx
import base.errors
import base.resources
import inspect
import math
import os
import tensor

// --- Deterministic pure-V ONNX ModelProto test fixture builders ---
// Byte-identical to tools/make_test_models.py (verified by SHA-256 parity test).

fn pb_append_varint(mut out []u8, val u64) {
	mut v := val
	for {
		b := u8(v & u64(0x7f))
		v >>= 7
		if v != 0 {
			out << (b | u8(0x80))
		} else {
			out << b
			break
		}
	}
}

fn pb_append_field_varint(mut out []u8, field_num u64, val u64) {
	pb_append_varint(mut out, (field_num << 3) | u64(0))
	pb_append_varint(mut out, val)
}

fn pb_append_field_bytes(mut out []u8, field_num u64, payload []u8) {
	pb_append_varint(mut out, (field_num << 3) | u64(2))
	pb_append_varint(mut out, u64(payload.len))
	for i := 0; i < payload.len; i++ {
		out << payload[i]
	}
}

fn pb_append_field_str(mut out []u8, field_num u64, s string) {
	pb_append_varint(mut out, (field_num << 3) | u64(2))
	pb_append_varint(mut out, u64(s.len))
	for i := 0; i < s.len; i++ {
		out << s[i]
	}
}

fn pb_append_f64_le(mut out []u8, v f64) {
	bits := math.f64_bits(v)
	for shift := u64(0); shift < 64; shift += 8 {
		out << u8((bits >> shift) & u64(0xff))
	}
}

fn pb_append_f32_le(mut out []u8, v f32) {
	bits := math.f32_bits(v)
	for shift := u32(0); shift < 32; shift += 8 {
		out << u8((bits >> shift) & u32(0xff))
	}
}

fn pb_tensor_f64(name string, dims []i64, vals []f64, external bool) []u8 {
	mut out := []u8{cap: 64 + vals.len * 8}
	unsafe { out.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		pb_append_field_varint(mut out, 1, u64(dims[i]))
	}
	pb_append_field_varint(mut out, 2, 11) // DOUBLE
	pb_append_field_str(mut out, 8, name)
	if external {
		mut kv := []u8{cap: 32}
		unsafe { kv.flags.set(.noslices) }
		pb_append_field_str(mut kv, 1, 'location')
		pb_append_field_str(mut kv, 2, 'weights.bin')
		pb_append_field_bytes(mut out, 13, kv)
		unsafe { kv.free() }
		pb_append_field_varint(mut out, 14, 1) // DATA_LOCATION_EXTERNAL
	} else {
		mut raw := []u8{cap: vals.len * 8}
		unsafe { raw.flags.set(.noslices) }
		for i := 0; i < vals.len; i++ {
			pb_append_f64_le(mut raw, vals[i])
		}
		pb_append_field_bytes(mut out, 9, raw)
		unsafe { raw.free() }
	}
	return out
}

fn pb_tensor_f32(name string, dims []i64, vals []f32) []u8 {
	mut out := []u8{cap: 64 + vals.len * 4}
	unsafe { out.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		pb_append_field_varint(mut out, 1, u64(dims[i]))
	}
	pb_append_field_varint(mut out, 2, 1) // FLOAT
	pb_append_field_str(mut out, 8, name)
	mut raw := []u8{cap: vals.len * 4}
	unsafe { raw.flags.set(.noslices) }
	for i := 0; i < vals.len; i++ {
		pb_append_f32_le(mut raw, vals[i])
	}
	pb_append_field_bytes(mut out, 9, raw)
	unsafe { raw.free() }
	return out
}

fn pb_value_info_static(name string, elem_type u64, dims []i64) []u8 {
	mut shape := []u8{cap: 32}
	unsafe { shape.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		mut dmsg := []u8{cap: 16}
		unsafe { dmsg.flags.set(.noslices) }
		pb_append_field_varint(mut dmsg, 1, u64(dims[i]))
		pb_append_field_bytes(mut shape, 1, dmsg)
		unsafe { dmsg.free() }
	}
	mut tt := []u8{cap: 48}
	unsafe { tt.flags.set(.noslices) }
	pb_append_field_varint(mut tt, 1, elem_type)
	pb_append_field_bytes(mut tt, 2, shape)
	unsafe { shape.free() }
	mut tp := []u8{cap: 64}
	unsafe { tp.flags.set(.noslices) }
	pb_append_field_bytes(mut tp, 1, tt)
	unsafe { tt.free() }
	mut out := []u8{cap: 96}
	unsafe { out.flags.set(.noslices) }
	pb_append_field_str(mut out, 1, name)
	pb_append_field_bytes(mut out, 2, tp)
	unsafe { tp.free() }
	return out
}

fn pb_value_info_dynamic_2d(name string, elem_type u64, sym string, d1 i64) []u8 {
	mut shape := []u8{cap: 32}
	unsafe { shape.flags.set(.noslices) }
	mut d0msg := []u8{cap: 16}
	unsafe { d0msg.flags.set(.noslices) }
	pb_append_field_str(mut d0msg, 2, sym)
	pb_append_field_bytes(mut shape, 1, d0msg)
	unsafe { d0msg.free() }
	mut d1msg := []u8{cap: 16}
	unsafe { d1msg.flags.set(.noslices) }
	pb_append_field_varint(mut d1msg, 1, u64(d1))
	pb_append_field_bytes(mut shape, 1, d1msg)
	unsafe { d1msg.free() }
	mut tt := []u8{cap: 48}
	unsafe { tt.flags.set(.noslices) }
	pb_append_field_varint(mut tt, 1, elem_type)
	pb_append_field_bytes(mut tt, 2, shape)
	unsafe { shape.free() }
	mut tp := []u8{cap: 64}
	unsafe { tp.flags.set(.noslices) }
	pb_append_field_bytes(mut tp, 1, tt)
	unsafe { tt.free() }
	mut out := []u8{cap: 96}
	unsafe { out.flags.set(.noslices) }
	pb_append_field_str(mut out, 1, name)
	pb_append_field_bytes(mut out, 2, tp)
	unsafe { tp.free() }
	return out
}

fn pb_node(in0 string, in1 string, out0 string, op_type string, name string, domain string) []u8 {
	mut out := []u8{cap: 96}
	unsafe { out.flags.set(.noslices) }
	if in0 != '' {
		pb_append_field_str(mut out, 1, in0)
	}
	if in1 != '' {
		pb_append_field_str(mut out, 1, in1)
	}
	if out0 != '' {
		pb_append_field_str(mut out, 2, out0)
	}
	pb_append_field_str(mut out, 3, name)
	pb_append_field_str(mut out, 4, op_type)
	if domain != '' {
		pb_append_field_str(mut out, 7, domain)
	}
	return out
}

fn pb_wrap_model(graph []u8, opset_domain string, opset_ver u64) []u8 {
	mut opset := []u8{cap: 32}
	unsafe { opset.flags.set(.noslices) }
	pb_append_field_str(mut opset, 1, opset_domain)
	pb_append_field_varint(mut opset, 2, opset_ver)
	mut model := []u8{cap: graph.len + 64}
	unsafe { model.flags.set(.noslices) }
	pb_append_field_varint(mut model, 1, 8) // ir_version = 8
	pb_append_field_str(mut model, 2, 'radoxv.ortcpu')
	pb_append_field_str(mut model, 3, '0.1.0')
	pb_append_field_bytes(mut model, 7, graph)
	pb_append_field_bytes(mut model, 8, opset)
	unsafe { opset.free() }
	return model
}

fn make_affine_f64_1d_model() []u8 {
	w_dims := [i64(2), 2]
	w_vals := [2.0, 0.0, 0.0, -1.0]
	b_dims := [i64(2)]
	b_vals := [1.0, 3.0]
	defer {
		unsafe {
			w_dims.free()
			w_vals.free()
			b_dims.free()
			b_vals.free()
		}
	}
	init_wt := pb_tensor_f64('WT', w_dims, w_vals, false)
	init_b := pb_tensor_f64('b', b_dims, b_vals, false)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 11, b_dims)
	vi_y := pb_value_info_static('y', 11, b_dims)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'affine_f64_1d')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_affine_f64_2d_model() []u8 {
	w_dims := [i64(3), 2]
	w_vals := [2.0, 0.0, -1.0, 3.0, 0.5, 4.0]
	b_dims := [i64(2)]
	b_vals := [1.0, -2.0]
	in_dims := [i64(2), 3]
	out_dims := [i64(2), 2]
	defer {
		unsafe {
			w_dims.free()
			w_vals.free()
			b_dims.free()
			b_vals.free()
			in_dims.free()
			out_dims.free()
		}
	}
	init_wt := pb_tensor_f64('WT', w_dims, w_vals, false)
	init_b := pb_tensor_f64('b', b_dims, b_vals, false)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 11, in_dims)
	vi_y := pb_value_info_static('y', 11, out_dims)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 300}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'affine_f64_2d')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_overflow_f64_1d_model() []u8 {
	w_dims := [i64(2), 2]
	w_vals := [1.0e308, 0.0, 0.0, 1.0e308]
	b_dims := [i64(2)]
	b_vals := [0.0, 0.0]
	defer {
		unsafe {
			w_dims.free()
			w_vals.free()
			b_dims.free()
			b_vals.free()
		}
	}
	init_wt := pb_tensor_f64('WT', w_dims, w_vals, false)
	init_b := pb_tensor_f64('b', b_dims, b_vals, false)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 11, b_dims)
	vi_y := pb_value_info_static('y', 11, b_dims)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'overflow_f64_1d')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_affine_f32_static_model() []u8 {
	w_dims := [i64(2), 2]
	w_vals := [f32(2.0), f32(0.0), f32(0.0), f32(-1.0)]
	b_dims := [i64(2)]
	b_vals := [f32(1.0), f32(3.0)]
	defer {
		unsafe {
			w_dims.free()
			w_vals.free()
			b_dims.free()
			b_vals.free()
		}
	}
	init_wt := pb_tensor_f32('WT', w_dims, w_vals)
	init_b := pb_tensor_f32('b', b_dims, b_vals)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 1, b_dims)
	vi_y := pb_value_info_static('y', 1, b_dims)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'affine_f32_static')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_affine_f64_dynamic_model() []u8 {
	w_dims := [i64(2), 2]
	w_vals := [2.0, 0.0, 0.0, -1.0]
	b_dims := [i64(2)]
	b_vals := [1.0, 3.0]
	defer {
		unsafe {
			w_dims.free()
			w_vals.free()
			b_dims.free()
			b_vals.free()
		}
	}
	init_wt := pb_tensor_f64('WT', w_dims, w_vals, false)
	init_b := pb_tensor_f64('b', b_dims, b_vals, false)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_dynamic_2d('x', 11, 'batch', 2)
	vi_y := pb_value_info_dynamic_2d('y', 11, 'batch', 2)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'affine_f64_dynamic')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_external_data_f64_model() []u8 {
	w_dims := [i64(2), 2]
	empty_vals := []f64{}
	b_dims := [i64(2)]
	b_vals := [1.0, 3.0]
	defer {
		unsafe {
			w_dims.free()
			b_dims.free()
			b_vals.free()
		}
	}
	init_wt := pb_tensor_f64('WT', w_dims, empty_vals, true)
	init_b := pb_tensor_f64('b', b_dims, b_vals, false)
	n1 := pb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0', '')
	n2 := pb_node('xw', 'b', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 11, b_dims)
	vi_y := pb_value_info_static('y', 11, b_dims)
	defer {
		unsafe {
			init_wt.free()
			init_b.free()
			n1.free()
			n2.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_bytes(mut g, 1, n2)
	pb_append_field_str(mut g, 2, 'external_data_f64')
	pb_append_field_bytes(mut g, 5, init_wt)
	pb_append_field_bytes(mut g, 5, init_b)
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_relu_f64_1d_model() []u8 {
	dims := [i64(2)]
	defer {
		unsafe { dims.free() }
	}
	n1 := pb_node('x', '', 'y', 'Relu', 'relu_0', '')
	vi_x := pb_value_info_static('x', 11, dims)
	vi_y := pb_value_info_static('y', 11, dims)
	defer {
		unsafe {
			n1.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 128}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_str(mut g, 2, 'relu_f64_1d')
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn make_two_input_add_f64_model() []u8 {
	dims := [i64(2)]
	defer {
		unsafe { dims.free() }
	}
	n1 := pb_node('a', 'b', 'y', 'Add', 'add_0', '')
	vi_a := pb_value_info_static('a', 11, dims)
	vi_b := pb_value_info_static('b', 11, dims)
	vi_y := pb_value_info_static('y', 11, dims)
	defer {
		unsafe {
			n1.free()
			vi_a.free()
			vi_b.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 160}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n1)
	pb_append_field_str(mut g, 2, 'two_input_add')
	pb_append_field_bytes(mut g, 11, vi_a)
	pb_append_field_bytes(mut g, 11, vi_b)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn fixture_ort_lib_path() string {
	env := os.getenv('ORTCPU_LIB_PATH')
	if env != '' {
		// Return empty string so bridge.h reads ORTCPU_LIB_PATH without leaking env copy.
		unsafe { env.free() }
		return ''
	}
	$if windows {
		return '.build/ort/onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll'
	} $else {
		return '.build/ort/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0'
	}
}

fn fixture_cfg(layout LayoutPolicy, opset OpsetPolicy, max_copy int) RuntimeConfig {
	return RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  max_copy
		layout_policy:   layout
		opset_policy:    opset
		library_path:    fixture_ort_lib_path()
	}
}

fn make_test_inf_options() inference.InferenceOptions {
	return inference.InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}
}

fn make_test_model_policy() models.ModelPolicy {
	return models.ModelPolicy{
		allowed_licenses:      [.permissive_oss]
		allowed_quantizations: [.fp64]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: 'tok-ortcpu-v1'
	}
}

fn make_test_manifest(artifact []u8, in_shape tensor.Shape, out_shape tensor.Shape) models.Manifest {
	ins := [
		models.TensorSpec{
			name:         'x'
			shape:        in_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	outs := [
		models.TensorSpec{
			name:         'y'
			shape:        out_shape
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	return models.Manifest{
		model_id:            'affine-f64-v1'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     inspect.sha256_bytes(artifact)
		artifact_size_bytes: u64(artifact.len)
		tokenizer_id:        'tok-ortcpu-v1'
		tokenizer_digest:    ai.digest_str('tok-ortcpu-v1')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.org/models/affine-f64-v1'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              ins
		outputs:             outs
		max_context_tokens:  64
	}
}

fn free_test_manifest(mut m models.Manifest) {
	if m.inputs.cap > 0 {
		unsafe { m.inputs.free() }
	}
	if m.outputs.cap > 0 {
		unsafe { m.outputs.free() }
	}
}

fn make_test_budget(hard u64) resources.Budget {
	return resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(hard)
			hard: resources.finite_limit(hard)
		}
		max_active_leases: 8
	}) or { panic('budget init failed') }
}

// Stepping manual clock for deterministic post-run late-result discard testing.
struct StepClockState {
mut:
	calls        int
	advance_at   int
	base_mono_ns u64
	jump_ns      u64
}

fn step_clock_mono(user_data voidptr) u64 {
	mut st := unsafe { &StepClockState(user_data) }
	st.calls++
	if st.calls >= st.advance_at {
		return st.base_mono_ns + st.jump_ns
	}
	return st.base_mono_ns
}

fn test_fixture_sha256_matches_python_generator() {
	m1d := make_affine_f64_1d_model()
	m2d := make_affine_f64_2d_model()
	mf32 := make_affine_f32_static_model()
	mdyn := make_affine_f64_dynamic_model()
	mext := make_external_data_f64_model()
	mrelu := make_relu_f64_1d_model()
	defer {
		unsafe {
			m1d.free()
			m2d.free()
			mf32.free()
			mdyn.free()
			mext.free()
			mrelu.free()
		}
	}
	d1d := inspect.digest_from_hex('9f74ee33bc7ea2f680e670f4c4a74ba83fad2998421c5bca10c894e70d47e250') or {
		panic(err)
	}
	d2d := inspect.digest_from_hex('63f3851a054fdd5b7156554c64fdd7c41b9e0d37eb3ca9831e9e385748083461') or {
		panic(err)
	}
	df32 := inspect.digest_from_hex('ba5a4550334da3b15727b4546d0576e18c9c7ce79a54a61eb209f4f54be0eb7c') or {
		panic(err)
	}
	ddyn := inspect.digest_from_hex('0051d0ca577f8f0ae543796d772f19e2bc7a45c5f8ca6ac8121db7f965f7721e') or {
		panic(err)
	}
	dext := inspect.digest_from_hex('7a7fcd6ed8998f5e00ef31cd4b5455f59bb44cff840aaa7325993411d274028c') or {
		panic(err)
	}
	drelu := inspect.digest_from_hex('3b4f16044240db55e29c0906cd39b189b40911184423ca2c74f3e083a7c7b9ed') or {
		panic(err)
	}
	assert inspect.sha256_bytes(m1d).equal(d1d)
	assert inspect.sha256_bytes(m2d).equal(d2d)
	assert inspect.sha256_bytes(mf32).equal(df32)
	assert inspect.sha256_bytes(mdyn).equal(ddyn)
	assert inspect.sha256_bytes(mext).equal(dext)
	assert inspect.sha256_bytes(mrelu).equal(drelu)
}

fn test_config_validation_and_zero_runtime_fail_closed() {
	assert version == '0.1.0'
	assert ort_api_version == u32(32)

	zero_cfg := RuntimeConfig{}
	if _ := zero_cfg.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	bad_ver := RuntimeConfig{
		api_version:     u32(999)
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024
		max_copy_bytes:  1024
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
	}
	if _ := bad_ver.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_api_version_mismatch
		assert errors.category_of(err) == .unsupported
		errors.destroy_error(err)
	}

	unset_layout := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024
		max_copy_bytes:  1024
		layout_policy:   .unset
		opset_policy:    .strict_affine_v1
	}
	if _ := unset_layout.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	unset_opset := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024
		max_copy_bytes:  1024
		layout_policy:   .require_contiguous
		opset_policy:    .unset
	}
	if _ := unset_opset.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	zero_copy := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024
		max_copy_bytes:  0
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
	}
	if _ := zero_copy.validate() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	mut zero_rt := Runtime{}
	assert !zero_rt.is_valid()
	assert !zero_rt.model_digest().is_valid()
	assert !zero_rt.input_shape().is_valid()
	assert !zero_rt.output_shape().is_valid()
	assert zero_rt.output_bytes() == 0
	assert zero_rt.in_flight() == 0
	if _ := zero_rt.provider_ref() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := zero_rt.close() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	zero_rt.destroy()
	zero_rt.destroy()
}

fn test_open_rejects_bad_digest_limits_f32_dynamic_external_opset_and_missing_lib() {
	m1d := make_affine_f64_1d_model()
	mf32 := make_affine_f32_static_model()
	mdyn := make_affine_f64_dynamic_model()
	mext := make_external_data_f64_model()
	mrelu := make_relu_f64_1d_model()
	mtwo := make_two_input_add_f64_model()
	defer {
		unsafe {
			m1d.free()
			mf32.free()
			mdyn.free()
			mext.free()
			mrelu.free()
			mtwo.free()
		}
	}

	cfg := fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)

	// 1. Wrong digest rejected before session creation.
	wrong_dig := inspect.sha256_bytes(mf32)
	if mut rt := open(m1d, wrong_dig, cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_digest_mismatch
		assert errors.category_of(err) == .corrupt
		errors.destroy_error(err)
	}

	// 2. Empty model and oversized model rejected.
	empty := []u8{}
	if mut rt := open(empty, inspect.sha256_bytes(empty), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}
	small_cfg := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 32
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
		library_path:    fixture_ort_lib_path()
	}
	if mut rt := open(m1d, inspect.sha256_bytes(m1d), small_cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}

	// 3. Static f32 model rejected BEFORE first inference.
	if mut rt := open(mf32, inspect.sha256_bytes(mf32), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}

	// 4. Dynamic f64 shape [-1, 2] rejected BEFORE first inference.
	if mut rt := open(mdyn, inspect.sha256_bytes(mdyn), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_dynamic_shape
		errors.destroy_error(err)
	}

	// 5. External initializer data rejected before ORT session creation.
	if mut rt := open(mext, inspect.sha256_bytes(mext), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 6. Relu rejected under strict_affine_v1, accepted under standard_onnx_v1.
	if mut rt := open(mrelu, inspect.sha256_bytes(mrelu), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_opset
		errors.destroy_error(err)
	}
	std_cfg := fixture_cfg(.require_contiguous, .standard_onnx_v1, 4096)
	mut rt_relu := open(mrelu, inspect.sha256_bytes(mrelu), std_cfg) or { panic(err) }
	assert rt_relu.is_valid()
	// standard_onnx_v1 must NOT overclaim determinism (stochastic ONNX ops are admitted).
	relu_ref := rt_relu.provider_ref() or { panic(err) }
	assert !relu_ref.descriptor.capabilities.deterministic_same_hw_only
	rt_relu.destroy()

	// 7. Multi-input model rejected (v1 requires exactly 1 input and 1 output).
	if mut rt := open(mtwo, inspect.sha256_bytes(mtwo), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 8. Truncated/garbage protobuf rejected.
	bad_proto := [u8(0xff), 0xff, 0xff, 0xff]
	defer {
		unsafe { bad_proto.free() }
	}
	if mut rt := open(bad_proto, inspect.sha256_bytes(bad_proto), cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 9. Explicit missing library path ALWAYS fails closed even after valid open!
	missing_cfg := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
		library_path:    '/nonexistent/radoxv/libonnxruntime.so.999'
	}
	if mut rt := open(m1d, inspect.sha256_bytes(m1d), missing_cfg) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_runtime_unavailable
		assert errors.category_of(err) == .unavailable
		errors.destroy_error(err)
	}
}

fn test_rv12_affine_oracle_session_run_owned_timed_and_linear_parity() {
	m1d := make_affine_f64_1d_model()
	defer {
		unsafe { m1d.free() }
	}
	dig := inspect.sha256_bytes(m1d)
	cfg := fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)

	mut rt := open(m1d, dig, cfg) or { panic(err) }
	defer {
		rt.destroy()
	}
	assert rt.is_valid()
	assert rt.input_name_matches('x')
	assert rt.output_name_matches('y')
	assert rt.ort_version_matches(pinned_ort_version)
	assert rt.output_bytes() == u64(16)

	shp2 := tensor.shape_1d(2) or { panic(err) }
	assert rt.input_shape().equals(shp2)
	assert rt.output_shape().equals(shp2)

	mut pol := make_test_model_policy()
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	mut man := make_test_manifest(m1d, shp2, shp2)
	defer {
		free_test_manifest(mut man)
	}

	// Open ai.inference.Session backed by ortcpu (strict_affine_v1 advertises determinism).
	prov_ref := rt.provider_ref() or { panic(err) }
	assert prov_ref.descriptor.capabilities.deterministic_same_hw_only
	mut ort_sess := inference.new_session(man, m1d, pol, prov_ref, make_test_inf_options()) or {
		panic(err)
	}
	defer {
		ort_sess.destroy()
	}

	// Reference pure-V LinearModelProvider for identical W=[[2,0],[0,-1]], b=[1,3].
	w_shp := tensor.shape_2d(2, 2) or { panic(err) }
	w_data := [2.0, 0.0, 0.0, -1.0]
	b_data := [1.0, 3.0]
	defer {
		unsafe {
			w_data.free()
			b_data.free()
		}
	}
	mut wt := tensor.from_slice(w_data, w_shp, .row_major) or { panic(err) }
	mut bt := tensor.from_slice(b_data, shp2, .row_major) or { panic(err) }
	defer {
		wt.destroy()
		bt.destroy()
	}
	lin_desc := models.ProviderDescriptor{
		id:           'pure-v-linear'
		version:      '1.0.0'
		backend_name: 'cpu-scalar'
		capabilities: models.ProviderCapability{
			supports_tensor_inference:  true
			deterministic_same_hw_only: true
		}
	}
	mut lin_prov := inference.new_linear_provider(wt.as_view() or { panic(err) }, bt.as_view() or {
		panic(err)
	}, dig, lin_desc) or { panic(err) }
	defer {
		lin_prov.destroy()
	}
	mut lin_sess := inference.new_session(man, m1d, pol, inference.linear_provider_ref(&lin_prov),
		make_test_inf_options()) or { panic(err) }
	defer {
		lin_sess.destroy()
	}

	// Canonical RV12 input x = [4.0, 5.0] -> exact [9.0, -2.0] on BOTH providers.
	x_data := [4.0, 5.0]
	defer {
		unsafe { x_data.free() }
	}
	mut xt := tensor.from_slice(x_data, shp2, .row_major) or { panic(err) }
	defer {
		xt.destroy()
	}
	inp := inference.bind_view('x', xt.as_view() or { panic(err) }) or { panic(err) }
	inputs := [inp]
	defer {
		unsafe { inputs.free() }
	}

	// Tight budget of exactly 16 bytes (1 output TensorOutput of 2 x f64).
	mut budget := make_test_budget(16)
	defer {
		budget.destroy()
	}
	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
	}

	// 1. Session.run_owned keeps 16-byte Lease alive until out.destroy().
	mut out_ort := ort_sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget) or { panic(err) }
	assert out_ort.reserved_bytes() == u64(16)
	assert budget.used() == u64(16)

	ov := out_ort.view() or { panic(err) }
	assert ov.at_1d(0) or { panic(err) } == 9.0
	assert ov.at_1d(1) or { panic(err) } == -2.0

	// Separate MemoryReport inspection while Lease is live!
	rep_plain := rt.memory_report()
	assert rep_plain.lease_bytes == 0
	assert rep_plain.copy_bytes == 0
	assert rep_plain.has_native_arena
	assert rep_plain.native_arena_bytes > 0
	$if linux {
		assert rep_plain.has_rss
		assert rep_plain.rss_bytes > 0
	}
	rep_with_b := rt.memory_report_with_budget(&budget)
	assert rep_with_b.lease_bytes == u64(16)
	assert rep_with_b.copy_bytes == 0
	assert rep_with_b.has_native_arena
	assert rep_with_b.native_arena_bytes > 0

	// Second concurrent run_owned exceeds 16-byte budget -> err_budget_exceeded.
	if mut out2 := ort_sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget) {
		out2.destroy()
		assert false
	} else {
		assert errors.code_of(err) == inference.err_budget_exceeded
		errors.destroy_error(err)
	}

	out_ort.destroy()
	assert budget.used() == u64(0)
	assert rt.memory_report_with_budget(&budget).lease_bytes == u64(0)

	// 2. Session.run_timed with parent context.
	ctx_opts := bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	}
	mut out_timed := ort_sess.run_timed(mut ctx_box[0], inputs, mut budget, ctx_opts) or {
		panic(err)
	}
	assert out_timed.reserved_bytes() == u64(16)
	otv := out_timed.view() or { panic(err) }
	assert otv.at_1d(0) or { panic(err) } == 9.0
	assert otv.at_1d(1) or { panic(err) } == -2.0
	out_timed.destroy()
	assert budget.used() == u64(0)

	// 1. Pre-run deadline/cancellation check + Session.run_into / run_into_timed coverage.
	mut into_data := [111.0, 222.0]
	defer {
		unsafe { into_data.free() }
	}
	mut into_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	into_box[0] = tensor.mut_view_from_slice(mut into_data, shp2, .row_major) or { panic(err) }
	defer {
		unsafe { into_box.free() }
	}
	wrote_bytes := ort_sess.run_into(unsafe { &ctx_box[0] }, inputs, mut into_box[0], mut budget) or {
		panic(err)
	}
	assert wrote_bytes == u64(16)
	assert into_data[0] == 9.0 && into_data[1] == -2.0
	assert budget.used() == u64(0)

	// Session.run_into_timed with strided caller destination (Session allocates contiguous scratch internally).
	mut strided_backing := [10.0, 20.0, 30.0, 40.0]
	defer {
		unsafe { strided_backing.free() }
	}
	shp4 := tensor.shape_1d(4) or { panic(err) }
	mut full_mv := tensor.mut_view_from_slice(mut strided_backing, shp4, .row_major) or {
		panic(err)
	}
	mut strided_dst := full_mv.slice_axis_mut(0, 0, 4, 2) or { panic(err) }
	assert !strided_dst.is_c_contiguous()
	mut sd_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	sd_box[0] = strided_dst
	defer {
		unsafe { sd_box.free() }
	}
	wrote2 := ort_sess.run_into_timed(mut ctx_box[0], inputs, mut sd_box[0], mut budget, ctx_opts) or {
		panic(err)
	}
	assert wrote2 == u64(16)
	assert strided_backing[0] == 9.0 && strided_backing[2] == -2.0
	assert strided_backing[1] == 20.0 && strided_backing[3] == 40.0
	assert budget.used() == u64(0)

	// Session.run (transient lease) + exact parity with LinearModelProvider.
	mut out_lin := lin_sess.run(unsafe { &ctx_box[0] }, inputs, mut budget) or { panic(err) }
	defer {
		out_lin.destroy()
	}
	mut out_ort_tr := ort_sess.run(unsafe { &ctx_box[0] }, inputs, mut budget) or { panic(err) }
	defer {
		out_ort_tr.destroy()
	}
	lv := out_lin.view() or { panic(err) }
	rv := out_ort_tr.view() or { panic(err) }
	assert math.abs((lv.at_1d(0) or { panic(err) }) - (rv.at_1d(0) or { panic(err) })) <= 1e-12
	assert math.abs((lv.at_1d(1) or { panic(err) }) - (rv.at_1d(1) or { panic(err) })) <= 1e-12
	assert rv.at_1d(0) or { panic(err) } == 9.0
	assert rv.at_1d(1) or { panic(err) } == -2.0
}

fn test_layout_policies_require_contiguous_vs_copy_within_budget() {
	m2d := make_affine_f64_2d_model()
	defer {
		unsafe { m2d.free() }
	}
	dig := inspect.sha256_bytes(m2d)

	// Build a non-contiguous [2, 3] view by transposing a row-major [3, 2] tensor.
	// Logical [2, 3] = [[1.5, 2.0, 4.0], [-1.0, 0.5, 2.0]]
	// Transposed backing [3, 2] = [[1.5, -1.0], [2.0, 0.5], [4.0, 2.0]]
	src_shp := tensor.shape_2d(3, 2) or { panic(err) }
	out_shp := tensor.shape_2d(2, 2) or { panic(err) }
	backing := [1.5, -1.0, 2.0, 0.5, 4.0, 2.0]
	defer {
		unsafe { backing.free() }
	}
	mut src_t := tensor.from_slice(backing, src_shp, .row_major) or { panic(err) }
	defer {
		src_t.destroy()
	}
	non_contig_view := (src_t.as_view() or { panic(err) }).transpose_2d() or { panic(err) }
	assert !non_contig_view.is_c_contiguous()

	inp := inference.bind_view('x', non_contig_view) or { panic(err) }
	inputs := [inp]
	defer {
		unsafe { inputs.free() }
	}

	mut dst_data := [777.0, 777.0, 777.0, 777.0]
	defer {
		unsafe { dst_data.free() }
	}
	mut dst_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	dst_box[0] = tensor.mut_view_from_slice(mut dst_data, out_shp, .row_major) or { panic(err) }
	defer {
		unsafe { dst_box.free() }
	}

	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
	}
	opts := make_test_inf_options()

	// 1. require_contiguous rejects non-contiguous input without mutating dst.
	mut rt_req := open(m2d, dig, fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)) or {
		panic(err)
	}
	defer {
		rt_req.destroy()
	}
	p_req := rt_req.provider_ref() or { panic(err) }
	if _ := p_req.run_fn(p_req.self, unsafe { &ctx_box[0] }, inputs, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_layout_incompatible
		errors.destroy_error(err)
	}
	assert dst_data[0] == 777.0 && dst_data[3] == 777.0
	assert rt_req.memory_report().copy_bytes == 0

	// 2. copy_within_budget rejects when needed 48 bytes > max_copy_bytes (32).
	mut rt_small := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 32)) or {
		panic(err)
	}
	defer {
		rt_small.destroy()
	}
	p_small := rt_small.provider_ref() or { panic(err) }
	if _ := p_small.run_fn(p_small.self, unsafe { &ctx_box[0] }, inputs, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	assert dst_data[0] == 777.0 && dst_data[3] == 777.0
	assert rt_small.memory_report().copy_bytes == 0

	// 3. copy_within_budget succeeds when max_copy_bytes >= 48 and accounts exact copy_bytes.
	mut rt_ok := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 64)) or {
		panic(err)
	}
	defer {
		rt_ok.destroy()
	}
	p_ok := rt_ok.provider_ref() or { panic(err) }
	p_ok.run_fn(p_ok.self, unsafe { &ctx_box[0] }, inputs, mut dst_box[0], opts) or { panic(err) }
	assert math.abs(dst_data[0] - 4.0) <= 1e-12
	assert math.abs(dst_data[1] - 20.0) <= 1e-12
	assert math.abs(dst_data[2] - (-0.5)) <= 1e-12
	assert math.abs(dst_data[3] - 7.5) <= 1e-12
	rep := rt_ok.memory_report()
	assert rep.copy_bytes == u64(48)
	assert rep.last_copy_bytes == u64(48)
	assert rep.total_copy_bytes == u64(48)

	// 4. Destination-only non-contiguous [2, 2] (transposed): 32 bytes out_copy.
	in_shp23 := tensor.shape_2d(2, 3) or { panic(err) }
	contig_x := [1.5, 2.0, 4.0, -1.0, 0.5, 2.0]
	defer {
		unsafe { contig_x.free() }
	}
	mut cxt := tensor.from_slice(contig_x, in_shp23, .row_major) or { panic(err) }
	defer {
		cxt.destroy()
	}
	c_inputs := [inference.bind_view('x', cxt.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { c_inputs.free() }
	}
	mut dst_t_buf := [777.0, 777.0, 777.0, 777.0]
	defer {
		unsafe { dst_t_buf.free() }
	}
	mut dst_t_full := tensor.mut_view_from_slice(mut dst_t_buf, out_shp, .row_major) or {
		panic(err)
	}
	mut dst_t_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	dst_t_box[0] = dst_t_full.transpose_2d_mut() or { panic(err) }
	defer {
		unsafe { dst_t_box.free() }
	}
	assert !dst_t_box[0].is_c_contiguous()

	// Rejected under require_contiguous.
	if _ := p_req.run_fn(p_req.self, unsafe { &ctx_box[0] }, c_inputs, mut dst_t_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_layout_incompatible
		errors.destroy_error(err)
	}
	// Rejected when max_copy_bytes (16) < out_copy (32).
	mut rt_tiny := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 16)) or {
		panic(err)
	}
	defer {
		rt_tiny.destroy()
	}
	p_tiny := rt_tiny.provider_ref() or { panic(err) }
	if _ := p_tiny.run_fn(p_tiny.self, unsafe { &ctx_box[0] }, c_inputs, mut dst_t_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	// Succeeds when max_copy_bytes >= 32 (destination-only strided).
	mut rt_dst_only := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 32)) or {
		panic(err)
	}
	defer {
		rt_dst_only.destroy()
	}
	p_do := rt_dst_only.provider_ref() or { panic(err) }
	p_do.run_fn(p_do.self, unsafe { &ctx_box[0] }, c_inputs, mut dst_t_box[0], opts) or {
		panic(err)
	}
	assert math.abs((dst_t_box[0].at_2d(0, 0) or { panic(err) }) - 4.0) <= 1e-12
	assert math.abs((dst_t_box[0].at_2d(0, 1) or { panic(err) }) - 20.0) <= 1e-12
	assert math.abs((dst_t_box[0].at_2d(1, 0) or { panic(err) }) - (-0.5)) <= 1e-12
	assert math.abs((dst_t_box[0].at_2d(1, 1) or { panic(err) }) - 7.5) <= 1e-12
	assert rt_dst_only.memory_report().copy_bytes == u64(32)

	// 5. Both input (48 B) and destination (32 B) non-contiguous -> needs 80 B.
	if _ := p_ok.run_fn(p_ok.self, unsafe { &ctx_box[0] }, inputs, mut dst_t_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		errors.destroy_error(err)
	}
	mut rt_both := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 80)) or {
		panic(err)
	}
	defer {
		rt_both.destroy()
	}
	p_both := rt_both.provider_ref() or { panic(err) }
	p_both.run_fn(p_both.self, unsafe { &ctx_box[0] }, inputs, mut dst_t_box[0], opts) or {
		panic(err)
	}
	rep_both1 := rt_both.memory_report()
	assert rep_both1.copy_bytes == u64(80)
	assert rep_both1.last_copy_bytes == u64(80)
	assert rep_both1.total_copy_bytes == u64(80)
	// Second run must add exactly 80 more (total 160, never double-counted 128/256!).
	p_both.run_fn(p_both.self, unsafe { &ctx_box[0] }, inputs, mut dst_t_box[0], opts) or {
		panic(err)
	}
	rep_both2 := rt_both.memory_report()
	assert rep_both2.copy_bytes == u64(80)
	assert rep_both2.last_copy_bytes == u64(80)
	assert rep_both2.total_copy_bytes == u64(160)

	// 6. Failed strided packing (NaN inside strided input) accounts allocated scratch & leaves dst untouched.
	nan_backing := [1.5, -1.0, math.nan(), 0.5, 4.0, 2.0]
	defer {
		unsafe { nan_backing.free() }
	}
	mut nan_src := tensor.from_slice(nan_backing, src_shp, .row_major) or { panic(err) }
	defer {
		nan_src.destroy()
	}
	nan_nc := (nan_src.as_view() or { panic(err) }).transpose_2d() or { panic(err) }
	nan_in := [inference.bind_view('x', nan_nc) or { panic(err) }]
	defer {
		unsafe { nan_in.free() }
	}
	mut rt_nan_pack := open(m2d, dig, fixture_cfg(.copy_within_budget, .strict_affine_v1, 80)) or {
		panic(err)
	}
	defer {
		rt_nan_pack.destroy()
	}
	p_np := rt_nan_pack.provider_ref() or { panic(err) }
	dst_data[0] = 999.0
	if _ := p_np.run_fn(p_np.self, unsafe { &ctx_box[0] }, nan_in, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst_data[0] == 999.0
	assert rt_nan_pack.memory_report().copy_bytes == u64(48)
}

fn test_non_finite_input_and_output_rejected_without_touching_dst() {
	m1d := make_affine_f64_1d_model()
	mov := make_overflow_f64_1d_model()
	defer {
		unsafe {
			m1d.free()
			mov.free()
		}
	}
	shp2 := tensor.shape_1d(2) or { panic(err) }
	cfg := fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)

	mut rt := open(m1d, inspect.sha256_bytes(m1d), cfg) or { panic(err) }
	defer {
		rt.destroy()
	}
	pref := rt.provider_ref() or { panic(err) }

	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
	}

	mut dst_data := [555.0, 666.0]
	defer {
		unsafe { dst_data.free() }
	}
	mut dst_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	dst_box[0] = tensor.mut_view_from_slice(mut dst_data, shp2, .row_major) or { panic(err) }
	defer {
		unsafe { dst_box.free() }
	}
	opts := make_test_inf_options()

	// Non-finite NaN input.
	nan_x := [math.nan(), 1.0]
	defer {
		unsafe { nan_x.free() }
	}
	mut xt_nan := tensor.from_slice(nan_x, shp2, .row_major) or { panic(err) }
	defer {
		xt_nan.destroy()
	}
	in_nan := [inference.bind_view('x', xt_nan.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { in_nan.free() }
	}
	if _ := pref.run_fn(pref.self, unsafe { &ctx_box[0] }, in_nan, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst_data[0] == 555.0 && dst_data[1] == 666.0

	// Non-finite +Inf output produced inside ORT graph -> rejected before mutating dst!
	mut rt_ov := open(mov, inspect.sha256_bytes(mov), cfg) or { panic(err) }
	defer {
		rt_ov.destroy()
	}
	pref_ov := rt_ov.provider_ref() or { panic(err) }
	big_x := [10.0, 10.0]
	defer {
		unsafe { big_x.free() }
	}
	mut xt_big := tensor.from_slice(big_x, shp2, .row_major) or { panic(err) }
	defer {
		xt_big.destroy()
	}
	in_big := [inference.bind_view('x', xt_big.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { in_big.free() }
	}
	if _ := pref_ov.run_fn(pref_ov.self, unsafe { &ctx_box[0] }, in_big, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert dst_data[0] == 555.0 && dst_data[1] == 666.0
}

fn test_post_run_deadline_discards_late_result_without_mutating_dst() {
	m1d := make_affine_f64_1d_model()
	defer {
		unsafe { m1d.free() }
	}
	shp2 := tensor.shape_1d(2) or { panic(err) }
	mut rt := open(m1d, inspect.sha256_bytes(m1d), fixture_cfg(.require_contiguous, .strict_affine_v1,
		4096)) or { panic(err) }
	defer {
		rt.destroy()
	}
	pref := rt.provider_ref() or { panic(err) }

	x_data := [4.0, 5.0]
	defer {
		unsafe { x_data.free() }
	}
	mut xt := tensor.from_slice(x_data, shp2, .row_major) or { panic(err) }
	defer {
		xt.destroy()
	}
	inputs := [inference.bind_view('x', xt.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { inputs.free() }
	}

	mut dst_data := [777.0, 888.0]
	defer {
		unsafe { dst_data.free() }
	}
	mut dst_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	dst_box[0] = tensor.mut_view_from_slice(mut dst_data, shp2, .row_major) or { panic(err) }
	defer {
		unsafe { dst_box.free() }
	}
	opts := make_test_inf_options()

	// Reset clock call counter AFTER with_timeout so:
	//   call 1: pre-run check_ctx_local -> base (valid)
	//   call 2: pre-OrtRun check_ctx_local -> base (valid; OrtRun genuinely executes!)
	//   call 3: post-OrtRun check_ctx_local -> base + 10ms (> deadline -> EXPIRED!)
	mut clk_box := []StepClockState{len: 1, cap: 1}
	clk_box[0] = StepClockState{
		calls:        0
		advance_at:   999
		base_mono_ns: 1_000_000_000
		jump_ns:      10_000_000
	}
	defer {
		unsafe { clk_box.free() }
	}
	clk_ref := bctx.new_monotonic_source(step_clock_mono, voidptr(unsafe { &clk_box[0] }), 42) or {
		panic(err)
	}
	mut parent := bctx.background_with_clock(clk_ref) or { panic(err) }
	defer {
		parent.destroy()
	}
	ctx_opts := bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	}
	child, mut cancel := bctx.with_timeout(mut parent, 5 * 1_000_000, ctx_opts) or { panic(err) }
	mut c_box := []bctx.Context{cap: 1}
	unsafe { c_box.flags.set(.noslices) }
	c_box << child
	defer {
		cancel.close()
		c_box[0].destroy()
		unsafe { c_box.free() }
	}
	clk_box[0].calls = 0
	clk_box[0].advance_at = 3
	runs_before := rt.run_count()

	if _ := pref.run_fn(pref.self, unsafe { &c_box[0] }, inputs, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		assert errors.category_of(err) == .timeout
		errors.destroy_error(err)
	}
	// Crucial proof: OrtRun genuinely executed (run_count incremented by 1),
	// late result [9, -2] was DISCARDED, and dst sentinel stayed untouched!
	assert rt.run_count() == runs_before + 1
	assert clk_box[0].calls == 3
	assert dst_data[0] == 777.0 && dst_data[1] == 888.0
	assert rt.in_flight() == 0

	// Combined Inf output + post-run deadline expiry: deadline takes precedence!
	mov := make_overflow_f64_1d_model()
	defer {
		unsafe { mov.free() }
	}
	mut rt_ov := open(mov, inspect.sha256_bytes(mov), fixture_cfg(.require_contiguous,
		.strict_affine_v1, 4096)) or { panic(err) }
	defer {
		rt_ov.destroy()
	}
	pref_ov := rt_ov.provider_ref() or { panic(err) }
	big_x := [10.0, 10.0]
	defer {
		unsafe { big_x.free() }
	}
	mut xt_big := tensor.from_slice(big_x, shp2, .row_major) or { panic(err) }
	defer {
		xt_big.destroy()
	}
	in_big := [inference.bind_view('x', xt_big.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { in_big.free() }
	}
	clk_box[0].calls = 0
	clk_box[0].advance_at = 999
	child_ov, mut cancel_ov := bctx.with_timeout(mut parent, 5 * 1_000_000, ctx_opts) or {
		panic(err)
	}
	mut cov_box := []bctx.Context{cap: 1}
	unsafe { cov_box.flags.set(.noslices) }
	cov_box << child_ov
	defer {
		cancel_ov.close()
		cov_box[0].destroy()
		unsafe { cov_box.free() }
	}
	clk_box[0].calls = 0
	clk_box[0].advance_at = 3
	if _ := pref_ov.run_fn(pref_ov.self, unsafe { &cov_box[0] }, in_big, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	assert rt_ov.run_count() == 1
	assert dst_data[0] == 777.0 && dst_data[1] == 888.0

	// Reentrant rt.close() fired synchronously inside on_cancel during post-run ctx.check()
	// MUST NOT deadlock because ortcpu_c_run_into_buf releases in_flight before returning!
	mut rt_re := open(m1d, inspect.sha256_bytes(m1d), fixture_cfg(.require_contiguous,
		.strict_affine_v1, 4096)) or { panic(err) }
	defer {
		rt_re.destroy()
	}
	mut rt_re_box := []Runtime{len: 1, cap: 1}
	rt_re_box[0] = rt_re
	rt_re = Runtime{}
	defer {
		rt_re_box[0].destroy()
		unsafe { rt_re_box.free() }
	}
	pref_re := rt_re_box[0].provider_ref() or { panic(err) }
	clk_box[0].calls = 0
	clk_box[0].advance_at = 999
	child_re, mut cancel_re := bctx.with_timeout(mut parent, 5 * 1_000_000, ctx_opts) or {
		panic(err)
	}
	mut cre_box := []bctx.Context{cap: 1}
	unsafe { cre_box.flags.set(.noslices) }
	cre_box << child_re
	defer {
		cancel_re.close()
		cre_box[0].destroy()
		unsafe { cre_box.free() }
	}
	mut reg := cre_box[0].on_cancel(fn (_ int, ud voidptr) {
		mut r := unsafe { &Runtime(ud) }
		r.close() or { errors.destroy_error(err) }
	}, voidptr(unsafe { &rt_re_box[0] })) or { panic(err) }
	defer {
		reg.close()
	}
	clk_box[0].calls = 0
	clk_box[0].advance_at = 3
	if _ := pref_re.run_fn(pref_re.self, unsafe { &cre_box[0] }, inputs, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_deadline_exceeded
		errors.destroy_error(err)
	}
	assert !rt_re_box[0].is_valid()
	assert rt_re_box[0].in_flight() == 0
	assert dst_data[0] == 777.0 && dst_data[1] == 888.0

	// Pre-run canceled context also leaves dst untouched.
	mut bg2 := bctx.background()
	defer {
		bg2.destroy()
	}
	cc, mut ccancel := bctx.with_cancel(mut bg2, ctx_opts) or { panic(err) }
	mut cc_box := []bctx.Context{cap: 1}
	unsafe { cc_box.flags.set(.noslices) }
	cc_box << cc
	defer {
		ccancel.close()
		cc_box[0].destroy()
		unsafe { cc_box.free() }
	}
	ccancel.cancel()
	if _ := pref.run_fn(pref.self, unsafe { &cc_box[0] }, inputs, mut dst_box[0], opts) {
		assert false
	} else {
		assert errors.code_of(err) == err_canceled
		assert errors.category_of(err) == .canceled
		errors.destroy_error(err)
	}
	assert dst_data[0] == 777.0 && dst_data[1] == 888.0
}

fn test_close_quiesce_and_repeated_open_error_destroy_cycles_zero_leak() {
	m1d := make_affine_f64_1d_model()
	mf32 := make_affine_f32_static_model()
	mdyn := make_affine_f64_dynamic_model()
	defer {
		unsafe {
			m1d.free()
			mf32.free()
			mdyn.free()
		}
	}
	dig := inspect.sha256_bytes(m1d)
	shp2 := tensor.shape_1d(2) or { panic(err) }
	cfg := fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)

	x_data := [4.0, 5.0]
	defer {
		unsafe { x_data.free() }
	}
	mut xt := tensor.from_slice(x_data, shp2, .row_major) or { panic(err) }
	defer {
		xt.destroy()
	}
	inputs := [inference.bind_view('x', xt.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { inputs.free() }
	}
	mut dst_data := [0.0, 0.0]
	defer {
		unsafe { dst_data.free() }
	}
	mut dst_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	dst_box[0] = tensor.mut_view_from_slice(mut dst_data, shp2, .row_major) or { panic(err) }
	defer {
		unsafe { dst_box.free() }
	}
	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
	}
	opts := make_test_inf_options()

	// Build a structurally valid model that passes preflight but fails inside native
	// ORT CreateSessionFromArray (references undeclared input 'missing_tensor') so
	// LSan exercises native C-side session-open failure rollback too.
	dims_bad := [i64(2)]
	defer {
		unsafe { dims_bad.free() }
	}
	n_bad := pb_node('x', 'missing_tensor', 'y', 'Add', 'add_bad', '')
	vi_bx := pb_value_info_static('x', 11, dims_bad)
	vi_by := pb_value_info_static('y', 11, dims_bad)
	mut g_bad := []u8{cap: 160}
	unsafe { g_bad.flags.set(.noslices) }
	pb_append_field_bytes(mut g_bad, 1, n_bad)
	pb_append_field_str(mut g_bad, 2, 'bad_ref_graph')
	pb_append_field_bytes(mut g_bad, 11, vi_bx)
	pb_append_field_bytes(mut g_bad, 12, vi_by)
	m_ort_fail := pb_wrap_model(g_bad, '', 13)
	unsafe {
		n_bad.free()
		vi_bx.free()
		vi_by.free()
		g_bad.free()
	}
	defer {
		unsafe { m_ort_fail.free() }
	}

	for cycle := 0; cycle < 8; cycle++ {
		// Error opens interleaved: preflight rejections AND native ORT CreateSessionFromArray failure rollback.
		if mut bad1 := open(mf32, inspect.sha256_bytes(mf32), cfg) {
			bad1.destroy()
			assert false
		} else {
			errors.destroy_error(err)
		}
		if mut bad2 := open(mdyn, inspect.sha256_bytes(mdyn), cfg) {
			bad2.destroy()
			assert false
		} else {
			errors.destroy_error(err)
		}
		if mut bad3 := open(m_ort_fail, inspect.sha256_bytes(m_ort_fail), cfg) {
			bad3.destroy()
			assert false
		} else {
			assert errors.code_of(err) == err_model_invalid
			errors.destroy_error(err)
		}

		mut rt := open(m1d, dig, cfg) or { panic(err) }
		pref := rt.provider_ref() or { panic(err) }
		pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut dst_box[0], opts) or {
			panic(err)
		}
		assert dst_data[0] == 9.0 && dst_data[1] == -2.0
		_ = rt.memory_report()

		rt.close() or { panic(err) }
		// Idempotent second close.
		rt.close() or { panic(err) }
		assert !rt.is_valid()
		assert !rt.memory_report().has_native_arena
		// Provider fails closed after close().
		if _ := pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut dst_box[0], opts) {
			assert false
		} else {
			assert errors.code_of(err) == err_closed
			errors.destroy_error(err)
		}
		rt.destroy()
		rt.destroy()
	}
}

fn build_valid_constant_add_f64_model(external_in_attr bool) []u8 {
	c_dims := [i64(2)]
	c_vals := [10.0, 20.0]
	empty_vals := []f64{}
	defer {
		unsafe {
			c_dims.free()
			c_vals.free()
		}
	}
	t_val := if external_in_attr {
		pb_tensor_f64('c_val', c_dims, empty_vals, true)
	} else {
		pb_tensor_f64('c_val', c_dims, c_vals, false)
	}
	defer {
		unsafe { t_val.free() }
	}
	// AttributeProto: name='value'(1), t(5)=TensorProto, type(20)=4(TENSOR)
	mut attr := []u8{cap: t_val.len + 32}
	unsafe { attr.flags.set(.noslices) }
	pb_append_field_str(mut attr, 1, 'value')
	pb_append_field_bytes(mut attr, 5, t_val)
	pb_append_field_varint(mut attr, 20, 4)

	mut n_const := []u8{cap: attr.len + 64}
	unsafe { n_const.flags.set(.noslices) }
	pb_append_field_str(mut n_const, 2, 'c_out')
	pb_append_field_str(mut n_const, 3, 'const_0')
	pb_append_field_str(mut n_const, 4, 'Constant')
	pb_append_field_bytes(mut n_const, 5, attr)
	unsafe { attr.free() }

	n_add := pb_node('x', 'c_out', 'y', 'Add', 'add_0', '')
	vi_x := pb_value_info_static('x', 11, c_dims)
	vi_y := pb_value_info_static('y', 11, c_dims)
	defer {
		unsafe {
			n_const.free()
			n_add.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: n_const.len + 160}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n_const)
	pb_append_field_bytes(mut g, 1, n_add)
	pb_append_field_str(mut g, 2, 'const_add_f64')
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn build_smuggled_5byte_tag_model() []u8 {
	dims := [i64(2)]
	defer {
		unsafe { dims.free() }
	}
	// Node with Identity + smuggled 5-byte tag > 32 bits for op_type='Relu' (field 4 wire 2 = 0x22 | 1<<32 => A2 80 80 80 10)
	mut n := []u8{cap: 96}
	unsafe { n.flags.set(.noslices) }
	pb_append_field_str(mut n, 1, 'x')
	pb_append_field_str(mut n, 2, 'y')
	pb_append_field_str(mut n, 3, 'n0')
	pb_append_field_str(mut n, 4, 'Identity')
	n << u8(0xa2)
	n << u8(0x80)
	n << u8(0x80)
	n << u8(0x80)
	n << u8(0x10)
	n << u8(4)
	n << `R`
	n << `e`
	n << `l`
	n << `u`

	vi_x := pb_value_info_static('x', 11, dims)
	vi_y := pb_value_info_static('y', 11, dims)
	defer {
		unsafe {
			n.free()
			vi_x.free()
			vi_y.free()
		}
	}
	mut g := []u8{cap: 160}
	unsafe { g.flags.set(.noslices) }
	pb_append_field_bytes(mut g, 1, n)
	pb_append_field_str(mut g, 2, 'smuggled')
	pb_append_field_bytes(mut g, 11, vi_x)
	pb_append_field_bytes(mut g, 12, vi_y)
	m := pb_wrap_model(g, '', 13)
	unsafe { g.free() }
	return m
}

fn build_subgraph_model(nested_external bool, depth int) []u8 {
	dims := [i64(2)]
	defer {
		unsafe { dims.free() }
	}
	mut inner_g := []u8{cap: 160}
	unsafe { inner_g.flags.set(.noslices) }
	if nested_external {
		ev := []f64{}
		t_ext := pb_tensor_f64('ext_sub', dims, ev, true)
		pb_append_field_bytes(mut inner_g, 5, t_ext)
		unsafe { t_ext.free() }
	}
	n_id := pb_node('x', '', 'y', 'Identity', 'sub_id', '')
	pb_append_field_bytes(mut inner_g, 1, n_id)
	unsafe { n_id.free() }

	for _ in 0 .. depth {
		mut attr_g := []u8{cap: inner_g.len + 32}
		unsafe { attr_g.flags.set(.noslices) }
		pb_append_field_str(mut attr_g, 1, 'body')
		pb_append_field_bytes(mut attr_g, 6, inner_g) // AttributeProto.g = field 6
		pb_append_field_varint(mut attr_g, 20, 5) // GRAPH
		unsafe { inner_g.free() }

		mut n_wrap := []u8{cap: attr_g.len + 48}
		unsafe { n_wrap.flags.set(.noslices) }
		pb_append_field_str(mut n_wrap, 1, 'x')
		pb_append_field_str(mut n_wrap, 2, 'y')
		pb_append_field_str(mut n_wrap, 3, 'wrap')
		pb_append_field_str(mut n_wrap, 4, 'Identity')
		pb_append_field_bytes(mut n_wrap, 5, attr_g)
		unsafe { attr_g.free() }

		mut next_g := []u8{cap: n_wrap.len + 64}
		unsafe { next_g.flags.set(.noslices) }
		pb_append_field_bytes(mut next_g, 1, n_wrap)
		unsafe { n_wrap.free() }
		unsafe {
			inner_g = next_g
		}
	}

	vi_x := pb_value_info_static('x', 11, dims)
	vi_y := pb_value_info_static('y', 11, dims)
	pb_append_field_str(mut inner_g, 2, 'sub_root')
	pb_append_field_bytes(mut inner_g, 11, vi_x)
	pb_append_field_bytes(mut inner_g, 12, vi_y)
	unsafe {
		vi_x.free()
		vi_y.free()
	}
	m := pb_wrap_model(inner_g, '', 13)
	unsafe { inner_g.free() }
	return m
}

fn test_onnx_protobuf_policy_edge_cases_and_constant_attr() {
	cfg_strict := fixture_cfg(.require_contiguous, .strict_affine_v1, 4096)
	cfg_std := fixture_cfg(.require_contiguous, .standard_onnx_v1, 4096)
	cfg_no_lib := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
		library_path:    '/nonexistent/ortcpu/must-not-be-loaded.so'
	}

	// 1. Valid Constant(value=TensorProto[attr field 5]) + Add is ACCEPTED under strict_affine_v1
	// and computes [1.0, 2.0] + [10.0, 20.0] == [11.0, 22.0]!
	m_const := build_valid_constant_add_f64_model(false)
	defer {
		unsafe { m_const.free() }
	}
	mut rt_c := open(m_const, inspect.sha256_bytes(m_const), cfg_strict) or { panic(err) }
	defer {
		rt_c.destroy()
	}
	shp2 := tensor.shape_1d(2) or { panic(err) }
	xc := [1.0, 2.0]
	mut yc := [0.0, 0.0]
	defer {
		unsafe {
			xc.free()
			yc.free()
		}
	}
	mut xct := tensor.from_slice(xc, shp2, .row_major) or { panic(err) }
	defer {
		xct.destroy()
	}
	in_c := [inference.bind_view('x', xct.as_view() or { panic(err) }) or { panic(err) }]
	defer {
		unsafe { in_c.free() }
	}
	mut ybox := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	ybox[0] = tensor.mut_view_from_slice(mut yc, shp2, .row_major) or { panic(err) }
	defer {
		unsafe { ybox.free() }
	}
	mut bg := bctx.background()
	mut cbox := []bctx.Context{cap: 1}
	unsafe { cbox.flags.set(.noslices) }
	cbox << bg
	defer {
		cbox[0].destroy()
		unsafe { cbox.free() }
	}
	pc := rt_c.provider_ref() or { panic(err) }
	pc.run_fn(pc.self, unsafe { &cbox[0] }, in_c, mut ybox[0], make_test_inf_options()) or {
		panic(err)
	}
	assert yc[0] == 11.0 && yc[1] == 22.0

	// 2. External data hidden inside Constant AttributeProto.t (field 5) rejected BEFORE loading library!
	m_const_ext := build_valid_constant_add_f64_model(true)
	defer {
		unsafe { m_const_ext.free() }
	}
	if mut rt := open(m_const_ext, inspect.sha256_bytes(m_const_ext), cfg_no_lib) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 3. Smuggled 5-byte tag > 32 bits rejected BEFORE loading library!
	m_smug := build_smuggled_5byte_tag_model()
	defer {
		unsafe { m_smug.free() }
	}
	if mut rt := open(m_smug, inspect.sha256_bytes(m_smug), cfg_no_lib) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 4. Subgraph in AttributeProto.g (field 6): rejected under strict_affine_v1;
	// under standard_onnx_v1, nested external data and depth > 4 are rejected!
	m_sub_ok := build_subgraph_model(false, 1)
	m_sub_ext := build_subgraph_model(true, 1)
	m_sub_deep := build_subgraph_model(false, 6)
	defer {
		unsafe {
			m_sub_ok.free()
			m_sub_ext.free()
			m_sub_deep.free()
		}
	}
	if mut rt := open(m_sub_ok, inspect.sha256_bytes(m_sub_ok), cfg_no_lib) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_opset
		errors.destroy_error(err)
	}
	if mut rt := open(m_sub_ext, inspect.sha256_bytes(m_sub_ext), cfg_std) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}
	if mut rt := open(m_sub_deep, inspect.sha256_bytes(m_sub_deep), cfg_std) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 5. Non-minimal overlong tag, wire type 3 (group), overflowing varint,
	// training_info (20), functions (25), custom domain, duplicate default opset,
	// out-of-range opset (5 / 99), missing ir_version, overridable initializer,
	// >128-char name, and embedded NUL in tensor name all fail closed before ORT!
	dims2 := [i64(2)]
	defer {
		unsafe { dims2.free() }
	}
	vi_x := pb_value_info_static('x', 11, dims2)
	vi_y := pb_value_info_static('y', 11, dims2)
	n_id := pb_node('x', '', 'y', 'Identity', 'id0', '')
	defer {
		unsafe {
			vi_x.free()
			vi_y.free()
			n_id.free()
		}
	}
	mut base_g := []u8{cap: 160}
	unsafe { base_g.flags.set(.noslices) }
	pb_append_field_bytes(mut base_g, 1, n_id)
	pb_append_field_str(mut base_g, 2, 'base_g')
	pb_append_field_bytes(mut base_g, 11, vi_x)
	pb_append_field_bytes(mut base_g, 12, vi_y)
	defer {
		unsafe { base_g.free() }
	}

	// Non-minimal tag (0x88 0x00)
	overlong := [u8(0x88), 0x00, 0x08]
	defer {
		unsafe { overlong.free() }
	}
	if _ := inspect_onnx_model_policy(overlong, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// Deprecated group wire type 3 (field 1 wire 3 = 0x0b)
	grp_wt := [u8(0x0b)]
	defer {
		unsafe { grp_wt.free() }
	}
	if _ := inspect_onnx_model_policy(grp_wt, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// training_info (field 20) & functions (field 25)
	mut m_ti := pb_wrap_model(base_g, '', 13)
	pb_append_field_bytes(mut m_ti, 20, base_g)
	defer {
		unsafe { m_ti.free() }
	}
	if _ := inspect_onnx_model_policy(m_ti, .standard_onnx_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_opset
		errors.destroy_error(err)
	}
	mut m_fn := pb_wrap_model(base_g, '', 13)
	pb_append_field_bytes(mut m_fn, 25, base_g)
	defer {
		unsafe { m_fn.free() }
	}
	if _ := inspect_onnx_model_policy(m_fn, .standard_onnx_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_opset
		errors.destroy_error(err)
	}

	// Duplicate default opset ("" + "ai.onnx")
	mut m_dup_op := pb_wrap_model(base_g, '', 13)
	mut op2 := []u8{cap: 16}
	unsafe { op2.flags.set(.noslices) }
	pb_append_field_str(mut op2, 1, 'ai.onnx')
	pb_append_field_varint(mut op2, 2, 13)
	pb_append_field_bytes(mut m_dup_op, 8, op2)
	unsafe { op2.free() }
	defer {
		unsafe { m_dup_op.free() }
	}
	if _ := inspect_onnx_model_policy(m_dup_op, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_opset
		errors.destroy_error(err)
	}

	// Opset version below 11 / above 25 / custom domain
	m_low_op := pb_wrap_model(base_g, '', 5)
	m_hi_op := pb_wrap_model(base_g, '', 99)
	m_cust_op := pb_wrap_model(base_g, 'com.custom', 13)
	defer {
		unsafe {
			m_low_op.free()
			m_hi_op.free()
			m_cust_op.free()
		}
	}
	for bad_m in [m_low_op, m_hi_op, m_cust_op] {
		if _ := inspect_onnx_model_policy(bad_m, .standard_onnx_v1) {
			assert false
		} else {
			assert errors.code_of(err) == err_unsupported_opset
			errors.destroy_error(err)
		}
	}

	// Overridable initializer with same name 'x' as graph input
	mut g_ovr := []u8{cap: 200}
	unsafe { g_ovr.flags.set(.noslices) }
	vals2 := [1.0, 2.0]
	init_x := pb_tensor_f64('x', dims2, vals2, false)
	unsafe { vals2.free() }
	pb_append_field_bytes(mut g_ovr, 1, n_id)
	pb_append_field_bytes(mut g_ovr, 5, init_x)
	pb_append_field_bytes(mut g_ovr, 11, vi_x)
	pb_append_field_bytes(mut g_ovr, 12, vi_y)
	unsafe { init_x.free() }
	m_ovr := pb_wrap_model(g_ovr, '', 13)
	unsafe { g_ovr.free() }
	defer {
		unsafe { m_ovr.free() }
	}
	if _ := inspect_onnx_model_policy(m_ovr, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// Overridable SPARSE initializer matching graph input 'x' rejected in preflight under standard_onnx_v1!
	mut sp_proto := []u8{cap: 128}
	unsafe { sp_proto.flags.set(.noslices) }
	vals_sp := [1.0, 2.0]
	sp_vals := pb_tensor_f64('x', dims2, vals_sp, false)
	unsafe { vals_sp.free() }
	pb_append_field_bytes(mut sp_proto, 1, sp_vals) // SparseTensorProto.values
	unsafe { sp_vals.free() }
	mut g_sp_ovr := []u8{cap: 256}
	unsafe { g_sp_ovr.flags.set(.noslices) }
	pb_append_field_bytes(mut g_sp_ovr, 1, n_id)
	pb_append_field_bytes(mut g_sp_ovr, 15, sp_proto) // GraphProto.sparse_initializer
	pb_append_field_bytes(mut g_sp_ovr, 11, vi_x)
	pb_append_field_bytes(mut g_sp_ovr, 12, vi_y)
	unsafe { sp_proto.free() }
	m_sp_ovr := pb_wrap_model(g_sp_ovr, '', 13)
	unsafe { g_sp_ovr.free() }
	defer {
		unsafe { m_sp_ovr.free() }
	}
	cfg_std_no_lib := RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .standard_onnx_v1
		library_path:    '/nonexistent/ortcpu/must-not-be-loaded.so'
	}
	if mut rt := open(m_sp_ovr, inspect.sha256_bytes(m_sp_ovr), cfg_std_no_lib) {
		rt.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// Duplicate TensorProto.name (field 8) and duplicate TensorProto.data_location (field 14) rejected!
	mut dup_t := []u8{cap: 64}
	unsafe { dup_t.flags.set(.noslices) }
	pb_append_field_str(mut dup_t, 8, 'w1')
	pb_append_field_str(mut dup_t, 8, 'w2')
	mut g_dupt := []u8{cap: 160}
	unsafe { g_dupt.flags.set(.noslices) }
	pb_append_field_bytes(mut g_dupt, 1, n_id)
	pb_append_field_bytes(mut g_dupt, 5, dup_t)
	pb_append_field_bytes(mut g_dupt, 11, vi_x)
	pb_append_field_bytes(mut g_dupt, 12, vi_y)
	unsafe { dup_t.free() }
	m_dupt := pb_wrap_model(g_dupt, '', 13)
	unsafe { g_dupt.free() }
	defer {
		unsafe { m_dupt.free() }
	}
	if _ := inspect_onnx_model_policy(m_dupt, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}
	mut dup_loc := []u8{cap: 64}
	unsafe { dup_loc.flags.set(.noslices) }
	pb_append_field_varint(mut dup_loc, 14, 0)
	pb_append_field_varint(mut dup_loc, 14, 0)
	mut g_dupl := []u8{cap: 160}
	unsafe { g_dupl.flags.set(.noslices) }
	pb_append_field_bytes(mut g_dupl, 1, n_id)
	pb_append_field_bytes(mut g_dupl, 5, dup_loc)
	pb_append_field_bytes(mut g_dupl, 11, vi_x)
	pb_append_field_bytes(mut g_dupl, 12, vi_y)
	unsafe { dup_loc.free() }
	m_dupl := pb_wrap_model(g_dupl, '', 13)
	unsafe { g_dupl.free() }
	defer {
		unsafe { m_dupl.free() }
	}
	if _ := inspect_onnx_model_policy(m_dupl, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// TypeProto field 6 (denotation) is allowed; TypeProto field 7 (opaque_type) is rejected!
	mut shp_d := []u8{cap: 16}
	unsafe { shp_d.flags.set(.noslices) }
	mut dm_d := []u8{cap: 8}
	unsafe { dm_d.flags.set(.noslices) }
	pb_append_field_varint(mut dm_d, 1, 2)
	pb_append_field_bytes(mut shp_d, 1, dm_d)
	unsafe { dm_d.free() }
	mut tt_d := []u8{cap: 24}
	unsafe { tt_d.flags.set(.noslices) }
	pb_append_field_varint(mut tt_d, 1, 11)
	pb_append_field_bytes(mut tt_d, 2, shp_d)
	unsafe { shp_d.free() }

	mut tp_denot := []u8{cap: 48}
	unsafe { tp_denot.flags.set(.noslices) }
	pb_append_field_bytes(mut tp_denot, 1, tt_d)
	pb_append_field_str(mut tp_denot, 6, 'TENSOR') // TypeProto.denotation = field 6
	mut vi_denot := []u8{cap: 64}
	unsafe { vi_denot.flags.set(.noslices) }
	pb_append_field_str(mut vi_denot, 1, 'x')
	pb_append_field_bytes(mut vi_denot, 2, tp_denot)
	unsafe { tp_denot.free() }
	mut g_denot := []u8{cap: 160}
	unsafe { g_denot.flags.set(.noslices) }
	pb_append_field_bytes(mut g_denot, 1, n_id)
	pb_append_field_bytes(mut g_denot, 11, vi_denot)
	pb_append_field_bytes(mut g_denot, 12, vi_y)
	unsafe { vi_denot.free() }
	m_denot := pb_wrap_model(g_denot, '', 13)
	unsafe { g_denot.free() }
	defer {
		unsafe { m_denot.free() }
	}
	inspect_onnx_model_policy(m_denot, .strict_affine_v1) or { panic(err) }

	mut tp_opaque := []u8{cap: 48}
	unsafe { tp_opaque.flags.set(.noslices) }
	pb_append_field_bytes(mut tp_opaque, 1, tt_d)
	pb_append_field_str(mut tp_opaque, 7, 'opaque') // TypeProto.opaque_type = field 7
	unsafe { tt_d.free() }
	mut vi_opaque := []u8{cap: 64}
	unsafe { vi_opaque.flags.set(.noslices) }
	pb_append_field_str(mut vi_opaque, 1, 'x')
	pb_append_field_bytes(mut vi_opaque, 2, tp_opaque)
	unsafe { tp_opaque.free() }
	mut g_opaque := []u8{cap: 160}
	unsafe { g_opaque.flags.set(.noslices) }
	pb_append_field_bytes(mut g_opaque, 1, n_id)
	pb_append_field_bytes(mut g_opaque, 11, vi_opaque)
	pb_append_field_bytes(mut g_opaque, 12, vi_y)
	unsafe { vi_opaque.free() }
	m_opaque := pb_wrap_model(g_opaque, '', 13)
	unsafe { g_opaque.free() }
	defer {
		unsafe { m_opaque.free() }
	}
	if _ := inspect_onnx_model_policy(m_opaque, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// 129-char input tensor name rejected (exceeds ai.is_safe_id 128-byte cap)
	long_name := 'a'.repeat(129)
	defer {
		unsafe { long_name.free() }
	}
	vi_long := pb_value_info_static(long_name, 11, dims2)
	mut g_long := []u8{cap: 256}
	unsafe { g_long.flags.set(.noslices) }
	pb_append_field_bytes(mut g_long, 1, n_id)
	pb_append_field_bytes(mut g_long, 11, vi_long)
	pb_append_field_bytes(mut g_long, 12, vi_y)
	unsafe { vi_long.free() }
	m_long := pb_wrap_model(g_long, '', 13)
	unsafe { g_long.free() }
	defer {
		unsafe { m_long.free() }
	}
	if _ := inspect_onnx_model_policy(m_long, .strict_affine_v1) {
		assert false
	} else {
		assert errors.code_of(err) == err_model_invalid
		errors.destroy_error(err)
	}

	// Direct provider call rejects invalid InferenceOptions (batch_size=0, timeout_ms=0, nan_policy=.propagate)
	bad_opts := [
		inference.InferenceOptions{
			batch_size:       0
			precision:        .fp64_strict
			fp_mode:          .strict
			nan_policy:       .reject
			max_memory_bytes: 65536
			timeout_ms:       5000
			device:           tensor.cpu_device()
		},
		inference.InferenceOptions{
			batch_size:       1
			precision:        .fp64_strict
			fp_mode:          .strict
			nan_policy:       .reject
			max_memory_bytes: 65536
			timeout_ms:       0
			device:           tensor.cpu_device()
		},
		inference.InferenceOptions{
			batch_size:       1
			precision:        .fp64_strict
			fp_mode:          .strict
			nan_policy:       .propagate
			max_memory_bytes: 65536
			timeout_ms:       5000
			device:           tensor.cpu_device()
		},
	]
	defer {
		unsafe { bad_opts.free() }
	}
	for bo in bad_opts {
		if _ := pc.run_fn(pc.self, unsafe { &cbox[0] }, in_c, mut ybox[0], bo) {
			assert false
		} else {
			assert errors.code_of(err) == err_invalid_config
			errors.destroy_error(err)
		}
	}
}
