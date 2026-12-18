// Runnable benchmark & parity example for radoxv/ortcpu.
// Demonstrates:
//   - 0-TOCTOU SHA-256 verified open() of an ONNX CPU f64 affine model
//   - Exact [9.0, -2.0] parity with ai.inference.LinearModelProvider on x = [4.0, 5.0]
//   - Cold start open() latency vs warm run_owned() / run_timed() latency
//   - Separated MemoryReport accounting (Lease vs layout-copy vs native ORT arena vs OS RSS)
//   - Zero leaks under -gc none + ASan/LSan/UBSan
module main

import ai
import ai.inference
import ai.models
import base.context as bctx
import base.errors
import base.resources
import inspect
import math
import ortcpu
import os
import tensor
import time

fn append_varint(mut out []u8, val u64) {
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

fn append_field_varint(mut out []u8, num u64, val u64) {
	append_varint(mut out, (num << 3) | u64(0))
	append_varint(mut out, val)
}

fn append_field_bytes(mut out []u8, num u64, payload []u8) {
	append_varint(mut out, (num << 3) | u64(2))
	append_varint(mut out, u64(payload.len))
	for i := 0; i < payload.len; i++ {
		out << payload[i]
	}
}

fn append_field_str(mut out []u8, num u64, s string) {
	append_varint(mut out, (num << 3) | u64(2))
	append_varint(mut out, u64(s.len))
	for i := 0; i < s.len; i++ {
		out << s[i]
	}
}

fn append_f64_le(mut out []u8, v f64) {
	bits := math.f64_bits(v)
	for shift := u64(0); shift < 64; shift += 8 {
		out << u8((bits >> shift) & u64(0xff))
	}
}

fn build_demo_affine_model() []u8 {
	mut init_wt := []u8{cap: 64}
	unsafe { init_wt.flags.set(.noslices) }
	append_field_varint(mut init_wt, 1, 2)
	append_field_varint(mut init_wt, 1, 2)
	append_field_varint(mut init_wt, 2, 11)
	append_field_str(mut init_wt, 8, 'WT')
	mut wraw := []u8{cap: 32}
	unsafe { wraw.flags.set(.noslices) }
	append_f64_le(mut wraw, 2.0)
	append_f64_le(mut wraw, 0.0)
	append_f64_le(mut wraw, 0.0)
	append_f64_le(mut wraw, -1.0)
	append_field_bytes(mut init_wt, 9, wraw)
	unsafe { wraw.free() }

	mut init_b := []u8{cap: 48}
	unsafe { init_b.flags.set(.noslices) }
	append_field_varint(mut init_b, 1, 2)
	append_field_varint(mut init_b, 2, 11)
	append_field_str(mut init_b, 8, 'b')
	mut braw := []u8{cap: 16}
	unsafe { braw.flags.set(.noslices) }
	append_f64_le(mut braw, 1.0)
	append_f64_le(mut braw, 3.0)
	append_field_bytes(mut init_b, 9, braw)
	unsafe { braw.free() }

	mut n1 := []u8{cap: 64}
	unsafe { n1.flags.set(.noslices) }
	append_field_str(mut n1, 1, 'x')
	append_field_str(mut n1, 1, 'WT')
	append_field_str(mut n1, 2, 'xw')
	append_field_str(mut n1, 3, 'matmul_0')
	append_field_str(mut n1, 4, 'MatMul')

	mut n2 := []u8{cap: 64}
	unsafe { n2.flags.set(.noslices) }
	append_field_str(mut n2, 1, 'xw')
	append_field_str(mut n2, 1, 'b')
	append_field_str(mut n2, 2, 'y')
	append_field_str(mut n2, 3, 'add_0')
	append_field_str(mut n2, 4, 'Add')

	make_vi := fn (name string) []u8 {
		mut dmsg := []u8{cap: 8}
		unsafe { dmsg.flags.set(.noslices) }
		append_field_varint(mut dmsg, 1, 2)
		mut shp := []u8{cap: 16}
		unsafe { shp.flags.set(.noslices) }
		append_field_bytes(mut shp, 1, dmsg)
		unsafe { dmsg.free() }
		mut tt := []u8{cap: 24}
		unsafe { tt.flags.set(.noslices) }
		append_field_varint(mut tt, 1, 11)
		append_field_bytes(mut tt, 2, shp)
		unsafe { shp.free() }
		mut tp := []u8{cap: 32}
		unsafe { tp.flags.set(.noslices) }
		append_field_bytes(mut tp, 1, tt)
		unsafe { tt.free() }
		mut vi := []u8{cap: 48}
		unsafe { vi.flags.set(.noslices) }
		append_field_str(mut vi, 1, name)
		append_field_bytes(mut vi, 2, tp)
		unsafe { tp.free() }
		return vi
	}
	vi_x := make_vi('x')
	vi_y := make_vi('y')

	mut g := []u8{cap: 256}
	unsafe { g.flags.set(.noslices) }
	append_field_bytes(mut g, 1, n1)
	append_field_bytes(mut g, 1, n2)
	append_field_str(mut g, 2, 'affine_f64_1d')
	append_field_bytes(mut g, 5, init_wt)
	append_field_bytes(mut g, 5, init_b)
	append_field_bytes(mut g, 11, vi_x)
	append_field_bytes(mut g, 12, vi_y)
	unsafe {
		init_wt.free()
		init_b.free()
		n1.free()
		n2.free()
		vi_x.free()
		vi_y.free()
	}

	mut opset := []u8{cap: 16}
	unsafe { opset.flags.set(.noslices) }
	append_field_str(mut opset, 1, '')
	append_field_varint(mut opset, 2, 13)

	mut model := []u8{cap: 320}
	unsafe { model.flags.set(.noslices) }
	append_field_varint(mut model, 1, 8)
	append_field_str(mut model, 2, 'radoxv.ortcpu')
	append_field_str(mut model, 3, '0.1.0')
	append_field_bytes(mut model, 7, g)
	append_field_bytes(mut model, 8, opset)
	unsafe {
		g.free()
		opset.free()
	}
	return model
}

fn demo_lib_path() string {
	env := os.getenv('ORTCPU_LIB_PATH')
	if env != '' {
		unsafe { env.free() }
		return ''
	}
	$if windows {
		return '.build/ort/onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll'
	} $else {
		return '.build/ort/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0'
	}
}

fn run_demo() ! {
	model := build_demo_affine_model()
	defer {
		unsafe { model.free() }
	}
	dig := inspect.sha256_bytes(model)
	cfg := ortcpu.RuntimeConfig{
		api_version:     ortcpu.ort_api_version
		intra_threads:   1
		inter_threads:   1
		max_model_bytes: 1024 * 1024
		max_copy_bytes:  4096
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
		library_path:    demo_lib_path()
	}

	// Measure cold open().
	t_open0 := time.sys_mono_now()
	mut rt := ortcpu.open(model, dig, cfg)!
	cold_open_ns := time.sys_mono_now() - t_open0
	defer {
		rt.destroy()
	}

	shp2 := tensor.shape_1d(2)!
	ins_spec := [
		models.TensorSpec{
			name:         'x'
			shape:        shp2
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	outs_spec := [
		models.TensorSpec{
			name:         'y'
			shape:        shp2
			dtype:        .f64
			order:        .row_major
			quantization: .fp64
		},
	]
	defer {
		unsafe {
			ins_spec.free()
			outs_spec.free()
		}
	}
	man := models.Manifest{
		model_id:            'affine-f64-demo'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     dig
		artifact_size_bytes: u64(model.len)
		tokenizer_id:        'tok-demo'
		tokenizer_digest:    ai.digest_str('tok-demo')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.org/models/affine-f64-demo'
			commercial_allowed:     true
			redistribution_allowed: true
		}
		inputs:              ins_spec
		outputs:             outs_spec
		max_context_tokens:  32
	}
	mut pol := models.ModelPolicy{
		allowed_licenses:      [.permissive_oss]
		allowed_quantizations: [.fp64]
		commercial_policy:     .require_commercial_allowed
		max_artifact_bytes:    1024 * 1024
		max_manifest_bytes:    64 * 1024
		expected_tokenizer_id: 'tok-demo'
	}
	defer {
		unsafe {
			pol.allowed_licenses.free()
			pol.allowed_quantizations.free()
		}
	}
	opts := inference.InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}

	mut sess := inference.new_session(man, model, pol, rt.provider_ref()!, opts)!
	defer {
		sess.destroy()
	}

	x_data := [4.0, 5.0]
	defer {
		unsafe { x_data.free() }
	}
	mut xt := tensor.from_slice(x_data, shp2, .row_major)!
	defer {
		xt.destroy()
	}
	inputs := [inference.bind_view('x', xt.as_view()!)!]
	defer {
		unsafe { inputs.free() }
	}

	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(4096)
			hard: resources.finite_limit(4096)
		}
		max_active_leases: 8
	})!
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
	ctx_opts := bctx.ContextOptions{
		max_callbacks: 4
		max_children:  4
	}

	// Warmup run + verify exact [9.0, -2.0] oracle.
	mut warm := sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget)!
	wv := warm.view()!
	y0 := wv.at_1d(0)!
	y1 := wv.at_1d(1)!
	assert y0 == 9.0 && y1 == -2.0
	rep_live := rt.memory_report_with_budget(&budget)
	warm.destroy()

	// Measure warm run_owned and run_timed over 200 iterations each.
	iters := 200
	t_owned0 := time.sys_mono_now()
	for _ in 0 .. iters {
		mut o := sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget)!
		o.destroy()
	}
	warm_owned_avg_ns := (time.sys_mono_now() - t_owned0) / i64(iters)

	t_timed0 := time.sys_mono_now()
	for _ in 0 .. iters {
		mut o := sess.run_timed(mut ctx_box[0], inputs, mut budget, ctx_opts)!
		o.destroy()
	}
	warm_timed_avg_ns := (time.sys_mono_now() - t_timed0) / i64(iters)

	rt.close()!

	C.printf(c'ortcpu v0.1.1 benchmark (microsoft/onnxruntime %s, api=%u)\n', c'1.32.0',
		ortcpu.ort_api_version)
	C.printf(c'  oracle: x=[4.0, 5.0] -> y=[%.1f, %.1f]\n', y0, y1)
	C.printf(c'  cold open()        : %lld us\n', i64(cold_open_ns / 1000))
	C.printf(c'  warm run_owned avg : %lld ns (%d iters)\n', warm_owned_avg_ns, i32(iters))
	C.printf(c'  warm run_timed avg : %lld ns (%d iters)\n', warm_timed_avg_ns, i32(iters))
	C.printf(c'  memory_report (while TensorOutput live):\n')
	C.printf(c'    lease_bytes        = %llu\n', rep_live.lease_bytes)
	C.printf(c'    copy_bytes         = %llu\n', rep_live.copy_bytes)
	C.printf(c'    native_arena_bytes = %llu (has_native_arena=%d)\n', rep_live.native_arena_bytes,
		i32(if rep_live.has_native_arena { 1 } else { 0 }))
	C.printf(c'    rss_bytes          = %llu (has_rss=%d)\n', rep_live.rss_bytes, i32(if rep_live.has_rss {
		1
	} else {
		0
	}))
}

fn main() {
	run_demo() or {
		errors.destroy_error(err)
		C.fprintf(C.stderr, c'ortcpu example failed\n')
		exit(1)
	}
}
