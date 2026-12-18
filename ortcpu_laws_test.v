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
import sync.stdatomic
import tensor
import time

fn laws_append_varint(mut out []u8, val u64) {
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

fn laws_field_varint(mut out []u8, field_num u64, val u64) {
	laws_append_varint(mut out, (field_num << 3) | u64(0))
	laws_append_varint(mut out, val)
}

fn laws_field_bytes(mut out []u8, field_num u64, payload []u8) {
	laws_append_varint(mut out, (field_num << 3) | u64(2))
	laws_append_varint(mut out, u64(payload.len))
	for i := 0; i < payload.len; i++ {
		out << payload[i]
	}
}

fn laws_field_str(mut out []u8, field_num u64, s string) {
	laws_append_varint(mut out, (field_num << 3) | u64(2))
	laws_append_varint(mut out, u64(s.len))
	for i := 0; i < s.len; i++ {
		out << s[i]
	}
}

fn laws_f64_le(mut out []u8, v f64) {
	bits := math.f64_bits(v)
	for shift := u64(0); shift < 64; shift += 8 {
		out << u8((bits >> shift) & u64(0xff))
	}
}

fn laws_make_affine_model(in_dim int, out_dim int, wt_vals []f64, b_vals []f64) []u8 {
	mut init_wt := []u8{cap: 64 + wt_vals.len * 8}
	unsafe { init_wt.flags.set(.noslices) }
	laws_field_varint(mut init_wt, 1, u64(in_dim))
	laws_field_varint(mut init_wt, 1, u64(out_dim))
	laws_field_varint(mut init_wt, 2, 11)
	laws_field_str(mut init_wt, 8, 'WT')
	mut wraw := []u8{cap: wt_vals.len * 8}
	unsafe { wraw.flags.set(.noslices) }
	for i := 0; i < wt_vals.len; i++ {
		laws_f64_le(mut wraw, wt_vals[i])
	}
	laws_field_bytes(mut init_wt, 9, wraw)
	unsafe { wraw.free() }

	mut init_b := []u8{cap: 64 + b_vals.len * 8}
	unsafe { init_b.flags.set(.noslices) }
	laws_field_varint(mut init_b, 1, u64(out_dim))
	laws_field_varint(mut init_b, 2, 11)
	laws_field_str(mut init_b, 8, 'b')
	mut braw := []u8{cap: b_vals.len * 8}
	unsafe { braw.flags.set(.noslices) }
	for i := 0; i < b_vals.len; i++ {
		laws_f64_le(mut braw, b_vals[i])
	}
	laws_field_bytes(mut init_b, 9, braw)
	unsafe { braw.free() }

	mut n1 := []u8{cap: 64}
	unsafe { n1.flags.set(.noslices) }
	laws_field_str(mut n1, 1, 'x')
	laws_field_str(mut n1, 1, 'WT')
	laws_field_str(mut n1, 2, 'xw')
	laws_field_str(mut n1, 3, 'matmul_0')
	laws_field_str(mut n1, 4, 'MatMul')

	mut n2 := []u8{cap: 64}
	unsafe { n2.flags.set(.noslices) }
	laws_field_str(mut n2, 1, 'xw')
	laws_field_str(mut n2, 1, 'b')
	laws_field_str(mut n2, 2, 'y')
	laws_field_str(mut n2, 3, 'add_0')
	laws_field_str(mut n2, 4, 'Add')

	make_vi := fn (name string, dim int) []u8 {
		mut dmsg := []u8{cap: 16}
		unsafe { dmsg.flags.set(.noslices) }
		laws_field_varint(mut dmsg, 1, u64(dim))
		mut shp := []u8{cap: 24}
		unsafe { shp.flags.set(.noslices) }
		laws_field_bytes(mut shp, 1, dmsg)
		unsafe { dmsg.free() }
		mut tt := []u8{cap: 32}
		unsafe { tt.flags.set(.noslices) }
		laws_field_varint(mut tt, 1, 11)
		laws_field_bytes(mut tt, 2, shp)
		unsafe { shp.free() }
		mut tp := []u8{cap: 40}
		unsafe { tp.flags.set(.noslices) }
		laws_field_bytes(mut tp, 1, tt)
		unsafe { tt.free() }
		mut vi := []u8{cap: 64}
		unsafe { vi.flags.set(.noslices) }
		laws_field_str(mut vi, 1, name)
		laws_field_bytes(mut vi, 2, tp)
		unsafe { tp.free() }
		return vi
	}
	vi_x := make_vi('x', in_dim)
	vi_y := make_vi('y', out_dim)

	mut g := []u8{cap: init_wt.len + init_b.len + 256}
	unsafe { g.flags.set(.noslices) }
	laws_field_bytes(mut g, 1, n1)
	laws_field_bytes(mut g, 1, n2)
	laws_field_str(mut g, 2, 'laws_affine_f64')
	laws_field_bytes(mut g, 5, init_wt)
	laws_field_bytes(mut g, 5, init_b)
	laws_field_bytes(mut g, 11, vi_x)
	laws_field_bytes(mut g, 12, vi_y)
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
	laws_field_str(mut opset, 1, '')
	laws_field_varint(mut opset, 2, 13)

	mut model := []u8{cap: g.len + 64}
	unsafe { model.flags.set(.noslices) }
	laws_field_varint(mut model, 1, 8)
	laws_field_str(mut model, 2, 'radoxv.ortcpu')
	laws_field_str(mut model, 3, '0.1.0')
	laws_field_bytes(mut model, 7, g)
	laws_field_bytes(mut model, 8, opset)
	unsafe {
		g.free()
		opset.free()
	}
	return model
}

fn laws_lib_path() string {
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

fn laws_cfg(threads int) RuntimeConfig {
	return RuntimeConfig{
		api_version:     ort_api_version
		intra_threads:   threads
		inter_threads:   1
		max_model_bytes: 16 * 1024 * 1024
		max_copy_bytes:  1024 * 1024
		layout_policy:   .require_contiguous
		opset_policy:    .strict_affine_v1
		library_path:    laws_lib_path()
	}
}

fn test_law_numeric_corpus_parity_against_linear_model_provider() {
	// W = [[2.0, 0.0], [0.0, -1.0]], b = [1.0, 3.0]
	wt_vals := [2.0, 0.0, 0.0, -1.0]
	b_vals := [1.0, 3.0]
	defer {
		unsafe {
			wt_vals.free()
			b_vals.free()
		}
	}
	model := laws_make_affine_model(2, 2, wt_vals, b_vals)
	defer {
		unsafe { model.free() }
	}
	dig := inspect.sha256_bytes(model)

	mut rt1 := open(model, dig, laws_cfg(1)) or { panic(err) }
	mut rt2 := open(model, dig, laws_cfg(2)) or { panic(err) }
	defer {
		rt1.destroy()
		rt2.destroy()
	}

	shp2 := tensor.shape_1d(2) or { panic(err) }
	w_shp := tensor.shape_2d(2, 2) or { panic(err) }
	mut wt := tensor.from_slice(wt_vals, w_shp, .row_major) or { panic(err) }
	mut bt := tensor.from_slice(b_vals, shp2, .row_major) or { panic(err) }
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
		model_id:            'affine-corpus'
		version:             '1.0.0'
		format_version:      1
		artifact_digest:     dig
		artifact_size_bytes: u64(model.len)
		tokenizer_id:        'tok-laws'
		tokenizer_digest:    ai.digest_str('tok-laws')
		quantization:        .fp64
		license:             models.ModelLicense{
			spdx_id:                'MIT'
			class:                  .permissive_oss
			origin_url:             'https://example.org/models/affine-corpus'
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
		expected_tokenizer_id: 'tok-laws'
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

	mut sess_lin := inference.new_session(man, model, pol, inference.linear_provider_ref(&lin_prov),
		opts) or { panic(err) }
	mut sess_ort1 := inference.new_session(man, model, pol, rt1.provider_ref() or { panic(err) },
		opts) or { panic(err) }
	mut sess_ort2 := inference.new_session(man, model, pol, rt2.provider_ref() or { panic(err) },
		opts) or { panic(err) }
	defer {
		sess_lin.destroy()
		sess_ort1.destroy()
		sess_ort2.destroy()
	}

	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(4096)
			hard: resources.finite_limit(4096)
		}
		max_active_leases: 16
	}) or { panic(err) }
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

	// Deterministic 32-vector corpus spanning positive, negative, zero, fractional, large/small.
	mut x_buf := [0.0, 0.0]
	defer {
		unsafe { x_buf.free() }
	}
	for k := 0; k < 32; k++ {
		if k == 0 {
			x_buf[0] = 4.0
			x_buf[1] = 5.0
		} else if k == 1 {
			x_buf[0] = 0.0
			x_buf[1] = 0.0
		} else if k == 2 {
			x_buf[0] = -123.456789
			x_buf[1] = 987.654321
		} else if k == 3 {
			x_buf[0] = 1.0e-9
			x_buf[1] = -1.0e-9
		} else if k == 4 {
			x_buf[0] = 1.0e8
			x_buf[1] = -1.0e8
		} else {
			x_buf[0] = f64(k - 16) * 0.375
			x_buf[1] = f64(15 - k) * 0.625
		}
		xv := tensor.reshape_view_slice(x_buf, shp2, .row_major) or { panic(err) }
		in_arr := [inference.bind_view('x', xv) or { panic(err) }]
		mut o_lin := sess_lin.run_owned(unsafe { &ctx_box[0] }, in_arr, mut budget) or {
			panic(err)
		}
		mut o_ort1 := sess_ort1.run_owned(unsafe { &ctx_box[0] }, in_arr, mut budget) or {
			panic(err)
		}
		mut o_ort2 := sess_ort2.run_owned(unsafe { &ctx_box[0] }, in_arr, mut budget) or {
			panic(err)
		}
		unsafe { in_arr.free() }

		assert budget.used() == u64(48)
		vl := o_lin.view() or { panic(err) }
		v1 := o_ort1.view() or { panic(err) }
		v2 := o_ort2.view() or { panic(err) }
		for j := i64(0); j < 2; j++ {
			el := vl.at_1d(j) or { panic(err) }
			e1 := v1.at_1d(j) or { panic(err) }
			e2 := v2.at_1d(j) or { panic(err) }
			assert math.abs(el - e1) <= 1e-12
			assert math.abs(e1 - e2) <= 1e-12
		}
		o_lin.destroy()
		o_ort1.destroy()
		o_ort2.destroy()
		assert budget.used() == u64(0)
	}
}

struct StressWorkerState {
mut:
	rt          &Runtime = unsafe { nil }
	pref        inference.InferenceProviderRef
	dim         int
	started     &u64 = unsafe { nil }
	done        &u64 = unsafe { nil }
	stop        &u64 = unsafe { nil }
	ok_runs     u64
	closed_runs u64
	unexpected  u64
}

fn run_quiesce_worker(st_ptr &StressWorkerState) {
	mut st := unsafe { st_ptr }
	defer {
		stdatomic.add_u64(st.done, 1)
	}
	shp := tensor.shape_1d(i64(st.dim)) or { panic(err) }
	mut x_buf := []f64{len: st.dim, cap: st.dim}
	mut y_buf := []f64{len: st.dim, cap: st.dim}
	defer {
		unsafe {
			x_buf.free()
			y_buf.free()
		}
	}
	for i := 0; i < st.dim; i++ {
		x_buf[i] = f64(i + 1) * 0.25
	}
	xv := tensor.reshape_view_slice(x_buf, shp, .row_major) or { panic(err) }
	mut yv_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	yv_box[0] = tensor.mut_view_from_slice(mut y_buf, shp, .row_major) or { panic(err) }
	defer {
		unsafe { yv_box.free() }
	}
	inputs := [inference.bind_view('x', xv) or { panic(err) }]
	defer {
		unsafe { inputs.free() }
	}
	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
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

	stdatomic.add_u64(st.started, 1)
	for iter := 0; iter < 200_000; iter++ {
		if _ := st.pref.run_fn(st.pref.self, unsafe { &ctx_box[0] }, inputs, mut yv_box[0],
			opts)
		{
			st.ok_runs++
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == err_closed {
				st.closed_runs++
				break
			}
			st.unexpected++
			break
		}
	}
}

struct ParallelLifecycleJob {
mut:
	model  []u8
	digest inspect.Digest
	ok     bool
}

fn run_parallel_lifecycle(job_ptr &ParallelLifecycleJob) {
	mut job := unsafe { job_ptr }
	cfg := laws_cfg(1)
	shp := tensor.shape_1d(2) or { return }
	x_buf := [4.0, 5.0]
	mut y_buf := [0.0, 0.0]
	defer {
		unsafe {
			x_buf.free()
			y_buf.free()
		}
	}
	xv := tensor.reshape_view_slice(x_buf, shp, .row_major) or { return }
	mut yv_box := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	yv_box[0] = tensor.mut_view_from_slice(mut y_buf, shp, .row_major) or {
		unsafe { yv_box.free() }
		return
	}
	defer {
		unsafe { yv_box.free() }
	}
	inputs := [inference.bind_view('x', xv) or { return }]
	defer {
		unsafe { inputs.free() }
	}
	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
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

	for _ in 0 .. 3 {
		mut rt := open(job.model, job.digest, cfg) or {
			errors.destroy_error(err)
			return
		}
		pref := rt.provider_ref() or {
			errors.destroy_error(err)
			rt.destroy()
			return
		}
		pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut yv_box[0], opts) or {
			errors.destroy_error(err)
			rt.destroy()
			return
		}
		if y_buf[0] != 9.0 || y_buf[1] != -2.0 {
			rt.destroy()
			return
		}
		_ = rt.memory_report()
		rt.close() or {
			errors.destroy_error(err)
			rt.destroy()
			return
		}
		rt.destroy()
	}
	job.ok = true
}

struct MemReportWorkerState {
mut:
	rt        &Runtime = unsafe { nil }
	started   &u64     = unsafe { nil }
	done      &u64     = unsafe { nil }
	stop      &u64     = unsafe { nil }
	saw_open  u64
	saw_close u64
}

fn run_mem_report_worker(st_ptr &MemReportWorkerState) {
	mut st := unsafe { st_ptr }
	defer {
		stdatomic.add_u64(st.done, 1)
	}
	stdatomic.add_u64(st.started, 1)
	for iter := 0; stdatomic.load_u64(st.stop) == 0 && iter < 200_000; iter++ {
		rep := st.rt.memory_report()
		if rep.has_native_arena {
			st.saw_open++
		} else {
			st.saw_close++
			break
		}
	}
}

fn test_law_5x_concurrent_open_run_memory_report_close_quiescence() {
	// Build a 256x256 f64 affine model (~512 KiB) so real OrtRun durations overlap
	// deterministically with concurrent close() and in_flight > 0 is directly observed!
	dim := 256
	mut wt_vals := []f64{len: dim * dim, cap: dim * dim}
	mut b_vals := []f64{len: dim, cap: dim}
	defer {
		unsafe {
			wt_vals.free()
			b_vals.free()
		}
	}
	for i := 0; i < dim; i++ {
		wt_vals[i * dim + i] = 2.0
		b_vals[i] = 1.0
	}
	big_model := laws_make_affine_model(dim, dim, wt_vals, b_vals)
	big_dig := inspect.sha256_bytes(big_model)
	defer {
		unsafe { big_model.free() }
	}

	small_w := [2.0, 0.0, 0.0, -1.0]
	small_b := [1.0, 3.0]
	defer {
		unsafe {
			small_w.free()
			small_b.free()
		}
	}
	small_model := laws_make_affine_model(2, 2, small_w, small_b)
	small_dig := inspect.sha256_bytes(small_model)
	defer {
		unsafe { small_model.free() }
	}

	mut observed_live_inflight := false
	// 5x stress rounds of concurrent run + memory_report + close quiescence + parallel open/close.
	for round := 0; round < 5; round++ {
		mut rt_box := []Runtime{len: 1, cap: 1}
		rt_box[0] = open(big_model, big_dig, laws_cfg(1)) or { panic(err) }
		pref := rt_box[0].provider_ref() or { panic(err) }
		mut flags := []u64{len: 3, cap: 3} // [0]=started, [1]=done, [2]=stop

		mut jobs := []StressWorkerState{len: 4, cap: 4}
		for i := 0; i < 4; i++ {
			jobs[i] = StressWorkerState{
				rt:      unsafe { &rt_box[0] }
				pref:    pref
				dim:     dim
				started: unsafe { &flags[0] }
				done:    unsafe { &flags[1] }
				stop:    unsafe { &flags[2] }
			}
		}
		mut threads := []thread{cap: 4}
		for i := 0; i < 4; i++ {
			threads << spawn run_quiesce_worker(unsafe { &jobs[i] })
		}
		// Bounded synchronization wait: never hangs even if workers exit early.
		mut spins := 0
		for stdatomic.load_u64(unsafe { &flags[0] }) < 4 && spins < 20_000 {
			time.sleep(100 * time.microsecond)
			spins++
		}
		spins = 0
		for rt_box[0].run_count() < 4 && stdatomic.load_u64(unsafe { &flags[1] }) < 4
			&& spins < 20_000 {
			if rt_box[0].in_flight() > 0 {
				observed_live_inflight = true
			}
			time.sleep(100 * time.microsecond)
			spins++
		}
		// Spin briefly to catch an active in-flight run right at close() entry.
		spins = 0
		for rt_box[0].in_flight() == 0 && stdatomic.load_u64(unsafe { &flags[1] }) < 4 && spins < 2000 {
			spins++
		}
		if rt_box[0].in_flight() > 0 {
			observed_live_inflight = true
		}

		// close() must prevent new starts and block until all in-flight runs finish!
		rt_box[0].close() or { panic(err) }
		assert rt_box[0].in_flight() == 0
		assert !rt_box[0].is_valid()
		stdatomic.store_u64(unsafe { &flags[2] }, 1)

		for t in threads {
			t.wait()
		}
		unsafe { threads.free() }

		mut total_ok := u64(0)
		mut total_closed := u64(0)
		for i := 0; i < 4; i++ {
			assert jobs[i].unexpected == 0
			total_ok += jobs[i].ok_runs
			total_closed += jobs[i].closed_runs
		}
		unsafe {
			jobs.free()
			flags.free()
		}
		assert total_ok >= 4
		assert total_closed == 4
		rt_box[0].destroy()
		unsafe { rt_box.free() }

		// Parallel independent open/run/close/destroy across 4 threads.
		mut pjobs := []ParallelLifecycleJob{len: 4, cap: 4}
		for i := 0; i < 4; i++ {
			pjobs[i] = ParallelLifecycleJob{
				model:  small_model
				digest: small_dig
			}
		}
		mut pthreads := []thread{cap: 4}
		for i := 0; i < 4; i++ {
			pthreads << spawn run_parallel_lifecycle(unsafe { &pjobs[i] })
		}
		for t in pthreads {
			t.wait()
		}
		unsafe { pthreads.free() }
		for i := 0; i < 4; i++ {
			assert pjobs[i].ok
		}
		unsafe { pjobs.free() }
	}
	assert observed_live_inflight

	// Dedicated shared-runtime concurrent memory_report() + close() TSan quiescence proof
	// (isolated from the OrtRun-only observed_live_inflight check above).
	for _ in 0 .. 5 {
		mut rt_m := []Runtime{len: 1, cap: 1}
		rt_m[0] = open(small_model, small_dig, laws_cfg(1)) or { panic(err) }
		mut mflags := []u64{len: 3, cap: 3} // [0]=started, [1]=done, [2]=stop
		mut mjobs := []MemReportWorkerState{len: 4, cap: 4}
		for i := 0; i < 4; i++ {
			mjobs[i] = MemReportWorkerState{
				rt:      unsafe { &rt_m[0] }
				started: unsafe { &mflags[0] }
				done:    unsafe { &mflags[1] }
				stop:    unsafe { &mflags[2] }
			}
		}
		mut mthreads := []thread{cap: 4}
		for i := 0; i < 4; i++ {
			mthreads << spawn run_mem_report_worker(unsafe { &mjobs[i] })
		}
		mut mspins := 0
		for stdatomic.load_u64(unsafe { &mflags[0] }) < 4 && mspins < 20_000 {
			time.sleep(100 * time.microsecond)
			mspins++
		}
		time.sleep(500 * time.microsecond)
		rt_m[0].close() or { panic(err) }
		assert rt_m[0].in_flight() == 0
		assert !rt_m[0].memory_report().has_native_arena
		for t in mthreads {
			t.wait()
		}
		unsafe { mthreads.free() }
		mut total_saw_open := u64(0)
		mut total_saw_close := u64(0)
		for i := 0; i < 4; i++ {
			total_saw_open += mjobs[i].saw_open
			total_saw_close += mjobs[i].saw_close
		}
		unsafe {
			mjobs.free()
			mflags.free()
		}
		assert total_saw_open > 0
		assert total_saw_close == 4
		rt_m[0].destroy()
		unsafe { rt_m.free() }
	}
}
