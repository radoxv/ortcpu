module main

import ai
import ai.inference
import ai.models
import base.context as bctx
import base.errors
import base.resources
import drift_v
import inspect
import math
import ortcpu
import os
import sync.stdatomic
import tensor
import time
import x.json2

fn dpb_varint(mut out []u8, val u64) {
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

fn dpb_fvarint(mut out []u8, num u64, val u64) {
	dpb_varint(mut out, (num << 3) | u64(0))
	dpb_varint(mut out, val)
}

fn dpb_fbytes(mut out []u8, num u64, data []u8) {
	dpb_varint(mut out, (num << 3) | u64(2))
	dpb_varint(mut out, u64(data.len))
	for i := 0; i < data.len; i++ {
		out << data[i]
	}
}

fn dpb_fstr(mut out []u8, num u64, s string) {
	dpb_varint(mut out, (num << 3) | u64(2))
	dpb_varint(mut out, u64(s.len))
	for i := 0; i < s.len; i++ {
		out << s[i]
	}
}

fn dpb_f64_le(mut out []u8, v f64) {
	bits := math.f64_bits(v)
	for shift := u64(0); shift < 64; shift += 8 {
		out << u8((bits >> shift) & u64(0xff))
	}
}

fn dpb_f32_le(mut out []u8, v f32) {
	bits := math.f32_bits(v)
	for shift := u32(0); shift < 32; shift += 8 {
		out << u8((bits >> shift) & u32(0xff))
	}
}

fn dpb_vi_static(name string, elem_type u64, dims []i64) []u8 {
	mut shp := []u8{cap: 32}
	unsafe { shp.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		mut dm := []u8{cap: 16}
		unsafe { dm.flags.set(.noslices) }
		dpb_fvarint(mut dm, 1, u64(dims[i]))
		dpb_fbytes(mut shp, 1, dm)
		unsafe { dm.free() }
	}
	mut tt := []u8{cap: 48}
	unsafe { tt.flags.set(.noslices) }
	dpb_fvarint(mut tt, 1, elem_type)
	dpb_fbytes(mut tt, 2, shp)
	unsafe { shp.free() }
	mut tp := []u8{cap: 64}
	unsafe { tp.flags.set(.noslices) }
	dpb_fbytes(mut tp, 1, tt)
	unsafe { tt.free() }
	mut vi := []u8{cap: 80}
	unsafe { vi.flags.set(.noslices) }
	dpb_fstr(mut vi, 1, name)
	dpb_fbytes(mut vi, 2, tp)
	unsafe { tp.free() }
	return vi
}

fn dpb_vi_dynamic(name string, elem_type u64, sym string, d1 i64) []u8 {
	mut shp := []u8{cap: 32}
	unsafe { shp.flags.set(.noslices) }
	mut d0 := []u8{cap: 16}
	unsafe { d0.flags.set(.noslices) }
	dpb_fstr(mut d0, 2, sym)
	dpb_fbytes(mut shp, 1, d0)
	unsafe { d0.free() }
	mut dm1 := []u8{cap: 16}
	unsafe { dm1.flags.set(.noslices) }
	dpb_fvarint(mut dm1, 1, u64(d1))
	dpb_fbytes(mut shp, 1, dm1)
	unsafe { dm1.free() }
	mut tt := []u8{cap: 48}
	unsafe { tt.flags.set(.noslices) }
	dpb_fvarint(mut tt, 1, elem_type)
	dpb_fbytes(mut tt, 2, shp)
	unsafe { shp.free() }
	mut tp := []u8{cap: 64}
	unsafe { tp.flags.set(.noslices) }
	dpb_fbytes(mut tp, 1, tt)
	unsafe { tt.free() }
	mut vi := []u8{cap: 80}
	unsafe { vi.flags.set(.noslices) }
	dpb_fstr(mut vi, 1, name)
	dpb_fbytes(mut vi, 2, tp)
	unsafe { tp.free() }
	return vi
}

fn dpb_node(in0 string, in1 string, out0 string, op_type string, name string) []u8 {
	mut n := []u8{cap: 80}
	unsafe { n.flags.set(.noslices) }
	if in0 != '' {
		dpb_fstr(mut n, 1, in0)
	}
	if in1 != '' {
		dpb_fstr(mut n, 1, in1)
	}
	if out0 != '' {
		dpb_fstr(mut n, 2, out0)
	}
	dpb_fstr(mut n, 3, name)
	dpb_fstr(mut n, 4, op_type)
	return n
}

fn dpb_wrap(graph []u8) []u8 {
	mut opset := []u8{cap: 16}
	unsafe { opset.flags.set(.noslices) }
	dpb_fstr(mut opset, 1, '')
	dpb_fvarint(mut opset, 2, 13)
	mut m := []u8{cap: graph.len + 64}
	unsafe { m.flags.set(.noslices) }
	dpb_fvarint(mut m, 1, 8)
	dpb_fstr(mut m, 2, 'radoxv.ortcpu')
	dpb_fstr(mut m, 3, '0.1.0')
	dpb_fbytes(mut m, 7, graph)
	dpb_fbytes(mut m, 8, opset)
	unsafe { opset.free() }
	return m
}

fn dpb_tensor_f64(name string, dims []i64, vals []f64, external bool) []u8 {
	mut t := []u8{cap: 64 + vals.len * 8}
	unsafe { t.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		dpb_fvarint(mut t, 1, u64(dims[i]))
	}
	dpb_fvarint(mut t, 2, 11)
	dpb_fstr(mut t, 8, name)
	if external {
		mut kv := []u8{cap: 32}
		unsafe { kv.flags.set(.noslices) }
		dpb_fstr(mut kv, 1, 'location')
		dpb_fstr(mut kv, 2, 'weights.bin')
		dpb_fbytes(mut t, 13, kv)
		unsafe { kv.free() }
		dpb_fvarint(mut t, 14, 1)
	} else {
		mut raw := []u8{cap: vals.len * 8}
		unsafe { raw.flags.set(.noslices) }
		for i := 0; i < vals.len; i++ {
			dpb_f64_le(mut raw, vals[i])
		}
		dpb_fbytes(mut t, 9, raw)
		unsafe { raw.free() }
	}
	return t
}

fn dpb_tensor_f32(name string, dims []i64, vals []f32) []u8 {
	mut t := []u8{cap: 64 + vals.len * 4}
	unsafe { t.flags.set(.noslices) }
	for i := 0; i < dims.len; i++ {
		dpb_fvarint(mut t, 1, u64(dims[i]))
	}
	dpb_fvarint(mut t, 2, 1)
	dpb_fstr(mut t, 8, name)
	mut raw := []u8{cap: vals.len * 4}
	unsafe { raw.flags.set(.noslices) }
	for i := 0; i < vals.len; i++ {
		dpb_f32_le(mut raw, vals[i])
	}
	dpb_fbytes(mut t, 9, raw)
	unsafe { raw.free() }
	return t
}

fn drift_build_model(kind string) ![]u8 {
	match kind {
		'affine_f64_1d' {
			wd := [i64(2), 2]
			wv := [2.0, 0.0, 0.0, -1.0]
			bd := [i64(2)]
			bv := [1.0, 3.0]
			defer {
				unsafe {
					wd.free()
					wv.free()
					bd.free()
					bv.free()
				}
			}
			iw := dpb_tensor_f64('WT', wd, wv, false)
			ib := dpb_tensor_f64('b', bd, bv, false)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_static('x', 11, bd)
			vy := dpb_vi_static('y', 11, bd)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 256}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'affine_f64_1d')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'affine_f64_2d' {
			wd := [i64(3), 2]
			wv := [2.0, 0.0, -1.0, 3.0, 0.5, 4.0]
			bd := [i64(2)]
			bv := [1.0, -2.0]
			ind := [i64(2), 3]
			outd := [i64(2), 2]
			defer {
				unsafe {
					wd.free()
					wv.free()
					bd.free()
					bv.free()
					ind.free()
					outd.free()
				}
			}
			iw := dpb_tensor_f64('WT', wd, wv, false)
			ib := dpb_tensor_f64('b', bd, bv, false)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_static('x', 11, ind)
			vy := dpb_vi_static('y', 11, outd)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 300}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'affine_f64_2d')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'affine_f32_static' {
			wd := [i64(2), 2]
			wv := [f32(2.0), f32(0.0), f32(0.0), f32(-1.0)]
			bd := [i64(2)]
			bv := [f32(1.0), f32(3.0)]
			defer {
				unsafe {
					wd.free()
					wv.free()
					bd.free()
					bv.free()
				}
			}
			iw := dpb_tensor_f32('WT', wd, wv)
			ib := dpb_tensor_f32('b', bd, bv)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_static('x', 1, bd)
			vy := dpb_vi_static('y', 1, bd)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 256}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'affine_f32_static')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'affine_f64_dynamic' {
			wd := [i64(2), 2]
			wv := [2.0, 0.0, 0.0, -1.0]
			bd := [i64(2)]
			bv := [1.0, 3.0]
			defer {
				unsafe {
					wd.free()
					wv.free()
					bd.free()
					bv.free()
				}
			}
			iw := dpb_tensor_f64('WT', wd, wv, false)
			ib := dpb_tensor_f64('b', bd, bv, false)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_dynamic('x', 11, 'batch', 2)
			vy := dpb_vi_dynamic('y', 11, 'batch', 2)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 256}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'affine_f64_dynamic')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'external_data_f64' {
			wd := [i64(2), 2]
			ev := []f64{}
			bd := [i64(2)]
			bv := [1.0, 3.0]
			defer {
				unsafe {
					wd.free()
					bd.free()
					bv.free()
				}
			}
			iw := dpb_tensor_f64('WT', wd, ev, true)
			ib := dpb_tensor_f64('b', bd, bv, false)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_static('x', 11, bd)
			vy := dpb_vi_static('y', 11, bd)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 256}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'external_data_f64')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'overflow_f64_1d' {
			wd := [i64(2), 2]
			wv := [1.0e308, 0.0, 0.0, 1.0e308]
			bd := [i64(2)]
			bv := [0.0, 0.0]
			defer {
				unsafe {
					wd.free()
					wv.free()
					bd.free()
					bv.free()
				}
			}
			iw := dpb_tensor_f64('WT', wd, wv, false)
			ib := dpb_tensor_f64('b', bd, bv, false)
			n1 := dpb_node('x', 'WT', 'xw', 'MatMul', 'matmul_0')
			n2 := dpb_node('xw', 'b', 'y', 'Add', 'add_0')
			vx := dpb_vi_static('x', 11, bd)
			vy := dpb_vi_static('y', 11, bd)
			defer {
				unsafe {
					iw.free()
					ib.free()
					n1.free()
					n2.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 256}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fbytes(mut g, 1, n2)
			dpb_fstr(mut g, 2, 'overflow_f64_1d')
			dpb_fbytes(mut g, 5, iw)
			dpb_fbytes(mut g, 5, ib)
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		'relu_f64_1d' {
			bd := [i64(2)]
			defer {
				unsafe { bd.free() }
			}
			n1 := dpb_node('x', '', 'y', 'Relu', 'relu_0')
			vx := dpb_vi_static('x', 11, bd)
			vy := dpb_vi_static('y', 11, bd)
			defer {
				unsafe {
					n1.free()
					vx.free()
					vy.free()
				}
			}
			mut g := []u8{cap: 128}
			unsafe { g.flags.set(.noslices) }
			dpb_fbytes(mut g, 1, n1)
			dpb_fstr(mut g, 2, 'relu_f64_1d')
			dpb_fbytes(mut g, 11, vx)
			dpb_fbytes(mut g, 12, vy)
			m := dpb_wrap(g)
			unsafe { g.free() }
			return m
		}
		else {
			return error('unknown drift model kind: ${kind}')
		}
	}
}

fn drift_lib_path() string {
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

fn drift_parse_layout(s string) ortcpu.LayoutPolicy {
	if s == 'copy_within_budget' {
		return .copy_within_budget
	}
	return .require_contiguous
}

fn drift_parse_opset(s string) ortcpu.OpsetPolicy {
	if s == 'standard_onnx_v1' {
		return .standard_onnx_v1
	}
	return .strict_affine_v1
}

fn drift_snapshot_f64(buf []f64) string {
	mut sum := u64(14695981039346656037)
	for i := 0; i < buf.len; i++ {
		bits := math.f64_bits(buf[i])
		sum ^= bits
		sum *= u64(1099511628211)
	}
	return 'n=${buf.len},h=${sum}'
}

struct DriftClockState {
mut:
	calls        int
	advance_at   int
	base_mono_ns u64
	jump_ns      u64
}

fn drift_step_mono(user_data voidptr) u64 {
	mut st := unsafe { &DriftClockState(user_data) }
	st.calls++
	if st.calls >= st.advance_at {
		return st.base_mono_ns + st.jump_ns
	}
	return st.base_mono_ns
}

struct DriftQuiesceJob {
mut:
	pref    inference.InferenceProviderRef
	started &u64 = unsafe { nil }
	done    &u64 = unsafe { nil }
	stop    &u64 = unsafe { nil }
	ok_runs u64
	saw_cl  bool
}

fn drift_quiesce_worker(job_ptr &DriftQuiesceJob) {
	mut job := unsafe { job_ptr }
	defer {
		stdatomic.add_u64(job.done, 1)
	}
	shp := tensor.shape_1d(2) or { return }
	xb := [4.0, 5.0]
	mut yb := [0.0, 0.0]
	defer {
		unsafe {
			xb.free()
			yb.free()
		}
	}
	xv := tensor.reshape_view_slice(xb, shp, .row_major) or { return }
	mut ybox := []tensor.TensorMutView[f64]{len: 1, cap: 1}
	ybox[0] = tensor.mut_view_from_slice(mut yb, shp, .row_major) or {
		unsafe { ybox.free() }
		return
	}
	defer {
		unsafe { ybox.free() }
	}
	inputs := [inference.bind_view('x', xv) or { return }]
	defer {
		unsafe { inputs.free() }
	}
	mut bg := bctx.background()
	mut cbox := []bctx.Context{cap: 1}
	unsafe { cbox.flags.set(.noslices) }
	cbox << bg
	defer {
		cbox[0].destroy()
		unsafe { cbox.free() }
	}
	opts := inference.InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 65536
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}
	stdatomic.add_u64(job.started, 1)
	for iter := 0; iter < 200_000; iter++ {
		if _ := job.pref.run_fn(job.pref.self, unsafe { &cbox[0] }, inputs, mut ybox[0], opts) {
			job.ok_runs++
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			if code == ortcpu.err_closed {
				job.saw_cl = true
			}
			break
		}
	}
}

fn run_ortcpu_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!

	mut ok := true
	mut err_code := ''
	mut category := ''
	mut bool_out := false
	mut bool_sec := false
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut text_out := ''
	mut observed_writes := []string{cap: 2}
	defer {
		unsafe { observed_writes.free() }
	}

	mut dst_buf := [777.0, 888.0, 777.0, 888.0]
	defer {
		unsafe { dst_buf.free() }
	}
	dst_before := drift_snapshot_f64(dst_buf)
	defer {
		unsafe { dst_before.free() }
	}

	mut bg := bctx.background()
	mut ctx_box := []bctx.Context{cap: 1}
	unsafe { ctx_box.flags.set(.noslices) }
	ctx_box << bg
	defer {
		ctx_box[0].destroy()
		unsafe { ctx_box.free() }
	}
	inf_opts := inference.InferenceOptions{
		batch_size:       1
		precision:        .fp64_strict
		fp_mode:          .strict
		nan_policy:       .reject
		max_memory_bytes: 1024 * 1024
		timeout_ms:       5000
		device:           tensor.cpu_device()
	}

	match op {
		'affine_oracle_parity' {
			mk := ctx.when_str(case_id, 'model_kind')!
			lp := drift_parse_layout(ctx.when_str(case_id, 'layout_policy')!)
			osp := drift_parse_opset(ctx.when_str(case_id, 'opset_policy')!)
			aver := u32(ctx.when_int(case_id, 'api_version')!)
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     aver
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   lp
				opset_policy:    osp
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			shp2 := tensor.shape_1d(2)!
			w_shp := tensor.shape_2d(2, 2)!
			wd := [2.0, 0.0, 0.0, -1.0]
			bd := [1.0, 3.0]
			defer {
				unsafe {
					wd.free()
					bd.free()
				}
			}
			mut wt := tensor.from_slice(wd, w_shp, .row_major)!
			mut bt := tensor.from_slice(bd, shp2, .row_major)!
			defer {
				wt.destroy()
				bt.destroy()
			}
			mut lp_prov := inference.new_linear_provider(wt.as_view()!, bt.as_view()!, dig,
				models.ProviderDescriptor{
					id:           'linear'
					version:      '1.0.0'
					backend_name: 'cpu-scalar'
					capabilities: models.ProviderCapability{
						supports_tensor_inference:  true
						deterministic_same_hw_only: true
					}
				})!
			defer {
				lp_prov.destroy()
			}

			xd := [4.0, 5.0]
			defer {
				unsafe { xd.free() }
			}
			mut xt := tensor.from_slice(xd, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}

			mut d_ort := [0.0, 0.0]
			mut d_lin := [0.0, 0.0]
			defer {
				unsafe {
					d_ort.free()
					d_lin.free()
				}
			}
			mut box_o := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			mut box_l := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			box_o[0] = tensor.mut_view_from_slice(mut d_ort, shp2, .row_major)!
			box_l[0] = tensor.mut_view_from_slice(mut d_lin, shp2, .row_major)!
			defer {
				unsafe {
					box_o.free()
					box_l.free()
				}
			}
			pref := rt.provider_ref()!
			pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut box_o[0], inf_opts)!
			lref := inference.linear_provider_ref(&lp_prov)
			lref.run_fn(lref.self, unsafe { &ctx_box[0] }, inputs, mut box_l[0], inf_opts)!

			dst_buf[0] = d_ort[0]
			dst_buf[1] = d_ort[1]
			observed_writes << 'dst'
			int_out = i64(d_ort[0])
			int_sec = i64(d_ort[1])
			bool_out = math.abs(d_ort[0] - d_lin[0]) <= 1e-12
				&& math.abs(d_ort[1] - d_lin[1]) <= 1e-12
			bool_sec = rt.ort_version_matches(ortcpu.pinned_ort_version)
			text_out = ortcpu.pinned_ort_version.clone()
		}
		'run_owned_memory_report' {
			mk := ctx.when_str(case_id, 'model_kind')!
			lp := drift_parse_layout(ctx.when_str(case_id, 'layout_policy')!)
			osp := drift_parse_opset(ctx.when_str(case_id, 'opset_policy')!)
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   lp
				opset_policy:    osp
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			shp2 := tensor.shape_1d(2)!
			ins := [
				models.TensorSpec{
					name:         'x'
					shape:        shp2
					dtype:        .f64
					order:        .row_major
					quantization: .fp64
				},
			]
			outs := [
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
					ins.free()
					outs.free()
				}
			}
			man := models.Manifest{
				model_id:            'drift-m'
				version:             '1.0.0'
				format_version:      1
				artifact_digest:     dig
				artifact_size_bytes: u64(model.len)
				tokenizer_id:        'tok'
				tokenizer_digest:    ai.digest_str('tok')
				quantization:        .fp64
				license:             models.ModelLicense{
					spdx_id:                'MIT'
					class:                  .permissive_oss
					origin_url:             'https://example.org/m'
					commercial_allowed:     true
					redistribution_allowed: true
				}
				inputs:              ins
				outputs:             outs
				max_context_tokens:  16
			}
			mut pol := models.ModelPolicy{
				allowed_licenses:      [.permissive_oss]
				allowed_quantizations: [.fp64]
				commercial_policy:     .require_commercial_allowed
				max_artifact_bytes:    1024 * 1024
				max_manifest_bytes:    65536
				expected_tokenizer_id: 'tok'
			}
			defer {
				unsafe {
					pol.allowed_licenses.free()
					pol.allowed_quantizations.free()
				}
			}
			mut sess := inference.new_session(man, model, pol, rt.provider_ref()!, inf_opts)!
			defer {
				sess.destroy()
			}
			xd := [4.0, 5.0]
			defer {
				unsafe { xd.free() }
			}
			mut xt := tensor.from_slice(xd, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}
			mut budget := resources.new_budget(resources.BudgetOptions{
				limits:            resources.Limits{
					soft: resources.finite_limit(16)
					hard: resources.finite_limit(16)
				}
				max_active_leases: 4
			})!
			defer {
				budget.destroy()
			}
			mut out := sess.run_owned(unsafe { &ctx_box[0] }, inputs, mut budget)!
			ov := out.view()!
			dst_buf[0] = ov.at_1d(0)!
			dst_buf[1] = ov.at_1d(1)!
			observed_writes << 'dst'
			rep_plain := rt.memory_report()
			rep_b := rt.memory_report_with_budget(&budget)
			int_out = i64(rep_b.lease_bytes)
			int_sec = i64(rep_plain.copy_bytes)
			bool_out = rep_plain.lease_bytes == 0 && rep_b.has_native_arena
				&& rep_b.native_arena_bytes > 0
			out.destroy()
			bool_sec = budget.used() == 0 && rt.memory_report_with_budget(&budget).lease_bytes == 0
		}
		'run_timed_clamped' {
			mk := ctx.when_str(case_id, 'model_kind')!
			lp := drift_parse_layout(ctx.when_str(case_id, 'layout_policy')!)
			osp := drift_parse_opset(ctx.when_str(case_id, 'opset_policy')!)
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   lp
				opset_policy:    osp
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			shp2 := tensor.shape_1d(2)!
			ins := [
				models.TensorSpec{
					name:         'x'
					shape:        shp2
					dtype:        .f64
					order:        .row_major
					quantization: .fp64
				},
			]
			outs := [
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
					ins.free()
					outs.free()
				}
			}
			man := models.Manifest{
				model_id:            'drift-timed'
				version:             '1.0.0'
				format_version:      1
				artifact_digest:     dig
				artifact_size_bytes: u64(model.len)
				tokenizer_id:        'tok'
				tokenizer_digest:    ai.digest_str('tok')
				quantization:        .fp64
				license:             models.ModelLicense{
					spdx_id:                'MIT'
					class:                  .permissive_oss
					origin_url:             'https://example.org/m'
					commercial_allowed:     true
					redistribution_allowed: true
				}
				inputs:              ins
				outputs:             outs
				max_context_tokens:  16
			}
			mut pol := models.ModelPolicy{
				allowed_licenses:      [.permissive_oss]
				allowed_quantizations: [.fp64]
				commercial_policy:     .require_commercial_allowed
				max_artifact_bytes:    1024 * 1024
				max_manifest_bytes:    65536
				expected_tokenizer_id: 'tok'
			}
			defer {
				unsafe {
					pol.allowed_licenses.free()
					pol.allowed_quantizations.free()
				}
			}
			mut sess := inference.new_session(man, model, pol, rt.provider_ref()!, inf_opts)!
			defer {
				sess.destroy()
			}
			xd := [4.0, 5.0]
			defer {
				unsafe { xd.free() }
			}
			mut xt := tensor.from_slice(xd, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}
			mut budget := resources.new_budget(resources.BudgetOptions{
				limits:            resources.Limits{
					soft: resources.finite_limit(64)
					hard: resources.finite_limit(64)
				}
				max_active_leases: 4
			})!
			defer {
				budget.destroy()
			}
			ctx_opts := bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			}
			// Parent has a tight 3 ms deadline while opts.timeout_ms is 5000 ms: proves clamping!
			mut tclk := []DriftClockState{len: 1, cap: 1}
			tclk[0] = DriftClockState{
				calls:        0
				advance_at:   999
				base_mono_ns: 1_000_000_000
				jump_ns:      4_000_000
			}
			defer {
				unsafe { tclk.free() }
			}
			clk_src := bctx.new_monotonic_source(drift_step_mono, voidptr(unsafe { &tclk[0] }),
				88)!
			mut troot := bctx.background_with_clock(clk_src)!
			defer {
				troot.destroy()
			}
			tp, mut tcancel := bctx.with_timeout(mut troot, 3 * 1_000_000, ctx_opts)!
			mut tp_box := []bctx.Context{cap: 1}
			unsafe { tp_box.flags.set(.noslices) }
			tp_box << tp
			defer {
				tcancel.close()
				tp_box[0].destroy()
				unsafe { tp_box.free() }
			}
			tclk[0].calls = 0
			mut out := sess.run_timed(mut tp_box[0], inputs, mut budget, ctx_opts)!
			calls_per_timed := tclk[0].calls
			ov := out.view()!
			dst_buf[0] = ov.at_1d(0)!
			dst_buf[1] = ov.at_1d(1)!
			observed_writes << 'dst'
			int_out = i64(out.reserved_bytes())
			bool_out = ov.at_1d(0)! == 9.0 && ov.at_1d(1)! == -2.0
			out.destroy()
			// Second run_timed: parent is VALID at entry, OrtRun executes (run_count increments),
			// then on the final post-run check (call == calls_per_timed) clock advances +4 ms
			// (> parent 3 ms clamped deadline, < 5000 ms opts.timeout_ms)!
			runs_before_clamp := rt.run_count()
			tclk[0].calls = 0
			tclk[0].advance_at = calls_per_timed
			mut clamped_rejected := false
			if mut o2 := sess.run_timed(mut tp_box[0], inputs, mut budget, ctx_opts) {
				o2.destroy()
			} else {
				clamped_rejected = (errors.code_of(err) == ortcpu.err_deadline_exceeded
					|| errors.code_of(err) == inference.err_deadline_exceeded)
					&& rt.run_count() == runs_before_clamp + 1
				errors.destroy_error(err)
			}
			bool_sec = budget.used() == 0 && clamped_rejected
		}
		'open_wrong_digest' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			bad_dig := inspect.digest_from_hex('0000000000000000000000000000000000000000000000000000000000000000')!
			// Pass nonexistent library_path: getting 272006 (not 272004) proves digest check runs BEFORE loading ORT!
			if mut rt := ortcpu.open(model, bad_dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    '/nonexistent/ortcpu/must-not-load.so'
			})
			{
				rt.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
		}
		'open_f32_rejected' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			if mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})
			{
				rt.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
		}
		'open_dynamic_rejected' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			if mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})
			{
				rt.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
		}
		'open_external_and_opset' {
			mk := ctx.when_str(case_id, 'model_kind')!
			osp := drift_parse_opset(ctx.when_str(case_id, 'opset_policy')!)
			mext := drift_build_model(mk)!
			mrelu := drift_build_model('relu_f64_1d')!
			defer {
				unsafe {
					mext.free()
					mrelu.free()
				}
			}
			// Pass nonexistent library_path: proves protobuf policy rejects BEFORE loading ORT!
			cfg := ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    osp
				library_path:    '/nonexistent/ortcpu/must-not-load.so'
			}
			if mut rt1 := ortcpu.open(mext, inspect.sha256_bytes(mext), cfg) {
				rt1.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
			if mut rt2 := ortcpu.open(mrelu, inspect.sha256_bytes(mrelu), cfg) {
				rt2.destroy()
			} else {
				bool_sec = errors.code_of(err) == ortcpu.err_unsupported_opset
				errors.destroy_error(err)
			}
		}
		'layout_copy_budget' {
			mk := ctx.when_str(case_id, 'model_kind')!
			lp := drift_parse_layout(ctx.when_str(case_id, 'layout_policy')!)
			max_cp := int(ctx.when_int(case_id, 'max_copy_bytes')!)
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			src_shp := tensor.shape_2d(3, 2)!
			out_shp := tensor.shape_2d(2, 2)!
			backing := [1.5, -1.0, 2.0, 0.5, 4.0, 2.0]
			defer {
				unsafe { backing.free() }
			}
			mut st := tensor.from_slice(backing, src_shp, .row_major)!
			defer {
				st.destroy()
			}
			nc_view := st.as_view()!.transpose_2d()!
			inputs := [inference.bind_view('x', nc_view)!]
			defer {
				unsafe { inputs.free() }
			}

			mut box_d := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			box_d[0] = tensor.mut_view_from_slice(mut dst_buf, out_shp, .row_major)!
			defer {
				unsafe { box_d.free() }
			}

			// First verify require_contiguous rejects non-contiguous without copy.
			mut rt_req := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  max_cp
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})!
			defer {
				rt_req.destroy()
			}
			pr := rt_req.provider_ref()!
			if _ := pr.run_fn(pr.self, unsafe { &ctx_box[0] }, inputs, mut box_d[0], inf_opts) {
			} else {
				bool_out = errors.code_of(err) == ortcpu.err_layout_incompatible
					&& rt_req.memory_report().copy_bytes == 0
				int_sec = i64(rt_req.memory_report().copy_bytes)
				errors.destroy_error(err)
			}

			// Now verify copy_within_budget succeeds and charges exact 48 bytes.
			mut rt_cp := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  max_cp
				layout_policy:   lp
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})!
			defer {
				rt_cp.destroy()
			}
			pc := rt_cp.provider_ref()!
			pc.run_fn(pc.self, unsafe { &ctx_box[0] }, inputs, mut box_d[0], inf_opts)!
			observed_writes << 'dst'
			int_out = i64(rt_cp.memory_report().copy_bytes)
			bool_sec = math.abs(dst_buf[0] - 4.0) <= 1e-12 && math.abs(dst_buf[1] - 20.0) <= 1e-12
				&& math.abs(dst_buf[2] - (-0.5)) <= 1e-12 && math.abs(dst_buf[3] - 7.5) <= 1e-12
		}
		'non_finite_rejected' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			shp2 := tensor.shape_1d(2)!
			shp4 := tensor.shape_1d(4)!
			mut full_mv := tensor.mut_view_from_slice(mut dst_buf, shp4, .row_major)!
			mut box_d := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			box_d[0] = full_mv.slice_axis_mut(0, 0, 2, 1)!
			defer {
				unsafe { box_d.free() }
			}
			pref := rt.provider_ref()!

			// Overflowing output -> Inf rejected (actual dst_buf remains untouched).
			bx := [10.0, 10.0]
			defer {
				unsafe { bx.free() }
			}
			mut xt := tensor.from_slice(bx, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}
			if _ := pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut box_d[0], inf_opts) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = dst_buf[0] == 777.0 && dst_buf[1] == 888.0
			}

			// NaN input also rejected without mutating actual dst_buf.
			nx := [math.nan(), 1.0]
			defer {
				unsafe { nx.free() }
			}
			mut xtn := tensor.from_slice(nx, shp2, .row_major)!
			defer {
				xtn.destroy()
			}
			in_n := [inference.bind_view('x', xtn.as_view()!)!]
			defer {
				unsafe { in_n.free() }
			}
			if _ := pref.run_fn(pref.self, unsafe { &ctx_box[0] }, in_n, mut box_d[0], inf_opts) {
			} else {
				bool_sec = errors.code_of(err) == ortcpu.err_nan_or_inf && dst_buf[0] == 777.0
					&& dst_buf[1] == 888.0
				errors.destroy_error(err)
			}
		}
		'post_run_deadline_discard' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			shp2 := tensor.shape_1d(2)!
			shp4 := tensor.shape_1d(4)!
			xd := [4.0, 5.0]
			defer {
				unsafe { xd.free() }
			}
			mut xt := tensor.from_slice(xd, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}
			mut full_mv := tensor.mut_view_from_slice(mut dst_buf, shp4, .row_major)!
			mut box_d := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			box_d[0] = full_mv.slice_axis_mut(0, 0, 2, 1)!
			defer {
				unsafe { box_d.free() }
			}

			mut cstate := []DriftClockState{len: 1, cap: 1}
			cstate[0] = DriftClockState{
				calls:        0
				advance_at:   999
				base_mono_ns: 1_000_000_000
				jump_ns:      10_000_000
			}
			defer {
				unsafe { cstate.free() }
			}
			clk := bctx.new_monotonic_source(drift_step_mono, voidptr(unsafe { &cstate[0] }),
				77)!
			mut parent := bctx.background_with_clock(clk)!
			defer {
				parent.destroy()
			}
			child, mut cancel := bctx.with_timeout(mut parent, 5 * 1_000_000, bctx.ContextOptions{
				max_callbacks: 4
				max_children:  4
			})!
			mut ch_box := []bctx.Context{cap: 1}
			unsafe { ch_box.flags.set(.noslices) }
			ch_box << child
			defer {
				cancel.close()
				ch_box[0].destroy()
				unsafe { ch_box.free() }
			}
			// Reset after child creation so pre-run calls (1,2) pass, OrtRun runs, and post-run call (3) expires!
			cstate[0].calls = 0
			cstate[0].advance_at = 3
			pref := rt.provider_ref()!
			if _ := pref.run_fn(pref.self, unsafe { &ch_box[0] }, inputs, mut box_d[0], inf_opts) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = rt.run_count() == 1 && cstate[0].calls == 3 && dst_buf[0] == 777.0
					&& dst_buf[1] == 888.0
				bool_sec = rt.in_flight() == 0
			}
		}
		'quiescent_close' {
			mk := ctx.when_str(case_id, 'model_kind')!
			model := drift_build_model(mk)!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})!
			defer {
				rt.destroy()
			}
			pref := rt.provider_ref()!
			mut flags := []u64{len: 3, cap: 3} // [0]=started, [1]=done, [2]=stop
			mut jobs := []DriftQuiesceJob{len: 2, cap: 2}
			for i := 0; i < 2; i++ {
				jobs[i] = DriftQuiesceJob{
					pref:    pref
					started: unsafe { &flags[0] }
					done:    unsafe { &flags[1] }
					stop:    unsafe { &flags[2] }
				}
			}
			t0 := spawn drift_quiesce_worker(unsafe { &jobs[0] })
			t1 := spawn drift_quiesce_worker(unsafe { &jobs[1] })
			mut spins := 0
			for stdatomic.load_u64(unsafe { &flags[0] }) < 2 && spins < 20_000 {
				time.sleep(100 * time.microsecond)
				spins++
			}
			spins = 0
			for rt.run_count() < 2 && stdatomic.load_u64(unsafe { &flags[1] }) < 2 && spins < 20_000 {
				time.sleep(100 * time.microsecond)
				spins++
			}
			rt.close()!
			int_out = i64(rt.in_flight())
			stdatomic.store_u64(unsafe { &flags[2] }, 1)
			t0.wait()
			t1.wait()
			workers_ok := (jobs[0].ok_runs + jobs[1].ok_runs) >= 2 && jobs[0].saw_cl
				&& jobs[1].saw_cl
			unsafe {
				jobs.free()
				flags.free()
			}
			bool_out = workers_ok && !rt.is_valid() && !rt.memory_report().has_native_arena
			shp2 := tensor.shape_1d(2)!
			shp4 := tensor.shape_1d(4)!
			xd := [4.0, 5.0]
			defer {
				unsafe { xd.free() }
			}
			mut xt := tensor.from_slice(xd, shp2, .row_major)!
			defer {
				xt.destroy()
			}
			inputs := [inference.bind_view('x', xt.as_view()!)!]
			defer {
				unsafe { inputs.free() }
			}
			mut full_mv := tensor.mut_view_from_slice(mut dst_buf, shp4, .row_major)!
			mut box_d := []tensor.TensorMutView[f64]{len: 1, cap: 1}
			box_d[0] = full_mv.slice_axis_mut(0, 0, 2, 1)!
			defer {
				unsafe { box_d.free() }
			}
			if _ := pref.run_fn(pref.self, unsafe { &ctx_box[0] }, inputs, mut box_d[0], inf_opts) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_sec = dst_buf[0] == 777.0 && dst_buf[1] == 888.0
			}
		}
		'api_version_and_missing_lib' {
			bad_ver := u32(ctx.when_int(case_id, 'api_version')!)
			model := drift_build_model('affine_f64_1d')!
			defer {
				unsafe { model.free() }
			}
			dig := inspect.sha256_bytes(model)
			if mut rt := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     bad_ver
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    drift_lib_path()
			})
			{
				rt.destroy()
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
				bool_out = true
			}
			if mut rt2 := ortcpu.open(model, dig, ortcpu.RuntimeConfig{
				api_version:     ortcpu.ort_api_version
				intra_threads:   1
				inter_threads:   1
				max_model_bytes: 1024 * 1024
				max_copy_bytes:  4096
				layout_policy:   .require_contiguous
				opset_policy:    .strict_affine_v1
				library_path:    '/nonexistent/ortcpu/libonnxruntime.so'
			})
			{
				rt2.destroy()
			} else {
				bool_sec = errors.code_of(err) == ortcpu.err_runtime_unavailable
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported ortcpu drift operation: ${op}')
		}
	}

	dst_after := drift_snapshot_f64(dst_buf)
	defer {
		unsafe { dst_after.free() }
	}
	mut dst_frame := map[string]json2.Any{}
	dst_frame['before'] = json2.Any(dst_before)
	dst_frame['after'] = json2.Any(dst_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['dst'] = json2.Any(dst_frame)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe {
			frame_json.free()
			dst_frame.free()
			frame_map.free()
		}
	}
	ctx.check_frame(case_id, frame_json)!

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			obs_map.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_ortcpu_core_contract() ! {
	cases := [
		'affine-f64-oracle-and-linear-provider-parity',
		'run-owned-lease-and-separated-memory-report',
		'run-timed-respects-parent-deadline',
		'wrong-digest-rejected-before-session-open',
		'f32-model-rejected-before-first-inference',
		'dynamic-shape-rejected-before-first-inference',
		'external-data-and-opset-policy-enforced',
		'layout-policy-contiguous-vs-copy-budget',
		'non-finite-input-and-output-rejected-atomically',
		'post-run-deadline-discards-late-result',
		'quiescent-close-drains-inflight-and-rejects-new-runs',
		'api-version-and-missing-library-fail-closed',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'ortcpu-core'
		test:     'tools.drift.tests.ortcpu_core_drift_test#test_ortcpu_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_ortcpu_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
