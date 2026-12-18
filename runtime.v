// Runtime lifecycle, 0-TOCTOU model open(), ai.inference.InferenceProviderRef
// integration, layout/non-finite/deadline guards, and quiescent close/destroy.
module ortcpu

import ai.inference
import ai.models
import base.context as bctx
import base.errors
import base.resources
import inspect
import math
import memory
import tensor

// Runtime owns a pinned ONNX Runtime CPU session, validated metadata, and a
// native quiescence monitor (in_flight + closed). Zero value fails closed.
// Call close() / destroy() idempotently; Runtime must outlive any borrowed
// ai.inference.Session created from provider_ref().
pub struct Runtime {
mut:
	handle       &C.OrtcpuNativeHandle = unsafe { nil }
	model_digest inspect.Digest
	input_shape  tensor.Shape
	output_shape tensor.Shape
	opset_policy OpsetPolicy
}

fn check_ctx_local(ctx &bctx.Context) ! {
	if ctx == unsafe { nil } || !ctx.is_initialized() {
		return errors.new_literal(err_invalid_context, .invalid_input, 'invalid or nil context')
	}
	ctx.check() or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_canceled {
			return errors.new_literal(err_canceled, .canceled, 'inference context canceled')
		}
		if code == bctx.err_deadline_exceeded {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'inference context deadline exceeded')
		}
		return errors.new_literal(err_invalid_context, .invalid_input, 'inference context invalid')
	}
}

fn shape_from_handle_dims(rank i32, h &C.OrtcpuNativeHandle, is_input bool) !tensor.Shape {
	if rank <= 0 || rank > tensor.max_rank {
		return errors.new_literal(err_dynamic_shape, .unsupported, 'invalid tensor rank')
	}
	mut dims := []i64{len: int(rank), cap: int(rank)}
	defer {
		unsafe { dims.free() }
	}
	for i := i32(0); i < rank; i++ {
		dims[int(i)] = if is_input {
			C.ortcpu_c_input_dim(h, i)
		} else {
			C.ortcpu_c_output_dim(h, i)
		}
	}
	return tensor.new_shape_i64(dims) or {
		errors.destroy_error(err)
		return errors.new_literal(err_dynamic_shape, .unsupported, 'invalid static tensor shape')
	}
}

fn c_name_matches_string(h &C.OrtcpuNativeHandle, is_input bool, s string) bool {
	nlen := if is_input { C.ortcpu_c_input_name_len(h) } else { C.ortcpu_c_output_name_len(h) }
	if s.len != int(nlen) {
		return false
	}
	for i := 0; i < s.len; i++ {
		b := if is_input {
			C.ortcpu_c_input_name_byte(h, i32(i))
		} else {
			C.ortcpu_c_output_name_byte(h, i32(i))
		}
		if s[i] != b {
			return false
		}
	}
	return true
}

fn c_name_is_safe_id(h &C.OrtcpuNativeHandle, is_input bool) bool {
	nlen := if is_input { C.ortcpu_c_input_name_len(h) } else { C.ortcpu_c_output_name_len(h) }
	if nlen <= 0 || nlen > 256 {
		return false
	}
	for i := i32(0); i < nlen; i++ {
		b := if is_input {
			C.ortcpu_c_input_name_byte(h, i)
		} else {
			C.ortcpu_c_output_name_byte(h, i)
		}
		is_alnum := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
		is_punct := b == `_` || b == `-` || b == `.` || b == `:` || b == `/`
		if !is_alnum && !is_punct {
			return false
		}
	}
	return true
}

// open verifies cfg, snapshots model into a private bounded buffer, computes
// SHA-256 on that exact private snapshot (true 0-TOCTOU even if caller aliases
// mutable memory), enforces self-contained ONNX ModelProto and OpsetPolicy
// checks, creates a pinned CPU session, and validates single-I/O static positive
// f64 tensor metadata strictly before the first inference.
pub fn open(model []u8, expected inspect.Digest, cfg RuntimeConfig) !Runtime {
	cfg.validate()!
	if !expected.is_valid() {
		return errors.new_literal(err_digest_mismatch, .invalid_input, 'expected model digest is not initialized')
	}
	if model.len == 0 {
		return errors.new_literal(err_model_invalid, .invalid_input, 'model bytes must not be empty')
	}
	if model.len > cfg.max_model_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'model size exceeds max_model_bytes')
	}

	// Private immutable snapshot eliminates TOCTOU against concurrent caller mutation.
	mut snap := []u8{len: model.len, cap: model.len}
	defer {
		unsafe { snap.free() }
	}
	unsafe {
		vmemcpy(voidptr(snap.data), voidptr(model.data), model.len)
	}

	actual := inspect.sha256_bytes(snap)
	if !actual.equal(expected) {
		return errors.new_literal(err_digest_mismatch, .corrupt, 'model SHA-256 digest mismatch')
	}

	// Validate ONNX ModelProto self-containment (zero external data), declared static f64 I/O, and opset policy.
	inspect_onnx_model_policy(snap, cfg.opset_policy)!

	lib_ptr := if cfg.library_path.len > 0 {
		unsafe { &u8(cfg.library_path.str) }
	} else {
		unsafe { nil }
	}
	mut raw_h := &C.OrtcpuNativeHandle(unsafe { nil })
	rc := C.ortcpu_c_open(
		unsafe { &u8(snap.data) },
		uint(snap.len),
		cfg.api_version,
		i32(cfg.intra_threads),
		i32(cfg.inter_threads),
		layout_policy_to_c(cfg.layout_policy),
		u64(cfg.max_copy_bytes),
		lib_ptr,
		i32(cfg.library_path.len),
		&raw_h,
	)
	if rc != c_ok || raw_h == unsafe { nil } {
		return map_c_error(rc)
	}

	mut ok := false
	defer {
		if !ok {
			C.ortcpu_c_destroy(raw_h)
		}
	}

	if !c_name_is_safe_id(raw_h, true) || !c_name_is_safe_id(raw_h, false) {
		return errors.new_literal(err_model_invalid, .invalid_input, 'unsafe or empty ONNX tensor name')
	}
	in_shape := shape_from_handle_dims(C.ortcpu_c_input_rank(raw_h), raw_h, true)!
	out_shape := shape_from_handle_dims(C.ortcpu_c_output_rank(raw_h), raw_h, false)!

	ok = true
	return Runtime{
		handle:       raw_h
		model_digest: actual
		input_shape:  in_shape
		output_shape: out_shape
		opset_policy: cfg.opset_policy
	}
}

// is_valid reports whether Runtime is initialized and open.
pub fn (rt &Runtime) is_valid() bool {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return false
	}
	return C.ortcpu_c_is_open(rt.handle) != 0
}

// model_digest returns the verified SHA-256 digest of the loaded ONNX model.
pub fn (rt &Runtime) model_digest() inspect.Digest {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return inspect.Digest{}
	}
	return rt.model_digest
}

// input_shape returns the validated static input tensor Shape.
pub fn (rt &Runtime) input_shape() tensor.Shape {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return tensor.Shape{}
	}
	return rt.input_shape
}

// output_shape returns the validated static output tensor Shape.
pub fn (rt &Runtime) output_shape() tensor.Shape {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return tensor.Shape{}
	}
	return rt.output_shape
}

// output_bytes returns the logical f64 output byte footprint (output_numel * 8).
pub fn (rt &Runtime) output_bytes() u64 {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return 0
	}
	return C.ortcpu_c_output_numel(rt.handle) * u64(8)
}

// input_name_matches checks whether name matches the loaded model's single input tensor name (0 alloc).
pub fn (rt &Runtime) input_name_matches(name string) bool {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return false
	}
	return c_name_matches_string(rt.handle, true, name)
}

// output_name_matches checks whether name matches the loaded model's single output tensor name (0 alloc).
pub fn (rt &Runtime) output_name_matches(name string) bool {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return false
	}
	return c_name_matches_string(rt.handle, false, name)
}

// ort_version_matches checks whether the loaded shared library version matches expected (0 alloc).
pub fn (rt &Runtime) ort_version_matches(expected string) bool {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return false
	}
	vlen := C.ortcpu_c_ort_version_len(rt.handle)
	if expected.len != int(vlen) {
		return false
	}
	for i := 0; i < expected.len; i++ {
		if expected[i] != C.ortcpu_c_ort_version_byte(rt.handle, i32(i)) {
			return false
		}
	}
	return true
}

// in_flight reports the number of currently active native runs or stat queries.
pub fn (rt &Runtime) in_flight() u64 {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return 0
	}
	return C.ortcpu_c_in_flight(rt.handle)
}

// run_count reports the total number of native OrtApi::Run invocations completed on rt.
pub fn (rt &Runtime) run_count() u64 {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return 0
	}
	return C.ortcpu_c_run_count(rt.handle)
}

// provider_descriptor_for returns the ProviderDescriptor reflecting the determinism
// guarantees of policy (.strict_affine_v1 advertises deterministic_same_hw_only: true;
// .standard_onnx_v1 sets deterministic_same_hw_only: false because standard ONNX admits
// stochastic operators such as RandomNormalLike).
pub fn provider_descriptor_for(policy OpsetPolicy) models.ProviderDescriptor {
	return models.ProviderDescriptor{
		id:           'ortcpu'
		version:      version
		backend_name: 'onnxruntime-cpu'
		capabilities: models.ProviderCapability{
			supports_tensor_inference:  true
			deterministic_same_hw_only: policy == .strict_affine_v1
		}
	}
}

// provider_descriptor returns the canonical strict_affine_v1 ProviderDescriptor for ortcpu.
pub fn provider_descriptor() models.ProviderDescriptor {
	return provider_descriptor_for(.strict_affine_v1)
}

fn shape_matches_handle(shp tensor.Shape, h &C.OrtcpuNativeHandle, is_input bool) bool {
	rank := if is_input { C.ortcpu_c_input_rank(h) } else { C.ortcpu_c_output_rank(h) }
	if !shp.is_valid() || shp.rank() != int(rank) {
		return false
	}
	for i := i32(0); i < rank; i++ {
		want := if is_input {
			C.ortcpu_c_input_dim(h, i)
		} else {
			C.ortcpu_c_output_dim(h, i)
		}
		got := shp.dim(int(i)) or {
			errors.destroy_error(err)
			return false
		}
		if got != want {
			return false
		}
	}
	return true
}

fn check_contiguous_finite(ptr &f64, numel u64, ctx &bctx.Context) ! {
	for i := u64(0); i < numel; i++ {
		if i > 0 && (i & u64(1023)) == 0 {
			check_ctx_local(ctx)!
		}
		v := unsafe { ptr[i] }
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input element')
		}
	}
}

fn pack_strided_input_finite(x tensor.TensorView[f64], mut buf []f64, ctx &bctx.Context) ! {
	shp := x.shape()
	rank := shp.rank()
	mut coords := []int{len: rank, cap: rank}
	defer {
		unsafe { coords.free() }
	}
	mut idx := u64(0)
	total := x.numel()
	for idx < total {
		if idx > 0 && (idx & u64(1023)) == 0 {
			check_ctx_local(ctx)!
		}
		v := x.at(coords) or {
			errors.destroy_error(err)
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'failed to index strided input view')
		}
		if !math.is_finite(v) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite strided input element')
		}
		buf[int(idx)] = v
		idx++
		for ax := rank - 1; ax >= 0; ax-- {
			coords[ax]++
			d := shp.dim(ax) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid shape axis')
			}
			if i64(coords[ax]) < d {
				break
			}
			coords[ax] = 0
		}
	}
}

fn write_staging_into_dst(staging []f64, mut dst tensor.TensorMutView[f64]) ! {
	total := u64(staging.len)
	if dst.is_c_contiguous() {
		mut dst_mv := dst.as_memory_mut_view() or {
			errors.destroy_error(err)
			return errors.new_literal(err_layout_incompatible, .invalid_input, 'failed to obtain contiguous destination view')
		}
		dst_ptr := unsafe { &f64(dst_mv.raw_mut_ptr()) }
		if dst_ptr == unsafe { nil } {
			return errors.new_literal(err_execution_failed, .unavailable, 'nil buffer pointer during output commit')
		}
		byte_len := memory.checked_mul_u64(total, u64(8)) or {
			errors.destroy_error(err)
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output byte count overflow')
		}
		if byte_len > u64(max_int) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output byte count exceeds max_int')
		}
		unsafe {
			vmemcpy(voidptr(dst_ptr), voidptr(staging.data), int(byte_len))
		}
		return
	}
	shp := dst.shape()
	rank := shp.rank()
	mut coords := []int{len: rank, cap: rank}
	defer {
		unsafe { coords.free() }
	}
	mut idx := u64(0)
	for idx < total {
		dst.set(coords, staging[int(idx)]) or {
			errors.destroy_error(err)
			return errors.new_literal(err_shape_mismatch, .invalid_input, 'failed to write strided destination element')
		}
		idx++
		for ax := rank - 1; ax >= 0; ax-- {
			coords[ax]++
			d := shp.dim(ax) or {
				errors.destroy_error(err)
				return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid destination axis')
			}
			if i64(coords[ax]) < d {
				break
			}
			coords[ax] = 0
		}
	}
}

fn ortcpu_provider_run_fn(self voidptr, ctx &bctx.Context, inputs []inference.TensorInput, mut dst tensor.TensorMutView[f64], opts inference.InferenceOptions) ! {
	if self == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil ortcpu runtime handle')
	}
	h := unsafe { &C.OrtcpuNativeHandle(self) }
	if C.ortcpu_c_is_open(h) == 0 {
		return errors.new_literal(err_closed, .closed, 'ortcpu runtime is closed')
	}

	// Pre-run deadline/cancellation check.
	check_ctx_local(ctx)!

	// Full InferenceOptions validation on direct provider calls as well as Session calls.
	opts.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid inference options')
	}
	if opts.nan_policy != .reject {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ortcpu v1 requires nan_policy == .reject')
	}
	if opts.precision != .fp64_strict || !opts.device.is_cpu() {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'ortcpu v1 requires cpu fp64_strict execution')
	}
	if inputs.len != 1 || !inputs[0].is_valid() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'ortcpu v1 requires exactly 1 valid TensorInput')
	}
	if !c_name_matches_string(h, true, inputs[0].name) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'input tensor name does not match ONNX model')
	}
	if !dst.is_valid() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'invalid destination tensor view')
	}
	x := inputs[0].view
	if x.dtype() != .f64 || !x.device().is_cpu() || dst.dtype() != .f64 || !dst.device().is_cpu() {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'ortcpu v1 requires cpu f64 input and destination tensors')
	}
	if !shape_matches_handle(x.shape(), h, true) || !shape_matches_handle(dst.shape(), h, false) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'input or destination shape does not match ONNX model')
	}

	in_numel := C.ortcpu_c_input_numel(h)
	out_numel := C.ortcpu_c_output_numel(h)
	in_bytes := memory.checked_mul_u64(in_numel, u64(8)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input byte size overflow')
	}
	out_bytes := memory.checked_mul_u64(out_numel, u64(8)) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output byte size overflow')
	}
	if out_bytes > opts.max_memory_bytes {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output size exceeds InferenceOptions.max_memory_bytes')
	}
	if out_numel > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'output element count exceeds max_int')
	}

	layout_pol := C.ortcpu_c_layout_policy(h)
	max_copy := C.ortcpu_c_max_copy_bytes(h)
	x_contig := x.is_c_contiguous()
	dst_contig := dst.is_c_contiguous()

	if layout_pol == 1 && (!x_contig || !dst_contig) {
		return errors.new_literal(err_layout_incompatible, .invalid_input, 'non-contiguous tensor layout rejected by require_contiguous policy')
	}

	// Layout-adaptation copy accounting checked strictly BEFORE allocating any scratch:
	//   - non-contiguous input packs into in_scratch (in_bytes)
	//   - non-contiguous dst stages through out_staging for strided scatter (out_bytes)
	// Contiguous inputs/destinations incur 0 layout-copy bytes.
	in_copy := if x_contig { u64(0) } else { in_bytes }
	out_copy := if dst_contig { u64(0) } else { out_bytes }
	planned_layout_copy := memory.checked_add_u64(in_copy, out_copy) or {
		errors.destroy_error(err)
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'layout copy byte accounting overflow')
	}
	if planned_layout_copy > max_copy {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'required layout copy bytes exceed max_copy_bytes')
	}

	mut in_scratch := []f64{}
	defer {
		if in_scratch.cap > 0 {
			unsafe { in_scratch.free() }
		}
	}
	mut in_ptr := &f64(unsafe { nil })
	if x_contig {
		mv := x.as_memory_view() or {
			errors.destroy_error(err)
			return errors.new_literal(err_layout_incompatible, .invalid_input, 'failed to borrow contiguous input view')
		}
		in_ptr = unsafe { &f64(mv.raw_ptr()) }
		check_contiguous_finite(in_ptr, in_numel, ctx)!
	} else {
		if in_numel > u64(max_int) {
			return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'input element count exceeds max_int')
		}
		in_scratch = []f64{len: int(in_numel), cap: int(in_numel)}
		// Account input layout scratch at allocation time so failed packing is still visible.
		C.ortcpu_c_record_copy_alloc(h, in_copy, in_copy)
		pack_strided_input_finite(x, mut in_scratch, ctx)!
		in_ptr = unsafe { &f64(in_scratch.data) }
	}

	// Recheck context immediately before crossing into native OrtRun.
	check_ctx_local(ctx)!

	// Stage native ORT output outside in_flight so post-run ctx.check() callbacks
	// invoking rt.close() can never deadlock, and dst is never mutated on error/timeout.
	mut out_staging := []f64{len: int(out_numel), cap: int(out_numel)}
	defer {
		unsafe { out_staging.free() }
	}
	if out_copy > 0 {
		// Record ONLY the incremental out_copy delta while reporting the full per-run total (in_copy + out_copy).
		C.ortcpu_c_record_copy_alloc(h, out_copy, planned_layout_copy)
	} else if in_copy == 0 {
		C.ortcpu_c_record_copy_alloc(h, 0, 0)
	}

	rc := C.ortcpu_c_run_into_buf(h, in_ptr, in_numel, unsafe { &f64(out_staging.data) },
		out_numel)

	// Post-run context check runs unconditionally (even on native error/NaN) after
	// in_flight has been released, giving deadline/cancellation deterministic precedence
	// and discarding any late output without touching dst.
	check_ctx_local(ctx)!
	if rc != c_ok {
		return map_c_error(rc)
	}

	// Commit validated finite output into dst.
	write_staging_into_dst(out_staging, mut dst)!
}

// provider_ref returns an ai.inference.InferenceProviderRef borrowing rt's native
// handle (zero heap allocations; rt must outlive any ai.inference.Session using it).
pub fn (rt &Runtime) provider_ref() !inference.InferenceProviderRef {
	if rt == unsafe { nil } || rt.handle == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ortcpu runtime is not initialized')
	}
	if C.ortcpu_c_is_open(rt.handle) == 0 {
		return errors.new_literal(err_closed, .closed, 'ortcpu runtime is closed')
	}
	return inference.InferenceProviderRef{
		self:                   voidptr(rt.handle)
		run_fn:                 ortcpu_provider_run_fn
		loaded_artifact_digest: rt.model_digest
		descriptor:             provider_descriptor_for(rt.opset_policy)
	}
}

// memory_report returns separated memory accounting for layout copies, ORT native
// CPU arena allocations, and OS process RSS. lease_bytes is 0 here because Runtime
// does not hold a base.resources.Budget directly; use memory_report_with_budget to
// combine a caller's live Budget.used() alongside native and RSS metrics.
pub fn (rt &Runtime) memory_report() MemoryReport {
	mut snap := C.OrtcpuMemSnapshot{}
	h := if rt == unsafe { nil } { &C.OrtcpuNativeHandle(unsafe { nil }) } else { rt.handle }
	C.ortcpu_c_memory_report(h, &snap)
	return MemoryReport{
		lease_bytes:         0
		copy_bytes:          snap.copy_bytes
		last_copy_bytes:     snap.last_copy_bytes
		total_copy_bytes:    snap.total_copy_bytes
		native_arena_bytes:  snap.native_arena_bytes
		native_in_use_bytes: snap.native_in_use_bytes
		has_native_arena:    snap.has_native_arena != 0
		rss_bytes:           snap.rss_bytes
		has_rss:             snap.has_rss != 0
	}
}

// memory_report_with_budget combines the caller's live base.resources.Budget.used()
// (V-side Lease bytes from ai.inference.Session.run_owned / run_timed) with ortcpu's
// separated layout-copy, native ORT arena, and OS RSS metrics.
pub fn (rt &Runtime) memory_report_with_budget(budget &resources.Budget) MemoryReport {
	base_rep := rt.memory_report()
	lease_b := if budget != unsafe { nil } {
		budget.used()
	} else {
		u64(0)
	}
	return MemoryReport{
		lease_bytes:         lease_b
		copy_bytes:          base_rep.copy_bytes
		last_copy_bytes:     base_rep.last_copy_bytes
		total_copy_bytes:    base_rep.total_copy_bytes
		native_arena_bytes:  base_rep.native_arena_bytes
		native_in_use_bytes: base_rep.native_in_use_bytes
		has_native_arena:    base_rep.has_native_arena
		rss_bytes:           base_rep.rss_bytes
		has_rss:             base_rep.has_rss
	}
}

// close prevents new inferences from starting, blocks until all in-flight native
// runs and stat queries reach quiescence (in_flight == 0), and releases native
// ORT resources idempotently. Safe to call concurrently with active provider runs.
pub fn (mut rt Runtime) close() ! {
	if rt.handle == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'ortcpu runtime is not initialized')
	}
	rc := C.ortcpu_c_close(rt.handle)
	if rc != c_ok {
		return map_c_error(rc)
	}
}

// destroy releases native ORT resources and synchronization primitives and zeroes
// Runtime idempotently under -gc none. Requires exclusive ownership: callers must
// join all worker threads and retire all borrowed provider references beforehand.
pub fn (mut rt Runtime) destroy() {
	if rt.handle == unsafe { nil } {
		return
	}
	h := rt.handle
	rt.handle = unsafe { nil }
	C.ortcpu_c_destroy(h)
	rt = Runtime{}
}
