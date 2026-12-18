// Module ortcpu implements an optional ONNX Runtime C API CPU f64 inference
// provider for radoxv/ai.inference with 0-TOCTOU SHA-256 model integrity,
// static-shape fail-closed admission, quiescent teardown, and explicitly
// separated Lease / layout-copy / native ORT arena / OS RSS memory reporting.
module ortcpu

import base.errors

// version matches v.mod.
pub const version = '0.1.0'

// ort_api_version is the pinned ONNX Runtime C API version (microsoft/onnxruntime v1.32.0).
pub const ort_api_version = u32(32)

// pinned_ort_version is the pinned upstream microsoft/onnxruntime release version.
pub const pinned_ort_version = '1.32.0'

// Hard fail-closed upper bounds for RuntimeConfig limits.
pub const max_threads = 256
pub const hard_max_model_bytes = 256 * 1024 * 1024
pub const hard_max_copy_bytes = 256 * 1024 * 1024

// Local stable error codes for module ortcpu (272000..272099 within 272000..273999).
pub const err_invalid_config = 272001
pub const err_uninitialized = 272002
pub const err_closed = 272003
pub const err_runtime_unavailable = 272004
pub const err_api_version_mismatch = 272005
pub const err_digest_mismatch = 272006
pub const err_model_invalid = 272007
pub const err_unsupported_opset = 272008
pub const err_dtype_mismatch = 272009
pub const err_dynamic_shape = 272010
pub const err_layout_incompatible = 272011
pub const err_limit_exceeded = 272012
pub const err_shape_mismatch = 272013
pub const err_nan_or_inf = 272014
pub const err_invalid_context = 272015
pub const err_canceled = 272016
pub const err_deadline_exceeded = 272017
pub const err_execution_failed = 272018

// LayoutPolicy governs handling of non-contiguous input/destination TensorViews.
// Zero value .unset fails closed.
pub enum LayoutPolicy {
	unset
	require_contiguous
	copy_within_budget
}

// OpsetPolicy governs which ONNX opsets and operators are admitted by open().
// Zero value .unset fails closed.
pub enum OpsetPolicy {
	unset
	strict_affine_v1
	standard_onnx_v1
}

// RuntimeConfig specifies pinned C API version, CPU thread bounds, model/copy
// ceilings, layout/opset policies, and an optional explicit library path.
// Zero value RuntimeConfig{} fails closed.
pub struct RuntimeConfig {
pub:
	api_version     u32
	intra_threads   int
	inter_threads   int
	max_model_bytes int
	max_copy_bytes  int
	layout_policy   LayoutPolicy
	opset_policy    OpsetPolicy
	library_path    string
}

// MemoryReport reports strictly separated memory accounting across V-side
// base.resources Leases, ortcpu layout-copy scratch, ONNX Runtime native CPU
// arena allocations, and OS process Resident Set Size (RSS).
pub struct MemoryReport {
pub:
	lease_bytes         u64
	copy_bytes          u64
	last_copy_bytes     u64
	total_copy_bytes    u64
	native_arena_bytes  u64
	native_in_use_bytes u64
	has_native_arena    bool
	rss_bytes           u64
	has_rss             bool
}

// validate checks RuntimeConfig fail-closed invariants.
pub fn (cfg RuntimeConfig) validate() ! {
	if cfg.api_version == 0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'api_version must be non-zero')
	}
	if cfg.intra_threads <= 0 || cfg.intra_threads > max_threads {
		return errors.new_literal(err_invalid_config, .invalid_input, 'intra_threads out of valid range')
	}
	if cfg.inter_threads <= 0 || cfg.inter_threads > max_threads {
		return errors.new_literal(err_invalid_config, .invalid_input, 'inter_threads out of valid range')
	}
	if cfg.max_model_bytes <= 0 || cfg.max_model_bytes > hard_max_model_bytes {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_model_bytes out of valid range')
	}
	if cfg.max_copy_bytes <= 0 || cfg.max_copy_bytes > hard_max_copy_bytes {
		return errors.new_literal(err_invalid_config, .invalid_input, 'max_copy_bytes out of valid range')
	}
	if cfg.layout_policy != .require_contiguous && cfg.layout_policy != .copy_within_budget {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid or unset layout_policy')
	}
	if cfg.opset_policy != .strict_affine_v1 && cfg.opset_policy != .standard_onnx_v1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid or unset opset_policy')
	}
	if cfg.library_path.len > 4095 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'library_path exceeds maximum length')
	}
	for i := 0; i < cfg.library_path.len; i++ {
		if cfg.library_path[i] == 0 {
			return errors.new_literal(err_invalid_config, .invalid_input, 'library_path contains interior NUL byte')
		}
	}
	if cfg.api_version != ort_api_version {
		return errors.new_literal(err_api_version_mismatch, .unsupported, 'requested api_version does not match pinned ORT API version')
	}
}

fn layout_policy_to_c(p LayoutPolicy) i32 {
	return match p {
		.require_contiguous { i32(1) }
		.copy_within_budget { i32(2) }
		.unset { i32(0) }
	}
}

fn map_c_error(rc i32) IError {
	return match rc {
		c_err_invalid_config {
			errors.new_literal(err_invalid_config, .invalid_input, 'invalid ortcpu configuration')
		}
		c_err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'ortcpu runtime is not initialized')
		}
		c_err_closed {
			errors.new_literal(err_closed, .closed, 'ortcpu runtime is closed')
		}
		c_err_unavailable {
			errors.new_literal(err_runtime_unavailable, .unavailable, 'onnxruntime shared library unavailable')
		}
		c_err_api_version {
			errors.new_literal(err_api_version_mismatch, .unsupported, 'onnxruntime C API version mismatch')
		}
		c_err_model_invalid {
			errors.new_literal(err_model_invalid, .invalid_input, 'invalid ONNX model or unsupported I/O signature')
		}
		c_err_dtype_mismatch {
			errors.new_literal(err_dtype_mismatch, .invalid_input, 'ONNX model requires static f64 (DOUBLE) input and output tensors')
		}
		c_err_dynamic_shape {
			errors.new_literal(err_dynamic_shape, .unsupported, 'ONNX model has dynamic or non-positive tensor dimensions')
		}
		c_err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'ortcpu tensor or buffer limit exceeded')
		}
		c_err_shape_mismatch {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'tensor shape mismatch during ortcpu execution')
		}
		c_err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value detected in ortcpu output')
		}
		c_err_exec_failed {
			errors.new_literal(err_execution_failed, .unavailable, 'onnxruntime native execution failed')
		}
		else {
			errors.new_literal(err_execution_failed, .unavailable, 'onnxruntime native execution failed')
		}
	}
}
