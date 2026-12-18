// C FFI bindings to bridge.h for pinned ONNX Runtime C API v32 CPU f64 execution.
// Supported platform matrix: Linux x64 and Windows x64 (MinGW GCC).
module ortcpu

#flag linux -ldl -lpthread
#include "@DIR/bridge.h"

const c_ok = i32(0)
const c_err_invalid_config = i32(1)
const c_err_uninitialized = i32(2)
const c_err_closed = i32(3)
const c_err_unavailable = i32(4)
const c_err_api_version = i32(5)
const c_err_model_invalid = i32(7)
const c_err_dtype_mismatch = i32(9)
const c_err_dynamic_shape = i32(10)
const c_err_limit_exceeded = i32(12)
const c_err_shape_mismatch = i32(13)
const c_err_nan_or_inf = i32(14)
const c_err_exec_failed = i32(18)

struct C.OrtcpuNativeHandle {}

struct C.OrtcpuMemSnapshot {
mut:
	copy_bytes          u64
	last_copy_bytes     u64
	total_copy_bytes    u64
	native_arena_bytes  u64
	native_in_use_bytes u64
	has_native_arena    i32
	rss_bytes           u64
	has_rss             i32
}

fn C.ortcpu_c_open(model_bytes &u8, model_len uint, api_version u32, intra_threads i32, inter_threads i32, layout_policy i32, max_copy_bytes u64, lib_path_ptr &u8, lib_path_len i32, out_handle &&C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_run_into_buf(h &C.OrtcpuNativeHandle, in_data &f64, in_numel u64, out_buf &f64, out_numel u64) i32
fn C.ortcpu_c_record_copy_alloc(h &C.OrtcpuNativeHandle, delta_bytes u64, run_total_bytes u64)
fn C.ortcpu_c_memory_report(h &C.OrtcpuNativeHandle, out_snap &C.OrtcpuMemSnapshot)
fn C.ortcpu_c_close(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_destroy(h &C.OrtcpuNativeHandle)
fn C.ortcpu_c_is_open(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_in_flight(h &C.OrtcpuNativeHandle) u64
fn C.ortcpu_c_run_count(h &C.OrtcpuNativeHandle) u64
fn C.ortcpu_c_layout_policy(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_max_copy_bytes(h &C.OrtcpuNativeHandle) u64
fn C.ortcpu_c_input_rank(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_output_rank(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_input_dim(h &C.OrtcpuNativeHandle, axis i32) i64
fn C.ortcpu_c_output_dim(h &C.OrtcpuNativeHandle, axis i32) i64
fn C.ortcpu_c_input_numel(h &C.OrtcpuNativeHandle) u64
fn C.ortcpu_c_output_numel(h &C.OrtcpuNativeHandle) u64
fn C.ortcpu_c_input_name_len(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_output_name_len(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_input_name_byte(h &C.OrtcpuNativeHandle, idx i32) u8
fn C.ortcpu_c_output_name_byte(h &C.OrtcpuNativeHandle, idx i32) u8
fn C.ortcpu_c_ort_version_len(h &C.OrtcpuNativeHandle) i32
fn C.ortcpu_c_ort_version_byte(h &C.OrtcpuNativeHandle, idx i32) u8
