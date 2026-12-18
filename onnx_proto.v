// Bounded zero-allocation ONNX ModelProto protobuf wire inspector.
// Enforces:
//   - Strict minimal 32-bit protobuf tags (blocks 5-byte tag truncation smuggling)
//   - Exact onnx.proto3 field numbers and wire types on all critical fields
//   - Self-contained initializers (zero external_data / non-default data_location
//     across graph initializers, sparse initializers, AttributeProto t=5/tensors=10,
//     and recursive subgraphs g=6/graphs=11)
//   - Single-input / single-output static positive DOUBLE (f64) ValueInfoProto
//     declarations with safe <=128-byte ASCII names and no overridable initializers
//   - Explicit OpsetPolicy allow-list (.strict_affine_v1 / .standard_onnx_v1),
//     unique normalized default domain, opset 11..=25, zero training_info/functions.
module ortcpu

import base.errors
import tensor

const max_onnx_proto_depth = 4
const min_onnx_opset_version = u64(11)
const max_onnx_opset_version = u64(25)
const max_onnx_ir_version = u64(32)
const max_tensor_name_bytes = 128

struct ProtoSpan {
	start int
	end   int
}

struct ProtoVarint {
	val  u64
	next int
}

struct ProtoTag {
	field_num u32
	wire_type u32
	next      int
}

// proto_read_tag decodes a strict minimal 32-bit protobuf field tag.
// Rejects tags > 0xFFFF_FFFF, > 5 bytes, non-minimal overlong encodings,
// field_num == 0, and unsupported wire types (including groups 3/4).
fn proto_read_tag(data []u8, pos int, end int) !ProtoTag {
	mut idx := pos
	mut result := u64(0)
	mut shift := u32(0)
	mut count := 0
	for count < 5 {
		if idx >= end {
			return errors.new_literal(err_model_invalid, .invalid_input, 'truncated protobuf tag')
		}
		b := data[idx]
		idx++
		count++
		if count == 5 && (b & 0xf0) != 0 {
			return errors.new_literal(err_model_invalid, .invalid_input, 'oversized protobuf tag exceeds 32 bits')
		}
		result |= u64(b & 0x7f) << shift
		if (b & 0x80) == 0 {
			if count > 1 && b == 0 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'non-minimal protobuf tag encoding')
			}
			if result > u64(0xffff_ffff) {
				return errors.new_literal(err_model_invalid, .invalid_input, 'protobuf tag exceeds 32-bit range')
			}
			field_num := u32(result >> 3)
			wire_type := u32(result & u64(0x07))
			if field_num == 0 || field_num > u32(536_870_911) {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid protobuf field number')
			}
			if wire_type != 0 && wire_type != 1 && wire_type != 2 && wire_type != 5 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'unsupported protobuf wire type')
			}
			return ProtoTag{
				field_num: field_num
				wire_type: wire_type
				next:      idx
			}
		}
		shift += 7
	}
	return errors.new_literal(err_model_invalid, .invalid_input, 'malformed protobuf tag')
}

fn proto_read_varint(data []u8, pos int, end int) !ProtoVarint {
	mut idx := pos
	mut result := u64(0)
	mut shift := u32(0)
	for count := 0; count < 10; count++ {
		if idx >= end {
			return errors.new_literal(err_model_invalid, .invalid_input, 'truncated protobuf varint')
		}
		b := data[idx]
		idx++
		if count == 9 && (b & 0xfe) != 0 {
			return errors.new_literal(err_model_invalid, .invalid_input, 'overflowing protobuf varint')
		}
		result |= u64(b & 0x7f) << shift
		if (b & 0x80) == 0 {
			return ProtoVarint{
				val:  result
				next: idx
			}
		}
		shift += 7
	}
	return errors.new_literal(err_model_invalid, .invalid_input, 'malformed protobuf varint')
}

fn proto_read_bytes_span(data []u8, pos int, end int) !ProtoSpan {
	lv := proto_read_varint(data, pos, end)!
	if lv.val > u64(end - lv.next) {
		return errors.new_literal(err_model_invalid, .invalid_input, 'truncated protobuf length-delimited field')
	}
	s_end := lv.next + int(lv.val)
	return ProtoSpan{
		start: lv.next
		end:   s_end
	}
}

fn proto_skip_field(data []u8, wire_type u32, pos int, end int) !int {
	match wire_type {
		0 {
			v := proto_read_varint(data, pos, end)!
			return v.next
		}
		1 {
			if end - pos < 8 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'truncated protobuf fixed64 field')
			}
			return pos + 8
		}
		2 {
			sp := proto_read_bytes_span(data, pos, end)!
			return sp.end
		}
		5 {
			if end - pos < 4 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'truncated protobuf fixed32 field')
			}
			return pos + 4
		}
		else {
			return errors.new_literal(err_model_invalid, .invalid_input, 'unsupported protobuf wire type')
		}
	}
}

fn span_equals_ascii(data []u8, sp ProtoSpan, lit string) bool {
	if sp.end - sp.start != lit.len {
		return false
	}
	for i := 0; i < lit.len; i++ {
		if data[sp.start + i] != lit[i] {
			return false
		}
	}
	return true
}

fn spans_equal(data []u8, a ProtoSpan, b ProtoSpan) bool {
	if a.end - a.start != b.end - b.start {
		return false
	}
	len := a.end - a.start
	for i := 0; i < len; i++ {
		if data[a.start + i] != data[b.start + i] {
			return false
		}
	}
	return true
}

fn span_is_safe_tensor_name(data []u8, sp ProtoSpan) bool {
	len := sp.end - sp.start
	if len <= 0 || len > max_tensor_name_bytes {
		return false
	}
	for i := 0; i < len; i++ {
		b := data[sp.start + i]
		is_alnum := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
		is_punct := b == `_` || b == `-` || b == `.` || b == `:` || b == `/`
		if !is_alnum && !is_punct {
			return false
		}
	}
	return true
}

fn is_default_onnx_domain(data []u8, sp ProtoSpan) bool {
	return sp.start == sp.end || span_equals_ascii(data, sp, 'ai.onnx')
}

fn is_strict_affine_op(data []u8, sp ProtoSpan) bool {
	return span_equals_ascii(data, sp, 'MatMul') || span_equals_ascii(data, sp, 'Gemm')
		|| span_equals_ascii(data, sp, 'Add') || span_equals_ascii(data, sp, 'Identity')
		|| span_equals_ascii(data, sp, 'Constant')
}

fn inspect_tensor_proto_with_name(data []u8, start int, end int) !ProtoSpan {
	mut pos := start
	mut name_span := ProtoSpan{}
	mut has_name := false
	mut has_loc := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// TensorProto: field 8 = name (string), 13 = external_data (repeated), 14 = data_location (enum)
		if tag.field_num == 8 {
			if tag.wire_type != 2 || has_name {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate TensorProto.name')
			}
			name_span = proto_read_bytes_span(data, pos, end)!
			has_name = true
			pos = name_span.end
			continue
		}
		if tag.field_num == 13 {
			return errors.new_literal(err_model_invalid, .invalid_input, 'external tensor data is forbidden in v1 self-contained models')
		}
		if tag.field_num == 14 {
			if tag.wire_type != 0 || has_loc {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate TensorProto.data_location')
			}
			dv := proto_read_varint(data, pos, end)!
			pos = dv.next
			if dv.val != 0 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'non-default TensorProto data_location is forbidden in v1')
			}
			has_loc = true
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	return name_span
}

fn inspect_tensor_proto(data []u8, start int, end int) ! {
	_ = inspect_tensor_proto_with_name(data, start, end)!
}

fn inspect_sparse_tensor_proto_with_values_name(data []u8, start int, end int, policy OpsetPolicy) !ProtoSpan {
	if policy == .strict_affine_v1 {
		return errors.new_literal(err_unsupported_opset, .unsupported, 'sparse initializers are forbidden under strict_affine_v1')
	}
	mut pos := start
	mut values_name := ProtoSpan{}
	mut has_values := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// SparseTensorProto: field 1 = values (TensorProto), field 2 = indices (TensorProto)
		if tag.field_num == 1 {
			if tag.wire_type != 2 || has_values {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate SparseTensorProto.values')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			values_name = inspect_tensor_proto_with_name(data, sp.start, sp.end)!
			has_values = true
			pos = sp.end
			continue
		}
		if tag.field_num == 2 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type in SparseTensorProto')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_tensor_proto(data, sp.start, sp.end)!
			pos = sp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	return values_name
}

fn inspect_sparse_tensor_proto(data []u8, start int, end int, policy OpsetPolicy) ! {
	_ = inspect_sparse_tensor_proto_with_values_name(data, start, end, policy)!
}

fn inspect_dimension_proto(data []u8, start int, end int) ! {
	mut pos := start
	mut has_dim_val := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// TensorShapeProto.Dimension: field 1 = dim_value (int64), field 2 = dim_param (string)
		if tag.field_num == 1 {
			if tag.wire_type != 0 || has_dim_val {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate Dimension.dim_value')
			}
			dv := proto_read_varint(data, pos, end)!
			pos = dv.next
			if dv.val == 0 || (dv.val >> 63) != 0 {
				return errors.new_literal(err_dynamic_shape, .unsupported, 'declared tensor dimension must be static positive')
			}
			has_dim_val = true
			continue
		}
		if tag.field_num == 2 {
			return errors.new_literal(err_dynamic_shape, .unsupported, 'symbolic dim_param is forbidden in v1 static shapes')
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if !has_dim_val {
		return errors.new_literal(err_dynamic_shape, .unsupported, 'missing static dim_value in TensorShapeProto')
	}
}

fn inspect_tensor_shape_proto(data []u8, start int, end int) ! {
	mut pos := start
	mut rank := 0
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// TensorShapeProto: field 1 = dim (repeated Dimension)
		if tag.field_num == 1 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for TensorShapeProto.dim')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_dimension_proto(data, sp.start, sp.end)!
			rank++
			if rank > tensor.max_rank {
				return errors.new_literal(err_dynamic_shape, .unsupported, 'declared tensor rank exceeds tensor.max_rank')
			}
			pos = sp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if rank == 0 {
		return errors.new_literal(err_dynamic_shape, .unsupported, 'declared tensor shape must have rank >= 1')
	}
}

fn inspect_tensor_type_proto(data []u8, start int, end int) ! {
	mut pos := start
	mut has_elem := false
	mut has_shape := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// TypeProto.Tensor: field 1 = elem_type (int32), field 2 = shape (TensorShapeProto)
		if tag.field_num == 1 {
			if tag.wire_type != 0 || has_elem {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate Tensor.elem_type')
			}
			ev := proto_read_varint(data, pos, end)!
			pos = ev.next
			if ev.val != u64(11) {
				return errors.new_literal(err_dtype_mismatch, .invalid_input, 'declared ONNX tensor elem_type must be DOUBLE (f64)')
			}
			has_elem = true
			continue
		}
		if tag.field_num == 2 {
			if tag.wire_type != 2 || has_shape {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate Tensor.shape')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_tensor_shape_proto(data, sp.start, sp.end)!
			has_shape = true
			pos = sp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if !has_elem {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'declared ONNX tensor missing elem_type')
	}
	if !has_shape {
		return errors.new_literal(err_dynamic_shape, .unsupported, 'declared ONNX tensor missing static shape')
	}
}

fn inspect_value_info_proto(data []u8, start int, end int) !ProtoSpan {
	mut pos := start
	mut name_span := ProtoSpan{}
	mut has_name := false
	mut has_type := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// ValueInfoProto: field 1 = name (string), field 2 = type (TypeProto)
		if tag.field_num == 1 {
			if tag.wire_type != 2 || has_name {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate ValueInfoProto.name')
			}
			name_span = proto_read_bytes_span(data, pos, end)!
			has_name = true
			pos = name_span.end
			continue
		}
		if tag.field_num == 2 {
			if tag.wire_type != 2 || has_type {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate ValueInfoProto.type')
			}
			tp := proto_read_bytes_span(data, pos, end)!
			mut tpos := tp.start
			mut has_tensor_type := false
			for tpos < tp.end {
				ttag := proto_read_tag(data, tpos, tp.end)!
				tpos = ttag.next
				// TypeProto: field 1 = tensor_type (TypeProto.Tensor)
				if ttag.field_num == 1 {
					if ttag.wire_type != 2 || has_tensor_type {
						return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate TypeProto.tensor_type')
					}
					tsp := proto_read_bytes_span(data, tpos, tp.end)!
					inspect_tensor_type_proto(data, tsp.start, tsp.end)!
					has_tensor_type = true
					tpos = tsp.end
					continue
				}
				if ttag.field_num != 6 {
					return errors.new_literal(err_model_invalid, .invalid_input, 'non-tensor ONNX ValueInfoProto type is forbidden in v1')
				}
				tpos = proto_skip_field(data, ttag.wire_type, tpos, tp.end)!
			}
			if !has_tensor_type {
				return errors.new_literal(err_model_invalid, .invalid_input, 'ValueInfoProto missing tensor_type')
			}
			has_type = true
			pos = tp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if !has_name || !span_is_safe_tensor_name(data, name_span) {
		return errors.new_literal(err_model_invalid, .invalid_input, 'unsafe, empty, or overlong ONNX tensor name')
	}
	if !has_type {
		return errors.new_literal(err_model_invalid, .invalid_input, 'ValueInfoProto missing type declaration')
	}
	return name_span
}

fn inspect_attribute_proto(data []u8, start int, end int, policy OpsetPolicy, depth int) ! {
	if depth > max_onnx_proto_depth {
		return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX subgraph nesting exceeds maximum depth')
	}
	mut pos := start
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// Exact onnx.proto3 AttributeProto fields:
		//   5 = t (TensorProto), 10 = tensors (repeated TensorProto)
		//   6 = g (GraphProto),  11 = graphs (repeated GraphProto)
		//  22 = sparse_tensor,   23 = sparse_tensors
		if tag.field_num == 5 || tag.field_num == 10 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for AttributeProto tensor field')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_tensor_proto(data, sp.start, sp.end)!
			pos = sp.end
			continue
		}
		if tag.field_num == 6 || tag.field_num == 11 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for AttributeProto graph field')
			}
			if policy == .strict_affine_v1 {
				return errors.new_literal(err_unsupported_opset, .unsupported, 'subgraphs are forbidden under strict_affine_v1')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_graph_proto(data, sp.start, sp.end, policy, depth + 1)!
			pos = sp.end
			continue
		}
		if tag.field_num == 22 || tag.field_num == 23 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for AttributeProto sparse tensor field')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_sparse_tensor_proto(data, sp.start, sp.end, policy)!
			pos = sp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
}

fn inspect_node_proto(data []u8, start int, end int, policy OpsetPolicy, depth int) ! {
	mut pos := start
	mut op_span := ProtoSpan{}
	mut has_op := false
	mut dom_span := ProtoSpan{}
	mut has_dom := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// NodeProto: field 4 = op_type (string), 5 = attribute (repeated), 7 = domain (string)
		if tag.field_num == 4 {
			if tag.wire_type != 2 || has_op {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate NodeProto.op_type')
			}
			op_span = proto_read_bytes_span(data, pos, end)!
			has_op = true
			pos = op_span.end
			continue
		}
		if tag.field_num == 5 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for NodeProto.attribute')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_attribute_proto(data, sp.start, sp.end, policy, depth)!
			pos = sp.end
			continue
		}
		if tag.field_num == 7 {
			if tag.wire_type != 2 || has_dom {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate NodeProto.domain')
			}
			dom_span = proto_read_bytes_span(data, pos, end)!
			has_dom = true
			pos = dom_span.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if !has_op || op_span.start == op_span.end {
		return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX node missing op_type')
	}
	if !is_default_onnx_domain(data, dom_span) {
		return errors.new_literal(err_unsupported_opset, .unsupported, 'non-standard ONNX node domain rejected by policy')
	}
	if policy == .strict_affine_v1 && !is_strict_affine_op(data, op_span) {
		return errors.new_literal(err_unsupported_opset, .unsupported, 'ONNX operator rejected by strict_affine_v1 policy')
	}
}

fn inspect_graph_proto(data []u8, start int, end int, policy OpsetPolicy, depth int) ! {
	if depth > max_onnx_proto_depth {
		return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX graph depth exceeded')
	}
	mut pos := start
	mut input_count := 0
	mut output_count := 0
	mut input_name := ProtoSpan{}
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// GraphProto: 1=node, 5=initializer, 11=input, 12=output, 15=sparse_initializer
		if tag.field_num == 1 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for GraphProto.node')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_node_proto(data, sp.start, sp.end, policy, depth)!
			pos = sp.end
			continue
		}
		if tag.field_num == 5 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for GraphProto.initializer')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_tensor_proto(data, sp.start, sp.end)!
			pos = sp.end
			continue
		}
		if tag.field_num == 11 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for GraphProto.input')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			if depth == 0 {
				input_count++
				if input_count > 1 {
					return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX v1 graph must declare exactly 1 input')
				}
				input_name = inspect_value_info_proto(data, sp.start, sp.end)!
			}
			pos = sp.end
			continue
		}
		if tag.field_num == 12 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for GraphProto.output')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			if depth == 0 {
				output_count++
				if output_count > 1 {
					return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX v1 graph must declare exactly 1 output')
				}
				_ = inspect_value_info_proto(data, sp.start, sp.end)!
			}
			pos = sp.end
			continue
		}
		if tag.field_num == 15 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for GraphProto.sparse_initializer')
			}
			sp := proto_read_bytes_span(data, pos, end)!
			inspect_sparse_tensor_proto(data, sp.start, sp.end, policy)!
			pos = sp.end
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if depth == 0 {
		if input_count != 1 || output_count != 1 {
			return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX v1 graph must declare exactly 1 input and 1 output')
		}
		// Reject overridable dense OR sparse initializers matching the declared graph input name.
		mut pos2 := start
		for pos2 < end {
			tag2 := proto_read_tag(data, pos2, end)!
			pos2 = tag2.next
			if tag2.field_num == 5 {
				sp2 := proto_read_bytes_span(data, pos2, end)!
				init_name := inspect_tensor_proto_with_name(data, sp2.start, sp2.end)!
				if init_name.end > init_name.start && spans_equal(data, init_name, input_name) {
					return errors.new_literal(err_model_invalid, .invalid_input, 'overridable initializer matching graph input is forbidden in v1')
				}
				pos2 = sp2.end
				continue
			}
			if tag2.field_num == 15 {
				sp2 := proto_read_bytes_span(data, pos2, end)!
				sparse_name := inspect_sparse_tensor_proto_with_values_name(data, sp2.start,
					sp2.end, policy)!
				if sparse_name.end > sparse_name.start && spans_equal(data, sparse_name, input_name) {
					return errors.new_literal(err_model_invalid, .invalid_input, 'overridable sparse initializer matching graph input is forbidden in v1')
				}
				pos2 = sp2.end
				continue
			}
			pos2 = proto_skip_field(data, tag2.wire_type, pos2, end)!
		}
	}
}

fn inspect_opset_import(data []u8, start int, end int) ! {
	mut pos := start
	mut dom_span := ProtoSpan{}
	mut has_dom := false
	mut opset_ver := u64(0)
	mut has_ver := false
	for pos < end {
		tag := proto_read_tag(data, pos, end)!
		pos = tag.next
		// OperatorSetIdProto: field 1 = domain (string), field 2 = version (int64 varint)
		if tag.field_num == 1 {
			if tag.wire_type != 2 || has_dom {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate OperatorSetIdProto.domain')
			}
			dom_span = proto_read_bytes_span(data, pos, end)!
			has_dom = true
			pos = dom_span.end
			continue
		}
		if tag.field_num == 2 {
			if tag.wire_type != 0 || has_ver {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate OperatorSetIdProto.version')
			}
			vv := proto_read_varint(data, pos, end)!
			opset_ver = vv.val
			has_ver = true
			pos = vv.next
			continue
		}
		pos = proto_skip_field(data, tag.wire_type, pos, end)!
	}
	if !is_default_onnx_domain(data, dom_span) {
		return errors.new_literal(err_unsupported_opset, .unsupported, 'non-standard ONNX opset domain rejected by policy')
	}
	if !has_ver || opset_ver < min_onnx_opset_version || opset_ver > max_onnx_opset_version {
		return errors.new_literal(err_unsupported_opset, .unsupported, 'ONNX opset version outside supported v1 range')
	}
}

// inspect_onnx_model_policy verifies ONNX ModelProto wire structure, self-contained
// initializers (zero external data), declared static f64 single-I/O metadata, opset
// bounds, and operator allow-list strictly before passing bytes to ONNX Runtime.
fn inspect_onnx_model_policy(model []u8, policy OpsetPolicy) ! {
	if policy != .strict_affine_v1 && policy != .standard_onnx_v1 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid or unset opset policy')
	}
	if model.len == 0 {
		return errors.new_literal(err_model_invalid, .invalid_input, 'empty ONNX model bytes')
	}
	mut pos := 0
	end := model.len
	mut has_ir := false
	mut has_graph := false
	mut default_opset_count := 0
	for pos < end {
		tag := proto_read_tag(model, pos, end)!
		pos = tag.next
		// ModelProto: 1=ir_version, 7=graph, 8=opset_import, 20=training_info, 25=functions
		if tag.field_num == 1 {
			if tag.wire_type != 0 || has_ir {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate ModelProto.ir_version')
			}
			iv := proto_read_varint(model, pos, end)!
			pos = iv.next
			if iv.val == 0 || iv.val > max_onnx_ir_version {
				return errors.new_literal(err_model_invalid, .invalid_input, 'unsupported ONNX ir_version')
			}
			has_ir = true
			continue
		}
		if tag.field_num == 7 {
			if tag.wire_type != 2 || has_graph {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid or duplicate ModelProto.graph')
			}
			sp := proto_read_bytes_span(model, pos, end)!
			inspect_graph_proto(model, sp.start, sp.end, policy, 0)!
			has_graph = true
			pos = sp.end
			continue
		}
		if tag.field_num == 8 {
			if tag.wire_type != 2 {
				return errors.new_literal(err_model_invalid, .invalid_input, 'invalid wire type for ModelProto.opset_import')
			}
			sp := proto_read_bytes_span(model, pos, end)!
			inspect_opset_import(model, sp.start, sp.end)!
			default_opset_count++
			if default_opset_count > 1 {
				return errors.new_literal(err_unsupported_opset, .unsupported, 'duplicate default ONNX opset_import rejected')
			}
			pos = sp.end
			continue
		}
		if tag.field_num == 20 {
			return errors.new_literal(err_unsupported_opset, .unsupported, 'ONNX training_info is forbidden in v1')
		}
		if tag.field_num == 25 {
			return errors.new_literal(err_unsupported_opset, .unsupported, 'local ONNX functions are forbidden in v1')
		}
		pos = proto_skip_field(model, tag.wire_type, pos, end)!
	}
	if !has_ir || !has_graph || default_opset_count != 1 {
		return errors.new_literal(err_model_invalid, .invalid_input, 'ONNX model missing required ir_version, graph, or opset_import')
	}
}
