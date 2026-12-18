/*
 * Compile-time ABI verification: proves every OrtApi vtable slot index and
 * enum constant in bridge.h matches the pinned official microsoft/onnxruntime
 * v1.32.0 header onnxruntime_c_api.h byte-for-byte.
 */

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <stddef.h>
#include <stdio.h>
#include "onnxruntime_c_api.h"
#include "bridge.h"

_Static_assert(ORT_API_VERSION == ORTCPU_ORT_API_VERSION, "ORT_API_VERSION mismatch");
_Static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT == ORTCPU_ONNX_ELEM_FLOAT, "FLOAT enum mismatch");
_Static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE == ORTCPU_ONNX_ELEM_DOUBLE, "DOUBLE enum mismatch");
_Static_assert(ONNX_TYPE_TENSOR == ORTCPU_ONNX_TYPE_TENSOR, "ONNX_TYPE_TENSOR mismatch");
_Static_assert(ORT_LOGGING_LEVEL_ERROR == ORTCPU_LOG_LEVEL_ERROR, "LOG_LEVEL_ERROR mismatch");
_Static_assert(ORT_SEQUENTIAL == ORTCPU_EXEC_SEQUENTIAL, "ORT_SEQUENTIAL mismatch");
_Static_assert(ORT_PARALLEL == ORTCPU_EXEC_PARALLEL, "ORT_PARALLEL mismatch");
_Static_assert(ORT_ENABLE_BASIC == ORTCPU_OPT_ENABLE_BASIC, "ORT_ENABLE_BASIC mismatch");
_Static_assert(OrtArenaAllocator == ORTCPU_ALLOC_ARENA, "OrtArenaAllocator mismatch");
_Static_assert(OrtMemTypeDefault == ORTCPU_MEM_TYPE_DEFAULT, "OrtMemTypeDefault mismatch");

#define CHECK_SLOT(name) \
	_Static_assert(offsetof(OrtApi, name) == (size_t)(ORTCPU_SLOT_##name) * sizeof(void*), \
		"OrtApi slot mismatch for " #name)

CHECK_SLOT(GetErrorCode);
CHECK_SLOT(GetErrorMessage);
CHECK_SLOT(CreateEnv);
CHECK_SLOT(DisableTelemetryEvents);
CHECK_SLOT(CreateSessionFromArray);
CHECK_SLOT(Run);
CHECK_SLOT(CreateSessionOptions);
CHECK_SLOT(SetSessionExecutionMode);
CHECK_SLOT(SetSessionGraphOptimizationLevel);
CHECK_SLOT(SetIntraOpNumThreads);
CHECK_SLOT(SetInterOpNumThreads);
CHECK_SLOT(SessionGetInputCount);
CHECK_SLOT(SessionGetOutputCount);
CHECK_SLOT(SessionGetInputTypeInfo);
CHECK_SLOT(SessionGetOutputTypeInfo);
CHECK_SLOT(SessionGetInputName);
CHECK_SLOT(SessionGetOutputName);
CHECK_SLOT(CreateTensorWithDataAsOrtValue);
CHECK_SLOT(IsTensor);
CHECK_SLOT(GetTensorMutableData);
CHECK_SLOT(CastTypeInfoToTensorInfo);
CHECK_SLOT(GetOnnxTypeFromTypeInfo);
CHECK_SLOT(GetTensorElementType);
CHECK_SLOT(GetDimensionsCount);
CHECK_SLOT(GetDimensions);
CHECK_SLOT(GetSymbolicDimensions);
CHECK_SLOT(GetTensorShapeElementCount);
CHECK_SLOT(GetTensorTypeAndShape);
CHECK_SLOT(CreateCpuMemoryInfo);
CHECK_SLOT(AllocatorFree);
CHECK_SLOT(GetAllocatorWithDefaultOptions);
CHECK_SLOT(ReleaseEnv);
CHECK_SLOT(ReleaseStatus);
CHECK_SLOT(ReleaseMemoryInfo);
CHECK_SLOT(ReleaseSession);
CHECK_SLOT(ReleaseValue);
CHECK_SLOT(ReleaseTypeInfo);
CHECK_SLOT(ReleaseTensorTypeAndShapeInfo);
CHECK_SLOT(ReleaseSessionOptions);
CHECK_SLOT(CreateAllocator);
CHECK_SLOT(ReleaseAllocator);
CHECK_SLOT(GetKeyValue);
CHECK_SLOT(ReleaseKeyValuePairs);
CHECK_SLOT(AllocatorGetStats);

int main(void) {
	printf("[verify-abi] OK: ORT_API_VERSION=%u, 44/44 OrtApi slots + 9/9 enums verified\n",
	       (unsigned)ORT_API_VERSION);
	return 0;
}
