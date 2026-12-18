/*
 * radoxv/ortcpu — Self-contained ONNX Runtime C API v32 CPU f64 Bridge
 *
 * Supported platform matrix:
 *   - Linux x64   (libonnxruntime.so.1.32.0 via dlopen / pthread / /proc/self/statm)
 *   - Windows x64 (onnxruntime.dll via LoadLibraryA / CRITICAL_SECTION+CONDITION_VARIABLE / K32GetProcessMemoryInfo)
 *
 * Invariants:
 *   - Exact fixed-width C integer types across the V <-> C FFI boundary.
 *   - Zero link-time dependency on external headers or libraries; ABI slot indices
 *     and enum constants are verified by tools/verify_ort_abi.c against official
 *     microsoft/onnxruntime v1.32.0 include/onnxruntime_c_api.h.
 *   - Every OrtStatus* is released via OrtApi::ReleaseStatus on all paths.
 *   - Native OrtSession/OrtAllocator/OrtMemoryInfo/OrtSessionOptions/OrtEnv are
 *     released strictly after in_flight reaches 0 (quiescent close/destroy).
 *   - Shared library handles are cached per exact resolved path and never dlclosed
 *     so ASan/LSan/TSan symbols and C++ runtime statics stay intact.
 */

#ifndef RADOXV_ORTCPU_BRIDGE_H
#define RADOXV_ORTCPU_BRIDGE_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define ORTCPU_API_CALL __stdcall
#define ORTCPU_SUPPORTED_OS 1
#elif defined(__linux__) && defined(__x86_64__)
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#define ORTCPU_API_CALL
#define ORTCPU_SUPPORTED_OS 1
#else
#define ORTCPU_API_CALL
#define ORTCPU_SUPPORTED_OS 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Pinned ONNX Runtime C API version and exact release version string. */
#define ORTCPU_ORT_API_VERSION 32U
#define ORTCPU_PINNED_ORT_VERSION "1.32.0"
#define ORTCPU_MAX_RANK 16
#define ORTCPU_MAX_NAME_LEN 128
#define ORTCPU_MAX_LIB_PATH 4095
#define ORTCPU_MAX_CACHED_LIBS 16

/* Bridge status codes mapped 1:1 to V ortcpu error codes. */
#define ORTCPU_C_OK                   0
#define ORTCPU_C_ERR_INVALID_CONFIG   1
#define ORTCPU_C_ERR_UNINITIALIZED    2
#define ORTCPU_C_ERR_CLOSED           3
#define ORTCPU_C_ERR_UNAVAILABLE      4
#define ORTCPU_C_ERR_API_VERSION      5
#define ORTCPU_C_ERR_MODEL_INVALID    7
#define ORTCPU_C_ERR_DTYPE_MISMATCH   9
#define ORTCPU_C_ERR_DYNAMIC_SHAPE   10
#define ORTCPU_C_ERR_LIMIT_EXCEEDED  12
#define ORTCPU_C_ERR_SHAPE_MISMATCH  13
#define ORTCPU_C_ERR_NAN_OR_INF      14
#define ORTCPU_C_ERR_EXEC_FAILED     18

/* ONNX Runtime C API enum constants (verified by tools/verify_ort_abi.c). */
#define ORTCPU_ONNX_ELEM_FLOAT   1
#define ORTCPU_ONNX_ELEM_DOUBLE 11
#define ORTCPU_ONNX_TYPE_TENSOR  1
#define ORTCPU_LOG_LEVEL_ERROR   3
#define ORTCPU_EXEC_SEQUENTIAL   0
#define ORTCPU_EXEC_PARALLEL     1
#define ORTCPU_OPT_ENABLE_BASIC  1
#define ORTCPU_ALLOC_ARENA       1
#define ORTCPU_MEM_TYPE_DEFAULT  0

/* Verified OrtApi vtable slot indices (verified by tools/verify_ort_abi.c). */
#define ORTCPU_SLOT_GetErrorCode                    1
#define ORTCPU_SLOT_GetErrorMessage                 2
#define ORTCPU_SLOT_CreateEnv                       3
#define ORTCPU_SLOT_DisableTelemetryEvents          6
#define ORTCPU_SLOT_CreateSessionFromArray          8
#define ORTCPU_SLOT_Run                             9
#define ORTCPU_SLOT_CreateSessionOptions           10
#define ORTCPU_SLOT_SetSessionExecutionMode        13
#define ORTCPU_SLOT_SetSessionGraphOptimizationLevel 23
#define ORTCPU_SLOT_SetIntraOpNumThreads           24
#define ORTCPU_SLOT_SetInterOpNumThreads           25
#define ORTCPU_SLOT_SessionGetInputCount           30
#define ORTCPU_SLOT_SessionGetOutputCount          31
#define ORTCPU_SLOT_SessionGetInputTypeInfo        33
#define ORTCPU_SLOT_SessionGetOutputTypeInfo       34
#define ORTCPU_SLOT_SessionGetInputName            36
#define ORTCPU_SLOT_SessionGetOutputName           37
#define ORTCPU_SLOT_CreateTensorWithDataAsOrtValue 49
#define ORTCPU_SLOT_IsTensor                       50
#define ORTCPU_SLOT_GetTensorMutableData           51
#define ORTCPU_SLOT_CastTypeInfoToTensorInfo       55
#define ORTCPU_SLOT_GetOnnxTypeFromTypeInfo        56
#define ORTCPU_SLOT_GetTensorElementType           60
#define ORTCPU_SLOT_GetDimensionsCount             61
#define ORTCPU_SLOT_GetDimensions                  62
#define ORTCPU_SLOT_GetSymbolicDimensions          63
#define ORTCPU_SLOT_GetTensorShapeElementCount     64
#define ORTCPU_SLOT_GetTensorTypeAndShape          65
#define ORTCPU_SLOT_CreateCpuMemoryInfo            69
#define ORTCPU_SLOT_AllocatorFree                  76
#define ORTCPU_SLOT_GetAllocatorWithDefaultOptions 78
#define ORTCPU_SLOT_ReleaseEnv                     92
#define ORTCPU_SLOT_ReleaseStatus                  93
#define ORTCPU_SLOT_ReleaseMemoryInfo              94
#define ORTCPU_SLOT_ReleaseSession                 95
#define ORTCPU_SLOT_ReleaseValue                   96
#define ORTCPU_SLOT_ReleaseTypeInfo                98
#define ORTCPU_SLOT_ReleaseTensorTypeAndShapeInfo  99
#define ORTCPU_SLOT_ReleaseSessionOptions         100
#define ORTCPU_SLOT_CreateAllocator               131
#define ORTCPU_SLOT_ReleaseAllocator              132
#define ORTCPU_SLOT_GetKeyValue                   297
#define ORTCPU_SLOT_ReleaseKeyValuePairs          300
#define ORTCPU_SLOT_AllocatorGetStats             319

/* Opaque ORT handle placeholders (distinct from onnxruntime_c_api.h names). */
typedef struct OrtcpuOpaqueEnv OrtcpuOpaqueEnv;
typedef struct OrtcpuOpaqueStatus OrtcpuOpaqueStatus;
typedef struct OrtcpuOpaqueMemoryInfo OrtcpuOpaqueMemoryInfo;
typedef struct OrtcpuOpaqueSession OrtcpuOpaqueSession;
typedef struct OrtcpuOpaqueValue OrtcpuOpaqueValue;
typedef struct OrtcpuOpaqueRunOptions OrtcpuOpaqueRunOptions;
typedef struct OrtcpuOpaqueTypeInfo OrtcpuOpaqueTypeInfo;
typedef struct OrtcpuOpaqueTensorShapeInfo OrtcpuOpaqueTensorShapeInfo;
typedef struct OrtcpuOpaqueSessionOptions OrtcpuOpaqueSessionOptions;
typedef struct OrtcpuOpaqueAllocator OrtcpuOpaqueAllocator;
typedef struct OrtcpuOpaqueKeyValuePairs OrtcpuOpaqueKeyValuePairs;

typedef struct OrtcpuApiBaseRaw {
	const void* (ORTCPU_API_CALL* GetApi)(uint32_t version);
	const char* (ORTCPU_API_CALL* GetVersionString)(void);
} OrtcpuApiBaseRaw;

typedef const OrtcpuApiBaseRaw* (ORTCPU_API_CALL* OrtcpuGetApiBaseFn)(void);

/* Exact typed ORT function pointer typedefs. */
typedef int (ORTCPU_API_CALL* OrtcpuFnGetErrorCode)(const OrtcpuOpaqueStatus*);
typedef const char* (ORTCPU_API_CALL* OrtcpuFnGetErrorMessage)(const OrtcpuOpaqueStatus*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateEnv)(int, const char*, OrtcpuOpaqueEnv**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnDisableTelemetryEvents)(const OrtcpuOpaqueEnv*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateSessionFromArray)(const OrtcpuOpaqueEnv*, const void*, size_t, const OrtcpuOpaqueSessionOptions*, OrtcpuOpaqueSession**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnRun)(OrtcpuOpaqueSession*, const OrtcpuOpaqueRunOptions*, const char* const*, const OrtcpuOpaqueValue* const*, size_t, const char* const*, size_t, OrtcpuOpaqueValue**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateSessionOptions)(OrtcpuOpaqueSessionOptions**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSetSessionExecutionMode)(OrtcpuOpaqueSessionOptions*, int);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSetSessionGraphOptimizationLevel)(OrtcpuOpaqueSessionOptions*, int);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSetIntraOpNumThreads)(OrtcpuOpaqueSessionOptions*, int);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSetInterOpNumThreads)(OrtcpuOpaqueSessionOptions*, int);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSessionGetCount)(const OrtcpuOpaqueSession*, size_t*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSessionGetTypeInfo)(const OrtcpuOpaqueSession*, size_t, OrtcpuOpaqueTypeInfo**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnSessionGetName)(const OrtcpuOpaqueSession*, size_t, OrtcpuOpaqueAllocator*, char**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateTensorWithData)(const OrtcpuOpaqueMemoryInfo*, void*, size_t, const int64_t*, size_t, int, OrtcpuOpaqueValue**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnIsTensor)(const OrtcpuOpaqueValue*, int*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetTensorMutableData)(OrtcpuOpaqueValue*, void**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCastTypeInfoToTensorInfo)(const OrtcpuOpaqueTypeInfo*, const OrtcpuOpaqueTensorShapeInfo**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetOnnxTypeFromTypeInfo)(const OrtcpuOpaqueTypeInfo*, int*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetTensorElementType)(const OrtcpuOpaqueTensorShapeInfo*, int*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetDimensionsCount)(const OrtcpuOpaqueTensorShapeInfo*, size_t*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetDimensions)(const OrtcpuOpaqueTensorShapeInfo*, int64_t*, size_t);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetSymbolicDimensions)(const OrtcpuOpaqueTensorShapeInfo*, const char**, size_t);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetTensorShapeElementCount)(const OrtcpuOpaqueTensorShapeInfo*, size_t*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetTensorTypeAndShape)(const OrtcpuOpaqueValue*, OrtcpuOpaqueTensorShapeInfo**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateCpuMemoryInfo)(int, int, OrtcpuOpaqueMemoryInfo**);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnAllocatorFree)(OrtcpuOpaqueAllocator*, void*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnGetAllocatorWithDefaultOptions)(OrtcpuOpaqueAllocator**);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseEnv)(OrtcpuOpaqueEnv*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseStatus)(OrtcpuOpaqueStatus*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseMemoryInfo)(OrtcpuOpaqueMemoryInfo*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseSession)(OrtcpuOpaqueSession*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseValue)(OrtcpuOpaqueValue*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseTypeInfo)(OrtcpuOpaqueTypeInfo*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseTensorTypeAndShapeInfo)(OrtcpuOpaqueTensorShapeInfo*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseSessionOptions)(OrtcpuOpaqueSessionOptions*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnCreateAllocator)(const OrtcpuOpaqueSession*, const OrtcpuOpaqueMemoryInfo*, OrtcpuOpaqueAllocator**);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseAllocator)(OrtcpuOpaqueAllocator*);
typedef const char* (ORTCPU_API_CALL* OrtcpuFnGetKeyValue)(const OrtcpuOpaqueKeyValuePairs*, const char*);
typedef void (ORTCPU_API_CALL* OrtcpuFnReleaseKeyValuePairs)(OrtcpuOpaqueKeyValuePairs*);
typedef OrtcpuOpaqueStatus* (ORTCPU_API_CALL* OrtcpuFnAllocatorGetStats)(const OrtcpuOpaqueAllocator*, OrtcpuOpaqueKeyValuePairs**);

#define ORTCPU_LOAD_SLOT(slots, idx, fn_out) \
	memcpy(&(fn_out), &((slots)[(idx)]), sizeof(fn_out))

static inline void ortcpu_c_release_status(const void* const* slots, OrtcpuOpaqueStatus* st) {
	if (st != NULL && slots != NULL) {
		OrtcpuFnReleaseStatus fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseStatus, fn);
		if (fn != NULL) {
			fn(st);
		}
	}
}

/* Native handle owning ORT objects + quiescence synchronization primitives. */
typedef struct OrtcpuNativeHandle {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	CRITICAL_SECTION mu;
	CONDITION_VARIABLE quiesce_cv;
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_t mu;
	pthread_cond_t quiesce_cv;
#endif
	uint64_t in_flight;
	int32_t closed;
	int32_t layout_policy;
	uint64_t max_copy_bytes;
	uint64_t peak_copy_bytes;
	uint64_t last_copy_bytes;
	uint64_t total_copy_bytes;
	uint64_t run_count;

	const void* const* api_slots;
	OrtcpuOpaqueEnv* env;
	OrtcpuOpaqueSessionOptions* opts;
	OrtcpuOpaqueSession* session;
	OrtcpuOpaqueMemoryInfo* mem_info;
	OrtcpuOpaqueAllocator* allocator;

	char input_name[ORTCPU_MAX_NAME_LEN + 1];
	int32_t input_name_len;
	char output_name[ORTCPU_MAX_NAME_LEN + 1];
	int32_t output_name_len;

	int32_t input_rank;
	int32_t output_rank;
	int64_t input_dims[ORTCPU_MAX_RANK];
	int64_t output_dims[ORTCPU_MAX_RANK];
	uint64_t input_numel;
	uint64_t output_numel;

	char ort_version[64];
	int32_t ort_version_len;
} OrtcpuNativeHandle;

typedef struct OrtcpuMemSnapshot {
	uint64_t copy_bytes;
	uint64_t last_copy_bytes;
	uint64_t total_copy_bytes;
	uint64_t native_arena_bytes;
	uint64_t native_in_use_bytes;
	int32_t has_native_arena;
	uint64_t rss_bytes;
	int32_t has_rss;
} OrtcpuMemSnapshot;

/* Thread-safe global lock protecting dlopen/LoadLibraryA cache and OrtEnv refcount ops. */
typedef struct OrtcpuLibCacheEntry {
	char path[ORTCPU_MAX_LIB_PATH + 1];
	void* dl_handle;
	const OrtcpuApiBaseRaw* base;
} OrtcpuLibCacheEntry;

typedef struct OrtcpuGlobalState {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	INIT_ONCE init_once;
	CRITICAL_SECTION mu;
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_t mu;
#endif
	int32_t count;
	OrtcpuLibCacheEntry entries[ORTCPU_MAX_CACHED_LIBS];
} OrtcpuGlobalState;

static inline OrtcpuGlobalState* ortcpu_c_global_state(void) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	static OrtcpuGlobalState g_state = { .init_once = INIT_ONCE_STATIC_INIT };
	return &g_state;
#elif defined(__linux__) && defined(__x86_64__)
	static OrtcpuGlobalState g_state = { .mu = PTHREAD_MUTEX_INITIALIZER };
	return &g_state;
#else
	static OrtcpuGlobalState g_state = { .count = 0 };
	return &g_state;
#endif
}

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
static BOOL CALLBACK ortcpu_c_win_init_global(PINIT_ONCE init_once, PVOID param, PVOID* ctx) {
	(void)init_once;
	(void)ctx;
	OrtcpuGlobalState* g = (OrtcpuGlobalState*)param;
	InitializeCriticalSection(&g->mu);
	return TRUE;
}
#endif

static inline void ortcpu_c_global_lock(void) {
	OrtcpuGlobalState* g = ortcpu_c_global_state();
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	InitOnceExecuteOnce(&g->init_once, ortcpu_c_win_init_global, g, NULL);
	EnterCriticalSection(&g->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_lock(&g->mu);
#else
	(void)g;
#endif
}

static inline void ortcpu_c_global_unlock(void) {
	OrtcpuGlobalState* g = ortcpu_c_global_state();
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	LeaveCriticalSection(&g->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_unlock(&g->mu);
#else
	(void)g;
#endif
}

static inline void ortcpu_c_handle_lock(OrtcpuNativeHandle* h) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	EnterCriticalSection(&h->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_lock(&h->mu);
#else
	(void)h;
#endif
}

static inline void ortcpu_c_handle_unlock(OrtcpuNativeHandle* h) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	LeaveCriticalSection(&h->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_mutex_unlock(&h->mu);
#else
	(void)h;
#endif
}

static inline void ortcpu_c_handle_wait(OrtcpuNativeHandle* h) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	SleepConditionVariableCS(&h->quiesce_cv, &h->mu, INFINITE);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_cond_wait(&h->quiesce_cv, &h->mu);
#else
	(void)h;
#endif
}

static inline void ortcpu_c_handle_broadcast(OrtcpuNativeHandle* h) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	WakeAllConditionVariable(&h->quiesce_cv);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_cond_broadcast(&h->quiesce_cv);
#else
	(void)h;
#endif
}

static inline int32_t ortcpu_c_canonicalize_key(
	const char* path,
	char* out_key,
	size_t out_cap
) {
	size_t plen = strlen(path);
	if (plen == 0 || plen >= out_cap) {
		return ORTCPU_C_ERR_INVALID_CONFIG;
	}
#if defined(__linux__) && defined(__x86_64__)
	if (strchr(path, '/') != NULL) {
		char* resolved = realpath(path, NULL);
		if (resolved == NULL) {
			return ORTCPU_C_ERR_UNAVAILABLE;
		}
		size_t rlen = strlen(resolved);
		if (rlen == 0 || rlen >= out_cap) {
			free(resolved);
			return ORTCPU_C_ERR_INVALID_CONFIG;
		}
		memcpy(out_key, resolved, rlen + 1);
		free(resolved);
		return ORTCPU_C_OK;
	}
#elif defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	if (strchr(path, '/') != NULL || strchr(path, '\\') != NULL) {
		DWORD n = GetFullPathNameA(path, (DWORD)out_cap, out_key, NULL);
		if (n == 0 || (size_t)n >= out_cap) {
			return ORTCPU_C_ERR_UNAVAILABLE;
		}
		return ORTCPU_C_OK;
	}
#endif
	memcpy(out_key, path, plen + 1);
	return ORTCPU_C_OK;
}

static inline int32_t ortcpu_c_load_one_path_locked(
	const char* path,
	uint32_t api_version,
	const OrtcpuApiBaseRaw** out_base,
	const void* const** out_slots
) {
#if !ORTCPU_SUPPORTED_OS
	(void)path;
	(void)api_version;
	(void)out_base;
	(void)out_slots;
	return ORTCPU_C_ERR_UNAVAILABLE;
#else
	OrtcpuGlobalState* g = ortcpu_c_global_state();
	char key[ORTCPU_MAX_LIB_PATH + 1];
	int32_t crc = ortcpu_c_canonicalize_key(path, key, sizeof(key));
	if (crc != ORTCPU_C_OK) {
		return crc;
	}
	for (int32_t i = 0; i < g->count; i++) {
		if (strcmp(g->entries[i].path, key) == 0) {
			const OrtcpuApiBaseRaw* cbase = g->entries[i].base;
			const void* raw_api = cbase->GetApi(api_version);
			if (raw_api == NULL) {
				return ORTCPU_C_ERR_API_VERSION;
			}
			*out_base = cbase;
			*out_slots = (const void* const*)raw_api;
			return ORTCPU_C_OK;
		}
	}
	if (g->count >= ORTCPU_MAX_CACHED_LIBS) {
		return ORTCPU_C_ERR_LIMIT_EXCEEDED;
	}
	void* dl_h = NULL;
	OrtcpuGetApiBaseFn get_base = NULL;
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	HMODULE hm = LoadLibraryA(key);
	if (hm == NULL) {
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	FARPROC sym = GetProcAddress(hm, "OrtGetApiBase");
	if (sym == NULL) {
		FreeLibrary(hm);
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	dl_h = (void*)hm;
	memcpy(&get_base, &sym, sizeof(get_base));
#elif defined(__linux__) && defined(__x86_64__)
	dl_h = dlopen(key, RTLD_NOW | RTLD_LOCAL);
	if (dl_h == NULL) {
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	void* sym = dlsym(dl_h, "OrtGetApiBase");
	if (sym == NULL) {
		dlclose(dl_h);
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	memcpy(&get_base, &sym, sizeof(get_base));
#endif
	const OrtcpuApiBaseRaw* base = get_base();
	if (base == NULL || base->GetApi == NULL || base->GetVersionString == NULL) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
		FreeLibrary((HMODULE)dl_h);
#elif defined(__linux__) && defined(__x86_64__)
		dlclose(dl_h);
#endif
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	const char* vstr = base->GetVersionString();
	if (vstr == NULL || strcmp(vstr, ORTCPU_PINNED_ORT_VERSION) != 0) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
		FreeLibrary((HMODULE)dl_h);
#elif defined(__linux__) && defined(__x86_64__)
		dlclose(dl_h);
#endif
		return ORTCPU_C_ERR_API_VERSION;
	}
	const void* raw_api = base->GetApi(api_version);
	if (raw_api == NULL) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
		FreeLibrary((HMODULE)dl_h);
#elif defined(__linux__) && defined(__x86_64__)
		dlclose(dl_h);
#endif
		return ORTCPU_C_ERR_API_VERSION;
	}
	OrtcpuLibCacheEntry* ent = &g->entries[g->count];
	size_t klen = strlen(key);
	memcpy(ent->path, key, klen + 1);
	ent->dl_handle = dl_h;
	ent->base = base;
	g->count++;
	*out_base = base;
	*out_slots = (const void* const*)raw_api;
	return ORTCPU_C_OK;
#endif
}

static inline int32_t ortcpu_c_resolve_api_locked(
	const uint8_t* lib_path_ptr,
	int32_t lib_path_len,
	uint32_t api_version,
	const void* const** out_slots,
	const char** out_ver_str
) {
	if (api_version != ORTCPU_ORT_API_VERSION) {
		return ORTCPU_C_ERR_API_VERSION;
	}
	const OrtcpuApiBaseRaw* base = NULL;
	const void* const* slots = NULL;
	int32_t rc = ORTCPU_C_ERR_UNAVAILABLE;

	if (lib_path_len < 0 || lib_path_len > ORTCPU_MAX_LIB_PATH) {
		return ORTCPU_C_ERR_INVALID_CONFIG;
	}
	if (lib_path_len > 0) {
		if (lib_path_ptr == NULL) {
			return ORTCPU_C_ERR_INVALID_CONFIG;
		}
		char cpath[ORTCPU_MAX_LIB_PATH + 1];
		for (int32_t i = 0; i < lib_path_len; i++) {
			if (lib_path_ptr[i] == 0) {
				return ORTCPU_C_ERR_INVALID_CONFIG;
			}
			cpath[i] = (char)lib_path_ptr[i];
		}
		cpath[lib_path_len] = '\0';
		rc = ortcpu_c_load_one_path_locked(cpath, api_version, &base, &slots);
	} else {
		const char* env_path = getenv("ORTCPU_LIB_PATH");
		if (env_path != NULL && env_path[0] != '\0') {
			rc = ortcpu_c_load_one_path_locked(env_path, api_version, &base, &slots);
		} else {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
			rc = ortcpu_c_load_one_path_locked("onnxruntime.dll", api_version, &base, &slots);
#elif defined(__linux__) && defined(__x86_64__)
			const char* candidates[3] = {
				"libonnxruntime.so.1.32.0",
				"libonnxruntime.so.1",
				"libonnxruntime.so"
			};
			for (int i = 0; i < 3; i++) {
				rc = ortcpu_c_load_one_path_locked(candidates[i], api_version, &base, &slots);
				if (rc == ORTCPU_C_OK || rc == ORTCPU_C_ERR_API_VERSION || rc == ORTCPU_C_ERR_LIMIT_EXCEEDED) {
					break;
				}
			}
#else
			rc = ORTCPU_C_ERR_UNAVAILABLE;
#endif
		}
	}
	if (rc != ORTCPU_C_OK || base == NULL || slots == NULL) {
		return rc == ORTCPU_C_OK ? ORTCPU_C_ERR_UNAVAILABLE : rc;
	}
	*out_slots = slots;
	*out_ver_str = base->GetVersionString();
	return ORTCPU_C_OK;
}

static inline int32_t ortcpu_c_checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
	if (a == 0 || b == 0) {
		*out = 0;
		return 1;
	}
	if (a > UINT64_MAX / b) {
		return 0;
	}
	*out = a * b;
	return 1;
}

static inline int32_t ortcpu_c_inspect_tensor_type_info(
	const void* const* slots,
	const OrtcpuOpaqueTypeInfo* type_info,
	int32_t* out_rank,
	int64_t* out_dims,
	uint64_t* out_numel
) {
	OrtcpuFnGetOnnxTypeFromTypeInfo fn_onnx_type = NULL;
	OrtcpuFnCastTypeInfoToTensorInfo fn_cast = NULL;
	OrtcpuFnGetTensorElementType fn_elem_type = NULL;
	OrtcpuFnGetDimensionsCount fn_dim_count = NULL;
	OrtcpuFnGetDimensions fn_dims = NULL;
	OrtcpuFnGetSymbolicDimensions fn_sym_dims = NULL;
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetOnnxTypeFromTypeInfo, fn_onnx_type);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CastTypeInfoToTensorInfo, fn_cast);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetTensorElementType, fn_elem_type);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetDimensionsCount, fn_dim_count);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetDimensions, fn_dims);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetSymbolicDimensions, fn_sym_dims);

	int onnx_type = 0;
	OrtcpuOpaqueStatus* st = fn_onnx_type(type_info, &onnx_type);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}
	if (onnx_type != ORTCPU_ONNX_TYPE_TENSOR) {
		return ORTCPU_C_ERR_MODEL_INVALID;
	}

	const OrtcpuOpaqueTensorShapeInfo* tinfo = NULL;
	st = fn_cast(type_info, &tinfo);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}
	if (tinfo == NULL) {
		return ORTCPU_C_ERR_MODEL_INVALID;
	}

	int elem_type = 0;
	st = fn_elem_type(tinfo, &elem_type);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}
	if (elem_type != ORTCPU_ONNX_ELEM_DOUBLE) {
		return ORTCPU_C_ERR_DTYPE_MISMATCH;
	}

	size_t ndim = 0;
	st = fn_dim_count(tinfo, &ndim);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}
	if (ndim == 0 || ndim > (size_t)ORTCPU_MAX_RANK) {
		return ORTCPU_C_ERR_DYNAMIC_SHAPE;
	}

	int64_t dims[ORTCPU_MAX_RANK];
	const char* sym_dims[ORTCPU_MAX_RANK];
	memset(dims, 0, sizeof(dims));
	memset(sym_dims, 0, sizeof(sym_dims));

	st = fn_dims(tinfo, dims, ndim);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}
	st = fn_sym_dims(tinfo, sym_dims, ndim);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		return ORTCPU_C_ERR_MODEL_INVALID;
	}

	uint64_t numel = 1;
	for (size_t i = 0; i < ndim; i++) {
		if (dims[i] <= 0) {
			return ORTCPU_C_ERR_DYNAMIC_SHAPE;
		}
		if (sym_dims[i] != NULL && sym_dims[i][0] != '\0') {
			return ORTCPU_C_ERR_DYNAMIC_SHAPE;
		}
		if (!ortcpu_c_checked_mul_u64(numel, (uint64_t)dims[i], &numel)) {
			return ORTCPU_C_ERR_LIMIT_EXCEEDED;
		}
		out_dims[i] = dims[i];
	}
	uint64_t total_bytes = 0;
	if (!ortcpu_c_checked_mul_u64(numel, (uint64_t)sizeof(double), &total_bytes) ||
	    total_bytes > (uint64_t)SIZE_MAX) {
		return ORTCPU_C_ERR_LIMIT_EXCEEDED;
	}
	*out_rank = (int32_t)ndim;
	*out_numel = numel;
	return ORTCPU_C_OK;
}

static inline void ortcpu_c_release_native_locked(OrtcpuNativeHandle* h) {
	if (h == NULL || h->api_slots == NULL) {
		return;
	}
	const void* const* slots = h->api_slots;
	if (h->allocator != NULL) {
		OrtcpuFnReleaseAllocator fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseAllocator, fn);
		if (fn != NULL) fn(h->allocator);
		h->allocator = NULL;
	}
	if (h->mem_info != NULL) {
		OrtcpuFnReleaseMemoryInfo fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseMemoryInfo, fn);
		if (fn != NULL) fn(h->mem_info);
		h->mem_info = NULL;
	}
	if (h->session != NULL) {
		OrtcpuFnReleaseSession fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseSession, fn);
		if (fn != NULL) fn(h->session);
		h->session = NULL;
	}
	if (h->opts != NULL) {
		OrtcpuFnReleaseSessionOptions fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseSessionOptions, fn);
		if (fn != NULL) fn(h->opts);
		h->opts = NULL;
	}
	if (h->env != NULL) {
		OrtcpuFnReleaseEnv fn = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseEnv, fn);
		if (fn != NULL) {
			ortcpu_c_global_lock();
			fn(h->env);
			ortcpu_c_global_unlock();
		}
		h->env = NULL;
	}
}

static inline int32_t ortcpu_c_open(
	const uint8_t* model_bytes,
	size_t model_len,
	uint32_t api_version,
	int32_t intra_threads,
	int32_t inter_threads,
	int32_t layout_policy,
	uint64_t max_copy_bytes,
	const uint8_t* lib_path_ptr,
	int32_t lib_path_len,
	OrtcpuNativeHandle** out_handle
) {
	if (out_handle == NULL) {
		return ORTCPU_C_ERR_INVALID_CONFIG;
	}
	*out_handle = NULL;
	if (model_bytes == NULL || model_len == 0 || intra_threads <= 0 || inter_threads <= 0 ||
	    max_copy_bytes == 0 || (layout_policy != 1 && layout_policy != 2)) {
		return ORTCPU_C_ERR_INVALID_CONFIG;
	}

	const void* const* slots = NULL;
	const char* ver_str = "";
	ortcpu_c_global_lock();
	int32_t rc = ortcpu_c_resolve_api_locked(lib_path_ptr, lib_path_len, api_version, &slots, &ver_str);
	if (rc != ORTCPU_C_OK) {
		ortcpu_c_global_unlock();
		return rc;
	}

	OrtcpuNativeHandle* h = (OrtcpuNativeHandle*)calloc(1, sizeof(OrtcpuNativeHandle));
	if (h == NULL) {
		ortcpu_c_global_unlock();
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	h->api_slots = slots;
	h->layout_policy = layout_policy;
	h->max_copy_bytes = max_copy_bytes;
	if (ver_str != NULL) {
		size_t vlen = strlen(ver_str);
		if (vlen > sizeof(h->ort_version) - 1) {
			vlen = sizeof(h->ort_version) - 1;
		}
		memcpy(h->ort_version, ver_str, vlen);
		h->ort_version[vlen] = '\0';
		h->ort_version_len = (int32_t)vlen;
	}

	OrtcpuFnCreateEnv fn_create_env = NULL;
	OrtcpuFnDisableTelemetryEvents fn_disable_tel = NULL;
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateEnv, fn_create_env);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_DisableTelemetryEvents, fn_disable_tel);
	OrtcpuOpaqueStatus* st = fn_create_env(ORTCPU_LOG_LEVEL_ERROR, "radoxv.ortcpu", &h->env);
	if (st != NULL || h->env == NULL) {
		ortcpu_c_release_status(slots, st);
		ortcpu_c_global_unlock();
		free(h);
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	if (fn_disable_tel != NULL) {
		OrtcpuOpaqueStatus* tel_st = fn_disable_tel(h->env);
		if (tel_st != NULL) {
			ortcpu_c_release_status(slots, tel_st);
		}
	}
	ortcpu_c_global_unlock();

#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	InitializeCriticalSection(&h->mu);
	InitializeConditionVariable(&h->quiesce_cv);
#elif defined(__linux__) && defined(__x86_64__)
	if (pthread_mutex_init(&h->mu, NULL) != 0) {
		ortcpu_c_release_native_locked(h);
		free(h);
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
	if (pthread_cond_init(&h->quiesce_cv, NULL) != 0) {
		pthread_mutex_destroy(&h->mu);
		ortcpu_c_release_native_locked(h);
		free(h);
		return ORTCPU_C_ERR_UNAVAILABLE;
	}
#endif

	OrtcpuOpaqueTypeInfo* in_tinfo = NULL;
	OrtcpuOpaqueTypeInfo* out_tinfo = NULL;
	OrtcpuOpaqueAllocator* def_alloc = NULL;
	char* raw_in_name = NULL;
	char* raw_out_name = NULL;
	int32_t err = ORTCPU_C_OK;

	OrtcpuFnCreateSessionOptions fn_create_opts = NULL;
	OrtcpuFnSetIntraOpNumThreads fn_intra = NULL;
	OrtcpuFnSetInterOpNumThreads fn_inter = NULL;
	OrtcpuFnSetSessionExecutionMode fn_exec_mode = NULL;
	OrtcpuFnSetSessionGraphOptimizationLevel fn_opt_level = NULL;
	OrtcpuFnCreateSessionFromArray fn_create_sess = NULL;
	OrtcpuFnCreateCpuMemoryInfo fn_cpu_mem = NULL;
	OrtcpuFnCreateAllocator fn_create_alloc = NULL;
	OrtcpuFnSessionGetCount fn_in_count = NULL;
	OrtcpuFnSessionGetCount fn_out_count = NULL;
	OrtcpuFnGetAllocatorWithDefaultOptions fn_def_alloc = NULL;
	OrtcpuFnAllocatorFree fn_alloc_free = NULL;
	OrtcpuFnSessionGetName fn_in_name = NULL;
	OrtcpuFnSessionGetName fn_out_name = NULL;
	OrtcpuFnSessionGetTypeInfo fn_in_type = NULL;
	OrtcpuFnSessionGetTypeInfo fn_out_type = NULL;
	OrtcpuFnReleaseTypeInfo fn_rel_type = NULL;

	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateSessionOptions, fn_create_opts);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SetIntraOpNumThreads, fn_intra);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SetInterOpNumThreads, fn_inter);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SetSessionExecutionMode, fn_exec_mode);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SetSessionGraphOptimizationLevel, fn_opt_level);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateSessionFromArray, fn_create_sess);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateCpuMemoryInfo, fn_cpu_mem);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateAllocator, fn_create_alloc);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetInputCount, fn_in_count);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetOutputCount, fn_out_count);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetAllocatorWithDefaultOptions, fn_def_alloc);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_AllocatorFree, fn_alloc_free);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetInputName, fn_in_name);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetOutputName, fn_out_name);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetInputTypeInfo, fn_in_type);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_SessionGetOutputTypeInfo, fn_out_type);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseTypeInfo, fn_rel_type);

	st = fn_create_opts(&h->opts);
	if (st != NULL || h->opts == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_UNAVAILABLE;
		goto fail;
	}
	st = fn_intra(h->opts, (int)intra_threads);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_INVALID_CONFIG; goto fail; }
	st = fn_inter(h->opts, (int)inter_threads);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_INVALID_CONFIG; goto fail; }
	st = fn_exec_mode(h->opts, inter_threads > 1 ? ORTCPU_EXEC_PARALLEL : ORTCPU_EXEC_SEQUENTIAL);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_INVALID_CONFIG; goto fail; }
	st = fn_opt_level(h->opts, ORTCPU_OPT_ENABLE_BASIC);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_INVALID_CONFIG; goto fail; }

	st = fn_create_sess(h->env, (const void*)model_bytes, model_len, h->opts, &h->session);
	if (st != NULL || h->session == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}

	st = fn_cpu_mem(ORTCPU_ALLOC_ARENA, ORTCPU_MEM_TYPE_DEFAULT, &h->mem_info);
	if (st != NULL || h->mem_info == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_UNAVAILABLE;
		goto fail;
	}
	st = fn_create_alloc(h->session, h->mem_info, &h->allocator);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		h->allocator = NULL;
	}

	size_t in_cnt = 0;
	size_t out_cnt = 0;
	st = fn_in_count(h->session, &in_cnt);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_MODEL_INVALID; goto fail; }
	st = fn_out_count(h->session, &out_cnt);
	if (st != NULL) { ortcpu_c_release_status(slots, st); err = ORTCPU_C_ERR_MODEL_INVALID; goto fail; }
	if (in_cnt != 1 || out_cnt != 1) {
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}

	st = fn_def_alloc(&def_alloc);
	if (st != NULL || def_alloc == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_UNAVAILABLE;
		goto fail;
	}
	st = fn_in_name(h->session, 0, def_alloc, &raw_in_name);
	if (st != NULL || raw_in_name == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}
	st = fn_out_name(h->session, 0, def_alloc, &raw_out_name);
	if (st != NULL || raw_out_name == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}

	size_t in_nlen = strlen(raw_in_name);
	size_t out_nlen = strlen(raw_out_name);
	if (in_nlen == 0 || in_nlen > ORTCPU_MAX_NAME_LEN || out_nlen == 0 || out_nlen > ORTCPU_MAX_NAME_LEN) {
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}
	memcpy(h->input_name, raw_in_name, in_nlen + 1);
	h->input_name_len = (int32_t)in_nlen;
	memcpy(h->output_name, raw_out_name, out_nlen + 1);
	h->output_name_len = (int32_t)out_nlen;

	st = fn_alloc_free(def_alloc, raw_in_name);
	raw_in_name = NULL;
	if (st != NULL) ortcpu_c_release_status(slots, st);
	st = fn_alloc_free(def_alloc, raw_out_name);
	raw_out_name = NULL;
	if (st != NULL) ortcpu_c_release_status(slots, st);

	st = fn_in_type(h->session, 0, &in_tinfo);
	if (st != NULL || in_tinfo == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}
	err = ortcpu_c_inspect_tensor_type_info(slots, in_tinfo, &h->input_rank, h->input_dims, &h->input_numel);
	fn_rel_type(in_tinfo);
	in_tinfo = NULL;
	if (err != ORTCPU_C_OK) {
		goto fail;
	}

	st = fn_out_type(h->session, 0, &out_tinfo);
	if (st != NULL || out_tinfo == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_MODEL_INVALID;
		goto fail;
	}
	err = ortcpu_c_inspect_tensor_type_info(slots, out_tinfo, &h->output_rank, h->output_dims, &h->output_numel);
	fn_rel_type(out_tinfo);
	out_tinfo = NULL;
	if (err != ORTCPU_C_OK) {
		goto fail;
	}

	*out_handle = h;
	return ORTCPU_C_OK;

fail:
	if (raw_in_name != NULL && def_alloc != NULL) {
		OrtcpuOpaqueStatus* fst = fn_alloc_free(def_alloc, raw_in_name);
		if (fst != NULL) ortcpu_c_release_status(slots, fst);
	}
	if (raw_out_name != NULL && def_alloc != NULL) {
		OrtcpuOpaqueStatus* fst = fn_alloc_free(def_alloc, raw_out_name);
		if (fst != NULL) ortcpu_c_release_status(slots, fst);
	}
	if (in_tinfo != NULL) fn_rel_type(in_tinfo);
	if (out_tinfo != NULL) fn_rel_type(out_tinfo);
	ortcpu_c_release_native_locked(h);
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	DeleteCriticalSection(&h->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_cond_destroy(&h->quiesce_cv);
	pthread_mutex_destroy(&h->mu);
#endif
	free(h);
	return err;
}

/*
 * Executes one native OrtApi::Run into caller-owned staging buffer out_buf.
 * Acquires in_flight on entry, validates output tensor dtype/shape/finiteness,
 * copies into out_buf, releases all ORT values, and ALWAYS decrements in_flight
 * before returning (so post-run V context callbacks calling close() never deadlock).
 */
static inline int32_t ortcpu_c_run_into_buf(
	OrtcpuNativeHandle* h,
	const double* in_data,
	uint64_t in_numel,
	double* out_buf,
	uint64_t out_numel
) {
	if (h == NULL) {
		return ORTCPU_C_ERR_UNINITIALIZED;
	}
	if (in_data == NULL || out_buf == NULL) {
		return ORTCPU_C_ERR_SHAPE_MISMATCH;
	}
	ortcpu_c_handle_lock(h);
	if (h->closed || h->session == NULL || h->mem_info == NULL || h->api_slots == NULL) {
		ortcpu_c_handle_unlock(h);
		return ORTCPU_C_ERR_CLOSED;
	}
	h->in_flight++;
	const void* const* slots = h->api_slots;
	OrtcpuOpaqueSession* sess = h->session;
	OrtcpuOpaqueMemoryInfo* mem_info = h->mem_info;
	ortcpu_c_handle_unlock(h);

	int32_t err = ORTCPU_C_OK;
	int32_t did_native_run = 0;
	OrtcpuOpaqueValue* in_val = NULL;
	OrtcpuOpaqueValue* out_val = NULL;
	OrtcpuOpaqueTensorShapeInfo* out_sinfo = NULL;

	if (in_numel != h->input_numel || out_numel != h->output_numel) {
		err = ORTCPU_C_ERR_SHAPE_MISMATCH;
		goto done;
	}

	OrtcpuFnCreateTensorWithData fn_make_tensor = NULL;
	OrtcpuFnRun fn_run = NULL;
	OrtcpuFnIsTensor fn_is_tensor = NULL;
	OrtcpuFnGetTensorTypeAndShape fn_get_shape = NULL;
	OrtcpuFnGetTensorElementType fn_elem_type = NULL;
	OrtcpuFnGetDimensionsCount fn_dim_count = NULL;
	OrtcpuFnGetDimensions fn_dims = NULL;
	OrtcpuFnGetTensorShapeElementCount fn_elem_count = NULL;
	OrtcpuFnGetTensorMutableData fn_mut_data = NULL;
	OrtcpuFnReleaseValue fn_rel_val = NULL;
	OrtcpuFnReleaseTensorTypeAndShapeInfo fn_rel_sinfo = NULL;

	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_CreateTensorWithDataAsOrtValue, fn_make_tensor);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_Run, fn_run);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_IsTensor, fn_is_tensor);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetTensorTypeAndShape, fn_get_shape);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetTensorElementType, fn_elem_type);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetDimensionsCount, fn_dim_count);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetDimensions, fn_dims);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetTensorShapeElementCount, fn_elem_count);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetTensorMutableData, fn_mut_data);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseValue, fn_rel_val);
	ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseTensorTypeAndShapeInfo, fn_rel_sinfo);

	size_t in_bytes = (size_t)(in_numel * (uint64_t)sizeof(double));
	OrtcpuOpaqueStatus* st = fn_make_tensor(
		mem_info,
		(void*)(uintptr_t)in_data,
		in_bytes,
		h->input_dims,
		(size_t)h->input_rank,
		ORTCPU_ONNX_ELEM_DOUBLE,
		&in_val
	);
	if (st != NULL || in_val == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}

	const char* in_names[1];
	const char* out_names[1];
	const OrtcpuOpaqueValue* ins[1];
	OrtcpuOpaqueValue* outs[1];
	in_names[0] = h->input_name;
	out_names[0] = h->output_name;
	ins[0] = in_val;
	outs[0] = NULL;

	st = fn_run(sess, NULL, in_names, ins, 1, out_names, 1, outs);
	did_native_run = 1;
	fn_rel_val(in_val);
	in_val = NULL;
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		if (outs[0] != NULL) fn_rel_val(outs[0]);
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}
	out_val = outs[0];
	if (out_val == NULL) {
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}

	int is_tensor = 0;
	st = fn_is_tensor(out_val, &is_tensor);
	if (st != NULL || !is_tensor) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}

	st = fn_get_shape(out_val, &out_sinfo);
	if (st != NULL || out_sinfo == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}
	int elem_type = 0;
	size_t out_ndim = 0;
	size_t out_cnt = 0;
	st = fn_elem_type(out_sinfo, &elem_type);
	if (st != NULL || elem_type != ORTCPU_ONNX_ELEM_DOUBLE) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_DTYPE_MISMATCH;
		goto done;
	}
	st = fn_dim_count(out_sinfo, &out_ndim);
	if (st != NULL || (int32_t)out_ndim != h->output_rank) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_SHAPE_MISMATCH;
		goto done;
	}
	int64_t got_dims[ORTCPU_MAX_RANK];
	memset(got_dims, 0, sizeof(got_dims));
	st = fn_dims(out_sinfo, got_dims, out_ndim);
	if (st != NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_SHAPE_MISMATCH;
		goto done;
	}
	for (size_t i = 0; i < out_ndim; i++) {
		if (got_dims[i] != h->output_dims[i]) {
			err = ORTCPU_C_ERR_SHAPE_MISMATCH;
			goto done;
		}
	}
	st = fn_elem_count(out_sinfo, &out_cnt);
	if (st != NULL || (uint64_t)out_cnt != out_numel) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_SHAPE_MISMATCH;
		goto done;
	}
	fn_rel_sinfo(out_sinfo);
	out_sinfo = NULL;

	void* raw_out = NULL;
	st = fn_mut_data(out_val, &raw_out);
	if (st != NULL || raw_out == NULL) {
		ortcpu_c_release_status(slots, st);
		err = ORTCPU_C_ERR_EXEC_FAILED;
		goto done;
	}
	const double* out_ptr = (const double*)raw_out;
	for (uint64_t i = 0; i < out_numel; i++) {
		if (!isfinite(out_ptr[i])) {
			err = ORTCPU_C_ERR_NAN_OR_INF;
			goto done;
		}
	}
	memcpy(out_buf, out_ptr, (size_t)(out_numel * (uint64_t)sizeof(double)));

done:
	if (out_sinfo != NULL) {
		OrtcpuFnReleaseTensorTypeAndShapeInfo rel_s = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseTensorTypeAndShapeInfo, rel_s);
		if (rel_s != NULL) rel_s(out_sinfo);
	}
	if (out_val != NULL) {
		OrtcpuFnReleaseValue rel_v = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseValue, rel_v);
		if (rel_v != NULL) rel_v(out_val);
	}
	if (in_val != NULL) {
		OrtcpuFnReleaseValue rel_v = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseValue, rel_v);
		if (rel_v != NULL) rel_v(in_val);
	}
	ortcpu_c_handle_lock(h);
	if (did_native_run) {
		h->run_count++;
	}
	if (h->in_flight > 0) {
		h->in_flight--;
		if (h->in_flight == 0 && h->closed) {
			ortcpu_c_handle_broadcast(h);
		}
	}
	ortcpu_c_handle_unlock(h);
	return err;
}

static inline void ortcpu_c_record_copy_alloc(
	OrtcpuNativeHandle* h,
	uint64_t delta_bytes,
	uint64_t run_total_bytes
) {
	if (h == NULL) {
		return;
	}
	ortcpu_c_handle_lock(h);
	h->last_copy_bytes = run_total_bytes;
	if (run_total_bytes > h->peak_copy_bytes) {
		h->peak_copy_bytes = run_total_bytes;
	}
	if (UINT64_MAX - h->total_copy_bytes < delta_bytes) {
		h->total_copy_bytes = UINT64_MAX;
	} else {
		h->total_copy_bytes += delta_bytes;
	}
	ortcpu_c_handle_unlock(h);
}

static inline int32_t ortcpu_c_parse_u64_str(const char* s, uint64_t* out) {
	if (s == NULL || s[0] == '\0') {
		return 0;
	}
	uint64_t acc = 0;
	for (size_t i = 0; s[i] != '\0'; i++) {
		char c = s[i];
		if (c < '0' || c > '9') {
			return 0;
		}
		uint64_t d = (uint64_t)(c - '0');
		if (acc > (UINT64_MAX - d) / 10U) {
			return 0;
		}
		acc = acc * 10U + d;
	}
	*out = acc;
	return 1;
}

static inline void ortcpu_c_query_os_rss(uint64_t* out_rss, int32_t* out_has_rss) {
	*out_rss = 0;
	*out_has_rss = 0;
#if defined(__linux__) && defined(__x86_64__)
	FILE* fp = fopen("/proc/self/statm", "r");
	if (fp == NULL) {
		return;
	}
	unsigned long long vsz_pages = 0;
	unsigned long long rss_pages = 0;
	int scanned = fscanf(fp, "%llu %llu", &vsz_pages, &rss_pages);
	fclose(fp);
	if (scanned == 2) {
		long page_sz = sysconf(_SC_PAGESIZE);
		if (page_sz > 0) {
			uint64_t bytes = 0;
			if (ortcpu_c_checked_mul_u64((uint64_t)rss_pages, (uint64_t)page_sz, &bytes)) {
				*out_rss = bytes;
				*out_has_rss = 1;
			}
		}
	}
#elif defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	typedef struct OrtcpuWinPmc {
		DWORD cb;
		DWORD PageFaultCount;
		SIZE_T PeakWorkingSetSize;
		SIZE_T WorkingSetSize;
		SIZE_T QuotaPeakPagedPoolUsage;
		SIZE_T QuotaPagedPoolUsage;
		SIZE_T QuotaPeakNonPagedPoolUsage;
		SIZE_T QuotaNonPagedPoolUsage;
		SIZE_T PagefileUsage;
		SIZE_T PeakPagefileUsage;
	} OrtcpuWinPmc;
	typedef BOOL (WINAPI* OrtcpuK32GetPmiFn)(HANDLE, OrtcpuWinPmc*, DWORD);
	HMODULE k32 = GetModuleHandleA("kernel32.dll");
	if (k32 != NULL) {
		FARPROC sym = GetProcAddress(k32, "K32GetProcessMemoryInfo");
		if (sym != NULL) {
			OrtcpuK32GetPmiFn fn = NULL;
			memcpy(&fn, &sym, sizeof(fn));
			OrtcpuWinPmc pmc;
			memset(&pmc, 0, sizeof(pmc));
			pmc.cb = (DWORD)sizeof(pmc);
			if (fn(GetCurrentProcess(), &pmc, (DWORD)sizeof(pmc))) {
				*out_rss = (uint64_t)pmc.WorkingSetSize;
				*out_has_rss = 1;
			}
		}
	}
#endif
}

static inline void ortcpu_c_memory_report(OrtcpuNativeHandle* h, OrtcpuMemSnapshot* out_snap) {
	if (out_snap == NULL) {
		return;
	}
	memset(out_snap, 0, sizeof(*out_snap));
	ortcpu_c_query_os_rss(&out_snap->rss_bytes, &out_snap->has_rss);
	if (h == NULL) {
		return;
	}

	OrtcpuOpaqueAllocator* alloc = NULL;
	const void* const* slots = NULL;
	ortcpu_c_handle_lock(h);
	out_snap->copy_bytes = h->peak_copy_bytes;
	out_snap->last_copy_bytes = h->last_copy_bytes;
	out_snap->total_copy_bytes = h->total_copy_bytes;
	if (!h->closed && h->allocator != NULL && h->api_slots != NULL) {
		h->in_flight++;
		alloc = h->allocator;
		slots = h->api_slots;
	}
	ortcpu_c_handle_unlock(h);

	if (alloc != NULL && slots != NULL) {
		OrtcpuFnAllocatorGetStats fn_stats = NULL;
		OrtcpuFnGetKeyValue fn_get_kv = NULL;
		OrtcpuFnReleaseKeyValuePairs fn_rel_kv = NULL;
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_AllocatorGetStats, fn_stats);
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_GetKeyValue, fn_get_kv);
		ORTCPU_LOAD_SLOT(slots, ORTCPU_SLOT_ReleaseKeyValuePairs, fn_rel_kv);
		if (fn_stats != NULL && fn_get_kv != NULL && fn_rel_kv != NULL) {
			OrtcpuOpaqueKeyValuePairs* kv = NULL;
			OrtcpuOpaqueStatus* st = fn_stats(alloc, &kv);
			if (st == NULL && kv != NULL) {
				const char* total_str = fn_get_kv(kv, "TotalAllocated");
				const char* in_use_str = fn_get_kv(kv, "InUse");
				uint64_t total_v = 0;
				uint64_t in_use_v = 0;
				if (ortcpu_c_parse_u64_str(total_str, &total_v)) {
					out_snap->native_arena_bytes = total_v;
					out_snap->has_native_arena = 1;
				}
				if (ortcpu_c_parse_u64_str(in_use_str, &in_use_v)) {
					out_snap->native_in_use_bytes = in_use_v;
					out_snap->has_native_arena = 1;
				}
				fn_rel_kv(kv);
			} else if (st != NULL) {
				ortcpu_c_release_status(slots, st);
			}
		}
		ortcpu_c_handle_lock(h);
		if (h->in_flight > 0) {
			h->in_flight--;
			if (h->in_flight == 0 && h->closed) {
				ortcpu_c_handle_broadcast(h);
			}
		}
		ortcpu_c_handle_unlock(h);
	}
}

static inline int32_t ortcpu_c_close(OrtcpuNativeHandle* h) {
	if (h == NULL) {
		return ORTCPU_C_ERR_UNINITIALIZED;
	}
	ortcpu_c_handle_lock(h);
	h->closed = 1;
	while (h->in_flight > 0) {
		ortcpu_c_handle_wait(h);
	}
	ortcpu_c_release_native_locked(h);
	ortcpu_c_handle_unlock(h);
	return ORTCPU_C_OK;
}

static inline void ortcpu_c_destroy(OrtcpuNativeHandle* h) {
	if (h == NULL) {
		return;
	}
	(void)ortcpu_c_close(h);
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
	DeleteCriticalSection(&h->mu);
#elif defined(__linux__) && defined(__x86_64__)
	pthread_cond_destroy(&h->quiesce_cv);
	pthread_mutex_destroy(&h->mu);
#endif
	free(h);
}

/* Metadata & status getters (no V string ABI assumptions). */
static inline int32_t ortcpu_c_is_open(OrtcpuNativeHandle* h) {
	if (h == NULL) {
		return 0;
	}
	ortcpu_c_handle_lock(h);
	int32_t open = (!h->closed && h->session != NULL) ? 1 : 0;
	ortcpu_c_handle_unlock(h);
	return open;
}

static inline uint64_t ortcpu_c_in_flight(OrtcpuNativeHandle* h) {
	if (h == NULL) {
		return 0;
	}
	ortcpu_c_handle_lock(h);
	uint64_t n = h->in_flight;
	ortcpu_c_handle_unlock(h);
	return n;
}

static inline uint64_t ortcpu_c_run_count(OrtcpuNativeHandle* h) {
	if (h == NULL) {
		return 0;
	}
	ortcpu_c_handle_lock(h);
	uint64_t n = h->run_count;
	ortcpu_c_handle_unlock(h);
	return n;
}

static inline int32_t ortcpu_c_layout_policy(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->layout_policy : 0;
}

static inline uint64_t ortcpu_c_max_copy_bytes(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->max_copy_bytes : 0;
}

static inline int32_t ortcpu_c_input_rank(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->input_rank : 0;
}

static inline int32_t ortcpu_c_output_rank(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->output_rank : 0;
}

static inline int64_t ortcpu_c_input_dim(const OrtcpuNativeHandle* h, int32_t axis) {
	if (h == NULL || axis < 0 || axis >= h->input_rank) return 0;
	return h->input_dims[axis];
}

static inline int64_t ortcpu_c_output_dim(const OrtcpuNativeHandle* h, int32_t axis) {
	if (h == NULL || axis < 0 || axis >= h->output_rank) return 0;
	return h->output_dims[axis];
}

static inline uint64_t ortcpu_c_input_numel(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->input_numel : 0;
}

static inline uint64_t ortcpu_c_output_numel(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->output_numel : 0;
}

static inline int32_t ortcpu_c_input_name_len(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->input_name_len : 0;
}

static inline int32_t ortcpu_c_output_name_len(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->output_name_len : 0;
}

static inline uint8_t ortcpu_c_input_name_byte(const OrtcpuNativeHandle* h, int32_t idx) {
	if (h == NULL || idx < 0 || idx >= h->input_name_len) return 0;
	return (uint8_t)h->input_name[idx];
}

static inline uint8_t ortcpu_c_output_name_byte(const OrtcpuNativeHandle* h, int32_t idx) {
	if (h == NULL || idx < 0 || idx >= h->output_name_len) return 0;
	return (uint8_t)h->output_name[idx];
}

static inline int32_t ortcpu_c_ort_version_len(const OrtcpuNativeHandle* h) {
	return h != NULL ? h->ort_version_len : 0;
}

static inline uint8_t ortcpu_c_ort_version_byte(const OrtcpuNativeHandle* h, int32_t idx) {
	if (h == NULL || idx < 0 || idx >= h->ort_version_len) return 0;
	return (uint8_t)h->ort_version[idx];
}

#ifdef __cplusplus
}
#endif

#endif /* RADOXV_ORTCPU_BRIDGE_H */
