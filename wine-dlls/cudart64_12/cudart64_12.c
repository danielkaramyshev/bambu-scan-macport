#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cudart_unixlib.h"

#define CUDARTAPI __stdcall
#define MemoryWineUnixFuncs 1000

typedef uint64_t unixlib_handle_t;
typedef LONG NTSTATUS;
typedef NTSTATUS (WINAPI *pfn_wine_unix_call_dispatcher)(unixlib_handle_t handle, unsigned int code, void *args);
typedef NTSTATUS (WINAPI *pfn_NtQueryVirtualMemory)(HANDLE, PVOID, ULONG, PVOID, SIZE_T, PSIZE_T);

static HINSTANCE g_hinst = NULL;
static unixlib_handle_t g_unix_handle = 0;
static pfn_wine_unix_call_dispatcher g_dispatcher = NULL;
static DWORD g_tls_err = TLS_OUT_OF_INDEXES;
static DWORD g_tls_cfg = TLS_OUT_OF_INDEXES;
static int g_cur_device = 0;
static unsigned int g_dev_flags = 0;
static size_t g_dev_limits[8] = { 1024, 8388608, 0, 128, 32768, 0, 0, 0 };
static CudartInitArgs g_cached_init;
static int g_init_done = 0;

typedef struct bs_dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
} bs_dim3;

typedef struct bs_cudaFuncAttributes {
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
    int clusterDimMustBeSet;
    int requiredClusterWidth;
    int requiredClusterHeight;
    int requiredClusterDepth;
    int clusterSchedulingPolicyPreference;
    int nonPortableClusterSizeAllowed;
    int reserved[16];
} bs_cudaFuncAttributes;

typedef struct bs_cudaChannelFormatDesc {
    int x;
    int y;
    int z;
    int w;
    int f; /* enum cudaChannelFormatKind: 0=Signed, 1=Unsigned, 2=Float, 3=None */
} bs_cudaChannelFormatDesc;

typedef struct bs_cudaResourceDesc {
    int resType; /* 0 = Array, 1 = MipmappedArray, 2 = Linear, 3 = Pitch2D */
    int pad;
    union {
        struct { void *array; } array;
        struct { void *mipmap; } mipmap;
        struct { void *devPtr; bs_cudaChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void *devPtr; bs_cudaChannelFormatDesc desc; size_t width; size_t height; size_t pitchInBytes; } pitch2D;
    } res;
} bs_cudaResourceDesc;

typedef struct CallConfigNode {
    bs_dim3 gridDim;
    bs_dim3 blockDim;
    size_t  sharedMem;
    void   *stream;
} CallConfigNode;

typedef struct CallConfigStack {
    CallConfigNode items[64];
    int            top;
} CallConfigStack;

/* Live GL images: see the OpenGL interop section */
static unsigned int live_watch_surfaces(uint64_t *surfs, void **owners);
static void live_mark_dirty(void *owner);
static void live_array_written(void *array);
static void live_surface_created(void *array, uint64_t surf);
static void live_surface_destroyed(uint64_t surf);
static void live_upload_dirty(int already_synced);
static volatile LONG g_live_count;

/* BAMBUSCAN_CUDA_LOCKSTATS=1: time every unix call and log the slow ones ([cudart-pe] lines on stderr). Off: one branch. */
static int g_ls_on = 0;
static DWORD g_ls_thr_ms = 50;
static DWORD g_tls_ls = TLS_OUT_OF_INDEXES;
static LARGE_INTEGER g_ls_freq;
static const char *const k_ls_op_names[] = {
    "INIT", "SHUTDOWN", "ALLOC", "FREE", "MEMCPY", "MEMCPY_2D", "MEMSET", "MEM_INFO", "REGISTER_FATBIN",
    "UNREGISTER_FATBIN", "REGISTER_FUNC", "REGISTER_VAR", "MEMCPY_TO_SYMBOL", "LAUNCH_KERNEL", "FUNC_GET_ATTRS",
    "OCCUPANCY", "STREAM_CREATE", "STREAM_DESTROY", "STREAM_SYNC", "DEVICE_SYNC", "EVENT_CREATE", "EVENT_DESTROY",
    "EVENT_RECORD", "EVENT_SYNC", "EVENT_QUERY", "EVENT_ELAPSED", "STREAM_WAIT_EVENT", "DEVICE_RESET", "ARRAY_ALLOC",
    "ARRAY_FREE", "MEMCPY_TO_ARRAY", "MEMCPY_2D_ARRAY", "SURFACE_CREATE", "SURFACE_DESTROY", "HOST_REGISTER",
    "HOST_UNREGISTER", "HOST_GET_DEVPTR", "DEVICE_WAIT_PTR_CHECK", "ARRAY_GET_INFO", "LS_THREAD"
};

/* "name.dll+0xoff" for an address, only the file name of the module. */
static void ls_where(const void *addr, char *out, size_t cap) {
    HMODULE m = NULL;
    char path[MAX_PATH];
    if (addr && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   (LPCSTR)addr, &m) &&
        GetModuleFileNameA(m, path, sizeof(path))) {
        const char *base = path;
        for (const char *c = path; *c; ++c) if (*c == '\\' || *c == '/') base = c + 1;
        snprintf(out, cap, "%.60s+0x%llx", base, (unsigned long long)((const char *)addr - (const char *)m));
    } else {
        snprintf(out, cap, "?+%p", addr);
    }
}

static void ls_pe_log(unsigned int op, double ms, const void *api) {
    /* api = return address inside this DLL (which cudart entry point); caller = first frame outside it (the app) */
    void *frames[16];
    const void *ext = api;
    USHORT n = RtlCaptureStackBackTrace(1, 16, frames, NULL);
    for (USHORT i = 0; i < n; ++i) {
        HMODULE m = NULL;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCSTR)frames[i], &m) && m != g_hinst) { ext = frames[i]; break; }
    }
    char caller[96], via[96], line[384];
    ls_where(ext, caller, sizeof(caller));
    ls_where(api, via, sizeof(via));
    SYSTEMTIME t;
    GetLocalTime(&t);
    int len = snprintf(line, sizeof(line), "[cudart-pe] %04d-%02d-%02d %02d:%02d:%02d.%03d tid=%lu op=%s total=%.1fms caller=%s api=%s\n",
                       t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds,
                       (unsigned long)GetCurrentThreadId(),
                       op < sizeof(k_ls_op_names) / sizeof(k_ls_op_names[0]) ? k_ls_op_names[op] : "?", ms, caller, via);
    DWORD w;
    if (len > 0) WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, (DWORD)(len < (int)sizeof(line) ? len : (int)sizeof(line) - 1), &w, NULL);
}

static int unix_call_ls(unsigned int op, void *args) __attribute__((noinline));
static int unix_call_ls(unsigned int op, void *args) {
    const void *api = __builtin_return_address(0);
    if (!g_dispatcher || !g_unix_handle) return 3;
    if (g_tls_ls != TLS_OUT_OF_INDEXES && !TlsGetValue(g_tls_ls)) {
        /* first call of this thread: let the unix side label it with the Windows TID */
        TlsSetValue(g_tls_ls, (LPVOID)1);
        CudartLsThreadArgs la = { GetCurrentThreadId(), 0 };
        g_dispatcher(g_unix_handle, CUDART_UNIX_LS_THREAD, &la);
    }
    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    NTSTATUS st = g_dispatcher(g_unix_handle, op, args);
    QueryPerformanceCounter(&t1);
    double ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)g_ls_freq.QuadPart;
    if (ms >= (double)g_ls_thr_ms) ls_pe_log(op, ms, api);
    return (st == 0) ? 0 : 999;
}

static inline __attribute__((always_inline)) int unix_call(unsigned int op, void *args) {
    if (__builtin_expect(g_ls_on, 0)) return unix_call_ls(op, args);
    if (!g_dispatcher || !g_unix_handle) return 3; /* cudaErrorInitializationError */
    NTSTATUS st = g_dispatcher(g_unix_handle, op, args);
    return (st == 0) ? 0 : 999;
}

static void ensure_init_cached(void) {
    if (g_init_done) return;
    memset(&g_cached_init, 0, sizeof(g_cached_init));
    if (unix_call(CUDART_UNIX_INIT, &g_cached_init) == 0 && g_cached_init.cuda_err == 0) {
        g_init_done = 1;
    }
}

static int set_last_err(int err) {
    if (g_tls_err != TLS_OUT_OF_INDEXES) {
        TlsSetValue(g_tls_err, (LPVOID)(intptr_t)err);
    }
    return err;
}

static int get_last_err_val(int clear) {
    if (g_tls_err == TLS_OUT_OF_INDEXES) return 0;
    int val = (int)(intptr_t)TlsGetValue(g_tls_err);
    if (clear) TlsSetValue(g_tls_err, 0);
    return val;
}

static CallConfigStack *get_cfg_stack(void) {
    if (g_tls_cfg == TLS_OUT_OF_INDEXES) return NULL;
    CallConfigStack *s = (CallConfigStack *)TlsGetValue(g_tls_cfg);
    if (!s) {
        s = (CallConfigStack *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(CallConfigStack));
        TlsSetValue(g_tls_cfg, s);
    }
    return s;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_hinst = hinst;
        g_tls_err = TlsAlloc();
        g_tls_cfg = TlsAlloc();
        char ls_env[16];
        DWORD ls_len = GetEnvironmentVariableA("BAMBUSCAN_CUDA_LOCKSTATS", ls_env, sizeof(ls_env));
        if (ls_len && ls_len < sizeof(ls_env) && !strcmp(ls_env, "1")) {
            ls_len = GetEnvironmentVariableA("BAMBUSCAN_CUDA_LOCKSTATS_MS", ls_env, sizeof(ls_env));
            if (ls_len && ls_len < sizeof(ls_env) && atoi(ls_env) > 0) g_ls_thr_ms = (DWORD)atoi(ls_env);
            QueryPerformanceFrequency(&g_ls_freq);
            g_tls_ls = TlsAlloc();
            g_ls_on = 1;
        }
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        if (ntdll) {
            pfn_NtQueryVirtualMemory p_qvm = (pfn_NtQueryVirtualMemory)(void *)GetProcAddress(ntdll, "NtQueryVirtualMemory");
            void **p_disp = (void **)(void *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
            if (p_qvm && p_disp) {
                if (p_qvm((HANDLE)-1, (PVOID)hinst, MemoryWineUnixFuncs, &g_unix_handle, sizeof(g_unix_handle), NULL) == 0) {
                    g_dispatcher = (pfn_wine_unix_call_dispatcher)(*p_disp);
                }
            }
        }
    } else if (reason == DLL_THREAD_DETACH) {
        if (g_tls_cfg != TLS_OUT_OF_INDEXES) {
            CallConfigStack *s = (CallConfigStack *)TlsGetValue(g_tls_cfg);
            if (s) HeapFree(GetProcessHeap(), 0, s);
        }
    } else if (reason == DLL_PROCESS_DETACH) {
        if (!reserved && g_dispatcher && g_unix_handle) {
            unix_call(CUDART_UNIX_SHUTDOWN, NULL);
        }
        if (g_tls_err != TLS_OUT_OF_INDEXES) TlsFree(g_tls_err);
        if (g_tls_cfg != TLS_OUT_OF_INDEXES) TlsFree(g_tls_cfg);
        if (g_tls_ls != TLS_OUT_OF_INDEXES) TlsFree(g_tls_ls);
    }
    return TRUE;
}

/* ---- Error & Version API ---- */

const char * CUDARTAPI cudaGetErrorName(int error) {
    switch (error) {
        case 0: return "cudaSuccess";
        case 1: return "cudaErrorInvalidValue";
        case 2: return "cudaErrorMemoryAllocation";
        case 3: return "cudaErrorInitializationError";
        case 4: return "cudaErrorCudartUnloading";
        case 98: return "cudaErrorInvalidDeviceFunction";
        case 100: return "cudaErrorNoDevice";
        case 101: return "cudaErrorInvalidDevice";
        case 400: return "cudaErrorInvalidResourceHandle";
        case 600: return "cudaErrorNotReady";
        case 712: return "cudaErrorHostMemoryAlreadyRegistered";
        case 719: return "cudaErrorLaunchFailure";
        case 801: return "cudaErrorNotSupported";
        default: return "cudaErrorUnknown";
    }
}

const char * CUDARTAPI cudaGetErrorString(int error) {
    switch (error) {
        case 0: return "no error";
        case 1: return "invalid argument";
        case 2: return "out of memory";
        case 3: return "initialization error";
        case 98: return "invalid device function";
        case 100: return "no CUDA-capable device is detected";
        case 101: return "invalid device ordinal";
        case 400: return "invalid resource handle";
        case 600: return "device not ready";
        case 719: return "unspecified launch failure";
        case 801: return "operation not supported";
        default: return "unknown error";
    }
}

int CUDARTAPI cudaGetLastError(void) { return get_last_err_val(1); }
int CUDARTAPI cudaPeekAtLastError(void) { return get_last_err_val(0); }
int CUDARTAPI cudaDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return set_last_err(1);
    *driverVersion = 12040;
    return 0;
}
int CUDARTAPI cudaRuntimeGetVersion(int *runtimeVersion) {
    if (!runtimeVersion) return set_last_err(1);
    *runtimeVersion = 12040;
    return 0;
}

/* ---- Device Management ---- */

int CUDARTAPI cudaGetDeviceCount(int *count) {
    if (!count) return set_last_err(1);
    ensure_init_cached();
    *count = g_init_done ? 1 : 1;
    return 0;
}

int CUDARTAPI cudaGetDevice(int *device) {
    if (!device) return set_last_err(1);
    *device = g_cur_device;
    return 0;
}

int CUDARTAPI cudaSetDevice(int device) {
    if (device != 0) return set_last_err(101);
    ensure_init_cached();
    g_cur_device = device;
    return 0;
}

int CUDARTAPI cudaSetDeviceFlags(unsigned int flags) {
    g_dev_flags = flags;
    return 0;
}

int CUDARTAPI cudaDeviceReset(void) {
    unix_call(CUDART_UNIX_DEVICE_RESET, NULL);
    g_init_done = 0;
    return 0;
}

int CUDARTAPI cudaDeviceSynchronize(void) {
    CudartStreamArgs a = {0, 0, 0};
    unix_call(CUDART_UNIX_DEVICE_SYNC, &a);
    live_upload_dirty(1);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaThreadSynchronize(void) {
    return cudaDeviceSynchronize();
}

int CUDARTAPI cudaDeviceSetLimit(int limit, size_t value) {
    if (limit >= 0 && limit < 8) g_dev_limits[limit] = value;
    return 0;
}

int CUDARTAPI cudaDeviceGetLimit(size_t *pValue, int limit) {
    if (!pValue || limit < 0 || limit >= 8) return set_last_err(1);
    *pValue = g_dev_limits[limit];
    return 0;
}

int CUDARTAPI cudaDeviceGetAttribute(int *value, int attr, int device) {
    if (!value) return set_last_err(1);
    if (device != 0) return set_last_err(101);
    ensure_init_cached();
    int max_thr = g_cached_init.max_threads_per_block ? (int)g_cached_init.max_threads_per_block : 1024;
    int max_smem = g_cached_init.max_threadgroup_mem ? (int)g_cached_init.max_threadgroup_mem : 32768;
    int mp = g_cached_init.mp_count ? (int)g_cached_init.mp_count : 10;
    switch (attr) {
        case 1: *value = max_thr; break;           /* cudaDevAttrMaxThreadsPerBlock */
        case 2: case 3: *value = max_thr; break;   /* MaxBlockDimX/Y */
        case 4: *value = 64; break;                /* MaxBlockDimZ */
        case 5: *value = 2147483647; break;        /* MaxGridDimX */
        case 6: case 7: *value = 65535; break;     /* MaxGridDimY/Z */
        case 8: *value = max_smem; break;          /* MaxSharedMemoryPerBlock */
        case 9: *value = 65536; break;             /* TotalConstantMemory */
        case 10: *value = 32; break;               /* WarpSize */
        case 11: *value = 2147483647; break;       /* MaxPitch */
        case 12: *value = 65536; break;            /* MaxRegistersPerBlock */
        case 13: *value = 1500000; break;          /* ClockRate kHz */
        case 14: *value = 512; break;              /* TextureAlignment */
        case 15: *value = 1; break;                /* GpuOverlap */
        case 16: *value = mp; break;               /* MultiProcessorCount */
        case 17: *value = 0; break;                /* KernelExecTimeout */
        case 18: *value = 1; break;                /* Integrated (Apple Silicon Unified) */
        case 19: *value = 1; break;                /* CanMapHostMemory */
        case 20: *value = 0; break;                /* ComputeMode Default */
        case 31: *value = 1; break;                /* ConcurrentKernels */
        case 36: *value = 2500000; break;          /* MemoryClockRate kHz */
        case 37: *value = 512; break;              /* MemoryBusWidth */
        case 38: *value = 32 * 1024 * 1024; break; /* L2CacheSize */
        case 39: *value = max_thr * 2; break;      /* MaxThreadsPerMultiProcessor */
        case 41: *value = 1; break;                /* UnifiedAddressing */
        case 51: *value = 32; break;               /* TexturePitchAlignment */
        case 75: *value = 8; break;                /* ComputeCapabilityMajor (sm_89) */
        case 76: *value = 9; break;                /* ComputeCapabilityMinor */
        case 81: *value = max_smem; break;         /* MaxSharedMemoryPerMultiprocessor */
        case 83: *value = 1; break;                /* ManagedMemory */
        case 89: *value = 1; break;                /* ConcurrentManagedAccess */
        case 97: *value = max_smem; break;         /* MaxSharedMemoryPerBlockOptin */
        default: *value = 0; break;
    }
    return 0;
}

static void fill_device_prop_common(uint8_t *p, size_t sz) {
    ensure_init_cached();
    memset(p, 0, sz);
    const char *dname = g_cached_init.device_name[0] ? g_cached_init.device_name : "Apple Silicon Metal GPU";
    memcpy((char *)p, dname, strlen(dname) < 255 ? strlen(dname) + 1 : 255);
    /* uuid[16] at +0x100 */
    p[0x100] = 0x42; p[0x101] = 0x53; p[0x102] = 0x4d; p[0x103] = 0x54;

    uint64_t total_mem = g_cached_init.total_global_mem ? g_cached_init.total_global_mem : (32ull << 30);
    uint64_t smem = g_cached_init.max_threadgroup_mem ? g_cached_init.max_threadgroup_mem : 32768ull;
    uint32_t max_thr = g_cached_init.max_threads_per_block ? g_cached_init.max_threads_per_block : 1024u;
    uint32_t mp = g_cached_init.mp_count ? g_cached_init.mp_count : 10u;

    /* Verified offsets against ExtractedApp/cudart64_12.dll */
    *(uint64_t *)(p + 0x120) = total_mem;
    *(uint64_t *)(p + 0x128) = smem;       /* sharedMemPerBlock */
    *(int32_t  *)(p + 0x130) = 65536;      /* regsPerBlock */
    *(int32_t  *)(p + 0x134) = 32;         /* warpSize */
    *(uint64_t *)(p + 0x138) = 2147483647; /* memPitch */
    *(int32_t  *)(p + 0x140) = (int32_t)max_thr;
    *(int32_t  *)(p + 0x144) = (int32_t)max_thr;
    *(int32_t  *)(p + 0x148) = (int32_t)max_thr;
    *(int32_t  *)(p + 0x14c) = 64;
    *(int32_t  *)(p + 0x150) = 2147483647;
    *(int32_t  *)(p + 0x154) = 65535;
    *(int32_t  *)(p + 0x158) = 65535;
    if (sz >= 0x160) *(int32_t *)(p + 0x15c) = 1500000;
    *(uint64_t *)(p + 0x160) = 65536;      /* totalConstMem */
    *(int32_t  *)(p + 0x168) = 8;          /* major */
    *(int32_t  *)(p + 0x16c) = 9;          /* minor */
    *(uint64_t *)(p + 0x170) = 512;        /* textureAlignment */
    *(uint64_t *)(p + 0x178) = 32;         /* texturePitchAlignment */
    if (sz >= 0x2c0) {
        *(int32_t *)(p + 0x180) = 1;       /* deviceOverlap */
        *(int32_t *)(p + 0x184) = (int32_t)mp; /* multiProcessorCount */
        *(int32_t *)(p + 0x18c) = 1;       /* integrated */
        *(int32_t *)(p + 0x190) = 1;       /* canMapHostMemory */
        *(int32_t *)(p + 0x1ac) = 1500000; /* clockRate (v2) */
        *(int32_t *)(p + 0x238) = 1;       /* concurrentKernels */
        *(int32_t *)(p + 0x254) = 1;       /* tccDriver=0/asyncEngine */
        *(int32_t *)(p + 0x25c) = 1;       /* unifiedAddressing */
        *(int32_t *)(p + 0x260) = 2500000; /* memoryClockRate */
        *(int32_t *)(p + 0x264) = 512;     /* memoryBusWidth */
        *(int32_t *)(p + 0x268) = 32 * 1024 * 1024; /* l2CacheSize */
        *(int32_t *)(p + 0x270) = (int32_t)(max_thr * 2); /* maxThreadsPerMultiProcessor */
        *(uint64_t *)(p + 0x280) = smem;   /* sharedMemPerMultiprocessor */
        *(int32_t *)(p + 0x28c) = 1;       /* managedMemory */
        *(int32_t *)(p + 0x2a4) = 1;       /* concurrentManagedAccess */
        *(uint64_t *)(p + 0x2b8) = smem;   /* sharedMemPerBlockOptin */
    }
}

int CUDARTAPI cudaGetDeviceProperties(void *prop, int device) {
    if (!prop) return set_last_err(1);
    if (device != 0) return set_last_err(101);
    fill_device_prop_common((uint8_t *)prop, 728);
    return 0;
}

int CUDARTAPI cudaGetDeviceProperties_v2(void *prop, int device) {
    if (!prop) return set_last_err(1);
    if (device != 0) return set_last_err(101);
    fill_device_prop_common((uint8_t *)prop, 792);
    return 0;
}

/* ---- Fatbin / Module Registration ---- */

void ** CUDARTAPI __cudaRegisterFatBinary(void *fatCubin) {
    CudartRegisterFatbinArgs a = { (uint64_t)(uintptr_t)fatCubin, 0, 0, 0 };
    unix_call(CUDART_UNIX_REGISTER_FATBIN, &a);
    uint64_t *handle = (uint64_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(uint64_t));
    if (handle) *handle = a.fatbin_handle;
    return (void **)handle;
}

void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
    (void)fatCubinHandle;
}

void CUDARTAPI __cudaUnregisterFatBinary(void **fatCubinHandle) {
    if (!fatCubinHandle) return;
    CudartUnregisterFatbinArgs a = { *(uint64_t *)fatCubinHandle };
    unix_call(CUDART_UNIX_UNREGISTER_FATBIN, &a);
    HeapFree(GetProcessHeap(), 0, fatCubinHandle);
}

void CUDARTAPI __cudaRegisterFunction(
    void **fatCubinHandle, const char *hostFun, char *deviceFun,
    const char *deviceName, int thread_limit, void *tid, void *bid,
    bs_dim3 *bDim, bs_dim3 *gDim, int *wSize
) {
    (void)deviceFun; (void)thread_limit; (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
    if (!fatCubinHandle || !hostFun || !deviceName) return;
    CudartRegisterFuncArgs a;
    memset(&a, 0, sizeof(a));
    a.fatbin_handle = *(uint64_t *)fatCubinHandle;
    a.host_fun = (uint64_t)(uintptr_t)hostFun;
    a.device_name_ptr = (uint64_t)(uintptr_t)deviceName;
    unix_call(CUDART_UNIX_REGISTER_FUNC, &a);
}

void CUDARTAPI __cudaRegisterVar(
    void **fatCubinHandle, char *hostVar, char *deviceAddress,
    const char *deviceName, int ext, size_t size, int constant, int global
) {
    (void)deviceAddress;
    if (!fatCubinHandle || !hostVar || !deviceName) return;
    CudartRegisterVarArgs a;
    memset(&a, 0, sizeof(a));
    a.fatbin_handle = *(uint64_t *)fatCubinHandle;
    a.host_var = (uint64_t)(uintptr_t)hostVar;
    a.device_name_ptr = (uint64_t)(uintptr_t)deviceName;
    a.size_bytes = (uint64_t)size;
    a.ext = ext;
    a.is_constant = constant;
    a.is_global = global;
    unix_call(CUDART_UNIX_REGISTER_VAR, &a);
}

/* ---- Call Config & Launch ---- */

unsigned int CUDARTAPI __cudaPushCallConfiguration(bs_dim3 gridDim, bs_dim3 blockDim, size_t sharedMem, void *stream) {
    CallConfigStack *s = get_cfg_stack();
    if (!s || s->top >= 64) return 1;
    s->items[s->top].gridDim = gridDim;
    s->items[s->top].blockDim = blockDim;
    s->items[s->top].sharedMem = sharedMem;
    s->items[s->top].stream = stream;
    s->top++;
    return 0;
}

int CUDARTAPI __cudaPopCallConfiguration(bs_dim3 *gridDim, bs_dim3 *blockDim, size_t *sharedMem, void **stream) {
    CallConfigStack *s = get_cfg_stack();
    if (!s || s->top <= 0) return set_last_err(1);
    s->top--;
    if (gridDim) *gridDim = s->items[s->top].gridDim;
    if (blockDim) *blockDim = s->items[s->top].blockDim;
    if (sharedMem) *sharedMem = s->items[s->top].sharedMem;
    if (stream) *stream = s->items[s->top].stream;
    return 0;
}

int CUDARTAPI cudaLaunchKernel(const void *func, bs_dim3 gridDim, bs_dim3 blockDim, void **args, size_t sharedMem, void *stream) {
    if (!func) return set_last_err(98);
    CudartLaunchArgs a;
    memset(&a, 0, sizeof(a));
    a.func = (uint64_t)(uintptr_t)func;
    a.grid_x = gridDim.x; a.grid_y = gridDim.y; a.grid_z = gridDim.z;
    a.block_x = blockDim.x; a.block_y = blockDim.y; a.block_z = blockDim.z;
    a.shared_mem_bytes = (uint64_t)sharedMem;
    a.stream_handle = (uint64_t)(uintptr_t)stream;
    a.args_ptr = (uint64_t)(uintptr_t)args;
    void *owners[CUDART_MAX_WATCH_SURF];
    if (g_live_count) a.watch_count = live_watch_surfaces(a.watch_surf, owners);
    unix_call(CUDART_UNIX_LAUNCH_KERNEL, &a);
    for (unsigned int i = 0; i < a.watch_count; ++i) {
        if (a.watch_hit & (1u << i)) live_mark_dirty(owners[i]);
    }
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI __cudaLaunchKernel(const void *func, bs_dim3 gridDim, bs_dim3 blockDim, void **args, size_t sharedMem, void *stream) {
    return cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

int CUDARTAPI cudaFuncGetAttributes(bs_cudaFuncAttributes *attr, const void *func) {
    if (!attr || !func) return set_last_err(1);
    memset(attr, 0, sizeof(*attr));
    CudartFuncAttrsArgs a;
    memset(&a, 0, sizeof(a));
    a.func = (uint64_t)(uintptr_t)func;
    unix_call(CUDART_UNIX_FUNC_GET_ATTRS, &a);
    if (a.cuda_err) return set_last_err(a.cuda_err);
    attr->sharedSizeBytes = (size_t)a.shared_size_bytes;
    attr->constSizeBytes = (size_t)a.const_size_bytes;
    attr->localSizeBytes = (size_t)a.local_size_bytes;
    attr->maxThreadsPerBlock = a.max_threads_per_block;
    attr->numRegs = a.num_regs;
    attr->ptxVersion = a.ptx_version;
    attr->binaryVersion = a.binary_version;
    attr->maxDynamicSharedSizeBytes = a.max_dyn_shared_bytes;
    return 0;
}

int CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize, unsigned int flags
) {
    if (!numBlocks || !func) return set_last_err(1);
    CudartOccupancyArgs a = { (uint64_t)(uintptr_t)func, (uint64_t)dynamicSMemSize, blockSize, flags, 0, 0 };
    unix_call(CUDART_UNIX_OCCUPANCY, &a);
    *numBlocks = a.num_blocks;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, const void *func, int blockSize, size_t dynamicSMemSize
) {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

/* ---- Memory Management ---- */

int CUDARTAPI cudaMalloc(void **devPtr, size_t size) {
    if (!devPtr) return set_last_err(1);
    CudartAllocArgs a = { (uint64_t)size, 0, 0, 0 };
    unix_call(CUDART_UNIX_ALLOC, &a);
    *devPtr = (void *)(uintptr_t)a.ptr;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMallocManaged(void **devPtr, size_t size, unsigned int flags) {
    (void)flags;
    return cudaMalloc(devPtr, size);
}

int CUDARTAPI cudaMallocHost(void **ptr, size_t size) {
    return cudaMalloc(ptr, size);
}

int CUDARTAPI cudaHostAlloc(void **pHost, size_t size, unsigned int flags) {
    (void)flags;
    return cudaMalloc(pHost, size);
}

int CUDARTAPI cudaMallocPitch(void **devPtr, size_t *pitch, size_t width, size_t height) {
    if (!devPtr || !pitch) return set_last_err(1);
    size_t aligned_w = ((width + 511) / 512) * 512;
    if (aligned_w == 0) aligned_w = 512;
    *pitch = aligned_w;
    return cudaMalloc(devPtr, aligned_w * (height ? height : 1));
}

int CUDARTAPI cudaFree(void *devPtr) {
    if (!devPtr) return 0;
    CudartFreeArgs a = { (uint64_t)(uintptr_t)devPtr, 0, 0 };
    unix_call(CUDART_UNIX_FREE, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaFreeHost(void *ptr) {
    return cudaFree(ptr);
}

int CUDARTAPI cudaHostRegister(void *ptr, size_t size, unsigned int flags) {
    if (!ptr || size == 0) return set_last_err(1);
    CudartHostRegArgs a = { (uint64_t)(uintptr_t)ptr, (uint64_t)size, flags, 0, 0 };
    unix_call(CUDART_UNIX_HOST_REGISTER, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaHostUnregister(void *ptr) {
    if (!ptr) return set_last_err(1);
    CudartHostRegArgs a = { (uint64_t)(uintptr_t)ptr, 0, 0, 0, 0 };
    unix_call(CUDART_UNIX_HOST_UNREGISTER, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags) {
    (void)flags;
    if (!pDevice || !pHost) return set_last_err(1);
    CudartHostRegArgs a = { (uint64_t)(uintptr_t)pHost, 0, 0, 0, 0 };
    unix_call(CUDART_UNIX_HOST_GET_DEVPTR, &a);
    *pDevice = (void *)(uintptr_t)a.dev_ptr;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemGetInfo(size_t *freeMem, size_t *totalMem) {
    CudartMemInfoArgs a = {0, 0, 0, 0};
    unix_call(CUDART_UNIX_MEM_INFO, &a);
    if (freeMem) *freeMem = (size_t)a.free_bytes;
    if (totalMem) *totalMem = (size_t)a.total_bytes;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpy(void *dst, const void *src, size_t count, int kind) {
    if (count == 0) return 0;
    if (!dst || !src) return set_last_err(1);
    CudartMemcpyArgs a = { (uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)src, (uint64_t)count, 0, kind, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY, &a);
    live_upload_dirty(0);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpyAsync(void *dst, const void *src, size_t count, int kind, void *stream) {
    if (count == 0) return 0;
    if (!dst || !src) return set_last_err(1);
    CudartMemcpyArgs a = { (uint64_t)(uintptr_t)dst, (uint64_t)(uintptr_t)src, (uint64_t)count, (uint64_t)(uintptr_t)stream, kind, 1, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, int kind) {
    if (width == 0 || height == 0) return 0;
    if (!dst || !src) return set_last_err(1);
    CudartMemcpy2DArgs a = { (uint64_t)(uintptr_t)dst, dpitch, (uint64_t)(uintptr_t)src, spitch, width, height, 0, kind, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_2D, &a);
    live_upload_dirty(0);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, int kind, void *stream) {
    if (width == 0 || height == 0) return 0;
    if (!dst || !src) return set_last_err(1);
    CudartMemcpy2DArgs a = { (uint64_t)(uintptr_t)dst, dpitch, (uint64_t)(uintptr_t)src, spitch, width, height, (uint64_t)(uintptr_t)stream, kind, 1, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_2D, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset, int kind) {
    if (!symbol || !src) return set_last_err(1);
    CudartMemcpySymbolArgs a = { (uint64_t)(uintptr_t)symbol, (uint64_t)(uintptr_t)src, (uint64_t)count, (uint64_t)offset, 0, kind, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_TO_SYMBOL, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpyToSymbolAsync(const void *symbol, const void *src, size_t count, size_t offset, int kind, void *stream) {
    if (!symbol || !src) return set_last_err(1);
    CudartMemcpySymbolArgs a = { (uint64_t)(uintptr_t)symbol, (uint64_t)(uintptr_t)src, (uint64_t)count, (uint64_t)offset, (uint64_t)(uintptr_t)stream, kind, 1, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_TO_SYMBOL, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count, size_t offset, int kind) {
    (void)dst; (void)symbol; (void)count; (void)offset; (void)kind;
    return set_last_err(801);
}

int CUDARTAPI cudaMemset(void *devPtr, int value, size_t count) {
    if (count == 0) return 0;
    if (!devPtr) return set_last_err(1);
    CudartMemsetArgs a = { (uint64_t)(uintptr_t)devPtr, (uint64_t)count, 0, value, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMSET, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemsetAsync(void *devPtr, int value, size_t count, void *stream) {
    if (count == 0) return 0;
    if (!devPtr) return set_last_err(1);
    CudartMemsetArgs a = { (uint64_t)(uintptr_t)devPtr, (uint64_t)count, (uint64_t)(uintptr_t)stream, value, 1, 0, 0 };
    unix_call(CUDART_UNIX_MEMSET, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

/* ---- Streams & Events ---- */

int CUDARTAPI cudaStreamCreate(void **pStream) {
    if (!pStream) return set_last_err(1);
    CudartStreamArgs a = {0, 0, 0};
    unix_call(CUDART_UNIX_STREAM_CREATE, &a);
    *pStream = (void *)(uintptr_t)a.stream_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaStreamCreateWithFlags(void **pStream, unsigned int flags) {
    if (!pStream) return set_last_err(1);
    CudartStreamArgs a = {0, flags, 0};
    unix_call(CUDART_UNIX_STREAM_CREATE, &a);
    *pStream = (void *)(uintptr_t)a.stream_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaStreamDestroy(void *stream) {
    CudartStreamArgs a = { (uint64_t)(uintptr_t)stream, 0, 0 };
    unix_call(CUDART_UNIX_STREAM_DESTROY, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaStreamSynchronize(void *stream) {
    CudartStreamArgs a = { (uint64_t)(uintptr_t)stream, 0, 0 };
    unix_call(CUDART_UNIX_STREAM_SYNC, &a);
    live_upload_dirty(0);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaStreamWaitEvent(void *stream, void *event, unsigned int flags) {
    CudartStreamWaitEventArgs a = { (uint64_t)(uintptr_t)stream, (uint64_t)(uintptr_t)event, flags, 0 };
    unix_call(CUDART_UNIX_STREAM_WAIT_EVENT, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventCreate(void **event) {
    if (!event) return set_last_err(1);
    CudartEventArgs a = {0, 0, 0, 0};
    unix_call(CUDART_UNIX_EVENT_CREATE, &a);
    *event = (void *)(uintptr_t)a.event_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventCreateWithFlags(void **event, unsigned int flags) {
    if (!event) return set_last_err(1);
    CudartEventArgs a = {0, 0, flags, 0};
    unix_call(CUDART_UNIX_EVENT_CREATE, &a);
    *event = (void *)(uintptr_t)a.event_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventDestroy(void *event) {
    if (!event) return 0;
    CudartEventArgs a = { (uint64_t)(uintptr_t)event, 0, 0, 0 };
    unix_call(CUDART_UNIX_EVENT_DESTROY, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventRecord(void *event, void *stream) {
    if (!event) return set_last_err(400);
    CudartEventArgs a = { (uint64_t)(uintptr_t)event, (uint64_t)(uintptr_t)stream, 0, 0 };
    unix_call(CUDART_UNIX_EVENT_RECORD, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventSynchronize(void *event) {
    if (!event) return set_last_err(400);
    CudartEventArgs a = { (uint64_t)(uintptr_t)event, 0, 0, 0 };
    unix_call(CUDART_UNIX_EVENT_SYNC, &a);
    live_upload_dirty(0);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaEventQuery(void *event) {
    if (!event) return set_last_err(400);
    CudartEventArgs a = { (uint64_t)(uintptr_t)event, 0, 0, 0 };
    unix_call(CUDART_UNIX_EVENT_QUERY, &a);
    return a.cuda_err; /* 600 = cudaErrorNotReady without setting sticky error */
}

int CUDARTAPI cudaEventElapsedTime(float *ms, void *start, void *end) {
    if (!ms || !start || !end) return set_last_err(1);
    CudartEventElapsedArgs a = { (uint64_t)(uintptr_t)start, (uint64_t)(uintptr_t)end, 0.0f, 0 };
    unix_call(CUDART_UNIX_EVENT_ELAPSED, &a);
    *ms = a.elapsed_ms;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

/* ---- Arrays, Surfaces, and OpenGL Interop ---- */

static uint32_t channel_desc_to_format_kind(const bs_cudaChannelFormatDesc *desc) {
    uint32_t eb = (uint32_t)((desc->x + desc->y + desc->z + desc->w) / 8);
    uint32_t ch = (uint32_t)((desc->x > 0) + (desc->y > 0) + (desc->z > 0) + (desc->w > 0));
    uint32_t cb = (ch > 0 && eb >= ch) ? (eb / ch) : (eb ? eb : 4u);
    if (desc->f == 2) return (cb == 2u) ? 5u : 2u;
    if (desc->f == 0) return (cb == 4u) ? 3u : (cb == 2u ? 1u : 0u);
    return (cb == 1u) ? 0u : (cb == 2u ? 1u : 4u);
}

bs_cudaChannelFormatDesc CUDARTAPI cudaCreateChannelDesc(int x, int y, int z, int w, int f) {
    bs_cudaChannelFormatDesc d = { x, y, z, w, f };
    return d;
}

int CUDARTAPI cudaGetChannelDesc(bs_cudaChannelFormatDesc *desc, const void *array) {
    if (!desc || !array) return set_last_err(1);
    CudartArrayInfoArgs info;
    memset(&info, 0, sizeof(info));
    info.array_handle = (uint64_t)(uintptr_t)array;
    unix_call(CUDART_UNIX_ARRAY_GET_INFO, &info);
    if (info.cuda_err) return set_last_err(info.cuda_err);
    uint32_t ch = info.channels ? info.channels : 1u;
    int bits = (int)((info.elem_bytes * 8u) / ch);
    int f = 1;
    if (info.format_kind == 2u || info.format_kind == 5u) f = 2;
    else if (info.format_kind == 3u) f = 0;
    desc->x = (ch >= 1u) ? bits : 0;
    desc->y = (ch >= 2u) ? bits : 0;
    desc->z = (ch >= 3u) ? bits : 0;
    desc->w = (ch >= 4u) ? bits : 0;
    desc->f = f;
    return 0;
}

int CUDARTAPI cudaMallocArray(void **array, const bs_cudaChannelFormatDesc *desc, size_t width, size_t height, unsigned int flags) {
    if (!array || !desc) return set_last_err(1);
    uint32_t eb = (uint32_t)((desc->x + desc->y + desc->z + desc->w) / 8);
    if (eb == 0) eb = 4;
    uint32_t ch = (desc->x > 0) + (desc->y > 0) + (desc->z > 0) + (desc->w > 0);
    uint32_t fk = channel_desc_to_format_kind(desc);
    CudartArrayAllocArgs a = { 0, (uint32_t)width, (uint32_t)(height ? height : 1), 1u, eb, ch ? ch : 1u, fk, flags, 0 };
    unix_call(CUDART_UNIX_ARRAY_ALLOC, &a);
    *array = (void *)(uintptr_t)a.array_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

typedef struct bs_cudaExtent { size_t width; size_t height; size_t depth; } bs_cudaExtent;
int CUDARTAPI cudaMalloc3DArray(void **array, const bs_cudaChannelFormatDesc *desc, bs_cudaExtent extent, unsigned int flags) {
    if (!array || !desc) return set_last_err(1);
    uint32_t eb = (uint32_t)((desc->x + desc->y + desc->z + desc->w) / 8);
    if (eb == 0) eb = 4;
    uint32_t ch = (desc->x > 0) + (desc->y > 0) + (desc->z > 0) + (desc->w > 0);
    uint32_t fk = channel_desc_to_format_kind(desc);
    CudartArrayAllocArgs a = { 0, (uint32_t)extent.width, (uint32_t)(extent.height ? extent.height : 1), (uint32_t)(extent.depth ? extent.depth : 1), eb, ch ? ch : 1u, fk, flags, 0 };
    unix_call(CUDART_UNIX_ARRAY_ALLOC, &a);
    *array = (void *)(uintptr_t)a.array_handle;
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaFreeArray(void *array) {
    if (!array) return 0;
    CudartArrayFreeArgs a = { (uint64_t)(uintptr_t)array, 0, 0 };
    unix_call(CUDART_UNIX_ARRAY_FREE, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpyToArray(void *dst, size_t wOffset, size_t hOffset, const void *src, size_t count, int kind) {
    if (!dst || !src) return set_last_err(1);
    CudartArrayCopyArgs a = { (uint64_t)(uintptr_t)dst, wOffset, hOffset, (uint64_t)(uintptr_t)src, count, count, 1, 0, kind, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_TO_ARRAY, &a);
    if (!a.cuda_err) live_array_written(dst);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpy2DToArray(void *dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch, size_t width, size_t height, int kind) {
    if (!dst || !src) return set_last_err(1);
    CudartArrayCopyArgs a = { (uint64_t)(uintptr_t)dst, wOffset, hOffset, (uint64_t)(uintptr_t)src, spitch, width, height, 0, kind, 0, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_2D_ARRAY, &a);
    if (!a.cuda_err) live_array_written(dst);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaMemcpy2DToArrayAsync(void *dst, size_t wOffset, size_t hOffset, const void *src, size_t spitch, size_t width, size_t height, int kind, void *stream) {
    if (!dst || !src) return set_last_err(1);
    CudartArrayCopyArgs a = { (uint64_t)(uintptr_t)dst, wOffset, hOffset, (uint64_t)(uintptr_t)src, spitch, width, height, (uint64_t)(uintptr_t)stream, kind, 1, 0, 0 };
    unix_call(CUDART_UNIX_MEMCPY_2D_ARRAY, &a);
    if (!a.cuda_err) live_array_written(dst);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaCreateSurfaceObject(uint64_t *pSurfObject, const bs_cudaResourceDesc *pResDesc) {
    if (!pSurfObject || !pResDesc) return set_last_err(1);
    uint64_t arr = (pResDesc->resType == 0) ? (uint64_t)(uintptr_t)pResDesc->res.array.array : 0;
    CudartSurfaceCreateArgs a = { arr, 0, pResDesc->resType, 0 };
    unix_call(CUDART_UNIX_SURFACE_CREATE, &a);
    *pSurfObject = a.surf_handle;
    if (!a.cuda_err && arr) live_surface_created((void *)(uintptr_t)arr, a.surf_handle);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaDestroySurfaceObject(uint64_t surfObject) {
    if (!surfObject) return 0;
    CudartSurfaceDestroyArgs a = { surfObject, 0, 0 };
    live_surface_destroyed(surfObject);
    unix_call(CUDART_UNIX_SURFACE_DESTROY, &a);
    return a.cuda_err ? set_last_err(a.cuda_err) : 0;
}

int CUDARTAPI cudaGetSurfaceObjectResourceDesc(bs_cudaResourceDesc *pResDesc, uint64_t surfObject) {
    if (!pResDesc) return set_last_err(1);
    memset(pResDesc, 0, sizeof(*pResDesc));
    pResDesc->res.array.array = (void *)(uintptr_t)surfObject;
    return 0;
}

/* Lazy OpenGL/WGL entrypoints resolved from opengl32.dll without static linkage */
#define BS_GL_TEXTURE_2D                  0x0DE1u
#define BS_GL_TEXTURE_RECTANGLE           0x84F5u
#define BS_GL_TEXTURE_BINDING_2D          0x8069u
#define BS_GL_TEXTURE_BINDING_RECTANGLE   0x84F6u
#define BS_GL_TEXTURE_WIDTH               0x1000u
#define BS_GL_TEXTURE_HEIGHT              0x1001u
#define BS_GL_TEXTURE_INTERNAL_FORMAT     0x1003u
#define BS_GL_UNPACK_ROW_LENGTH           0x0CF2u
#define BS_GL_UNPACK_ALIGNMENT            0x0CF5u
#define BS_GL_PACK_ROW_LENGTH             0x0D02u
#define BS_GL_PACK_ALIGNMENT              0x0D05u
#define BS_GL_PIXEL_PACK_BUFFER           0x88EBu
#define BS_GL_PIXEL_UNPACK_BUFFER         0x88ECu
#define BS_GL_PIXEL_PACK_BUFFER_BINDING   0x88EDu
#define BS_GL_PIXEL_UNPACK_BUFFER_BINDING 0x88EFu
#define BS_GL_ARRAY_BUFFER                0x8892u
#define BS_GL_ARRAY_BUFFER_BINDING        0x8894u
#define BS_GL_BUFFER_SIZE                 0x8764u

#define BS_GL_RED                         0x1903u
#define BS_GL_RG                          0x8227u
#define BS_GL_RGBA                        0x1908u
#define BS_GL_RED_INTEGER                 0x8D94u
#define BS_GL_UNSIGNED_BYTE               0x1401u
#define BS_GL_UNSIGNED_SHORT              0x1403u
#define BS_GL_INT                         0x1404u
#define BS_GL_UNSIGNED_INT                0x1405u
#define BS_GL_FLOAT                       0x1406u
#define BS_GL_HALF_FLOAT                  0x140Bu

#define BS_GL_R8                          0x8229
#define BS_GL_R16                         0x822A
#define BS_GL_R16F                        0x822D
#define BS_GL_R32F                        0x822E
#define BS_GL_RG32F                       0x8230
#define BS_GL_R32I                        0x8235
#define BS_GL_R32UI                       0x8236
#define BS_GL_RGBA8                       0x8058
#define BS_GL_RGBA16F                     0x881A
#define BS_GL_RGBA32F                     0x8814

typedef void * (WINAPI *pfn_wglGetCurrentContext)(void);
typedef void * (WINAPI *pfn_wglGetProcAddress)(const char *);
typedef void (WINAPI *pfn_glGetIntegerv)(unsigned int pname, int *data);
typedef void (WINAPI *pfn_glBindTexture)(unsigned int target, unsigned int texture);
typedef void (WINAPI *pfn_glGetTexLevelParameteriv)(unsigned int target, int level, unsigned int pname, int *params);
typedef void (WINAPI *pfn_glTexSubImage2D)(unsigned int target, int level, int xoffset, int yoffset, int width, int height, unsigned int format, unsigned int type, const void *pixels);
typedef void (WINAPI *pfn_glGetTexImage)(unsigned int target, int level, unsigned int format, unsigned int type, void *pixels);
typedef void (WINAPI *pfn_glPixelStorei)(unsigned int pname, int param);
typedef void (WINAPI *pfn_glBindBuffer)(unsigned int target, unsigned int buffer);
typedef void (WINAPI *pfn_glGetBufferParameteriv)(unsigned int target, unsigned int pname, int *params);
typedef void (WINAPI *pfn_glBufferSubData)(unsigned int target, intptr_t offset, intptr_t size, const void *data);
typedef void (WINAPI *pfn_glGetBufferSubData)(unsigned int target, intptr_t offset, intptr_t size, void *data);

static struct {
    HMODULE gl_mod;
    int core_loaded;
    pfn_wglGetCurrentContext wglGetCurrentContext;
    pfn_wglGetProcAddress wglGetProcAddress;
    pfn_glGetIntegerv glGetIntegerv;
    pfn_glBindTexture glBindTexture;
    pfn_glGetTexLevelParameteriv glGetTexLevelParameteriv;
    pfn_glTexSubImage2D glTexSubImage2D;
    pfn_glGetTexImage glGetTexImage;
    pfn_glPixelStorei glPixelStorei;
    pfn_glBindBuffer glBindBuffer;
    pfn_glGetBufferParameteriv glGetBufferParameteriv;
    pfn_glBufferSubData glBufferSubData;
    pfn_glGetBufferSubData glGetBufferSubData;
} g_gl;

static int ensure_gl_core(void) {
    if (!g_gl.gl_mod) {
        g_gl.gl_mod = GetModuleHandleA("opengl32.dll");
        if (!g_gl.gl_mod) return 0;
    }
    if (!g_gl.core_loaded) {
        g_gl.wglGetCurrentContext = (pfn_wglGetCurrentContext)(void *)GetProcAddress(g_gl.gl_mod, "wglGetCurrentContext");
        g_gl.wglGetProcAddress = (pfn_wglGetProcAddress)(void *)GetProcAddress(g_gl.gl_mod, "wglGetProcAddress");
        g_gl.glGetIntegerv = (pfn_glGetIntegerv)(void *)GetProcAddress(g_gl.gl_mod, "glGetIntegerv");
        g_gl.glBindTexture = (pfn_glBindTexture)(void *)GetProcAddress(g_gl.gl_mod, "glBindTexture");
        g_gl.glGetTexLevelParameteriv = (pfn_glGetTexLevelParameteriv)(void *)GetProcAddress(g_gl.gl_mod, "glGetTexLevelParameteriv");
        g_gl.glTexSubImage2D = (pfn_glTexSubImage2D)(void *)GetProcAddress(g_gl.gl_mod, "glTexSubImage2D");
        g_gl.glGetTexImage = (pfn_glGetTexImage)(void *)GetProcAddress(g_gl.gl_mod, "glGetTexImage");
        g_gl.glPixelStorei = (pfn_glPixelStorei)(void *)GetProcAddress(g_gl.gl_mod, "glPixelStorei");
        g_gl.core_loaded = 1;
    }
    return g_gl.wglGetCurrentContext && g_gl.glGetIntegerv && g_gl.glBindTexture &&
           g_gl.glGetTexLevelParameteriv && g_gl.glTexSubImage2D &&
           g_gl.glGetTexImage && g_gl.glPixelStorei;
}

static void *resolve_gl_proc(const char *name) {
    void *p = NULL;
    if (g_gl.wglGetProcAddress) {
        p = g_gl.wglGetProcAddress(name);
        if ((uintptr_t)p <= 3u || (intptr_t)p == -1) p = NULL;
    }
    if (!p && g_gl.gl_mod) {
        p = (void *)GetProcAddress(g_gl.gl_mod, name);
    }
    return p;
}

static int ensure_gl_buffer_procs(void) {
    if (!ensure_gl_core() || !g_gl.wglGetCurrentContext()) return 0;
    if (!g_gl.glBindBuffer) g_gl.glBindBuffer = (pfn_glBindBuffer)resolve_gl_proc("glBindBuffer");
    if (!g_gl.glGetBufferParameteriv) g_gl.glGetBufferParameteriv = (pfn_glGetBufferParameteriv)resolve_gl_proc("glGetBufferParameteriv");
    if (!g_gl.glBufferSubData) g_gl.glBufferSubData = (pfn_glBufferSubData)resolve_gl_proc("glBufferSubData");
    if (!g_gl.glGetBufferSubData) g_gl.glGetBufferSubData = (pfn_glGetBufferSubData)resolve_gl_proc("glGetBufferSubData");
    return g_gl.glBindBuffer && g_gl.glGetBufferParameteriv &&
           g_gl.glBufferSubData && g_gl.glGetBufferSubData;
}

static unsigned int gl_tex_binding_pname(unsigned int target) {
    if (target == BS_GL_TEXTURE_RECTANGLE) return BS_GL_TEXTURE_BINDING_RECTANGLE;
    return BS_GL_TEXTURE_BINDING_2D;
}

static void gl_internal_fmt_to_cuda(
    int internal_fmt,
    bs_cudaChannelFormatDesc *out_desc,
    unsigned int *out_fmt,
    unsigned int *out_type
) {
    switch (internal_fmt) {
        case BS_GL_R32F:
        case (int)BS_GL_RED:
            *out_desc = cudaCreateChannelDesc(32, 0, 0, 0, 2);
            *out_fmt = BS_GL_RED;
            *out_type = BS_GL_FLOAT;
            break;
        case BS_GL_R32UI:
            *out_desc = cudaCreateChannelDesc(32, 0, 0, 0, 1);
            *out_fmt = BS_GL_RED_INTEGER;
            *out_type = BS_GL_UNSIGNED_INT;
            break;
        case BS_GL_R32I:
            *out_desc = cudaCreateChannelDesc(32, 0, 0, 0, 0);
            *out_fmt = BS_GL_RED_INTEGER;
            *out_type = BS_GL_INT;
            break;
        case BS_GL_R16F:
            *out_desc = cudaCreateChannelDesc(16, 0, 0, 0, 2);
            *out_fmt = BS_GL_RED;
            *out_type = BS_GL_HALF_FLOAT;
            break;
        case BS_GL_R16:
            *out_desc = cudaCreateChannelDesc(16, 0, 0, 0, 1);
            *out_fmt = BS_GL_RED;
            *out_type = BS_GL_UNSIGNED_SHORT;
            break;
        case BS_GL_R8:
            *out_desc = cudaCreateChannelDesc(8, 0, 0, 0, 1);
            *out_fmt = BS_GL_RED;
            *out_type = BS_GL_UNSIGNED_BYTE;
            break;
        case BS_GL_RG32F:
            *out_desc = cudaCreateChannelDesc(32, 32, 0, 0, 2);
            *out_fmt = BS_GL_RG;
            *out_type = BS_GL_FLOAT;
            break;
        case BS_GL_RGBA32F:
            *out_desc = cudaCreateChannelDesc(32, 32, 32, 32, 2);
            *out_fmt = BS_GL_RGBA;
            *out_type = BS_GL_FLOAT;
            break;
        case BS_GL_RGBA16F:
            *out_desc = cudaCreateChannelDesc(16, 16, 16, 16, 2);
            *out_fmt = BS_GL_RGBA;
            *out_type = BS_GL_HALF_FLOAT;
            break;
        case BS_GL_RGBA8:
        case (int)BS_GL_RGBA:
        default:
            *out_desc = cudaCreateChannelDesc(8, 8, 8, 8, 1);
            *out_fmt = BS_GL_RGBA;
            *out_type = BS_GL_UNSIGNED_BYTE;
            break;
    }
}

/* OpenGL Interop resources backed by zero-copy Unified Memory arrays/buffers */
typedef struct GraphicsRes {
    void *array;
    void *dev_ptr;
    size_t size_bytes;
    int is_buffer;
    unsigned int gl_id;
    unsigned int gl_target;
    unsigned int reg_flags;
    int width;
    int height;
    unsigned int gl_format;
    unsigned int gl_type;
    void *array_cpu_ptr;
    bs_cudaChannelFormatDesc chan_desc;
    void *glrc;                 /* GL context current at registration */
    volatile LONG dirty;        /* written by CUDA since the last copy into the texture */
    DWORD dirty_tid;            /* thread that wrote it */
    uint64_t surfs[4];          /* surface objects created on the array while it is mapped */
} GraphicsRes;

/* Copies the array into its GL texture. The calling thread must have the texture's context current. */
static void gl_upload_image(GraphicsRes *gr) {
    int prev_tex = 0, prev_align = 4, prev_row_len = 0, prev_unpack_buf = 0;
    g_gl.glGetIntegerv(gl_tex_binding_pname(gr->gl_target), &prev_tex);
    g_gl.glGetIntegerv(BS_GL_UNPACK_ALIGNMENT, &prev_align);
    g_gl.glGetIntegerv(BS_GL_UNPACK_ROW_LENGTH, &prev_row_len);
    if (ensure_gl_buffer_procs()) {
        g_gl.glGetIntegerv(BS_GL_PIXEL_UNPACK_BUFFER_BINDING, &prev_unpack_buf);
        if (prev_unpack_buf != 0) g_gl.glBindBuffer(BS_GL_PIXEL_UNPACK_BUFFER, 0);
    }
    g_gl.glPixelStorei(BS_GL_UNPACK_ALIGNMENT, 1);
    g_gl.glPixelStorei(BS_GL_UNPACK_ROW_LENGTH, 0);
    g_gl.glBindTexture(gr->gl_target, gr->gl_id);
    g_gl.glTexSubImage2D(gr->gl_target, 0, 0, 0, gr->width, gr->height,
                         gr->gl_format, gr->gl_type, gr->array_cpu_ptr);
    g_gl.glBindTexture(gr->gl_target, (unsigned int)prev_tex);
    g_gl.glPixelStorei(BS_GL_UNPACK_ALIGNMENT, prev_align);
    g_gl.glPixelStorei(BS_GL_UNPACK_ROW_LENGTH, prev_row_len);
    if (prev_unpack_buf != 0 && g_gl.glBindBuffer) {
        g_gl.glBindBuffer(BS_GL_PIXEL_UNPACK_BUFFER, (unsigned int)prev_unpack_buf);
    }
}

/* Live images. Real CUDA shares memory with a mapped GL texture, and Bambu Scan's live laser view relies on
 * it: SceneRenderer maps its textures once and never unmaps them while embroidery.dll writes them every
 * frame. Our arrays are separate memory, so each write to a mapped image is tracked here and copied into the
 * texture at the next synchronization point on the thread that owns the texture's GL context. */
#define MAX_LIVE_IMAGES 8
static GraphicsRes *g_live[MAX_LIVE_IMAGES];
static SRWLOCK g_live_lock = SRWLOCK_INIT;
static volatile LONG g_live_dirty;

static void live_trace_no_context(void) {
    static volatile LONG said;
    char on[2];
    if (!GetEnvironmentVariableA("BAMBUSCAN_CUDA_TRACE", on, sizeof(on))) return;
    if (InterlockedExchange(&said, 1)) return;
    static const char msg[] = "[cudart] mapped GL image written, but this thread does not have its GL context current\n";
    DWORD n;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), msg, sizeof(msg) - 1, &n, NULL);
}

static void live_add(GraphicsRes *gr) {
    AcquireSRWLockExclusive(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (!g_live[i]) { g_live[i] = gr; InterlockedIncrement(&g_live_count); break; }
    }
    ReleaseSRWLockExclusive(&g_live_lock);
}

static void live_remove(GraphicsRes *gr) {
    AcquireSRWLockExclusive(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (g_live[i] == gr) { g_live[i] = NULL; InterlockedDecrement(&g_live_count); }
    }
    memset(gr->surfs, 0, sizeof(gr->surfs));
    gr->dirty = 0;
    ReleaseSRWLockExclusive(&g_live_lock);
}

static unsigned int live_watch_surfaces(uint64_t *surfs, void **owners) {
    unsigned int n = 0;
    AcquireSRWLockShared(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        for (int k = 0; g_live[i] && k < 4; ++k) {
            if (g_live[i]->surfs[k] && n < CUDART_MAX_WATCH_SURF) {
                surfs[n] = g_live[i]->surfs[k];
                owners[n++] = g_live[i];
            }
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
    return n;
}

static void live_mark_dirty(void *owner) {
    AcquireSRWLockShared(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (g_live[i] == owner) {
            g_live[i]->dirty_tid = GetCurrentThreadId();
            InterlockedExchange(&g_live[i]->dirty, 1);
            InterlockedExchange(&g_live_dirty, 1);
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
}

static void live_array_written(void *array) {
    if (!g_live_count) return;
    AcquireSRWLockShared(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (g_live[i] && g_live[i]->array == array) {
            g_live[i]->dirty_tid = GetCurrentThreadId();
            InterlockedExchange(&g_live[i]->dirty, 1);
            InterlockedExchange(&g_live_dirty, 1);
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
    live_upload_dirty(0);
}

static void live_surface_created(void *array, uint64_t surf) {
    if (!g_live_count) return;
    AcquireSRWLockExclusive(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (g_live[i] && g_live[i]->array == array) {
            int empty = -1, exists = 0;
            for (int k = 0; k < 4; ++k) {
                if (g_live[i]->surfs[k] == surf) { exists = 1; break; }
                if (!g_live[i]->surfs[k] && empty < 0) empty = k;
            }
            if (!exists) g_live[i]->surfs[empty >= 0 ? empty : 3] = surf;
        }
    }
    ReleaseSRWLockExclusive(&g_live_lock);
}

static void live_surface_destroyed(uint64_t surf) {
    if (!g_live_count) return;
    AcquireSRWLockExclusive(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        for (int k = 0; g_live[i] && k < 4; ++k) {
            if (g_live[i]->surfs[k] == surf) g_live[i]->surfs[k] = 0;
        }
    }
    ReleaseSRWLockExclusive(&g_live_lock);
}

static void live_upload_dirty(int already_synced) {
    if (!g_live_dirty) return;
    if (!InterlockedExchange(&g_live_dirty, 0)) return;
    void *ctx = ensure_gl_core() ? g_gl.wglGetCurrentContext() : NULL;
    GraphicsRes *todo[MAX_LIVE_IMAGES];
    int n = 0, left = 0, stuck = 0;
    AcquireSRWLockShared(&g_live_lock);
    for (int i = 0; i < MAX_LIVE_IMAGES; ++i) {
        if (!g_live[i] || !g_live[i]->dirty) continue;
        if (ctx && g_live[i]->glrc == ctx) {
            if (InterlockedExchange(&g_live[i]->dirty, 0)) todo[n++] = g_live[i];
        } else {
            left = 1;
            /* The writer itself reached a sync point without the context: nothing will upload this image */
            if (g_live[i]->dirty_tid == GetCurrentThreadId()) stuck = 1;
        }
    }
    ReleaseSRWLockShared(&g_live_lock);
    if (left) InterlockedExchange(&g_live_dirty, 1);
    if (stuck) live_trace_no_context();
    if (!n) return;
    /* Images are only unmapped or unregistered on this thread, so the pointers stay valid without the lock */
    if (!already_synced) {
        CudartStreamArgs a = {0, 0, 0};
        unix_call(CUDART_UNIX_DEVICE_SYNC, &a);  /* the kernel that wrote the image may still be queued */
    }
    for (int i = 0; i < n; ++i) gl_upload_image(todo[i]);
}

int CUDARTAPI cudaGraphicsGLRegisterImage(void **resource, unsigned int image, unsigned int target, unsigned int flags) {
    if (!resource) return set_last_err(1);
    GraphicsRes *gr = (GraphicsRes *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(GraphicsRes));
    if (!gr) return set_last_err(2);

    unsigned int tex_target = target ? target : BS_GL_TEXTURE_2D;
    int tex_w = 2048;
    int tex_h = 2048;
    bs_cudaChannelFormatDesc desc = cudaCreateChannelDesc(8, 8, 8, 8, 1);
    unsigned int gl_fmt = BS_GL_RGBA;
    unsigned int gl_type = BS_GL_UNSIGNED_BYTE;

    if (ensure_gl_core() && g_gl.wglGetCurrentContext() != NULL && image != 0) {
        int prev_tex = 0, w = 0, h = 0, internal_fmt = 0;
        g_gl.glGetIntegerv(gl_tex_binding_pname(tex_target), &prev_tex);
        g_gl.glBindTexture(tex_target, image);
        g_gl.glGetTexLevelParameteriv(tex_target, 0, BS_GL_TEXTURE_WIDTH, &w);
        g_gl.glGetTexLevelParameteriv(tex_target, 0, BS_GL_TEXTURE_HEIGHT, &h);
        g_gl.glGetTexLevelParameteriv(tex_target, 0, BS_GL_TEXTURE_INTERNAL_FORMAT, &internal_fmt);
        g_gl.glBindTexture(tex_target, (unsigned int)prev_tex);
        if (w > 0 && h > 0) {
            tex_w = w;
            tex_h = h;
            gl_internal_fmt_to_cuda(internal_fmt, &desc, &gl_fmt, &gl_type);
        }
    }

    int err = cudaMallocArray(&gr->array, &desc, (size_t)tex_w, (size_t)tex_h, 0);
    if (err != 0) {
        HeapFree(GetProcessHeap(), 0, gr);
        return err;
    }

    CudartArrayInfoArgs info;
    memset(&info, 0, sizeof(info));
    info.array_handle = (uint64_t)(uintptr_t)gr->array;
    unix_call(CUDART_UNIX_ARRAY_GET_INFO, &info);
    if (info.cuda_err == 0) {
        gr->array_cpu_ptr = (void *)(uintptr_t)info.cpu_ptr;
    }

    gr->is_buffer = 0;
    gr->glrc = ensure_gl_core() ? g_gl.wglGetCurrentContext() : NULL;
    gr->gl_id = image;
    gr->gl_target = tex_target;
    gr->reg_flags = flags;
    gr->width = tex_w;
    gr->height = tex_h;
    gr->gl_format = gl_fmt;
    gr->gl_type = gl_type;
    gr->chan_desc = desc;
    gr->size_bytes = (size_t)tex_w * (size_t)tex_h * (size_t)((desc.x + desc.y + desc.z + desc.w) / 8);
    *resource = gr;
    return 0;
}

int CUDARTAPI cudaGraphicsGLRegisterBuffer(void **resource, unsigned int buffer, unsigned int flags) {
    if (!resource) return set_last_err(1);
    GraphicsRes *gr = (GraphicsRes *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(GraphicsRes));
    if (!gr) return set_last_err(2);

    size_t buf_sz = 4096;
    if (ensure_gl_buffer_procs() && buffer != 0) {
        int prev_buf = 0, queried_sz = 0;
        g_gl.glGetIntegerv(BS_GL_ARRAY_BUFFER_BINDING, &prev_buf);
        g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, buffer);
        g_gl.glGetBufferParameteriv(BS_GL_ARRAY_BUFFER, BS_GL_BUFFER_SIZE, &queried_sz);
        g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, (unsigned int)prev_buf);
        if (queried_sz > 0) buf_sz = (size_t)queried_sz;
    }

    gr->is_buffer = 1;
    gr->gl_id = buffer;
    gr->gl_target = BS_GL_ARRAY_BUFFER;
    gr->reg_flags = flags;
    gr->size_bytes = buf_sz;
    int err = cudaMalloc(&gr->dev_ptr, gr->size_bytes);
    if (err != 0) {
        HeapFree(GetProcessHeap(), 0, gr);
        return err;
    }
    *resource = gr;
    return 0;
}

int CUDARTAPI cudaGraphicsUnregisterResource(void *resource) {
    if (!resource) return 0;
    GraphicsRes *gr = (GraphicsRes *)resource;
    live_remove(gr);
    if (gr->array) cudaFreeArray(gr->array);
    if (gr->dev_ptr) cudaFree(gr->dev_ptr);
    HeapFree(GetProcessHeap(), 0, gr);
    return 0;
}

int CUDARTAPI cudaGraphicsMapResources(int count, void **resources, void *stream) {
    if (count < 0 || (count > 0 && !resources)) return set_last_err(1);
    int err = cudaStreamSynchronize(stream);
    if (err != 0) return err;

    int has_gl = (ensure_gl_core() && g_gl.wglGetCurrentContext() != NULL);
    for (int i = 0; i < count; ++i) {
        GraphicsRes *gr = (GraphicsRes *)resources[i];
        if (!gr) return set_last_err(400);
        if (!(gr->reg_flags & 2u /* WriteDiscard */) && has_gl && gr->gl_id != 0) {
            if (!gr->is_buffer && gr->array_cpu_ptr) {
                int prev_tex = 0, prev_align = 4, prev_row_len = 0, prev_pack_buf = 0;
                g_gl.glGetIntegerv(gl_tex_binding_pname(gr->gl_target), &prev_tex);
                g_gl.glGetIntegerv(BS_GL_PACK_ALIGNMENT, &prev_align);
                g_gl.glGetIntegerv(BS_GL_PACK_ROW_LENGTH, &prev_row_len);
                if (ensure_gl_buffer_procs()) {
                    g_gl.glGetIntegerv(BS_GL_PIXEL_PACK_BUFFER_BINDING, &prev_pack_buf);
                    if (prev_pack_buf != 0) g_gl.glBindBuffer(BS_GL_PIXEL_PACK_BUFFER, 0);
                }
                g_gl.glPixelStorei(BS_GL_PACK_ALIGNMENT, 1);
                g_gl.glPixelStorei(BS_GL_PACK_ROW_LENGTH, 0);
                g_gl.glBindTexture(gr->gl_target, gr->gl_id);
                g_gl.glGetTexImage(gr->gl_target, 0, gr->gl_format, gr->gl_type, gr->array_cpu_ptr);
                g_gl.glBindTexture(gr->gl_target, (unsigned int)prev_tex);
                g_gl.glPixelStorei(BS_GL_PACK_ALIGNMENT, prev_align);
                g_gl.glPixelStorei(BS_GL_PACK_ROW_LENGTH, prev_row_len);
                if (prev_pack_buf != 0 && g_gl.glBindBuffer) {
                    g_gl.glBindBuffer(BS_GL_PIXEL_PACK_BUFFER, (unsigned int)prev_pack_buf);
                }
            } else if (gr->is_buffer && gr->dev_ptr && ensure_gl_buffer_procs()) {
                int prev_buf = 0;
                g_gl.glGetIntegerv(BS_GL_ARRAY_BUFFER_BINDING, &prev_buf);
                g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, gr->gl_id);
                g_gl.glGetBufferSubData(BS_GL_ARRAY_BUFFER, 0, (intptr_t)gr->size_bytes, gr->dev_ptr);
                g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, (unsigned int)prev_buf);
            }
        }
        if (!gr->is_buffer && !(gr->reg_flags & 1u /* ReadOnly */) && gr->glrc && gr->gl_id && gr->array_cpu_ptr) {
            live_remove(gr);
            live_add(gr);
        }
    }
    return 0;
}

int CUDARTAPI cudaGraphicsUnmapResources(int count, void **resources, void *stream) {
    if (count < 0 || (count > 0 && !resources)) return set_last_err(1);
    int err = cudaStreamSynchronize(stream);
    if (err != 0) return err;

    int has_gl = (ensure_gl_core() && g_gl.wglGetCurrentContext() != NULL);
    for (int i = 0; i < count; ++i) {
        GraphicsRes *gr = (GraphicsRes *)resources[i];
        if (!gr) return set_last_err(400);
        if (!gr->is_buffer) live_remove(gr);
        if (!(gr->reg_flags & 1u /* ReadOnly */) && has_gl && gr->gl_id != 0) {
            if (!gr->is_buffer && gr->array_cpu_ptr) {
                gl_upload_image(gr);
            } else if (gr->is_buffer && gr->dev_ptr && ensure_gl_buffer_procs()) {
                int prev_buf = 0;
                g_gl.glGetIntegerv(BS_GL_ARRAY_BUFFER_BINDING, &prev_buf);
                g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, gr->gl_id);
                g_gl.glBufferSubData(BS_GL_ARRAY_BUFFER, 0, (intptr_t)gr->size_bytes, gr->dev_ptr);
                g_gl.glBindBuffer(BS_GL_ARRAY_BUFFER, (unsigned int)prev_buf);
            }
        }
    }
    return 0;
}

int CUDARTAPI cudaGraphicsSubResourceGetMappedArray(void **array, void *resource, unsigned int arrayIndex, unsigned int mipLevel) {
    (void)arrayIndex; (void)mipLevel;
    if (!array || !resource) return set_last_err(1);
    *array = ((GraphicsRes *)resource)->array;
    return *array ? 0 : set_last_err(400);
}

int CUDARTAPI cudaGraphicsResourceGetMappedPointer(void **devPtr, size_t *size, void *resource) {
    if (!devPtr || !resource) return set_last_err(1);
    GraphicsRes *gr = (GraphicsRes *)resource;
    *devPtr = gr->dev_ptr;
    if (size) *size = gr->size_bytes;
    return gr->dev_ptr ? 0 : set_last_err(400);
}
