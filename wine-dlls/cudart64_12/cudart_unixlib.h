#ifndef BS_CUDART_UNIXLIB_H
#define BS_CUDART_UNIXLIB_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#pragma pack(push, 8)

enum CudartUnixOp {
    CUDART_UNIX_INIT              = 0,
    CUDART_UNIX_SHUTDOWN          = 1,
    CUDART_UNIX_ALLOC             = 2,
    CUDART_UNIX_FREE              = 3,
    CUDART_UNIX_MEMCPY            = 4,
    CUDART_UNIX_MEMCPY_2D         = 5,
    CUDART_UNIX_MEMSET            = 6,
    CUDART_UNIX_MEM_INFO          = 7,
    CUDART_UNIX_REGISTER_FATBIN   = 8,
    CUDART_UNIX_UNREGISTER_FATBIN = 9,
    CUDART_UNIX_REGISTER_FUNC     = 10,
    CUDART_UNIX_REGISTER_VAR      = 11,
    CUDART_UNIX_MEMCPY_TO_SYMBOL  = 12,
    CUDART_UNIX_LAUNCH_KERNEL     = 13,
    CUDART_UNIX_FUNC_GET_ATTRS    = 14,
    CUDART_UNIX_OCCUPANCY         = 15,
    CUDART_UNIX_STREAM_CREATE     = 16,
    CUDART_UNIX_STREAM_DESTROY    = 17,
    CUDART_UNIX_STREAM_SYNC       = 18,
    CUDART_UNIX_DEVICE_SYNC       = 19,
    CUDART_UNIX_EVENT_CREATE      = 20,
    CUDART_UNIX_EVENT_DESTROY     = 21,
    CUDART_UNIX_EVENT_RECORD      = 22,
    CUDART_UNIX_EVENT_SYNC        = 23,
    CUDART_UNIX_EVENT_QUERY       = 24,
    CUDART_UNIX_EVENT_ELAPSED     = 25,
    CUDART_UNIX_STREAM_WAIT_EVENT = 26,
    CUDART_UNIX_DEVICE_RESET      = 27,
    CUDART_UNIX_ARRAY_ALLOC       = 28,
    CUDART_UNIX_ARRAY_FREE        = 29,
    CUDART_UNIX_MEMCPY_TO_ARRAY   = 30,
    CUDART_UNIX_MEMCPY_2D_ARRAY   = 31,
    CUDART_UNIX_SURFACE_CREATE    = 32,
    CUDART_UNIX_SURFACE_DESTROY   = 33,
    CUDART_UNIX_HOST_REGISTER     = 34,
    CUDART_UNIX_HOST_UNREGISTER   = 35,
    CUDART_UNIX_HOST_GET_DEVPTR   = 36,
    CUDART_UNIX_DEVICE_WAIT_PTR_CHECK = 37,
    CUDART_UNIX_ARRAY_GET_INFO    = 38,
    CUDART_UNIX_LS_THREAD         = 39  /* BAMBUSCAN_CUDA_LOCKSTATS only: tell the unix side the caller's Windows TID */
};

typedef struct CudartInitArgs {
    uint64_t total_global_mem;
    uint64_t free_global_mem;
    uint32_t max_threadgroup_mem;
    uint32_t max_threads_per_block;
    uint32_t simd_width;
    uint32_t mp_count;
    uint32_t supports_metal3;
    int32_t  cuda_err;
    char     device_name[256];
} CudartInitArgs;

typedef struct CudartAllocArgs {
    uint64_t size_bytes;
    uint32_t flags;
    int32_t  cuda_err;
    uint64_t ptr;
} CudartAllocArgs;

typedef struct CudartFreeArgs {
    uint64_t ptr;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartFreeArgs;

typedef struct CudartMemcpyArgs {
    uint64_t dst;
    uint64_t src;
    uint64_t count_bytes;
    uint64_t stream_handle;
    int32_t  kind;
    int32_t  is_async;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartMemcpyArgs;

typedef struct CudartMemcpy2DArgs {
    uint64_t dst;
    uint64_t dpitch;
    uint64_t src;
    uint64_t spitch;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t stream_handle;
    int32_t  kind;
    int32_t  is_async;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartMemcpy2DArgs;

typedef struct CudartMemsetArgs {
    uint64_t dst;
    uint64_t count_bytes;
    uint64_t stream_handle;
    int32_t  value;
    int32_t  is_async;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartMemsetArgs;

typedef struct CudartMemInfoArgs {
    uint64_t free_bytes;
    uint64_t total_bytes;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartMemInfoArgs;

typedef struct CudartRegisterFatbinArgs {
    uint64_t fat_cubin_ptr;
    uint64_t fatbin_handle;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartRegisterFatbinArgs;

typedef struct CudartUnregisterFatbinArgs {
    uint64_t fatbin_handle;
} CudartUnregisterFatbinArgs;

typedef struct CudartRegisterFuncArgs {
    uint64_t fatbin_handle;
    uint64_t host_fun;
    uint64_t device_name_ptr;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartRegisterFuncArgs;

typedef struct CudartRegisterVarArgs {
    uint64_t fatbin_handle;
    uint64_t host_var;
    uint64_t device_name_ptr;
    uint64_t size_bytes;
    int32_t  ext;
    int32_t  is_constant;
    int32_t  is_global;
    int32_t  cuda_err;
} CudartRegisterVarArgs;

typedef struct CudartMemcpySymbolArgs {
    uint64_t symbol;
    uint64_t src;
    uint64_t count_bytes;
    uint64_t offset;
    uint64_t stream_handle;
    int32_t  kind;
    int32_t  is_async;
    int32_t  is_from_symbol;
    int32_t  cuda_err;
} CudartMemcpySymbolArgs;

#define CUDART_MAX_WATCH_SURF 8

typedef struct CudartLaunchArgs {
    uint64_t func;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t block_x;
    uint32_t block_y;
    uint32_t block_z;
    uint64_t shared_mem_bytes;
    uint64_t stream_handle;
    uint64_t args_ptr;
    int32_t  cuda_err;
    /* in: number of watch_surf entries; out: bit i set when the kernel arguments contain watch_surf[i] */
    uint32_t watch_count;
    uint32_t watch_hit;
    uint32_t reserved;
    uint64_t watch_surf[CUDART_MAX_WATCH_SURF];
} CudartLaunchArgs;

typedef struct CudartFuncAttrsArgs {
    uint64_t func;
    uint64_t shared_size_bytes;
    uint64_t const_size_bytes;
    uint64_t local_size_bytes;
    int32_t  max_threads_per_block;
    int32_t  num_regs;
    int32_t  ptx_version;
    int32_t  binary_version;
    int32_t  max_dyn_shared_bytes;
    int32_t  cuda_err;
} CudartFuncAttrsArgs;

typedef struct CudartOccupancyArgs {
    uint64_t func;
    uint64_t dyn_smem_bytes;
    int32_t  block_size;
    uint32_t flags;
    int32_t  num_blocks;
    int32_t  cuda_err;
} CudartOccupancyArgs;

typedef struct CudartStreamArgs {
    uint64_t stream_handle;
    uint32_t flags;
    int32_t  cuda_err;
} CudartStreamArgs;

typedef struct CudartEventArgs {
    uint64_t event_handle;
    uint64_t stream_handle;
    uint32_t flags;
    int32_t  cuda_err;
} CudartEventArgs;

typedef struct CudartEventElapsedArgs {
    uint64_t start_event;
    uint64_t end_event;
    float    elapsed_ms;
    int32_t  cuda_err;
} CudartEventElapsedArgs;

typedef struct CudartStreamWaitEventArgs {
    uint64_t stream_handle;
    uint64_t event_handle;
    uint32_t flags;
    int32_t  cuda_err;
} CudartStreamWaitEventArgs;

typedef struct CudartArrayAllocArgs {
    uint64_t array_handle;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t elem_bytes;
    uint32_t channels;
    uint32_t format_kind;
    uint32_t flags;
    int32_t  cuda_err;
} CudartArrayAllocArgs;

typedef struct CudartArrayFreeArgs {
    uint64_t array_handle;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartArrayFreeArgs;

typedef struct CudartArrayCopyArgs {
    uint64_t dst_array;
    uint64_t w_offset;
    uint64_t h_offset;
    uint64_t src_ptr;
    uint64_t spitch;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t stream_handle;
    int32_t  kind;
    int32_t  is_async;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartArrayCopyArgs;

typedef struct CudartSurfaceCreateArgs {
    uint64_t array_handle;
    uint64_t surf_handle;
    int32_t  res_type;
    int32_t  cuda_err;
} CudartSurfaceCreateArgs;

typedef struct CudartSurfaceDestroyArgs {
    uint64_t surf_handle;
    int32_t  cuda_err;
    int32_t  reserved;
} CudartSurfaceDestroyArgs;

typedef struct CudartHostRegArgs {
    uint64_t host_ptr;
    uint64_t size_bytes;
    uint32_t flags;
    int32_t  cuda_err;
    uint64_t dev_ptr;
} CudartHostRegArgs;

typedef struct CudartArrayInfoArgs {
    uint64_t array_handle;
    uint64_t cpu_ptr;
    uint64_t gpu_va;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t pitch;
    uint32_t elem_bytes;
    uint32_t channels;
    uint32_t format_kind;
    int32_t  cuda_err;
} CudartArrayInfoArgs;

typedef struct CudartLsThreadArgs {
    uint32_t tid;
    uint32_t reserved;
} CudartLsThreadArgs;

#pragma pack(pop)

#ifdef __cplusplus
}
#endif

#endif /* BS_CUDART_UNIXLIB_H */
