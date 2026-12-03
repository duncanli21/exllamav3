#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <map>
#include "exl3_gemv.cuh"
#include "../util.h"
#include "../util.cuh"
#include "exl3_devctx.cuh"
#include "exl3_gemv_sk_kernel.cuh"

// Launcher of the sliced split-k GEMV (exl3_gemv_sk_kernel.cuh, SLICED): exl3_mgemm's sliced mode on sm_75. The
// kernel takes exl3_mgemm_kernel's arguments, with the split-k workspace in place of the locks (graph parameter
// patching does not touch it), so the caller records the same graph sites as for the mgemm kernel
bool exl3_mgemv_sk_try_launch
(
    void** kernel_args,
    int size_m,
    int size_k,
    int max_cols,
    int num_slices,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    void** launched_kernel
)
{
    if (half_k || K < 2 || K > 8 || (K < 4 && cb == 0)) return false;
    if (size_m < 1 || size_m > EXL3_GEMV_SK_MAX_M || size_k % 128 || max_cols % 128) return false;
    if (num_slices < 1 || num_slices > EXL3_GEMV_SK_MAX_SLICES) return false;
    if (exl3_gemv_env_mode() == 0 || exl3_gemv_sk_env_mode() == 0) return false;
    if (DevCtx::instance().get_cc(device) != CC_OLD) return false;

    const int mmode = size_m == 1 ? 0 : size_m <= EXL3_GEMV_MAX_M ? 1 : 2;
    void* kernel = exl3_mgemv_sk_select_kernel(K, cb, c_fp32, mmode);
    if (!kernel) return false;

    static std::map<void*, int> occ_cache[MAX_DEVICES];
    const int threads = EXL3_GEMV_SK_THREADS_M(mmode, EXL3_GEMV_SK_WNT_M(mmode));
    auto it = occ_cache[device].find(kernel);
    int blocks_per_sm;
    if (it != occ_cache[device].end()) blocks_per_sm = it->second;
    else
    {
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, 0));
        occ_cache[device][kernel] = blocks_per_sm;
    }

    // Workspace bound from the widest the slices can be (their widths are on the device), same geometry as the
    // kernel
    const int pf = EXL3_GEMV_SK_PF(mmode);
    const int grid = blocks_per_sm * DevCtx::instance().get_num_sms(device);
    const int warps = grid * (threads / 32);
    const int cols = EXL3_GEMV_SK_WNT_M(mmode) * 16;
    const int kslices = size_k / 16;
    const int total = max_cols / cols * kslices;
    const int span_w = CEIL_DIVIDE(CEIL_DIVIDE(total, MAX(warps, 1)), pf) * pf;
    const int max_gpb = CEIL_DIVIDE(span_w * (threads / 32), kslices) + 1;
    const size_t ws_floats = (size_t) grid * max_gpb * EXL3_GEMV_SK_ROWS(mmode) * cols;
    if (grid < 1 || ws_floats > EXL3_GEMV_SK_WS_FLOATS) return false;

    int* ws = (int*) DevCtx::instance().get_gemv_sk_ws(device);
    void* args[22];
    for (int i = 0; i < 22; ++i) args[i] = kernel_args[i];
    args[6] = (void*) &ws;
    cuda_check(cudaLaunchCooperativeKernel(kernel, dim3(grid), dim3(threads), args, 0, stream));
    if (launched_kernel) *launched_kernel = kernel;
    return true;
}
