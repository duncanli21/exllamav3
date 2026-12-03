// Test build of the sliced split-k GEMV (exl3_mgemm's sliced mode on sm_75): the launcher (quant/exl3_mgemv_sk.cu)
// with the instances the tests use, bound under its own module so that it runs next to the installed extension
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../../exllamav3/exllamav3_ext/util.h"
#include "../../exllamav3/exllamav3_ext/util.cuh"
#include "../../exllamav3/exllamav3_ext/quant/exl3_gemv_sk_kernel.cuh"
#include "../../exllamav3/exllamav3_ext/quant/exl3_gemv.cuh"
#include "../../exllamav3/exllamav3_ext/quant/exl3_devctx.cuh"

void* exl3_mgemv_sk_select_kernel(int bits, int cb, bool c_fp32, int mmode)
{
    #define SEL(bits_, cb_, fp32_) \
        if (bits == bits_ && cb == cb_ && c_fp32 == fp32_) \
            return mmode == 0 ? (void*) exl3_mgemv_sk_kernel<bits_, fp32_, cb_, 0, EXL3_GEMV_SK_WNT, EXL3_GEMV_SK_PF(0), false> : \
                   mmode == 1 ? (void*) exl3_mgemv_sk_kernel<bits_, fp32_, cb_, 1, EXL3_GEMV_SK_WNT, EXL3_GEMV_SK_PF(1), true> \
                              : (void*) exl3_mgemv_sk_kernel<bits_, fp32_, cb_, 2, EXL3_GEMV_SK_WNT_M(2), EXL3_GEMV_SK_PF(2), true>;
    SEL(8, 2, false)
    SEL(4, 2, false)
    SEL(8, 2, true)
    #undef SEL
    return nullptr;
}

// exl3_mgemm_gr's sliced-mode arguments, as the bundles pass them; returns whether the split-k kernel took the call
bool mgemv_sk
(
    const at::Tensor& A,                // (inputs, m, k) half
    const at::Tensor& B_list,           // (slices) int64
    at::Tensor& C,                      // carrier: (slices, m, max width), dtype only
    const at::Tensor& suh_list,         // (sources) int64
    at::Tensor& A_had,                  // (sources, m, k) half
    const at::Tensor& svh_list,         // (slices) int64
    const at::Tensor& size_n_list,      // (slices) int32
    const at::Tensor& c_ptrs,           // (slices) int64
    const at::Tensor& n_stride_list,    // (slices) int32
    const at::Tensor& had_src_list,     // (slices [+ sources]) int32
    int num_had_src,
    int K,
    int cb
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const half* A_ptr = (const half*) A.data_ptr();
    const void* B_ptr_ptr = B_list.data_ptr();
    void* C_ptr = C.data_ptr();
    int size_m = A.size(1), size_k = A.size(2), size_n = C.size(2);
    int* locks = nullptr;
    const void* suh_ptr_ptr = suh_list.data_ptr();
    half* A_had_ptr = (half*) A_had.data_ptr();
    const void* svh_ptr_ptr = svh_list.data_ptr();
    int64_t* indices_ptr = nullptr;
    half* weights_ptr = nullptr;
    int bszm_in = A.size(0), bszm_out = B_list.size(0), min_index = -1, max_index = -1, num_tokens = 1;
    const int* size_n_list_ptr = (const int*) size_n_list.data_ptr();
    void** c_list_ptr = (void**) c_ptrs.data_ptr();
    const int* n_stride_list_ptr = (const int*) n_stride_list.data_ptr();
    const int* had_src_list_ptr = (const int*) had_src_list.data_ptr();
    void* kernelArgs[] =
    {
        (void*)& A_ptr, (void*)& B_ptr_ptr, (void*)& C_ptr, (void*)& size_m, (void*)& size_k, (void*)& size_n,
        (void*)& locks, (void*)& suh_ptr_ptr, (void*)& A_had_ptr, (void*)& svh_ptr_ptr, (void*)& indices_ptr,
        (void*)& weights_ptr, (void*)& bszm_in, (void*)& bszm_out, (void*)& min_index, (void*)& max_index,
        (void*)& num_tokens, (void*)& size_n_list_ptr, (void*)& c_list_ptr, (void*)& n_stride_list_ptr,
        (void*)& had_src_list_ptr, (void*)& num_had_src
    };
    int device;
    cudaGetDevice(&device);
    const bool ok = exl3_mgemv_sk_try_launch(kernelArgs, size_m, size_k, size_n * bszm_out, bszm_out, K, false, cb,
                                             C.dtype() == at::kFloat, device, stream, nullptr);
    cuda_check(cudaPeekAtLastError());
    return ok;
}

// The single-matrix form after the refactor into exl3_gemv_sk_body (8 bpw mul1, fp16 out), launched as
// exl3_gemv_try_launch does: the same partition as the installed kernel, so the outputs must match it bit for bit
void gemv_sk_single(const at::Tensor& A, const at::Tensor& B, at::Tensor& C, const at::Tensor& suh, at::Tensor& A_had,
                    const at::Tensor& svh)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int size_m = A.size(0), size_k = A.size(1), size_n = B.size(1) * 16;
    const int mmode = size_m == 1 ? 0 : size_m <= EXL3_GEMV_MAX_M ? 1 : 2;
    void* kernel = mmode == 0 ? (void*) exl3_gemv_sk_kernel<8, false, 2, 0, EXL3_GEMV_SK_WNT, EXL3_GEMV_SK_PF(0), false> :
                   mmode == 1 ? (void*) exl3_gemv_sk_kernel<8, false, 2, 1, EXL3_GEMV_SK_WNT, EXL3_GEMV_SK_PF(1), true> :
                                (void*) exl3_gemv_sk_kernel<8, false, 2, 2, EXL3_GEMV_SK_WNT_M(2), EXL3_GEMV_SK_PF(2), true>;
    const int threads = EXL3_GEMV_SK_THREADS_M(mmode, EXL3_GEMV_SK_WNT_M(mmode));
    int device, blocks_per_sm;
    cudaGetDevice(&device);
    cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, 0));
    const int grid = blocks_per_sm * DevCtx::instance().get_num_sms(device);
    const half* A_ptr = (const half*) A.data_ptr();
    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = C.data_ptr();
    int* ws = (int*) DevCtx::instance().get_gemv_sk_ws(device);
    const half* suh_ptr = (const half*) suh.data_ptr();
    half* A_had_ptr = (half*) A_had.data_ptr();
    const half* svh_ptr = (const half*) svh.data_ptr();
    void* args[] = { (void*)& A_ptr, (void*)& B_ptr, (void*)& C_ptr, (void*)& size_m, (void*)& size_k, (void*)& size_n,
                     (void*)& ws, (void*)& suh_ptr, (void*)& A_had_ptr, (void*)& svh_ptr };
    cuda_check(cudaLaunchCooperativeKernel(kernel, dim3(grid), dim3(threads), args, 0, stream));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mgemv_sk", &mgemv_sk);
    m.def("gemv_sk_single", &gemv_sk_single);
}
