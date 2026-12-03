#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>
#include <cstdlib>

// EXL3_GEMV: 0 disables the path, 1/unset = heuristic (default), 2 = use wherever the hard constraints allow
inline int exl3_gemv_env_mode()
{
    const char* env = std::getenv("EXL3_GEMV");
    return env ? atoi(env) : 1;
}

// sm_75 split-k GEMV (exl3_gemv_sk_kernel.cuh): EXL3_GEMV_SK = 0 disables it, unset/1 = on
inline int exl3_gemv_sk_env_mode()
{
    const char* env = std::getenv("EXL3_GEMV_SK");
    return env ? atoi(env) : 1;
}

// QTIP-style small-m GEMV path (see exl3_gemv_kernel.cuh). Launched from exl3_gemm when the
// heuristic applies; also exposed directly for testing. Same kernel arguments as
// exl3_gemm_kernel, so graph recording/patching is identical.

// Try to dispatch a GEMM call to the GEMV kernel. Returns false (launching nothing) if the
// call is not eligible. On success *launched_kernel receives the kernel pointer for graph
// recording. `force` bypasses the shape heuristic but not the hard constraints.
bool exl3_gemv_try_launch
(
    void** kernel_args,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    cudaStream_t stream,
    void** launched_kernel,
    bool force
);

// Kernel instances for the half-integer bitrates (comp_units/exl3_gemv_half_inst.cu)
void* exl3_gemv_select_kernel_half(int bits, bool c_fp32, int mmode, int cfg, bool smem);

// Kernel instances of the sm_75 split-k GEMV (comp_units/exl3_gemv_sk_inst.cu)
void* exl3_gemv_sk_select_kernel(int bits, int cb, bool c_fp32, int mmode);

// The same kernel over the column slices of several matrices: exl3_mgemm's sliced mode (attention projection
// bundles) on sm_75, 1 <= m <= 16 (instances in comp_units/exl3_mgemv_sk_inst.cu, launcher in exl3_mgemv_sk.cu).
// kernel_args are exl3_mgemm_kernel's; max_cols bounds the slices' total width (sizes the workspace check). False
// (launching nothing) if the call is not eligible
void* exl3_mgemv_sk_select_kernel(int bits, int cb, bool c_fp32, int mmode);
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
);

// Direct entry point (testing): errors if the call is not hard-eligible
void exl3_gemv
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1
);
