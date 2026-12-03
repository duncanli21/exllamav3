#include <cuda_fp16.h>
#include "attn_res.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Functions.h>
#include "util.h"
#include "util.cuh"

#define AR_THREADS 1024         // norm of a row: one wide block
#define AR_MIX_THREADS 256      // mix of a row: every warp reduces every source's sums, so the block stays narrow
#define AR_MAX_SRC 8
#define AR_MIX_PER 16           // channels a mix thread keeps in registers: dim <= AR_MIX_PER * AR_MIX_THREADS
#define AR_MAX_Q 4
#define HC_THREADS 128
#define HC_MAX_DIM 128          // head_clip with bank: clipped vector staged in shared memory

// EXL3_AR_DEC=0 keeps the original mix kernel (one block per output) for A/B; unset/1: the decode forms
static bool attn_res_dec_enabled()
{
    static const bool v = [] { const char* e = std::getenv("EXL3_AR_DEC"); return !(e && *e == '0'); }();
    return v;
}

// Sum over the block; sh holds one float per warp
__device__ __forceinline__ float ar_block_sum(float v, float* sh)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    if (warps == 1) return v;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = lane < warps ? sh[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

struct AttnResMixSrc
{
    int n;
    int slot[AR_MAX_SRC];
};

// Warp sum of v, left by lane 0 in sh[warp]
#define AR_WARP_PUT(v, sh)                                                                          \
{                                                                                                   \
    float a_ = (v);                                                                                 \
    for (int o_ = 16; o_ > 0; o_ /= 2) a_ += __shfl_xor_sync(0xffffffff, a_, o_);                   \
    if (lane == 0) (sh)[warp] = a_;                                                                 \
}

// One block per (row, output). An output is one query over one of up to two source sets, so that mixes of the
// same stack that do not depend on each other (a later loop pass mixes the states and the messages) share a
// launch. The source count is a run-time value under a fixed, unrolled bound, which keeps the accumulators in
// registers. Without NORM the kernel can leave each output's rms factor, rsqrt(mean square + norm_eps), for
// the message gates
template <bool NORM>
__global__ __launch_bounds__(AR_MIX_THREADS)
void attn_res_mix_kernel
(
    const float* __restrict__ x,            // (rows, slots, dim)
    const float* __restrict__ q0,           // (n_q0, dim)
    const float* __restrict__ q1,           // second set: (n_q1, dim)
    const float* __restrict__ nw,           // NORM: (n_w, dim)
    void* __restrict__ out0,                // (n_q0, rows, dim): half with NORM, else float
    void* __restrict__ out1,                // second set: (n_q1, rows, dim), float
    float* __restrict__ rms0,               // (n_q0, rows) or null
    float* __restrict__ rms1,               // second set: (n_q1, rows) or null
    const AttnResMixSrc src0,
    const AttnResMixSrc src1,
    const int rows,
    const int slots,
    const int dim,
    const int n_q0,
    const int n_w,
    const float mix_eps,
    const float norm_eps
)
{
    // One row of warp sums per reduced value: the sources' sums of squares, then their dot products
    static_assert(AR_MIX_THREADS / 32 >= AR_MAX_SRC, "a warp per source finishes the block sums");
    __shared__ float sh[2 * AR_MAX_SRC][AR_MIX_THREADS / 32];
    __shared__ float cs[AR_MAX_SRC];
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = AR_MIX_THREADS / 32;
    const int row = blockIdx.x;
    const bool second = (int) blockIdx.y >= n_q0;
    const int r = second ? (int) blockIdx.y - n_q0 : (int) blockIdx.y;
    const int n = second ? src1.n : src0.n;
    const float* xr = x + (size_t) row * slots * dim;
    const float* qr = (second ? q1 : q0) + (size_t) r * dim;

    const float* xs[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int jj = j < n ? j : 0;
        xs[j] = xr + (size_t) (second ? src1.slot[jj] : src0.slot[jj]) * dim;
    }

    // Sum of squares of every source and its dot product with the query
    float ss[AR_MAX_SRC];
    float dq[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        ss[j] = 0.0f;
        dq[j] = 0.0f;
    }
    for (int d = t; d < dim; d += AR_MIX_THREADS)
    {
        const float qv = qr[d];
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            if (j < n)
            {
                const float v = xs[j][d];
                ss[j] = fmaf(v, v, ss[j]);
                dq[j] = fmaf(v, qv, dq[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        if (j < n)
        {
            AR_WARP_PUT(ss[j], sh[j])
            AR_WARP_PUT(dq[j], sh[AR_MAX_SRC + j])
        }
    }
    __syncthreads();
    // Warp j finishes the two sums of source j
    if (warp < n)
    {
        float a = lane < warps ? sh[warp][lane] : 0.0f;
        float b = lane < warps ? sh[AR_MAX_SRC + warp][lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o /= 2)
        {
            a += __shfl_xor_sync(0xffffffff, a, o);
            b += __shfl_xor_sync(0xffffffff, b, o);
        }
        if (lane == 0)
        {
            sh[warp][0] = a;
            sh[AR_MAX_SRC + warp][0] = b;
        }
    }
    __syncthreads();

    // Softmax over the normed sources, by one warp for the block; c folds each source's rms factor into its
    // weight
    if (warp == 0)
    {
        float c[AR_MAX_SRC];
        const float sm_scale = rsqrtf((float) dim);
        float top = -INFINITY;
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            ss[j] = j < n ? rsqrtf(sh[j][0] / (float) dim + mix_eps) : 0.0f;
            c[j] = j < n ? sh[AR_MAX_SRC + j][0] * ss[j] * sm_scale : -INFINITY;
            top = fmaxf(top, c[j]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            c[j] = j < n ? __expf(c[j] - top) : 0.0f;
            sum += c[j];
        }
        if (lane == 0)
        {
            #pragma unroll
            for (int j = 0; j < AR_MAX_SRC; ++j)
                cs[j] = j < n ? c[j] / sum * ss[j] : 0.0f;
        }
    }
    __syncthreads();
    float c[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j) c[j] = cs[j];

    // The mix at channel d
    #define AR_MIXED(mv, d)                                                                         \
    {                                                                                               \
        mv = 0.0f;                                                                                  \
        for (int j = 0; j < AR_MAX_SRC; ++j)                                                        \
            if (j < n) mv = fmaf(c[j], xs[j][d], mv);                                               \
    }

    const size_t o_base = ((size_t) r * rows + row) * dim;
    if constexpr (NORM)
    {
        half* o = (half*) out0 + o_base;
        const float* w = nw + (size_t) (r < n_w ? r : n_w - 1) * dim;
        if (dim <= AR_MIX_PER * AR_MIX_THREADS)
        {
            // A thread's channels of the mixed row stay in registers between the sum of squares and the write
            float mvs[AR_MIX_PER];
            float f = 0.0f;
            #pragma unroll
            for (int i = 0; i < AR_MIX_PER; ++i)
            {
                const int d = t + i * AR_MIX_THREADS;
                mvs[i] = 0.0f;
                if (d < dim)
                {
                    AR_MIXED(mvs[i], d)
                    f = fmaf(mvs[i], mvs[i], f);
                }
            }
            f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
            #pragma unroll
            for (int i = 0; i < AR_MIX_PER; ++i)
            {
                const int d = t + i * AR_MIX_THREADS;
                if (d < dim) o[d] = __float2half_rn(mvs[i] * f * w[d]);
            }
        }
        else
        {
            float f = 0.0f;
            for (int d = t; d < dim; d += AR_MIX_THREADS)
            {
                float mv;
                AR_MIXED(mv, d)
                f = fmaf(mv, mv, f);
            }
            f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
            for (int d = t; d < dim; d += AR_MIX_THREADS)
            {
                float mv;
                AR_MIXED(mv, d)
                o[d] = __float2half_rn(mv * f * w[d]);
            }
        }
    }
    else
    {
        float* o = (float*) (second ? out1 : out0) + o_base;
        float* rms = second ? rms1 : rms0;
        float f = 0.0f;
        for (int d = t; d < dim; d += AR_MIX_THREADS)
        {
            float mv;
            AR_MIXED(mv, d)
            o[d] = mv;
            f = fmaf(mv, mv, f);
        }
        if (rms)
        {
            f = ar_block_sum(f, sh[0]);
            if (t == 0) rms[(size_t) r * rows + row] = rsqrtf(f / (float) dim + norm_eps);
        }
    }
    #undef AR_MIXED
}

// Decode form of the mix: one block per (row, source set) whose threads hold four channels of every source in
// registers, so that the stack is read once for all the set's queries, every load is in flight at once (a decode
// step's few blocks are latency-bound) and the mix and its norm run from registers. All the block's sums (every
// source's sum of squares and its dot product with every query) take one reduction, the mixed rows' sums of
// squares a second; each value's per-warp sums are added by one warp. MS / MQ bound the sources and queries, so
// that the common shapes (up to 4 sources, one query) carry no dead work. Same arithmetic as attn_res_mix_kernel up
// to the order of the fp32 sums. dim % 4 == 0, dim <= 4 * AR_MIX4_MAX_THREADS, 16-byte aligned x and queries,
// 8-byte aligned fp16 outputs. (The bound keeps every source's channels in registers without spills.)
#define AR_MIX4_MAX_THREADS 768

template <bool NORM, int MS, int MQ>
__global__ __launch_bounds__(AR_MIX4_MAX_THREADS)
void attn_res_mix4_kernel
(
    const float* __restrict__ x,            // (rows, slots, dim)
    const float* __restrict__ q0,           // (n_q0, dim)
    const float* __restrict__ q1,           // second set: (n_q1, dim)
    const float* __restrict__ nw,           // NORM: (n_w, dim)
    void* __restrict__ out0,                // (n_q0, rows, dim): half with NORM, else float
    void* __restrict__ out1,                // second set: (n_q1, rows, dim), float
    float* __restrict__ rms0,               // (n_q0, rows) or null
    float* __restrict__ rms1,               // second set: (n_q1, rows) or null
    const AttnResMixSrc src0,
    const AttnResMixSrc src1,
    const int rows,
    const int slots,
    const int dim,
    const int n_q0,
    const int n_q1,
    const int n_w,
    const float mix_eps,
    const float norm_eps
)
{
    static_assert(MS <= AR_MAX_SRC && MQ <= AR_MAX_Q, "attn_res_mix4_kernel: source / query bounds");
    constexpr int VALS = MS * (1 + MQ);     // reduced values: sums of squares, then dot products per query
    __shared__ float sh[VALS][AR_MIX4_MAX_THREADS / 32];
    __shared__ float red[VALS];
    __shared__ float cs[MQ][MS];
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = blockDim.x / 32;
    const int row = blockIdx.x;
    const bool second = blockIdx.y > 0;
    const int n = second ? src1.n : src0.n;
    const int nq = second ? n_q1 : n_q0;
    const float* qs = second ? q1 : q0;
    const int dim4 = dim / 4;
    const bool on = t < dim4;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Four channels of every source, the queries and (NORM) the norm weights
    const float4* xr = (const float4*) (x + (size_t) row * slots * dim);
    float4 xv[MS];
    #pragma unroll
    for (int j = 0; j < MS; ++j)
    {
        const int slot = second ? src1.slot[j] : src0.slot[j];
        xv[j] = on && j < n ? xr[(size_t) slot * dim4 + t] : zero4;
    }
    float4 qv[MQ];
    #pragma unroll
    for (int i = 0; i < MQ; ++i)
        qv[i] = on && i < nq ? ((const float4*) qs)[(size_t) i * dim4 + t] : zero4;
    [[maybe_unused]] float4 wv[NORM ? MQ : 1];
    if constexpr (NORM)
    {
        #pragma unroll
        for (int i = 0; i < MQ; ++i)
            wv[i] = on && i < nq ? ((const float4*) nw)[(size_t) (i < n_w ? i : n_w - 1) * dim4 + t] : zero4;
    }

    #define AR_DOT4(a, b) fmaf((a).w, (b).w, fmaf((a).z, (b).z, fmaf((a).y, (b).y, (a).x * (b).x)))

    // Value v: v < MS the sum of squares of source v, else the dot product of source v % MS with query v / MS - 1
    #pragma unroll
    for (int j = 0; j < MS; ++j)
    {
        if (j < n)
        {
            AR_WARP_PUT(AR_DOT4(xv[j], xv[j]), sh[j])
            #pragma unroll
            for (int i = 0; i < MQ; ++i)
                if (i < nq) AR_WARP_PUT(AR_DOT4(xv[j], qv[i]), sh[(1 + i) * MS + j])
        }
    }
    __syncthreads();
    for (int v = warp; v < VALS; v += warps)
    {
        const int j = v % MS, i = v / MS - 1;
        if (j < n && i < nq)
        {
            float a = lane < warps ? sh[v][lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0) red[v] = a;
        }
    }
    __syncthreads();

    // Softmax over the normed sources, one thread per query; cs folds each source's rms factor into its weight
    if (t < nq)
    {
        const float sm_scale = rsqrtf((float) dim);
        float r[MS], c[MS];
        float top = -INFINITY;
        #pragma unroll
        for (int j = 0; j < MS; ++j)
        {
            r[j] = j < n ? rsqrtf(red[j] / (float) dim + mix_eps) : 0.0f;
            c[j] = j < n ? red[(1 + t) * MS + j] * r[j] * sm_scale : -INFINITY;
            top = fmaxf(top, c[j]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < MS; ++j)
        {
            c[j] = j < n ? __expf(c[j] - top) : 0.0f;
            sum += c[j];
        }
        #pragma unroll
        for (int j = 0; j < MS; ++j)
            cs[t][j] = j < n ? c[j] / sum * r[j] : 0.0f;
    }
    __syncthreads();

    // The mixes and their sums of squares
    float4 mv[MQ];
    #pragma unroll
    for (int i = 0; i < MQ; ++i)
    {
        mv[i] = zero4;
        if (i < nq)
        {
            #pragma unroll
            for (int j = 0; j < MS; ++j)
            {
                if (j < n)
                {
                    const float c = cs[i][j];
                    mv[i].x = fmaf(c, xv[j].x, mv[i].x);
                    mv[i].y = fmaf(c, xv[j].y, mv[i].y);
                    mv[i].z = fmaf(c, xv[j].z, mv[i].z);
                    mv[i].w = fmaf(c, xv[j].w, mv[i].w);
                }
            }
        }
    }
    float* rms = second ? rms1 : rms0;
    float f[MQ];
    if (NORM || rms)
    {
        #pragma unroll
        for (int i = 0; i < MQ; ++i)
            if (i < nq) AR_WARP_PUT(AR_DOT4(mv[i], mv[i]), sh[i])
        __syncthreads();
        if (warp < nq)
        {
            float a = lane < warps ? sh[warp][lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0) red[warp] = rsqrtf(a / (float) dim + norm_eps);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < MQ; ++i) f[i] = i < nq ? red[i] : 0.0f;
    }
    #undef AR_DOT4

    #pragma unroll
    for (int i = 0; i < MQ; ++i)
    {
        if (i >= nq) continue;
        const size_t o4 = ((size_t) i * rows + row) * dim4 + t;
        if constexpr (NORM)
        {
            if (!on) continue;
            half2 h[2];
            h[0] = __floats2half2_rn(mv[i].x * f[i] * wv[i].x, mv[i].y * f[i] * wv[i].y);
            h[1] = __floats2half2_rn(mv[i].z * f[i] * wv[i].z, mv[i].w * f[i] * wv[i].w);
            ((uint2*) out0)[o4] = *reinterpret_cast<uint2*>(h);
        }
        else
        {
            if (on) ((float4*) (second ? out1 : out0))[o4] = mv[i];
            if (rms && t == 0) rms[(size_t) i * rows + row] = f[i];
        }
    }
}

// Whether the decode form takes a mix of this width and these pointers
static bool attn_res_mix4_ok(int dim, std::initializer_list<const void*> p16, std::initializer_list<const void*> p8)
{
    if (dim % 4 || dim / 4 > AR_MIX4_MAX_THREADS) return false;
    for (const void* p : p16) if (((uintptr_t) p) % 16) return false;
    for (const void* p : p8) if (((uintptr_t) p) % 8) return false;
    return true;
}

// Launch with the smallest source / query bounds that hold both sets
template <bool NORM>
static void attn_res_mix4_launch
(
    dim3 grid, int dim, int max_src, int max_q, cudaStream_t stream,
    const float* x, const float* q0, const float* q1, const float* nw, void* out0, void* out1, float* rms0, float* rms1,
    const AttnResMixSrc& src0, const AttnResMixSrc& src1, int rows, int slots, int n_q0, int n_q1, int n_w,
    float mix_eps, float norm_eps
)
{
    const int threads = CEIL_DIVIDE(dim / 4, 32) * 32;
    #define MIX4(MS, MQ) attn_res_mix4_kernel<NORM, MS, MQ><<<grid, threads, 0, stream>>> \
        (x, q0, q1, nw, out0, out1, rms0, rms1, src0, src1, rows, slots, dim, n_q0, n_q1, n_w, mix_eps, norm_eps)
    if (max_src <= 4) { if (max_q == 1) MIX4(4, 1); else MIX4(4, AR_MAX_Q); }
    else              { if (max_q == 1) MIX4(AR_MAX_SRC, 1); else MIX4(AR_MAX_SRC, AR_MAX_Q); }
    #undef MIX4
}

static AttnResMixSrc attn_res_mix_src(const std::vector<int>& src_slots, int slots)
{
    TORCH_CHECK(!src_slots.empty() && src_slots.size() <= AR_MAX_SRC, "attn_res_mix: 1 to 8 source slots");
    AttnResMixSrc src;
    src.n = (int) src_slots.size();
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int slot = src_slots[j < src.n ? j : 0];
        TORCH_CHECK(slot >= 0 && slot < slots, "attn_res_mix: source slot out of range");
        src.slot[j] = slot;
    }
    return src;
}

// Shapes of one set of outputs: queries (n, dim), out (n, rows, dim)
static int attn_res_mix_set(const at::Tensor& x, const at::Tensor& queries, const at::Tensor& out, int64_t rows)
{
    const int dim = (int) x.size(-1);
    TORCH_CHECK_DTYPE(queries, kFloat);
    TORCH_CHECK(queries.is_contiguous() && out.is_contiguous(), "attn_res_mix: queries and out must be contiguous");
    const int n_q = (int) queries.size(0);
    TORCH_CHECK(queries.dim() == 2 && queries.size(1) == dim && n_q >= 1 && n_q <= AR_MAX_Q, "attn_res_mix: queries must be (1..4, dim)");
    TORCH_CHECK(out.numel() == rows * n_q * dim, "attn_res_mix: out must be (queries, rows, dim)");
    return n_q;
}

void attn_res_mix
(
    const at::Tensor& x,
    const std::vector<int>& src_slots,
    const at::Tensor& queries,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float mix_eps,
    float norm_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    const int n_q = attn_res_mix_set(x, queries, out, rows);
    const AttnResMixSrc src = attn_res_mix_src(src_slots, slots);
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == n_q),
                    "attn_res_mix: norm_w must be (1 or queries, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows) return;

    const float* nw = (const float*) OPTPTR(norm_w);
    if (attn_res_dec_enabled() &&
        attn_res_mix4_ok(dim, { x.data_ptr(), queries.data_ptr(), nw, n_w ? nullptr : out.data_ptr() }, { out.data_ptr() }))
    {
        #define MIX_ARGS dim3((unsigned) rows, 1), dim, src.n, n_q, stream, (const float*) x.data_ptr(), \
                         (const float*) queries.data_ptr(), nullptr, nw, (void*) out.data_ptr(), nullptr, nullptr, nullptr, \
                         src, src, (int) rows, slots, n_q, 0, n_w, mix_eps, norm_eps
        if (n_w) attn_res_mix4_launch<true>(MIX_ARGS);
        else     attn_res_mix4_launch<false>(MIX_ARGS);
        #undef MIX_ARGS
        cuda_check(cudaPeekAtLastError());
        return;
    }
    #define MIX_ARGS (const float*) x.data_ptr(), (const float*) queries.data_ptr(), nullptr, nw, \
                     (void*) out.data_ptr(), nullptr, nullptr, nullptr, src, src, (int) rows, slots, dim, n_q, n_w, \
                     mix_eps, norm_eps
    const dim3 grid((unsigned) rows, n_q);
    if (n_w) attn_res_mix_kernel<true><<<grid, AR_MIX_THREADS, 0, stream>>>(MIX_ARGS);
    else     attn_res_mix_kernel<false><<<grid, AR_MIX_THREADS, 0, stream>>>(MIX_ARGS);
    #undef MIX_ARGS
    cuda_check(cudaPeekAtLastError());
}

void attn_res_mix2
(
    const at::Tensor& x,
    const std::vector<int>& src_slots0,
    const at::Tensor& queries0,
    at::Tensor& out0,
    const std::vector<int>& src_slots1,
    const at::Tensor& queries1,
    at::Tensor& out1,
    float mix_eps,
    const c10::optional<at::Tensor>& rms0,
    const c10::optional<at::Tensor>& rms1,
    float rms_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(out0, kFloat);
    TORCH_CHECK_DTYPE(out1, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    const int n_q0 = attn_res_mix_set(x, queries0, out0, rows);
    const int n_q1 = attn_res_mix_set(x, queries1, out1, rows);
    const AttnResMixSrc src0 = attn_res_mix_src(src_slots0, slots);
    const AttnResMixSrc src1 = attn_res_mix_src(src_slots1, slots);
    TORCH_CHECK(rms0.has_value() == rms1.has_value(), "attn_res_mix: rms factors for both sets or neither");
    if (rms0.has_value())
    {
        TORCH_CHECK_DTYPE(rms0.value(), kFloat);
        TORCH_CHECK_DTYPE(rms1.value(), kFloat);
        TORCH_CHECK(rms0.value().is_contiguous() && rms0.value().numel() == n_q0 * rows &&
                    rms1.value().is_contiguous() && rms1.value().numel() == n_q1 * rows,
                    "attn_res_mix: rms factors must be (queries, rows)");
    }
    if (!rows) return;

    if (attn_res_dec_enabled() &&
        attn_res_mix4_ok(dim, { x.data_ptr(), queries0.data_ptr(), queries1.data_ptr(), out0.data_ptr(), out1.data_ptr() }, {}))
    {
        attn_res_mix4_launch<false>
        (
            dim3((unsigned) rows, 2), dim, std::max(src0.n, src1.n), std::max(n_q0, n_q1), stream,
            (const float*) x.data_ptr(), (const float*) queries0.data_ptr(), (const float*) queries1.data_ptr(), nullptr,
            (void*) out0.data_ptr(), (void*) out1.data_ptr(), (float*) OPTPTR(rms0), (float*) OPTPTR(rms1),
            src0, src1, (int) rows, slots, n_q0, n_q1, 0, mix_eps, rms_eps
        );
        cuda_check(cudaPeekAtLastError());
        return;
    }
    attn_res_mix_kernel<false><<<dim3((unsigned) rows, n_q0 + n_q1), AR_MIX_THREADS, 0, stream>>>
    (
        (const float*) x.data_ptr(), (const float*) queries0.data_ptr(), (const float*) queries1.data_ptr(), nullptr,
        (void*) out0.data_ptr(), (void*) out1.data_ptr(), (float*) OPTPTR(rms0), (float*) OPTPTR(rms1),
        src0, src1, (int) rows, slots, dim, n_q0, 0, mix_eps, rms_eps
    );
    cuda_check(cudaPeekAtLastError());
}


// Message gates in three kernels that read every weight once for all the rows of a step (a few rows per pass, in
// per-thread accumulators) and spread a decode step over the device: the down projection by (gate, rank rows,
// channel range) into partial sums, the blend by (gate, channels), then the norm. The weights are fp32 or fp16
// (the checkpoint's own precision, half the bytes). Every load is coalesced over the lanes of a warp: forget and
// gain are stored (rank, dim) so that neighbouring lanes read neighbouring channels. Deterministic: every sum runs
// in a fixed order, so tensor-parallel ranks that gate their own copies of the stack agree to the bit.

#define ARG_THREADS 256
#define ARG_RB 8                                // rows per pass of the down and blend kernels (RB: 1, 2, 4 or 8)
#define ARG_DK 16                               // rows of D per down block, two per warp
#define ARG_DCOLS 256                           // channels of each half of D per down block
#define ARG_DPAIRS (ARG_DCOLS / 64)             // channel pairs per lane and row of D
#define ARG_SPLIT 4                             // the blend splits the rank over this many thread groups
#define ARG_COLS (ARG_THREADS / ARG_SPLIT)      // channels of the blend per block

int attn_res_gate_splits(int dim)
{
    return CEIL_DIVIDE(dim, ARG_DCOLS);
}

__device__ __forceinline__ float2 arg_ld2(const float* p) { return *(const float2*) p; }
__device__ __forceinline__ float2 arg_ld2(const half* p) { return __half22float2(*(const half2*) p); }
__device__ __forceinline__ float arg_ld(const float* p) { return *p; }
__device__ __forceinline__ float arg_ld(const half* p) { return __half2float(*p); }

// Partial d = D cat(rms(a) a, rms(m) m) over one range of ARG_DCOLS channels of a and of m. One block per (gate,
// ARG_DK rows of D, channel range); the rows of a and m, scaled by their rms factors, are staged in shared memory
// and every warp takes two rows of D, loaded ahead of the staging. dim even
template <typename TW, int RB>
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_down_kernel
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const TW* __restrict__ down,            // (gates, rank, 2 * dim)
    const float* __restrict__ rms_a,        // (n_a, rows)
    const float* __restrict__ rms_m,        // (gates, rows)
    float* __restrict__ dpart,              // (gates, splits, rows, rank)
    const int rows,
    const int dim,
    const int rank,
    const int n_a
)
{
    __shared__ __align__(16) float sx[2][RB][ARG_DCOLS];
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;
    const int g = blockIdx.x;
    const int s = blockIdx.z, splits = gridDim.z;
    const int c0 = s * ARG_DCOLS;
    const int nc = min(ARG_DCOLS, dim - c0);
    const int ga = g < n_a ? g : n_a - 1;

    // Two rows of D per warp, both halves, ahead of the staging
    float2 wa[2][ARG_DPAIRS], wm[2][ARG_DPAIRS];
    int ks[2];
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk)
    {
        ks[kk] = blockIdx.y * ARG_DK + warp * 2 + kk;
        const TW* dk = down + ((size_t) g * rank + min(ks[kk], rank - 1)) * 2 * dim + c0;
        #pragma unroll
        for (int p = 0; p < ARG_DPAIRS; ++p)
        {
            const int c = p * 64 + lane * 2;
            const bool ok = ks[kk] < rank && c < nc;
            wa[kk][p] = ok ? arg_ld2(dk + c) : make_float2(0.0f, 0.0f);
            wm[kk][p] = ok ? arg_ld2(dk + dim + c) : make_float2(0.0f, 0.0f);
        }
    }

    for (int r0 = 0; r0 < rows; r0 += RB)
    {
        const int nr = min(RB, rows - r0);
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < RB * ARG_DCOLS / ARG_THREADS; ++u)
        {
            const int i = u * ARG_THREADS + t;
            const int r = i / ARG_DCOLS, c = i % ARG_DCOLS;
            float va = 0.0f, vm = 0.0f;
            if (r < nr && c < nc)
            {
                const int row = r0 + r;
                va = a[((size_t) ga * rows + row) * dim + c0 + c] * rms_a[(size_t) ga * rows + row];
                vm = m[((size_t) g * rows + row) * dim + c0 + c] * rms_m[(size_t) g * rows + row];
            }
            sx[0][r][c] = va;
            sx[1][r][c] = vm;
        }
        __syncthreads();

        float acc[2][RB];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                float v = 0.0f;
                #pragma unroll
                for (int p = 0; p < ARG_DPAIRS; ++p)
                {
                    const int c = p * 64 + lane * 2;
                    const float2 xa = *(const float2*) &sx[0][r][c];
                    const float2 xm = *(const float2*) &sx[1][r][c];
                    v = fmaf(wa[kk][p].x, xa.x, v);
                    v = fmaf(wa[kk][p].y, xa.y, v);
                    v = fmaf(wm[kk][p].x, xm.x, v);
                    v = fmaf(wm[kk][p].y, xm.y, v);
                }
                acc[kk][r] = v;
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                float v = acc[kk][r];
                #pragma unroll
                for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffff, v, o);
                if (lane == 0 && r < nr && ks[kk] < rank)
                    dpart[(((size_t) g * splits + s) * rows + r0 + r) * rank + ks[kk]] = v;
            }
        }
    }
}

// out = (1 - tanh(F d)) * a + tanh(G d) * m, d the sum of the down kernel's partials. One block per (gate,
// ARG_COLS channels); each channel's products are split over ARG_SPLIT threads, by ranges of the rank
template <typename TW, int RB>
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_blend_kernel
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const float* __restrict__ dpart,        // (gates, splits, rows, rank)
    const TW* __restrict__ forget,          // (gates, rank, dim)
    const TW* __restrict__ gain,            // (gates, rank, dim)
    float* __restrict__ out,                // (gates, rows, dim)
    const int rows,
    const int dim,
    const int rank,
    const int n_a,
    const int splits
)
{
    __shared__ float part[2][ARG_SPLIT][RB][ARG_COLS];
    extern __shared__ float dv[];           // [RB][rank]
    const int t = threadIdx.x;
    const int col = t % ARG_COLS, range = t / ARG_COLS;
    const int g = blockIdx.x;
    const int d = blockIdx.y * ARG_COLS + col;
    const int per = CEIL_DIVIDE(rank, ARG_SPLIT);
    const int j0 = range * per;
    const int j1 = min(j0 + per, rank);
    const TW* fg = forget + (size_t) g * rank * dim + d;
    const TW* gg = gain + (size_t) g * rank * dim + d;
    const int ga = g < n_a ? g : n_a - 1;

    for (int r0 = 0; r0 < rows; r0 += RB)
    {
        const int nr = min(RB, rows - r0);
        __syncthreads();
        for (int i = t; i < nr * rank; i += ARG_THREADS)
        {
            const int r = i / rank, k = i % rank;
            const float* dp = dpart + ((size_t) g * splits * rows + r0 + r) * rank + k;
            float v = 0.0f;
            #pragma unroll 4
            for (int s = 0; s < splits; ++s) v += dp[(size_t) s * rows * rank];
            dv[r * rank + k] = v;
        }
        __syncthreads();

        float f[RB], gn[RB];
        #pragma unroll
        for (int r = 0; r < RB; ++r) f[r] = gn[r] = 0.0f;
        if (d < dim)
        {
            #pragma unroll 8
            for (int j = j0; j < j1; ++j)
            {
                const float fw = arg_ld(fg + (size_t) j * dim);
                const float gw = arg_ld(gg + (size_t) j * dim);
                #pragma unroll
                for (int r = 0; r < RB; ++r)
                {
                    if (r < nr)
                    {
                        const float dvr = dv[r * rank + j];
                        f[r] = fmaf(fw, dvr, f[r]);
                        gn[r] = fmaf(gw, dvr, gn[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RB; ++r)
        {
            part[0][range][r][col] = f[r];
            part[1][range][r][col] = gn[r];
        }
        __syncthreads();
        if (range == 0 && d < dim)
        {
            for (int r = 0; r < nr; ++r)
            {
                float fs = part[0][0][r][col], gs = part[1][0][r][col];
                #pragma unroll
                for (int i = 1; i < ARG_SPLIT; ++i)
                {
                    fs += part[0][i][r][col];
                    gs += part[1][i][r][col];
                }
                const int row = r0 + r;
                const size_t ia = ((size_t) ga * rows + row) * dim + d;
                const size_t im = ((size_t) g * rows + row) * dim + d;
                out[im] = (1.0f - tanhf(fs)) * a[ia] + tanhf(gs) * m[im];
            }
        }
    }
}

// Weighted RMS norm of the blended rows, fp16 out. One block per (row, gate)
__global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_norm_kernel
(
    const float* __restrict__ x,            // (gates, rows, dim)
    const float* __restrict__ nw,           // (n_w, dim)
    half* __restrict__ out,                 // (gates, rows, dim)
    const int rows,
    const int dim,
    const int n_w,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    const float* xr = x + ((size_t) g * rows + row) * dim;
    float ssn = 0.0f;
    for (int d = t; d < dim; d += AR_THREADS)
        ssn = fmaf(xr[d], xr[d], ssn);
    const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
    const float* w = nw + (size_t) (g < n_w ? g : n_w - 1) * dim;
    half* o = out + ((size_t) g * rows + row) * dim;
    for (int d = t; d < dim; d += AR_THREADS)
        o[d] = __float2half_rn(xr[d] * fn * w[d]);
}

// Last step of the gates for many rows, where the low-rank products run as matrix products ahead of it:
// out = (1 - tanh(f)) * a + tanh(g) * m of one gate, then the optional norm. One block per row; a thread keeps
// its channels of the blended row between the sum of squares and the write
#define ARG_WIDE_ROWS 256       // rows above which attn_res_gate takes this form
#define ARG_FIN_PER 4           // channels per thread: dim <= ARG_FIN_PER * AR_THREADS

template <bool NORM>
__global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_finish_kernel
(
    const float* __restrict__ a,            // (rows, dim), the gate's a
    const float* __restrict__ m,            // (rows, dim), the gate's m
    const float* __restrict__ f,            // (rows, dim), F d
    const float* __restrict__ g,            // (rows, dim), G d
    const float* __restrict__ nw,           // (dim), NORM
    void* __restrict__ out,                 // (rows, dim) fp16 with NORM, else fp32
    const int dim,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = threadIdx.x;
    const size_t base = (size_t) blockIdx.x * dim;
    float v[ARG_FIN_PER];
    float ssn = 0.0f;
    #pragma unroll
    for (int i = 0; i < ARG_FIN_PER; ++i)
    {
        const int d = t + i * AR_THREADS;
        v[i] = 0.0f;
        if (d < dim)
        {
            v[i] = (1.0f - tanhf(f[base + d])) * a[base + d] + tanhf(g[base + d]) * m[base + d];
            ssn = fmaf(v[i], v[i], ssn);
        }
    }
    if constexpr (NORM)
    {
        const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
        half* o = (half*) out + base;
        #pragma unroll
        for (int i = 0; i < ARG_FIN_PER; ++i)
        {
            const int d = t + i * AR_THREADS;
            if (d < dim) o[d] = __float2half_rn(v[i] * fn * nw[d]);
        }
    }
    else
    {
        float* o = (float*) out + base;
        #pragma unroll
        for (int i = 0; i < ARG_FIN_PER; ++i)
        {
            const int d = t + i * AR_THREADS;
            if (d < dim) o[d] = v[i];
        }
    }
}

void attn_res_gate
(
    const at::Tensor& a,
    const at::Tensor& m,
    const at::Tensor& down,
    const at::Tensor& forget,
    const at::Tensor& gain,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float gate_eps,
    float norm_eps,
    const c10::optional<at::Tensor>& dvec_in,
    const c10::optional<at::Tensor>& blend_in,
    const c10::optional<at::Tensor>& rms_a,
    const c10::optional<at::Tensor>& rms_m
)
{
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(m, kFloat);
    const bool w16 = down.dtype() == at::kHalf;
    TORCH_CHECK((w16 || down.dtype() == at::kFloat) && forget.dtype() == down.dtype() && gain.dtype() == down.dtype(),
                "attn_res_gate: down, forget and gain must all be fp32 or all fp16");
    TORCH_CHECK(a.dim() == 3 && m.dim() == 3 && down.dim() == 3 && forget.dim() == 3 && gain.dim() == 3,
                "attn_res_gate: a, m (n, rows, dim), down (gates, rank, 2 dim), forget, gain (gates, rank, dim)");
    TORCH_CHECK(a.is_contiguous() && m.is_contiguous() && down.is_contiguous() && forget.is_contiguous() &&
                gain.is_contiguous() && out.is_contiguous(), "attn_res_gate: tensors must be contiguous");
    const int gates = (int) m.size(0);
    const int rows = (int) m.size(1);
    const int dim = (int) m.size(2);
    const int rank = (int) down.size(1);
    const int n_a = (int) a.size(0);
    TORCH_CHECK((n_a == 1 || n_a == gates) && a.size(1) == rows && a.size(2) == dim, "attn_res_gate: a must be (1 or gates, rows, dim)");
    TORCH_CHECK(down.size(0) == gates && down.size(2) == 2 * dim && forget.sizes() == gain.sizes() &&
                forget.size(0) == gates && forget.size(1) == rank && forget.size(2) == dim, "attn_res_gate: weight shapes");
    TORCH_CHECK(rank >= 1 && rank <= 1024, "attn_res_gate: rank");
    TORCH_CHECK(out.numel() == (int64_t) gates * rows * dim, "attn_res_gate: out must be (gates, rows, dim)");
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == gates),
                    "attn_res_gate: norm_w must be (1 or gates, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows || !gates) return;

    // Rms factors of a and m where the mix did not leave them
    TORCH_CHECK(rms_a.has_value() == rms_m.has_value(), "attn_res_gate: rms factors for both a and m or neither");
    at::Tensor ra, rm;
    if (rms_a.has_value())
    {
        TORCH_CHECK_DTYPE(rms_a.value(), kFloat);
        TORCH_CHECK_DTYPE(rms_m.value(), kFloat);
        TORCH_CHECK(rms_a.value().is_contiguous() && rms_a.value().numel() == (int64_t) n_a * rows &&
                    rms_m.value().is_contiguous() && rms_m.value().numel() == (int64_t) gates * rows,
                    "attn_res_gate: rms factors must be (n, rows)");
        ra = rms_a.value().view({n_a, rows});
        rm = rms_m.value().view({gates, rows});
    }
    else
    {
        ra = a.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
        rm = m.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
    }

    // Many rows: the low-rank products as matrix products, one gate at a time through two (rows, dim) buffers
    if (rows > ARG_WIDE_ROWS && dim <= ARG_FIN_PER * AR_THREADS)
    {
        at::Tensor a3 = a, m3 = m;
        at::Tensor down32 = down.to(at::kFloat), forget32 = forget.to(at::kFloat), gain32 = gain.to(at::kFloat);
        at::Tensor fbuf = at::empty({rows, dim}, a.options());
        at::Tensor gbuf = at::empty({rows, dim}, a.options());
        for (int g = 0; g < gates; ++g)
        {
            const int ga = g < n_a ? g : n_a - 1;
            at::Tensor ag = a3.select(0, ga), mg = m3.select(0, g), dg = down32.select(0, g);
            at::Tensor d = at::mm(ag, dg.narrow(1, 0, dim).t()).mul(ra.select(0, ga).unsqueeze(1));
            d.addcmul_(at::mm(mg, dg.narrow(1, dim, dim).t()), rm.select(0, g).unsqueeze(1));
            at::mm_out(fbuf, d, forget32.select(0, g));
            at::mm_out(gbuf, d, gain32.select(0, g));
            const float* nw = n_w ? (const float*) norm_w.value().data_ptr() + (size_t) (g < n_w ? g : n_w - 1) * dim : nullptr;
            const size_t og = (size_t) g * rows * dim;
            #define FINISH_ARGS                                                                         \
                (const float*) ag.data_ptr(), (const float*) mg.data_ptr(), (const float*) fbuf.data_ptr(),     \
                (const float*) gbuf.data_ptr(), nw
            if (n_w)
                attn_res_gate_finish_kernel<true><<<(unsigned) rows, AR_THREADS, 0, stream>>>
                    (FINISH_ARGS, (void*) ((half*) out.data_ptr() + og), dim, norm_eps);
            else
                attn_res_gate_finish_kernel<false><<<(unsigned) rows, AR_THREADS, 0, stream>>>
                    (FINISH_ARGS, (void*) ((float*) out.data_ptr() + og), dim, norm_eps);
            #undef FINISH_ARGS
        }
        cuda_check(cudaPeekAtLastError());
        return;
    }

    // Scratch for the partial low-rank vectors and, ahead of the norm, the blended rows
    TORCH_CHECK(dim % 2 == 0, "attn_res_gate: even dim");
    const int splits = attn_res_gate_splits(dim);
    at::Tensor dpart = dvec_in.has_value() ? dvec_in.value() : at::empty({gates, splits, rows, rank}, a.options());
    at::Tensor blend = !n_w ? out : blend_in.has_value() ? blend_in.value() : at::empty({gates, rows, dim}, a.options());
    TORCH_CHECK(dpart.dtype() == at::kFloat && dpart.is_contiguous() && dpart.numel() >= (int64_t) gates * splits * rows * rank &&
                blend.is_contiguous() && blend.numel() >= (int64_t) gates * rows * dim && (!n_w || blend.dtype() == at::kFloat),
                "attn_res_gate: scratch must be contiguous fp32 (gates, splits, rows, rank) and (gates, rows, dim)");

    #define GATE_LAUNCH(TW, RB)                                                                         \
    {                                                                                                   \
        attn_res_gate_down_kernel<TW, RB><<<dim3(gates, CEIL_DIVIDE(rank, ARG_DK), splits), ARG_THREADS, 0, stream>>>  \
        (                                                                                               \
            (const float*) a.data_ptr(), (const float*) m.data_ptr(), (const TW*) down.data_ptr(),     \
            (const float*) ra.data_ptr(), (const float*) rm.data_ptr(),                                \
            (float*) dpart.data_ptr(), rows, dim, rank, n_a                                             \
        );                                                                                              \
        attn_res_gate_blend_kernel<TW, RB><<<dim3(gates, CEIL_DIVIDE(dim, ARG_COLS)), ARG_THREADS,      \
                                             sizeof(float) * RB * rank, stream>>>                       \
        (                                                                                               \
            (const float*) a.data_ptr(), (const float*) m.data_ptr(), (const float*) dpart.data_ptr(), \
            (const TW*) forget.data_ptr(), (const TW*) gain.data_ptr(), (float*) blend.data_ptr(),     \
            rows, dim, rank, n_a, splits                                                                \
        );                                                                                              \
    }
    #define GATE_LAUNCH_RB(TW)                                                                          \
    {                                                                                                   \
        if (rows <= 1)      GATE_LAUNCH(TW, 1)                                                          \
        else if (rows <= 2) GATE_LAUNCH(TW, 2)                                                          \
        else if (rows <= 4) GATE_LAUNCH(TW, 4)                                                          \
        else                GATE_LAUNCH(TW, ARG_RB)                                                     \
    }
    if (w16) GATE_LAUNCH_RB(half)
    else     GATE_LAUNCH_RB(float)
    #undef GATE_LAUNCH_RB
    #undef GATE_LAUNCH
    if (n_w)
        attn_res_gate_norm_kernel<<<dim3(rows, gates), AR_THREADS, 0, stream>>>
        (
            (const float*) blend.data_ptr(), (const float*) OPTPTR(norm_w), (half*) out.data_ptr(),
            rows, dim, n_w, norm_eps
        );
    cuda_check(cudaPeekAtLastError());
}

// stack[row, 0] += y, or the running state moved to push_slot and restarted from y
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_apply_kernel
(
    const float* __restrict__ y,            // (rows, dim)
    float* __restrict__ stack,              // (rows, slots, dim)
    const int slots,
    const int dim,
    const int push_slot
)
{
    const int d = blockIdx.x * ARG_THREADS + threadIdx.x;
    if (d >= dim) return;
    const int row = blockIdx.y;
    float* sr = stack + (size_t) row * slots * dim;
    const float v = y[(size_t) row * dim + d];
    if (push_slot >= 0)
    {
        sr[(size_t) push_slot * dim + d] = sr[d];
        sr[d] = v;
    }
    else
        sr[d] += v;
}

void attn_res_apply
(
    const at::Tensor& y,
    at::Tensor& stack,
    int push_slot
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(y, kFloat);
    TORCH_CHECK_DTYPE(stack, kFloat);
    TORCH_CHECK(y.dim() >= 1 && stack.dim() >= 2 && y.is_contiguous() && stack.is_contiguous(),
                "attn_res_apply: y (rows.., dim) and stack (rows.., slots, dim) must be contiguous");
    const int dim = (int) y.size(-1);
    const int slots = (int) stack.size(-2);
    const int64_t rows = dim ? y.numel() / dim : 0;
    TORCH_CHECK(stack.size(-1) == dim && stack.numel() == rows * slots * dim, "attn_res_apply: stack must be (rows.., slots, dim)");
    TORCH_CHECK(push_slot < slots && push_slot != 0, "attn_res_apply: push slot out of range");
    if (!rows) return;

    attn_res_apply_kernel<<<dim3(CEIL_DIVIDE(dim, ARG_THREADS), (unsigned) rows), ARG_THREADS, 0, stream>>>
    (
        (const float*) y.data_ptr(), (float*) stack.data_ptr(), slots, dim, push_slot
    );
    cuda_check(cudaPeekAtLastError());
}

__device__ __forceinline__ float hc_get(const half v) { return __half2float(v); }
__device__ __forceinline__ float hc_get(const float v) { return v; }

// One block per (row, head) vector
template <typename TX, bool BANK>
__global__ __launch_bounds__(HC_THREADS)
void head_clip_kernel
(
    const TX* __restrict__ x,               // (rows, heads, dim)
    const float* __restrict__ scale,        // (heads, dim) or null
    const int64_t* __restrict__ positions,  // (rows) or null
    const float* __restrict__ bank,         // BANK: (dim, extent)
    half* __restrict__ out,                 // (rows, heads, dim), or (rows, heads, extent) with BANK
    const int heads,
    const int dim,
    const int extent,
    const float threshold,
    const float log_alpha,
    const float log_floor
)
{
    __shared__ float sh[HC_THREADS / 32];
    __shared__ float st[BANK ? HC_MAX_DIM : 1];
    const int t = threadIdx.x;
    const int vec = blockIdx.x;
    const int row = vec / heads, head = vec % heads;
    const TX* xv = x + (size_t) vec * dim;
    const float* sv = scale ? scale + (size_t) head * dim : nullptr;

    float ss = 0.0f;
    for (int d = t; d < dim; d += HC_THREADS)
    {
        float v = hc_get(xv[d]) * (sv ? sv[d] : 1.0f);
        ss = fmaf(v, v, ss);
    }
    const float norm = sqrtf(ar_block_sum(ss, sh));
    float f = fminf(threshold / (norm + 1e-6f), 1.0f);
    if (positions)
        f *= 1.0f + log_alpha * logf(fmaxf((float) (positions[row] + 1) / log_floor, 1.0f));

    if constexpr (BANK)
    {
        for (int d = t; d < dim; d += HC_THREADS)
            st[d] = hc_get(xv[d]) * (sv ? sv[d] : 1.0f) * f;
        __syncthreads();
        half* o = out + (size_t) vec * extent;
        for (int e = t; e < extent; e += HC_THREADS)
        {
            float acc = 0.0f;
            for (int d = 0; d < dim; ++d) acc = fmaf(st[d], bank[(size_t) d * extent + e], acc);
            o[e] = __float2half_rn(acc);
        }
    }
    else
    {
        half* o = out + (size_t) vec * dim;
        for (int d = t; d < dim; d += HC_THREADS)
            o[d] = __float2half_rn(hc_get(xv[d]) * (sv ? sv[d] : 1.0f) * f);
    }
}

void head_clip_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK_DTYPE_OPT(scale, kFloat);
    TORCH_CHECK_DTYPE_OPT(positions, kLong);
    TORCH_CHECK_DTYPE_OPT(bank, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && out.is_contiguous(), "head_clip: x and out must be contiguous");
    const int dim = (int) x.size(-1);
    const int heads = (int) x.size(-2);
    const int64_t vecs = dim ? x.numel() / dim : 0;
    const int64_t rows = heads ? vecs / heads : 0;
    TORCH_CHECK(!scale.has_value() || (scale.value().is_contiguous() && scale.value().numel() == (int64_t) heads * dim),
                "head_clip: scale must be (heads, dim)");
    TORCH_CHECK(!positions.has_value() || (positions.value().is_contiguous() && positions.value().numel() == rows && log_floor > 0.0f),
                "head_clip: positions must be (rows), with a positive log_floor");
    int extent = dim;
    if (bank.has_value())
    {
        const at::Tensor& b = bank.value();
        TORCH_CHECK(b.dim() == 2 && b.size(0) == dim && b.is_contiguous() && dim <= HC_MAX_DIM, "head_clip: bank must be (dim <= 128, extent)");
        extent = (int) b.size(1);
    }
    TORCH_CHECK(out.numel() == vecs * extent, "head_clip: out size");
    if (!vecs) return;

    #define CLIP_ARGS(TX) (const TX*) x.data_ptr(), (const float*) OPTPTR(scale), (const int64_t*) OPTPTR(positions), \
                          (const float*) OPTPTR(bank), (half*) out.data_ptr(), heads, dim, extent, threshold, \
                          log_alpha, log_floor
    // positions is kernel param 2, patched when running in a graph
    #define CLIP_LAUNCH(TX, BANK)                                                                   \
    {                                                                                               \
        head_clip_kernel<TX, BANK><<<(unsigned) vecs, HC_THREADS, 0, stream>>>(CLIP_ARGS(TX));      \
        if (graph)                                                                                  \
        {                                                                                           \
            graph->record_param((void*) &head_clip_kernel<TX, BANK>, GP_head_clip_positions, 2);    \
            graph->record_param((void*) &head_clip_kernel<TX, BANK>, GP_end, 0);                    \
        }                                                                                           \
    }
    const bool fp16 = x.dtype() == at::kHalf;
    if (bank.has_value())
    {
        if (fp16) CLIP_LAUNCH(half, true)
        else      CLIP_LAUNCH(float, true)
    }
    else
    {
        if (fp16) CLIP_LAUNCH(half, false)
        else      CLIP_LAUNCH(float, false)
    }
    #undef CLIP_LAUNCH
    #undef CLIP_ARGS
    cuda_check(cudaPeekAtLastError());
}

void head_clip
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor
)
{
    head_clip_gr(x, scale, positions, bank, out, threshold, log_alpha, log_floor, nullptr);
}

// One block per (row, RP_N_PER_BLOCK output features), RP_PER threads per feature: every load is coalesced over
// the lanes of a warp, and a feature's walk over the row is short
#define RP_THREADS 256
#define RP_PER 128
#define RP_N_PER_BLOCK (RP_THREADS / RP_PER)

template <typename TX>
__global__ __launch_bounds__(RP_THREADS)
void row_proj_kernel
(
    const TX* __restrict__ x,               // (rows, dim)
    const float* __restrict__ w,            // (n, dim)
    const float* __restrict__ bias,         // (n) or null
    float* __restrict__ out,                // (rows, n)
    const int dim,
    const int n
)
{
    __shared__ float sh[RP_N_PER_BLOCK][RP_PER / 32];
    const int f = threadIdx.x / RP_PER, tf = threadIdx.x % RP_PER;
    const int warp = tf / 32, lane = tf % 32, warps = RP_PER / 32;
    const int row = blockIdx.x;
    const int j = blockIdx.y * RP_N_PER_BLOCK + f;
    float acc = 0.0f;
    if (j < n)
    {
        const TX* xr = x + (size_t) row * dim;
        const float* wj = w + (size_t) j * dim;
        #pragma unroll 4
        for (int i = tf; i < dim; i += RP_PER)
            acc = fmaf(wj[i], hc_get(xr[i]), acc);
    }
    AR_WARP_PUT(acc, sh[f])
    __syncthreads();
    if (warp != 0 || j >= n) return;
    acc = lane < warps ? sh[f][lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (lane == 0) out[(size_t) row * n + j] = acc + (bias ? bias[j] : 0.0f);
}

void row_proj_gr
(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(w, kFloat);
    TORCH_CHECK_DTYPE_OPT(bias, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(x.dim() >= 1 && w.dim() == 2 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                "row_proj: x (rows.., dim), w (n, dim) and out (rows.., n) must be contiguous");
    const int dim = (int) x.size(-1);
    const int n = (int) w.size(0);
    const int64_t rows = dim ? x.numel() / dim : 0;
    TORCH_CHECK(w.size(1) == dim && out.numel() == rows * n, "row_proj: shape mismatch");
    TORCH_CHECK(!bias.has_value() || (bias.value().is_contiguous() && bias.value().numel() == n), "row_proj: bias must be (n)");
    if (!rows || !n) return;

    // x is kernel param 0, patched when running in a graph
    #define RP_LAUNCH(TX)                                                                           \
    {                                                                                               \
        row_proj_kernel<TX><<<dim3((unsigned) rows, CEIL_DIVIDE(n, RP_N_PER_BLOCK)), RP_THREADS, 0, stream>>>     \
        (                                                                                           \
            (const TX*) x.data_ptr(), (const float*) w.data_ptr(), (const float*) OPTPTR(bias),     \
            (float*) out.data_ptr(), dim, n                                                         \
        );                                                                                          \
        if (graph)                                                                                  \
        {                                                                                           \
            graph->record_param((void*) &row_proj_kernel<TX>, GP_row_proj_x, 0);                    \
            graph->record_param((void*) &row_proj_kernel<TX>, GP_end, 0);                           \
        }                                                                                           \
    }
    if (x.dtype() == at::kHalf) RP_LAUNCH(half)
    else                        RP_LAUNCH(float)
    #undef RP_LAUNCH
    cuda_check(cudaPeekAtLastError());
}

void row_proj(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias, at::Tensor& out)
{
    row_proj_gr(x, w, bias, out, nullptr);
}
