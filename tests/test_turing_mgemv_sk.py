"""
sm_75 split-k GEMV over the column slices of several matrices (exl3_mgemm's sliced mode, exllamav3_ext/quant/
exl3_gemv_sk_kernel.cuh with SLICED): the attention projection bundle of Inkling-2 (q, k, v, gate 8 bpw and the
relative-state projection riding along), one input or three stacked inputs (the full-attention layers' query, key
and value mixes).

Checked against reconstruct-then-matmul and against the installed extension's per-projection exl3_gemm calls (the
single-matrix split-k GEMV), deterministic repeats. The kernel under test comes from a test build of the worktree's
launcher (tests/turing_kernels_ext/build.py); TK_INSTALLED=1 calls the installed extension's exl3_mgemm instead:

    python -m pytest tests/test_turing_mgemv_sk.py -v
    python tests/test_turing_mgemv_sk.py           (timings from CUDA-graph replays)
"""

import math
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "turing_kernels_ext"))
from exllamav3.ext import exllamav3_ext as ext_old

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
    pytest.skip("sm_75 device required", allow_module_level = True)

INSTALLED = os.environ.get("TK_INSTALLED") == "1"
if not INSTALLED:
    import build as _tk_build
    ext_new = _tk_build.build("tk_mgemv_sk")

DEV = "cuda:0"
HIDDEN = 2304
# q, k, v, gate (main), rel (extra): Inkling-2 Mini attention
WIDTHS = [3072, 1024, 1024, 3072, 384]
INPUT_OF = [0, 1, 2, 0, 0]          # stacked inputs: query mix, key mix, value mix


class Bundle:
    """The device lists of a SlicedMultiLinear (modules/multilinear.py) over random EXL3 tensors"""

    def __init__(self, K, widths, seed, k = HIDDEN, num_main = 4):
        g = torch.Generator(device = "cpu").manual_seed(seed)
        self.K, self.k, self.widths = K, k, widths
        self.trellis = [torch.randint(0, 65536, (k // 16, n // 16, 16 * K), generator = g, dtype = torch.int32).to(torch.int16).to(DEV) for n in widths]
        self.suh = [(torch.randn(k, generator = g) * 0.1).half().to(DEV) for _ in widths]
        self.svh = [(torch.randn(n, generator = g) * 0.1).half().to(DEV) for n in widths]
        self.width = math.gcd(*widths[:num_main])
        tp, sp, tg, off, st, src, sw = [], [], [], [], [], [], []
        for i, (t, s, n) in enumerate(zip(self.trellis, self.svh, widths)):
            for n0 in range(0, n, self.width):
                tp.append(t.data_ptr() + (n0 // 16) * t.shape[-1] * t.element_size())
                sp.append(s.data_ptr() + n0 * s.element_size())
                tg.append(i); off.append(n0); st.append(n); src.append(i); sw.append(min(self.width, n - n0))
        self.targets, self.offsets = tg, off
        self.ptrs_trellis = torch.tensor(tp, dtype = torch.long, device = DEV)
        self.ptrs_svh = torch.tensor(sp, dtype = torch.long, device = DEV)
        self.ptrs_suh = torch.tensor([s.data_ptr() for s in self.suh], dtype = torch.long, device = DEV)
        self.size_n_list = torch.tensor(sw, dtype = torch.int32, device = DEV)
        self.n_stride_list = torch.tensor(st, dtype = torch.int32, device = DEV)
        self.had_src = src
        self.n_div = 0 if min(sw) == self.width else math.gcd(*sw)

    def c_ptrs(self, outs):
        return torch.tensor([outs[t].data_ptr() + n0 * outs[t].element_size() for t, n0 in zip(self.targets, self.offsets)],
                            dtype = torch.long, device = DEV)

    def had_src_list(self, stacked):
        lst = self.had_src + (INPUT_OF[:len(self.widths)] if stacked else [])
        return torch.tensor(lst, dtype = torch.int32, device = DEV)


def run_new(b, A, outs, stacked, dtype = torch.half):
    """A: (inputs, m, k); outs: per-projection (m, n) outputs"""
    m = A.shape[1]
    carrier = torch.empty((len(b.targets), m, b.width), dtype = dtype, device = DEV)
    A_had = torch.empty((len(b.widths), m, b.k), dtype = torch.half, device = DEV)
    args = (A, b.ptrs_trellis, carrier, b.ptrs_suh, A_had, b.ptrs_svh, b.size_n_list, b.c_ptrs(outs),
            b.n_stride_list, b.had_src_list(stacked))
    if INSTALLED:
        ext_old.exl3_mgemm(A, args[1], carrier, args[3], A_had, args[5], None, None, b.K, -1, False, True, -1, -1, 0,
                           1, args[6], args[7], args[8], args[9], len(b.widths), b.n_div)
        return True
    return ext_new.mgemv_sk(*args, len(b.widths), b.K, 2)


def run_old(b, A, outs, stacked):
    for i, n in enumerate(b.widths):
        x = A[INPUT_OF[i] if stacked else 0]
        ext_old.exl3_gemm(x, b.trellis[i], outs[i], b.suh[i], torch.empty_like(x), b.svh[i], -1, False, True, -1)


def reference(b, A, stacked):
    res = []
    for i, n in enumerate(b.widths):
        W = torch.empty((b.k, n), dtype = torch.half, device = DEV)
        ext_old.reconstruct_had_slice(W, b.trellis[i], b.suh[i], b.svh[i], b.K, False, True, 0)
        res.append(A[INPUT_OF[i] if stacked else 0].float() @ W.float())
    return res


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("K", [8, 4])
@pytest.mark.parametrize("m", [1, 2, 7, 8, 12, 16])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("dtype", [torch.half, torch.float])
def test_mgemv_sk(K, m, stacked, dtype):
    if dtype == torch.float and K != 8:
        pytest.skip("fp32 outputs: 8 bpw instance only in the test build")
    b = Bundle(K, WIDTHS, seed = K * 100 + m)
    g = torch.Generator(device = "cpu").manual_seed(m)
    A = torch.randn(3 if stacked else 1, m, HIDDEN, generator = g).half().to(DEV)
    outs = [torch.full((m, n), float("nan"), dtype = dtype, device = DEV) for n in WIDTHS]
    assert run_new(b, A, outs, stacked, dtype)
    outs2 = [torch.empty_like(o) for o in outs]
    run_new(b, A, outs2, stacked, dtype)
    old = [torch.empty((m, n), dtype = dtype, device = DEV) for n in WIDTHS]
    run_old(b, A, old, stacked)
    ref = reference(b, A, stacked)
    for o, o2, od, r in zip(outs, outs2, old, ref):
        assert torch.equal(o, o2), "repeats differ"
        assert not o.isnan().any(), "columns left unwritten"
        assert _rel(o, r) < 2e-3
        assert _rel(o, od) < 2e-3


def test_equal_slices():
    """Bundle without the narrow extra: every slice of the same width"""
    widths = [2048, 1024, 1024]
    b = Bundle(8, widths, seed = 3, k = 4096, num_main = 3)
    A = torch.randn(1, 4, 4096, device = DEV).half()
    outs = [torch.empty((4, n), dtype = torch.half, device = DEV) for n in widths]
    assert run_new(b, A, outs, False)
    ref = reference(b, A, False)
    for o, r in zip(outs, ref):
        assert _rel(o, r) < 2e-3


@pytest.mark.skipif(INSTALLED, reason = "test build only")
@pytest.mark.parametrize("m", [1, 3, 8, 12, 16])
@pytest.mark.parametrize("k,n", [(2304, 3072), (2304, 384), (3072, 2304), (5120, 6144)])
def test_single_matrix_unchanged(m, k, n):
    """The single-matrix kernel after the refactor (8 bpw mul1): bit-identical to the installed one"""
    b = Bundle(8, [n], seed = m + n, k = k, num_main = 1)
    A = torch.randn(m, k, device = DEV).half()
    new = torch.empty((m, n), dtype = torch.half, device = DEV)
    old = torch.empty_like(new)
    ext_new.gemv_sk_single(A, b.trellis[0], new, b.suh[0], torch.empty_like(A), b.svh[0])
    ext_old.exl3_gemm(A, b.trellis[0], old, b.suh[0], torch.empty_like(A), b.svh[0], -1, False, True, -1)
    assert torch.equal(new, old)


def _gtime(fn, iters = 40, reps = 5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(iters): fn()
    gr.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        a, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        gr.replay()
        e.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(e) * 1000 / iters)
    return best


def bench():
    print(f"{torch.cuda.get_device_name()}: q, k, v, gate, rel projections, GPU us per call (CUDA-graph replay)")
    for K in (8, 4):
        b = Bundle(K, WIDTHS, seed = K)
        mb = sum(WIDTHS) * HIDDEN * K / 8 / 1e6
        for m in (1, 4, 8, 16):
            for stacked in (False, True):
                A = torch.randn(3 if stacked else 1, m, HIDDEN, device = DEV).half()
                outs = [torch.empty((m, n), dtype = torch.half, device = DEV) for n in WIDTHS]
                A_had = [torch.empty((m, HIDDEN), dtype = torch.half, device = DEV) for _ in WIDTHS]
                carrier = torch.empty((len(b.targets), m, b.width), dtype = torch.half, device = DEV)
                Ah = torch.empty((len(WIDTHS), m, HIDDEN), dtype = torch.half, device = DEV)
                cp, hs = b.c_ptrs(outs), b.had_src_list(stacked)

                def old():
                    for i in range(len(WIDTHS)):
                        x = A[INPUT_OF[i] if stacked else 0]
                        ext_old.exl3_gemm(x, b.trellis[i], outs[i], b.suh[i], A_had[i], b.svh[i], -1, False, True, -1)

                def new():
                    ext_new.mgemv_sk(A, b.ptrs_trellis, carrier, b.ptrs_suh, Ah, b.ptrs_svh, b.size_n_list, cp,
                                     b.n_stride_list, hs, len(WIDTHS), K, 2)

                t_old, t_new = _gtime(old), _gtime(new)
                print(f"{K} bpw m={m:2d} {'3 inputs' if stacked else '1 input '}: 5 x exl3_gemm {t_old:6.1f} -> sliced {t_new:6.1f} us"
                      f"  ({mb / t_new * 1e3:4.0f} GB/s)")


if __name__ == "__main__":
    bench()
