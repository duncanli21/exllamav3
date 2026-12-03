"""Fixed cost of the split-k GEMV: GPU time of one launch over growing widths (k = 2304, 8 bpw), and the per-kernel
durations (CUPTI) of the o_proj shape"""
import os, sys, torch
sys.path.insert(0, "/wt/tests"); sys.path.insert(0, "/wt/tests/turing_kernels_ext")
import test_turing_mgemv_sk as T
import kprof

for m in (1, 8):
    for n in (128, 256, 512, 1024, 2048, 4096, 8192):
        b = T.Bundle(8, [n], seed = n, num_main = 1) if n >= 256 else None
        if b is None:
            b = T.Bundle(8, [256], seed = n, num_main = 1)
        A = torch.randn(1, m, T.HIDDEN, device = T.DEV).half()
        outs = [torch.empty((m, b.widths[0]), dtype = torch.half, device = T.DEV)]
        carrier = torch.empty((len(b.targets), m, b.width), dtype = torch.half, device = T.DEV)
        Ah = torch.empty((1, m, T.HIDDEN), dtype = torch.half, device = T.DEV)
        cp, hs = b.c_ptrs(outs), b.had_src_list(False)
        f = lambda: T.ext_new.mgemv_sk(A, b.ptrs_trellis, carrier, b.ptrs_suh, Ah, b.ptrs_svh, b.size_n_list, cp, b.n_stride_list, hs, 1, 8, 2)
        t = T._gtime(f)
        mb = T.HIDDEN * b.widths[0] / 1e6
        print(f"m={m} n={b.widths[0]:5d}: {t:6.1f} us  {mb / t * 1e3:5.0f} GB/s")
