"""
GPU time of the Inkling-2 decode kernels on sm_75, per call, measured from CUDA-graph replays (no host launch cost):
the 8 bpw attention projections (EXL3 GEMV) and the attention-residual kernels (mix, mix2, gates).

    python tests/bench_turing_decode_kernels.py [--ext module]    (--ext: a test build of the new kernels)
"""

import argparse
import torch

from exllamav3.ext import exllamav3_ext as ext

DEV = "cuda:0"
DIM = 2304


def gtime(fn, iters = 40, reps = 5):
    """Per-call GPU time in us of fn, from replays of a graph of `iters` calls"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters): fn()
    g.replay()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000 / iters)
    return best


def bench_gemv(K = 8):
    print(f"--- EXL3 GEMV, {K} bpw mul1 (exl3_gemm dispatch)")
    shapes = [("q/gate", 2304, 3072), ("k/v", 2304, 1024), ("rel", 2304, 384), ("o", 3072, 2304)]
    for m in (1, 8):
        tot = 0.0
        for name, k, n in shapes:
            g = torch.Generator(device = "cpu").manual_seed(k + n)
            trellis = torch.randint(0, 65536, (k // 16, n // 16, 16 * K), generator = g, dtype = torch.int32).to(torch.int16).to(DEV)
            suh = (torch.randn(k, generator = g) * 0.1).half().to(DEV)
            svh = (torch.randn(n, generator = g) * 0.1).half().to(DEV)
            A = torch.randn(m, k, generator = g).half().to(DEV)
            Ah = torch.empty_like(A)
            C = torch.empty((m, n), dtype = torch.half, device = DEV)
            t = gtime(lambda: ext.exl3_gemm(A, trellis, C, suh, Ah, svh, -1, False, True, -1))
            W = torch.randn(n, k, dtype = torch.half, device = DEV)
            th = gtime(lambda: torch.matmul(A, W.t()))
            mult = 2 if name in ("q/gate", "k/v") else 1
            tot += t * mult
            print(f"m={m} {name:7s} k={k} n={n}: {t:7.1f} us  {k * n * K / 8 / t / 1e3:6.0f} GB/s"
                  f"   (fp16 cuBLAS {th:6.1f} us, {k * n * 2 / th / 1e3:5.0f} GB/s)")
        print(f"m={m} per layer (q, g, k, v, rel, o): {tot:.1f} us")


def bench_res(rows_list = (1, 8), n_src_list = (3, 5, 7)):
    print("--- attention residual kernels")
    slots = 8
    for rows in rows_list:
        x = torch.randn(rows, slots, DIM, device = DEV)
        for n_src in n_src_list:
            src = list(range(n_src))
            for nq in (1, 3):
                q = torch.randn(nq, DIM, device = DEV)
                w = torch.randn(nq, DIM, device = DEV)
                out = torch.empty(nq, rows, DIM, dtype = torch.half, device = DEV)
                t = gtime(lambda: ext.attn_res_mix(x, src, q, w, out, 1e-6, 1e-6))
                print(f"mix   rows={rows} src={n_src} q={nq}: {t:6.1f} us")
            # Later pass: states (1 query) and messages (3 gates), with rms factors
            q0 = torch.randn(1, DIM, device = DEV)
            q1 = torch.randn(3, DIM, device = DEV)
            o0 = torch.empty(1, rows, DIM, device = DEV)
            o1 = torch.empty(3, rows, DIM, device = DEV)
            r0 = torch.empty(1, rows, device = DEV)
            r1 = torch.empty(3, rows, device = DEV)
            t = gtime(lambda: ext.attn_res_mix2(x, src, q0, o0, list(range(n_src, slots)), q1, o1, 1e-6, r0, r1, 1e-6))
            print(f"mix2  rows={rows} src={n_src}+{slots - n_src} q=1+3: {t:6.1f} us")
        for gates in (1, 3):
            rank = 64
            a = torch.randn(1, rows, DIM, device = DEV)
            m = torch.randn(gates, rows, DIM, device = DEV)
            down = torch.randn(gates, rank, 2 * DIM, device = DEV) * 0.02
            fg = torch.randn(gates, rank, DIM, device = DEV) * 0.02
            gn = torch.randn(gates, rank, DIM, device = DEV) * 0.02
            nw = torch.randn(gates, DIM, device = DEV)
            out = torch.empty(gates, rows, DIM, dtype = torch.half, device = DEV)
            dvec = torch.empty(gates, rows, rank, device = DEV)
            blend = torch.empty(gates, rows, DIM, device = DEV)
            ra = torch.rand(1, rows, device = DEV)
            rm = torch.rand(gates, rows, device = DEV)
            t = gtime(lambda: ext.attn_res_gate(a, m, down, fg, gn, nw, out, 1e-6, 1e-6, dvec, blend, ra, rm))
            print(f"gate  rows={rows} gates={gates}: {t:6.1f} us")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default = "")
    args = ap.parse_args()
    torch.manual_seed(0)
    if args.only in ("", "gemv"): bench_gemv(8); bench_gemv(4)
    if args.only in ("", "res"): bench_res()
