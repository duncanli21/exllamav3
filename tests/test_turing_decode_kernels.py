"""
Decode kernels of the Inkling-2 attention residuals on sm_75 (exllamav3_ext/attn_res.cu): the register-resident
mix (attn_res_mix, attn_res_mix2) and the row-batched message gates (attn_res_gate, fp32 and fp16 weights).

Checked against a float64 torch reference and against the installed extension's kernels (the previous forms), with
bit-identical repeats (tensor-parallel ranks gate their own copies of the stack and must agree to the bit). The
kernels under test come from a test build of the worktree's sources (tests/turing_kernels_ext/build.py), so this
runs in an image whose extension predates them:

    python -m pytest tests/test_turing_decode_kernels.py -v
    python tests/test_turing_decode_kernels.py            (timings: new vs installed, from CUDA-graph replays)

With an extension built from these sources, TK_INSTALLED=1 tests the installed kernels instead of a test build.
"""

import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "turing_kernels_ext"))
from exllamav3.ext import exllamav3_ext as ext_old

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level = True)

if os.environ.get("TK_INSTALLED") == "1":
    ext_new = ext_old
else:
    import build as _tk_build
    ext_new = _tk_build.build("tk_attn_res")

DEV = "cuda:0"
DIM = 2304
SLOTS = 7
EPS = 1e-6


def _stack(rows, seed):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    # Block states of growing scale, as in the model: the softmax sees distinct rms factors
    x = torch.randn(rows, SLOTS, DIM, generator = g) * torch.linspace(0.5, 4.0, SLOTS).view(1, SLOTS, 1)
    q = torch.randn(4, DIM, generator = g)
    w = 1.0 + 0.1 * torch.randn(4, DIM, generator = g)
    return x.to(DEV), q.to(DEV), w.to(DEV)


def _ref_mix(x, src, q, w = None, norm_eps = EPS, mix_eps = EPS):
    s = x[:, src].double()                                                  # (rows, n, dim)
    s = s * torch.rsqrt(s.square().mean(-1, keepdim = True) + mix_eps)
    p = torch.softmax(torch.einsum("rnd,qd->rqn", s, q.double()) * DIM ** -0.5, dim = -1)
    y = torch.einsum("rqn,rnd->qrd", p, s)                                  # (queries, rows, dim)
    f = torch.rsqrt(y.square().mean(-1, keepdim = True) + norm_eps)
    if w is None:
        return y, f.squeeze(-1)
    nw = w.double() if w.shape[0] == q.shape[0] else w.double().expand(q.shape[0], -1)
    return y * f * nw.unsqueeze(1), f.squeeze(-1)


def _gate_weights(gates, rank, seed, fp16):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    down = torch.randn(gates, rank, 2 * DIM, generator = g) * 0.02
    fg = torch.randn(gates, rank, DIM, generator = g) * 0.05
    gn = torch.randn(gates, rank, DIM, generator = g) * 0.05
    ws = [t.half().float().to(DEV) for t in (down, fg, gn)]                # exact in fp16, as in the checkpoint
    return ws, [t.half() for t in ws] if fp16 else ws


def _ref_gate(a, m, down, fg, gn, nw, ra, rm, norm_eps = EPS):
    gates = m.shape[0]
    a = a.double().expand(gates, -1, -1) if a.shape[0] == 1 else a.double()
    ra = ra.double().expand(gates, -1) if ra.shape[0] == 1 else ra.double()
    m = m.double()
    d = torch.einsum("gkd,grd->grk", down[..., :DIM].double(), a * ra.unsqueeze(-1)) + \
        torch.einsum("gkd,grd->grk", down[..., DIM:].double(), m * rm.double().unsqueeze(-1))
    y = (1 - torch.tanh(torch.einsum("grk,gkd->grd", d, fg.double()))) * a + torch.tanh(torch.einsum("grk,gkd->grd", d, gn.double())) * m
    if nw is None:
        return y
    nw = nw.double().expand(gates, -1) if nw.shape[0] == 1 else nw.double()
    return y * torch.rsqrt(y.square().mean(-1, keepdim = True) + norm_eps) * nw.unsqueeze(1)


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@pytest.mark.parametrize("rows", [1, 3, 8, 17])
@pytest.mark.parametrize("n_src", [1, 3, 5, 7])
@pytest.mark.parametrize("nq", [1, 3, 4])
@pytest.mark.parametrize("normed", [True, False])
def test_mix(rows, n_src, nq, normed):
    x, q, w = _stack(rows, rows * 100 + n_src * 10 + nq)
    src = list(range(SLOTS - n_src, SLOTS))[::-1]
    q = q[:nq].contiguous()
    nw = w[:nq].contiguous() if normed else None
    outs = []
    for e in (ext_new, ext_new, ext_old):
        out = torch.empty(nq, rows, DIM, dtype = torch.half if normed else torch.float, device = DEV)
        e.attn_res_mix(x, src, q, nw, out, EPS, EPS)
        outs.append(out)
    ref, _ = _ref_mix(x, src, q, nw)
    assert torch.equal(outs[0], outs[1]), "repeats differ"
    tol = 2e-3 if normed else 1e-5
    assert _rel(outs[0], ref) < tol
    assert _rel(outs[0], outs[2]) < tol


@pytest.mark.parametrize("rows", [1, 8, 13])
@pytest.mark.parametrize("n_src", [2, 5])
@pytest.mark.parametrize("nq0,nq1", [(1, 3), (3, 3), (1, 1)])
def test_mix2(rows, n_src, nq0, nq1):
    x, q, _ = _stack(rows, rows + n_src + 7 * nq0 + nq1)
    src0 = list(range(1, 1 + n_src))
    src1 = [5, 6]
    q0, q1 = q[:nq0].contiguous(), q[4 - nq1:].contiguous()
    res = []
    for e in (ext_new, ext_new, ext_old):
        o0 = torch.empty(nq0, rows, DIM, device = DEV)
        o1 = torch.empty(nq1, rows, DIM, device = DEV)
        r0 = torch.empty(nq0, rows, device = DEV)
        r1 = torch.empty(nq1, rows, device = DEV)
        e.attn_res_mix2(x, src0, q0, o0, src1, q1, o1, EPS, r0, r1, 1e-5)
        res.append((o0, o1, r0, r1))
    for a, b in zip(res[0], res[1]):
        assert torch.equal(a, b), "repeats differ"
    y0, f0 = _ref_mix(x, src0, q0, None, 1e-5)
    y1, f1 = _ref_mix(x, src1, q1, None, 1e-5)
    for got, old, ref in zip(res[0], res[2], (y0, y1, f0, f1)):
        assert _rel(got, ref) < 1e-5
        assert _rel(got, old) < 1e-5


@pytest.mark.parametrize("rows", [1, 2, 8, 9, 64])
@pytest.mark.parametrize("gates,n_a", [(1, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("normed", [True, False])
def test_gate(rows, gates, n_a, fp16, normed):
    rank = 64
    g = torch.Generator(device = "cpu").manual_seed(rows * 31 + gates * 7 + n_a)
    a = torch.randn(n_a, rows, DIM, generator = g).to(DEV)
    m = (torch.randn(gates, rows, DIM, generator = g) * 2.0).to(DEV)
    ra = torch.rsqrt(a.square().mean(-1) + EPS)
    rm = torch.rsqrt(m.square().mean(-1) + EPS)
    nw = (1.0 + 0.1 * torch.randn(gates, DIM, generator = g)).to(DEV) if normed else None
    w32, w = _gate_weights(gates, rank, rows + gates, fp16)
    outs = []
    for e, ww in ((ext_new, w), (ext_new, w), (ext_old, w32)):
        out = torch.empty(gates, rows, DIM, dtype = torch.half if normed else torch.float, device = DEV)
        e.attn_res_gate(a, m, *ww, nw, out, EPS, EPS, rms_a = ra, rms_m = rm)
        outs.append(out)
    ref = _ref_gate(a, m, *w32, nw, ra, rm)
    assert torch.equal(outs[0], outs[1]), "repeats differ"
    tol = 2e-3 if normed else 1e-5
    assert _rel(outs[0], ref) < tol
    assert _rel(outs[0], outs[2]) < tol
    # Own rms factors (no rms_a / rms_m): the same result up to rounding
    out = torch.empty_like(outs[0])
    ext_new.attn_res_gate(a, m, *w, nw, out, EPS, EPS)
    assert _rel(out, ref) < tol


def test_gate_fp16_weights_match_fp32():
    """fp16 weights that are exact give the same products: bit-identical outputs"""
    rows, gates = 8, 3
    g = torch.Generator(device = "cpu").manual_seed(5)
    a = torch.randn(1, rows, DIM, generator = g).to(DEV)
    m = torch.randn(gates, rows, DIM, generator = g).to(DEV)
    ra, rm = torch.rsqrt(a.square().mean(-1) + EPS), torch.rsqrt(m.square().mean(-1) + EPS)
    nw = torch.ones(gates, DIM, device = DEV)
    w32, w16 = _gate_weights(gates, 64, 9, True)
    o32 = torch.empty(gates, rows, DIM, dtype = torch.half, device = DEV)
    o16 = torch.empty_like(o32)
    ext_new.attn_res_gate(a, m, *w32, nw, o32, EPS, EPS, rms_a = ra, rms_m = rm)
    ext_new.attn_res_gate(a, m, *w16, nw, o16, EPS, EPS, rms_a = ra, rms_m = rm)
    assert torch.equal(o32, o16)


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
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        gr.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000 / iters)
    return best


def bench():
    print(f"{torch.cuda.get_device_name()}: GPU us per call, installed -> new")
    for rows in (1, 8):
        x, q, w = _stack(rows, 0)
        for n_src, nq in ((3, 1), (5, 1), (5, 3)):
            src = list(range(n_src))
            qq, ww = q[:nq].contiguous(), w[:nq].contiguous()
            out = torch.empty(nq, rows, DIM, dtype = torch.half, device = DEV)
            t = [_gtime(lambda: e.attn_res_mix(x, src, qq, ww, out, EPS, EPS)) for e in (ext_old, ext_new)]
            print(f"mix   rows={rows} src={n_src} q={nq}:      {t[0]:6.1f} -> {t[1]:5.1f}")
        for nq0, nq1 in ((1, 1), (1, 3), (3, 3)):
            q0, q1 = q[:nq0].contiguous(), q[:nq1].contiguous()
            o0, o1 = torch.empty(nq0, rows, DIM, device = DEV), torch.empty(nq1, rows, DIM, device = DEV)
            r0, r1 = torch.empty(nq0, rows, device = DEV), torch.empty(nq1, rows, device = DEV)
            t = [_gtime(lambda: e.attn_res_mix2(x, [1, 2, 3, 0], q0, o0, [5, 6], q1, o1, EPS, r0, r1, EPS)) for e in (ext_old, ext_new)]
            print(f"mix2  rows={rows} src=4+2 q={nq0}+{nq1}:    {t[0]:6.1f} -> {t[1]:5.1f}")
        for gates in (1, 3):
            a = torch.randn(1, rows, DIM, device = DEV)
            m = torch.randn(gates, rows, DIM, device = DEV)
            ra, rm = torch.rand(1, rows, device = DEV), torch.rand(gates, rows, device = DEV)
            nw = torch.ones(gates, DIM, device = DEV)
            w32, w16 = _gate_weights(gates, 64, 0, True)
            out = torch.empty(gates, rows, DIM, dtype = torch.half, device = DEV)
            t_old = _gtime(lambda: ext_old.attn_res_gate(a, m, *w32, nw, out, EPS, EPS, rms_a = ra, rms_m = rm))
            t32 = _gtime(lambda: ext_new.attn_res_gate(a, m, *w32, nw, out, EPS, EPS, rms_a = ra, rms_m = rm))
            t16 = _gtime(lambda: ext_new.attn_res_gate(a, m, *w16, nw, out, EPS, EPS, rms_a = ra, rms_m = rm))
            print(f"gate  rows={rows} gates={gates}:            {t_old:6.1f} -> {t32:5.1f} (fp32 w), {t16:5.1f} (fp16 w)")


def kernels():
    """Per-kernel GPU durations (CUPTI) of the decode shapes, installed vs new"""
    import kprof
    fns = {}
    for rows in (1, 8):
        x, q, w = _stack(rows, 0)
        out = torch.empty(1, rows, DIM, dtype = torch.half, device = DEV)
        q1, w1 = q[:1].contiguous(), w[:1].contiguous()
        for nm, e in (("old", ext_old), ("new", ext_new)):
            fns[f"mix rows={rows} src=5 q=1 {nm}"] = (lambda e = e, x = x, out = out, q1 = q1, w1 = w1: e.attn_res_mix(x, [1, 2, 3, 4, 0], q1, w1, out, EPS, EPS))
        a = torch.randn(1, rows, DIM, device = DEV)
        m = torch.randn(3, rows, DIM, device = DEV)
        ra, rm = torch.rand(1, rows, device = DEV), torch.rand(3, rows, device = DEV)
        nw = torch.ones(3, DIM, device = DEV)
        w32, w16 = _gate_weights(3, 64, 0, True)
        og = torch.empty(3, rows, DIM, dtype = torch.half, device = DEV)
        dv = torch.empty(3 * 9 * rows * 64, device = DEV)
        bl = torch.empty(3, rows, DIM, device = DEV)
        fns[f"gate rows={rows} gates=3 old"] = (lambda a = a, m = m, ra = ra, rm = rm, nw = nw, w32 = w32, og = og:
            ext_old.attn_res_gate(a, m, *w32, nw, og, EPS, EPS, rms_a = ra, rms_m = rm))
        fns[f"gate rows={rows} gates=3 new fp16"] = (lambda a = a, m = m, ra = ra, rm = rm, nw = nw, w16 = w16, og = og, dv = dv, bl = bl:
            ext_new.attn_res_gate(a, m, *w16, nw, og, EPS, EPS, dvec = dv, blend = bl, rms_a = ra, rms_m = rm))
    kprof.show(kprof.kernel_times(fns))


if __name__ == "__main__":
    bench()
    kernels()
