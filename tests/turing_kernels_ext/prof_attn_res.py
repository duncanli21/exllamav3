import sys, torch
sys.path.insert(0, "/wt/tests"); sys.path.insert(0, "/wt/tests/turing_kernels_ext")
import test_turing_decode_kernels as T
DEV = "cuda:0"; DIM = 2304; EPS = 1e-6
x, q, w = T._stack(1, 0)
out = torch.empty(1, 1, DIM, dtype = torch.half, device = DEV)
for e in (T.ext_old, T.ext_new):
    for _ in range(3): e.attn_res_mix(x, [0, 1, 2], q[:1].contiguous(), w[:1].contiguous(), out, EPS, EPS)
for rows in (1, 8):
    a = torch.randn(1, rows, DIM, device = DEV); m = torch.randn(3, rows, DIM, device = DEV)
    ra, rm = torch.rand(1, rows, device = DEV), torch.rand(3, rows, device = DEV)
    nw = torch.ones(3, DIM, device = DEV); w32, w16 = T._gate_weights(3, 64, 0, True)
    o = torch.empty(3, rows, DIM, dtype = torch.half, device = DEV)
    for _ in range(2):
        T.ext_old.attn_res_gate(a, m, *w32, nw, o, EPS, EPS, rms_a = ra, rms_m = rm)
        T.ext_new.attn_res_gate(a, m, *w16, nw, o, EPS, EPS, rms_a = ra, rms_m = rm)
torch.cuda.synchronize()
