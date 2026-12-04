"""
One Inkling-2 global-attention prefill chunk over a 4-bit quantized paged cache, through the same entry the model
uses (paged_attn_triton_prefill with qc=..., pre_appended_len = chunk, max_kv_len = past): 24 q / 8 kv heads,
head_dim 128, factored relative bias (d_rel 16, extent 1024), per-query sinks, causal, no window.

Per past length: ms per chunk (CUDA events, best of --reps after a warmup/compile call), effective TFLOPS (causal
QK^T + PV flops), the smem picks, a per-kernel GPU time split (torch profiler) and, with --check, the error
against an fp32 reference over the dequantized cache on a few query row blocks.

    python tests/bench_turing_prefill_rel.py --past 8192,32768,65536,131072 [--chunk 2048] [--check] [--profile] [--batch 700,5000]
"""

import argparse
import collections
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_prefill
from exllamav3.modules.attention_fn import smem

PAGE = 256
N_KV, GROUP, HD, D_REL, EXTENT, BITS = 8, 3, 128, 16, 1024, 4
N_Q = N_KV * GROUP
dev = torch.device("cuda:0")


def build(past, q_len, seed):
    g = torch.Generator(device = dev).manual_seed(seed)
    rnd = lambda *s, scale = 1.0: torch.randn(s, generator = g, device = dev) * scale
    total = past + q_len
    npages = -(-total // PAGE)
    tdim = N_KV * HD
    qk = torch.zeros((npages, PAGE, tdim // 32 * BITS), dtype = torch.int, device = dev)
    qv = torch.zeros_like(qk)
    sk = torch.zeros((npages, PAGE, tdim // 32), dtype = torch.half, device = dev)
    sv = torch.zeros_like(sk)
    bt = torch.arange(npages, dtype = torch.int32, device = dev).view(1, npages)
    zero = torch.zeros(1, dtype = torch.int32, device = dev)
    # quantize in slices to bound the fp16 temporaries
    step = 16384
    for a in range(0, total, step):
        n = min(step, total - a)
        k = rnd(1, n, N_KV, HD, scale = 0.5).half()
        v = rnd(1, n, N_KV, HD).half()
        ext.quant_cache_paged(k, qk, sk, v, qv, sv, zero + a, bt, PAGE, n, 0.0, True)
    q = rnd(1, q_len, N_Q, HD, scale = 0.5).half()
    r = rnd(1, q_len, N_Q, D_REL, scale = 0.7).half()
    bank = rnd(D_REL, EXTENT, scale = 0.7).half()
    sinks = rnd(1, q_len, N_Q, scale = 2.0).float()
    seqlens = torch.full((1,), past, dtype = torch.int32, device = dev)
    return dict(q = q, r = r, bank = bank, sinks = sinks, qk = qk, qv = qv, sk = sk, sv = sv, bt = bt,
                seqlens = seqlens, past = past, q_len = q_len, total = total)


def run(c):
    return paged_attn_triton_prefill(
        c["q"], None, None, c["qk"], c["qv"], c["bt"], c["seqlens"],
        causal = True, softmax_scale = HD ** -0.5, sinks = c["sinks"], rel_bias = (c["r"], c["bank"]),
        qc = (c["sk"], c["sv"], BITS, BITS), pre_appended_len = c["q_len"], n_kv_heads_override = N_KV,
        max_kv_len = c["past"],
    )


def flops(past, q_len):
    keys = q_len * past + q_len * (q_len + 1) // 2
    return 4 * HD * N_Q * keys


@torch.inference_mode()
def reference(c, rows):
    """fp32 attention of the given chunk rows over the dequantized cache"""
    total = c["total"]
    npages = c["bt"].shape[1]
    kd = torch.empty((npages, PAGE, N_KV, HD), dtype = torch.half, device = dev)
    vd = torch.empty_like(kd)
    ext.dequant_cache_paged(c["qk"], c["sk"], kd, c["qv"], c["sv"], vd,
                            torch.full((1,), total, dtype = torch.int32, device = dev), c["bt"], PAGE, -1, 0.0)
    kf = kd.view(-1, N_KV, HD)[:total].float()
    vf = vd.view(-1, N_KV, HD)[:total].float()
    del kd, vd
    past = c["past"]
    out = []
    for i in rows:
        qa = past + i
        qf = c["q"][0, i].float().view(N_KV, GROUP, HD)
        s = torch.einsum("gcd,lgd->gcl", qf, kf[:qa + 1]).reshape(N_Q, qa + 1) * HD ** -0.5
        bias = c["r"][0, i].float() @ c["bank"].float()             # (24, extent)
        n = min(EXTENT, qa + 1)
        s[:, qa + 1 - n:] += bias[:, :n].flip(-1)                    # key qa - d gets bias[d]
        s = torch.cat((s, c["sinks"][0, i].float()[:, None]), dim = 1)
        w = torch.softmax(s, dim = 1)[:, :-1].view(N_KV, GROUP, qa + 1)
        out.append(torch.einsum("gcl,lgd->gcd", w, vf[:qa + 1]).reshape(N_Q, HD))
    return torch.stack(out)


def profile_split(c):
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    for _ in range(2):   # the first profiled call of a process records no kernels
        with profile(activities = [ProfilerActivity.CUDA]) as prof:
            run(c)
            torch.cuda.synchronize()
    agg = collections.defaultdict(float)
    for e in prof.events():
        if e.device_type.name == "CUDA":
            name = e.name
            for key, label in (("dequant_cache", "dequant"), ("rel_far", "triton far"), ("rel_fused", "triton near"),
                               ("fmha", "cutlass fmha"), ("_paged_attn_prefill_kernel", "triton main"),
                               ("combine", "combine"), ("gemm", "gemm"), ("Memcpy", "memcpy"), ("Memset", "memset")):
                if key in name:
                    name = label
                    break
            else:
                name = "other: " + name[:40]
            agg[name] += e.device_time / 1000
    return dict(sorted(agg.items(), key = lambda kv: -kv[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--past", default = "8192,32768,65536,131072")
    ap.add_argument("--chunk", type = int, default = 2048)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--check", action = "store_true")
    ap.add_argument("--profile", action = "store_true")
    ap.add_argument("--batch", default = "", help = "comma-separated past lengths for a bsz > 1 consistency check")
    a = ap.parse_args()
    print(torch.cuda.get_device_name(dev), flush = True)
    for past in [int(x) for x in a.past.split(",")]:
        c = build(past, a.chunk, past + 1)
        torch.cuda.synchronize()
        out = run(c)   # compile / pick
        torch.cuda.synchronize()
        best = 1e30
        for _ in range(a.reps):
            s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            s.record()
            out = run(c)
            e.record()
            e.synchronize()
            best = min(best, s.elapsed_time(e))
        tf = flops(past, a.chunk) / best / 1e9
        print(f"past={past:6d} chunk={a.chunk}: {best:9.2f} ms  {tf:6.2f} TFLOPS", flush = True)
        if a.profile:
            split = profile_split(c)
            print("   split (ms): " + ", ".join(f"{k} {v:.2f}" for k, v in split.items()), flush = True)
        if a.check:
            rows = sorted(set(range(0, min(16, a.chunk))) | set(range(0, a.chunk, 61)) |
                          set(range(max(0, a.chunk - 16), a.chunk)))
            ref = reference(c, rows)
            got = out[0, rows].float()
            err = (got - ref).abs().max().item()
            rel = ((got - ref).norm() / ref.norm()).item()
            print(f"   check: max_abs_err={err:.5f} rel_err={rel:.6f} (ref max {ref.abs().max().item():.3f})", flush = True)
        del c, out
        torch.cuda.empty_cache()
    if a.batch:
        check_batch([int(x) for x in a.batch.split(",")], a.chunk)
    print("picks:", {k[2:]: v for k, v in smem._picks.items()}, flush = True)


@torch.inference_mode()
def check_batch(pasts, q_len):
    """bsz > 1 with different past lengths in one call vs each sequence alone at bsz 1"""
    cs = [build(p, q_len, 1000 + p) for p in pasts]
    offs, rows = 0, []
    width = max(c["bt"].shape[1] for c in cs)
    for c in cs:
        n = c["bt"].shape[1]
        rows.append(torch.cat((c["bt"][0] + offs, (c["bt"][0, -1:] + offs).expand(width - n))))
        offs += n
    cb = dict(
        q = torch.cat([c["q"] for c in cs]), r = torch.cat([c["r"] for c in cs]), bank = cs[0]["bank"],
        sinks = torch.cat([c["sinks"] for c in cs]),
        qk = torch.cat([c["qk"] for c in cs]), qv = torch.cat([c["qv"] for c in cs]),
        sk = torch.cat([c["sk"] for c in cs]), sv = torch.cat([c["sv"] for c in cs]),
        bt = torch.stack(rows).contiguous(), seqlens = torch.cat([c["seqlens"] for c in cs]),
        past = max(pasts), q_len = q_len,
    )
    out = run(cb)
    for i, c in enumerate(cs):
        c["bank"] = cb["bank"]
        ref = run(c)[0].float()
        err = (out[i].float() - ref).abs().max().item()
        print(f"batch check: seq {i} past={pasts[i]} max_abs_diff vs bsz 1 = {err:.6f}", flush = True)


if __name__ == "__main__":
    main()
