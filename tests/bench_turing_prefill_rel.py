"""
One Inkling-2 prefill chunk through the entry the model uses, 24 q / 8 kv heads, head_dim 128, factored relative
bias (d_rel 16, extent 1024), per-query sinks, causal:
- global (default): full attention over a 4-bit quantized paged cache (paged_attn_triton_prefill with qc=...,
  pre_appended_len = chunk, max_kv_len = past)
- --swa: a sliding-window layer (window 1024 including the query): `past` keys of fp16 window state as pages
  plus the chunk's K/V passed directly (k_new / v_new), as SlidingAttention's prefill calls it

Per past length: ms per chunk (CUDA events, best of --reps after a warmup/compile call), effective TFLOPS (causal
QK^T + PV flops), the smem picks, a per-kernel GPU time split (torch profiler) and, with --check, the error
against an fp32 reference over the dequantized cache on a few query row blocks.

    python tests/bench_turing_prefill_rel.py --past 8192,32768,65536,131072 [--chunk 2048] [--check] [--profile] [--batch 700,5000]
    python tests/bench_turing_prefill_rel.py --swa --past 0,1100 [--check] [--batch 0,700,1100]
"""

import argparse
import collections
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_prefill, paged_attn_triton_decode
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


SWA_WINDOW = 1023   # SlidingAttention.sliding_window: the window holds 1024 keys including the query


def build_swa(past, q_len, seed):
    """Window state of `past` keys (pages of one slot, page-aligned at 0) plus the chunk's own K/V"""
    g = torch.Generator(device = dev).manual_seed(seed)
    rnd = lambda *s, scale = 1.0: torch.randn(s, generator = g, device = dev) * scale
    pps = -(-past // PAGE) + 1
    kp = rnd(pps, PAGE, N_KV, HD, scale = 0.5).half()
    vp = rnd(pps, PAGE, N_KV, HD).half()
    k_new = rnd(1, q_len, N_KV, HD, scale = 0.5).half()
    v_new = rnd(1, q_len, N_KV, HD).half()
    q = rnd(1, q_len, N_Q, HD, scale = 0.5).half()
    r = rnd(1, q_len, N_Q, D_REL, scale = 0.7).half()
    bank = rnd(D_REL, EXTENT, scale = 0.7).half()
    sinks = rnd(1, q_len, N_Q, scale = 2.0).float()
    bt = torch.arange(pps, dtype = torch.int32, device = dev).view(1, pps)
    seqlens = torch.full((1,), past, dtype = torch.int32, device = dev)
    return dict(swa = True, q = q, r = r, bank = bank, sinks = sinks, kp = kp, vp = vp, k_new = k_new, v_new = v_new,
                bt = bt, seqlens = seqlens, hosts = [past], past = past, q_len = q_len, total = past + q_len)


def run(c):
    if c.get("swa"):
        return paged_attn_triton_prefill(
            c["q"], None, None, c["kp"], c["vp"], c["bt"], c["seqlens"],
            causal = True, softmax_scale = HD ** -0.5, window_size = (SWA_WINDOW, 0), sinks = c["sinks"],
            rel_bias = (c["r"], c["bank"]), k_new = c["k_new"], v_new = c["v_new"], cache_seqlens_host = c["hosts"],
        )
    if c.get("decode"):
        # the quantized-cache decode / verify entry (fn_triton_paged_attn_decode_qc), q_len <= 16
        return paged_attn_triton_decode(
            c["q"], None, None, c["qk"], c["qv"], c["bt"], c["seqlens"],
            causal = True, softmax_scale = HD ** -0.5, sinks = c["sinks"], rel_bias = (c["r"], c["bank"]),
            qc = (c["sk"], c["sv"], BITS, BITS), pre_appended_len = c["q_len"], n_kv_heads_override = N_KV,
            max_kv_len = c["past"],
        )
    return paged_attn_triton_prefill(
        c["q"], None, None, c["qk"], c["qv"], c["bt"], c["seqlens"],
        causal = True, softmax_scale = HD ** -0.5, sinks = c["sinks"], rel_bias = (c["r"], c["bank"]),
        qc = (c["sk"], c["sv"], BITS, BITS), pre_appended_len = c["q_len"], n_kv_heads_override = N_KV,
        max_kv_len = c["past"],
    )


def flops(c):
    past, q_len = c["past"], c["q_len"]
    if c.get("swa"):
        keys = sum(min(past + i + 1, SWA_WINDOW + 1) for i in range(q_len))
    else:
        keys = q_len * past + q_len * (q_len + 1) // 2
    return 4 * HD * N_Q * keys


@torch.inference_mode()
def reference(c, rows):
    """fp32 attention of the given chunk rows over the dequantized cache (global) or state + chunk (swa)"""
    total = c["total"]
    if c.get("swa"):
        kd = torch.cat((c["kp"].view(-1, N_KV, HD)[:c["past"]], c["k_new"][0]))
        vd = torch.cat((c["vp"].view(-1, N_KV, HD)[:c["past"]], c["v_new"][0]))
        window = SWA_WINDOW
    else:
        npages = c["bt"].shape[1]
        kd = torch.empty((npages, PAGE, N_KV, HD), dtype = torch.half, device = dev)
        vd = torch.empty_like(kd)
        ext.dequant_cache_paged(c["qk"], c["sk"], kd, c["qv"], c["sv"], vd,
                                torch.full((1,), total, dtype = torch.int32, device = dev), c["bt"], PAGE, -1, 0.0)
        window = total
    kf = kd.view(-1, N_KV, HD)[:total].float()
    vf = vd.view(-1, N_KV, HD)[:total].float()
    del kd, vd
    sel = dict(q = c["q"][:, rows], r = c["r"][:, rows], sinks = c["sinks"][:, rows], bank = c["bank"], past = c["past"])
    return _ref_dense(sel, kf, vf, rows, window)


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
    ap.add_argument("--swa", action = "store_true", help = "sliding-window layer (state pages + chunk K/V)")
    ap.add_argument("--decode", action = "store_true", help = "quantized-cache decode / verify entry (chunk <= 16)")
    ap.add_argument("--sequence", type = int, default = 0,
                    help = "prefill a whole prompt of this length chunk by chunk into a shuffled, oversized page "
                           "pool and check chunks against the reference over the final cache")
    a = ap.parse_args()
    print(torch.cuda.get_device_name(dev), flush = True)
    if a.sequence:
        check_sequence(a.sequence, a.chunk)
        return
    for past in [int(x) for x in a.past.split(",")]:
        c = (build_swa if a.swa else build)(past, a.chunk, past + 1)
        c["decode"] = a.decode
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
        tf = flops(c) / best / 1e9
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
        check_batch([int(x) for x in a.batch.split(",")], a.chunk, a.swa)
    print("picks:", {k[2:]: v for k, v in smem._picks.items()}, flush = True)


@torch.inference_mode()
def check_sequence(total, chunk, n_checked = 12):
    """Prompt prefill as the model runs it: per chunk, the new K/V are quantized into the cache at the current
    length (Attention.update_kv_direct), then the chunk attends with max_kv_len = past. Pages come from a shuffled
    pool wider than the prompt. Checked: sampled rows of n_checked chunks spread over the prompt (always the last)
    against fp32 attention over the final dequantized cache, and that the attention call leaves the cache as it
    found it"""
    g = torch.Generator(device = dev).manual_seed(total)
    rnd = lambda *s, scale = 1.0: torch.randn(s, generator = g, device = dev) * scale
    npool = -(-total // PAGE) + 7
    tdim = N_KV * HD
    qk = torch.zeros((npool, PAGE, tdim // 32 * BITS), dtype = torch.int, device = dev)
    qv = torch.zeros_like(qk)
    sk = torch.zeros((npool, PAGE, tdim // 32), dtype = torch.half, device = dev)
    sv = torch.zeros_like(sk)
    bt = torch.randperm(npool, generator = g, device = dev).to(torch.int32).view(1, npool)
    bank = rnd(D_REL, EXTENT, scale = 0.7).half()
    starts = list(range(0, total, chunk))
    picked = {starts[round(i * (len(starts) - 1) / (n_checked - 1))] for i in range(n_checked)}
    saved = []
    for past in starts:
        n = min(chunk, total - past)
        seqlens = torch.full((1,), past, dtype = torch.int32, device = dev)
        k = rnd(1, n, N_KV, HD, scale = 0.5).half()
        v = rnd(1, n, N_KV, HD).half()
        ext.quant_cache_paged(k, qk, sk, v, qv, sv, seqlens, bt, PAGE, n, 0.0, True)
        q = rnd(1, n, N_Q, HD, scale = 0.5).half()
        r = rnd(1, n, N_Q, D_REL, scale = 0.7).half()
        sinks = rnd(1, n, N_Q, scale = 2.0).float()
        last = past == starts[-1]
        if last:
            before = [t.clone() for t in (qk, qv, sk, sv)]
        o = paged_attn_triton_prefill(
            q, None, None, qk, qv, bt, seqlens, causal = True, softmax_scale = HD ** -0.5, sinks = sinks,
            rel_bias = (r, bank), qc = (sk, sv, BITS, BITS), pre_appended_len = n, n_kv_heads_override = N_KV,
            max_kv_len = past,
        )
        if last:
            same = all(torch.equal(x, y) for x, y in zip(before, (qk, qv, sk, sv)))
            print(f"sequence: cache unchanged by the last chunk's attention call: {same}", flush = True)
            del before
        if past in picked:
            rows = sorted({0, 1, n // 3, n // 2, n - 2, n - 1} | set(range(0, n, 97)))
            saved.append((past, rows, q[0, rows], r[0, rows], sinks[0, rows], o[0, rows].float()))
    # reference over the final cache, in logical order
    kd = torch.empty((npool, PAGE, N_KV, HD), dtype = torch.half, device = dev)
    vd = torch.empty_like(kd)
    ext.dequant_cache_paged(qk, sk, kd, qv, sv, vd, torch.full((1,), total, dtype = torch.int32, device = dev),
                            bt, PAGE, -1, 0.0)
    order = bt[0, : -(-total // PAGE)].long()
    kf = kd[order].view(-1, N_KV, HD)[:total].float()
    vf = vd[order].view(-1, N_KV, HD)[:total].float()
    del kd, vd
    worst = 0.0
    for past, rows, qs, rs, ss, got in saved:
        c = dict(q = qs[None], r = rs[None], sinks = ss[None], bank = bank, past = past, total = total)
        ref = _ref_dense(c, kf, vf, rows, total)
        err = (got - ref).abs().max().item()
        rel = ((got - ref).norm() / ref.norm()).item()
        worst = max(worst, rel)
        print(f"sequence: chunk at past={past:6d} max_abs_err={err:.5f} rel_err={rel:.6f}", flush = True)
    print(f"sequence: total={total} chunks={len(starts)} worst rel_err={worst:.6f}", flush = True)


def _ref_dense(c, kf, vf, rows, window):
    """fp32 reference of chunk rows (absolute past + row) over dense fp32 keys; c["q"][0, k] is row rows[k]"""
    past = c["past"]
    out = []
    for idx, i in enumerate(rows):
        qa = past + i
        lo = max(0, qa - window)
        qf = c["q"][0, idx].float().view(N_KV, GROUP, HD)
        s = torch.einsum("gcd,lgd->gcl", qf, kf[lo:qa + 1]).reshape(N_Q, qa + 1 - lo) * HD ** -0.5
        bias = c["r"][0, idx].float() @ c["bank"].float()
        n = min(EXTENT, qa + 1 - lo)
        s[:, qa + 1 - lo - n:] += bias[:, :n].flip(-1)
        s = torch.cat((s, c["sinks"][0, idx].float()[:, None]), dim = 1)
        w = torch.softmax(s, dim = 1)[:, :-1].view(N_KV, GROUP, qa + 1 - lo)
        out.append(torch.einsum("gcl,lgd->gcd", w, vf[lo:qa + 1]).reshape(N_Q, HD))
    return torch.stack(out)


@torch.inference_mode()
def check_batch(pasts, q_len, swa):
    """bsz > 1 with different past lengths in one call vs each sequence alone at bsz 1"""
    cs = [(build_swa if swa else build)(p, q_len, 1000 + p) for p in pasts]
    offs, rows = 0, []
    width = max(c["bt"].shape[1] for c in cs)
    for c in cs:
        n = c["bt"].shape[1]
        rows.append(torch.cat((c["bt"][0] + offs, (c["bt"][0, -1:] + offs).expand(width - n))))
        offs += n
    cb = dict(
        swa = swa, q = torch.cat([c["q"] for c in cs]), r = torch.cat([c["r"] for c in cs]), bank = cs[0]["bank"],
        sinks = torch.cat([c["sinks"] for c in cs]),
        bt = torch.stack(rows).contiguous(), seqlens = torch.cat([c["seqlens"] for c in cs]),
        past = max(pasts), q_len = q_len, hosts = pasts,
    )
    for key in ("kp", "vp", "k_new", "v_new") if swa else ("qk", "qv", "sk", "sv"):
        cb[key] = torch.cat([c[key] for c in cs])
    out = run(cb)
    for i, c in enumerate(cs):
        c["bank"] = cb["bank"]
        ref = run(c)[0].float()
        err = (out[i].float() - ref).abs().max().item()
        print(f"batch check: seq {i} past={pasts[i]} max_abs_diff vs bsz 1 = {err:.6f}", flush = True)


if __name__ == "__main__":
    main()
