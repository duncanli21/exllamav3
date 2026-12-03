"""Per-kernel GPU durations (CUPTI through torch.profiler) of eager calls: kprof.<fn>(callables, iters) -> table"""
import torch
from torch.profiler import profile, ProfilerActivity

def kernel_times(fns, iters = 50, warm = 10):
    """fns: {label: callable}; returns {label: [(kernel name, avg us)]} in launch order"""
    out = {}
    for label, fn in fns.items():
        for _ in range(warm): fn()
        torch.cuda.synchronize()
        with profile(activities = [ProfilerActivity.CUDA]) as p:
            for _ in range(iters): fn()
            torch.cuda.synchronize()
        acc = {}
        for e in p.events():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0:
                acc.setdefault(e.name, []).append(e.device_time)
        out[label] = [(k, sum(v) / len(v), len(v) // iters) for k, v in acc.items()]
    return out

def show(res):
    for label, ks in res.items():
        tot = sum(t * n for _, t, n in ks)
        print(f"{label}: {tot:.2f} us")
        for k, t, n in ks:
            print(f"    {t:7.2f} us x{n}  {k[:100]}")
