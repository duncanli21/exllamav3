"""Builds (or loads the cached) test extension: python tests/turing_kernels_ext/build.py [name ...]"""
import os, sys
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(HERE, "../../exllamav3/exllamav3_ext")
MODULES = {
    "tk_attn_res": ["bind_attn_res.cpp", f"{EXT}/attn_res.cu"],
    "tk_mgemv_sk": ["bind_mgemv_sk.cu", f"{EXT}/quant/exl3_mgemv_sk.cu", f"{EXT}/quant/exl3_devctx.cu"],
}

def build(name):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    os.environ.setdefault("MAX_JOBS", "1")
    bd = os.path.join(os.path.expanduser("~/.cache"), "tk_build", name)
    os.makedirs(bd, exist_ok = True)
    srcs = [s if os.path.isabs(s) else os.path.join(HERE, s) for s in MODULES[name]]
    return load(name, srcs, build_directory = bd, verbose = False,
                extra_cuda_cflags = ["-O3", "-lineinfo", "--use_fast_math", "-std=c++17"],
                extra_cflags = ["-O3", "-std=c++17"])

if __name__ == "__main__":
    for n in sys.argv[1:] or MODULES: build(n); print("built", n)
