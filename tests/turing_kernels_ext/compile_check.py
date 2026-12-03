"""Compiles single translation units of the extension to throwaway objects, with the extension's flags for sm_75
(compile check of changed files without the full build): python compile_check.py <path under exllamav3_ext> ..."""
import os, subprocess, sys, sysconfig, tempfile
from torch.utils.cpp_extension import include_paths, CUDA_HOME

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.normpath(os.path.join(HERE, "../../exllamav3/exllamav3_ext"))
INC = [f"-I{p}" for p in include_paths(device_type = "cuda")] + [f"-I{sysconfig.get_paths()['include']}"]
DEFS = ["-DTORCH_EXTENSION_NAME=exllamav3_ext", "-DTORCH_API_INCLUDE_EXTENSION_H", "-D_GLIBCXX_USE_CXX11_ABI=1"]

failed = False
for rel in sys.argv[1:]:
    src = os.path.join(EXT, rel)
    out = os.path.join(tempfile.gettempdir(), os.path.basename(rel) + ".o")
    if src.endswith(".cu"):
        cmd = [f"{CUDA_HOME}/bin/nvcc", "-c", src, "-o", out, "-std=c++17", "-O3", "--use_fast_math",
               "-gencode=arch=compute_75,code=sm_75", "-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=20012",
               "--compiler-options", "-fPIC"] + INC + DEFS
    else:
        cmd = ["g++", "-c", src, "-o", out, "-std=c++17", "-O1", "-fPIC", f"-I{CUDA_HOME}/include"] + INC + DEFS
    r = subprocess.run(cmd, capture_output = True, text = True)
    ok = r.returncode == 0
    failed |= not ok
    print(("OK  " if ok else "FAIL"), rel)
    if not ok: print(r.stderr[-4000:])
sys.exit(1 if failed else 0)
