#!/bin/bash
# Per-kernel GPU times inside CUDA-graph replays: nsys_kernels.sh python3 script.py ...
here=$(dirname "$0")
nsys profile --cuda-graph-trace=node -t cuda -o /tmp/tk_prof -f true "$@" > /tmp/tk_prof.out 2>&1 || { tail -20 /tmp/tk_prof.out; exit 1; }
nsys stats -r cuda_gpu_kern_sum -f csv /tmp/tk_prof.nsys-rep 2>&1 | grep -v "^Generating\|^Processing\|^$" | python3 "$here/nsys_sum.py"
