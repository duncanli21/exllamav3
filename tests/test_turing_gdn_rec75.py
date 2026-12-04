"""
sm_75 gated delta rule recurrent step kernel (cuda_recurrent_gated_delta_rule_kernel_128r in gdn.cu): state in
registers, one read and one write per call, fp32 or fp16 state. Must match the generic kernel (EXL3_GDN_REC75=0, read
per call) bit for bit, in outputs and in the state pool it leaves, for in-place steps (with and without slots) and for
speculative passes (history: the base state is read from row slots_in, the advanced state lands in the scratch row
slots, the base row is untouched).

    python -m pytest tests/test_turing_gdn_rec75.py -v
"""

import os
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
    pytest.skip("sm_75 device required", allow_module_level=True)

DEV = "cuda:0"


def _run(mixed_qkv, g, beta, state, nk, nv, slots, history, slots_in, rec75):
    os.environ["EXL3_GDN_REC75"] = "1" if rec75 else "0"
    try:
        state = state.clone()
        bsz, seqlen = mixed_qkv.shape[:2]
        out = torch.empty((bsz, seqlen, nv, 128), dtype=torch.bfloat16, device=DEV)
        ext.cuda_recurrent_gated_delta_rule(mixed_qkv, g, beta, state, out, nk, nv, 128, 128, slots, history, slots_in)
        return out, state
    finally:
        os.environ.pop("EXL3_GDN_REC75", None)


@pytest.mark.parametrize("nk,nv", [(16, 48), (16, 32)])
@pytest.mark.parametrize("seqlen", [1, 3, 8])
@pytest.mark.parametrize("mode", ["inplace", "inplace_slots", "spec"])
@pytest.mark.parametrize("state_dtype", [torch.float, torch.half])
@pytest.mark.parametrize("bsz", [1, 3])
def test_rec75_matches_generic(nk, nv, seqlen, mode, state_dtype, bsz):
    torch.manual_seed(nk * 100 + nv + seqlen * 7 + len(mode) + bsz)
    history = mode == "spec"
    # Pool rows: base rows 0, 2, 4 and scratch rows 1, 3, 5 (the GDNState parity layout); in place: rows = batch
    num_rows = 2 * bsz if mode != "inplace" else bsz
    mixed_qkv = torch.randn(bsz, seqlen, 2 * nk * 128 + nv * 128, device=DEV).to(torch.bfloat16)
    g = -torch.rand(bsz, seqlen, nv, device=DEV) * 2.0
    beta = torch.rand(bsz, seqlen, nv, device=DEV).to(torch.bfloat16)
    # The production pool: one state per row (history_stride 1)
    state = (torch.randn(num_rows, 1, nv, 128, 128, device=DEV) * 0.1).to(state_dtype)
    # (rows listed out of order, so a kernel indexing by batch position instead of slot shows)
    slots = torch.tensor([2 * b + 1 for b in reversed(range(bsz))], dtype=torch.int32, device=DEV) \
        if mode != "inplace" else None
    slots_in = torch.tensor([2 * b for b in reversed(range(bsz))], dtype=torch.int32, device=DEV) if history else None
    out_a, st_a = _run(mixed_qkv, g, beta, state, nk, nv, slots, history, slots_in, False)
    out_b, st_b = _run(mixed_qkv, g, beta, state, nk, nv, slots, history, slots_in, True)
    assert torch.equal(out_a, out_b), (out_a.float() - out_b.float()).abs().max().item()
    assert torch.equal(st_a, st_b), (st_a - st_b).abs().max().item()
    if history:
        assert torch.equal(st_b[0::2], state[0::2]), "speculative pass changed a base row"
