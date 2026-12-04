"""
QSA device-scalar sparse slots (EXL3_QSA_DEVICE_SCALARS; BC_Attention::run_gr regime 1 with the MULTIROW scorer /
expander reading each job's scan width and query position from a device array written from cache_seqlens, and one
block-table row per job in the gather) on the quantized stub's QSA attention module (registry role qwen4-exp-stub;
any Qwen4 model directory works, only one attention module is loaded).

Three sequences with different lengths share one cache layer: a dense one (below the sparse threshold) and two sparse
ones. Every step runs the reference first and the path under test second on identical pre-step state (cache / plane
writes are idempotent overwrites at the same positions). Checked:
  - single job: device-scalar slot against the host-scalar slot, first call (eager C++) and captured replays
  - batch of 3 (mixed dense / sparse rows, each its own length) against each row alone on the eager python path
  - batch of 3 at q_len 4 (MTP-verify shape) against the rows alone

    python -m pytest tests/parity/test_qwen4_qsa_bc_multirow.py -v --models FILE   (FILE maps qwen4-exp-stub)
"""

import pytest
import torch

from testlib.parity import Gate, mutated, rfn

pytestmark = pytest.mark.model("qwen4-exp-stub")

SEQ_TOKENS = 4096
LENGTHS = (1500, 2600, 3000)     # dense, sparse, sparse (threshold 2051 at budget 2048 / ratio 4)
CHUNK = 500
STEPS = 12


@pytest.fixture(scope = "module")
def qsa_attn(model_registry, device):
    from exllamav3 import Config, Model
    from exllamav3.modules import Attention
    config = Config.from_directory(model_registry.get("qwen4-exp-stub").path)
    model = Model.from_config(config)
    attn = next((m for module in model.modules for m in module if isinstance(m, Attention) and m.qsa_indexer
                 is not None), None)
    assert attn is not None, "no QSA attention module found"
    config.stc.begin_deferred_load()
    attn.load(device)
    config.stc.end_deferred_load()
    config.stc.close()
    yield config, attn
    attn.unload()


@torch.inference_mode()
def test_qsa_device_scalars(qsa_attn, device):
    import exllamav3.modules.attn as attn_mod
    import exllamav3.modules.attention_fn.bc_attn as bc_mod
    from exllamav3.cache.qsa import CacheLayer_qsa
    from exllamav3.constants import PAGE_SIZE
    if "seq_state" not in (bc_mod.ext.BC_Attention.configure_slot_qsa.__doc__ or ""):
        pytest.skip("extension without QSA device-scalar slots")
    config, attn = qsa_attn
    idx = attn.qsa_indexer
    nseq = len(LENGTHS)
    layer = CacheLayer_qsa(config, attn, cache_id = 0, max_num_tokens = nseq * SEQ_TOKENS)
    layer.alloc(device)
    ppseq = SEQ_TOKENS // PAGE_SIZE
    bt = torch.arange(nseq * ppseq, dtype = torch.int32, device = device).view(nseq, ppseq)
    rows = [bt[b : b + 1].clone() for b in range(nseq)]
    g = torch.Generator().manual_seed(5)

    def params(table, lens):
        lens = torch.tensor(lens, dtype = torch.int32)
        return {
            "attn_mode": "flash_attn",
            "cache": layer,
            "block_table": table,
            "cache_seqlens": lens,
            "positions": lens.clone(),
            "causal": True,
        }

    def run(x, table, lens, bc: bool, device_scalars: bool):
        # A fresh BC instance per mode: slots are configured once per instance
        attn.bc_attn = {}
        with mutated([attn_mod], "_bc_attn_enable", bc), mutated([bc_mod], "qsa_device_scalars", device_scalars):
            return attn.forward(x, params(table, lens)).clone()

    # prefill each sequence (eager dispatch path)
    for b, n in enumerate(LENGTHS):
        xs = (torch.randn(1, n, attn.hidden_size, generator = g) * 0.5).half().to(device)
        for t in range(0, n, CHUNK):
            attn.forward(xs[:, t : t + CHUNK].contiguous(), params(rows[b], [t]))
    lens = list(LENGTHS)
    assert lens[0] + 1 <= idx.sparse_threshold() < lens[1] + 1

    single, batch, verify = [], [], []
    for step in range(STEPS):
        # single job, sparse row: device-scalar slot vs host-scalar slot (two C++ passes each: eager, capture + replay)
        x1 = (torch.randn(1, 1, attn.hidden_size, generator = g) * 0.5).half().to(device)
        attn.bc_attn = {}
        with mutated([attn_mod], "_bc_attn_enable", True), mutated([bc_mod], "qsa_device_scalars", False):
            ref = [attn.forward(x1, params(rows[1], [lens[1]])).clone() for _ in range(3)]
        attn.bc_attn = {}
        with mutated([attn_mod], "_bc_attn_enable", True), mutated([bc_mod], "qsa_device_scalars", True):
            got = [attn.forward(x1, params(rows[1], [lens[1]])).clone() for _ in range(3)]
        single += [rfn(a, b) for a, b in zip(got, ref)]

        # batch of 3, mixed regimes: BC device-scalar slots vs each row alone on the eager python path
        xb = (torch.randn(nseq, 1, attn.hidden_size, generator = g) * 0.5).half().to(device)
        ref = torch.cat([run(xb[b : b + 1], rows[b], [lens[b]], False, False) for b in range(nseq)])
        attn.bc_attn = {}
        with mutated([attn_mod], "_bc_attn_enable", True), mutated([bc_mod], "qsa_device_scalars", True):
            for _ in range(3):
                batch.append(rfn(attn.forward(xb, params(bt, lens)).clone(), ref))
        lens = [n + 1 for n in lens]

    # batch of 3 at q_len 4 (MTP verify shape)
    xv = (torch.randn(nseq, 4, attn.hidden_size, generator = g) * 0.5).half().to(device)
    ref = torch.cat([run(xv[b : b + 1], rows[b], [lens[b]], False, False) for b in range(nseq)])
    attn.bc_attn = {}
    with mutated([attn_mod], "_bc_attn_enable", True), mutated([bc_mod], "qsa_device_scalars", True):
        for _ in range(3):
            verify.append(rfn(attn.forward(xv, params(bt, lens)).clone(), ref))

    gate = Gate("QSA device-scalar sparse slots")
    gate.lt("single job vs host-scalar slot, max rfn", max(single), 1e-3)
    gate.lt("batch of 3 (mixed regimes) vs rows alone, max rfn", max(batch), 0.05)
    gate.lt("batch of 3 at q_len 4 vs rows alone, max rfn", max(verify), 0.05)
    gate.assert_passes()
