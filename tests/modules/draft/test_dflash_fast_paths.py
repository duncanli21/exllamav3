"""
Host-side plumbing of the faster TP + DFlash2 round (no GPU): the drafter state's device broadcast to the head
shards (EXL3_DFLASH_TP_BCAST), the asynchronous drafted-ids readback (EXL3_DFLASH_ASYNC_IDS) and the K/V update's
host-side row positions
"""
from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture.dflash import _row_positions
from exllamav3.generator.generator import Generator
from exllamav3.model import model_tp
from exllamav3.model.model_tp import Model_TPMixin, _check_command
from exllamav3.model.model_tp_fn import PseudoParentConn, _head_input


class _FakeCuda(torch.Tensor):
    """A CPU tensor that reports itself on cuda:0, to take the broadcast branch without a GPU"""
    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda", 0)


class _Pseudo(PseudoParentConn):
    """The output rank: runs the command at send(), as PseudoParentConn does (and so is exempt from the raw-tensor
    check of the child pipes)"""
    def __init__(self, local_context):
        self.local_context = local_context
        self.result = None
        self.sent = []

    def send(self, msg):
        fn, args = msg
        self.sent.append(args)
        self.result = fn(self.local_context, *args)

    def poll(self, timeout):
        return True

    def recv(self):
        r, self.result = self.result, None
        return r


class _Child:
    """A spawned rank: records the command, answers None when asked"""
    def __init__(self):
        self.sent = []
        self.reads = 0

    def send(self, msg):
        fn, args = msg
        _check_command(fn, args)
        self.sent.append(args)

    def poll(self, timeout):
        return True

    def recv(self):
        self.reads += 1
        return None


class _Backend:
    def __init__(self):
        self.calls = []

    def broadcast(self, x, src):
        self.calls.append(("broadcast", tuple(x.shape), src))

    def gather_small(self, t, out, gather_devices, output_device, ldims):
        self.calls.append(("gather_small", tuple(t.shape)))
        if out is not None:
            out[..., :t.shape[-1]] = t
            out[..., t.shape[-1]:] = -float("inf") if t.dtype.is_floating_point else 0


class _Head:
    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params):
        # Logits = the row's first feature times the token id (a plain CPU tensor from here on)
        return (x[..., :1].float() * torch.arange(4, dtype = torch.float)).as_subclass(torch.Tensor)


def _target(producer_sends: list):
    backend = _Backend()
    ctx = {"device": 0, "output_device": 0, "backend": backend, "logits_module": _Head(),
           "inf_consumer": SimpleNamespace(recv = lambda d: producer_sends[d["k"]])}
    m = object.__new__(Model_TPMixin)
    m.modules = [SimpleNamespace(key = "lm_head")]
    m.logit_layer_idx = 0
    m.active_devices = [1, 0]
    m.tp_output_device = 0
    m.plan = {0: {"lm_head": (0, 4, None)}, 1: {"lm_head": (4, 8, None)}}
    m.config = SimpleNamespace(vocab_size = 8)
    m.tp_backend = "native"
    m.tp_pending_acks = []
    m.tp_pending_refs = None
    m.tp_producer = SimpleNamespace(send = lambda t: producer_sends.append(t) or {"method": "buffer", "k": len(producer_sends) - 1})
    m.mp_parent_conn = {0: _Pseudo(ctx), 1: _Child()}
    return m, backend


@pytest.mark.nogpu
def test_head_input_takes_the_broadcast_or_the_arena():
    backend = _Backend()
    ctx = {"device": "cpu", "backend": backend, "inf_consumer": SimpleNamespace(recv = lambda d: "arena")}
    x = torch.ones(1, 3, 4, dtype = torch.half)
    assert _head_input(ctx, x) is x
    assert _head_input(ctx, {"method": "bcast", "shape": (1, 3, 4), "dtype": torch.half, "src": 0, "tensor": x}) is x
    y = _head_input(ctx, {"method": "bcast", "shape": (1, 3, 4), "dtype": torch.half, "src": 0})
    assert y.shape == (1, 3, 4) and y.dtype == torch.half
    assert backend.calls == [("broadcast", (1, 3, 4), 0)] * 2
    assert _head_input(ctx, {"method": "buffer"}) == "arena"


@pytest.mark.nogpu
def test_topk_broadcasts_a_device_state_and_defers_the_child_acks(monkeypatch):
    monkeypatch.setattr(model_tp, "_dflash_tp_bcast", True)
    sends = []
    m, backend = _target(sends)
    x = torch.tensor([[[1.0, 0.0], [2.0, 0.0]]]).half().as_subclass(_FakeCuda)
    v, i = m.tp_dispatch_lm_head_topk((x, {"head_raw_logits": True}), 2, vocab_size = 8)
    # No arena staging; the child got a shape-only descriptor, the output rank the tensor itself
    assert sends == []
    child, pseudo = m.mp_parent_conn[1], m.mp_parent_conn[0]
    desc = child.sent[0][0]
    assert desc == {"method": "bcast", "shape": (1, 2, 2), "dtype": torch.half, "src": 0}
    assert pseudo.sent[0][0]["tensor"] is not None
    assert backend.calls[0] == ("broadcast", (1, 2, 2), 0)
    # The child's ack is left in flight and drained by the next dispatch
    assert child.reads == 0 and m.tp_pending_acks == [1]
    m.tp_drain_acks()
    assert child.reads == 1 and m.tp_pending_acks == []
    # Output rank's shard: ids 0..3, scores x0 * id -> top-2 per row are ids 3, 2
    assert sorted(i[0, 0].tolist()) == [2, 3] and sorted(v[0, 1].tolist()) == [4.0, 6.0]


@pytest.mark.nogpu
def test_topk_without_broadcast_stages_through_the_arena(monkeypatch):
    monkeypatch.setattr(model_tp, "_dflash_tp_bcast", False)
    sends = []
    m, backend = _target(sends)
    x = torch.tensor([[[1.0, 0.0]]]).half()
    m.tp_dispatch_lm_head_topk((x, {}), 2, vocab_size = 8)
    assert len(sends) == 1 and sends[0] is x
    assert m.mp_parent_conn[1].sent[0][0] == {"method": "buffer", "k": 0}
    assert all(c[0] != "broadcast" for c in backend.calls)
    # Every result read at once, as before
    assert m.mp_parent_conn[1].reads == 1 and m.tp_pending_acks == []


@pytest.mark.nogpu
def test_wait_draft_ids_waits_once():
    class Event:
        n = 0
        def synchronize(self):
            Event.n += 1

    g = object.__new__(Generator)
    g._wait_draft_ids()
    g._draft_ids_pending = Event()
    g._wait_draft_ids()
    g._wait_draft_ids()
    assert Event.n == 1 and g._draft_ids_pending is None


@pytest.mark.nogpu
def test_kv_update_positions_come_from_the_host_when_given():
    assert _row_positions({"cache_seqlens_host": [7, 9], "cache_seqlens": None}) == [7, 9]
    assert _row_positions({"cache_seqlens": torch.tensor([5], dtype = torch.int32)}) == [5]
