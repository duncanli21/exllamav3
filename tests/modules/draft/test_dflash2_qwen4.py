"""
DFlash2 on a gated-residual hyper-connection target (Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-Dflash2): tap id i reads the
input of layer i + 1 as that layer's attention site collapses the streams (llama.cpp #33695, attn_mix.cur), not the
stream mean of layer i's output. hc_tap "stream_mean" keeps the latter (upstream exllamav3) for A/B runs.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture.dflash2 import DFlash2Model
from exllamav3.modules import GatedResidual
from exllamav3.modules.transformer import TransformerBlock

IDS = [19, 23, 27, 31, 35]


class _Target:
    # (attach_to keeps a weak reference)
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _qwen4_target(num_layers = 40):
    site = object.__new__(GatedResidual)
    blocks = [SimpleNamespace(attn_hc = site, layer_idx = i) for i in range(num_layers)]
    modules = [SimpleNamespace(), SimpleNamespace()] + blocks + [SimpleNamespace(), SimpleNamespace()]
    config = SimpleNamespace(vocab_size = 248320, hidden_size = 2048, num_hidden_layers = num_layers)
    return _Target(config = config, modules = modules, logit_layer_idx = len(modules) - 1, loaded_tp = False)


def _drafter(ids, hc_tap = "attn_mix"):
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(vocab_size = 248320, hidden_size = 2048, mask_token_id = 248077,
                                   target_layer_ids = ids, hc_tap = hc_tap)
    model.draft_verifier_params = {"export_state_layers": set(ids)}
    model.input_layer = SimpleNamespace(embed_modules = 1)
    return model


@pytest.mark.nogpu
def test_qwen4_taps_read_the_next_layers_attention_input():
    model = _drafter(IDS)
    model.attach_to(_qwen4_target())
    assert model.draft_verifier_params == {"export_state_attn_in": {20, 24, 28, 32, 36}}
    assert model.input_layer.embed_modules == 1


@pytest.mark.nogpu
def test_stream_mean_keeps_the_layer_outputs():
    model = _drafter(IDS, hc_tap = "stream_mean")
    model.attach_to(_qwen4_target())
    assert model.draft_verifier_params == {"export_state_layers": set(IDS)}


@pytest.mark.nogpu
def test_last_layer_has_no_attention_input_to_tap():
    with pytest.raises(ValueError, match = "last layer"):
        _drafter([19, 39]).attach_to(_qwen4_target())


@pytest.mark.nogpu
def test_reattaching_drops_the_other_tap_kind():
    model = _drafter(IDS)
    model.attach_to(_qwen4_target())
    model.config.hc_tap = "stream_mean"
    model.attach_to(_qwen4_target())
    assert model.draft_verifier_params == {"export_state_layers": set(IDS)}


class _Site:
    """Stands in for a GatedResidual site: collapses the streams to a fixed half tensor held in a reused workspace"""
    def __init__(self, ws):
        self.ws = ws

    def __bool__(self):
        return True

    def mix_norm(self, x, params, norm):
        self.ws.copy_(x.mean(dim = 2).half() + 1.0)
        return None, None, self.ws, False

    def apply_(self, x, y, post, comb, params):
        x += y.float().unsqueeze(2)
        return x


class _Attn:
    device = "cpu"

    def forward(self, y, params):
        return y.float() * 2.0


def _block(layer_idx, ws):
    block = object.__new__(TransformerBlock)
    block.__dict__.update(
        layer_idx = layer_idx, attn = _Attn(), attn_hc = _Site(ws), attn_norm = None, attn_post_norm = None,
        mlp = None, mlp_hc = None, mlp_norm = None, mlp_post_norm = None, attn_resid_scalar = None,
        mlp_resid_scalar = None, layer_scalar_f = None, out_dtype = None, device = "cpu",
    )
    return block


@pytest.mark.nogpu
def test_block_exports_its_attention_input_as_a_copy():
    ws = torch.empty((1, 3, 8), dtype = torch.half)
    blocks = [_block(i, ws) for i in range(3)]
    params = {"export_state_attn_in": {1, 2}}
    x = torch.randn((1, 3, 4, 8))
    expected = []
    for b in blocks:
        if b.layer_idx in params["export_state_attn_in"]:
            expected.append(x.mean(dim = 2).half() + 1.0)
        x = b.forward(x, params)
    states = params["export_states"]
    assert len(states) == 2
    # The workspace was overwritten by the later sites; the exports kept their own values
    for s, e in zip(states, expected):
        assert s.data_ptr() != ws.data_ptr()
        torch.testing.assert_close(s, e)


@pytest.mark.nogpu
def test_any_slots_keeps_the_slots_of_sliding_window_rings(monkeypatch):
    # The drafter's SWA rings are addressed through a block table built from rs.slot on the host: a step graph
    # captured for one slot must not replay for another, even with EXL3_STEP_GRAPH_ANY_SLOTS (which the Qwen4
    # target's GDN/QSA states allow)
    from exllamav3.util import step_graph
    from exllamav3.modules.sliding_attn import SWAState
    monkeypatch.setattr(step_graph, "_any_slots", True)
    gdn = [SimpleNamespace(slot = 3)]
    assert step_graph._sig(gdn) == step_graph._sig([SimpleNamespace(slot = 5)]) == ("RS", 1)
    ring = object.__new__(SWAState)
    ring.slot = 3
    other = object.__new__(SWAState)
    other.slot = 5
    assert step_graph._sig([ring]) == ("RS", (3,))
    assert step_graph._sig([ring]) != step_graph._sig([other])
