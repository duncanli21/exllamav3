"""
DFlash2 on a looped target (Inkling 2 Mini): taps counted in layer executions map to the same (layer, instance)
exports as the built-in Inkling2 drafter, ending at the final norm; the anchor and mask tokens go through the
target's embedding norm; and a drafter trained with the softcap after the selector correction
(selector_softcap_mode "after_correction") walks the uncapped logits. A head that caps its own output hands its logits
over uncapped, so they're capped once, by the drafter's rule.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.architecture.dflash2 import DFlash2Model
from exllamav3.architecture.inkling2_loop_mtp import inkling2_tap_exports
from exllamav3.modules import RMSNorm
from exllamav3.modules.arch_specific.dflash import DFlashInputLayer
from exllamav3.modules.arch_specific.dflash2 import DFlash2Selector

# Inkling 2 Mini: 24 layers, layers 6..17 run three times
VISITS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))


def _norm(key):
    norm = object.__new__(RMSNorm)
    norm.key = key
    return norm


class _Target:
    # (attach_to keeps a weak reference)
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _looped_target():
    head = SimpleNamespace(softcap = 30.0, sparse_head = None)
    modules = [SimpleNamespace(), _norm("model.llm.embed_norm"), SimpleNamespace(), _norm("model.llm.norm"), head]
    config = SimpleNamespace(
        vocab_size = 201024, hidden_size = 2304, num_hidden_layers = 24, loop_layer_map = lambda: VISITS)
    return _Target(config = config, modules = modules, logit_layer_idx = 4, loaded_tp = False)


def _drafter(ids):
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(vocab_size = 201024, hidden_size = 2304, mask_token_id = 200056,
                                   target_layer_ids = ids)
    model.draft_verifier_params = {"export_state_layers": set(ids)}
    model.input_layer = SimpleNamespace(embed_modules = 1)
    return model


@pytest.mark.nogpu
def test_inkling_dflash2_taps_match_the_builtin_drafter():
    # Inkling-2-Mini-DFlash2's target_layer_ids, the same as the model's own MTP head
    ids = [5, 23, 41, 48]
    assert len(VISITS) == 48
    assert inkling2_tap_exports(VISITS, ids) == [(4, 0), (10, 1), (16, 2)]

    model = _drafter(ids)
    target = _looped_target()
    model.attach_to(target)

    assert model.draft_verifier_params["export_state_layers"] == {(4, 0), (10, 1), (16, 2)}
    assert model.draft_verifier_params["export_state_norm_keys"] == {"model.llm.norm"}
    assert model.input_layer.embed_modules == 2
    assert model.attached_model() is target


@pytest.mark.nogpu
def test_looped_target_without_an_embedding_norm_is_refused():
    target = _looped_target()
    target.modules[1] = SimpleNamespace()
    with pytest.raises(ValueError, match = "embedding norm"):
        _drafter([5, 23, 41, 48]).attach_to(target)


@pytest.mark.nogpu
def test_plain_target_keeps_layer_indices():
    target = _looped_target()
    target.config.loop_layer_map = lambda: None
    model = _drafter([1, 3])
    model.attach_to(target)
    assert model.draft_verifier_params == {"export_state_layers": {1, 3}}
    assert model.input_layer.embed_modules == 1
    with pytest.raises(ValueError, match = "outside the target"):
        _drafter([1, 30]).attach_to(target)


@pytest.mark.nogpu
def test_reattaching_to_a_plain_target_drops_the_loop_settings():
    model = _drafter([5, 23])
    model.config.target_layer_ids = [5, 23, 41, 48]
    model.attach_to(_looped_target())
    assert model.input_layer.embed_modules == 2
    plain = _looped_target()
    plain.config.loop_layer_map = lambda: None
    plain.config.num_hidden_layers = 64
    model.attach_to(plain)
    assert model.draft_verifier_params == {"export_state_layers": {5, 23, 41, 48}}
    assert model.input_layer.embed_modules == 1


@pytest.mark.nogpu
def test_input_layer_runs_the_target_embedding_modules():
    moved = []

    class Module:
        def prepare_for_device(self, x, params):
            moved.append(type(self).__name__)
            return x

    class Scale(Module):
        def __init__(self, f):
            self.f = f

        def forward(self, x, params):
            return x * self.f

    class Embedding(Module):
        def forward(self, ids, params):
            return ids.unsqueeze(-1).float()

    target = SimpleNamespace(loaded_tp = False, modules = [Embedding(), Scale(10.0), Scale(100.0)])
    layer = object.__new__(DFlashInputLayer)
    layer.native_draft_len = 2
    layer.mask_token_id = 9
    layer.input_embedding_scale = 1.0
    layer.attached_model = lambda: target

    assert DFlashInputLayer.forward(layer, torch.tensor([[3]]), {}).tolist() == [[[3.0], [9.0]]]
    assert moved == []
    # With the embedding norm, each module takes its input over to its own device
    layer.embed_modules = 2
    assert DFlashInputLayer.forward(layer, torch.tensor([[3]]), {}).tolist() == [[[30.0], [90.0]]]
    assert moved == ["Embedding", "Scale"]


class _Projection:
    def forward(self, hidden, params):
        return torch.ones((*hidden.shape[:-1], 1), device = hidden.device)


def _selector():
    selector = object.__new__(DFlash2Selector)
    selector.top_k = 2
    selector.hidden_proj = _Projection()
    # Following token 0, the correction favours token 2 by 3.0; following token 1 or 2, nothing
    selector.pred_codebook = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    selector.succ_codebook = torch.tensor([[0.0], [0.0], [3.0], [0.0]])
    return selector


@pytest.mark.nogpu
def test_softcap_after_the_correction_changes_the_path():
    # Uncapped (after the correction): 7.0 vs 3.5 + 3.0, token 1. Capped before it: ~2.0 vs ~1.88 + 3.0, token 2
    selector = _selector()
    raw = torch.tensor([[[0.0, 7.0, 3.5, -9.0]]])
    hidden, anchor = torch.zeros(1, 1, 4), torch.tensor([0])
    after, _ = selector.walk_block(hidden, raw, anchor)
    before, _ = selector.walk_block(hidden, raw, anchor, softcap = 2.0)
    assert after.tolist() == [[0, 1]]
    assert before.tolist() == [[0, 2]]


class _CappingHead:
    # Caps its own output unless asked for raw logits, as Linear does with head_raw_logits
    softcap = 30.0
    sparse_head = None

    def prepare_for_device(self, state, params):
        return state

    def forward(self, state, params):
        self.params = params
        raw = torch.full((1, 3, 8), 45.0)
        return raw if params.get("head_raw_logits") else torch.tanh(raw / 30.0) * 30.0


class _RecordingSelector:
    device = torch.device("cpu")

    def walk_block(self, hidden, logits, anchor, return_confidence = False, **kwargs):
        self.logits, self.kwargs = logits, kwargs
        return torch.tensor([[1, 2, 3]]), torch.tensor([[0.0, 45.0, -45.0]]) if return_confidence else None


def _sampling_drafter(mode, cap):
    head = _CappingHead()
    target = SimpleNamespace(
        loaded_tp = False, logit_layer_idx = 0, modules = [head],
        config = SimpleNamespace(vocab_size = 8, unpadded_vocab_size = 6),
    )
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = cap,
                                   selector_softcap_mode = mode)
    model.attached_model = lambda: target
    model.selector = _RecordingSelector()
    return model, head


@pytest.mark.nogpu
def test_after_correction_takes_raw_head_logits_and_caps_the_confidence():
    model, head = _sampling_drafter("after_correction", 30.0)
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "export_draft_conf": True}

    ids = DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)

    assert ids.tolist() == [[1, 2, 3]]
    # The head's own cap is skipped and the walk gets no cap either; padding columns aren't candidates
    assert head.params["head_raw_logits"] is True
    assert "head_raw_logits" not in params
    torch.testing.assert_close(model.selector.logits, torch.full((1, 2, 8), 45.0))
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 0.0}
    expected = torch.tanh(torch.tensor([[0.0, 45.0, -45.0]]) / 30.0) * 30.0
    torch.testing.assert_close(params["draft_conf"], expected)


@pytest.mark.nogpu
def test_before_correction_caps_once_by_the_drafters_rule():
    # A drafter with its own cap: raw head logits, capped once in the selector's top-k
    model, head = _sampling_drafter("before_correction", 30.0)
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]])})
    assert head.params["head_raw_logits"] is True
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 30.0}

    # Without one: the head's output as it is
    model, head = _sampling_drafter("before_correction", 0.0)
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]])})
    assert not head.params.get("head_raw_logits")
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 0.0}


@pytest.mark.nogpu
def test_tp_embedding_runs_the_target_embedding_modules():
    # Tensor-parallel target: the output rank runs the table, then the embedding norm on its own params
    from exllamav3.model.model_tp_fn import mp_model_forward_embedding
    seen = []

    class Table:
        def forward(self, ids, params):
            seen.append(("table", params))
            return ids.unsqueeze(-1).float()

    class Norm:
        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            seen.append(("norm", params))
            return x * 10.0

    class Consumer:
        def recv(self, x):
            return x

    ctx = {"inf_consumer": Consumer(), "modules": [Table(), Norm(), Norm()]}
    ids = torch.tensor([[3, 9]])
    params = {"cache": "draft"}
    assert mp_model_forward_embedding(ctx, ids, params).tolist() == [[[3.0], [9.0]]]
    assert mp_model_forward_embedding(ctx, ids, params, 2).tolist() == [[[30.0], [90.0]]]
    assert seen[-2:] == [("table", params), ("norm", {})]


@pytest.mark.nogpu
def test_tp_target_takes_raw_head_logits_over_the_unpadded_vocabulary():
    calls = {}

    class Producer:
        def send(self, x):
            return x

    def topk(args, top_k, **kwargs):
        calls.update(args = args, top_k = top_k, **kwargs)
        return torch.zeros(1, 2, top_k), torch.zeros(1, 2, top_k, dtype = torch.long)

    target = SimpleNamespace(
        loaded_tp = True, tp_producer = Producer(), tp_dispatch_lm_head_topk = topk,
        config = SimpleNamespace(vocab_size = 8, unpadded_vocab_size = 6),
    )

    class Selector:
        device = torch.device("cpu")
        top_k = 2

        def walk_candidates(self, hidden, unary, cands, anchor, return_confidence = False):
            return torch.tensor([[1, 2, 3]]), torch.tensor([[0.0, 45.0, -45.0]]) if return_confidence else None

    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = 30.0,
                                   selector_softcap_mode = "after_correction")
    model.attached_model = lambda: target
    model.selector = Selector()
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "export_draft_conf": True}
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)
    assert calls["args"][1] == {"head_raw_logits": True}
    assert calls["softcap"] == 0.0 and calls["vocab_size"] == 6 and calls["top_k"] == 2
    expected = torch.tanh(torch.tensor([[0.0, 45.0, -45.0]]) / 30.0) * 30.0
    torch.testing.assert_close(params["draft_conf"], expected)
