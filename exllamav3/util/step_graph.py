"""
Whole-step CUDA graphs for decode-sized forwards: layer split (EXL3_STEP_GRAPH=1) and tensor parallel
(EXL3_TP_STEP_GRAPH=1, native backend), both off by default.

On a slow host the decode step is bound by Python and launch overhead rather than by the GPU: the per-module walk
and its ~6 extension calls per layer cost ~0.5 ms of host time per layer execution on a 1.7 GHz Xeon, against
~0.25-0.3 ms of GPU work (Inkling 2, 48 layer executions per token). This captures each run of graph-safe modules
that share a device (a segment of Model_LSMixin.run_section, or of a tensor-parallel rank's module walk) as one
torch CUDA graph per input signature and replays it, so a step costs a few small input uploads and one graph
launch per device.

How a segment is replayed:
- The modules read their per-step device inputs through get_for_device (block table, sequence lengths, positions,
  recurrent slots, ...) and a few derived uploads (step_input: the sliding-window state lengths). Warmup runs
  record which ones; the capture run finds static device buffers for them already in the forward's dev_cache, so
  the graph reads those, and every replay refills them from the step's params first.
- Host-side branches are frozen in the graph, so everything they depend on is in the graph's key: the shapes and
  dtypes of the input and of every tensor in params, the scalar params, the recurrent slots. Derived inputs carry
  a guard (no sliding-window state shift this step) and a host-side effect to repeat; a step whose guard fails runs
  eagerly.
- Changes the modules make to params (exported states for drafters, the layer instance, ...) are recorded at
  capture and repeated after each replay; the tensors involved live in the graph's pool and are refreshed by it.
- Host-side work a module does next to the kernels it enqueues, other than params changes, registers itself
  during the capture (on_replay) and runs before each replay: the tensor-parallel all-reduce's CPU job queue
  entries (model_tp_backend.TPBackendNative.all_reduce). The collective kernels themselves find their stages in
  device-written counters and capture like any other kernel.
- The extension's own per-module graphs cannot be launched inside a capture (cudaGraphLaunch is not capturable),
  so this mode turns them off (EXL3_GRAPHS=0) and the BC paths run their kernels directly into the step graph.
- Each device captures on a stream of its own: torch's default capture stream belongs to the device that was
  current when the first graph was built, and a capture on that stream records nothing of another device's work.

Segments: consecutive modules on one CUDA device among TransformerBlock (MoE not CPU-offloaded, no QSA attention),
AttnResidual, ExpandBlockStates, RMSNorm, the output Linear and the DFlash2 drafter's blocks; at most
EXL3_STEP_GRAPH_MAX_ROWS (default 16) rows. A capture that fails (a host sync or a pageable upload inside the segment)
marks that key eager for good.
"""
from __future__ import annotations
import os
from collections import OrderedDict
import torch

ls_enabled = os.environ.get("EXL3_STEP_GRAPH", "0") == "1"
tp_enabled = os.environ.get("EXL3_TP_STEP_GRAPH", "0") == "1"
# The input hooks (get_for_device, step_input) are live in either mode
enabled = ls_enabled or tp_enabled
if enabled:
    # Read once by the extension when its first graph object is built: the BC paths must not capture graphs of
    # their own, since launching one inside the step capture is not supported. Inherited by the TP workers
    os.environ["EXL3_GRAPHS"] = "0"

WARMUP = int(os.environ.get("EXL3_STEP_GRAPH_WARMUP", "2"))
MAX_ROWS = int(os.environ.get("EXL3_STEP_GRAPH_MAX_ROWS", "16"))
MAX_GRAPHS = int(os.environ.get("EXL3_STEP_GRAPH_MAX", "8"))       # per segment, least recently used dropped
_verbose = os.environ.get("EXL3_STEP_GRAPH_VERBOSE", "0") != "0"
# EXL3_STEP_GRAPH_ANY_SLOTS=1: key the graphs by the number of recurrent states only, not by their cache slots. For
# models whose captured modules address recurrent state through the slot tensors alone (recurrent_slots*, recorded
# step inputs refilled per replay: Qwen4's GDN, QSA, MoE and hyper-connection blocks; the n-gram layer reads slots on
# the host but is never captured). Without it every new combination of batch slots (agents joining and leaving)
# costs fresh warmups and captures. States whose captured modules read rs.slot on the host declare host_slot = True
# and keep their slots in the key regardless (sliding-window rings: Inkling's layers and the DFlash2 drafter, which
# runs next to a Qwen4 target in the same process); otherwise not for models whose captured blocks read rs.slot on
# the host (Inkling's short-conv layers, DeepSeek-V4)
_any_slots = os.environ.get("EXL3_STEP_GRAPH_ANY_SLOTS", "0") == "1"

# Scalar params that vary per step without reaching a captured kernel: the position scalar when the forward
# carries position tensors (query positions and rope read those)
_VARYING_SCALARS = {"position"}

# EXL3_STEP_GRAPH_HC=1: the hyper-connection stream modules join the segments (ExpandStreams, and a GatedResidual in
# its final-mixer form), so the first block runs graphed with the stream broadcast and the head with the mixer
_hc_capture = os.environ.get("EXL3_STEP_GRAPH_HC", "0") == "1"
# EXL3_STEP_GRAPH_QSA=1: QSA attention blocks join the segments on steps whose whole context stays in the dense
# regime (max(cache_seqlens) + q_len <= the indexer's sparse threshold): there the BC step reads only device-side
# lengths and positions. Past the threshold they join too when the sparse slots read their scan widths and
# positions on the device (EXL3_QSA_DEVICE_SCALARS=1, attention_fn/bc_attn.py), else the segments are cut at the
# QSA blocks again (they run eagerly). Graphs of segments holding QSA blocks are keyed by the regime
_qsa_capture = os.environ.get("EXL3_STEP_GRAPH_QSA", "0") == "1"

_recorder = None
_pools = {}
_streams = {}
_capture_actions = None     # host actions of the capture in progress, see on_replay
_capture_count = 0


class _Recorder:
    """The per-step inputs a segment's modules read during a warmup run"""
    def __init__(self, params: dict):
        self.params = params
        self.inputs = {}        # (params key, device arg) -> None
        self.derived = {}       # dev_cache key -> (device, make(params), guard(params), effect(params))
        self.guard_failed = False


def note_input(input_dict: dict, key, device):
    """get_for_device hook: a params tensor uploaded to (or looked up for) a device"""
    r = _recorder
    if r is not None and input_dict is r.params:
        r.inputs[(key, device)] = None


def step_input(params: dict, key: tuple, device, value, make, guard = None, effect = None) -> torch.Tensor:
    """
    A per-step device input the module derived on the host: value() (a CPU tensor) is uploaded once per forward and
    device under dev_cache[key]. For replays, make(params) rebuilds it from a later step's params, guard(params) ->
    bool says whether that step can replay a captured graph at all (the host-side branch the module took is the one
    the graph froze), and effect(params) repeats the host-side bookkeeping the module did alongside.
    """
    from .device_copy import host_to_device
    cache = params.get("dev_cache")
    if cache is None:
        cache = params["dev_cache"] = {}
    t = cache.get(key)
    if t is None:
        t = cache[key] = host_to_device(value(), device)
    r = _recorder
    if r is not None and params is r.params:
        r.derived[key] = (device, make, guard, effect)
    return t


def fail_guard(params: dict):
    """A module took a host-side branch a graph cannot repeat (e.g. a sliding-window state shift) this step"""
    r = _recorder
    if r is not None and params is r.params:
        r.guard_failed = True


def capturing() -> bool:
    """True while a step graph is being captured: kernels are recorded, not run"""
    return _capture_actions is not None


def capture_id() -> int:
    """Serial number of the capture in progress (or the last one), for callers that batch their on_replay work"""
    return _capture_count


def on_replay(fn):
    """During a capture: fn() is host-side work belonging to the kernels just recorded, to be done before every
    launch of the graph (the capture's own first launch included) instead of now"""
    _capture_actions.append(fn)


def _is_qsa_block(module) -> bool:
    return type(module).__name__ == "TransformerBlock" and \
        getattr(getattr(module, "attn", None), "qsa_indexer", None) is not None


def _capturable(module, qsa: bool = False) -> bool:
    name = type(module).__name__
    if name == "TransformerBlock":
        mlp = getattr(module, "mlp", None)
        if mlp is not None and (getattr(mlp, "cpu_offload", False) or getattr(mlp, "cpu_split_first", None) is not None):
            return False
        # QSA attention (Qwen4): the sparse regime's scan width, query position and the dense/sparse switch are host
        # scalars of the step (BC_Attention.step), baked into the kernels when they run inside a step capture
        # (EXL3_GRAPHS=0) and in no graph key, so replays would attend with a stale selection. Those blocks run
        # eagerly between the captured segments, except on steps where qsa says they are safe (EXL3_STEP_GRAPH_QSA,
        # see _qsa_step)
        return qsa or not _is_qsa_block(module)
    if name == "Linear":
        return bool(module.caps.get("logits_output"))
    if _hc_capture:
        if name == "ExpandStreams":
            return True
        if name == "GatedResidual":
            return not module.use_combine
    # (DFlash2Block: the DFlash2 drafter's layers; DFlash2Selector is an identity in the module walk)
    return name in ("AttnResidual", "ExpandBlockStates", "RMSNorm", "DFlash2Block", "DFlash2Selector")


def _qsa_threshold(model) -> int | None:
    """Smallest sparse threshold among the QSA blocks of the walk, None without any (cached per model)"""
    t = model.__dict__.get("_step_qsa_threshold", ...)
    if t is ...:
        ths = [m.attn.qsa_indexer.sparse_threshold() for m, _, _ in model.fwd_modules if _is_qsa_block(m)]
        t = model.__dict__["_step_qsa_threshold"] = min(ths) if ths else None
    return t


def _qsa_step(model, x: torch.Tensor, params: dict) -> tuple[bool, str | None]:
    """(QSA blocks capturable this step, the regime the step's QSA blocks attend in). The regime test is the one
    Attention.decode_flash_attn and BC_Attention.step make: max(cache_seqlens) + q_len over the threshold is
    sparse"""
    if not _qsa_capture:
        return False, None
    th = _qsa_threshold(model)
    if th is None or x.dim() < 2 or params.get("cache_seqlens") is None:
        return False, None
    from .tensor import get_for_device
    seqlens = get_for_device(params, "cache_seqlens", "cpu")
    if int(seqlens.max()) + x.shape[1] <= th:
        return True, "qsa_dense"
    from ..modules.attention_fn.bc_attn import qsa_device_scalars
    return qsa_device_scalars, "qsa_sparse"


def _holds_qsa(model, i: int, j: int) -> bool:
    cache = model.__dict__.setdefault("_step_qsa_ranges", {})
    r = cache.get((i, j))
    if r is None:
        r = cache[(i, j)] = any(_is_qsa_block(model.fwd_modules[k][0]) for k in range(i, j))
    return r


def segments(model, a: int, b: int, qsa: bool = False) -> list[tuple[int, int, bool]]:
    """fwd_modules[a:b] cut into (start, end, capturable) runs, cached per range. model: anything with a
    fwd_modules list of (module, layer instance, module index) and a __dict__ for the graph state. qsa: QSA blocks
    are capturable this step (_qsa_step)"""
    cache = model.__dict__.setdefault("_step_segments", {})
    segs = cache.get((a, b, qsa))
    if segs is None:
        segs = []
        mods = model.fwd_modules
        def cap_at(k):
            m = mods[k][0]
            return _capturable(m, qsa) and m.device is not None and torch.device(m.device).type == "cuda"
        i = a
        while i < b:
            cap = cap_at(i)
            j = i + 1
            if cap:
                while j < b and cap_at(j) and mods[j][0].device == mods[i][0].device:
                    j += 1
                cap = j - i >= 2
            else:
                while j < b and not cap_at(j):
                    j += 1
            if segs and not cap and not segs[-1][2]:
                segs[-1] = (segs[-1][0], j, False)
            else:
                segs.append((i, j, cap))
            i = j
        cache[(a, b, qsa)] = segs
    return segs


def _sig(v):
    if isinstance(v, torch.Tensor):
        return ("T", tuple(v.shape), v.dtype, str(v.device))
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (set, frozenset)):
        return ("S", frozenset(v))
    if isinstance(v, (list, tuple)):
        if v and all(hasattr(e, "slot") for e in v):
            if _any_slots and not any(getattr(e, "host_slot", False) for e in v):
                return ("RS", len(v))
            return ("RS", tuple(e.slot for e in v))
        return ("L", tuple(_sig(e) for e in v))
    return ("O", id(v))


def _key(x: torch.Tensor, params: dict, a: int, b: int):
    has_pos = params.get("positions") is not None or params.get("position_ids") is not None
    items = []
    for k in sorted(params, key = str):
        if k == "dev_cache" or k == "layer_instance" or k == "resid_defer":
            continue
        if has_pos and k in _VARYING_SCALARS:
            continue
        items.append((k, _sig(params[k])))
    return (a, b, tuple(x.shape), x.dtype, tuple(items))


def _key_diff(new, old) -> str:
    """What sets a new key apart from the segment's previous one (EXL3_STEP_GRAPH_VERBOSE)"""
    if old is None:
        return "first"
    out = []
    if new[2:4] != old[2:4]:
        out.append(f"input {new[2]} {new[3]} (was {old[2]} {old[3]})")
    n, o = dict(new[4]), dict(old[4])
    for k in sorted(set(n) | set(o), key = str):
        if n.get(k, "<absent>") != o.get(k, "<absent>"):
            out.append(f"{k}: {str(n.get(k, '<absent>'))[:80]} (was {str(o.get(k, '<absent>'))[:80]})")
    return "; ".join(out)


class _Entry:
    def __init__(self):
        self.runs = 0
        self.failed = False
        self.graph = None
        self.static_x = None
        self.out = None
        self.inputs = None      # [(params key, device buffer, pinned staging or None)]
        self.derived = None     # [(dev_cache key, device buffer, staging, make, guard, effect)]
        self.effects = None     # [(params key, kind, value)]
        self.host = None        # [fn()] host actions before each launch (on_replay)


class _Segment:
    def __init__(self):
        self.entries = OrderedDict()


def run(model, x: torch.Tensor, params: dict, a: int, b: int, run_range, on_segment = None) -> torch.Tensor:
    """Forward fwd_modules[a:b] of a decode step through the step graphs; run_range(x, params, i, j) runs modules
    eagerly. on_segment(x, i, j), if given, sees the output of each segment that ran as a graph"""
    global _recorder
    rows = x.shape[0] * x.shape[1] if x.dim() >= 2 else 0
    if rows == 0 or rows > MAX_ROWS:
        return run_range(x, params, a, b)
    segs_state = model.__dict__.setdefault("_step_graph_state", {})
    qsa_cap, qsa_regime = _qsa_step(model, x, params)
    # (a segment range common to both cuts holds no QSA block, so its graphs serve either regime; one with QSA
    # blocks keys its graphs by the regime)
    for i, j, cap in segments(model, a, b, qsa_cap):
        if not cap:
            x = run_range(x, params, i, j)
            continue
        first = model.fwd_modules[i][0]
        x = first.prepare_for_device(x, params)
        key = _key(x, params, i, j)
        if qsa_regime is not None and _holds_qsa(model, i, j):
            key = key + (qsa_regime,)
        seg = segs_state.setdefault((i, j), _Segment())
        e = seg.entries.get(key)
        if e is None:
            if _verbose:
                last = next(reversed(seg.entries)) if seg.entries else None
                print(f" -- step graph: segment {i}..{j} new key: {_key_diff(key, last)}", flush = True)
            e = seg.entries[key] = _Entry()
            if len(seg.entries) > MAX_GRAPHS:
                seg.entries.popitem(last = False)
        seg.entries.move_to_end(key)
        if e.failed:
            x = run_range(x, params, i, j)
        elif e.graph is not None:
            if all(g is None or g(params) for _, _, _, _, g, _ in e.derived):
                x = _replay(e, x, params)
                if on_segment is not None:
                    on_segment(x, i, j)
            else:
                x = run_range(x, params, i, j)
        elif e.runs < WARMUP:
            # With a dev_cache of its own, as in the capture run: the recording must see every input the segment
            # reads, not only those no earlier module of the step uploaded already
            rec = _Recorder(params)
            dev_cache_outer = params.get("dev_cache")
            params["dev_cache"] = {}
            _recorder = rec
            try:
                x = run_range(x, params, i, j)
            finally:
                _recorder = None
                params["dev_cache"] = dev_cache_outer if dev_cache_outer is not None else {}
            if rec.guard_failed:
                continue
            e.runs += 1
            e.inputs = rec.inputs
            e.derived = rec.derived
        else:
            x, graphed = _capture(e, x, params, i, j, run_range, key)
            if graphed and on_segment is not None:
                on_segment(x, i, j)
    return x


def _stage(buf: torch.Tensor, host: torch.Tensor | None, v: torch.Tensor):
    """Refill a static input: host sources through a pinned staging buffer, so the upload is asynchronous (a
    pageable source would hold the host until the stream drains). The generator syncs every iteration, so a
    staging buffer is never refilled while its previous upload is pending"""
    if host is not None and v.device.type == "cpu":
        host.copy_(v)
        v = host
    buf.copy_(v, non_blocking = True)


def _static(v: torch.Tensor, device):
    buf = torch.empty(v.shape, dtype = v.dtype, device = device)
    host = torch.empty(v.shape, dtype = v.dtype, pin_memory = True) if v.device.type == "cpu" else None
    _stage(buf, host, v)
    return buf, host


def _replay(e: _Entry, x: torch.Tensor, params: dict) -> torch.Tensor:
    e.static_x.copy_(x)
    for k, buf, host in e.inputs:
        _stage(buf, host, params[k])
    for _, buf, host, make, _, effect in e.derived:
        _stage(buf, host, make(params))
        if effect is not None:
            effect(params)
    for fn in e.host:
        fn()
    e.graph.replay()
    _apply_effects(e, params)
    return e.out


def _apply_effects(e: _Entry, params: dict):
    for k, kind, v in e.effects:
        if kind == "set":
            # (a fresh copy of a list or dict per step: later modules may add to it)
            params[k] = list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v
        elif kind == "extend":
            params.setdefault(k, []).extend(v)
        elif kind == "del":
            params.pop(k, None)


def _capture_stream(dev: torch.device) -> torch.cuda.Stream:
    s = _streams.get(dev.index)
    if s is None:
        s = _streams[dev.index] = torch.cuda.Stream(device = dev)
    return s


def _capture(e: _Entry, x: torch.Tensor, params: dict, i: int, j: int, run_range, key) -> tuple[torch.Tensor, bool]:
    """Capture the segment and run this step through the graph: (output, True), or (output, False) after an
    eager run when the capture failed"""
    global _recorder, _capture_actions, _capture_count
    dev = x.device
    # Static buffers for the recorded per-step inputs, filled for this step, and a dev_cache holding only them for
    # the capture run: anything else uploaded or derived before this segment belongs to this step alone
    dev_cache_outer = params.get("dev_cache")
    dc = {}
    inputs = []
    for (k, d) in e.inputs:
        v = params.get(k)
        if not isinstance(v, torch.Tensor):
            continue
        buf, host = _static(v, d)
        dc[(id(v), d)] = (v, buf)
        inputs.append((k, buf, host))
    derived = []
    for kk, (d, make, guard, effect) in e.derived.items():
        buf, host = _static(make(params), d)
        dc[kk] = buf
        derived.append((kk, buf, host, make, guard, effect))
    e.static_x = x.clone()
    before = {k: (v, len(v) if isinstance(v, list) else None) for k, v in params.items()}
    params["dev_cache"] = dc
    pool = _pools.get(dev.index)
    if pool is None:
        pool = _pools[dev.index] = torch.cuda.graph_pool_handle()
    g = torch.cuda.CUDAGraph()
    rec = _Recorder(params)
    actions = []
    try:
        torch.cuda.synchronize(dev)
        with torch.cuda.device(dev):
            _recorder = rec
            _capture_actions = actions
            _capture_count += 1
            try:
                with torch.cuda.graph(g, pool = pool, stream = _capture_stream(dev), capture_error_mode = "thread_local"):
                    out = run_range(e.static_x, params, i, j)
            finally:
                _recorder = None
                _capture_actions = None
        if rec.guard_failed:
            raise RuntimeError("host-side branch (guard) taken during the capture run")
        extra = (set(rec.inputs) - set(e.inputs)) | (set(rec.derived) - set(e.derived))
        if extra:
            raise RuntimeError(f"step inputs differ from the warmup runs: {sorted(map(str, extra))}")
    except Exception as ex:
        e.failed = True
        if _verbose:
            print(f" -- step graph: segment {i}..{j} stays eager: {type(ex).__name__}: {str(ex)[:300]}", flush = True)
        # Undo the capture run's changes to params and run the step eagerly
        for k in list(params):
            if k not in before:
                del params[k]
        for k, (v, n) in before.items():
            params[k] = v
            if n is not None:
                del v[n:]
        params["dev_cache"] = dev_cache_outer if dev_cache_outer is not None else {}
        return run_range(x, params, i, j), False
    # What the modules did to params, repeated after each replay
    effects = []
    for k, v in params.items():
        if k == "dev_cache":
            continue
        if k not in before:
            effects.append((k, "set", list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v))
        else:
            v0, n = before[k]
            if v is not v0:
                effects.append((k, "set", v))
            elif n is not None and len(v) > n:
                effects.append((k, "extend", list(v[n:])))
    for k in before:
        if k not in params:
            effects.append((k, "del", None))
    params["dev_cache"] = dev_cache_outer if dev_cache_outer is not None else {}
    e.graph, e.out, e.inputs, e.derived, e.effects, e.host = g, out, inputs, derived, effects, actions
    if _verbose:
        print(f" -- step graph: captured segment {i}..{j} on {dev} rows {x.shape[0] * x.shape[1]}: "
              f"{len(inputs)} inputs, {len(derived)} derived, {len(actions)} host actions, "
              f"effects {[k for k, _, _ in effects]}", flush = True)
    # The capture ran no kernels: run the step through the graph. The params effects already happened
    for *_, effect in derived:
        if effect is not None:
            effect(params)
    for fn in actions:
        fn()
    e.static_x.copy_(x)
    g.replay()
    return out, True
