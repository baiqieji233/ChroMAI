"""Replay incremental FP32 decoding with the same layers as eager inference."""
import json
import threading

import torch

_SHORT_PREFIX = 12


class _StepGraph:
    """The graph owns scratch space. Every branch keeps its own authoritative KV."""

    def __init__(self, layers, x, condition, beats, audio, state, tile, capacity, slots=1):
        self.layers = layers
        self.capacity = capacity
        self.slots = slots
        self.tail_slots = 0
        self.tail_token = None
        self.tail_length = 0
        self.x = x.new_zeros((1, slots, x.size(-1)))
        self.condition = torch.empty_like(condition)
        self.beats = beats.new_zeros((1, slots))
        self.mask = torch.zeros(1, capacity, dtype=torch.bool, device=x.device)
        attn = layers[0].self_attention
        self.history = x.new_zeros((len(layers), 2, 1, attn.heads, capacity, attn.dim))
        # Scratch prefix keys may be normalized. Branch-owned storage and the
        # appended key returned to eager fallback must always remain raw.
        self.unit = all(layer.self_attention.normalization == 'qk_rms_v1' for layer in layers)
        self.reuse_audio = self.unit and slots == 1 and getattr(layers[0], 'implicit_causal', False)
        self.raw_tail = x.new_empty((len(layers), 1, attn.heads, slots, attn.dim)) if self.unit else None
        self.audio = {'local': self.x.transpose(0, 1)}
        self.groups = 0
        if slots > 1:
            # One local audio row per query. Adjacent tokens may straddle
            # audio tiles, even when their timing is shared across candidates.
            index = torch.arange(slots, device=x.device)
            self.groups = index, index[:, None], torch.ones((slots, 1), dtype=torch.bool, device=x.device)
        self.memories = []
        for i, (layer, live) in enumerate(zip(layers, state['layers'])):
            memory = dict(self_kv_storage=tuple(self.history[i].unbind(0)),
                          audio_keys_normalized=self.reuse_audio)
            if self.unit:
                memory['raw_tail'] = self.raw_tail[i]
            local = layer.local_memory(audio, live)
            memory['local_kv'] = tuple(v.new_empty((slots, *v.shape[1:])) for v in local)
            if layer.song_attention is not None:
                memory['song_kv'] = tuple(torch.empty_like(v) for v in layer.song_memory(audio, live))
            self.memories.append(memory)
        for name in ('local_mask', 'local_beats', 'song_mask', 'song_beats'):
            if name in audio:
                value = audio[name]
                self.audio[name] = (value.new_empty((slots, *value.shape[1:])) if name.startswith('local')
                                    else torch.empty_like(value))
        self.local_source = self.song_source = None
        self.local_mask = self.local_clock = self.song_mask = self.song_clock = None
        self.tile = None
        self._inputs(x, condition, beats, audio, state, tile)
        self.mask[:, -slots:] = True
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward()
        torch.cuda.current_stream(x.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()

    def _inputs(self, x, condition, beats, audio, state, tile):
        from .model import _rms_unit
        self.x[:, :x.size(1)].copy_(x)
        self.condition.copy_(condition)
        self.beats[:, :x.size(1)].copy_(beats)
        if (self.local_source is not audio['local'] or self.tile != tile
                or self.local_mask is not audio['local_mask'] or self.local_clock is not audio['local_beats']):
            if self.slots > 1:
                indices = torch.tensor((*tile, *((tile[-1],) * (self.slots-len(tile)))),
                                       device=x.device, dtype=torch.long)
            def read_tile(dst, src):
                if self.slots == 1:
                    dst.copy_(src[tile:tile+1])
                else:
                    torch.index_select(src, 0, indices, out=dst)
            for layer, fixed, live in zip(self.layers, self.memories, state['layers']):
                for i, (dst, src) in enumerate(zip(fixed['local_kv'], layer.local_memory(audio, live))):
                    if self.reuse_audio and i == 0:
                        dst.copy_(_rms_unit(src[tile:tile+1]))
                    else:
                        read_tile(dst, src)
            for key in ('local_mask', 'local_beats'):
                read_tile(self.audio[key], audio[key])
            self.local_source, self.tile = audio['local'], tile
            self.local_mask, self.local_clock = audio['local_mask'], audio['local_beats']
        if (self.song_source is not audio['song'] or self.song_clock is not audio.get('song_beats')
                or self.song_mask is not audio['song_mask']):
            for layer, fixed, live in zip(self.layers, self.memories, state['layers']):
                if layer.song_attention is not None:
                    for i, (dst, src) in enumerate(zip(fixed['song_kv'], layer.song_memory(audio, live))):
                        dst.copy_(_rms_unit(src) if self.reuse_audio and i == 0 else src)
            for key in ('song_mask', 'song_beats'):
                if key in self.audio:
                    self.audio[key].copy_(audio[key])
            self.song_source, self.song_clock = audio['song'], audio.get('song_beats')
            self.song_mask = audio['song_mask']

    def _forward(self):
        x = self.x
        geometry = None
        if self.reuse_audio:
            # Each layer learns its own penalty, but the clock differences
            # are identical. The graph refreshes them for each real beat.
            local = self.layers[0].local_attention.beat_features(self.beats, self.audio['local_beats'])
            song = None
            if len(self.layers) > 1 and hasattr(self.layers[1].song_attention, 'relative_beat'):
                song = self.layers[1].song_attention.beat_features(self.beats, self.audio['song_beats'])
            geometry = self.audio['local_mask'], local, song
        for layer, fixed in zip(self.layers, self.memories):
            # The last slots hold this suffix. Prefix holes and unused suffix
            # slots stay masked. No padding is ever appended to live history.
            state = dict(fixed, self_kv=tuple(v[..., :-self.slots, :] for v in fixed['self_kv_storage']))
            x = layer(x, self.condition, self.mask, self.beats, self.audio, state=state, groups=self.groups,
                      beat_geometry=geometry)
        if self.unit:
            self.history[:, 0, ..., -self.slots:, :].copy_(self.raw_tail)
        return x

    def _live_storage(self, state, past, length):
        packed = state.get('packed_cuda_kv')
        first = state['layers'][0]
        if (packed is None or packed.size(-2) < length
                or first['self_kv_storage'][0].data_ptr() != packed.data_ptr()):
            packed = torch.empty_like(self.history)
            for i, live in enumerate(state['layers']):
                buffers = tuple(packed[i].unbind(0))
                for buf, old in zip(buffers, live['self_kv']):
                    buf[..., :past, :].copy_(old)
                live['self_kv_storage'] = buffers
                live['self_kv'] = tuple(buf[..., :past, :] for buf in buffers)
            state['packed_cuda_kv'] = packed
        return packed

    def run(self, x, condition, beats, mask, audio, state, tile):
        past = state['length']
        count = x.size(1)
        current = slice(self.capacity - self.slots, self.capacity - self.slots + count)
        self._inputs(x, condition, beats, audio, state, tile)
        packed = self._live_storage(state, past, past+count)
        # A straight continuation already has all but the last token in scratch.
        # On a branch change, prefill or rewind the branch storage is authoritative.
        continuing = (self.tail_token is not None and self.tail_token is state.get('cuda_graph_tail')
                      and self.tail_length == past)
        begin = past - self.tail_slots if continuing else 0
        if self.unit:
            from .model import _rms_unit
            keys = packed[:, 0, ..., begin:past, :]
            self.history[:, 0, ..., begin:past, :].copy_(_rms_unit(keys))
            self.history[:, 1, ..., begin:past, :].copy_(packed[:, 1, ..., begin:past, :])
        else:
            self.history[..., begin:past, :].copy_(packed[..., begin:past, :])
        self.mask.zero_()
        self.mask[:, :past].copy_(mask[:, :past])
        self.mask[:, current].copy_(mask[:, past:])
        self.graph.replay()
        packed[..., past:past+count, :].copy_(self.history[..., current, :])
        self.tail_token = state['cuda_graph_tail'] = object()
        self.tail_length, self.tail_slots = past + count, count
        for live in state['layers']:
            live['self_kv'] = tuple(buf[..., :past+count, :] for buf in live['self_kv_storage'])
        return self.output[:, :count]


class _HistoryGraph:
    """Replay one causal feature step. Only the previous row is an input.

    Scratch holds two rows for the captured code. The full per-branch history
    remains authoritative across speculative drafts, context refresh and rewind.
    """
    def __init__(self, function, inputs, state, start):
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        self.position = torch.empty(1, dtype=torch.long, device=inputs[0].device)
        self.rows = {name: value.new_empty((1, 2, *value.shape[2:])) for name, value in state.items()}
        self._load(inputs, state, start)
        stream = torch.cuda.Stream(device=inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            # Eager execution uses the actual branch and absolute position. It
            # may fill the next unused slot, just as the decoder validation does.
            reference = dict(state)
            expected = function(inputs, reference, start)
            expected_rows = [reference[key][:, start:start+1].clone() for key in self.rows]
            function(self.inputs, self.rows, 1, self.position)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = function(self.inputs, self.rows, 1, self.position)
        self.graph.replay()

        def tensors(value):
            return (value,) if isinstance(value, torch.Tensor) else tuple(value)
        actual = (*tensors(self.output), *(pair[:, 1:2] for pair in self.rows.values()))
        expected = (*tensors(expected), *expected_rows)
        if not all(torch.allclose(a, b, rtol=2e-5, atol=2e-5) if a.is_floating_point()
                   else torch.equal(a, b) for a, b in zip(actual, expected)):
            raise ValueError('CUDA feature graph differs from the eager output or causal history')

    def _load(self, inputs, state, start):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.position.fill_(start + 1)
        for name, pair in self.rows.items():
            pair[:, :1].copy_(state[name][:, start-1:start])

    def run(self, inputs, state, start):
        from .spatial_history import DiskSpatialHistory
        self._load(inputs, state, start)
        self.graph.replay()
        for name, pair in self.rows.items():
            DiskSpatialHistory._remember(state, name, pair[:, 1:2], start)
        return self.output


class _IntentionGraph:
    """One immutable acoustic plan, three changing inputs, no history writes."""
    def __init__(self, model, x, beats, facts, plan, strength):
        self.plan, self.strength = plan, strength
        self.x, self.beats, self.facts = x.clone(), beats.clone(), facts.clone()
        def read():
            return model.read_intentions(self.x, self.beats, dict(intent_strength=strength, hand_timeline=self.facts),
                                         dict(levare_plan=plan), 0)
        stream = torch.cuda.Stream(device=x.device)
        current = torch.cuda.current_stream(x.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            reference = read()
            read()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = read()
        self.graph.replay()
        if not torch.allclose(reference, self.output, rtol=2e-5, atol=2e-5):
            raise ValueError('CUDA plan read differs from the eager writer')

    def run(self, x, beats, facts):
        self.x.copy_(x)
        self.beats.copy_(beats)
        self.facts.copy_(facts)
        self.graph.replay()
        return self.output


class _GroupGraph:
    """Reissue one pure event calculation on the same immutable audio plan.

    Every return is copied out: two competing drafts can interleave, retain
    these tensors for replay, and roll back independently.
    """

    def __init__(self, module, plan, options, values, arriving):
        self.plan, self.module, self.options = plan, module, options
        self.inputs = tuple(v.clone() for v in values)
        device = values[0].device

        def evaluate():
            if arriving:
                facts, landing, *prepared = self.inputs
                return (module.arrive_stream(prepared, landing, plan, options, facts),)
            facts, clocks, authored = self.inputs
            stage = module(dict(options, levare_group_facts=facts, levare_group_clock=clocks,
                                levare_author=authored), plan)
            return (stage['delta'], *stage['prepared'])

        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            reference = evaluate()
            evaluate()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = evaluate()
        self.graph.replay()
        if not all(torch.equal(x, y) for x, y in zip(reference, self.output, strict=True)):
            raise ValueError('Levare group replay differs from eager inference')

    def run(self, values):
        for dest, src in zip(self.inputs, values, strict=True):
            dest.copy_(src)
        self.graph.replay()
        return tuple(t.clone() for t in self.output)


class CudaDecoderRuntime:
    def __init__(self, layers):
        self.layers = layers
        self.reset()

    def reset(self):
        self.graph = self.shape = None
        self.short_graph = self.short_shape = None
        self.owner_thread = threading.get_ident()
        self.stream = None
        self.failed = False
        self.histories = {}
        self.intention_graph = None
        self.group_graphs = {}
        self.report = dict(requested='auto', selected='torch', precision='fp32',
                           scope='single_token_decoder_layers', captures=0, replayed_steps=0)

    def group_step(self, module, plan, batch, values, *, arriving):
        facts = values[0]
        if (self.failed or self.group_graphs is None or module.training or torch.is_grad_enabled()
                or not module.author_context or 'levare_group_override' in batch
                or not facts.is_cuda or facts.dtype != torch.float32 or facts.size(0) != 1
                or threading.get_ident() != self.owner_thread or torch.is_autocast_enabled('cuda')
                or self.stream != torch.cuda.current_stream(facts.device)):
            return None
        options = {k: batch.get(k) for k in ('intent_seed', 'intent_temperature', 'intent_top_p')}
        graph = self.group_graphs.get(arriving)
        try:
            if (graph is None or graph.module is not module or graph.plan is not plan
                    or graph.options != options):
                with torch.cuda.device(facts.device):
                    graph = _GroupGraph(module, plan, options, values, arriving)
                self.group_graphs[arriving] = graph
            result = graph.run(values)
            self.report['group_reads'] = self.report.get('group_reads', 0) + 1
            return result
        except (RuntimeError, ValueError) as exc:
            self.group_graphs = None
            self.report['group_fallback'] = str(exc)
            return None

    def intentions(self, model, x, beats, facts, plan, strength):
        if (self.failed or self.intention_graph is False or threading.get_ident() != self.owner_thread
                or torch.is_autocast_enabled('cuda') or self.stream != torch.cuda.current_stream(x.device)):
            return None
        graph = self.intention_graph
        try:
            if graph is None or graph.plan is not plan or graph.strength != strength:
                self.intention_graph = None
                with torch.cuda.device(x.device):
                    self.intention_graph = graph = _IntentionGraph(model, x, beats, facts, plan, strength)
            value = graph.run(x, beats, facts)
            self.report['intention_reads'] = self.report.get('intention_reads', 0) + 1
            return value
        except (RuntimeError, ValueError) as exc:
            self.intention_graph = False
            self.report['intention_fallback'] = str(exc)
            return None

    def history_step(self, module, inputs, state, start):
        if (self.failed or not state or not start or threading.get_ident() != self.owner_thread
                or torch.is_autocast_enabled('cuda') or self.stream != torch.cuda.current_stream(inputs[0].device)):
            return None
        try:
            if module not in self.histories:
                self.histories[module] = _HistoryGraph(module.history_step, inputs, state, start)
            graph = self.histories[module]
            return graph.run(inputs, state, start) if graph is not None else None
        except (RuntimeError, ValueError) as exc:
            self.histories[module] = None
            self.report.setdefault('history_fallbacks', {})[type(module).__name__] = str(exc)
            return None

    def step(self, x, condition, beats, mask, audio, state, groups):
        if (self.failed or threading.get_ident() != self.owner_thread
                or not isinstance(groups, int) or x.shape[:2] != (1, 1)
                or not x.is_cuda or x.dtype != torch.float32 or torch.is_autocast_enabled('cuda')
                or not state['length'] or 'self_kv' not in state['layers'][0]):
            return None
        # Static graph IO belongs to one stream. Independent callers can read
        # the same model eagerly using their own decoder state.
        stream = torch.cuda.current_stream(x.device)
        if self.stream is None:
            self.stream = stream
        elif self.stream != stream:
            return None
        return self._run(x, condition, beats, mask, audio, state, groups, groups, 1)

    def short_step(self, x, condition, beats, mask, audio, state, groups, tiles):
        if (self.failed or self.short_graph is False or self.graph is None or not x.is_cuda
                or x.dtype != torch.float32 or torch.is_autocast_enabled('cuda')
                or not 1 < x.size(1) <= _SHORT_PREFIX or x.size(0) != 1
                or threading.get_ident() != self.owner_thread or self.stream != torch.cuda.current_stream(x.device)
                or not state['length'] or 'self_kv' not in state['layers'][0]
                or len(tiles) != x.size(1) or min(tiles) < 0):
            return None
        return self._run(x, condition, beats, mask, audio, state, groups, tuple(tiles), _SHORT_PREFIX)

    def _run(self, x, condition, beats, mask, audio, state, groups, tile, slots):
        short = slots > 1
        length = state['length'] + slots
        shape = (x.device, audio['local_mask'].size(1), audio['song_mask'].size(1))
        graph, old_shape = (self.short_graph, self.short_shape) if short else (self.graph, self.shape)
        build = graph is None or old_shape != shape or graph.capacity < length
        try:
            if build:
                bucket = max(512 if short else 128, 1 << (length-1).bit_length())
                capacity = max(length, min(bucket, self.layers[0].cache_capacity))
                if short:
                    if torch.cuda.mem_get_info(x.device)[0] < 2 * 2**30:
                        return None
                    self.short_graph = None
                else:
                    self.graph = None
                with torch.cuda.device(x.device):
                    graph = _StepGraph(self.layers, x, condition, beats, audio, state, tile, capacity, slots)
                # Check the first real query of each shape before enabling replay.
                ref = x
                ref_kv = []
                for layer, live in zip(self.layers, state['layers']):
                    trial = dict(live)
                    ref = layer(ref, condition, mask, beats, audio, state=trial, groups=groups)
                    ref_kv.extend(v[..., -x.size(1):, :] for v in trial['self_kv'])
                ref_kv = torch.stack(ref_kv).unflatten(0, (len(self.layers), 2))
            result = graph.run(x, condition, beats, mask, audio, state, tile)
            if build:
                suffix = graph.history[..., -slots:, :][..., :x.size(1), :]
                if not (torch.allclose(result, ref, rtol=2e-5, atol=2e-5)
                        and torch.allclose(suffix, ref_kv, rtol=2e-5, atol=2e-5)):
                    raise ValueError('CUDA graph output differs from the eager decoder')
                if short:
                    self.short_graph, self.short_shape = graph, shape
                else:
                    self.graph, self.shape = graph, shape
                self.report['captures'] += 1
                self.report['selected'] = 'cuda_graph'
                if self.report['captures'] == 1:
                    print('composer_v2_acceleration ' + json.dumps(self.report), flush=True)
        except (RuntimeError, ValueError) as exc:
            # Prefix storage may contain a trial append. Eager replay starts at
            # the original live length and rewrites every layer's next slot.
            for live in state['layers']:
                if 'self_kv' in live:
                    live['self_kv'] = tuple(v[..., :state['length'], :] for v in live['self_kv'])
            state.pop('cuda_graph_tail', None)
            if short:
                self.short_graph = False
                self.report['short_fallback'] = str(exc)
                return None
            self.graph, self.failed = None, True
            self.report.update(selected='torch', fallback=str(exc))
            print('composer_v2_acceleration ' + json.dumps(self.report), flush=True)
            return None
        self.report['replayed_steps'] += 1
        if short:
            self.report['scope'] = 'single_token_and_short_prefix_decoder_layers'
            self.report['short_prefixes'] = self.report.get('short_prefixes', 0) + 1
        return result
