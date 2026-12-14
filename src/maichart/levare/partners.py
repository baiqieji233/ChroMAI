"""Soft continuation of a two-button gesture, after its first Tap is real.

The retrieved object is an unordered pair. The writer's first actual pad
selects a conditional row. Nothing from this read is visible when choosing
the time, number of notes, first pad, hand assignment or second note type.
"""
import numpy as np
import torch
from torch import nn

from .relative_motion import PADS, alignment, _ROTATED


POLICY = 'levare_pair_reprise_v1'
WIDTH = PADS * PADS


def columns(alignment):
    return WIDTH + (PADS if alignment else 0)


_PAIR_KEYS = np.asarray([n for n in range(1 << PADS) if n.bit_count() == 2])
_BINS = np.zeros(1 << PADS, dtype=np.int32)
_BINS[_PAIR_KEYS] = np.arange(1, 1 + len(_PAIR_KEYS))
_INDEX = _BINS[np.bitwise_or.outer(1 << np.arange(PADS), 1 << np.arange(PADS))]


def _pairs(scores, valid, keys, seconds, query, earlier):
    old, orientation, weight = alignment(scores, valid, keys, seconds, query, earlier)
    # Collapse the 16 orientations *after* applying each to both pads at
    # once. Two independent marginal votes lose the chord's separation.
    bins = _BINS[_ROTATED[keys[old]]]
    stride = len(_PAIR_KEYS) + 1
    index = np.arange(len(query))[:, None, None] * stride + bins
    values = np.bincount(index.ravel(), weights=(weight[..., None]*orientation).ravel(),
                         minlength=len(query)*stride).reshape(-1, stride)
    values[:, 0] = 0.
    joint = values[:, _INDEX]
    # Small support for this particular first pad stays weak.
    return joint / (.1 + joint.sum(-1, keepdims=True))


def conditional(prior, similarity, keep, seconds, query, earlier, layout):
    keys, clear = layout
    eligible = clear[earlier] & (_BINS[keys[earlier]] != 0)
    if not eligible.any():
        return np.zeros((len(query), WIDTH), np.float32)
    valid = keep[:, eligible]
    earlier = earlier[eligible]
    similarity, prior = similarity[:, eligible], prior[:, eligible]
    peak = np.where(valid, similarity, 0.).max(1).clip(0., 1.)
    matched = _pairs(prior + 24.*similarity, valid, keys, seconds, query, earlier)
    ordinary = _pairs(prior, valid, keys, seconds, query, earlier)
    contrast = np.abs(matched - ordinary).max(-1, keepdims=True)
    evidence = peak[:, None, None] ** 2 * matched
    gate = (contrast * peak[:, None, None] ** 2 / .12).clip(max=1.)
    signal = gate * evidence
    signal[signal < 1.e-6] = 0.
    return signal.reshape(len(query), WIDTH).astype(np.float32)


def _read(out, offset, ids, lo, hi, matrix, codec):
    if matrix is None:
        return
    # Read the stream itself. In particular a Hold, Slide or third Tap
    # cannot masquerade as the second button. No target token is inspected.
    tap = codec.ids.get('N:tap')
    first = None
    pad = None
    for pos in range(lo, hi):
        token = ids[pos]
        if first is None:
            if token in codec.phases:
                first = pos + 1
            continue
        if pos == first:
            if token != tap:
                return
            if len(matrix) > WIDTH and pos >= offset:
                # First Tap: use only the known approach. None of the
                # first position or the number of contacts is visible yet.
                out[pos-offset, PADS:] = matrix[WIDTH:]
        elif token == codec.end_note_id:
            nxt = pos + 1
            if pad is not None and offset <= nxt < hi and ids[nxt] == tap:
                out[nxt-offset, :PADS] = matrix[:WIDTH].reshape(PADS, PADS)[pad]
            return
        else:
            symbol = codec.tokens[token]
            if symbol.startswith('P:'):
                if pad is not None or len(symbol) != 3 or symbol[-1] not in '12345678':
                    return
                pad = int(symbol[-1])-1


def attach(item, codec, evidence):
    ids = item['input_ids'].tolist()
    start = ids.index(codec.tgt_id)
    pos = [p for p in range(start, len(ids)) if ids[p] == codec.at_id]
    out = np.zeros((len(ids), 2*PADS if evidence.shape[1] > WIDTH else PADS), np.float32)
    for i, at in enumerate(pos):
        _read(out, 0, ids, at, pos[i+1] if i+1 < len(pos) else len(ids), evidence[i], codec)
    item['levare_partner'] = torch.from_numpy(out)


def stream(timeline, target, prefix_length, start, device):
    codec, memory = timeline.codec, timeline.reprise
    offset = start - prefix_length
    if offset == len(target)-1 and (not target or target[-1] != codec.ids.get('N:tap')):
        return None
    out = np.zeros((len(target)-offset, 2*PADS if memory.alignment else PADS), np.float32)
    for i, lo in enumerate(timeline.ends):
        hi = timeline.ends[i+1] if i+1 < len(timeline.ends) else len(target)
        if hi <= offset or lo >= hi or timeline.landings[i] is None:
            continue
        matrix = memory.pairs[i] if i < len(memory.pairs) else memory.pending_pair
        _read(out, offset, target, lo, hi, matrix, codec)
    return torch.from_numpy(out)[None].to(device, non_blocking=True) if out.any() else None


class PairReprise(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, support):
        return .9 * torch.tanh(64. * self.gain.float()) * torch.tanh(3. * support.float())
