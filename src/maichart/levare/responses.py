"""Recall both the pauses between attacks and the length of a gesture.

A reference is a previous answer in this chart. No sampled confidence, plan,
future contact or hand assignment is stored. The scores are contrasts against
the very same history with its acoustic matching removed.
"""
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch

from maichart.composer_v2.codec import atom_components, explicit_note_atoms


POLICY = 'levare_time_reprise_v1'
# This limits storage for the strongest differences, not which fractions
# are eligible. A 1/56 from this chart has the same status as a 1/4.
LIMIT = 8
WIDTH = 3 * 2 * LIMIT
AGE_SCALE = 1024
FIELDS = ('integer', 'phase', 'hold', 'slide')
CHANNELS = 1 + 2 * LIMIT


@lru_cache(maxsize=32768)
def durations(text):
    """One clear beat duration per role, no guessing for chained or raw times."""
    if '[' not in text:
        return None, None
    groups = (set(), set())
    for atom in explicit_note_atoms(text):
        if '[' not in atom:
            continue
        if atom.count('[') != 1:
            # A chain with segment-specific timings has no single body.
            return None, None
        tokens = atom_components(atom)
        lengths = groups[1 if tokens[0] == 'N:slide' else 0]
        if tokens.count('D:B') != 1 or 'D:R' in tokens:
            lengths.add(None)
            continue
        start = tokens.index('D:B') + 1
        body = tokens[start:tokens.index('[END_DURATION]', start)]
        value = Fraction(''.join(c[2:] for c in body))
        lengths.add(value if value > 0 else None)
    return tuple(next(iter(g)) if len(g) == 1 else None for g in groups)


def lengths(points):
    return np.asarray([[float(v or 0.) for v in durations(p.note_text)] for p in points],
                      np.float64).reshape(-1, 2)


def sources(beats, spans, valid):
    data = np.zeros((len(beats), 3), np.float64)
    # No differences that touch rejected material, even if their start
    # is outside the rejected region. Never query the last gap of a prefix.
    data[:-1, 0] = np.diff(beats) * (valid[:-1] & valid[1:])
    data[:, 1:] = spans * valid[:, None]
    # Only merge like votes here. The writer reconstructs each proposal
    # from the exact Fraction carried by its real earlier witness.
    return np.round(data, 9)


def collect(values, keep, similarity, matched, ordinary, query, earlier):
    """Pool by response before taking the strongest references.

    Only chronological offsets go to disk. Never persist an ID learned
    from the order in which the rest of a song happened to be parsed.
    """
    n = len(query)
    output = np.zeros((n, 3, 2, LIMIT), dtype=np.float32)
    axis = np.arange(n)[:, None]
    for kind, raw in enumerate(values.T):
        usable = keep & (raw[None] > 0.)
        if kind == 0:
            # At contact i we may consult only gaps which are fully written
            # before i. In particular the proposed gap itself is invisible.
            usable &= earlier[None] + 1 < query[:, None]
        codes, inverse = np.unique(raw, return_inverse=True)
        if len(codes) < 2 or not usable.any():
            continue

        def condition(weights):
            selected = weights * usable
            return selected / selected.sum(1, keepdims=True).clip(min=1.e-30)

        diff = condition(matched) - condition(ordinary)
        strength = np.where(usable, similarity, 0.).max(1, keepdims=True).clip(0., 1.)
        groups = len(codes)
        address = (axis * groups + inverse[None]).reshape(-1)
        summed = np.bincount(address, weights=diff.ravel(), minlength=n*groups).reshape(n, groups)
        vote = summed * strength**2
        # Ties follow increasing duration. Future values carry zero weight
        # and cannot change the order of any two observed alternatives.
        chosen = np.argsort(-np.abs(vote).round(6), axis=1, kind='stable')[:, :LIMIT]
        weight = vote[axis, chosen]
        # For every selected duration, take the last eligible occurrence
        # before the cut. The contiguous lookback bound and timestamp test
        # apply to both the clock-only and the acoustic comparison.
        last = np.zeros((len(earlier), groups), np.int32)
        last[np.arange(len(earlier)), inverse] = earlier + 1
        np.maximum.accumulate(last, axis=0, out=last)
        cutoff = np.where(usable, earlier, -1).max(1, keepdims=True)
        origin = last[(cutoff - earlier[0]).clip(min=0), chosen] - 1
        active = (np.abs(weight) > 1.e-5) & (origin >= 0)
        width = chosen.shape[1]
        output[:, kind, 0, :width] = np.where(active, query[:, None] - origin, 0.) / AGE_SCALE
        output[:, kind, 1, :width] = np.where(active, weight, 0.).clip(-1., 1.)
    return output.reshape(n, WIDTH)


def proposals(codec, points, position, beat, evidence):
    """Resolve offsets while the actual chart prefix is available."""
    if evidence is None:
        return (), (), ()
    table = np.asarray(evidence, np.float32).reshape(3, 2, LIMIT)
    result = ([], [], [])
    for kind, pair in enumerate(table):
        for age, weight in zip(*pair):
            if not weight:
                continue
            j = position - int(age * AGE_SCALE)
            if j < 0 or j >= position - int(kind == 0):
                continue
            if kind == 0:
                gap = points[j+1].beat - points[j].beat
                when = beat + gap
                if gap <= 0 or 'F:'+str(when % 1) not in codec.ids:
                    continue
                seq = codec._time(when)
            else:
                value = durations(points[j].note_text)[kind-1]
                if value is None:
                    continue
                seq = [codec.ids['D:B'], *(codec.ids['V:'+c] for c in str(value)), codec.ids['[END_DURATION]']]
            result[kind].append((seq, weight))
    return result


def _offer(out, index, first, ids, choices, kind, codec):
    # Store advice AFTER consuming a prefix character and BEFORE looking
    # at its next character. Conflicting suffixes cannot affect a row.
    # Several times may all start with the same digit. Merge their votes
    # before casting to the writer precision. Otherwise the order of
    # additions to a bf16 logit can move even an exactly cancelling vote.
    if not choices:
        return
    votes = {}
    for seq, weight in choices:
        for j, token in enumerate(seq[:-1]):
            p = first + j
            if p >= len(ids) or ids[p] != token:
                break
            if p < index:
                continue
            by_token = votes.setdefault(p, {})
            nxt = seq[j+1]
            by_token[nxt] = by_token.get(nxt, 0.) + float(weight)
    for p, by_token in votes.items():
        row = out[p-index]
        row[0] = 1 if ids[p] == codec.phase_id else kind
        for slot, (nxt, combined) in enumerate(sorted(by_token.items())):
            if combined:
                row[1 + slot] = nxt
                row[1 + LIMIT + slot] = combined


def _bodies(out, index, at, until, ids, current, codec):
    if not current[1] and not current[2]:
        return
    note = -1
    for p in range(at, until):
        token = codec.tokens[ids[p]]
        if token.startswith('N:'):
            note = 2 if token == 'N:slide' else 1 if token in ('N:hold', 'N:touch_hold') else -1
        elif token == 'D:B' and note > 0:
            _offer(out, index, p, ids, current[note], note+1, codec)
            note = -1
        elif token in ('D:R', '[END_NOTE]'):
            note = -1


def attach(item, codec, points, begin, table):
    ids = item['input_ids'].tolist()
    start = ids.index(codec.tgt_id)
    positions = [idx for idx in range(start, len(ids)) if ids[idx] == codec.at_id]
    out = np.zeros((len(ids), CHANNELS), np.float32)
    previous = proposals(codec, points, begin-1, points[begin-1].beat, table[0]) if begin else ((), (), ())
    for i, at in enumerate(positions):
        _offer(out, 0, at, ids, previous[0], 0, codec)
        j = begin+i
        previous = proposals(codec, points, j, points[j].beat, table[i + int(begin > 0)])
        until = positions[i+1] if i+1 < len(positions) else len(ids)
        _bodies(out, 0, at, until, ids, previous, codec)
    item['levare_response'] = torch.from_numpy(out)


def stream(timeline, target, prefix_length, start, device):
    codec, memory = timeline.codec, timeline.reprise
    width = prefix_length + len(target) - start
    if width == 1:
        if not target or (target[-1] not in (codec.at_id, codec.phase_id)
                          and target[-1] not in codec.digits
                          and not codec.tokens[target[-1]].startswith(('V:', 'D:B'))):
            return None
    offset = start - prefix_length
    out = np.zeros((width, CHANNELS), np.float32)
    for i, pos in enumerate(timeline.ends):
        until = timeline.ends[i+1] if i+1 < len(timeline.ends) else len(target)
        if until <= offset or pos >= len(target):
            continue
        previous = memory.responses[i]
        _offer(out, offset, pos, target, previous[0], 0, codec)
        if timeline.landings[i] is not None:
            answer = memory.responses[i+1] if i+1 < len(memory.responses) else memory.pending
            if answer is not None:
                _bodies(out, offset, pos, until, target, answer, codec)
    if not out[:, 1+LIMIT:].any():
        return None
    return torch.from_numpy(out)[None].to(device, non_blocking=True)


def validation_counts(model, batch):
    """How often did the matched music offer a distinct time or duration?

    Eligibility is decided by the stored token and sample masks. No extra
    decoder pass or verdict about the quality of a guessed note is involved.
    """
    labels = batch['labels']
    valid = labels.ne(-100) & batch['token_weights'].gt(0)
    if 'sample_weight' in batch:
        valid &= batch['sample_weight'].reshape(-1, 1).gt(0)
    fields = batch['levare_response']
    available = fields[..., 1+LIMIT:].ne(0.).any(-1) & valid
    phase = model.phase_targets[labels.clamp_min(0)] & valid
    duration = batch['input_ids'].eq(model.codec.ids['D:B']) & valid
    return torch.stack((phase.sum(), (phase & available).sum(), duration.sum(), (duration & available).sum()))


class TemporalResponse(torch.nn.Module):
    """One independent, bounded strength per type of timing decision."""

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.zeros(len(FIELDS)))

    def forward(self, logits, rows, strength):
        scale = 1.75 * torch.tanh(40. * self.gain.float()) * strength
        coeff = scale.index_select(0, rows[..., 0].long().flatten()).view(*rows.shape[:-1], 1)
        ids = rows[..., 1:1+LIMIT].long()
        additions = rows[..., 1+LIMIT:] * coeff
        logits.scatter_add_(-1, ids, additions.to(logits.dtype))
        return logits
