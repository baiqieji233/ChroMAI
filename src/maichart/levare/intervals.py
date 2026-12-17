"""Next-contact distances, in parallel with the exact absolute event clock.

The small forecast compares two readings of the SAME prefix. A rhythmically
obvious continuation should get no second vote just because it is obvious.
Only what changes after consulting the recording can inform the writer.
"""
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .group_data import HISTORY, PARALLEL_INDEX as FIELD
from .phrasing import SOUND


POLICY = 'levare_interval_contrast_v1'
# A vocabulary of possible *distances from this particular contact*, not a
# grid to snap to. Other distances are supervised too, via their own class.
GAPS = tuple(map(Fraction, '1/16 1/12 1/8 1/6 1/4 1/3 1/2 2/3 3/4 1 5/4 3/2 2 5/2 3 4'.split()))
COUNT = len(GAPS)
LOOKBACK = 5
PAST = tuple(FIELD[k] for k in (
    'tap', 'hold', 'slide', 'touch', 'touch_hold', 'chord', 'break_head', 'same_key',
    'return_in_two', 'ring_continuation', 'turn_back', 'distance', 'same_direction',
    'axis_return', 'seconds_gap', 'tempo', 'duration', 'holding', 'waiting', 'tracing',
    'release', 'gap_change', 'valid',
))


@lru_cache(maxsize=8192)
def _routes(beat):
    """Map typed digits to the next **integer** character for each gap.

    Use rational arithmetic even at 1/56 and across a decimal carry. The
    vocabulary of F: tokens and every original grammar constraint survive.
    The zero address means this prefix has diverged from that hypothesis.
    """
    rows = {}
    for j, gap in enumerate(GAPS):
        integer = str((beat + gap) // 1)
        for n in range(len(integer) + 1):
            prefix = integer[:n]
            if prefix not in rows:
                rows[prefix] = [0] * COUNT
            rows[prefix][j] = 1 + int(integer[n]) if n < len(integer) else 11
    return {k: tuple(v) for k, v in rows.items()}


def _fill(out, offset, tokens, at, previous, codec):
    if previous is None:
        return
    table = _routes(previous)
    text = ''
    # Address p uses tokens through p only. A target or rejected suffix
    # cannot decide the prefix or the vote at an earlier position.
    for p in range(at, len(tokens)):
        if p != at:
            char = codec.digits.get(tokens[p])
            if char is None:
                break
            text += char
        row = table.get(text)
        if row is None:
            break
        if p >= offset:
            out[p-offset] = row


def attach(item, codec, points, begin, cursor):
    ids = item['input_ids'].numpy()
    start = int(np.flatnonzero(ids == codec.tgt_id)[0])
    out = np.zeros((len(ids), COUNT), np.uint8)
    for i, at in enumerate(np.flatnonzero(ids[start:] == codec.at_id), begin):
        if not i or (i == begin and cursor != points[begin-1].beat):
            continue
        _fill(out, 0, ids, start + int(at), points[i-1].beat, codec)
    item['levare_interval_routes'] = torch.from_numpy(out)


@lru_cache(maxsize=1024)
def _step(row, device):
    return torch.tensor(row, dtype=torch.uint8, device=device).view(1, 1, COUNT)


def stream(timeline, target, prefix_length, start, device):
    """Read the same addresses on a live branch, including cache rewinds."""
    codec = timeline.codec
    length = prefix_length + len(target) - start
    if length == 1:
        if not target or (target[-1] != codec.at_id and target[-1] not in codec.digits):
            return None
        at = timeline.ends[-1]
        previous = timeline.snapshots[-1].beat
        if previous is None or at >= len(target) or target[at] != codec.at_id:
            return None
        prefix = ''.join(codec.digits[k] for k in target[at+1:])
        row = _routes(previous).get(prefix)
        return _step(row, device) if row else None
    out = np.zeros((length, COUNT), np.uint8)
    for at, snapshot in zip(timeline.ends, timeline.snapshots):
        if at < len(target) and target[at] == codec.at_id:
            _fill(out, start-prefix_length, target, at, snapshot.beat, codec)
    return torch.from_numpy(out)[None].to(device, non_blocking=True)


def add_evidence(logits, votes, routes, tokens):
    # Several plausible distances may share their next digit. Sum them in
    # float before conversion to bf16. Index 0 is never transmitted.
    total = votes.new_zeros((*votes.shape[:-1], 12), dtype=torch.float32)
    total.scatter_add_(-1, routes.long(), votes.float())
    logits.index_add_(-1, tokens, total[..., 1:].to(logits.dtype))


class IntervalForecast(nn.Module):
    def __init__(self):
        super().__init__()
        size = LOOKBACK * (len(PAST) + COUNT + 1) + 9
        self.core = nn.Sequential(nn.Linear(size, 160), nn.SiLU(), nn.Linear(160, 80), nn.SiLU())
        self.context = nn.Linear(80, COUNT+1)
        self.hear = nn.Sequential(nn.Linear(SOUND, 32), nn.SiLU(), nn.Linear(32, 20))
        self.strokes = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 20))
        self.query = nn.Sequential(nn.Linear(100, 48), nn.SiLU(), nn.Linear(48, 20))
        self.salience = nn.Linear(20, 1, bias=False)
        self.compare = nn.Sequential(nn.Linear(20 * (COUNT+2), 96), nn.SiLU(), nn.Linear(96, COUNT+1))
        self.gain = nn.Parameter(torch.zeros(()))
        self.register_buffer('gaps', torch.tensor(list(map(float, GAPS))), persistent=False)
        self.register_buffer('fields', torch.tensor(PAST), persistent=False)
        self.register_buffer('harmonics', 2 * torch.pi * torch.arange(1, 5), persistent=False)

    def plan(self, batch):
        # Once per recording in this batch. Zero-padding at both ends
        # prevents a note at the start from seeing the end of another song.
        data = batch['levare_pulse']
        valid = data[..., -1:]
        wave = self.hear(data[..., :SOUND].float())
        wave = wave * valid.to(wave.dtype)
        n = wave.size(1)
        padded = F.pad(wave, (0, 0, 2, 6))
        stack = torch.cat((wave, padded[:, :n], padded[:, 4:4+n], padded[:, 8:8+n]), -1)
        wave = (wave + self.strokes(stack)) * valid.to(wave.dtype)
        level = batch['condition'][:, :1].float() * 15. - 13.5
        return dict(interval_wave=wave, interval_level=level)

    def _history(self, facts, beats, level):
        frames = facts[:, HISTORY-LOOKBACK:].float()
        events = frames.index_select(-1, self.fields)
        # Completed durations are stored in log space in the author journal.
        # This read never uses the gap *to* the current target.
        past = frames[..., FIELD['beat_gap']].expm1()
        near = (past[..., None] - self.gaps).abs() < .002
        pattern = torch.cat((near, ~near.any(-1, keepdim=True)), -1)
        features = torch.cat((events, pattern.to(events.dtype)), -1) * events[..., -1:]
        histories = features.unfold(1, LOOKBACK, 1).flip(-1).transpose(-2, -1).flatten(2)
        phase = (beats % 1.)[..., None] * self.harmonics
        return torch.cat((histories, phase.sin(), phase.cos(), level.expand_as(beats)[..., None]), -1)

    def _read(self, plan, beats):
        grid = plan['pulse_grid']
        wave = plan['interval_wave']
        b, n, channels = wave.shape
        choices = torch.cat((beats[..., None], beats[..., None] + self.gaps), -1)
        position = choices.flatten(1)
        hi = torch.searchsorted(grid, position, right=True)
        left = (hi - 1).clamp_min(0)
        right = hi.clamp_max(n - 1)
        low, high = grid.gather(1, left), grid.gather(1, right)
        inside = (hi > 0) & ((position <= low) | ((hi < n) & torch.isfinite(high)))
        nearest = torch.where(position - low <= high - position, left, right)
        selected = wave.gather(1, nearest[..., None].expand(-1, -1, channels))
        return (selected * inside[..., None]).reshape(b, beats.size(1), COUNT+1, channels)

    def forward(self, plan, facts, clocks):
        beats = clocks[..., 0].float()
        history = self._history(facts, beats, plan['interval_level'])
        hidden = self.core(history)
        prior = self.context(hidden).float()
        sounds = self._read(plan, beats)
        query = self.query(torch.cat((hidden.detach(), sounds[:, :, 0]), -1))
        direct = self.salience(sounds[:, :, 1:]).squeeze(-1)
        direct = direct + (sounds[:, :, 1:] * query.unsqueeze(-2)).mean(-1)
        delta = self.compare(torch.cat((sounds.flatten(2), query), -1)) + F.pad(direct, (0, 1))
        informed = prior.detach() + delta.float()
        # Do not let writer gradients train the acoustic comparison to
        # flatter a draft. Learn only the strength of its contribution here.
        change = informed.detach().softmax(-1) - prior.detach().softmax(-1)
        known = facts[:, HISTORY-1:, FIELD['valid']:FIELD['valid']+1]
        votes = .75 * torch.tanh(24. * self.gain.float()) * change[..., :COUNT] * known
        return votes, prior, informed

    def objective(self, prior, informed, batch):
        clocks = batch['levare_group_clock'][..., 0].float()
        gaps = torch.diff(clocks, dim=1)
        # Allow float32 clock subtraction error. Nonstandard placements keep
        # their original exact targets and are learned under the escape class.
        distance, nearest = (gaps[..., None] - self.gaps).abs().min(-1)
        target = torch.where(distance < 2.e-4, nearest, COUNT)
        valid = batch['levare_group_facts'][:, HISTORY-1:-1, FIELD['valid']]
        weight = batch['levare_group_weight'][:, :-1].float() * valid
        if 'levare_interval_support' in batch:
            current = batch['levare_group_facts'][:, HISTORY:, FIELD['valid']]
            weight = weight * current * batch['levare_interval_support'] * batch['sample_weight'][:, None]
            if 'mechanics_rows' in batch:
                weight = weight * ~batch['mechanics_rows'][:, None]
        mass = weight.sum()

        def error(values):
            pred = values[:, :-1]
            loss = F.cross_entropy(pred.transpose(1, 2), target, reduction='none')
            return (weight * loss).sum(), (weight * pred.argmax(-1).eq(target)).sum()

        base, old_hit = error(prior)
        heard, new_hit = error(informed)
        if self.training:
            return dict(levare_interval_loss=(base + heard) / mass.clamp_min(1.) * .5)
        return dict(levare_interval_stats=torch.stack((mass, base, heard, old_hit, new_hit)))


def validation_summary(totals):
    n, prior, music, old_hit, new_hit = totals.tolist()
    if n <= 0:
        return {}
    return dict(validation_interval=dict(weight=n, history=prior/n, music=music/n,
                                         history_hit=old_hit/n, music_hit=new_hit/n))
