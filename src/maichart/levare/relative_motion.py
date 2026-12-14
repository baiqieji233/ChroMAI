"""How could a familiar Tap passage continue from a different opening?

The eight rotations and eight reflections of the ring act on sets of
contacts. No hand assignments are needed. Only *completed* contacts can
align a gesture. A timing query knows its beat but not its next pad.
"""
import numpy as np
import torch
from torch import nn

from .group_data import PARALLEL_INDEX as FIELD


POLICY = 'levare_relative_motion_v1'
LEAD = 4
PADS = 8
NEIGHBORS = 6


def _tables():
    # A chord is an unordered eight-bit mask. Compare partly overlapping
    # chords by intersection over union, not by the first serialized atom.
    bit = 1 << np.arange(PADS, dtype=np.int32)
    hits = ((np.arange(1 << PADS)[:, None] & bit) != 0).astype(np.float32)
    intersection = hits @ hits.T
    counts = hits.sum(1, keepdims=True)
    agreement = intersection / (counts + counts.T - intersection).clip(min=1.)
    transforms = np.stack([(sign * np.arange(PADS) + offset) % PADS
                           for sign in (1, -1) for offset in range(PADS)])
    rotated = hits[:, transforms].astype(np.int32) @ bit
    votes = hits / counts.clip(min=1.) - 1. / PADS
    votes[0] = 0.
    return bit, agreement, rotated, votes


_BIT, _AGREEMENT, _ROTATED, _VOTES = _tables()


def contacts(rows):
    keys = rows[:, FIELD['pad_1']:FIELD['pad_8']+1].astype(np.int32) @ _BIT
    # A Tap mixed with a star does not identify which key was the Tap.
    clear = (rows[:, FIELD['tap']] > 0) & (keys > 0)
    for other in ('hold', 'slide', 'touch', 'touch_hold'):
        clear &= rows[:, FIELD[other]] == 0
    return keys, clear


def alignment(score, keep, keys, seconds, query, earlier, *, jointly=False):
    # Bound the cost of aligning prior examples. Resolve equal-score ties
    # by recency, independently of block length and any masked future rows.
    n = min(10 if jointly else NEIGHBORS, score.shape[1])
    rank = np.where(keep, np.round(score, 3).astype(np.float64) + earlier[None] * 1.e-7, -np.inf)
    selected = np.argpartition(-rank, n-1, axis=1)[:, :n]
    address = np.arange(len(query))[:, None], selected
    visible = keep[address]
    weight = np.where(visible, score[address], -1.e4)
    weight = np.exp(weight - weight.max(1, keepdims=True)) * visible
    weight /= weight.sum(1, keepdims=True).clip(min=1.)
    old, now = earlier[selected], query[:, None]

    # An alignment is supported by what the player has already done. A
    # previous answer cannot itself serve as its own alignment anchor.
    logits = np.zeros((*selected.shape, PADS*2), np.float32)
    support_mass = np.zeros_like(weight) if jointly else None
    scales = _SEQUENCE_SCALES if jointly else _SEQUENCE_SCALES[:4]
    for lag, scale in enumerate(scales, 1):
        i, j = (now-lag).clip(min=0), (old-lag).clip(min=0)
        elapsed = np.log1p(10. * (seconds[now] - seconds[i]))
        past = np.log1p(10. * (seconds[old] - seconds[j]))
        support = scale * np.exp(-1.5 * np.abs(elapsed - past)) * (old >= lag) * (now-old > lag)
        if jointly:
            support *= (keys[i] != 0) & (keys[j] != 0)
            support_mass += support
        similarity = _AGREEMENT[keys[i][..., None], _ROTATED[keys[j]]]
        logits += support[..., None] * similarity
    posterior = np.exp(logits - logits.max(-1, keepdims=True))
    total = posterior.sum(-1, keepdims=True)
    if jointly:
        # Marginalize the sixteen alignments before normalizing over
        # sources. A long but poorly fitting approach needs a discount.
        fit = logits.max(-1) + np.log(total[..., 0] / (2*PADS)) - .45 * support_mass
        joint = np.where(visible, score[address] + fit, -1.e4)
        weight = np.exp(joint - joint.max(1, keepdims=True)) * visible
        weight /= weight.sum(1, keepdims=True).clip(min=1.)
    posterior /= total
    return old, posterior, weight


def _pool(score, keep, keys, seconds, query, earlier):
    old, posterior, weight = alignment(score, keep, keys, seconds, query, earlier)
    # When only the untransformed phrase fits, leave that literal repeat
    # to the original writer. Do not redistribute its mass to a forced turn.
    weight *= 1. - posterior[..., 0]
    transferred = _VOTES[_ROTATED[keys[old]]]
    return ((posterior * weight[..., None])[..., None] * transferred).sum((1, 2))


def direction(prior, similarity, keep, seconds, query, earlier, layout):
    """Contrast the very same alignment with and without the audio."""
    keys, clear = layout
    allowed = keep & clear[earlier]
    matched = _pool(prior + 24. * similarity, allowed, keys, seconds, query, earlier)
    ordinary = _pool(prior, allowed, keys, seconds, query, earlier)
    peak = np.where(allowed, similarity, -1.).max(1, keepdims=True).clip(0., 1.)
    logits = np.where(allowed, prior, -1.e4)
    weight = np.exp(logits - logits.max(1, keepdims=True)) * allowed
    average = (weight*similarity).sum(1, keepdims=True) / weight.sum(1, keepdims=True).clip(min=1.)
    distinct = (3. * (peak-average)).clip(0., 1.)
    # A generic pattern may corroborate a musical change, but can never
    # initiate feedback by itself. Flat audio or equal reads give zero.
    change = (matched-ordinary) * peak**2
    support = (np.abs(change).max(1, keepdims=True) / .12).clip(max=1.) / 3.
    answer = distinct * (change + support * ordinary * peak**2)
    return np.where(np.abs(answer) < 1.e-6, 0., answer).clip(-1., 1.)


# A longer lookback is used only for the optional first-pad comparison.
# It does not segment the score and it never marks a necessary hand.
SEQUENCE_POLICY = 'levare_rotated_passage_v1'
SEQUENCE_LEAD = 8
_SEQUENCE_SCALES = (4., 3., 2., 1.3, 1., .9, .8, .7)
_SINGLE_PAD = np.array([n.bit_length()-1 if n.bit_count() == 1 else -1
                        for n in range(1 << PADS)], np.int32)


def approach_history(seconds, keys):
    """Fingerprint of the four strokes before a query, up to a reflection.

    Normalize the ending to zero. Only compare actual inter-onset times;
    tempo and beat fractions are never rewritten. A mixed group does not
    prove that a regular sequence of single Taps is being continued.
    """
    now = np.arange(len(seconds))[:, None]
    past = (now - np.arange(4, 0, -1)).clip(min=0)
    pads = _SINGLE_PAD[keys[past]]
    known = (now[:, 0] >= 4) & (pads >= 0).all(1)
    offsets = pads[:, :-1] - pads[:, -1:]
    rotation = (offsets % PADS) @ [1, PADS, PADS*PADS]
    mirror = ((-offsets) % PADS) @ [1, PADS, PADS*PADS]
    signature = np.where(known, np.minimum(rotation, mirror), -1)
    elapsed = seconds[now] - seconds[past]
    gaps = np.column_stack((-np.diff(elapsed, axis=1), elapsed[:, -1]))
    even = (np.abs(gaps[:, :-1] - gaps[:, -1:]) <= .016).all(1)
    steps = np.diff(pads, axis=1) % PADS
    straight = (steps == steps[:, :1]).all(1)
    alternating = (pads[:, 2:] == pads[:, :2]).all(1)
    return signature, elapsed, known & even & (straight | alternating)


def sequence(prior, similarity, keep, seconds, query, earlier, layout, history):
    """Pool sources AND orientations jointly for the first pad.

    Favor an example only when its music and its approach agree. In a
    predictable roll or a previously completed, exactly matching figure
    the original writer keeps its choice between repeating and exiting.
    """
    keys, clear = layout
    tag, elapsed, regular = history
    eligible = keep & clear[earlier]
    repeat = ((query[:, None]-earlier > 4) & eligible & (tag[query, None] >= 0)
              & (tag[query, None] == tag[earlier]))
    i, j = np.nonzero(repeat)
    familiar = np.zeros(len(query), np.float32)
    if len(i):
        error = np.abs(elapsed[query[i]] - elapsed[earlier[j]]).max(1)
        np.maximum.at(familiar, i, np.exp(-30.*error))
    chance = (1.-familiar) * ~regular[query]
    if not chance.any():
        return np.zeros((len(query), PADS), np.float32)
    peak = np.where(eligible, similarity, 0.).max(1).clip(0., 1.)
    base = np.where(eligible, prior, -1.e4)
    ordinary = np.exp(base-base.max(1, keepdims=True)) * eligible
    typical = (ordinary*similarity).sum(1) / ordinary.sum(1).clip(min=1.)
    chance *= (3.*(peak-typical)).clip(0., 1.) * peak**2
    scores = prior + 12.*similarity
    old, orientation, weight = alignment(scores, eligible, keys, seconds, query, earlier, jointly=True)
    transformed = _VOTES[_ROTATED[keys[old]]]
    vote = ((weight[..., None]*orientation)[..., None]*transformed).sum((1, 2))
    out = vote * chance[:, None]
    return np.where(np.abs(out) < 1.e-6, 0., out).clip(-1., 1.)


class SequenceReprise(nn.Module):
    """A separate gain lets a checkpoint add this cue without changing its old one."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, votes):
        return .5 * torch.tanh(64. * self.gain.float()) * torch.tanh(3. * votes.float())


class MotionReprise(nn.Module):
    """A shared strength preserves rotation and reflection equivariance."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, evidence):
        # Zero on upgrade, bounded even if a long phrase loops many times.
        return torch.tanh(64. * self.gain.float()) * .55 * torch.tanh((3. / .55) * evidence.float())
