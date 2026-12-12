"""Small, causal summaries of what was actually written to this recording.

The acoustic boundaries and possible recurrences use music alone. Each branch
owns an immutable ledger, advanced only when a complete event exists. A plan,
predicted hand, failed draft or a future note cannot update it.
"""
from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np

from .sections import PROFILE
from maichart.legacy_hands import LINK_SECONDS


# The first five fields share units with the acoustic planner. A sweep is
# counted only when the third hit confirms it. No earlier row is relabelled.
COUNTS = (*PROFILE, 'slides', 'touches', 'returns', 'double_motion', 'interleaved')
EMPTY = (0.,) * len(COUNTS)
LIVE = ('held', 'waiting', 'tracing', 'hold_left', 'wait_left', 'trace_left',
        'hold_x', 'hold_y', 'tail_x', 'tail_y')
PHASE = ('elapsed', 'remaining', 'previous_known', 'echo_support')
PATTERNS = ('adjacent_run', 'two_key_trill', 'pivot_trill', 'moving_trill')
STROKES = (*PATTERNS, 'sweep_support', 'separate_support', 'evenness')
WIDTH = 3 * len(COUNTS) + len(LIVE) + len(PHASE) + len(STROKES)
_RIM = tuple((math.cos((i - 1) * math.pi / 4), math.sin((i - 1) * math.pi / 4))
             for i in range(9))


@dataclass(frozen=True)
class Sections:
    edges: tuple
    source: tuple
    support: tuple

    @classmethod
    def from_music(cls, seconds, ids, matches, scores):
        """Find consistent *earlier* responses, never the current section itself."""
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        edges = (0., *map(float, seconds[starts[1:]]), float(seconds[-1]))
        n = len(starts)
        source = ids[matches]
        # One accidental acoustic match should not turn a whole section into
        # a reference. Accumulate support over all landmarks in this section.
        w = np.clip((scores - .82) / .18, 0., 1.) * (source < ids)
        votes = np.bincount(ids * n + source, weights=w, minlength=n*n).reshape(n, n)
        best = votes.argmax(1)
        trust = votes.max(1) / np.bincount(ids, minlength=n).clip(min=1)
        return cls(edges, tuple(map(int, best)), tuple(map(float, trust)))

    @classmethod
    def from_item(cls, item):
        return cls.from_music(*(item['levare_music_' + name].numpy() for name in
                                ('seconds', 'section', 'repeat', 'repeat_score')))


def _rates(counts, duration):
    # Keep the observation finite on the first hit. Its actual exposure is
    # supplied separately so a very short attack need not predict a climax.
    scale = 1. / max(.25, duration)
    return tuple(math.log1p(c * scale) for c in counts)


def _rim_step(a, b):
    return (b - a + 4) % 8 - 4


def stroke_evidence(past, second, key, pair, gap, previous_gap):
    """Geometry, cadence and possible execution are deliberately separate.

    Four hits can establish two interleaved strands. A three-hit return is
    insufficient to call a trill. A pair of simultaneous hits is one frame.
    Only the actual prefix enters here, including when an event is retried.
    """
    if gap > LINK_SECONDS or gap <= 0:
        past = ()
    recent = (*past, (key, second)) if key else ()
    stair = fixed = pivot = moving = False
    even = duration = 0.
    if pair and gap > 0 and previous_gap > 0:
        duration = max(gap, previous_gap)
        even = min(gap, previous_gap) / duration
    if len(recent) >= 3:
        (a, t0), (b, t1), (c, t2) = recent[-3:]
        steps = _rim_step(a, b), _rim_step(b, c)
        stair = abs(steps[0]) == 1 and steps[0] == steps[1]
        duration = max(t1-t0, t2-t1)
        even = min(t1-t0, t2-t1) / duration
        if len(recent) == 4:
            d, td = recent[0]
            # ABAB, fixed axis with the other strand moving, or both moving.
            # Reject jacks and a single adjacent staircase split by parity.
            first = abs(_rim_step(d, b))
            other = abs(_rim_step(a, c))
            if d != a and a != b and b != c and max(first, other) <= 1:
                fixed = first == other == 0
                pivot = first + other == 1
                moving = first == other == 1
                even = min(t0-td, t1-t0, t2-t1) / max(t0-td, duration)
    sweep = separate = 0.
    if stair or pair:
        # Overlapping weak evidence, not a speed cutoff or probabilities.
        # The two scales come from the existing fast-run and pickup tests
        # in legacy_hands.player_motion. At intermediate speeds both a sweep
        # and separate attacks remain plausible. This never assigns a hand.
        sweep = even / (1. + (duration / .130) ** 4)
        separate = 1. / (1. + (.078 / max(.001, duration)) ** 4)
    return recent[-3:], (stair, fixed, pivot, moving, sweep, separate, even)


def _live(routes, second):
    counts = [0., 0., 0.]
    left = [0., 0., 0.]
    x = y = tx = ty = 0.
    for route in routes:
        at = second - route.begin
        if at >= route.end - 1.e-7:
            continue
        if route.hold:
            kind = 0
            if 1 <= route.lane <= 8:
                dx, dy = _RIM[route.lane]
                x, y = x + dx, y + dy
        else:
            kind = 1 if at < route.trace - 1.e-7 else 2
            if 1 <= route.tail <= 8:
                dx, dy = _RIM[route.tail]
                tx, ty = tx + dx, ty + dy
        remaining = (route.trace if kind == 1 else route.end) - at
        left[kind] = min(remaining, left[kind]) if counts[kind] else remaining
        counts[kind] += 1.
    return (*counts, *map(math.log1p, left), x, y, tx, ty)


@dataclass(frozen=True)
class Journal:
    sections: Sections
    completed: tuple = ()
    counts: tuple = EMPTY
    sweeping: bool = False
    recent: tuple = ()

    def write(self, second, row, fields, routes, key, gap, previous_gap):
        layout = self.sections
        section = min(len(layout.source) - 1, max(0, bisect_right(layout.edges, second) - 1))
        completed = self.completed
        counts = self.counts
        while len(completed) < section:
            j = len(completed)
            completed += (_rates(counts, layout.edges[j+1] - layout.edges[j]),)
            counts = EMPTY
        paired = bool(row[fields['paired_sweep']] or row[fields['counter_sweep']])
        double = paired or bool(row[fields['anchored_sweep']])
        recent, stroke = stroke_evidence(self.recent, second, key, double, gap, previous_gap)
        sweep = stroke[0] or double
        interleaved = any(stroke[1:4])
        # Use the difference only as evidence for an unambiguous sweep.
        # Both original supports are retained for the learned interpretation.
        distinct = max(0., stroke[4] - stroke[5])
        increments = (1, max(row[fields['hold']], row[fields['slide']]), row[fields['chord']],
                      distinct if sweep and not self.sweeping else 0.,
                      max(row[fields['turn_back']], row[fields['paired_turn']]) if not interleaved else 0.,
                      row[fields['slide']], max(row[fields['touch']], row[fields['touch_hold']]),
                      row[fields['return_in_two']], paired, interleaved)
        counts = tuple(c + float(v) for c, v in zip(counts, increments))
        elapsed = max(0., second - layout.edges[section])
        remaining = max(0., layout.edges[section+1] - second)
        support = layout.support[section]
        previous = completed[-1] if completed else EMPTY
        echo = completed[layout.source[section]] if support > 0 else EMPTY
        features = (*_rates(counts, elapsed), *previous, *(v * support for v in echo),
                    *_live(routes, second), math.log1p(elapsed), math.log1p(remaining),
                    float(bool(completed)), support, *stroke)
        return Journal(layout, completed, counts, sweep, recent), features
