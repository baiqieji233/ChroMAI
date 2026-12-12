"""Training-only evidence from complete charts. Never used as decoder inputs.

Chart;Gate's review statistic (inm2002/chartgate 44d07804, web_review.py)
counts simultaneous notes, including each branch of a fan-out. Evaluate the
same centred window at arbitrary recording positions, including internal rests.
"""
from functools import lru_cache

import numpy as np

from maichart.composer_v2.codec import explicit_note_atoms
from .author_context import STROKES

POLICY = 'chartgate_preparation_v1'
VERSION = 'levare_pressure_teacher_v1'
# A human change of pace may keep the same pattern. The separate channels are
# independent and can all be zero even if the pressure is very high.
NEEDS = ('adjacent', 'alternating', 'paired', 'sustain', 'release', 'chord')
FIELDS = ('log_pressure', 'pressure_trend', 'pace_change', 'change', 'log_lead', *NEEDS)
RESPONSE = ('quicker', 'slower', *NEEDS, 'continue')
OBSERVED = len(FIELDS)
TARGET_WIDTH = OBSERVED + 1


@lru_cache(maxsize=32768)
def _count_notes(text):
    # One connected multi-segment route remains a single slide. Shared heads
    # separate independent routes with '*'. Compact rim taps must be expanded.
    return sum(1 + atom.count('*') for atom in explicit_note_atoms(text))


def pressure_curve(times, counts, queries):
    """Return weighted notes/second and the adaptive integration duration."""
    valid = (times >= 0.) & (counts > 0)
    stamps = times[valid]
    values = counts[valid].astype(np.float64)
    if not len(stamps):
        return np.zeros(len(queries)), .8
    distinct = np.r_[True, np.diff(stamps.round(6)) != 0.]
    if not distinct.all():
        values = np.add.reduceat(values, np.flatnonzero(distinct))
        stamps = stamps[distinct]
    duration = stamps[-1] - stamps[0]
    gaps = np.diff(stamps)
    gaps = gaps[gaps > 1.e-6]
    if len(gaps):
        normal = gaps[gaps <= max(.35, np.quantile(gaps, .75) * 1.75)]
        span = round(float(np.clip(8 * np.median(normal), 1.2, np.clip(duration * .28, 1.2, 5.))), 3)
    else:
        span = float(np.clip(duration, .8, 2.))
    cumulative = np.r_[0., np.cumsum(values + .45 * (values - 1))]
    radius = span * .5 + 1.e-7
    left = np.searchsorted(stamps, queries - radius)
    right = np.searchsorted(stamps, queries + radius, side='right')
    return (cumulative[right] - cumulative[left]) / span, span


def chart_pressure(points, clock, queries):
    times = clock.at_floats([float(p.beat) for p in points])
    counts = np.fromiter((_count_notes(p.note_text) for p in points), np.int32, len(points))
    return pressure_curve(times, counts, np.asarray(queries, np.float64))


def _changes(times, facts, starts):
    """Find witnessed entries and rhythm changes, then follow their lead-in backwards.

    A witness is a neighbourhood of events, not a bar or a cut in the input.
    No acceleration label for the two sides of an isolated short gap.
    """
    from .group_data import PARALLEL_INDEX as I
    n = len(times)
    gap = np.diff(times).clip(min=.001)
    rhythm = np.zeros(n)
    if n >= 5:
        # Centre at the actual pivot, not at the first confirming hit.
        a, b, c, d = np.lib.stride_tricks.sliding_window_view(gap, 4).T
        stable = (np.abs(a-b) < .16*np.maximum(a,b)) & (np.abs(c-d) < .16*np.maximum(c,d))
        rhythm[2:-2] = np.where(stable, np.log((a+b)/(c+d)), 0.)
    def column(name):
        return facts[:, I[name]].astype(np.float32)
    sustain = np.maximum.reduce([column(k) for k in ('hold','slide','touch_hold')])
    chord = column('chord')
    release = column('release')
    runs = starts.clip(min=0)
    # Keep only witnessed changes of layout, not every individual chord
    # or every star in a repeating series.
    needs = np.column_stack((runs[:, 0], runs[:, 1:4].max(1), runs[:, 4:].max(1),
                             sustain * np.r_[True, sustain[:-1] == 0],
                             release, chord * np.r_[True, chord[:-1] == 0]))
    event_change = (np.abs(rhythm) >= np.log(1.2)) | (needs.max(1) > 0)
    event_change[0] = False
    pivots = np.flatnonzero(event_change)
    # Evidence decays across discontinuities. A long rest ends the preceding
    # action. A sustained route can still relate separated note heads.
    movement = facts[:, -len(STROKES):][:, :4].any(1) | column('ring_continuation').astype(bool)
    parallel = column('paired_sweep') + column('counter_sweep') + column('anchored_sweep')
    occupied = column('holding') + column('tracing') + column('waiting')
    links = movement | (parallel > 0) | (occupied > 0) | (release > 0)
    typical = float(np.median(gap))
    # Integrate musical time and linkage across a chain. Independent hits and
    # breaks use up its support sooner. Nothing is reset at a loader boundary.
    cost = np.maximum(.02, gap / max(.04, typical)) * np.where(links[1:], .11, .27)
    cost += np.where((gap > max(typical * 3, .45)) & ~links[1:], 2., 0.)
    cost += .25 * column('gap_change')[1:] * ~links[1:]
    distance = np.r_[0., np.cumsum(cost)]
    entry = np.searchsorted(distance, distance[pivots] - 1.)
    prior = np.r_[gap[0], gap]
    rate = np.r_[0., 0., np.log(prior[1:-1] / prior[2:])]
    reply = np.column_stack((np.maximum(0., rate), np.maximum(0., -rate),
                             needs, movement | (parallel > 0))).clip(0., 1.)
    return pivots, entry, rhythm, needs, reply


def _span_targets(times, counts, facts, starts, queries):
    """Generate labels independently for one trusted contiguous part of a chart."""
    curve, span = pressure_curve(times, counts, queries)
    target = np.zeros((len(queries), TARGET_WIDTH), np.float32)
    target[:, 0] = np.log1p(curve)
    pivots, entry, rhythm, needs, response = _changes(times, facts, starts)
    def next_change(grid):
        where = np.searchsorted(times[pivots], grid - 1.e-5)
        at = np.flatnonzero(where < len(pivots))
        matched = where[at]
        start = times[entry[matched]]
        keep = grid[at] >= start - 1.e-5
        return at[keep], pivots[matched[keep]]
    at, goal = next_change(queries)
    # Training targets only. A change still has a position and strength
    # direction when a continuing staircase has no new onset of its own.
    # Compare two adjacent windows of the SAME adaptive width. Don't
    # multiply the weight of a lone enormous peak by its number of notes.
    before, after = np.split(pressure_curve(times, counts,
        np.concatenate((queries - span*.5, queries + span*.5)))[0], 2)
    target[:, 1] = np.tanh(np.log1p(after) - np.log1p(before))
    target[at, 2] = np.tanh(rhythm[goal])
    target[at, 3] = 1.
    target[at, 4] = np.log1p((times[goal] - queries[at]).clip(min=0.))
    target[at, 5:OBSERVED] = needs[goal]
    active, _ = next_change(times)
    importance = np.ones(len(times), np.float32)
    importance[active] += 1.
    return target, np.column_stack((response, importance)), span


def targets(song, facts, starts, times, queries, quality):
    """Exclude unsupported regions, including holes with no authored hits."""
    result = np.zeros((len(queries), TARGET_WIDTH), np.float32)
    reply = np.zeros((len(times), len(RESPONSE)+1), np.float32)
    if getattr(song, 'learning_role', 'full') == 'mechanics' or len(times) < 2:
        return result, reply
    from .group_data import PARALLEL_INDEX
    # A region boundary can fall inside a rest. No label may depend on
    # excluded notes or on connections across such an interval.
    regions = (song.quality or {}).get('regions', ())
    limits = [float(edge) for r in regions for edge in (r['start_sec'], r['end_sec'])]
    limits = np.unique(np.clip([0., *limits, song.audio.duration_sec], 0., song.audio.duration_sec))
    good = quality(song, times) > 0
    good &= (times >= 0) & (facts[:, PARALLEL_INDEX['valid']] > 0)
    counts = np.fromiter((_count_notes(p.note_text) for p in song.points), np.int32, len(times))
    q_weight = quality(song, queries)
    for lo, hi in zip(limits, limits[1:]):
        left = np.searchsorted(times, lo)
        right = np.searchsorted(times, hi, side='right' if hi == limits[-1] else 'left')
        ok = np.r_[False, good[left:right], False]
        edges = np.flatnonzero(ok[1:] != ok[:-1]) + left
        for a, b in edges.reshape(-1, 2):
            if b - a < 2:
                continue
            # Restart witnesses after a quality cut. Incoming relations
            # recorded before the cut must not create a new demonstration.
            local_starts = starts[a:b].copy()
            local_starts[-2:] = -1
            local_starts[-3:, 1:4] = -1
            local = facts[a:b]
            if a:
                local = local.copy()
                local[:3] = 0.
                local_starts[:3] = -1
            selected = np.flatnonzero((queries >= times[a]) & (queries <= times[b-1]) & (q_weight > 0))
            table, replies, span = _span_targets(times[a:b], counts[a:b], local, local_starts, queries[selected])
            inside = (queries[selected] >= lo + (span*.5 if lo > 0 else 0.)) & (
                queries[selected] <= hi - (span*.5 if hi < limits[-1] else 0.))
            table[:, OBSERVED] = q_weight[selected] * inside
            result[selected] = table
            reply[a:b] = replies
    return result, reply
